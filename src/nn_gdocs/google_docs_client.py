"""Google Docs API v1 + Drive API v3 client with native Suggested Edits and anchored comments."""

from __future__ import annotations

import errno
import json
import math
import os
import re
import sys
import unicodedata
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self
from urllib.parse import parse_qs, urlparse

import httpx
from pydantic import BaseModel

from nn_gdocs.agent_oauth_tokens import load_credentials, resolve_account
from nn_gdocs.doc_read_trim import threads_awaiting_agent
from nn_gdocs.doc_text_index import (
    LIST_MARKER,
    TextRange,
    body_end_index,
    body_ends_in_link,
    collect_tab_suggestion_ids,
    find_header_last_edit_range,
    find_text_range,
    paragraph_at,
    render_accepted_markdown,
    render_document_markdown,
    resolve_write_mode,
    select_tab,
    split_list_markers,
    utf16_len,
)
from nn_gdocs.human_edits_watch import IgnoredAccounts, resolve_ignored_accounts
from nn_gdocs.nn_gdocs_errors import (
    ApiNotFoundError,
    ApiPreconditionError,
    DocFullError,
    ExportTargetExistsError,
    RenameRefusedError,
    RevisionConflictError,
    SoleEditorRefusedError,
    SuggestionAcceptRefusedError,
    TargetNotFoundError,
)

DOCS_API = "https://docs.googleapis.com/v1/documents"
DRIVE_API = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_API = "https://www.googleapis.com/upload/drive/v3/files"
USERINFO_API = "https://www.googleapis.com/oauth2/v2/userinfo"
# Inside the NN folder, trash accepts only docs whose titles mark them as an agent's throwaway.
NN_FOLDER_TRASHABLE_TITLE_PREFIXES = ("NN Test \u2014", "[EXP COPY]")
# trash's user-approved path appends one JSON line here before each trash it makes.
TRASH_APPROVED_BY_USER_LOG = Path.home() / ".local" / "state" / "nn-gdocs" / "trash-approved-by-user.jsonl"
_MAX_FOLDER_DEPTH = 32
# The user's list style: real bullets with half a line (6 pt) below each item.
LIST_BULLET_PRESET = "BULLET_DISC_CIRCLE_SQUARE"
APPEND_REVISION_CONFLICT_ATTEMPTS = 3
# Google gives no reason when it refuses an insert into a full doc. NN's scratchpad was refused at 1.55 million
# characters, so a precondition refusal on a doc past this size is reported as a full doc.
FULL_DOC_MIN_CHARS = 1_000_000
_DISC_GLYPH = "\u25cf"
_ORDERED_GLYPH_TYPES = frozenset({"DECIMAL", "ZERO_DECIMAL", "UPPER_ALPHA", "ALPHA", "UPPER_ROMAN", "ROMAN"})
LIST_ITEM_SPACE_BELOW_PT = 6

_DOC_URL_RE = re.compile(r"/document/d/([A-Za-z0-9_-]+)")
_FOLDER_URL_RE = re.compile(r"/folders/([A-Za-z0-9_-]+)")
_SAFE_DRIVE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
GOOGLE_DOC_MIME_TYPE = "application/vnd.google-apps.document"
GOOGLE_FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"
FOLDERS_PER_LIST_QUERY = 40  # keeps the files.list query well under Drive's length limit
DRIVE_ID_MIN_LENGTH = 25  # Drive file IDs seen so far run 28 to 44 characters
_INLINE_LINK_HEAD_RE = re.compile(r"\[([^\[\]\n]+)\]\((https?://)")
_DOCS_STRIPPED_CTRL_RE = re.compile(r"[\x00-\x08\x0c\x0e-\x1f\x7f\ue000-\uf8ff]")
_ALLOWLISTED_API_STATUSES: set[str] = {
    "INVALID_ARGUMENT",
    "FAILED_PRECONDITION",
    "UNAUTHENTICATED",
    "PERMISSION_DENIED",
    "NOT_FOUND",
    "ALREADY_EXISTS",
    "RESOURCE_EXHAUSTED",
    "ABORTED",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "INTERNAL",
}
_ALLOWLISTED_API_REASONS: set[str] = {
    "SERVICE_DISABLED",
    "ACCESS_TOKEN_EXPIRED",
    "ACCESS_TOKEN_SCOPE_INSUFFICIENT",
    "RATE_LIMIT_EXCEEDED",
    "notFound",
    "forbidden",
    "insufficientFilePermissions",
    "authError",
    "invalid",
    "badRequest",
    "failedPrecondition",
    "exportSizeLimitExceeded",
    "fileNotExportable",
    "userRateLimitExceeded",
    "dailyLimitExceeded",
    "storageQuotaExceeded",
}

WriteMode = Literal["EDIT", "SUGGEST"]
# "AUTO" reads the doc's header tag on the write's own read: #suggest gives SUGGEST, anything else EDIT.
RequestedWriteMode = Literal["EDIT", "SUGGEST", "AUTO"]


def extract_doc_and_tab(doc_id_or_url: str) -> tuple[str, str | None]:
    """Extract and validate ``(doc_id, tab_id_from_url)`` from a bare ID or Google Docs URL."""
    raw = doc_id_or_url.strip()
    m = _DOC_URL_RE.search(raw)
    if not m:
        if not _SAFE_DRIVE_ID_RE.match(raw):
            raise ValueError(f"Invalid Google Doc ID or URL: {doc_id_or_url!r}")
        return raw, None
    doc_id = m.group(1)
    if not _SAFE_DRIVE_ID_RE.match(doc_id):
        raise ValueError(f"Invalid Google Doc ID or URL: {doc_id_or_url!r}")
    parsed = urlparse(raw)
    qs = parse_qs(parsed.query, keep_blank_values=True)
    url_tab: str | None = None
    if "tab" in qs:
        raw_tab = qs["tab"][0]
        if not raw_tab.strip():
            raise ValueError("Tab selector in URL must not be empty.")
        url_tab = raw_tab
    return doc_id, url_tab


def extract_doc_id(doc_id_or_url: str) -> str:
    """Accept either a bare Google Doc ID or a docs.google.com URL."""
    doc_id, _ = extract_doc_and_tab(doc_id_or_url)
    return doc_id


def extract_folder_id(folder_id_or_url: str) -> str:
    """Extract and validate a Google Drive folder ID from a bare ID or folder URL."""
    raw = folder_id_or_url.strip()
    m = _FOLDER_URL_RE.search(raw)
    folder_id = m.group(1) if m else raw
    if not _SAFE_DRIVE_ID_RE.match(folder_id):
        raise ValueError(f"Invalid Google Drive folder ID: {folder_id_or_url!r}")
    return folder_id


def doc_url(doc_id: str) -> str:
    return f"https://docs.google.com/document/d/{doc_id}/edit"


def _safe_api_error_message(operation: str, resp: httpx.Response) -> str:
    """Build a secret-free API error message using only operation, status code, and allowlisted reason."""
    status_label: str | None = None
    reason_label: str | None = None
    try:
        body = resp.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            raw_status = err.get("status")
            if isinstance(raw_status, str) and raw_status in _ALLOWLISTED_API_STATUSES:
                status_label = raw_status
            for item in err.get("errors") or []:
                if isinstance(item, dict) and item.get("reason") in _ALLOWLISTED_API_REASONS:
                    reason_label = str(item["reason"])
                    break
            if not reason_label:
                for detail in err.get("details") or []:
                    if isinstance(detail, dict) and detail.get("reason") in _ALLOWLISTED_API_REASONS:
                        reason_label = str(detail["reason"])
                        break
    parts = [f"Google API {operation} failed (HTTP {resp.status_code}"]
    if status_label:
        parts.append(f", status={status_label}")
    if reason_label:
        parts.append(f", reason={reason_label}")
    parts.append(").")
    return "".join(parts)


LastEditAction = Literal[
    "stamp",
    "would_stamp",
    "unchanged",
    "missing",
    "skipped_overlap",
    "skipped_no_changes",
]


class LastEditStamp(BaseModel):
    action: LastEditAction
    previous: str | None = None
    date: str
    stamped: bool = False


def _pick_write_mode(raw: dict[str, Any], requested: RequestedWriteMode, tab_id: str | None, tab_id_only: bool) -> tuple[WriteMode, str | None]:
    """Return the write mode to use and, for AUTO, why: AUTO follows the doc's #edit/#suggest header tag."""
    if requested != "AUTO":
        return requested, None
    mode, reason = resolve_write_mode(raw, "auto", tab_id, tab_id_only)
    return ("SUGGEST" if mode == "SUGGEST" else "EDIT"), reason


class WriteResult(BaseModel):
    output_state: str = "ok"
    changed: bool = True
    dry_run: bool = False
    document_id: str
    url: str
    write_mode: str
    revision_id: str | None = None
    comment_update_state: str | None = None
    replies: list[dict[str, Any]] = []
    last_edit: LastEditStamp | None = None
    mode_reason: str | None = None  # set when the mode was picked from the doc's tag (AUTO)


def _local_today_iso() -> str:
    """Return today's local calendar date as ``YYYY-MM-DD``."""
    return datetime.now().astimezone().date().isoformat()


def plan_last_edit_stamp(
    raw_doc: dict[str, Any],
    *,
    tab_id: str | None = None,
    tab_id_only: bool = False,
    today: str | None = None,
    main_range: tuple[int, int] | None = None,
    has_doc_changes: bool = True,
    dry_run: bool = False,
) -> tuple[LastEditStamp, TextRange | None, list[dict[str, Any]]]:
    """Plan an atomic header ``#last-edit`` date stamp for a direct-edit write.

    Never adds ``#last-edit`` when missing. Skips stamping when the header date
    already equals ``today``, when ``has_doc_changes`` is False, or when
    ``main_range`` overlaps the ``#last-edit`` value span.
    """
    target_date = _local_today_iso() if today is None else today
    found = find_header_last_edit_range(raw_doc, tab_id=tab_id, tab_id_only=tab_id_only)
    if found is None:
        return LastEditStamp(action="missing", previous=None, date=target_date, stamped=False), None, []

    stamp_range, previous = found
    if previous == target_date:
        return (
            LastEditStamp(action="unchanged", previous=previous, date=target_date, stamped=False),
            stamp_range,
            [],
        )
    if not has_doc_changes:
        return (
            LastEditStamp(action="skipped_no_changes", previous=previous, date=target_date, stamped=False),
            stamp_range,
            [],
        )
    if main_range is not None:
        main_start, main_end = main_range
        if main_start == main_end:
            # Point insertion (insert_after): safe unless strictly inside or at the start of the value span.
            overlaps = stamp_range.start_index <= main_start < stamp_range.end_index
        else:
            overlaps = not (main_start >= stamp_range.end_index or main_end <= stamp_range.start_index)
        if overlaps:
            return (
                LastEditStamp(action="skipped_overlap", previous=previous, date=target_date, stamped=False),
                stamp_range,
                [],
            )

    if dry_run:
        return (
            LastEditStamp(action="would_stamp", previous=previous, date=target_date, stamped=False),
            stamp_range,
            [],
        )

    stamp_requests = build_replace_requests(
        stamp_range,
        target_date,
        write_mode="EDIT",
        preserve_link=False,
    )["requests"]
    return (
        LastEditStamp(action="stamp", previous=previous, date=target_date, stamped=True),
        stamp_range,
        stamp_requests,
    )


def merge_last_edit_stamp_requests(
    main_requests: list[dict[str, Any]],
    stamp_requests: list[dict[str, Any]],
    *,
    stamp_range: TextRange | None,
    main_range: tuple[int, int] | None,
) -> list[dict[str, Any]]:
    """Combine main-edit and header-stamp requests in an index-safe order.

    Google Docs executes ``batchUpdate`` requests sequentially. Running the
    higher-index mutation first ensures lower-index UTF-16 positions never shift
    even when the replacement length differs (e.g. ``pending`` -> ``YYYY-MM-DD``).
    """
    if not stamp_requests or stamp_range is None:
        return list(main_requests)
    if main_range is not None:
        main_start, main_end = main_range
        # Main edit is strictly before the header stamp: stamp first (higher indices), then main.
        if (main_start == main_end and main_start < stamp_range.start_index) or (main_start != main_end and main_end <= stamp_range.start_index):
            return [*stamp_requests, *main_requests]
    # Main edit is at/after the header stamp (or non-shifting style/append): main first, then stamp.
    return [*main_requests, *stamp_requests]


def _validate_not_protected_boundary(target: TextRange, *, operation: str) -> None:
    if target.ends_on_protected_boundary or (target.segment_end_index is not None and target.end_index >= target.segment_end_index):
        raise ValueError(
            f"Cannot {operation} text ending on a protected structural newline (body end, "
            f"table-cell terminator, or newline immediately before a table; endIndex={target.end_index}). "
            "Trim the trailing newline from your match text."
        )


@dataclass(frozen=True)
class InlineLinkSpan:
    """UTF-16 range and target URL parsed from an inline ``[label](https://...)`` link."""

    utf16_start: int
    utf16_end: int
    url: str


def _normalize_docs_text(text: str) -> str:
    """Normalize newlines and strip control chars that Google Docs drops on ``insertText``."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return _DOCS_STRIPPED_CTRL_RE.sub("", normalized)


def parse_inline_links(text: str) -> tuple[str, list[InlineLinkSpan]]:
    """Strip inline Markdown ``[label](https://...)`` syntax into plain text + UTF-16 link spans.

    Supports balanced parentheses inside URLs (e.g. Wikipedia links) and normalizes
    CRLF/CR newlines plus Docs-stripped control characters first so UTF-16 link offsets
    stay exact after Google Docs ingestion.
    """
    normalized = _normalize_docs_text(text)
    if "](" not in normalized:
        return normalized, []

    parts: list[str] = []
    spans: list[InlineLinkSpan] = []
    cursor_in_src = 0
    utf16_cursor = 0
    n = len(normalized)

    while cursor_in_src < n:
        match = _INLINE_LINK_HEAD_RE.search(normalized, cursor_in_src)
        if not match:
            break
        label = match.group(1)
        url_start = match.start(2)
        # Walk URL allowing balanced parentheses and stopping at whitespace or unmatched ')'.
        idx = url_start
        depth = 0
        closed_at: int | None = None
        while idx < n:
            ch = normalized[idx]
            if ch in " \t\n\r":
                break
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth == 0:
                    closed_at = idx
                    break
                depth -= 1
            idx += 1

        if closed_at is None or closed_at == url_start:
            # Malformed / unclosed URL: emit up through '](' literally and continue scanning.
            literal_end = match.start(2)
            chunk = normalized[cursor_in_src:literal_end]
            parts.append(chunk)
            utf16_cursor += utf16_len(chunk)
            cursor_in_src = literal_end
            continue

        prefix = normalized[cursor_in_src : match.start()]
        if prefix:
            parts.append(prefix)
            utf16_cursor += utf16_len(prefix)

        url = normalized[url_start:closed_at]
        label_len = utf16_len(label)
        parts.append(label)
        spans.append(InlineLinkSpan(utf16_cursor, utf16_cursor + label_len, url))
        utf16_cursor += label_len
        cursor_in_src = closed_at + 1

    tail = normalized[cursor_in_src:]
    if tail:
        parts.append(tail)
    return "".join(parts), spans


def parse_write_text(text: str, *, first_line_starts_paragraph: bool, lists: bool = True) -> tuple[str, list[InlineLinkSpan], frozenset[int]]:
    """Turn agent-written text into what a write inserts: plain text, link spans, and list lines.

    With ``lists``, each line-start ``- `` marker (outside code fences) is stripped and
    its 0-based line number returned, so the write can make that line a real bullet.
    The first line's marker stays literal text when the write lands mid-paragraph,
    since it would not start a line in the doc.
    """
    normalized = _normalize_docs_text(text)
    stripped, list_lines = split_list_markers(normalized) if lists else (normalized, frozenset())
    if 0 in list_lines and not first_line_starts_paragraph:
        stripped, list_lines = LIST_MARKER + stripped, list_lines - {0}
    plain, links = parse_inline_links(stripped)
    return plain, links, list_lines


def build_list_paragraph_requests(
    *,
    base_index: int,
    plain_text: str,
    list_lines: frozenset[int],
    last_line_ends_paragraph: bool,
    clear_inherited_bullets: bool = False,
    tab_id: str | None = None,
) -> list[dict[str, Any]]:
    """Paragraph requests that make ``list_lines`` real bullets in text just inserted at ``base_index``.

    A list line gets ``spaceBelow`` 6 pt and a bullet (``parse_write_text`` never marks a
    first line that lands mid-paragraph). When the text has a list line, or
    ``clear_inherited_bullets`` is set (an append after a list item), every other
    paragraph the write creates loses the bullet and spacing it inherited from the
    paragraph it split from. A paragraph the write landed in is not one it creates and
    keeps its bullet: that is always the first line's paragraph, and the last line's
    too unless the write ends at that paragraph's closing newline. The requests never shift indices, so they can sit
    anywhere after the ``insertText``.
    """
    if not list_lines and not clear_inherited_bullets:
        return []
    reqs: list[dict[str, Any]] = []
    space = {"spaceBelow": {"magnitude": LIST_ITEM_SPACE_BELOW_PT, "unit": "PT"}}
    lines = plain_text.split("\n")
    offset = base_index
    for n, line in enumerate(lines):
        start, end = offset, offset + utf16_len(line) + 1
        offset = end
        rng = _api_range(start, max(start + 1, end - 1), tab_id)
        if n in list_lines:
            reqs.append({"updateParagraphStyle": {"range": rng, "paragraphStyle": space, "fields": "spaceBelow"}})
            reqs.append({"createParagraphBullets": {"range": rng, "bulletPreset": LIST_BULLET_PRESET}})
            continue
        created = n > 0 and (n < len(lines) - 1 or last_line_ends_paragraph)
        if created:
            reqs.append({"deleteParagraphBullets": {"range": rng}})
            reqs.append({"updateParagraphStyle": {"range": rng, "paragraphStyle": {}, "fields": "spaceBelow"}})
    return reqs


def build_list_spacing_requests(raw_doc: dict[str, Any], *, tab_id: str | None = None, tab_id_only: bool = False) -> list[dict[str, Any]]:
    """``spaceBelow`` 6 pt requests for every real list item in a tab's body that lacks it."""
    doc_tab, resolved = select_tab(raw_doc, tab_id=tab_id, id_only=tab_id_only)
    reqs: list[dict[str, Any]] = []
    for el in doc_tab.get("body", {}).get("content", []):
        p = el.get("paragraph")
        if not isinstance(p, dict) or not isinstance(p.get("bullet"), dict):
            continue
        current = ((p.get("paragraphStyle") or {}).get("spaceBelow") or {}).get("magnitude")
        if current == LIST_ITEM_SPACE_BELOW_PT:
            continue
        reqs.append(
            {
                "updateParagraphStyle": {
                    "range": _api_range(int(el["startIndex"]), int(el["endIndex"]), resolved),
                    "paragraphStyle": {"spaceBelow": {"magnitude": LIST_ITEM_SPACE_BELOW_PT, "unit": "PT"}},
                    "fields": "spaceBelow",
                }
            }
        )
    return reqs


def build_list_restyle_requests(raw_doc: dict[str, Any], *, tab_id: str | None = None, tab_id_only: bool = False) -> list[dict[str, Any]]:
    """Requests that give every bulleted list in a tab's body the standard disc glyphs.

    Markdown import makes "-" glyph lists; every NN bulleted list should look the same.
    Each run of paragraphs in one list is re-bulleted with ``LIST_BULLET_PRESET``.
    Numbered lists are left alone: re-creating one run by run would restart the
    numbering of a list that continues across plain paragraphs, and could change its
    number format. Its bullets are deleted first:
    ``createParagraphBullets`` over existing bullets keeps their glyphs, and after the
    delete it reads each item's nesting back from the indent the delete leaves. No
    request shifts an index. A list already showing a disc is left alone.
    """
    doc_tab, resolved = select_tab(raw_doc, tab_id=tab_id, id_only=tab_id_only)
    lists_map = doc_tab.get("lists") or {}
    runs: list[tuple[str, list[tuple[int, int]]]] = []  # (list id, [(start, end)] of its paragraphs)
    previous_list: str | None = None
    for el in doc_tab.get("body", {}).get("content", []):
        bullet = (el.get("paragraph") or {}).get("bullet")
        list_id = str(bullet.get("listId") or "") if isinstance(bullet, dict) else None
        if list_id is not None:
            item = (int(el["startIndex"]), int(el["endIndex"]))
            if list_id == previous_list:
                runs[-1][1].append(item)
            else:
                runs.append((list_id, [item]))
        previous_list = list_id
    reqs: list[dict[str, Any]] = []
    for list_id, run in reversed(runs):
        levels = ((lists_map.get(list_id) or {}).get("listProperties") or {}).get("nestingLevels") or [{}]
        level0 = levels[0] if isinstance(levels[0], dict) else {}
        if level0.get("glyphSymbol") == _DISC_GLYPH or str(level0.get("glyphType") or "") in _ORDERED_GLYPH_TYPES:
            continue
        rng = _api_range(run[0][0], run[-1][1] - 1, resolved)
        reqs.append({"deleteParagraphBullets": {"range": rng}})
        reqs.append({"createParagraphBullets": {"range": rng, "bulletPreset": LIST_BULLET_PRESET}})
    return reqs


def _api_range(start_index: int, end_index: int, tab_id: str | None) -> dict[str, Any]:
    rng: dict[str, Any] = {"startIndex": start_index, "endIndex": end_index}
    if tab_id:
        rng["tabId"] = tab_id
    return rng


def _build_inline_link_style_requests(
    *,
    base_index: int,
    plain_text: str,
    inline_links: list[InlineLinkSpan],
    tab_id: str | None,
    uniform_link: dict[str, Any] | None = None,
    uniform_link_url: str | None = None,
    ends_in_link: bool,
    preserve_link: bool,
) -> list[dict[str, Any]]:
    """Build ``updateTextStyle`` link requests immediately after ``insertText`` at ``base_index``."""
    if not plain_text:
        return []
    inserted_len = utf16_len(plain_text)
    effective_uniform_link = dict(uniform_link) if uniform_link else ({"url": uniform_link_url} if uniform_link_url else None)
    boundary_has_link = bool(ends_in_link or effective_uniform_link)
    reqs: list[dict[str, Any]] = []
    if inline_links:
        if boundary_has_link:
            reqs.append(
                {
                    "updateTextStyle": {
                        "range": _api_range(base_index, base_index + inserted_len, tab_id),
                        "textStyle": {},
                        "fields": "link",
                    }
                }
            )
        for span in inline_links:
            reqs.append(
                {
                    "updateTextStyle": {
                        "range": _api_range(
                            base_index + span.utf16_start,
                            base_index + span.utf16_end,
                            tab_id,
                        ),
                        "textStyle": {"link": {"url": span.url}},
                        "fields": "link",
                    }
                }
            )
    elif effective_uniform_link and preserve_link:
        reqs.append(
            {
                "updateTextStyle": {
                    "range": _api_range(base_index, base_index + inserted_len, tab_id),
                    "textStyle": {"link": effective_uniform_link},
                    "fields": "link",
                }
            }
        )
    elif boundary_has_link:
        # Either preserve_link=False or a mixed/trailing link boundary: clear inherited link.
        reqs.append(
            {
                "updateTextStyle": {
                    "range": _api_range(base_index, base_index + inserted_len, tab_id),
                    "textStyle": {},
                    "fields": "link",
                }
            }
        )
    return reqs


def build_replace_requests(
    target: TextRange,
    replacement: str,
    *,
    write_mode: WriteMode,
    required_revision_id: str | None = None,
    preserve_link: bool = True,
    lists: bool = True,
    at_paragraph_start: bool = False,
    at_paragraph_end: bool = False,
) -> dict[str, Any]:
    """Build an atomic batchUpdate payload that works cleanly in both EDIT and SUGGEST mode.

    Supports inline ``[label](https://...)`` Markdown links in ``replacement`` and
    preserves ``target.link_url`` by default when replacing uniformly linked text.
    With ``lists``, line-start ``- `` lines become real bullets (see
    ``build_list_paragraph_requests``); ``at_paragraph_start`` says ``target`` starts a
    paragraph and ``at_paragraph_end`` that it ends at that paragraph's closing newline.
    """
    _validate_not_protected_boundary(target, operation="replace")
    plain_replacement, inline_links, list_lines = parse_write_text(replacement, lists=lists, first_line_starts_paragraph=at_paragraph_start)
    if replacement and not plain_replacement:
        raise ValueError("Replacement text must not become empty after normalizing stripped characters; pass an empty string explicitly to delete.")
    insert_loc: dict[str, Any] = {"index": target.end_index}
    if target.tab_id:
        insert_loc["tabId"] = target.tab_id

    requests: list[dict[str, Any]] = []
    if plain_replacement:
        requests.append({"insertText": {"location": insert_loc, "text": plain_replacement}})
        # Apply link styling before deleteContentRange so inserted indices match in EDIT and SUGGEST modes.
        requests.extend(
            _build_inline_link_style_requests(
                base_index=target.end_index,
                plain_text=plain_replacement,
                inline_links=inline_links,
                tab_id=target.tab_id,
                uniform_link=target.link,
                uniform_link_url=target.link_url,
                ends_in_link=target.ends_in_link,
                preserve_link=preserve_link,
            )
        )
        requests.extend(
            build_list_paragraph_requests(
                base_index=target.end_index,
                plain_text=plain_replacement,
                list_lines=list_lines,
                last_line_ends_paragraph=at_paragraph_end,
                tab_id=target.tab_id,
            )
        )
    requests.append({"deleteContentRange": {"range": target.to_api_range()}})

    write_control: dict[str, Any] = {"writeMode": write_mode}
    if required_revision_id:
        write_control["requiredRevisionId"] = required_revision_id
    return {"requests": requests, "writeControl": write_control}


def build_insert_after_requests(
    anchor: TextRange,
    text: str,
    *,
    write_mode: WriteMode,
    required_revision_id: str | None = None,
    at_paragraph_start: bool = False,
    at_paragraph_end: bool = False,
) -> dict[str, Any]:
    """Build a batchUpdate payload inserting ``text`` immediately after ``anchor``.

    Line-start ``- `` lines become real bullets; ``at_paragraph_start`` says
    ``anchor.end_index`` starts a paragraph and ``at_paragraph_end`` that it is that
    paragraph's closing newline.
    """
    if not text:
        raise ValueError("Inserted text must not be empty.")
    _validate_not_protected_boundary(anchor, operation="insert after")
    plain_text, inline_links, list_lines = parse_write_text(text, first_line_starts_paragraph=at_paragraph_start)
    if not plain_text:
        raise ValueError("Inserted text must not be empty after normalizing control characters.")
    loc: dict[str, Any] = {"index": anchor.end_index}
    if anchor.tab_id:
        loc["tabId"] = anchor.tab_id
    requests: list[dict[str, Any]] = [{"insertText": {"location": loc, "text": plain_text}}]
    requests.extend(
        _build_inline_link_style_requests(
            base_index=anchor.end_index,
            plain_text=plain_text,
            inline_links=inline_links,
            tab_id=anchor.tab_id,
            uniform_link=None,
            uniform_link_url=None,
            ends_in_link=bool(anchor.ends_in_link or anchor.link or anchor.link_url),
            preserve_link=False,
        )
    )
    requests.extend(
        build_list_paragraph_requests(
            base_index=anchor.end_index,
            plain_text=plain_text,
            list_lines=list_lines,
            last_line_ends_paragraph=at_paragraph_end,
            tab_id=anchor.tab_id,
        )
    )
    write_control: dict[str, Any] = {"writeMode": write_mode}
    if required_revision_id:
        write_control["requiredRevisionId"] = required_revision_id
    return {
        "requests": requests,
        "writeControl": write_control,
    }


def build_append_requests(
    text: str,
    *,
    write_mode: WriteMode,
    tab_id: str | None = None,
    insert_index: int | None = None,
    required_revision_id: str | None = None,
    ends_in_link: bool = False,
    at_paragraph_start: bool = False,
    ends_in_list_item: bool = False,
) -> dict[str, Any]:
    """Build a batchUpdate payload appending ``text`` (with optional inline ``[label](url)`` links).

    Line-start ``- `` lines become real bullets. ``ends_in_list_item`` says the body's
    last paragraph is a real list item, so the appended paragraphs would inherit its
    bullet; they are cleared. ``at_paragraph_start`` says ``insert_index`` starts a paragraph.
    """
    if not text:
        raise ValueError("Appended text must not be empty.")
    plain_text, inline_links, list_lines = parse_write_text(text, first_line_starts_paragraph=at_paragraph_start)
    if not plain_text:
        raise ValueError("Appended text must not be empty after normalizing control characters.")
    write_control: dict[str, Any] = {"writeMode": write_mode}
    if required_revision_id:
        write_control["requiredRevisionId"] = required_revision_id

    needs_paragraphs = bool(list_lines or (ends_in_list_item and "\n" in plain_text))
    if inline_links or needs_paragraphs or (ends_in_link and insert_index is not None):
        if insert_index is None:
            raise ValueError("insert_index is required when building append requests with inline links or list lines.")
        loc: dict[str, Any] = {"index": insert_index}
        if tab_id:
            loc["tabId"] = tab_id
        requests: list[dict[str, Any]] = [{"insertText": {"location": loc, "text": plain_text}}]
        requests.extend(
            _build_inline_link_style_requests(
                base_index=insert_index,
                plain_text=plain_text,
                inline_links=inline_links,
                tab_id=tab_id,
                uniform_link_url=None,
                ends_in_link=ends_in_link,
                preserve_link=False,
            )
        )
        requests.extend(
            build_list_paragraph_requests(
                base_index=insert_index,
                plain_text=plain_text,
                list_lines=list_lines,
                last_line_ends_paragraph=True,
                clear_inherited_bullets=ends_in_list_item,
                tab_id=tab_id,
            )
        )
        return {"requests": requests, "writeControl": write_control}

    end_loc: dict[str, Any] = {}
    if tab_id:
        end_loc["tabId"] = tab_id
    return {
        "requests": [{"insertText": {"endOfSegmentLocation": end_loc, "text": plain_text}}],
        "writeControl": write_control,
    }


_HEADING_MD_RE = re.compile(r"^(?P<marks>#{1,6})\s+(?P<title>.*\S)\s*$")


def _body_start_after_first_hr(
    raw_doc: dict[str, Any],
    *,
    tab_id: str | None = None,
    tab_id_only: bool = False,
) -> int:
    """Return index right after the first horizontalRule paragraph (or 1 if none)."""
    doc_tab, _ = select_tab(raw_doc, tab_id=tab_id, id_only=tab_id_only)
    for el in doc_tab.get("body", {}).get("content", []):
        para = el.get("paragraph")
        if not isinstance(para, dict):
            continue
        if any("horizontalRule" in pe for pe in para.get("elements", [])):
            end = el.get("endIndex")
            if isinstance(end, int) and end >= 1:
                return end
    return 1


def build_replace_all_requests(
    text: str,
    *,
    body_end: int,
    body_start: int = 1,
    tab_id: str | None = None,
    required_revision_id: str | None = None,
) -> dict[str, Any]:
    """Build a writeMode=EDIT batchUpdate payload replacing body content from ``body_start`` to ``body_end``.

    Strips Markdown heading prefixes (``#``..``######`` outside code fences) into
    native ``HEADING_1``..``HEADING_6`` paragraph styles, turns line-start ``- `` lines
    into real bullets with 6 pt below, and converts inline ``[label](https://...)``
    spans into clickable hyperlinks. Intended for agent working docs (such as
    checkpoint docs) that are rewritten at checkpoints. Note: nested (indented) and
    numbered list lines stay literal text, Markdown tables are not converted, and
    comments anchored in the replaced body become orphaned.
    """
    if body_start < 1:
        raise ValueError(f"body_start must be >= 1, got {body_start}")
    normalized = _normalize_docs_text(text).rstrip("\n")
    if not normalized.strip():
        raise ValueError("Replacement text must not be empty.")
    normalized, list_lines = split_list_markers(normalized)

    plain_lines: list[str] = []
    heading_ranges: list[tuple[int, int, str]] = []
    link_spans: list[InlineLinkSpan] = []
    fence: str | None = None
    cursor = body_start

    for line_no, raw_line in enumerate(normalized.split("\n")):
        stripped = raw_line.lstrip()
        if line_no in list_lines:
            style = "NORMAL_TEXT"
            content_line = raw_line
        elif fence is None and stripped[:3] in ("```", "~~~"):
            fence = stripped[:3]
            style = "NORMAL_TEXT"
            content_line = raw_line
        elif fence is not None and stripped.startswith(fence):
            fence = None
            style = "NORMAL_TEXT"
            content_line = raw_line
        elif fence is None:
            match = _HEADING_MD_RE.match(raw_line)
            if match:
                style = f"HEADING_{len(match.group('marks'))}"
                content_line = match.group("title")
            else:
                style = "NORMAL_TEXT"
                content_line = raw_line
        else:
            style = "NORMAL_TEXT"
            content_line = raw_line

        plain_line, line_links = parse_inline_links(content_line)
        plain_lines.append(plain_line)
        line_u16 = utf16_len(plain_line)
        for span in line_links:
            link_spans.append(InlineLinkSpan(cursor + span.utf16_start, cursor + span.utf16_end, span.url))
        if style != "NORMAL_TEXT":
            heading_ranges.append((cursor, cursor + line_u16 + 1, style))
        cursor += line_u16 + 1

    full_plain = "\n".join(plain_lines)
    if not full_plain.strip():
        raise ValueError("Replacement text must not be empty after normalizing control characters.")
    full_u16 = utf16_len(full_plain)

    def _range(start: int, end: int) -> dict[str, Any]:
        rng: dict[str, Any] = {"startIndex": start, "endIndex": end}
        if tab_id:
            rng["tabId"] = tab_id
        return rng

    requests: list[dict[str, Any]] = []
    if body_end > body_start:
        requests.append({"deleteContentRange": {"range": _range(body_start, body_end)}})

    loc: dict[str, Any] = {"index": body_start}
    if tab_id:
        loc["tabId"] = tab_id
    requests.append({"insertText": {"location": loc, "text": full_plain}})

    # Reset stale headings, bullets, list spacing and link styling from the previous body before applying new ones.
    requests.append(
        {
            "updateParagraphStyle": {
                "range": _range(body_start, body_start + full_u16 + 1),
                "paragraphStyle": {"namedStyleType": "NORMAL_TEXT"},
                "fields": "namedStyleType,spaceBelow",
            }
        }
    )
    requests.append({"deleteParagraphBullets": {"range": _range(body_start, body_start + full_u16 + 1)}})
    requests.append(
        {
            "updateTextStyle": {
                "range": _range(body_start, body_start + full_u16),
                "textStyle": {},
                "fields": "link",
            }
        }
    )
    for h_start, h_end, style in heading_ranges:
        requests.append(
            {
                "updateParagraphStyle": {
                    "range": _range(h_start, h_end),
                    "paragraphStyle": {"namedStyleType": style},
                    "fields": "namedStyleType",
                }
            }
        )
    for span in link_spans:
        requests.append(
            {
                "updateTextStyle": {
                    "range": _range(span.utf16_start, span.utf16_end),
                    "textStyle": {"link": {"url": span.url}},
                    "fields": "link",
                }
            }
        )
    requests.extend(
        build_list_paragraph_requests(
            base_index=body_start,
            plain_text=full_plain,
            list_lines=list_lines,
            last_line_ends_paragraph=True,
            tab_id=tab_id,
        )
    )

    write_control: dict[str, Any] = {"writeMode": "EDIT"}
    if required_revision_id:
        write_control["requiredRevisionId"] = required_revision_id
    return {"requests": requests, "writeControl": write_control}


def build_insert_comment_requests(
    anchor: TextRange,
    content: str,
    *,
    assignee_email: str | None = None,
    required_revision_id: str | None = None,
) -> dict[str, Any]:
    """Build a native Google Docs API v1 InsertCommentRequest payload."""
    if not content:
        raise ValueError("Comment text must not be empty.")
    req: dict[str, Any] = {
        "content": content,
        "range": anchor.to_api_range(),
    }
    if assignee_email:
        req["assigneeEmailAddress"] = assignee_email
    payload: dict[str, Any] = {"requests": [{"insertComment": req}]}
    if required_revision_id:
        payload["writeControl"] = {"requiredRevisionId": required_revision_id}
    return payload


def build_reply_comment_requests(
    comment_id: str | None = None,
    content: str = "",
    *,
    suggestion_id: str | None = None,
    action: Literal["RESOLVE", "REOPEN"] | None = None,
    assignee_email: str | None = None,
) -> dict[str, Any]:
    """Build a native Google Docs API v1 AddCommentReplyRequest payload."""
    if bool(comment_id) == bool(suggestion_id):
        raise ValueError("Provide exactly one of comment_id or suggestion_id.")
    if suggestion_id and (action or assignee_email):
        raise ValueError("Google Docs API does not allow resolve/reopen or assignee on suggestion-thread replies.")
    if assignee_email and action:
        raise ValueError("Google Docs API does not allow combining assignee with resolve/reopen.")

    post: dict[str, Any] = {"content": content}
    if action:
        post["commentAction"] = action
    if assignee_email:
        post["assigneeEmail"] = assignee_email

    reply_req: dict[str, Any] = {"post": post}
    if comment_id:
        reply_req["commentId"] = comment_id
    else:
        reply_req["suggestionId"] = suggestion_id
    return {"requests": [{"addCommentReply": reply_req}]}


def build_link_requests(
    target: TextRange,
    url: str,
    *,
    required_revision_id: str | None = None,
) -> dict[str, Any]:
    """Build a batchUpdate payload turning ``target`` into a clickable hyperlink."""
    write_control: dict[str, Any] = {"writeMode": "EDIT"}
    if required_revision_id:
        write_control["requiredRevisionId"] = required_revision_id
    return {
        "requests": [
            {
                "updateTextStyle": {
                    "range": target.to_api_range(),
                    "textStyle": {"link": {"url": url}},
                    "fields": "link",
                }
            }
        ],
        "writeControl": write_control,
    }


def build_reject_suggestion_requests(suggestion_id: str) -> dict[str, Any]:
    """Build a native Google Docs API v1 RejectSuggestionRequest payload."""
    sid = suggestion_id.strip()
    if not sid:
        raise ValueError("suggestion_id must not be empty.")
    return {"requests": [{"rejectSuggestion": {"suggestionId": sid}}]}


def build_delete_suggestion_requests(suggestion_id: str) -> dict[str, Any]:
    """Build a native Google Docs API v1 DeleteSuggestionRequest payload (author-only)."""
    sid = suggestion_id.strip()
    if not sid:
        raise ValueError("suggestion_id must not be empty.")
    return {"requests": [{"deleteSuggestion": {"suggestionId": sid}}]}


def _cell_plain_text(cell: dict[str, Any]) -> str:
    parts: list[str] = []
    for el in cell.get("content", []):
        if "paragraph" in el:
            for pe in el["paragraph"].get("elements", []):
                tr = pe.get("textRun")
                if tr:
                    parts.append(str(tr.get("content", "")))
    return "".join(parts).strip()


def _visual_char_units(text: str) -> float:
    """Estimate Latin-equivalent character units (counting wide CJK/fullwidth chars as 1.75)."""
    units = 0.0
    for ch in text:
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            units += 1.75
        else:
            units += 1.0
    return units


def _cell_longest_paragraph_units(cell: dict[str, Any]) -> float:
    """Measure a cell by its longest single paragraph so short multi-line bullets stay compact."""
    longest = 0.0
    for el in cell.get("content", []):
        if "paragraph" in el:
            para_parts = [str(pe["textRun"].get("content", "")) for pe in el["paragraph"].get("elements", []) if pe.get("textRun")]
            para_text = "".join(para_parts).strip()
            if para_text:
                longest = max(longest, _visual_char_units(para_text))
    return longest


def _table_contains_nested_table(table: dict[str, Any]) -> bool:
    for row in table.get("tableRows", []):
        for cell in row.get("tableCells", []):
            if any("table" in el for el in cell.get("content", [])):
                return True
    return False


def _resolve_paged_width_pt(doc_tab: dict[str, Any]) -> float:
    """Compute printable page width minus margins (fallback: Letter 612 - 72 - 72 = 468 PT)."""
    style = doc_tab.get("documentStyle") if isinstance(doc_tab.get("documentStyle"), dict) else {}
    page_w = float((style.get("pageSize") or {}).get("width", {}).get("magnitude", 612.0))
    margin_l = float((style.get("marginLeft") or {}).get("magnitude", 72.0))
    margin_r = float((style.get("marginRight") or {}).get("magnitude", 72.0))
    usable = page_w - margin_l - margin_r
    return round(usable, 1) if usable >= 150.0 else 468.0


DEFAULT_TARGET_TABLE_WIDTH_PT = 940.0
DEFAULT_MIN_COL_PT = 75.0
DEFAULT_MAX_LABEL_COL_PT = 245.0
_CHAR_WIDTH_PT = 6.2
_HEADER_CHAR_WIDTH_PT = 6.5
_CELL_PADDING_PT = 22.0
_WIDTH_TOLERANCE_PT = 0.15


def _compute_percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct * len(ordered)))
    return float(ordered[min(rank - 1, len(ordered) - 1)])


def _compute_representative_units(values: list[float]) -> float:
    """Return a 90th-percentile visual length that ignores a single outlier in small groups."""
    if not values:
        return 0.0
    ordered = sorted(values)
    # In small tables (3..9 rows), nearest-rank p90 picks the single max; drop the top outlier
    # so one very long name wraps instead of widening the entire label column.
    sample = ordered[:-1] if 3 <= len(ordered) < 10 else ordered
    return _compute_percentile(sample, 0.90)


def _validate_positive_pt(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number of points, got {value!r}.")


def _share_width_by_weight(total_pt: float, weights: list[float], min_col_pt: float) -> list[float]:
    """Split total_pt by weight with every share at least min_col_pt.

    Raising a small share to the minimum takes the difference from the other columns, so the shares
    still sum to total_pt (or to the minimums' sum, if that is more).
    """
    widths = [min_col_pt] * len(weights)
    above_min = list(range(len(weights)))
    while above_min:
        available = total_pt - min_col_pt * (len(weights) - len(above_min))
        weight_sum = sum(weights[i] for i in above_min)
        shares = {i: available * weights[i] / weight_sum for i in above_min}
        still_above = [i for i in above_min if shares[i] > min_col_pt]
        if len(still_above) == len(above_min):
            for i, share in shares.items():
                widths[i] = share
            break
        above_min = still_above
    return widths


def _compute_group_column_widths(
    group_unit_rows: list[list[list[float]]],
    ncols: int,
    *,
    target_width_pt: float,
    min_col_pt: float,
    max_label_col_pt: float,
) -> list[float]:
    """Compute best-fit column widths (PT) shared by one schema group of tables.

    A column is classified as a short/label column when its representative visual length
    fits within ``max_label_col_pt`` and its longest cell is at most twice that limit
    (getting ``max_label_col_pt`` if any cell exceeds the one-line limit, otherwise a
    tight 1-line fit). Long/prose columns share all remaining width up to
    ``target_width_pt`` proportionally to their length.
    """
    label_max_units = max(8.0, (max_label_col_pt - _CELL_PADDING_PT) / _CHAR_WIDTH_PT)
    header_units = [0.0] * ncols
    body_units: list[list[float]] = [[] for _ in range(ncols)]
    for rows in group_unit_rows:
        if not rows:
            continue
        for ci, units in enumerate(rows[0][:ncols]):
            header_units[ci] = max(header_units[ci], units)
        data_rows = rows[1:] if len(rows) > 1 else rows
        for row in data_rows:
            for ci, units in enumerate(row[:ncols]):
                if units > 0:
                    body_units[ci].append(units)

    rep_units = [_compute_representative_units(vals) for vals in body_units]
    max_units = [max(vals, default=0.0) for vals in body_units]
    label_cols: list[int] = []
    prose_cols: list[int] = []
    tight_pts = [min_col_pt] * ncols

    for ci in range(ncols):
        if header_units[ci] == 0.0 and not body_units[ci]:
            tight_pts[ci] = min_col_pt
            label_cols.append(ci)
            continue
        est_pt = max(header_units[ci] * _HEADER_CHAR_WIDTH_PT, rep_units[ci] * _CHAR_WIDTH_PT) + _CELL_PADDING_PT
        if rep_units[ci] <= label_max_units and max_units[ci] <= 2.0 * label_max_units:
            if max_units[ci] > label_max_units:
                tight_pts[ci] = max(min_col_pt, max_label_col_pt)
            else:
                tight_pts[ci] = max(min_col_pt, min(est_pt, max_label_col_pt))
            label_cols.append(ci)
        else:
            tight_pts[ci] = max(min_col_pt, est_pt)
            prose_cols.append(ci)

    widths = [min_col_pt] * ncols
    if label_cols and prose_cols:
        label_sum = sum(tight_pts[ci] for ci in label_cols)
        prose_floor = min_col_pt * len(prose_cols)
        max_label_budget = max(min_col_pt * len(label_cols), target_width_pt - prose_floor)
        if label_sum <= max_label_budget:
            for ci in label_cols:
                widths[ci] = tight_pts[ci]
        else:
            excess_avail = max(0.0, max_label_budget - min_col_pt * len(label_cols))
            excess_want = sum(max(0.0, tight_pts[ci] - min_col_pt) for ci in label_cols)
            for ci in label_cols:
                want = max(0.0, tight_pts[ci] - min_col_pt)
                widths[ci] = min_col_pt + (excess_avail * want / excess_want if excess_want > 0 else 0.0)
        remaining = max(prose_floor, target_width_pt - sum(widths[ci] for ci in label_cols))
        weights = [max(rep_units[ci], max_units[ci] * 0.6, 20.0) ** 0.85 for ci in prose_cols]
        for ci, width in zip(prose_cols, _share_width_by_weight(remaining, weights, min_col_pt), strict=True):
            widths[ci] = width
    elif prose_cols:
        weights = [max(rep_units[ci], max_units[ci] * 0.6, 20.0) ** 0.85 for ci in prose_cols]
        for ci, width in zip(prose_cols, _share_width_by_weight(target_width_pt, weights, min_col_pt), strict=True):
            widths[ci] = width
    else:
        label_sum = sum(tight_pts)
        if label_sum <= target_width_pt:
            widths = list(tight_pts)
        else:
            excess_avail = max(0.0, target_width_pt - min_col_pt * ncols)
            excess_want = sum(max(0.0, w - min_col_pt) for w in tight_pts)
            for ci in range(ncols):
                want = max(0.0, tight_pts[ci] - min_col_pt)
                widths[ci] = min_col_pt + (excess_avail * want / excess_want if excess_want > 0 else 0.0)

    return [round(w, 1) for w in widths]


def plan_table_column_widths(
    raw_doc: dict[str, Any],
    *,
    tab_id: str | None = None,
    tab_id_only: bool = False,
    target_width_pt: float | None = DEFAULT_TARGET_TABLE_WIDTH_PT,
    min_col_pt: float = DEFAULT_MIN_COL_PT,
    max_label_col_pt: float = DEFAULT_MAX_LABEL_COL_PT,
    pageless: bool = True,
) -> dict[str, Any]:
    """Plan consistent best-fit column widths for every top-level table in a tab.

    Tables sharing the same column count and normalized header row receive identical
    widths computed across all rows in the group. Empty columns, jagged rows, and
    nested tables produce ``warnings`` (nested tables are skipped; nothing is deleted).
    Unchanged column widths (within 0.15 PT) are omitted from ``requests``.
    """
    if target_width_pt is not None:
        _validate_positive_pt("target_width_pt", target_width_pt)
    _validate_positive_pt("min_col_pt", min_col_pt)
    _validate_positive_pt("max_label_col_pt", max_label_col_pt)

    doc_tab, resolved_tab = select_tab(raw_doc, tab_id=tab_id, id_only=tab_id_only)
    current_mode = ((doc_tab.get("documentStyle") or {}).get("documentFormat") or {}).get("documentMode")
    effective_pageless = pageless or current_mode == "PAGELESS"
    effective_target_pt = (
        target_width_pt if target_width_pt is not None else (DEFAULT_TARGET_TABLE_WIDTH_PT if effective_pageless else _resolve_paged_width_pt(doc_tab))
    )
    warnings: list[str] = []
    parsed_tables: list[dict[str, Any]] = []
    groups: dict[tuple[int, tuple[str, ...]], list[list[list[float]]]] = {}

    table_index = 0
    for el in doc_tab.get("body", {}).get("content", []):
        if "table" not in el:
            continue
        table = el["table"]
        rows = table.get("tableRows", [])
        if not rows:
            continue
        rows_texts = [[_cell_plain_text(cell) for cell in r.get("tableCells", [])] for r in rows]
        ncols = max((len(r) for r in rows_texts), default=0)
        if ncols <= 0:
            continue
        table_index += 1

        if _table_contains_nested_table(table):
            warnings.append(f"Table {table_index} contains a nested table; skipped to avoid squeezing nested content.")
            continue

        rows_units = [[_cell_longest_paragraph_units(cell) for cell in r.get("tableCells", [])] for r in rows]

        for ri, row_cells in enumerate(rows_texts):
            if len(row_cells) != ncols:
                warnings.append(f"Table {table_index} row {ri + 1} has {len(row_cells)} cell(s), expected {ncols} (jagged row).")

        for ci in range(ncols):
            if all(ci >= len(r) or not r[ci] for r in rows_texts):
                warnings.append(f"Table {table_index} column {ci + 1} is completely empty (not deleted; review or remove manually).")

        header_row = rows_texts[0]
        header_norm = tuple(" ".join(cell.lower().split()) for cell in header_row)
        group_key: tuple[int, tuple[str, ...]] | None = (ncols, header_norm) if len(header_row) == ncols and any(header_norm) else None
        if group_key is not None:
            groups.setdefault(group_key, []).append(rows_units)

        prev_cols = table.get("tableStyle", {}).get("tableColumnProperties", [])[:ncols]
        prev_widths: list[float | None] = []
        prev_fixed: list[bool] = []
        for ci in range(ncols):
            cp = prev_cols[ci] if ci < len(prev_cols) and isinstance(prev_cols[ci], dict) else {}
            w_obj = cp.get("width") if isinstance(cp.get("width"), dict) else {}
            prev_widths.append(float(w_obj["magnitude"]) if "magnitude" in w_obj else None)
            prev_fixed.append(cp.get("widthType") == "FIXED_WIDTH")

        parsed_tables.append(
            {
                "table_index": table_index,
                "start_index": int(el["startIndex"]),
                "header": header_row,
                "rows": len(rows_texts),
                "ncols": ncols,
                "rows_units": rows_units,
                "group_key": group_key,
                "previous_widths_pt": prev_widths,
                "previous_fixed": prev_fixed,
            }
        )

    group_widths: dict[tuple[int, tuple[str, ...]], list[float]] = {
        key: _compute_group_column_widths(
            group_unit_rows,
            key[0],
            target_width_pt=effective_target_pt,
            min_col_pt=min_col_pt,
            max_label_col_pt=max_label_col_pt,
        )
        for key, group_unit_rows in groups.items()
    }

    requests: list[dict[str, Any]] = []
    table_summaries: list[dict[str, Any]] = []
    for item in parsed_tables:
        gkey = item["group_key"]
        widths_pt = (
            group_widths[gkey]
            if gkey is not None
            else _compute_group_column_widths(
                [item["rows_units"]],
                item["ncols"],
                target_width_pt=effective_target_pt,
                min_col_pt=min_col_pt,
                max_label_col_pt=max_label_col_pt,
            )
        )
        start_loc: dict[str, Any] = {"index": item["start_index"]}
        if resolved_tab:
            start_loc["tabId"] = resolved_tab
        table_changed = False
        for ci, width_pt in enumerate(widths_pt):
            prev_w = item["previous_widths_pt"][ci]
            is_same = item["previous_fixed"][ci] and prev_w is not None and abs(prev_w - width_pt) <= _WIDTH_TOLERANCE_PT
            if is_same:
                continue
            table_changed = True
            requests.append(
                {
                    "updateTableColumnProperties": {
                        "tableStartLocation": start_loc,
                        "columnIndices": [ci],
                        "tableColumnProperties": {
                            "widthType": "FIXED_WIDTH",
                            "width": {"magnitude": width_pt, "unit": "PT"},
                        },
                        "fields": "width,widthType",
                    }
                }
            )
        table_summaries.append(
            {
                "table_index": item["table_index"],
                "start_index": item["start_index"],
                "header": item["header"],
                "rows": item["rows"],
                "ncols": item["ncols"],
                "previous_widths_pt": item["previous_widths_pt"],
                "widths_pt": widths_pt,
                "changed": table_changed,
            }
        )

    return {
        "tab_id": resolved_tab,
        "target_width_pt": effective_target_pt,
        "tables": table_summaries,
        "warnings": warnings,
        "requests": requests,
    }


def build_pageless_and_table_width_requests(
    raw_doc: dict[str, Any] | None = None,
    *,
    tab_id: str | None = None,
    tab_id_only: bool = False,
    target_width_pt: float = DEFAULT_TARGET_TABLE_WIDTH_PT,
    min_col_pt: float = DEFAULT_MIN_COL_PT,
    max_label_col_pt: float = DEFAULT_MAX_LABEL_COL_PT,
) -> dict[str, Any]:
    """Build a batchUpdate payload enabling Pageless mode and best-fit wide table columns."""
    doc_style_req: dict[str, Any] = {
        "documentStyle": {"documentFormat": {"documentMode": "PAGELESS"}},
        "fields": "documentFormat",
    }
    if tab_id:
        doc_style_req["tabId"] = tab_id
    requests: list[dict[str, Any]] = [{"updateDocumentStyle": doc_style_req}]

    if raw_doc is None:
        return {"requests": requests}

    plan = plan_table_column_widths(
        raw_doc,
        tab_id=tab_id,
        tab_id_only=tab_id_only,
        target_width_pt=target_width_pt,
        min_col_pt=min_col_pt,
        max_label_col_pt=max_label_col_pt,
        pageless=True,
    )
    if plan["tab_id"]:
        doc_style_req["tabId"] = plan["tab_id"]
    requests.extend(plan["requests"])
    return {"requests": requests}


def _supports_safe_dir_fd() -> bool:
    # Note: CPython omits `os.replace` from `os.supports_dir_fd` on macOS even though
    # `os.replace(..., src_dir_fd=..., dst_dir_fd=...)` works via POSIX `renameat`.
    return (
        os.name == "posix"
        and os.open in os.supports_dir_fd
        and os.link in os.supports_dir_fd
        and os.unlink in os.supports_dir_fd
        and os.mkdir in os.supports_dir_fd
    )


_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
# Rendering-safe CommonMark punctuation escapes emitted by Google Docs Markdown export.
# Excludes `<`, `>` (would create hidden HTML), `*` (would create emphasis/bullets),
# and `|` on table rows (would break table columns). Line-start block markers (`\#`, `\- `,
# `\+ `, `1\. `) are also preserved so unescaping never turns prose into headings or lists.
_SAFE_UNESCAPE_CHARS = frozenset(r"\#-.[]_~+!={}()")
_SAFE_UNESCAPE_CHARS_NON_TABLE = _SAFE_UNESCAPE_CHARS | frozenset("|")
_LINE_START_ORDERED_LIST_RE = re.compile(r"^ {0,3}\d+$")


def _unescape_prose_segment(
    segment: str,
    *,
    at_line_start: bool,
    allowed_chars: frozenset[str],
    prefix_so_far: str,
) -> str:
    out: list[str] = []
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if ch == "\\" and i + 1 < n and segment[i + 1] in allowed_chars:
            nxt = segment[i + 1]
            before = prefix_so_far + "".join(out)
            is_line_lead = at_line_start and not before.strip()
            # Keep line-start block syntax escaped so prose never renders as headings or lists.
            if is_line_lead and nxt == "#":
                out.append("\\#")
                i += 2
                continue
            if is_line_lead and nxt in ("-", "+") and (i + 2 == n or segment[i + 2].isspace()):
                out.append(f"\\{nxt}")
                i += 2
                continue
            if at_line_start and nxt == "." and _LINE_START_ORDERED_LIST_RE.match(before) and (i + 2 == n or segment[i + 2].isspace()):
                out.append("\\.")
                i += 2
                continue
            out.append(nxt)
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _unescape_markdown_line(line: str, *, is_table_row: bool) -> str:
    """Unescape prose on one line while skipping inline backtick code spans and escaped backticks."""
    allowed = _SAFE_UNESCAPE_CHARS if is_table_row else _SAFE_UNESCAPE_CHARS_NON_TABLE
    out: list[str] = []
    prose_start = 0
    i = 0
    n = len(line)
    while i < n:
        # Skip escaped backticks (`\` + `` ` ``) so they never open an inline code span.
        if line[i] == "\\" and i + 1 < n and line[i + 1] == "`":
            i += 2
            continue
        if line[i] == "`":
            tick_end = i
            while tick_end < n and line[tick_end] == "`":
                tick_end += 1
            delim = line[i:tick_end]
            # Find matching closing run of the exact same length.
            search = tick_end
            close_start = -1
            while search < n:
                pos = line.find(delim, search)
                if pos == -1:
                    break
                after = pos + len(delim)
                before_is_tick = pos > tick_end and line[pos - 1] == "`"
                after_is_tick = after < n and line[after] == "`"
                if not before_is_tick and not after_is_tick:
                    close_start = pos
                    break
                search = pos + 1
            if close_start != -1:
                if i > prose_start:
                    out.append(
                        _unescape_prose_segment(
                            line[prose_start:i],
                            at_line_start=(prose_start == 0),
                            allowed_chars=allowed,
                            prefix_so_far="".join(out),
                        )
                    )
                code_end = close_start + len(delim)
                out.append(line[i:code_end])
                i = code_end
                prose_start = code_end
                continue
            i = tick_end
            continue
        i += 1

    if prose_start < n:
        out.append(
            _unescape_prose_segment(
                line[prose_start:n],
                at_line_start=(prose_start == 0),
                allowed_chars=allowed,
                prefix_so_far="".join(out),
            )
        )
    return "".join(out)


def unescape_google_markdown(markdown: str) -> str:
    """Strip rendering-safe Google Docs Markdown export backslash escapes from prose.

    Unescapes mid-line command/ID/tag punctuation (``\\--``, ``\\~/``, ``\\#``, ``\\_``,
    ``\\.``, ``\\[``, ``\\]``, etc.) while preserving Markdown rendering: fenced code blocks
    (respecting fence character and length), inline code spans (ignoring escaped ``\\```),
    ``\\<``/``\\>`` (no hidden HTML), ``\\*`` (no accidental emphasis), line-start ``\\#`` /
    ``\\- `` / ``1\\. `` (no accidental headings or lists), non-punctuation escapes like
    ``\\n``, and escaped table pipes (``\\|``) on Markdown table rows.
    """
    out_lines: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    for raw_line in markdown.splitlines(keepends=True):
        if fence_char is None:
            m_open = _FENCE_OPEN_RE.match(raw_line)
            if m_open:
                marker = m_open.group(1)
                fence_char = marker[0]
                fence_len = len(marker)
                out_lines.append(raw_line)
                continue
        else:
            stripped = raw_line.strip()
            if len(stripped) >= fence_len and set(stripped) == {fence_char} and len(raw_line) - len(raw_line.lstrip(" ")) <= 3:
                fence_char = None
                fence_len = 0
            out_lines.append(raw_line)
            continue

        line_stripped = raw_line.strip()
        is_table_row = len(line_stripped) >= 3 and line_stripped.startswith("|") and line_stripped.endswith("|") and line_stripped.count("|") >= 2
        out_lines.append(_unescape_markdown_line(raw_line, is_table_row=is_table_row))

    return "".join(out_lines)


def _validate_contained_relative_parts(output_path: str | Path, allowed_dir: str | Path) -> tuple[Path, tuple[str, ...]]:
    if not _supports_safe_dir_fd():
        raise RuntimeError(
            "Contained MCP file export requires POSIX dir_fd support (not available on this OS). Omit output_path to return Markdown inline instead."
        )
    root = Path(allowed_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Configured export directory does not exist: {root}")
    raw = Path(output_path).expanduser()
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        rel = candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Export path {output_path!r} escapes configured export directory {root}.") from exc
    if not rel.parts:
        raise ValueError(f"Export path {output_path!r} cannot target the export root directory itself.")
    return root, rel.parts


def _write_contained_file(
    root: Path,
    rel_parts: tuple[str, ...],
    content: str,
    *,
    overwrite: bool,
) -> Path:
    """Safely write ``content`` inside ``root`` via dir_fd + O_NOFOLLOW + 0600 temp-file staging."""
    dir_flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        dir_flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        dir_flags |= os.O_NOFOLLOW

    current_fd = os.open(root, dir_flags)
    try:
        for segment in rel_parts[:-1]:
            try:
                os.mkdir(segment, 0o700, dir_fd=current_fd)
            except FileExistsError:
                pass
            next_fd = os.open(segment, dir_flags, dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd

        filename = rel_parts[-1]
        data = content.encode()
        tmp_name = f".nn-gdocs-{uuid.uuid4().hex}.tmp"
        tmp_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            tmp_flags |= os.O_NOFOLLOW

        tmp_fd = os.open(tmp_name, tmp_flags, 0o600, dir_fd=current_fd)
        try:
            with os.fdopen(tmp_fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
                if hasattr(os, "fchmod"):
                    os.fchmod(fh.fileno(), 0o600)

            if not overwrite:
                try:
                    os.link(tmp_name, filename, src_dir_fd=current_fd, dst_dir_fd=current_fd)
                except FileExistsError as exc:
                    raise ExportTargetExistsError(
                        f"Refusing to overwrite existing file at {root.joinpath(*rel_parts)}. Pass overwrite=True to replace it."
                    ) from exc
                except OSError as exc:
                    # SMB/CIFS/exFAT/FUSE mounts often reject linkat(); fall back to atomic O_EXCL + O_NOFOLLOW.
                    if exc.errno not in (errno.EOPNOTSUPP, errno.ENOTSUP, errno.EPERM, errno.EINVAL):
                        raise
                    os.unlink(tmp_name, dir_fd=current_fd)
                    try:
                        direct_fd = os.open(filename, tmp_flags, 0o600, dir_fd=current_fd)
                    except FileExistsError as exists_exc:
                        raise ExportTargetExistsError(
                            f"Refusing to overwrite existing file at {root.joinpath(*rel_parts)}. Pass overwrite=True to replace it."
                        ) from exists_exc
                    direct_stat = os.fstat(direct_fd)
                    try:
                        with os.fdopen(direct_fd, "wb") as direct_fh:
                            direct_fh.write(data)
                            direct_fh.flush()
                            os.fsync(direct_fh.fileno())
                            if hasattr(os, "fchmod"):
                                os.fchmod(direct_fh.fileno(), 0o600)
                    except Exception:
                        try:
                            cur_stat = os.lstat(filename, dir_fd=current_fd)
                            if cur_stat.st_dev == direct_stat.st_dev and cur_stat.st_ino == direct_stat.st_ino:
                                os.unlink(filename, dir_fd=current_fd)
                        except OSError:
                            pass
                        raise
                else:
                    os.unlink(tmp_name, dir_fd=current_fd)
            else:
                os.replace(tmp_name, filename, src_dir_fd=current_fd, dst_dir_fd=current_fd)
        except Exception:
            try:
                os.unlink(tmp_name, dir_fd=current_fd)
            except OSError:
                pass
            raise
    finally:
        os.close(current_fd)

    return root.joinpath(*rel_parts)


def _is_revision_mismatch_response(resp: httpx.Response) -> bool:
    """Return True when Google Docs API returns HTTP 400 for a stale requiredRevisionId.

    Live Docs API v1 returns HTTP 400 with ``status="INVALID_ARGUMENT"`` and message
    ``"The required revision ID '...' does not match the latest revision."``; we also match
    ``status="FAILED_PRECONDITION"`` for backwards compatibility with mocks/older surfaces.
    """
    if resp.status_code != 400:
        return False
    try:
        payload = resp.json()
    except ValueError:
        return False
    err = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(err, dict):
        return False
    status = str(err.get("status") or "")
    msg = str(err.get("message") or "").lower()
    if status == "FAILED_PRECONDITION":
        return "revision" in msg
    return "required revision id" in msg and "does not match" in msg


def _is_precondition_refusal(resp: httpx.Response) -> bool:
    """Return True for HTTP 400 FAILED_PRECONDITION, which is how Google refuses an insert into a full doc."""
    if resp.status_code != 400:
        return False
    try:
        payload = resp.json()
    except ValueError:
        return False
    err = payload.get("error") if isinstance(payload, dict) else None
    return isinstance(err, dict) and err.get("status") == "FAILED_PRECONDITION"


def _looks_like_drive_id(text: str) -> bool:
    """True for a long mix of capitals and digits, which every Drive ID is and no NN doc title is."""
    return len(text) >= DRIVE_ID_MIN_LENGTH and any(c.isupper() for c in text) and any(c.isdigit() for c in text)


class GoogleDocsClient:
    """HTTP client for Google Docs v1 + Drive v3 authenticated as one named agent."""

    def __init__(
        self,
        account: str | None = None,
        *,
        http_client: httpx.Client | None = None,
        force_refresh: bool = False,
    ) -> None:
        self.account = resolve_account(account)
        self._creds = load_credentials(self.account, force_refresh=force_refresh)
        self._owns_http = http_client is None
        self._http = http_client or httpx.Client(timeout=30.0)

    def close(self) -> None:
        """Close the underlying httpx.Client if owned by this GoogleDocsClient."""
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        if getattr(self._creds, "valid", True) is False:
            self._creds = load_credentials(self.account)
        return {"Authorization": f"Bearer {self._creds.token}"}

    def _request(self, method: str, url: str, *, operation: str, map_revision_conflict: bool = False, **kwargs: Any) -> dict[str, Any]:
        headers = {**self._headers(), **kwargs.pop("headers", {})}
        resp = self._http.request(method, url, headers=headers, **kwargs)
        if resp.status_code == 404:
            raise ApiNotFoundError(
                f"{_safe_api_error_message(operation, resp)} "
                "(Note: Google also returns 404 when the signed-in account has no access, e.g. wrong -a / --account.)"
            )
        if map_revision_conflict and _is_revision_mismatch_response(resp):
            raise RevisionConflictError(f"Revision changed during {operation} (HTTP 400); re-read the document before retrying.")
        if _is_precondition_refusal(resp):
            raise ApiPreconditionError(_safe_api_error_message(operation, resp))
        if resp.status_code >= 400:
            raise RuntimeError(_safe_api_error_message(operation, resp))
        return resp.json() if resp.content else {}

    def _request_text(self, method: str, url: str, *, operation: str, **kwargs: Any) -> str:
        headers = {**self._headers(), **kwargs.pop("headers", {})}
        resp = self._http.request(method, url, headers=headers, **kwargs)
        if resp.status_code == 404:
            raise ApiNotFoundError(
                f"{_safe_api_error_message(operation, resp)} "
                "(Note: Google also returns 404 when the signed-in account has no access, e.g. wrong -a / --account.)"
            )
        if resp.status_code >= 400:
            raise RuntimeError(_safe_api_error_message(operation, resp))
        return resp.text

    def _resolve_doc_and_tab(self, doc_id_or_url: str, tab_id: str | None) -> tuple[str, str | None, bool]:
        doc_id, url_tab = extract_doc_and_tab(doc_id_or_url)
        if tab_id is not None:
            if not tab_id.strip():
                raise ValueError("Tab selector must not be empty.")
            return doc_id, tab_id, False
        if url_tab is not None:
            return doc_id, url_tab, True
        return doc_id, None, False

    def export_markdown(
        self,
        doc_id_or_url: str,
        *,
        output_path: str | Path | None = None,
        allowed_dir: str | Path | None = None,
        overwrite: bool = True,
        unescape: bool = False,
        tab_id: str | None = None,
        drive_export: bool = False,
        pending_suggestions: Literal["exclude", "apply"] = "exclude",
    ) -> dict[str, Any]:
        """Export a Google Doc to Markdown.

        By default (``drive_export=False``, ``pending_suggestions="exclude"``), fetches the
        document through Docs API v1 with ``suggestionsViewMode=PREVIEW_WITHOUT_SUGGESTIONS``
        so only already-accepted text is exported. Pass ``pending_suggestions="apply"`` to
        export via ``PREVIEW_SUGGESTIONS_ACCEPTED`` with every pending suggestion cleanly
        applied (recording ``applied_suggestion_ids`` from the selected tab in the result JSON).
        Pass ``drive_export=True`` for legacy Drive API v3 raw ``text/markdown`` export.

        Raises ``ValueError`` if incompatible flags are combined:
        - ``pending_suggestions`` is not ``"exclude"`` or ``"apply"``;
        - ``drive_export=True`` with ``tab_id``, a ``?tab=`` URL, or ``pending_suggestions="apply"``;
        - ``unescape=True`` without ``drive_export=True``.
        """
        if pending_suggestions not in ("exclude", "apply"):
            raise ValueError(f"Invalid pending_suggestions {pending_suggestions!r}; expected 'exclude' or 'apply'.")
        _, url_tab = extract_doc_and_tab(doc_id_or_url)
        if drive_export and (tab_id is not None or url_tab is not None):
            raise ValueError("Cannot combine drive_export (--drive-export) with tab_id (--tab) or a ?tab= URL; Drive export always exports the whole document.")
        if drive_export and pending_suggestions != "exclude":
            raise ValueError(
                "Cannot combine drive_export (--drive-export) with pending_suggestions='apply' (--pending-suggestions apply); "
                "Drive export does not support Docs API suggestionsViewMode."
            )
        if unescape and not drive_export:
            raise ValueError("Cannot use unescape (--unescape) without drive_export (--drive-export); Docs API export does not emit Drive backslash escapes.")

        doc_id, effective_tab, tab_id_only = self._resolve_doc_and_tab(doc_id_or_url, tab_id)
        validated_root_and_parts: tuple[Path, tuple[str, ...]] | None = None
        if output_path is not None and allowed_dir is not None:
            validated_root_and_parts = _validate_contained_relative_parts(output_path, allowed_dir)

        extra_fields: dict[str, Any] = {}
        if drive_export:
            markdown = self._request_text(
                "GET",
                f"{DRIVE_API}/{doc_id}/export",
                operation="drive.files.export",
                params={"mimeType": "text/markdown"},
            )
            if unescape:
                markdown = unescape_google_markdown(markdown)
            export_mode = "drive_markdown"
        else:
            view_mode = "PREVIEW_SUGGESTIONS_ACCEPTED" if pending_suggestions == "apply" else "PREVIEW_WITHOUT_SUGGESTIONS"
            raw = self.get_raw_doc(
                doc_id,
                include_comments=False,
                suggestions_view_mode=view_mode,
            )
            applied_suggestion_ids: list[str] | None = None
            revision_unverified = False
            if pending_suggestions == "apply":
                raw_inline = self.get_raw_doc(
                    doc_id,
                    include_comments=False,
                    suggestions_view_mode="SUGGESTIONS_INLINE",
                )
                if raw.get("revisionId") != raw_inline.get("revisionId"):
                    # Retry once on concurrent edit between the applied preview and inline reads.
                    raw = self.get_raw_doc(
                        doc_id,
                        include_comments=False,
                        suggestions_view_mode=view_mode,
                    )
                    raw_inline = self.get_raw_doc(
                        doc_id,
                        include_comments=False,
                        suggestions_view_mode="SUGGESTIONS_INLINE",
                    )
                    if raw.get("revisionId") != raw_inline.get("revisionId"):
                        raise RevisionConflictError(
                            f"Document revision changed between PREVIEW_SUGGESTIONS_ACCEPTED ({raw.get('revisionId')!r}) "
                            f"and SUGGESTIONS_INLINE ({raw_inline.get('revisionId')!r}) reads; retry export."
                        )
                revision_unverified = raw.get("revisionId") is None or raw_inline.get("revisionId") is None
                applied_suggestion_ids = collect_tab_suggestion_ids(
                    raw_inline,
                    tab_id=effective_tab,
                    tab_id_only=tab_id_only,
                )
            rendered = render_accepted_markdown(raw, tab_id=effective_tab, tab_id_only=tab_id_only)
            markdown = rendered.markdown
            export_mode = "docs_suggestions_applied" if pending_suggestions == "apply" else "docs_accepted"
            extra_fields["pending_suggestions"] = pending_suggestions
            extra_fields["tab_id"] = rendered.tab_id
            extra_fields["tab_count"] = rendered.tab_count
            extra_fields["dropped_elements"] = rendered.dropped_elements
            if applied_suggestion_ids is not None:
                extra_fields["applied_suggestion_ids"] = applied_suggestion_ids
            warnings: list[str] = []
            if revision_unverified:
                warnings.append(
                    "Revision not verified between PREVIEW_SUGGESTIONS_ACCEPTED and SUGGESTIONS_INLINE reads "
                    "(Docs API omitted revisionId, e.g. commenter-only access)."
                )
            if rendered.skipped_tabs:
                extra_fields["skipped_tabs"] = rendered.skipped_tabs
                warnings.append(
                    f"Exported tab {rendered.tab_id!r} (1 of {rendered.tab_count} tabs); "
                    f"skipped {len(rendered.skipped_tabs)} other tab(s). Pass --tab to export another tab."
                )
            if rendered.dropped_elements:
                parts = [f"{k}={v}" for k, v in sorted(rendered.dropped_elements.items())]
                warnings.append(f"Dropped non-Markdown element(s): {', '.join(parts)}.")
            if warnings:
                extra_fields["warnings"] = warnings

        result: dict[str, Any] = {
            "output_state": "ok",
            "document_id": doc_id,
            "url": doc_url(doc_id),
            "export_mode": export_mode,
            **extra_fields,
            "bytes": len(markdown.encode()),
        }
        if output_path is not None:
            if validated_root_and_parts is not None:
                root, rel_parts = validated_root_and_parts
                written = _write_contained_file(root, rel_parts, markdown, overwrite=overwrite)
            else:
                dest = Path(output_path).expanduser()
                dest.parent.mkdir(parents=True, exist_ok=True)
                data = markdown.encode("utf-8")
                if not overwrite:
                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
                    if hasattr(os, "O_NOFOLLOW"):
                        flags |= os.O_NOFOLLOW
                    try:
                        fd = os.open(dest, flags, 0o600)
                    except FileExistsError as exc:
                        raise ExportTargetExistsError(f"Refusing to overwrite existing file at {dest}. Pass overwrite=True to replace it.") from exc
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(data)
                        fh.flush()
                        os.fsync(fh.fileno())
                else:
                    tmp_dest = dest.parent / f".nn-gdocs-{uuid.uuid4().hex}.tmp"
                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
                    if hasattr(os, "O_NOFOLLOW"):
                        flags |= os.O_NOFOLLOW
                    fd = os.open(tmp_dest, flags, 0o600)
                    try:
                        with os.fdopen(fd, "wb") as fh:
                            fh.write(data)
                            fh.flush()
                            os.fsync(fh.fileno())
                        os.replace(tmp_dest, dest)
                    except Exception:
                        try:
                            tmp_dest.unlink(missing_ok=True)
                        except OSError:
                            pass
                        raise
                written = dest
            result["output_path"] = str(written)
        else:
            result["markdown"] = markdown
        return result

    def whoami(self) -> dict[str, Any]:
        """Return the authenticated Google email and profile for this account."""
        info = self._request("GET", USERINFO_API, operation="oauth2.userinfo")
        return {
            "output_state": "ok",
            "account": self.account,
            "email": info.get("email"),
            "name": info.get("name"),
        }

    def get_drive_user_identity(self) -> dict[str, Any]:
        """Return the authenticated Drive user's displayName, emailAddress, and permissionId."""
        data = self._request(
            "GET",
            "https://www.googleapis.com/drive/v3/about",
            operation="drive.about.get",
            params={"fields": "user(displayName,emailAddress,permissionId)"},
        )
        user = data.get("user") if isinstance(data, dict) else None
        user = user if isinstance(user, dict) else {}
        return {
            "account": self.account,
            "display_name": user.get("displayName"),
            "email": user.get("emailAddress"),
            "permission_id": user.get("permissionId"),
        }

    def probe_file_version(self, doc_id_or_url: str) -> dict[str, Any]:
        """Lightweight Drive metadata probe returning version, modifiedTime, and lastModifyingUser."""
        doc_id = extract_doc_id(doc_id_or_url)
        data = self._request(
            "GET",
            f"{DRIVE_API}/{doc_id}",
            operation="drive.files.get(version)",
            params={
                "fields": "id,name,version,modifiedTime,lastModifyingUser(displayName,emailAddress,permissionId)",
                "supportsAllDrives": "true",
            },
        )
        user = data.get("lastModifyingUser") if isinstance(data.get("lastModifyingUser"), dict) else {}
        return {
            "document_id": data.get("id") or doc_id,
            "name": data.get("name"),
            "version": str(data["version"]) if data.get("version") is not None else None,
            "modified_time": data.get("modifiedTime"),
            "last_modifying_user": {
                "display_name": user.get("displayName"),
                "email": user.get("emailAddress"),
                "permission_id": user.get("permissionId"),
            },
        }

    def list_comments_since(
        self,
        doc_id_or_url: str,
        *,
        start_modified_time: str | None = None,
        page_size: int = 100,
    ) -> list[dict[str, Any]]:
        """List non-deleted Drive comments (and replies) modified at or after ``start_modified_time``."""
        doc_id = extract_doc_id(doc_id_or_url)
        comments: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "includeDeleted": "false",
                "pageSize": page_size,
                "fields": (
                    "nextPageToken,comments(id,createdTime,modifiedTime,resolved,deleted,"
                    "quotedFileContent/value,author(displayName,emailAddress,permissionId,me),"
                    "content,replies(id,createdTime,modifiedTime,deleted,action,"
                    "author(displayName,emailAddress,permissionId,me),content))"
                ),
            }
            if start_modified_time:
                params["startModifiedTime"] = start_modified_time
            if page_token:
                params["pageToken"] = page_token
            data = self._request(
                "GET",
                f"{DRIVE_API}/{doc_id}/comments",
                operation="drive.comments.list",
                params=params,
            )
            comments.extend(data.get("comments") or [])
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return comments

    def probe_doc(
        self,
        doc_id_or_url: str,
        *,
        since_modified_time: str | None = None,
        include_comments: bool = False,
    ) -> dict[str, Any]:
        """Single-shot lightweight probe returning Drive version metadata and optional recent comments.

        Comments are fetched only when ``since_modified_time`` is provided or ``include_comments=True``,
        so default metadata probes stay tiny and never dump every comment into agent context.
        """
        meta = self.probe_file_version(doc_id_or_url)
        result: dict[str, Any] = {
            "output_state": "ok",
            **meta,
            "url": doc_url(str(meta["document_id"])),
        }
        if since_modified_time is not None or include_comments:
            result["comments"] = self.list_comments_since(doc_id_or_url, start_modified_time=since_modified_time)
        return result

    def list_folder(self, folder_id_or_url: str, *, page_size: int = 100) -> list[dict[str, Any]]:
        """List all non-trashed files in a Drive folder and every folder below it, newest first.

        Each file gets ``folder``, its path below the listed folder ("" at the top, ``merge/docs`` deeper).
        Folders themselves are not listed.
        """
        paths = {extract_folder_id(folder_id_or_url): ""}
        level = list(paths)
        files: list[dict[str, Any]] = []
        while level:
            next_level: list[str] = []
            for start in range(0, len(level), FOLDERS_PER_LIST_QUERY):
                batch = level[start : start + FOLDERS_PER_LIST_QUERY]
                for item in self._list_folder_children(batch, page_size):
                    parent = next((p for p in item.pop("parents", []) if p in batch), batch[0])
                    if item.get("mimeType") != GOOGLE_FOLDER_MIME_TYPE:
                        files.append({**item, "folder": paths[parent]})
                    elif item["id"] not in paths:
                        paths[item["id"]] = f"{paths[parent]}/{item['name']}".lstrip("/")
                        next_level.append(item["id"])
            level = next_level
        return sorted(files, key=lambda f: f.get("modifiedTime", ""), reverse=True)

    def _list_folder_children(self, folder_ids: list[str], page_size: int) -> list[dict[str, Any]]:
        """Every non-trashed file and folder directly inside any of ``folder_ids`` (paginated)."""
        parents = " or ".join(f"'{folder_id}' in parents" for folder_id in folder_ids)
        params: dict[str, Any] = {
            "q": f"({parents}) and trashed = false",
            "fields": "nextPageToken,files(id,name,mimeType,modifiedTime,webViewLink,parents)",
            "orderBy": "modifiedTime desc",
            "pageSize": page_size,
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        children: list[dict[str, Any]] = []
        while True:
            data = self._request("GET", DRIVE_API, operation="drive.files.list", params=params)
            children.extend(data.get("files", []))
            if not data.get("nextPageToken"):
                return children
            params = {**params, "pageToken": data["nextPageToken"]}

    def resolve_doc_title(self, doc_id_or_url: str, folder_id_or_url: str | None) -> tuple[str, str | None]:
        """Return ``(doc ID or URL, title it was resolved from)`` for a read.

        A doc ID or URL passes through untouched, with no Drive call. Anything else is taken as a doc's exact
        title and looked up among the Google Docs in ``folder_id_or_url`` (the NN folder) and the folders below it;
        no match or more than one is refused, so a read never lands on a guess. Snake_case titles such as
        ``merge__hld`` use only characters an ID may hold, so plain text counts as an ID only if it also looks
        like one (_looks_like_drive_id), or if there is no folder to look titles up in.
        """
        try:
            extract_doc_and_tab(doc_id_or_url)
            if not folder_id_or_url or "/" in doc_id_or_url or _looks_like_drive_id(doc_id_or_url.strip()):
                return doc_id_or_url, None
        except ValueError:
            if "://" in doc_id_or_url or "docs.google.com" in doc_id_or_url:
                raise  # A malformed URL keeps its own error; only plain text is looked up as a title.
        title = doc_id_or_url.strip()
        if not folder_id_or_url:
            raise ValueError(f"Invalid Google Doc ID or URL: {doc_id_or_url!r}. To read a doc by its exact title, set NN_GDOCS_DEFAULT_FOLDER.")
        docs = [f for f in self.list_folder(folder_id_or_url) if f.get("mimeType") == GOOGLE_DOC_MIME_TYPE and f.get("name") == title]
        if not docs:
            raise TargetNotFoundError(
                f"{title!r} is not a doc ID or URL, and no Google Doc in the NN folder has exactly that title. "
                "Pass a doc ID or URL; list-folder (MCP gdocs_list_folder) lists the folder's titles and IDs."
            )
        if len(docs) > 1:
            ids = ", ".join(f["id"] for f in docs)
            raise ValueError(f"{len(docs)} Google Docs in the NN folder are titled {title!r} ({ids}); pass the ID of the one you mean.")
        return docs[0]["id"], title

    def get_raw_doc(
        self,
        doc_id_or_url: str,
        *,
        include_comments: bool = True,
        suggestions_view_mode: str = "SUGGESTIONS_INLINE",
    ) -> dict[str, Any]:
        """Fetch raw Google Doc JSON including tabs, suggestions view mode, and optional comments."""
        doc_id = extract_doc_id(doc_id_or_url)
        params: dict[str, str] = {
            "suggestionsViewMode": suggestions_view_mode,
            "includeTabsContent": "true",
        }
        if include_comments:
            params["commentsViewMode"] = "COMMENTS_VIEW_MODE_INCLUDED"
        return self._request("GET", f"{DOCS_API}/{doc_id}", operation="docs.documents.get", params=params)

    def read_doc(self, doc_id_or_url: str, *, tab_id: str | None = None) -> dict[str, Any]:
        """Read a Google Doc and return text, inline suggestions, links, comments, and threads."""
        doc_id, effective_tab, tab_id_only = self._resolve_doc_and_tab(doc_id_or_url, tab_id)
        raw = self.get_raw_doc(doc_id, include_comments=True)
        out = render_document_markdown(raw, tab_id=effective_tab, tab_id_only=tab_id_only)
        out["output_state"] = "ok"
        out["url"] = doc_url(str(out["document_id"]))
        return out

    def create_doc(
        self,
        title: str,
        *,
        folder_id_or_url: str | None = None,
        markdown: str | None = None,
        pageless: bool = True,
    ) -> dict[str, Any]:
        """Create a Google Doc (optionally seeded from Markdown and formatted Pageless with wide tables)."""
        metadata: dict[str, Any] = {
            "name": title,
            "mimeType": "application/vnd.google-apps.document",
        }
        if folder_id_or_url:
            metadata["parents"] = [extract_folder_id(folder_id_or_url)]

        if markdown is not None:
            boundary = f"nn_gdocs_{uuid.uuid4().hex}"
            body = (
                f"--{boundary}\r\n"
                "Content-Type: application/json; charset=UTF-8\r\n\r\n"
                f"{json.dumps(metadata)}\r\n"
                f"--{boundary}\r\n"
                "Content-Type: text/markdown; charset=UTF-8\r\n\r\n"
                f"{markdown}\r\n"
                f"--{boundary}--\r\n"
            ).encode()
            created = self._request(
                "POST",
                DRIVE_UPLOAD_API,
                operation="drive.files.create",
                params={
                    "uploadType": "multipart",
                    "fields": "id,name,webViewLink",
                    "supportsAllDrives": "true",
                },
                headers={"Content-Type": f"multipart/related; boundary={boundary}"},
                content=body,
            )
        else:
            created = self._request(
                "POST",
                DRIVE_API,
                operation="drive.files.create",
                params={"fields": "id,name,webViewLink", "supportsAllDrives": "true"},
                json=metadata,
            )

        doc_id = created["id"]
        created_url = doc_url(doc_id)
        table_warnings: list[str] = []
        if pageless or markdown:
            try:
                raw_doc = self.get_raw_doc(doc_id, include_comments=False) if markdown else None
                requests: list[dict[str, Any]] = []
                if raw_doc is not None:
                    # Markdown import makes "-" glyph bullets with no space between items.
                    requests.extend(build_list_restyle_requests(raw_doc))
                    requests.extend(build_list_spacing_requests(raw_doc))
                if pageless and raw_doc is not None:
                    plan = plan_table_column_widths(raw_doc, pageless=True)
                    table_warnings = plan["warnings"]
                    doc_style_req: dict[str, Any] = {
                        "documentStyle": {"documentFormat": {"documentMode": "PAGELESS"}},
                        "fields": "documentFormat",
                    }
                    if plan["tab_id"]:
                        doc_style_req["tabId"] = plan["tab_id"]
                    requests = [{"updateDocumentStyle": doc_style_req}, *plan["requests"], *requests]
                elif pageless:
                    requests = build_pageless_and_table_width_requests(None)["requests"]
                if requests:
                    self.batch_update(doc_id, {"requests": requests})
            except (RuntimeError, ValueError, httpx.HTTPError) as exc:
                raise RuntimeError(
                    f"Created Google Doc {doc_id} ({created_url}), but failed to apply "
                    f"Pageless/table/list formatting (do not retry create blindly or you will create a duplicate): {exc}"
                ) from exc

        result: dict[str, Any] = {
            "output_state": "ok",
            "changed": True,
            "document_id": doc_id,
            "title": created.get("name", title),
            "url": created_url,
            "pageless": pageless,
        }
        if table_warnings:
            result["table_warnings"] = table_warnings
        return result

    def batch_update(self, doc_id_or_url: str, payload: dict[str, Any], *, map_revision_conflict: bool = False) -> WriteResult:
        """Send a raw documents.batchUpdate payload and fail loudly on partial comment/suggestion errors."""
        doc_id = extract_doc_id(doc_id_or_url)
        req_wc = payload.get("writeControl")
        if isinstance(req_wc, dict) and req_wc.get("writeMode"):
            write_mode = str(req_wc["writeMode"])
        elif all(isinstance(r, dict) and ("insertComment" in r or "addCommentReply" in r) for r in (payload.get("requests") or [])) and (
            payload.get("requests") or []
        ):
            write_mode = "COMMENT"
        else:
            write_mode = "EDIT"
        resp = self._request(
            "POST",
            f"{DOCS_API}/{doc_id}:batchUpdate",
            operation="docs.documents.batchUpdate",
            map_revision_conflict=map_revision_conflict,
            json=payload,
        )
        comment_state = resp.get("commentUpdateState")
        if comment_state == "ALL_FAILED_UNKNOWN_REASON":
            extra = " Re-read the document before retrying because the text change may have already committed." if write_mode == "SUGGEST" else ""
            raise RuntimeError(f"Google Docs batchUpdate on {doc_id} returned partial failure (commentUpdateState={comment_state}).{extra}")
        resp_wc = resp.get("writeControl")
        rev_id = resp_wc.get("requiredRevisionId") if isinstance(resp_wc, dict) else None
        return WriteResult(
            document_id=doc_id,
            url=doc_url(doc_id),
            write_mode=write_mode,
            revision_id=rev_id,
            comment_update_state=comment_state,
            replies=resp.get("replies", []),
        )

    def replace_text(
        self,
        doc_id_or_url: str,
        *,
        find: str,
        replace: str,
        write_mode: RequestedWriteMode = "SUGGEST",
        occurrence: int = 1,
        tab_id: str | None = None,
        preserve_link: bool = True,
        dry_run: bool = False,
    ) -> WriteResult:
        """Replace text either as a native Suggested Edit (default) or direct Edit."""
        doc_id, effective_tab, tab_id_only = self._resolve_doc_and_tab(doc_id_or_url, tab_id)
        raw = self.get_raw_doc(doc_id, include_comments=False)
        write_mode, mode_reason = _pick_write_mode(raw, write_mode, effective_tab, tab_id_only)
        target = find_text_range(
            raw,
            find,
            occurrence=occurrence,
            tab_id=effective_tab,
            tab_id_only=tab_id_only,
            skip_suggested_insertions=(write_mode == "EDIT"),
        )
        payload = build_replace_requests(
            target,
            replace,
            write_mode=write_mode,
            required_revision_id=raw.get("revisionId"),
            preserve_link=preserve_link,
            at_paragraph_start=paragraph_at(raw, target.start_index, tab_id=effective_tab, tab_id_only=tab_id_only).at_start,
            at_paragraph_end=paragraph_at(raw, target.end_index, tab_id=effective_tab, tab_id_only=tab_id_only).at_text_end,
        )
        stamp_info: LastEditStamp | None = None
        if write_mode == "EDIT":
            main_range = (target.start_index, target.end_index)
            stamp_info, stamp_range, stamp_reqs = plan_last_edit_stamp(
                raw,
                tab_id=effective_tab,
                tab_id_only=tab_id_only,
                main_range=main_range,
                dry_run=dry_run,
            )
            payload["requests"] = merge_last_edit_stamp_requests(
                payload["requests"],
                stamp_reqs,
                stamp_range=stamp_range,
                main_range=main_range,
            )
        if dry_run:
            return WriteResult(
                changed=True,
                dry_run=True,
                document_id=doc_id,
                url=doc_url(doc_id),
                write_mode=write_mode,
                revision_id=raw.get("revisionId"),
                last_edit=stamp_info,
                mode_reason=mode_reason,
            )
        result = self.batch_update(doc_id, payload)
        return result.model_copy(update={"last_edit": stamp_info, "mode_reason": mode_reason})

    def insert_after(
        self,
        doc_id_or_url: str,
        *,
        after: str,
        text: str,
        write_mode: RequestedWriteMode = "SUGGEST",
        occurrence: int = 1,
        tab_id: str | None = None,
        dry_run: bool = False,
    ) -> WriteResult:
        """Insert text immediately after ``after`` as a Suggested Edit (default) or direct Edit."""
        doc_id, effective_tab, tab_id_only = self._resolve_doc_and_tab(doc_id_or_url, tab_id)
        raw = self.get_raw_doc(doc_id, include_comments=False)
        write_mode, mode_reason = _pick_write_mode(raw, write_mode, effective_tab, tab_id_only)
        anchor = find_text_range(
            raw,
            after,
            occurrence=occurrence,
            tab_id=effective_tab,
            tab_id_only=tab_id_only,
            skip_suggested_insertions=(write_mode == "EDIT"),
        )
        payload = build_insert_after_requests(
            anchor,
            text,
            write_mode=write_mode,
            required_revision_id=raw.get("revisionId"),
            at_paragraph_start=paragraph_at(raw, anchor.end_index, tab_id=effective_tab, tab_id_only=tab_id_only).at_start,
            at_paragraph_end=paragraph_at(raw, anchor.end_index, tab_id=effective_tab, tab_id_only=tab_id_only).at_text_end,
        )
        stamp_info: LastEditStamp | None = None
        if write_mode == "EDIT":
            main_range = (anchor.end_index, anchor.end_index)
            stamp_info, stamp_range, stamp_reqs = plan_last_edit_stamp(
                raw,
                tab_id=effective_tab,
                tab_id_only=tab_id_only,
                main_range=main_range,
                dry_run=dry_run,
            )
            payload["requests"] = merge_last_edit_stamp_requests(
                payload["requests"],
                stamp_reqs,
                stamp_range=stamp_range,
                main_range=main_range,
            )
        if dry_run:
            return WriteResult(
                changed=True,
                dry_run=True,
                document_id=doc_id,
                url=doc_url(doc_id),
                write_mode=write_mode,
                revision_id=raw.get("revisionId"),
                last_edit=stamp_info,
                mode_reason=mode_reason,
            )
        result = self.batch_update(doc_id, payload)
        return result.model_copy(update={"last_edit": stamp_info, "mode_reason": mode_reason})

    def _build_append_payload(
        self,
        raw: dict[str, Any],
        *,
        text: str,
        write_mode: WriteMode,
        effective_tab: str | None,
        tab_id_only: bool,
        dry_run: bool,
    ) -> tuple[dict[str, Any], LastEditStamp | None]:
        end_idx, _ = body_end_index(raw, tab_id=effective_tab, tab_id_only=tab_id_only)
        place = paragraph_at(raw, end_idx, tab_id=effective_tab, tab_id_only=tab_id_only)
        at_start, ends_in_list_item = place.at_start, place.bulleted
        plain, inline_links, list_lines = parse_write_text(text, first_line_starts_paragraph=at_start)
        trailing_link = body_ends_in_link(raw, tab_id=effective_tab, tab_id_only=tab_id_only)
        base_pinned = bool(inline_links or trailing_link or list_lines or (ends_in_list_item and "\n" in plain))
        if base_pinned:
            insert_idx, resolved_tab = body_end_index(raw, tab_id=effective_tab, tab_id_only=tab_id_only)
            payload = build_append_requests(
                text,
                write_mode=write_mode,
                tab_id=resolved_tab,
                insert_index=insert_idx,
                required_revision_id=raw.get("revisionId"),
                ends_in_link=trailing_link,
                at_paragraph_start=at_start,
                ends_in_list_item=ends_in_list_item,
            )
        else:
            _, resolved_tab = select_tab(raw, tab_id=effective_tab, id_only=tab_id_only)
            payload = build_append_requests(text, write_mode=write_mode, tab_id=resolved_tab)
        stamp_info: LastEditStamp | None = None
        if write_mode == "EDIT":
            stamp_info, stamp_range, stamp_reqs = plan_last_edit_stamp(
                raw,
                tab_id=effective_tab,
                tab_id_only=tab_id_only,
                main_range=None,
                dry_run=dry_run,
            )
            if stamp_reqs:
                payload["requests"] = merge_last_edit_stamp_requests(
                    payload["requests"],
                    stamp_reqs,
                    stamp_range=stamp_range,
                    main_range=None,
                )
                if raw.get("revisionId"):
                    payload.setdefault("writeControl", {})["requiredRevisionId"] = raw["revisionId"]
        return payload, stamp_info

    def append_text(
        self,
        doc_id_or_url: str,
        *,
        text: str,
        write_mode: RequestedWriteMode = "EDIT",
        tab_id: str | None = None,
        dry_run: bool = False,
    ) -> WriteResult:
        """Append text to the end of a doc/tab (supports inline ``[label](https://...)`` links)."""
        doc_id, effective_tab, tab_id_only = self._resolve_doc_and_tab(doc_id_or_url, tab_id)
        raw = self.get_raw_doc(doc_id, include_comments=False)
        write_mode, mode_reason = _pick_write_mode(raw, write_mode, effective_tab, tab_id_only)
        payload, stamp_info = self._build_append_payload(
            raw,
            text=text,
            write_mode=write_mode,
            effective_tab=effective_tab,
            tab_id_only=tab_id_only,
            dry_run=dry_run,
        )
        if dry_run:
            return WriteResult(
                changed=True,
                dry_run=True,
                document_id=doc_id,
                url=doc_url(doc_id),
                write_mode=write_mode,
                revision_id=raw.get("revisionId"),
                last_edit=stamp_info,
                mode_reason=mode_reason,
            )
        # An append pins requiredRevisionId whenever it needs indices (links, list lines, a
        # last list item, the #last-edit stamp). Appends from several agents must not block
        # one another, so a revision conflict re-reads, rebuilds at the new end and retries.
        for attempt in range(APPEND_REVISION_CONFLICT_ATTEMPTS):
            try:
                result = self.batch_update(doc_id, payload, map_revision_conflict=True)
                break
            except ApiPreconditionError as exc:
                doc_chars = body_end_index(raw, tab_id=effective_tab, tab_id_only=tab_id_only)[0]
                if doc_chars < FULL_DOC_MIN_CHARS:
                    raise
                raise DocFullError(
                    f"Nothing was appended: {doc_url(doc_id)} is full. It holds {doc_chars:,} characters, and Google refuses appends to a doc "
                    f"that large ({exc}) Retrying won't help until old text is moved out. For NN's scratchpad, run this on ned-box: "
                    "uv run --project ~/NN python -m nn.maintenance.scratchpad_entries_archive --apply. For another coordination doc, see "
                    "nn-gdocs archive-entries --help. Then append again."
                ) from exc
            except RevisionConflictError:
                if attempt == APPEND_REVISION_CONFLICT_ATTEMPTS - 1:
                    raise
                raw = self.get_raw_doc(doc_id, include_comments=False)
                payload, stamp_info = self._build_append_payload(
                    raw,
                    text=text,
                    write_mode=write_mode,
                    effective_tab=effective_tab,
                    tab_id_only=tab_id_only,
                    dry_run=False,
                )
        return result.model_copy(update={"last_edit": stamp_info, "mode_reason": mode_reason})

    def _verify_sole_editor(self, doc_id: str, *, action: str = "replace_all") -> None:
        """Extra check: refuse if Drive ``revisions.list`` names another account on ``doc_id``.

        Note: Google Drive merges revisions for Google Docs, so recent edits by another
        account can sit inside a merged revision credited to the caller. Do not treat
        this check as a safety guarantee; ``replace_all`` always requires
        ``expected_revision_id`` and pins ``writeControl.requiredRevisionId``.
        """
        caller_email = str(self.whoami().get("email") or "").strip().lower()
        if not caller_email:
            raise SoleEditorRefusedError(f"Refusing {action} on {doc_id}: could not determine calling account email.")
        revisions: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "fields": "nextPageToken,revisions(id,lastModifyingUser(displayName,emailAddress))",
                "pageSize": 200,
            }
            if page_token:
                params["pageToken"] = page_token
            data = self._request(
                "GET",
                f"{DRIVE_API}/{doc_id}/revisions",
                params=params,
                operation=f"Drive revisions.list on {doc_id}",
            )
            revisions.extend(data.get("revisions") or [])
            page_token = data.get("nextPageToken")
            if not page_token:
                break

        if not revisions:
            raise SoleEditorRefusedError(f"Refusing {action} on {doc_id}: Drive returned no revision history (fail closed).")
        other_editors: list[str] = []
        seen: set[str] = set()
        for rev in revisions:
            user = rev.get("lastModifyingUser") if isinstance(rev, dict) else None
            email = str((user or {}).get("emailAddress") or "").strip().lower()
            name = str((user or {}).get("displayName") or "").strip()
            if not email or email != caller_email:
                label = f"{name} <{email}>".strip() if (name and email) else (email or name or "unknown editor")
                if label not in seen:
                    seen.add(label)
                    other_editors.append(label)
        if other_editors:
            raise SoleEditorRefusedError(
                f"Refusing {action} on {doc_id}: document was edited by other account(s) "
                f"({', '.join(other_editors)}) rather than solely by {caller_email}."
                + (" Use Suggested Edits or targeted edits instead." if action == "replace_all" else "")
            )

    def _is_in_folder(self, parents: list[str], folder_id: str) -> bool:
        """True if ``folder_id`` is any ancestor along ``parents``.

        A parent the caller cannot see (404) ends that branch: Drive access is inherited
        downward, so a folder hidden from the caller cannot sit inside one it can open.
        A chain deeper than ``_MAX_FOLDER_DEPTH`` counts as inside (fail closed).
        """
        seen: set[str] = set()
        frontier = list(parents)
        for _ in range(_MAX_FOLDER_DEPTH):
            frontier = [p for p in frontier if p not in seen]
            if not frontier:
                return False
            if folder_id in frontier:
                return True
            seen.update(frontier)
            next_frontier: list[str] = []
            for parent in frontier:
                try:
                    meta = self._request(
                        "GET",
                        f"{DRIVE_API}/{parent}",
                        operation="drive.files.get(folder ancestry)",
                        params={"fields": "id,parents", "supportsAllDrives": "true"},
                    )
                except ApiNotFoundError:
                    continue
                next_frontier.extend(meta.get("parents") or [])
            frontier = next_frontier
        return True

    def rename_doc(
        self,
        doc_id_or_url: str,
        *,
        title: str,
        expect_title: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Rename a Drive file (its Drive title only; the doc's body is untouched).

        With ``expect_title``, refuses (``RenameRefusedError``) unless the current title is exactly
        that, so a stale caller never renames the wrong doc. A file already titled ``title`` reports
        renamed with ``changed: false`` and writes nothing, so a retry after a timeout is safe.
        Also refuses an empty title, a trashed file, or one Drive says the caller cannot rename.
        Renames are reversible (rename it back), so no owner or sole-editor rule applies.
        """
        if not title.strip():
            raise ValueError("title is empty; pass the new title.")
        doc_id = extract_doc_id(doc_id_or_url)
        meta = self._request(
            "GET",
            f"{DRIVE_API}/{doc_id}",
            operation="drive.files.get(rename check)",
            params={"fields": "id,name,trashed,capabilities(canRename)", "supportsAllDrives": "true"},
        )
        old = meta.get("name")
        result = {
            "output_state": "would_rename" if dry_run else "renamed",
            "changed": True,
            "dry_run": dry_run,
            "document_id": doc_id,
            "old_title": old,
            "title": title,
        }
        if old == title:
            return {**result, "output_state": "renamed", "changed": False}
        if expect_title is not None and old != expect_title:
            raise RenameRefusedError(
                f"Refusing rename of {doc_id}: its title is {old!r}, not the expected {expect_title!r}. Check it is the doc you mean, then rerun with --expect-title set to its current title."
            )
        if meta.get("trashed"):
            raise RenameRefusedError(f"Refusing rename of {doc_id} ({old!r}): it is in the trash. Its owner can restore it from Drive Trash first.")
        if (meta.get("capabilities") or {}).get("canRename") is not True:
            raise RenameRefusedError(
                f"Refusing rename of {doc_id} ({old!r}): Drive says the calling account cannot rename it. Ask its owner (or the user) to rename it or give this account edit access."
            )
        if not dry_run:
            self._request(
                "PATCH",
                f"{DRIVE_API}/{doc_id}",
                operation="drive.files.update(name)",
                params={"supportsAllDrives": "true", "fields": "id,name"},
                json={"name": title},
            )
        return result

    def trash_doc(
        self,
        doc_id_or_url: str,
        *,
        dry_run: bool = False,
        approved_by_user: str | None = None,
        expect_title: str | None = None,
    ) -> dict[str, Any]:
        """Move a doc the calling account created, and only it has edited, to Drive Trash.

        Refuses (``SoleEditorRefusedError``) unless the file is a Google Doc in My Drive (not a shared
        drive), is owned by the caller, Drive says the caller can trash it, and every
        revision is the caller's. A doc the caller owns that is already in the trash is
        reported as trashed with ``changed: false``. Drive keeps a trashed file restorable
        for 30 days.

        Inside the NN folder (``NN_GDOCS_DEFAULT_FOLDER``; refused if unset), at any depth, it also refuses unless the title starts with
        one of ``NN_FOLDER_TRASHABLE_TITLE_PREFIXES``: every Claude agent shares one account,
        so the title stands in for "an agent made it as a throwaway".

        user-approved path: pass ``approved_by_user`` (The user's words approving the trash, quoted) and
        ``expect_title`` (the doc's exact current title) together. The doc must still be a Google Doc in
        My Drive that the caller owns and can trash, and its title must match exactly; the NN-folder
        title rule and the sole-editor check are skipped, since the user may have edited it. Each real trash
        on this path first appends a line to ``TRASH_APPROVED_BY_USER_LOG``.
        """
        if (approved_by_user is None) != (expect_title is None):
            raise ValueError("approved_by_user and expect_title go together: pass both or neither.")
        if approved_by_user is not None and not approved_by_user.strip():
            raise ValueError("approved_by_user must quote the user's approval; it is empty.")
        doc_id = extract_doc_id(doc_id_or_url)
        meta = self._request(
            "GET",
            f"{DRIVE_API}/{doc_id}",
            operation="drive.files.get(trash check)",
            params={
                "fields": "id,name,mimeType,trashed,ownedByMe,driveId,createdTime,parents,owners(emailAddress),capabilities(canTrash)",
                "supportsAllDrives": "true",
            },
        )
        name = meta.get("name")
        if meta.get("mimeType") != "application/vnd.google-apps.document":
            raise SoleEditorRefusedError(f"Refusing trash on {doc_id} ({name!r}): it is a {meta.get('mimeType')}, not a Google Doc.")
        if meta.get("driveId"):
            raise SoleEditorRefusedError(f"Refusing trash on {doc_id} ({name!r}): it is in a shared drive, which has no creator-owner to check.")
        if meta.get("ownedByMe") is not True:
            owners = ", ".join(str(o.get("emailAddress")) for o in meta.get("owners") or []) or "unknown"
            raise SoleEditorRefusedError(f"Refusing trash on {doc_id} ({name!r}): the calling account does not own it (owner: {owners}).")
        if expect_title is not None:
            if name != expect_title:
                raise SoleEditorRefusedError(f"Refusing trash on {doc_id}: its title is {name!r}, not the expected {expect_title!r}.")
            return self._trash_approved_by_user(doc_id, meta, approved_by_user=str(approved_by_user).strip(), dry_run=dry_run)
        nn_folder = os.environ.get("NN_GDOCS_DEFAULT_FOLDER", "").strip()
        if not nn_folder:
            raise SoleEditorRefusedError(
                f"Refusing trash on {doc_id} ({name!r}): NN_GDOCS_DEFAULT_FOLDER is not set, so it cannot tell whether the doc is in the NN folder."
            )
        if self._is_in_folder(meta.get("parents") or [], extract_folder_id(nn_folder)) and not str(name or "").startswith(NN_FOLDER_TRASHABLE_TITLE_PREFIXES):
            raise SoleEditorRefusedError(
                f"Refusing trash on {doc_id} ({name!r}): it is in the NN folder and its title does not start with "
                + " or ".join(repr(p) for p in NN_FOLDER_TRASHABLE_TITLE_PREFIXES)
                + ". Ask the user to trash it through NN User Tasks."
            )
        result = self._trash_result(doc_id, meta, dry_run=dry_run)
        if meta.get("trashed"):
            # A repeat run (or a retry after a timeout): already done, so write nothing.
            return {**result, "output_state": "trashed", "changed": False}
        if (meta.get("capabilities") or {}).get("canTrash") is not True:
            raise SoleEditorRefusedError(f"Refusing trash on {doc_id} ({name!r}): Drive says the calling account cannot trash it.")
        self._verify_sole_editor(doc_id, action="trash")
        if not dry_run:
            self._patch_trashed(doc_id)
        return result

    @staticmethod
    def _trash_result(doc_id: str, meta: dict[str, Any], *, dry_run: bool) -> dict[str, Any]:
        return {
            "output_state": "would_trash" if dry_run else "trashed",
            "changed": True,
            "dry_run": dry_run,
            "document_id": doc_id,
            "name": meta.get("name"),
            "mime_type": meta.get("mimeType"),
            "created_time": meta.get("createdTime"),
            "restore": "Drive keeps it in the owner's Trash for 30 days; restore it from drive.google.com/drive/trash.",
        }

    def _patch_trashed(self, doc_id: str) -> None:
        self._request(
            "PATCH",
            f"{DRIVE_API}/{doc_id}",
            operation="drive.files.update(trashed)",
            params={"supportsAllDrives": "true", "fields": "id,trashed"},
            json={"trashed": True},
        )

    def _trash_approved_by_user(self, doc_id: str, meta: dict[str, Any], *, approved_by_user: str, dry_run: bool) -> dict[str, Any]:
        """Trash a doc the user approved trashing: owner rules only, logged before the write."""
        name = meta.get("name")
        result = {**self._trash_result(doc_id, meta, dry_run=dry_run), "approved_by_user": approved_by_user, "log": str(TRASH_APPROVED_BY_USER_LOG)}
        if meta.get("trashed"):
            return {**result, "output_state": "trashed", "changed": False}
        if (meta.get("capabilities") or {}).get("canTrash") is not True:
            raise SoleEditorRefusedError(f"Refusing trash on {doc_id} ({name!r}): Drive says the calling account cannot trash it.")
        if dry_run:
            return result
        TRASH_APPROVED_BY_USER_LOG.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "account": self.account,
            "document_id": doc_id,
            "name": name,
            "approved_by_user": approved_by_user,
        }
        with TRASH_APPROVED_BY_USER_LOG.open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._patch_trashed(doc_id)
        return result

    def replace_all(
        self,
        doc_id_or_url: str,
        *,
        text: str,
        expected_revision_id: str,
        tab_id: str | None = None,
        dry_run: bool = False,
    ) -> WriteResult:
        """Replace a working doc/tab body in one live edit (writeMode=EDIT).

        Requires ``expected_revision_id`` from a recent read and pins the ``batchUpdate``
        with ``writeControl.requiredRevisionId`` so any edit since that read causes a
        clean refusal. Also runs Drive ``revisions.list`` as an extra sole-editor check,
        but because Drive merges Google Docs revisions, that check can miss recent edits
        by others and is not a safety guarantee on its own.

        Preserves everything up to and including the first horizontal rule (keeping the
        header block intact) and replaces only the body below it. Line-start ``- `` lines
        become real bullets with 6 pt below (nested and numbered list lines stay literal),
        tables are not supported, and comments anchored in the old body become orphaned.
        """
        if not isinstance(expected_revision_id, str) or not expected_revision_id.strip():
            raise ValueError("replace_all requires a non-empty expected_revision_id from a recent read.")
        expected_rev = expected_revision_id.strip()
        doc_id, effective_tab, tab_id_only = self._resolve_doc_and_tab(doc_id_or_url, tab_id)
        self._verify_sole_editor(doc_id)
        raw = self.get_raw_doc(doc_id, include_comments=False)
        current_rev = raw.get("revisionId")
        if current_rev is None:
            raise PermissionError(
                f"Cannot run replace_all on {doc_id}: Google Docs API omitted revisionId, "
                "which indicates commenter-only or read-only access without edit permission."
            )
        if current_rev != expected_rev:
            raise RevisionConflictError(
                f"Revision mismatch on {doc_id}: expected {expected_rev!r}, current is {current_rev!r}. Re-read the document before overwriting."
            )
        start_idx = _body_start_after_first_hr(raw, tab_id=effective_tab, tab_id_only=tab_id_only)
        end_idx, resolved_tab = body_end_index(raw, tab_id=effective_tab, tab_id_only=tab_id_only)
        payload = build_replace_all_requests(
            text,
            body_end=end_idx,
            body_start=start_idx,
            tab_id=resolved_tab,
            required_revision_id=expected_rev,
        )
        main_range = (start_idx, end_idx)
        stamp_info, stamp_range, stamp_reqs = plan_last_edit_stamp(
            raw,
            tab_id=effective_tab,
            tab_id_only=tab_id_only,
            main_range=main_range,
            dry_run=dry_run,
        )
        payload["requests"] = merge_last_edit_stamp_requests(
            payload["requests"],
            stamp_reqs,
            stamp_range=stamp_range,
            main_range=main_range,
        )
        if dry_run:
            return WriteResult(
                changed=True,
                dry_run=True,
                document_id=doc_id,
                url=doc_url(doc_id),
                write_mode="EDIT",
                revision_id=current_rev,
                last_edit=stamp_info,
            )
        result = self.batch_update(doc_id, payload, map_revision_conflict=True)
        return result.model_copy(update={"last_edit": stamp_info})

    def accept_suggestions(
        self,
        doc_id_or_url: str,
        *,
        suggestion_ids: list[str],
        is_agent: Callable[[dict[str, Any]], bool],
        dry_run: bool = False,
    ) -> WriteResult:
        """Accept agent suggestions via Google Docs API v1 ``acceptSuggestion``, all or none.

        Refuses (``SuggestionAcceptRefusedError``) on a #suggest doc, where only the user accepts,
        and when any ID isn't pending or its author fails ``is_agent``. Pinned to the read's revision.
        """
        sids = list(dict.fromkeys(s.strip() for s in suggestion_ids))
        if not sids or "" in sids:
            raise ValueError("Pass one or more non-empty suggestion IDs.")
        doc_id = extract_doc_id(doc_id_or_url)
        raw = self.get_raw_doc(doc_id, include_comments=True)
        mode, _reason = resolve_write_mode(raw, "auto", None, False)
        if mode == "SUGGEST":
            raise SuggestionAcceptRefusedError(f"Refusing to accept suggestions on {doc_id}: its header carries #suggest, so only the user accepts them.")
        authors = {
            str(t.get("suggestionId")): (t.get("headPost") or {}).get("author") or {}
            for t in raw.get("suggestions") or []
            if isinstance(t, dict) and t.get("status", "OPEN") == "OPEN"
        }
        for sid in sids:
            if sid not in authors:
                raise SuggestionAcceptRefusedError(f"Refusing: {sid} is not a pending suggestion on {doc_id}.")
            if not is_agent(authors[sid]):
                who = authors[sid].get("displayName") or "an unknown account"
                raise SuggestionAcceptRefusedError(f"Refusing: {sid} was made by {who}, not an agent account; only its author or the user settles it.")
        if dry_run:
            return WriteResult(changed=False, dry_run=True, document_id=doc_id, url=doc_url(doc_id), write_mode="EDIT", revision_id=raw.get("revisionId"))
        payload = {
            "requests": [{"acceptSuggestion": {"suggestionId": sid}} for sid in sids],
            "writeControl": {"requiredRevisionId": raw.get("revisionId")},
        }
        return self.batch_update(doc_id, payload, map_revision_conflict=True)

    def reject_suggestion(self, doc_id_or_url: str, *, suggestion_id: str) -> WriteResult:
        """Reject a pending suggestion via Google Docs API v1 ``rejectSuggestion``."""
        payload = build_reject_suggestion_requests(suggestion_id)
        return self.batch_update(doc_id_or_url, payload)

    def delete_suggestion(self, doc_id_or_url: str, *, suggestion_id: str) -> WriteResult:
        """Delete the authenticated agent's own pending suggestion via ``deleteSuggestion``."""
        payload = build_delete_suggestion_requests(suggestion_id)
        return self.batch_update(doc_id_or_url, payload)

    def link_text(
        self,
        doc_id_or_url: str,
        *,
        text: str,
        url: str,
        occurrence: int = 1,
        tab_id: str | None = None,
        dry_run: bool = False,
    ) -> WriteResult:
        """Turn an existing text span into a clickable hyperlink."""
        doc_id, effective_tab, tab_id_only = self._resolve_doc_and_tab(doc_id_or_url, tab_id)
        raw = self.get_raw_doc(doc_id, include_comments=False)
        target = find_text_range(
            raw,
            text,
            occurrence=occurrence,
            tab_id=effective_tab,
            tab_id_only=tab_id_only,
            skip_suggested_insertions=True,
        )
        payload = build_link_requests(target, url, required_revision_id=raw.get("revisionId"))
        main_range = (target.start_index, target.end_index)
        stamp_info, stamp_range, stamp_reqs = plan_last_edit_stamp(
            raw,
            tab_id=effective_tab,
            tab_id_only=tab_id_only,
            main_range=main_range,
            dry_run=dry_run,
        )
        payload["requests"] = merge_last_edit_stamp_requests(
            payload["requests"],
            stamp_reqs,
            stamp_range=stamp_range,
            main_range=main_range,
        )
        if dry_run:
            return WriteResult(
                changed=True,
                dry_run=True,
                document_id=doc_id,
                url=doc_url(doc_id),
                write_mode="EDIT",
                revision_id=raw.get("revisionId"),
                last_edit=stamp_info,
            )
        result = self.batch_update(doc_id, payload)
        return result.model_copy(update={"last_edit": stamp_info})

    def comment(
        self,
        doc_id_or_url: str,
        *,
        quote: str,
        text: str,
        occurrence: int = 1,
        assignee: str | None = None,
        tab_id: str | None = None,
    ) -> WriteResult:
        """Create a native text-anchored inline comment on ``quote``."""
        doc_id, effective_tab, tab_id_only = self._resolve_doc_and_tab(doc_id_or_url, tab_id)
        raw = self.get_raw_doc(doc_id, include_comments=False)
        anchor = find_text_range(raw, quote, occurrence=occurrence, tab_id=effective_tab, tab_id_only=tab_id_only)
        payload = build_insert_comment_requests(
            anchor,
            text,
            assignee_email=assignee,
            required_revision_id=raw.get("revisionId"),
        )
        return self.batch_update(doc_id, payload)

    def reply(
        self,
        doc_id_or_url: str,
        *,
        comment_id: str | None = None,
        suggestion_id: str | None = None,
        text: str,
        resolve: bool = False,
        reopen: bool = False,
        assignee: str | None = None,
    ) -> WriteResult:
        """Reply to (and optionally resolve/reopen) an existing comment or suggestion thread."""
        action: Literal["RESOLVE", "REOPEN"] | None = None
        if resolve and reopen:
            raise ValueError("Cannot pass both resolve=True and reopen=True.")
        if resolve:
            action = "RESOLVE"
        elif reopen:
            action = "REOPEN"
        payload = build_reply_comment_requests(
            comment_id=comment_id,
            content=text,
            suggestion_id=suggestion_id,
            action=action,
            assignee_email=assignee,
        )
        return self.batch_update(doc_id_or_url, payload)

    def format_tables(
        self,
        doc_id_or_url: str,
        *,
        tab_id: str | None = None,
        target_width_pt: float | None = None,
        min_col_pt: float = DEFAULT_MIN_COL_PT,
        max_label_col_pt: float = DEFAULT_MAX_LABEL_COL_PT,
        expected_revision_id: str | None = None,
        pageless: bool = True,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Resize all top-level tables in one tab (default: first tab) to consistent content-fit widths.

        Tables sharing the same header row get identical widths; label columns fit tightly
        while prose columns share the remaining width up to ``target_width_pt`` (default
        940 PT when ``pageless=True``, or page width minus margins when ``pageless=False``).
        Empty columns, jagged rows, and nested tables produce warnings and are never deleted.
        Skips writing when Pageless mode and all column widths already match.
        """
        if target_width_pt is not None:
            _validate_positive_pt("target_width_pt", target_width_pt)
        _validate_positive_pt("min_col_pt", min_col_pt)
        _validate_positive_pt("max_label_col_pt", max_label_col_pt)

        doc_id, effective_tab, tab_id_only = self._resolve_doc_and_tab(doc_id_or_url, tab_id)
        raw = self.get_raw_doc(doc_id, include_comments=False)
        revision_id = raw.get("revisionId")
        if expected_revision_id is not None and revision_id != expected_revision_id:
            raise RevisionConflictError(
                f"Revision mismatch on {doc_id}: expected {expected_revision_id!r}, current is {revision_id!r}. Re-run dry-run before applying."
            )

        doc_tab, _ = select_tab(raw, tab_id=effective_tab, id_only=tab_id_only)
        plan = plan_table_column_widths(
            raw,
            tab_id=effective_tab,
            tab_id_only=tab_id_only,
            target_width_pt=target_width_pt,
            min_col_pt=min_col_pt,
            max_label_col_pt=max_label_col_pt,
            pageless=pageless,
        )
        requests: list[dict[str, Any]] = []
        current_mode = ((doc_tab.get("documentStyle") or {}).get("documentFormat") or {}).get("documentMode")
        if pageless and current_mode != "PAGELESS":
            doc_style_req: dict[str, Any] = {
                "documentStyle": {"documentFormat": {"documentMode": "PAGELESS"}},
                "fields": "documentFormat",
            }
            if plan["tab_id"]:
                doc_style_req["tabId"] = plan["tab_id"]
            requests.append({"updateDocumentStyle": doc_style_req})
        requests.extend(plan["requests"])

        changed = bool(requests)
        stamp_info, stamp_range, stamp_reqs = plan_last_edit_stamp(
            raw,
            tab_id=effective_tab,
            tab_id_only=tab_id_only,
            main_range=None,
            has_doc_changes=changed,
            dry_run=dry_run,
        )
        if stamp_reqs:
            requests = merge_last_edit_stamp_requests(
                requests,
                stamp_reqs,
                stamp_range=stamp_range,
                main_range=None,
            )

        if not dry_run and requests:
            if not isinstance(revision_id, str) or not revision_id.strip():
                raise ValueError(f"Refusing format_tables on {doc_id}: document response missing revisionId.")
            write_control: dict[str, Any] = {"requiredRevisionId": revision_id}
            if stamp_reqs:
                write_control["writeMode"] = "EDIT"
            payload: dict[str, Any] = {
                "requests": requests,
                "writeControl": write_control,
            }
            res = self.batch_update(doc_id, payload)
            revision_id = res.revision_id or revision_id

        return {
            "output_state": "ok",
            "document_id": doc_id,
            "url": doc_url(doc_id),
            "tab_id": plan["tab_id"],
            "pageless": pageless,
            "target_width_pt": plan["target_width_pt"],
            "dry_run": dry_run,
            "changed": changed,
            "tables_formatted": len(plan["tables"]),
            "tables": plan["tables"],
            "warnings": plan["warnings"],
            "last_edit": stamp_info.model_dump(),
            "revision_id": revision_id,
        }


def agent_account_matcher() -> IgnoredAccounts:
    """Return NN's agent accounts: the ones human-edits-watch ignores (its config file, else every local account)."""

    def _resolve_identity(acct: str) -> dict[str, Any]:
        with GoogleDocsClient(account=acct) as c:
            return c.get_drive_user_identity()

    return resolve_ignored_accounts(None, resolve_identity=_resolve_identity)


def add_threads_awaiting_agent(result: dict[str, Any]) -> dict[str, Any]:
    """Return a read_doc result with threads_awaiting_agent placed just before its text.

    The agent accounts are looked up only when some open thread's last message isn't this account's own,
    since without the human-edits-watch config file the lookup calls Google once per local account. If the
    lookup fails, the read still succeeds: other agents' threads are listed too, and a warning says so.
    """
    agents: IgnoredAccounts | None = None
    warning: str | None = None

    def is_agent(author: dict[str, Any]) -> bool:
        nonlocal agents, warning
        if author.get("me") is True:
            return True
        if agents is None:
            try:
                agents = agent_account_matcher()
            except Exception as exc:  # noqa: BLE001 - whatever the lookup hits, a read must not fail over this list
                agents = IgnoredAccounts()
                warning = f"Couldn't look up the agent accounts, so this list may include other agents' messages: {' '.join(str(exc).split())}"
        return agents.matches(author)

    added: dict[str, Any] = {"threads_awaiting_agent": threads_awaiting_agent(result, is_agent)}
    if warning:
        added["threads_awaiting_agent_warning"] = warning
    before_text = {k: result[k] for k in ("output_state", "document_id", "title", "revision_id", "tab_id", "tabs", "url") if k in result}
    return {**before_text, **added, **{k: v for k, v in result.items() if k not in before_text}}


if __name__ == "__main__":
    sys.stderr.write("nn-gdocs: Run the CLI instead: nn-gdocs --help\n")
    sys.exit(2)
