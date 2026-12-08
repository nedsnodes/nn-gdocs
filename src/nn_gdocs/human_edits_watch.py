"""Real-time monitor for human edits, answers, suggestions, and comments on a Google Doc.

Uses lightweight Drive API metadata probes (``files.get(fields="version,...")`` and
``comments.list?startModifiedTime=...``) so long-running watchers under harnesses like
Claude Code's ``Monitor`` spend zero model tokens and print nothing when quiet.

Only after a non-agent account modifies the doc and the doc is quiet for
``quiet_seconds`` does it read ``SUGGESTIONS_INLINE``, hash text, suggestions, and
comments separately, and diff against the previous snapshot. Comments and replies emit
immediately (settled at once); ``Answer:`` edits follow Ned's settled rule: an answer
settles only once a later ``Answer:`` line below it is typed/edited by the human, or the
doc has been quiet for ``settle_seconds``.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import httpx

from nn_gdocs.agent_oauth_tokens import list_accounts
from nn_gdocs.doc_text_index import render_document_markdown, select_tab

DEFAULT_IGNORE_CONFIG_PATH = Path.home() / ".config" / "nedsnodes" / "watch-human-edits.json"

READ_ERRORS = (RuntimeError, OSError, ValueError, TypeError, httpx.HTTPError)

_ITEM_TITLE_PREFIX_RE = re.compile(r"^(?:Task|Question|Suggestion)\s*:", re.IGNORECASE)
_ALL_YES_PREFIX_RE = re.compile(r"^(?:All yes\s*:|To accept every recommendation below)", re.IGNORECASE)
_ANSWER_LINE_RE = re.compile(r"^Answer\s*:(.*)$", re.IGNORECASE)
_HEADING_STYLES = frozenset({"TITLE", "HEADING_1", "HEADING_2", "HEADING_3", "HEADING_4", "HEADING_5", "HEADING_6"})


@dataclass(frozen=True)
class IgnoredAccounts:
    """Case-insensitive set of agent account identifiers to ignore."""

    emails: frozenset[str] = frozenset()
    display_names: frozenset[str] = frozenset()
    user_ids: frozenset[str] = frozenset()
    permission_ids: frozenset[str] = frozenset()
    ignore_self: bool = True

    def matches(self, author: dict[str, Any] | None) -> bool:
        if not isinstance(author, dict) or not author:
            return False
        if self.ignore_self and author.get("me") is True:
            return True
        for key in ("email", "emailAddress"):
            val = author.get(key)
            if isinstance(val, str) and val.strip().lower() in self.emails:
                return True
        for key in ("display_name", "displayName"):
            val = author.get(key)
            if isinstance(val, str) and val.strip().lower() in self.display_names:
                return True
        user_val = author.get("user")
        if isinstance(user_val, str) and user_val.strip().lower() in self.user_ids:
            return True
        for key in ("permission_id", "permissionId"):
            val = author.get(key)
            if isinstance(val, str) and val.strip().lower() in self.permission_ids:
                return True
        return False


@dataclass(frozen=True)
class AnswerEntry:
    key: str
    index: int
    item_title: str | None
    text: str


@dataclass
class PendingAnswer:
    key: str
    item_title: str | None
    index: int
    text: str
    started_at: float
    last_changed_at: float
    updated: bool = False
    previous_answer: str | None = None
    last_unsettled_emitted_text: str | None = None


@dataclass(frozen=True)
class SuggestionSnapshot:
    suggestion_id: str
    deleted_text: str
    inserted_text: str
    author: dict[str, Any]


@dataclass(frozen=True)
class DocSnapshot:
    document_id: str
    revision_id: str | None
    text_sha: str
    non_answer_text_sha: str
    suggestions_sha: str
    comments_sha: str
    answers: list[AnswerEntry]
    non_answer_lines: list[str]
    item_blocks: list[tuple[str, str]]
    full_accepted_text: str
    suggestions_by_id: dict[str, SuggestionSnapshot]


@dataclass
class _TrackedComment:
    comment_id: str
    content: str
    resolved: bool
    quote: str
    modified_time: str
    replies: dict[str, tuple[str, str | None]] = field(default_factory=dict)  # reply_id -> (content, action)


def resolve_ignored_accounts(
    raw_specs: list[str] | None = None,
    *,
    config_path: Path | None = None,
    installed_accounts: list[str] | None = None,
    resolve_identity: Callable[[str], dict[str, Any]] | None = None,
    ignore_self: bool = True,
) -> IgnoredAccounts:
    """Resolve ``--ignore-accounts`` specs + optional config into normalized ``IgnoredAccounts``.

    Accepts local ``nn-gdocs`` account names (e.g. ``agy``, ``claude``, ``codex``), email
    addresses, ``users/<id>`` IDs, or display names. When neither ``raw_specs`` nor a
    config file provides entries, defaults to all locally configured ``nn-gdocs`` accounts.
    """
    emails: set[str] = set()
    display_names: set[str] = set()
    user_ids: set[str] = set()
    permission_ids: set[str] = set()

    known_accounts = set(installed_accounts if installed_accounts is not None else list_accounts())
    tokens: list[str] = []

    cfg_file = config_path if config_path is not None else (DEFAULT_IGNORE_CONFIG_PATH if DEFAULT_IGNORE_CONFIG_PATH.exists() else None)
    if cfg_file is not None:
        if not cfg_file.exists():
            raise ValueError(f"Ignore-accounts config file not found: {cfg_file}")
        raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"Ignore-accounts config must be a JSON object: {cfg_file}")
        for item in raw_cfg.get("ignore_accounts") or []:
            if isinstance(item, str) and item.strip():
                tokens.append(item.strip())
        for item in raw_cfg.get("ignore_emails") or []:
            if isinstance(item, str) and item.strip():
                emails.add(item.strip().lower())
        for item in raw_cfg.get("ignore_display_names") or []:
            if isinstance(item, str) and item.strip():
                display_names.add(item.strip().lower())
        for item in raw_cfg.get("ignore_user_ids") or []:
            if isinstance(item, str) and item.strip():
                user_ids.add(item.strip().lower())
        for item in raw_cfg.get("ignore_permission_ids") or []:
            if isinstance(item, str) and item.strip():
                permission_ids.add(item.strip().lower())

    if raw_specs:
        for spec in raw_specs:
            for part in spec.split(","):
                cleaned = part.strip()
                if cleaned:
                    tokens.append(cleaned)

    if not tokens and not emails and not display_names and not user_ids and not permission_ids:
        tokens.extend(sorted(known_accounts))

    for tok in tokens:
        low = tok.lower()
        if "@" in tok:
            emails.add(low)
        elif low.startswith("users/"):
            user_ids.add(low)
        elif tok in known_accounts and resolve_identity is not None:
            ident = resolve_identity(tok)
            if isinstance(ident, dict):
                em = ident.get("email") or ident.get("emailAddress")
                if isinstance(em, str) and em.strip():
                    emails.add(em.strip().lower())
                dn = ident.get("display_name") or ident.get("displayName")
                if isinstance(dn, str) and dn.strip():
                    display_names.add(dn.strip().lower())
                pid = ident.get("permission_id") or ident.get("permissionId")
                if isinstance(pid, str) and pid.strip():
                    permission_ids.add(pid.strip().lower())
        else:
            display_names.add(low)

    return IgnoredAccounts(
        emails=frozenset(emails),
        display_names=frozenset(display_names),
        user_ids=frozenset(user_ids),
        permission_ids=frozenset(permission_ids),
        ignore_self=ignore_self,
    )


def _sha256_canonical(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _one_line(message: object) -> str:
    return " ".join(str(message).split())


def _author_label(author: dict[str, Any] | None) -> str | None:
    if not isinstance(author, dict):
        return None
    for key in ("displayName", "display_name", "emailAddress", "email", "user"):
        val = author.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _paragraph_accepted_text_and_bold(paragraph: dict[str, Any]) -> tuple[str, bool, bool]:
    """Return ``(accepted_text, is_all_bold, has_hr)`` for a Docs API paragraph."""
    elements = paragraph.get("elements") or []
    parts: list[str] = []
    has_non_ws = False
    all_bold = True
    has_hr = False
    for pe in elements:
        if "horizontalRule" in pe:
            has_hr = True
        tr = pe.get("textRun")
        if not tr:
            continue
        if tr.get("suggestedInsertionIds"):
            continue
        txt = tr.get("content", "")
        if not txt:
            continue
        parts.append(txt)
        if txt.strip():
            has_non_ws = True
            if not bool((tr.get("textStyle") or {}).get("bold")):
                all_bold = False
    text = "".join(parts).rstrip("\n")
    return text, (has_non_ws and all_bold), has_hr


def compute_comments_sha(comments: list[dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 over non-deleted Drive comments and replies."""
    canonical: list[dict[str, Any]] = []
    for cm in sorted((c for c in comments if isinstance(c, dict) and not c.get("deleted")), key=lambda c: str(c.get("id") or "")):
        replies = [
            {
                "id": str(rp.get("id") or ""),
                "action": rp.get("action"),
                "content": str(rp.get("content") or ""),
            }
            for rp in sorted((r for r in (cm.get("replies") or []) if isinstance(r, dict) and not r.get("deleted")), key=lambda r: str(r.get("id") or ""))
        ]
        canonical.append(
            {
                "id": str(cm.get("id") or ""),
                "resolved": bool(cm.get("resolved")),
                "content": str(cm.get("content") or ""),
                "replies": replies,
            }
        )
    return _sha256_canonical(canonical)


def parse_doc_snapshot(
    raw_doc: dict[str, Any],
    *,
    comments: list[dict[str, Any]] | None = None,
    tab_id: str | None = None,
    tab_id_only: bool = False,
) -> DocSnapshot:
    """Build a structured ``DocSnapshot`` with separate text, suggestions, and comments hashes."""
    doc_tab, _ = select_tab(raw_doc, tab_id=tab_id, id_only=tab_id_only)
    body_content = doc_tab.get("body", {}).get("content", [])

    all_accepted_lines: list[str] = []
    non_answer_lines: list[str] = []
    answers: list[AnswerEntry] = []
    item_blocks: list[tuple[str, str]] = []

    current_item_title: str | None = None
    current_item_lines: list[str] = []
    title_counts: dict[str, int] = {}
    in_answer_idx: int | None = None

    def _flush_item() -> None:
        nonlocal current_item_lines
        if current_item_title is not None and current_item_lines:
            item_blocks.append((current_item_title, "\n".join(current_item_lines)))
        current_item_lines = []

    for el in body_content:
        if "paragraph" in el:
            p = el["paragraph"]
            style = (p.get("paragraphStyle") or {}).get("namedStyleType", "NORMAL_TEXT")
            text, is_all_bold, has_hr = _paragraph_accepted_text_and_bold(p)
            stripped = text.strip()
            if stripped:
                all_accepted_lines.append(stripped)

            if has_hr or style in _HEADING_STYLES:
                _flush_item()
                current_item_title = None
                in_answer_idx = None
                if stripped:
                    non_answer_lines.append(stripped)
                continue

            if not stripped:
                continue

            if is_all_bold and _ITEM_TITLE_PREFIX_RE.match(stripped):
                _flush_item()
                current_item_title = stripped
                current_item_lines = [stripped]
                in_answer_idx = None
                non_answer_lines.append(stripped)
                continue

            if _ALL_YES_PREFIX_RE.match(stripped):
                _flush_item()
                current_item_title = "All yes"
                current_item_lines = [stripped]
                in_answer_idx = None
                non_answer_lines.append(stripped)
                continue

            ans_match = _ANSWER_LINE_RE.match(stripped)
            if ans_match is not None:
                ans_text = ans_match.group(1).strip()
                base_title = current_item_title or f"(untitled #{len(answers) + 1})"
                occ = title_counts.get(base_title, 0) + 1
                title_counts[base_title] = occ
                key = base_title if occ == 1 else f"{base_title}#{occ}"
                answers.append(AnswerEntry(key=key, index=len(answers), item_title=current_item_title, text=ans_text))
                in_answer_idx = len(answers) - 1
                if current_item_title is not None:
                    current_item_lines.append(stripped)
                continue

            if in_answer_idx is not None:
                # Continuation line typed right below an Answer: line before the next item/heading.
                prev = answers[in_answer_idx]
                joined = f"{prev.text}\n{stripped}" if prev.text else stripped
                answers[in_answer_idx] = AnswerEntry(key=prev.key, index=prev.index, item_title=prev.item_title, text=joined)
                if current_item_title is not None:
                    current_item_lines.append(stripped)
                continue

            non_answer_lines.append(stripped)
            if current_item_title is not None:
                current_item_lines.append(stripped)
        elif "table" in el:
            in_answer_idx = None
            for row in el["table"].get("tableRows", []):
                cells: list[str] = []
                for cell in row.get("tableCells", []):
                    c_parts: list[str] = []
                    for cel in cell.get("content", []):
                        if "paragraph" in cel:
                            ct, _, _ = _paragraph_accepted_text_and_bold(cel["paragraph"])
                            if ct.strip():
                                c_parts.append(ct.strip())
                    cells.append(" ".join(c_parts))
                row_str = " | ".join(cells).strip()
                if row_str:
                    all_accepted_lines.append(row_str)
                    non_answer_lines.append(row_str)
                    if current_item_title is not None:
                        current_item_lines.append(row_str)

    _flush_item()

    # Extract inline suggestions + authors via render_document_markdown.
    rendered = render_document_markdown(raw_doc, tab_id=tab_id, tab_id_only=tab_id_only)
    sug_authors: dict[str, dict[str, Any]] = {}
    for st in rendered.get("suggestion_threads") or []:
        sid = st.get("suggestionId")
        if isinstance(sid, str) and sid:
            head = st.get("headPost") if isinstance(st.get("headPost"), dict) else {}
            author = head.get("author") if isinstance(head.get("author"), dict) else {}
            sug_authors[sid] = author

    sug_buckets: dict[str, dict[str, list[str]]] = {}
    for s in rendered.get("suggestions") or []:
        stype = s.get("type")
        txt = str(s.get("text") or "")
        for sid in s.get("ids") or []:
            if not isinstance(sid, str) or not sid:
                continue
            bucket = sug_buckets.setdefault(sid, {"deletion": [], "insertion": []})
            if stype in bucket:
                bucket[stype].append(txt)

    suggestions_by_id: dict[str, SuggestionSnapshot] = {}
    canonical_sugs: list[dict[str, str]] = []
    for sid in sorted(sug_buckets):
        deleted = "".join(sug_buckets[sid]["deletion"])
        inserted = "".join(sug_buckets[sid]["insertion"])
        suggestions_by_id[sid] = SuggestionSnapshot(
            suggestion_id=sid,
            deleted_text=deleted,
            inserted_text=inserted,
            author=sug_authors.get(sid, {}),
        )
        canonical_sugs.append({"id": sid, "deleted": deleted, "inserted": inserted})

    effective_comments = comments if comments is not None else []
    return DocSnapshot(
        document_id=str(raw_doc.get("documentId") or ""),
        revision_id=raw_doc.get("revisionId"),
        text_sha=_sha256_canonical(all_accepted_lines),
        non_answer_text_sha=_sha256_canonical(non_answer_lines),
        suggestions_sha=_sha256_canonical(canonical_sugs),
        comments_sha=compute_comments_sha(effective_comments),
        answers=answers,
        non_answer_lines=non_answer_lines,
        item_blocks=item_blocks,
        full_accepted_text="\n".join(all_accepted_lines),
        suggestions_by_id=suggestions_by_id,
    )


def _match_comment_quote(snapshot: DocSnapshot, quote: str) -> tuple[str | None, bool]:
    """Return ``(item_title, orphaned)`` for a comment's quoted anchor text."""
    q = quote.strip()
    if not q:
        return None, True
    for title, block in snapshot.item_blocks:
        if q in block:
            return title, False
    if q in snapshot.full_accepted_text:
        return None, False
    return None, True


def _diff_non_answer_lines(prev_lines: list[str], curr_lines: list[str]) -> list[str]:
    prev_set = set(prev_lines)
    curr_set = set(curr_lines)
    changed: list[str] = []
    for ln in curr_lines:
        if ln not in prev_set:
            changed.append(f"+ {ln}")
    for ln in prev_lines:
        if ln not in curr_set:
            changed.append(f"- {ln}")
    return changed[:20]


def _seed_tracked_comments(comments: list[dict[str, Any]]) -> tuple[dict[str, _TrackedComment], str | None]:
    tracked: dict[str, _TrackedComment] = {}
    max_mod: str | None = None
    for cm in comments:
        if not isinstance(cm, dict) or cm.get("deleted"):
            continue
        cid = str(cm.get("id") or "")
        if not cid:
            continue
        mod = str(cm.get("modifiedTime") or "")
        if mod and (max_mod is None or mod > max_mod):
            max_mod = mod
        replies_map: dict[str, tuple[str, str | None]] = {}
        for rp in cm.get("replies") or []:
            if not isinstance(rp, dict) or rp.get("deleted"):
                continue
            rid = str(rp.get("id") or "")
            if not rid:
                continue
            rmod = str(rp.get("modifiedTime") or "")
            if rmod and (max_mod is None or rmod > max_mod):
                max_mod = rmod
            replies_map[rid] = (str(rp.get("content") or ""), rp.get("action"))
        quote = str((cm.get("quotedFileContent") or {}).get("value") or "")
        tracked[cid] = _TrackedComment(
            comment_id=cid,
            content=str(cm.get("content") or ""),
            resolved=bool(cm.get("resolved")),
            quote=quote,
            modified_time=mod,
            replies=replies_map,
        )
    return tracked, max_mod


def watch_human_edits(
    *,
    probe_version: Callable[[], dict[str, Any]],
    list_comments: Callable[[str | None], list[dict[str, Any]]],
    read_raw_doc: Callable[[], dict[str, Any]],
    ignored_accounts: IgnoredAccounts,
    interval: float = 10.0,
    quiet_seconds: float = 60.0,
    settle_seconds: float = 180.0,
    max_errors: int = 10,
    once: bool = False,
    include_unsettled: bool = False,
    tab_id: str | None = None,
    tab_id_only: bool = False,
    out: TextIO = sys.stdout,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
) -> int:
    """Poll a Google Doc for human edits, answers, suggestions, and comments.

    Emits one JSON line per event to ``out`` and prints nothing when quiet.
    Returns ``0`` when ``once=True`` after emitting events, or ``1`` with one JSON error
    line on stdout when the first read fails or ``max_errors`` consecutive probes fail.
    """
    if interval <= 0:
        raise ValueError("interval must be > 0.")
    if quiet_seconds < 0:
        raise ValueError("quiet_seconds must be >= 0.")
    if settle_seconds < 0:
        raise ValueError("settle_seconds must be >= 0.")
    if max_errors < 1:
        raise ValueError("max_errors must be >= 1.")

    def _emit(event: dict[str, Any]) -> None:
        print(json.dumps(event, ensure_ascii=False), file=out, flush=True)

    # 1. Baseline read (fail immediately on startup error so a bad doc/account never looks quiet).
    try:
        init_meta = probe_version()
        init_comments = list_comments(None)
        init_raw = read_raw_doc()
        baseline = parse_doc_snapshot(init_raw, comments=init_comments, tab_id=tab_id, tab_id_only=tab_id_only)
    except READ_ERRORS as exc:
        _emit({"kind": "error", "output_state": "error", "reasons": [f"first read failed: {_one_line(exc)}"]})
        return 1

    doc_id = str(init_meta.get("document_id") or baseline.document_id)
    last_version = init_meta.get("version")
    tracked_comments, max_comment_mod = _seed_tracked_comments(init_comments)
    comment_watermark = max_comment_mod or _utc_now_iso()
    all_known_comments: dict[str, dict[str, Any]] = {str(c["id"]): c for c in init_comments if isinstance(c, dict) and c.get("id") and not c.get("deleted")}

    emitted_answers: dict[str, str] = {a.key: a.text for a in baseline.answers if a.text}
    pending_answers: dict[str, PendingAnswer] = {}
    recent_human_answer_activity: dict[str, float] = {}

    human_dirty = False
    last_human_change_at: float | None = None
    last_human_author: str | None = None
    consecutive_errors = 0

    while True:
        sleep(interval)
        tick_now = now()
        emitted_this_tick = False

        try:
            meta = probe_version()
            delta_comments = list_comments(comment_watermark)
        except READ_ERRORS as exc:
            consecutive_errors += 1
            if consecutive_errors >= max_errors:
                _emit(
                    {
                        "kind": "error",
                        "output_state": "error",
                        "reasons": [f"{consecutive_errors} polls in a row failed; stopping. Last error: {_one_line(exc)}"],
                    }
                )
                return 1
            continue

        consecutive_errors = 0

        # 2. Comments and replies settle immediately when submitted by a non-agent account.
        if delta_comments:
            for cm in delta_comments:
                if not isinstance(cm, dict) or cm.get("deleted"):
                    continue
                cid = str(cm.get("id") or "")
                if not cid:
                    continue
                all_known_comments[cid] = cm
            comments_sha = compute_comments_sha(list(all_known_comments.values()))

            for cm in delta_comments:
                if not isinstance(cm, dict) or cm.get("deleted"):
                    continue
                cid = str(cm.get("id") or "")
                if not cid:
                    continue
                mod = str(cm.get("modifiedTime") or "")
                if mod and mod > comment_watermark:
                    comment_watermark = mod
                quote = str((cm.get("quotedFileContent") or {}).get("value") or "")
                content = str(cm.get("content") or "")
                resolved = bool(cm.get("resolved"))
                author = cm.get("author") if isinstance(cm.get("author"), dict) else {}
                item_title, orphaned = _match_comment_quote(baseline, quote)

                prev_cm = tracked_comments.get(cid)
                if prev_cm is None:
                    replies_map: dict[str, tuple[str, str | None]] = {}
                    if not ignored_accounts.matches(author):
                        _emit(
                            {
                                "kind": "comment",
                                "document_id": doc_id,
                                "settled": True,
                                "comment_id": cid,
                                "author": _author_label(author),
                                "quote": quote,
                                "text": content,
                                "resolved": resolved,
                                "item_title": item_title,
                                "orphaned": orphaned,
                                "comments_sha": comments_sha,
                                "modified_time": mod,
                                "timestamp_utc": _utc_now_iso(),
                            }
                        )
                        emitted_this_tick = True
                    for rp in cm.get("replies") or []:
                        if not isinstance(rp, dict) or rp.get("deleted"):
                            continue
                        rid = str(rp.get("id") or "")
                        if not rid:
                            continue
                        rmod = str(rp.get("modifiedTime") or "")
                        if rmod and rmod > comment_watermark:
                            comment_watermark = rmod
                        r_content = str(rp.get("content") or "")
                        r_action = rp.get("action")
                        r_author = rp.get("author") if isinstance(rp.get("author"), dict) else {}
                        replies_map[rid] = (r_content, r_action)
                        if not ignored_accounts.matches(r_author):
                            _emit(
                                {
                                    "kind": "reply",
                                    "document_id": doc_id,
                                    "settled": True,
                                    "comment_id": cid,
                                    "reply_id": rid,
                                    "author": _author_label(r_author),
                                    "quote": quote,
                                    "text": r_content,
                                    "action": r_action,
                                    "item_title": item_title,
                                    "orphaned": orphaned,
                                    "comments_sha": comments_sha,
                                    "modified_time": rmod or mod,
                                    "timestamp_utc": _utc_now_iso(),
                                }
                            )
                            emitted_this_tick = True
                    tracked_comments[cid] = _TrackedComment(
                        comment_id=cid,
                        content=content,
                        resolved=resolved,
                        quote=quote,
                        modified_time=mod,
                        replies=replies_map,
                    )
                else:
                    # Existing comment: check for head edit/resolve and new/edited replies.
                    if (content != prev_cm.content or resolved != prev_cm.resolved) and not ignored_accounts.matches(author):
                        # Only emit head-comment update when no new reply explains a resolve action,
                        # or when content itself changed.
                        new_replies_exist = any(
                            isinstance(rp, dict) and not rp.get("deleted") and str(rp.get("id") or "") not in prev_cm.replies
                            for rp in (cm.get("replies") or [])
                        )
                        if content != prev_cm.content or not new_replies_exist:
                            _emit(
                                {
                                    "kind": "comment",
                                    "document_id": doc_id,
                                    "settled": True,
                                    "updated": True,
                                    "comment_id": cid,
                                    "author": _author_label(author),
                                    "quote": quote,
                                    "text": content,
                                    "resolved": resolved,
                                    "item_title": item_title,
                                    "orphaned": orphaned,
                                    "comments_sha": comments_sha,
                                    "modified_time": mod,
                                    "timestamp_utc": _utc_now_iso(),
                                }
                            )
                            emitted_this_tick = True
                    prev_cm.content = content
                    prev_cm.resolved = resolved
                    prev_cm.quote = quote
                    prev_cm.modified_time = mod

                    for rp in cm.get("replies") or []:
                        if not isinstance(rp, dict) or rp.get("deleted"):
                            continue
                        rid = str(rp.get("id") or "")
                        if not rid:
                            continue
                        rmod = str(rp.get("modifiedTime") or "")
                        if rmod and rmod > comment_watermark:
                            comment_watermark = rmod
                        r_content = str(rp.get("content") or "")
                        r_action = rp.get("action")
                        r_author = rp.get("author") if isinstance(rp.get("author"), dict) else {}
                        prev_rp = prev_cm.replies.get(rid)
                        if prev_rp != (r_content, r_action):
                            prev_cm.replies[rid] = (r_content, r_action)
                            if not ignored_accounts.matches(r_author):
                                _emit(
                                    {
                                        "kind": "reply",
                                        "document_id": doc_id,
                                        "settled": True,
                                        "updated": prev_rp is not None,
                                        "comment_id": cid,
                                        "reply_id": rid,
                                        "author": _author_label(r_author),
                                        "quote": quote,
                                        "text": r_content,
                                        "action": r_action,
                                        "item_title": item_title,
                                        "orphaned": orphaned,
                                        "comments_sha": comments_sha,
                                        "modified_time": rmod or mod,
                                        "timestamp_utc": _utc_now_iso(),
                                    }
                                )
                                emitted_this_tick = True

        # 3. Check Drive file version bump.
        curr_version = meta.get("version")
        modifier = meta.get("last_modifying_user") if isinstance(meta.get("last_modifying_user"), dict) else {}
        if curr_version is not None and curr_version != last_version:
            last_version = curr_version
            if ignored_accounts.matches(modifier):
                # Agent edit: if no human edit is in flight, silently advance baseline so
                # agent additions/deletions never trigger a false diff on the next human edit.
                if not human_dirty:
                    try:
                        agent_raw = read_raw_doc()
                        baseline = parse_doc_snapshot(
                            agent_raw,
                            comments=list(all_known_comments.values()),
                            tab_id=tab_id,
                            tab_id_only=tab_id_only,
                        )
                        # Sync existing non-empty answers added/removed by the agent without
                        # discarding any human pending answers still waiting to settle.
                        active_keys = {a.key for a in baseline.answers}
                        for dead_key in [k for k in pending_answers if k not in active_keys]:
                            del pending_answers[dead_key]
                        for a in baseline.answers:
                            if a.key in pending_answers:
                                pending_answers[a.key].index = a.index
                            elif a.text:
                                emitted_answers[a.key] = a.text
                            else:
                                emitted_answers.pop(a.key, None)
                    except READ_ERRORS:
                        # Transient failure refreshing after agent edit; next poll or human edit recovers.
                        pass
            else:
                human_dirty = True
                last_human_change_at = tick_now
                last_human_author = _author_label(modifier)

        # 4. After quiet_seconds since the last human edit, fetch SUGGESTIONS_INLINE & diff.
        if human_dirty and last_human_change_at is not None and (tick_now - last_human_change_at) >= quiet_seconds:
            try:
                raw_doc = read_raw_doc()
                current = parse_doc_snapshot(
                    raw_doc,
                    comments=list(all_known_comments.values()),
                    tab_id=tab_id,
                    tab_id_only=tab_id_only,
                )
            except READ_ERRORS as exc:
                consecutive_errors += 1
                if consecutive_errors >= max_errors:
                    _emit(
                        {
                            "kind": "error",
                            "output_state": "error",
                            "reasons": [f"{consecutive_errors} reads in a row failed; stopping. Last error: {_one_line(exc)}"],
                        }
                    )
                    return 1
                continue

            consecutive_errors = 0

            # 4a. Diff Answer lines -> queue into pending_answers (subject to Ned's settled rule).
            current_keys = {a.key for a in current.answers}
            for gone_key in [k for k in pending_answers if k not in current_keys]:
                del pending_answers[gone_key]

            for ans in current.answers:
                prev_emitted = emitted_answers.get(ans.key, "")
                if ans.text and ans.text != prev_emitted:
                    existing = pending_answers.get(ans.key)
                    if existing is None:
                        pending_answers[ans.key] = PendingAnswer(
                            key=ans.key,
                            item_title=ans.item_title,
                            index=ans.index,
                            text=ans.text,
                            started_at=last_human_change_at,
                            last_changed_at=last_human_change_at,
                            updated=bool(prev_emitted),
                            previous_answer=prev_emitted or None,
                        )
                    else:
                        existing.index = ans.index
                        existing.item_title = ans.item_title
                        if existing.text != ans.text:
                            existing.text = ans.text
                            existing.last_changed_at = last_human_change_at
                else:
                    pending_answers.pop(ans.key, None)

            # 4b. Diff Suggestions -> emit non-agent suggestions.
            if current.suggestions_sha != baseline.suggestions_sha:
                for sid, sug in current.suggestions_by_id.items():
                    prev_sug = baseline.suggestions_by_id.get(sid)
                    if prev_sug == sug:
                        continue
                    if ignored_accounts.matches(sug.author):
                        continue
                    _emit(
                        {
                            "kind": "suggestion",
                            "document_id": doc_id,
                            "settled": True,
                            "updated": prev_sug is not None,
                            "suggestion_id": sid,
                            "author": _author_label(sug.author) or last_human_author,
                            "deleted_text": sug.deleted_text,
                            "inserted_text": sug.inserted_text,
                            "suggestions_sha": current.suggestions_sha,
                            "timestamp_utc": _utc_now_iso(),
                        }
                    )
                    emitted_this_tick = True

            # 4c. Diff Non-Answer Prose -> emit kind="text" only when prose outside Answer lines changed.
            if current.non_answer_text_sha != baseline.non_answer_text_sha:
                changed_lines = _diff_non_answer_lines(baseline.non_answer_lines, current.non_answer_lines)
                if changed_lines:
                    _emit(
                        {
                            "kind": "text",
                            "document_id": doc_id,
                            "settled": True,
                            "author": last_human_author,
                            "text_sha": current.text_sha,
                            "changed_lines": changed_lines,
                            "timestamp_utc": _utc_now_iso(),
                        }
                    )
                    emitted_this_tick = True

            baseline = current
            human_dirty = False

        # 5. Evaluate Ned's settled rule on all pending answers.
        if pending_answers:
            doc_quiet_for_settle = (not human_dirty) and (last_human_change_at is not None) and ((tick_now - last_human_change_at) >= settle_seconds)
            ordered_pending = sorted(pending_answers.values(), key=lambda p: p.index)
            current_index_by_key = {a.key: a.index for a in baseline.answers}
            to_settle: list[tuple[PendingAnswer, str]] = []
            for p in ordered_pending:
                has_later_pending = any(other.index > p.index and other.last_changed_at >= p.started_at for other in ordered_pending)
                has_later_recent = any(current_index_by_key.get(k, -1) > p.index and ts >= p.started_at for k, ts in recent_human_answer_activity.items())
                if has_later_pending or has_later_recent:
                    to_settle.append((p, "later_answer"))
                elif doc_quiet_for_settle:
                    to_settle.append((p, "quiet_timeout"))
                elif include_unsettled and p.text != p.last_unsettled_emitted_text:
                    ev: dict[str, Any] = {
                        "kind": "answer",
                        "document_id": doc_id,
                        "item_title": p.item_title,
                        "answer": p.text,
                        "settled": False,
                        "text_sha": baseline.text_sha,
                        "timestamp_utc": _utc_now_iso(),
                    }
                    if p.updated:
                        ev["updated"] = True
                        ev["previous_answer"] = p.previous_answer
                    _emit(ev)
                    p.last_unsettled_emitted_text = p.text
                    emitted_this_tick = True

            for p, reason in to_settle:
                ev = {
                    "kind": "answer",
                    "document_id": doc_id,
                    "item_title": p.item_title,
                    "answer": p.text,
                    "settled": True,
                    "settle_reason": reason,
                    "text_sha": baseline.text_sha,
                    "timestamp_utc": _utc_now_iso(),
                }
                if p.updated:
                    ev["updated"] = True
                    ev["previous_answer"] = p.previous_answer
                _emit(ev)
                emitted_answers[p.key] = p.text
                recent_human_answer_activity[p.key] = p.last_changed_at
                pending_answers.pop(p.key, None)
                emitted_this_tick = True

        if emitted_this_tick and once:
            return 0


if __name__ == "__main__":
    sys.stderr.write("nn-gdocs: Run the CLI instead: nn-gdocs watch-human-edits --help\n")
    sys.exit(2)
