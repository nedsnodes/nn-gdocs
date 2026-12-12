"""Real-time monitor for human edits, answers, suggestions, and comments on a Google Doc.

Uses lightweight Drive API metadata probes (``files.get(fields="version,...")`` and
``comments.list?startModifiedTime=...``) so long-running watchers under harnesses like
Claude Code's ``Monitor`` spend zero model tokens and print nothing when quiet.

On every Drive version change the watcher reads ``SUGGESTIONS_INLINE`` so each
``Answer:`` line gets its own change timestamp and concurrent human+agent edits are
never silently swallowed. Comments and replies emit immediately (settled at once);
``Answer:`` edits follow the user's settled rule: an answer settles once a later
``Answer:`` line below it changes strictly after this answer stopped changing, or the
doc has been quiet for ``settle_seconds``. Non-answer prose and suggestions flush after
``quiet_seconds`` of quiet.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import httpx

from nn_gdocs.agent_oauth_tokens import list_accounts
from nn_gdocs.doc_text_index import render_document_markdown, select_tab

DEFAULT_IGNORE_CONFIG_PATH = Path.home() / ".config" / "nedsnodes" / "human-edits-watch.json"
DEFAULT_STATE_DIR = Path.home() / ".local" / "state" / "nn-gdocs" / "human-edits-watch"

READ_ERRORS = (RuntimeError, OSError, ValueError, TypeError, httpx.HTTPError)

_ITEM_TITLE_PREFIX_RE = re.compile(r"^(?:Task|Question|Suggestion)\s*:", re.IGNORECASE)
_ALL_YES_PREFIX_RE = re.compile(r"^(?:All yes\s*:|To accept every recommendation below)", re.IGNORECASE)
_ANSWER_LINE_RE = re.compile(r"^Answer\s*:(.*)$", re.IGNORECASE | re.DOTALL)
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
    body_sha: str = ""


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
    coalesced_with_agent_edit: bool = False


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


def default_state_file_path(doc_id: str) -> Path:
    """Return the default state-file path for a Google Doc ID."""
    safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", doc_id)
    return DEFAULT_STATE_DIR / f"{safe_id}.json"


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
    addresses, ``users/<id>`` IDs, or explicit ``name:<Display Name>`` specs. Unknown bare
    account names raise ``ValueError`` so typos are never silently treated as display names.
    When neither ``raw_specs`` nor a config file provides entries, defaults to all locally
    configured ``nn-gdocs`` accounts.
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
        elif low.startswith("name:"):
            dn_val = tok[5:].strip().lower()
            if not dn_val:
                raise ValueError("Empty display name in --ignore-accounts 'name:' entry.")
            display_names.add(dn_val)
        elif tok in known_accounts:
            if resolve_identity is not None:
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
            known_list = ", ".join(sorted(known_accounts)) or "(none)"
            raise ValueError(
                f"Unknown --ignore-accounts entry {tok!r}: not a configured local account ({known_list}), email, users/<id>, or name:<display name>."
            )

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


def _version_delta(prev_version: str | None, curr_version: str | None) -> int | None:
    if prev_version is None or curr_version is None:
        return None
    try:
        return int(curr_version) - int(prev_version)
    except ValueError:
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
        # Convert Google Docs Shift+Enter vertical tabs to newlines inside the same paragraph.
        txt = txt.replace("\u000b", "\n")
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
    """Build a structured ``DocSnapshot`` with separate text, suggestions, and comments hashes.

    An ``Answer:`` entry is strictly the accepted text on its ``Answer:`` paragraph (including
    any Shift+Enter soft line breaks inside that same paragraph). Separate paragraphs below an
    ``Answer:`` line are never joined to the answer, so agent notes or footers added after an
    item can never contaminate a human answer.
    """
    doc_tab, _ = select_tab(raw_doc, tab_id=tab_id, id_only=tab_id_only)
    body_content = doc_tab.get("body", {}).get("content", [])

    all_accepted_lines: list[str] = []
    non_answer_lines: list[str] = []
    answers: list[AnswerEntry] = []
    item_blocks: list[tuple[str, str]] = []

    current_item_title: str | None = None
    current_item_lines: list[str] = []
    current_item_body_lines: list[str] = []
    title_counts: dict[str, int] = {}

    def _flush_item() -> None:
        nonlocal current_item_lines, current_item_body_lines
        if current_item_title is not None and current_item_lines:
            item_blocks.append((current_item_title, "\n".join(current_item_lines)))
        current_item_lines = []
        current_item_body_lines = []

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
                if stripped:
                    non_answer_lines.append(stripped)
                continue

            if not stripped:
                continue

            if is_all_bold and _ITEM_TITLE_PREFIX_RE.match(stripped):
                _flush_item()
                current_item_title = stripped
                current_item_lines = [stripped]
                current_item_body_lines = []
                non_answer_lines.append(stripped)
                continue

            if _ALL_YES_PREFIX_RE.match(stripped):
                _flush_item()
                current_item_title = "All yes"
                current_item_lines = [stripped]
                current_item_body_lines = [stripped]
                non_answer_lines.append(stripped)
                continue

            ans_match = _ANSWER_LINE_RE.match(stripped)
            if ans_match is not None:
                ans_text = ans_match.group(1).strip()
                base_title = current_item_title or f"(untitled #{len(answers) + 1})"
                occ = title_counts.get(base_title, 0) + 1
                title_counts[base_title] = occ
                key = base_title if occ == 1 else f"{base_title}#{occ}"
                body_sha = _sha256_canonical(current_item_body_lines) if current_item_body_lines else ""
                answers.append(AnswerEntry(key=key, index=len(answers), item_title=current_item_title, text=ans_text, body_sha=body_sha))
                if current_item_title is not None:
                    current_item_lines.append(stripped)
                continue

            non_answer_lines.append(stripped)
            if current_item_title is not None:
                current_item_lines.append(stripped)
                current_item_body_lines.append(stripped)
        elif "table" in el:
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
                        current_item_body_lines.append(row_str)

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


def build_state_snapshot(
    *,
    meta: dict[str, Any],
    snapshot: DocSnapshot,
    comments: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return a compact JSON-serializable state summary for ``--print-state``."""
    return {
        "kind": "state",
        "output_state": "ok",
        "document_id": str(meta.get("document_id") or snapshot.document_id),
        "version": meta.get("version"),
        "modified_time": meta.get("modified_time"),
        "last_modifying_user": meta.get("last_modifying_user"),
        "text_sha": snapshot.text_sha,
        "suggestions_sha": snapshot.suggestions_sha,
        "comments_sha": snapshot.comments_sha,
        "answers": [
            {
                "index": a.index,
                "key": a.key,
                "item_title": a.item_title,
                "text": a.text,
            }
            for a in snapshot.answers
        ],
        "suggestions_count": len(snapshot.suggestions_by_id),
        "comments_count": len([c for c in comments if isinstance(c, dict) and not c.get("deleted")]),
        "timestamp_utc": _utc_now_iso(),
    }


def _reconcile_title_renames(
    prev_body_shas: dict[str, str],
    curr_answers: list[AnswerEntry],
    emitted_answers: dict[str, str],
    pending_answers: dict[str, PendingAnswer],
    recent_human_answer_activity: dict[str, float],
) -> None:
    """Transfer answer state when an item's title changes while its body stays identical."""
    curr_keys = {a.key for a in curr_answers}
    gone_keys = [k for k in prev_body_shas if k not in curr_keys and prev_body_shas[k]]
    new_entries = [a for a in curr_answers if a.key not in prev_body_shas and a.body_sha]
    if not gone_keys or not new_entries:
        return

    gone_sha_counts = Counter(prev_body_shas[k] for k in gone_keys)
    new_sha_counts = Counter(a.body_sha for a in new_entries)
    gone_by_sha = {prev_body_shas[k]: k for k in gone_keys if gone_sha_counts[prev_body_shas[k]] == 1}

    for entry in new_entries:
        if new_sha_counts[entry.body_sha] != 1:
            continue
        old_key = gone_by_sha.get(entry.body_sha)
        if old_key is None or old_key == entry.key:
            continue
        if old_key in emitted_answers and entry.key not in emitted_answers:
            emitted_answers[entry.key] = emitted_answers.pop(old_key)
        if old_key in pending_answers and entry.key not in pending_answers:
            p = pending_answers.pop(old_key)
            p.key = entry.key
            p.item_title = entry.item_title
            p.index = entry.index
            pending_answers[entry.key] = p
        if old_key in recent_human_answer_activity and entry.key not in recent_human_answer_activity:
            recent_human_answer_activity[entry.key] = recent_human_answer_activity.pop(old_key)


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
    prev_counts = Counter(prev_lines)
    curr_counts = Counter(curr_lines)
    changed: list[str] = []
    seen_added: Counter[str] = Counter()
    for ln in curr_lines:
        extra = curr_counts[ln] - prev_counts[ln]
        if extra > 0 and seen_added[ln] < extra:
            changed.append(f"+ {ln}")
            seen_added[ln] += 1
    seen_removed: Counter[str] = Counter()
    for ln in prev_lines:
        missing = prev_counts[ln] - curr_counts[ln]
        if missing > 0 and seen_removed[ln] < missing:
            changed.append(f"- {ln}")
            seen_removed[ln] += 1
    return changed[:20]


def _apply_agent_line_delta(base_lines: list[str], prev_lines: list[str], curr_lines: list[str]) -> list[str]:
    """Apply an agent's line additions/removals onto ``base_lines`` without disturbing pending human lines."""
    prev_counts = Counter(prev_lines)
    curr_counts = Counter(curr_lines)
    to_remove = prev_counts - curr_counts
    to_add = curr_counts - prev_counts

    updated: list[str] = []
    for ln in base_lines:
        if to_remove[ln] > 0:
            to_remove[ln] -= 1
            continue
        updated.append(ln)
    for ln in curr_lines:
        if to_add[ln] > 0:
            updated.append(ln)
            to_add[ln] -= 1
    return updated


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


def _load_watch_state(state_file: Path, doc_id: str) -> dict[str, Any] | None:
    """Load persisted watcher state; fail loudly if the state file is corrupt or for another doc."""
    if not state_file.exists():
        return None
    try:
        raw = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Cannot read watch state file {state_file}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt watch state file {state_file} (invalid JSON): {exc}") from exc
    if not isinstance(raw, dict):
        raise TypeError(f"Corrupt watch state file {state_file}: root must be a JSON object.")
    if raw.get("document_id") != doc_id:
        raise ValueError(f"Watch state file {state_file} belongs to document {raw.get('document_id')!r}, not {doc_id!r}.")
    if not isinstance(raw.get("emitted_answers", {}), dict) or not isinstance(raw.get("tracked_comments", {}), dict):
        raise TypeError(f"Corrupt watch state file {state_file}: emitted_answers and tracked_comments must be JSON objects.")
    if not isinstance(raw.get("answer_body_shas", {}), dict):
        raise TypeError(f"Corrupt watch state file {state_file}: answer_body_shas must be a JSON object.")
    for cid, tc in (raw.get("tracked_comments") or {}).items():
        if not isinstance(tc, dict):
            raise TypeError(f"Corrupt watch state file {state_file}: tracked_comments[{cid!r}] must be a JSON object.")
        replies = tc.get("replies", {})
        if not isinstance(replies, dict):
            raise TypeError(f"Corrupt watch state file {state_file}: tracked_comments[{cid!r}].replies must be a JSON object.")
        for rid, val in replies.items():
            if not isinstance(val, list) or len(val) < 2:
                raise TypeError(f"Corrupt watch state file {state_file}: tracked_comments[{cid!r}].replies[{rid!r}] must be a [content, action] list.")
    if "non_answer_lines" in raw and raw["non_answer_lines"] is not None and not isinstance(raw["non_answer_lines"], list):
        raise TypeError(f"Corrupt watch state file {state_file}: non_answer_lines must be a JSON list.")
    if "suggestions_by_id" in raw and raw["suggestions_by_id"] is not None:
        if not isinstance(raw["suggestions_by_id"], dict):
            raise TypeError(f"Corrupt watch state file {state_file}: suggestions_by_id must be a JSON object.")
        for sid, s_val in raw["suggestions_by_id"].items():
            if not isinstance(s_val, dict):
                raise TypeError(f"Corrupt watch state file {state_file}: suggestions_by_id[{sid!r}] must be a JSON object.")
    return raw


def _save_watch_state(
    state_file: Path | None,
    *,
    doc_id: str,
    emitted_answers: dict[str, str],
    answer_body_shas: dict[str, str],
    tracked_comments: dict[str, _TrackedComment],
    comment_watermark: str,
    emitted_baseline: DocSnapshot,
) -> None:
    if state_file is None:
        return
    payload = {
        "version": 1,
        "document_id": doc_id,
        "emitted_answers": dict(emitted_answers),
        "answer_body_shas": dict(answer_body_shas),
        "comment_watermark": comment_watermark,
        "tracked_comments": {
            cid: {
                "content": tc.content,
                "resolved": tc.resolved,
                "quote": tc.quote,
                "modified_time": tc.modified_time,
                "replies": {rid: [r_content, r_action] for rid, (r_content, r_action) in tc.replies.items()},
            }
            for cid, tc in tracked_comments.items()
        },
        "non_answer_lines": list(emitted_baseline.non_answer_lines),
        "suggestions_by_id": {sid: {"deleted_text": s.deleted_text, "inserted_text": s.inserted_text} for sid, s in emitted_baseline.suggestions_by_id.items()},
    }
    state_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_file.with_suffix(state_file.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, state_file)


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
    state_file: Path | None = None,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
) -> int:
    """Poll a Google Doc for human edits, answers, suggestions, and comments.

    Emits one JSON line per event to ``out`` and prints nothing to ``out`` when quiet.
    Logs transient and fatal error summaries (prefixed with ``nn-gdocs: ``) to ``err``.
    Returns ``0`` when ``once=True`` after emitting events, or ``1`` with one JSON error
    line on stdout when the first read fails or ``max_errors`` consecutive ticks fail.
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

    def _log_err(msg: str) -> None:
        print(f"nn-gdocs: {_one_line(msg)}", file=err, flush=True)

    # 1. Baseline read (fail immediately on startup error so a bad doc/account never looks quiet).
    try:
        init_meta = probe_version()
        init_comments = list_comments(None)
        init_raw = read_raw_doc()
        init_snapshot = parse_doc_snapshot(init_raw, comments=init_comments, tab_id=tab_id, tab_id_only=tab_id_only)
    except READ_ERRORS as exc:
        msg = f"first read failed: {_one_line(exc)}"
        _log_err(f"human-edits-watch {msg}")
        _emit({"kind": "error", "output_state": "error", "reasons": [msg]})
        return 1

    doc_id = str(init_meta.get("document_id") or init_snapshot.document_id)
    last_version = init_meta.get("version")
    all_known_comments: dict[str, dict[str, Any]] = {str(c["id"]): c for c in init_comments if isinstance(c, dict) and c.get("id") and not c.get("deleted")}

    last_read = init_snapshot
    emitted_baseline = init_snapshot
    answer_body_shas: dict[str, str] = {a.key: a.body_sha for a in init_snapshot.answers}
    pending_answers: dict[str, PendingAnswer] = {}
    recent_human_answer_activity: dict[str, float] = {}
    prose_dirty = False
    last_human_change_at: float | None = None
    last_human_author: str | None = None
    emitted_on_startup = False

    def _process_comments(delta_comments: list[dict[str, Any]], snapshot_for_anchor: DocSnapshot) -> bool:
        nonlocal comment_watermark
        emitted_any = False
        if not delta_comments:
            return False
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
            item_title, orphaned = _match_comment_quote(snapshot_for_anchor, quote)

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
                    emitted_any = True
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
                        emitted_any = True
                tracked_comments[cid] = _TrackedComment(
                    comment_id=cid,
                    content=content,
                    resolved=resolved,
                    quote=quote,
                    modified_time=mod,
                    replies=replies_map,
                )
            else:
                if (content != prev_cm.content or resolved != prev_cm.resolved) and not ignored_accounts.matches(author):
                    new_replies_exist = any(
                        isinstance(rp, dict) and not rp.get("deleted") and str(rp.get("id") or "") not in prev_cm.replies for rp in (cm.get("replies") or [])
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
                        emitted_any = True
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
                            emitted_any = True
        return emitted_any

    try:
        saved = _load_watch_state(state_file, doc_id) if state_file is not None else None
    except (ValueError, TypeError) as exc:
        msg = f"state file error: {_one_line(exc)}"
        _log_err(f"human-edits-watch {msg}")
        _emit({"kind": "error", "output_state": "error", "reasons": [msg]})
        return 2
    if saved is not None:
        startup_now = now()
        emitted_answers = {str(k): str(v) for k, v in (saved.get("emitted_answers") or {}).items()}
        saved_body_shas = {str(k): str(v) for k, v in (saved.get("answer_body_shas") or {}).items()}
        _reconcile_title_renames(saved_body_shas, init_snapshot.answers, emitted_answers, pending_answers, recent_human_answer_activity)

        tracked_comments = {}
        for cid, raw_tc in (saved.get("tracked_comments") or {}).items():
            if not isinstance(raw_tc, dict):
                continue
            replies_raw = raw_tc.get("replies") or {}
            replies_map = {str(rid): (str(val[0]), val[1]) for rid, val in replies_raw.items() if isinstance(val, list) and len(val) >= 2}
            tracked_comments[str(cid)] = _TrackedComment(
                comment_id=str(cid),
                content=str(raw_tc.get("content") or ""),
                resolved=bool(raw_tc.get("resolved")),
                quote=str(raw_tc.get("quote") or ""),
                modified_time=str(raw_tc.get("modified_time") or ""),
                replies=replies_map,
            )
        comment_watermark = str(saved.get("comment_watermark") or _utc_now_iso())

        # Restore persisted prose/suggestions baseline so changes made while down are detected.
        saved_lines = saved.get("non_answer_lines")
        saved_sugs = saved.get("suggestions_by_id")
        if isinstance(saved_lines, list) and isinstance(saved_sugs, dict):
            restored_sugs = {
                str(sid): SuggestionSnapshot(
                    suggestion_id=str(sid),
                    deleted_text=str(v.get("deleted_text") or ""),
                    inserted_text=str(v.get("inserted_text") or ""),
                    author={},
                )
                for sid, v in saved_sugs.items()
                if isinstance(v, dict)
            }
            emitted_baseline = replace(
                init_snapshot,
                non_answer_lines=[str(x) for x in saved_lines],
                non_answer_text_sha=_sha256_canonical([str(x) for x in saved_lines]),
                suggestions_by_id=restored_sugs,
                suggestions_sha=_sha256_canonical(
                    [{"id": sid, "deleted": s.deleted_text, "inserted": s.inserted_text} for sid, s in sorted(restored_sugs.items())]
                ),
            )
            if init_snapshot.non_answer_text_sha != emitted_baseline.non_answer_text_sha or init_snapshot.suggestions_sha != emitted_baseline.suggestions_sha:
                if not ignored_accounts.matches(init_meta.get("last_modifying_user")):
                    prose_dirty = True
                    last_human_change_at = startup_now
                else:
                    emitted_baseline = init_snapshot

        # Reconcile answers present in the live doc against persisted emitted_answers so
        # answers typed before a restart / --once exit are never silently swallowed.
        live_keys = {a.key for a in init_snapshot.answers}
        for stale_key in [k for k in emitted_answers if k not in live_keys]:
            emitted_answers.pop(stale_key, None)
        for ans in init_snapshot.answers:
            if not ans.text:
                emitted_answers.pop(ans.key, None)
                continue
            prev_emitted = emitted_answers.get(ans.key, "")
            if ans.text != prev_emitted:
                pending_answers[ans.key] = PendingAnswer(
                    key=ans.key,
                    item_title=ans.item_title,
                    index=ans.index,
                    text=ans.text,
                    started_at=startup_now,
                    last_changed_at=startup_now,
                    updated=bool(prev_emitted),
                    previous_answer=prev_emitted or None,
                )
                last_human_change_at = startup_now

        emitted_on_startup = _process_comments(init_comments, init_snapshot)
    else:
        tracked_comments, max_comment_mod = _seed_tracked_comments(init_comments)
        comment_watermark = max_comment_mod or _utc_now_iso()
        emitted_answers = {a.key: a.text for a in init_snapshot.answers if a.text}

    _save_watch_state(
        state_file,
        doc_id=doc_id,
        emitted_answers=emitted_answers,
        answer_body_shas=answer_body_shas,
        tracked_comments=tracked_comments,
        comment_watermark=comment_watermark,
        emitted_baseline=emitted_baseline,
    )
    if emitted_on_startup and once:
        return 0

    consecutive_errors = 0

    def _handle_tick_error(exc: Exception, phase: str) -> int | None:
        nonlocal consecutive_errors
        consecutive_errors += 1
        err_text = _one_line(exc)
        if consecutive_errors >= max_errors:
            msg = f"{consecutive_errors} ticks in a row failed ({phase}); stopping. Last error: {err_text}"
            _log_err(f"human-edits-watch {msg}")
            _emit({"kind": "error", "output_state": "error", "reasons": [msg]})
            return 1
        _log_err(f"human-edits-watch transient error ({consecutive_errors}/{max_errors}, {phase}): {err_text}")
        return None

    while True:
        sleep(interval)
        tick_now = now()
        emitted_this_tick = False
        state_changed = False

        try:
            meta = probe_version()
            delta_comments = list_comments(comment_watermark)
        except READ_ERRORS as exc:
            rc = _handle_tick_error(exc, "probe")
            if rc is not None:
                return rc
            continue

        # 2. Comments and replies settle immediately when submitted by a non-agent account.
        if delta_comments:
            if _process_comments(delta_comments, last_read):
                emitted_this_tick = True
            state_changed = True

        # 3. Check Drive file version bump. Read on every version change so every Answer:
        # gets its own change timestamp and no concurrent human+agent edit can be lost.
        curr_version = meta.get("version")
        modifier = meta.get("last_modifying_user") if isinstance(meta.get("last_modifying_user"), dict) else {}
        if curr_version is not None and curr_version != last_version:
            delta = _version_delta(last_version, curr_version)
            candidate_clean_agent = ignored_accounts.matches(modifier) and delta == 1
            try:
                raw_doc = read_raw_doc()
                is_clean_agent = False
                if candidate_clean_agent:
                    after_meta = probe_version()
                    after_version = after_meta.get("version")
                    after_modifier = after_meta.get("last_modifying_user") if isinstance(after_meta.get("last_modifying_user"), dict) else {}
                    if after_version == curr_version and ignored_accounts.matches(after_modifier):
                        is_clean_agent = True
                    elif after_modifier:
                        # Do NOT advance curr_version to after_version: raw_doc may have been read
                        # before after_version landed, so keeping curr_version forces the next tick
                        # to re-read after_version cleanly instead of losing edits between read and probe.
                        modifier = after_modifier
                current = parse_doc_snapshot(
                    raw_doc,
                    comments=list(all_known_comments.values()),
                    tab_id=tab_id,
                    tab_id_only=tab_id_only,
                )
            except READ_ERRORS as exc:
                # Do NOT advance last_version on failure; next tick retries cleanly.
                rc = _handle_tick_error(exc, "read")
                if rc is not None:
                    return rc
                continue

            _reconcile_title_renames(answer_body_shas, current.answers, emitted_answers, pending_answers, recent_human_answer_activity)
            prev_read_answers = {a.key: a.text for a in last_read.answers}

            if is_clean_agent:
                # Agent-attributed bump: silently absorb non-answer prose, item additions/deletions,
                # and blank Answer: lines, but NEVER swallow a new or changed non-empty Answer: line
                # into emitted_answers (live Drive coalesces rapid human+agent edits within ~15-30s
                # into a single +1 version bump attributed to the agent).
                if not prose_dirty:
                    emitted_baseline = current
                else:
                    adjusted_lines = _apply_agent_line_delta(emitted_baseline.non_answer_lines, last_read.non_answer_lines, current.non_answer_lines)
                    adjusted_sugs = dict(emitted_baseline.suggestions_by_id)
                    for sid, sug in current.suggestions_by_id.items():
                        if ignored_accounts.matches(sug.author):
                            adjusted_sugs[sid] = sug
                    emitted_baseline = replace(
                        emitted_baseline,
                        non_answer_lines=adjusted_lines,
                        non_answer_text_sha=_sha256_canonical(adjusted_lines),
                        suggestions_by_id=adjusted_sugs,
                        suggestions_sha=_sha256_canonical(
                            [{"id": sid, "deleted": s.deleted_text, "inserted": s.inserted_text} for sid, s in sorted(adjusted_sugs.items())]
                        ),
                    )
                active_keys = {a.key for a in current.answers}
                for dead_key in [k for k in pending_answers if k not in active_keys]:
                    del pending_answers[dead_key]
                for dead_key in [k for k in emitted_answers if k not in active_keys]:
                    del emitted_answers[dead_key]
                for ans in current.answers:
                    if not ans.text:
                        pending_answers.pop(ans.key, None)
                        emitted_answers.pop(ans.key, None)
                        continue
                    prev_emitted = emitted_answers.get(ans.key, "")
                    if ans.text == prev_emitted:
                        pending_answers.pop(ans.key, None)
                        continue
                    existing = pending_answers.get(ans.key)
                    if existing is None:
                        if ans.text != prev_read_answers.get(ans.key, ""):
                            pending_answers[ans.key] = PendingAnswer(
                                key=ans.key,
                                item_title=ans.item_title,
                                index=ans.index,
                                text=ans.text,
                                started_at=tick_now,
                                last_changed_at=tick_now,
                                updated=bool(prev_emitted),
                                previous_answer=prev_emitted or None,
                                coalesced_with_agent_edit=True,
                            )
                            last_human_change_at = tick_now
                    else:
                        existing.index = ans.index
                        existing.item_title = ans.item_title
                        if existing.text != ans.text:
                            existing.text = ans.text
                            existing.last_changed_at = tick_now
                            existing.coalesced_with_agent_edit = True
                            last_human_change_at = tick_now
            else:
                # Human edit, or multi-edit / concurrent window where a human may have edited.
                is_mixed_agent_modifier = ignored_accounts.matches(modifier)
                if current.text_sha != last_read.text_sha or current.suggestions_sha != last_read.suggestions_sha:
                    last_human_change_at = tick_now
                # A text event names an editor only if they alone changed the text it reports: filling in an Answer: line
                # claims no other lines, and lines an agent may have written have no known author.
                if current.non_answer_text_sha != last_read.non_answer_text_sha or current.suggestions_sha != last_read.suggestions_sha:
                    label = None if is_mixed_agent_modifier else _author_label(modifier)
                    last_human_author = label if not prose_dirty or label == last_human_author else None

                current_keys = {a.key for a in current.answers}
                for gone_key in [k for k in pending_answers if k not in current_keys]:
                    del pending_answers[gone_key]
                for gone_key in [k for k in emitted_answers if k not in current_keys]:
                    del emitted_answers[gone_key]

                for ans in current.answers:
                    if not ans.text:
                        # Retracted/cleared answer: forget prior emission so retyping re-emits.
                        pending_answers.pop(ans.key, None)
                        emitted_answers.pop(ans.key, None)
                        continue
                    prev_emitted = emitted_answers.get(ans.key, "")
                    if ans.text == prev_emitted:
                        pending_answers.pop(ans.key, None)
                        continue
                    existing = pending_answers.get(ans.key)
                    if existing is None:
                        pending_answers[ans.key] = PendingAnswer(
                            key=ans.key,
                            item_title=ans.item_title,
                            index=ans.index,
                            text=ans.text,
                            started_at=tick_now,
                            last_changed_at=tick_now,
                            updated=bool(prev_emitted),
                            previous_answer=prev_emitted or None,
                            coalesced_with_agent_edit=is_mixed_agent_modifier,
                        )
                    else:
                        existing.index = ans.index
                        existing.item_title = ans.item_title
                        if existing.text != ans.text:
                            existing.text = ans.text
                            existing.last_changed_at = tick_now
                            if is_mixed_agent_modifier:
                                existing.coalesced_with_agent_edit = True

                if current.non_answer_text_sha != emitted_baseline.non_answer_text_sha or current.suggestions_sha != emitted_baseline.suggestions_sha:
                    prose_dirty = True

            last_read = current
            answer_body_shas = {a.key: a.body_sha for a in current.answers}
            last_version = curr_version
            state_changed = True

        # Reset error counter ONLY after the entire tick's I/O succeeded.
        consecutive_errors = 0

        # 4. After quiet_seconds since the last human edit, flush non-answer prose & suggestions.
        if prose_dirty and last_human_change_at is not None and (tick_now - last_human_change_at) >= quiet_seconds:
            if last_read.suggestions_sha != emitted_baseline.suggestions_sha:
                for sid, sug in last_read.suggestions_by_id.items():
                    prev_sug = emitted_baseline.suggestions_by_id.get(sid)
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
                            "suggestions_sha": last_read.suggestions_sha,
                            "timestamp_utc": _utc_now_iso(),
                        }
                    )
                    emitted_this_tick = True

            if last_read.non_answer_text_sha != emitted_baseline.non_answer_text_sha:
                changed_lines = _diff_non_answer_lines(emitted_baseline.non_answer_lines, last_read.non_answer_lines)
                if changed_lines:
                    _emit(
                        {
                            "kind": "text",
                            "document_id": doc_id,
                            "settled": True,
                            "author": last_human_author or "unknown",
                            "text_sha": last_read.text_sha,
                            "changed_lines": changed_lines,
                            "timestamp_utc": _utc_now_iso(),
                        }
                    )
                    emitted_this_tick = True

            emitted_baseline = last_read
            prose_dirty = False
            # The next window names its own editor; never carry this one's over.
            last_human_author = None
            state_changed = True

        # 5. Evaluate the user's settled rule on all pending answers.
        if pending_answers:
            doc_quiet_for_settle = (last_human_change_at is not None) and ((tick_now - last_human_change_at) >= settle_seconds)
            ordered_pending = sorted(pending_answers.values(), key=lambda p: p.index)
            current_index_by_key = {a.key: a.index for a in last_read.answers}
            to_settle: list[tuple[PendingAnswer, str]] = []
            for p in ordered_pending:
                # Settle via later_answer ONLY if a later answer changed strictly AFTER p stopped changing.
                has_later_pending = any(other.index > p.index and other.last_changed_at > p.last_changed_at for other in ordered_pending)
                has_later_recent = any(current_index_by_key.get(k, -1) > p.index and ts > p.last_changed_at for k, ts in recent_human_answer_activity.items())
                if has_later_pending or has_later_recent:
                    to_settle.append((p, "later_answer"))
                elif doc_quiet_for_settle:
                    to_settle.append((p, "quiet_timeout"))
                elif include_unsettled and (tick_now - p.last_changed_at) >= quiet_seconds and p.text != p.last_unsettled_emitted_text:
                    ev: dict[str, Any] = {
                        "kind": "answer",
                        "document_id": doc_id,
                        "item_title": p.item_title,
                        "answer": p.text,
                        "settled": False,
                        "text_sha": last_read.text_sha,
                        "timestamp_utc": _utc_now_iso(),
                    }
                    if p.updated:
                        ev["updated"] = True
                        ev["previous_answer"] = p.previous_answer
                    if p.coalesced_with_agent_edit:
                        ev["coalesced_with_agent_edit"] = True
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
                    "text_sha": last_read.text_sha,
                    "timestamp_utc": _utc_now_iso(),
                }
                if p.updated:
                    ev["updated"] = True
                    ev["previous_answer"] = p.previous_answer
                if p.coalesced_with_agent_edit:
                    ev["coalesced_with_agent_edit"] = True
                _emit(ev)
                emitted_answers[p.key] = p.text
                recent_human_answer_activity[p.key] = p.last_changed_at
                pending_answers.pop(p.key, None)
                emitted_this_tick = True
                state_changed = True

        if state_changed:
            _save_watch_state(
                state_file,
                doc_id=doc_id,
                emitted_answers=emitted_answers,
                answer_body_shas=answer_body_shas,
                tracked_comments=tracked_comments,
                comment_watermark=comment_watermark,
                emitted_baseline=emitted_baseline,
            )

        if emitted_this_tick and once:
            return 0


if __name__ == "__main__":
    sys.stderr.write("nn-gdocs: Run the CLI instead: nn-gdocs human-edits-watch --help\n")
    sys.exit(2)
