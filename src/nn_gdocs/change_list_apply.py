"""Apply a change list to Google Docs in one call per doc: read once, locate, write once, verify.

Each change is one of:
  {"op": "replace", "find": TEXT, "text": NEW_TEXT, "occurrence": N?}   (NEW_TEXT "" deletes)
  {"op": "insert_after", "find": TEXT, "text": NEW_TEXT, "occurrence": N?}
  {"op": "append", "text": NEW_TEXT}
  {"op": "comment", "find": TEXT, "text": COMMENT, "occurrence": N?}
  {"op": "reply", "comment_id" | "suggestion_id": ID, "text": REPLY, "resolve": bool?}
  {"op": "table_row_insert", "find": TEXT_IN_A_ROW, "cells": [CELL_TEXT, ...], "occurrence": N?}  (new row below that row)
  {"op": "table_cell_set", "row_key": FIRST_CELL, "column": HEADER, "text": NEW, "expect": OLD?}  (compare-and-swap with expect)
and may name its doc with "doc" (ID or URL); changes are grouped into one write per doc.

Every change is located against the same read. A change that can't be placed safely (text not found,
found several times with no occurrence given, touching a pending suggestion or another change in the
batch) is refused and reported; the rest go out in one documents.batchUpdate pinned to the read's
revision, so nothing lands on text the tool did not see. The doc is then re-read and compared with the
text the plan predicts, which confirms every text change and returns each edited paragraph, so the
caller needs no separate verify read.
"""

from __future__ import annotations

import bisect
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Literal

from nn_gdocs.doc_text_index import (
    _HEADER_LAST_EDIT_RE,
    _HEADER_LINE_START_RE,
    _MAX_HEADER_PARAGRAPHS,
    TextRange,
    _build_char_index_map_with_links,
    _extract_header_elements,
    body_end_index,
    body_ends_in_link,
    bulleted_paragraph_starts,
    find_needle_positions,
    find_text_range,
    paragraph_at,
    select_tab,
)
from nn_gdocs.google_docs_client import (
    GoogleDocsClient,
    LastEditStamp,
    _build_inline_link_style_requests,
    build_append_requests,
    build_insert_after_requests,
    build_insert_comment_requests,
    build_replace_requests,
    build_reply_comment_requests,
    doc_url,
    extract_doc_and_tab,
    parse_inline_links,
    parse_write_text,
    plan_last_edit_stamp,
)
from nn_gdocs.nn_gdocs_errors import ApiNotFoundError, RevisionConflictError

ChangeMode = Literal["auto", "edit", "suggest"]
CHANGE_OPS = ("replace", "insert_after", "append", "comment", "reply", "table_row_insert", "table_cell_set")
_CONTEXT_CHARS = 60
_PARAGRAPH_CLIP = 240
_SUGGEST_TAG_RE = re.compile(r"(?<![\w-])#suggest(?![\w-])")
_ANY_TAG_RE = re.compile(r"(?<![\w-])#[a-z]")


@dataclass
class _Located:
    """One planned write: its doc index span (for ordering and overlap) and its edit in visible-text space."""

    indices: list[int]  # caller's change indices this write carries (several for merged appends; [] for the stamp)
    start: int
    end: int
    requests: list[dict[str, Any]]
    text_pos: int | None = None  # where the edit sits in the visible text; None for comments
    old_len: int = 0
    new_text: str = ""
    row_insert: bool = False  # a table_row_insert; several below the same row may share a point


@dataclass
class ChangesPlan:
    write_mode: str
    mode_reason: str
    revision_id: str | None
    visible_text: str
    results: list[dict[str, Any]]
    located: list[_Located] = field(default_factory=list)
    last_edit: LastEditStamp | None = None
    requests: list[dict[str, Any]] = field(default_factory=list)


def _visible_text(raw: dict[str, Any], tab_id: str | None, tab_id_only: bool, *, skip_insertions: bool) -> str:
    doc_tab, _ = select_tab(raw, tab_id=tab_id, id_only=tab_id_only)
    text, *_ = _build_char_index_map_with_links(doc_tab.get("body", {}).get("content", []), skip_suggested_insertions=skip_insertions)
    return text


def _suggestion_spans(doc_tab: dict[str, Any]) -> list[tuple[int, int]]:
    """Return [start, end) index spans of every text run carrying a pending suggested insertion or deletion."""
    spans: list[tuple[int, int]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            run = node.get("textRun")
            if isinstance(run, dict) and (run.get("suggestedInsertionIds") or run.get("suggestedDeletionIds")):
                spans.append((int(node.get("startIndex", 0)), int(node.get("endIndex", 0))))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(doc_tab.get("body", {}).get("content", []))
    return spans


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """True if two [start, end) spans share a character, or a point insert falls strictly inside a span."""
    (s1, e1), (s2, e2) = a, b
    if s1 == e1 and s2 == e2:
        return s1 == s2
    if s1 == e1:
        return s2 < s1 < e2
    if s2 == e2:
        return s1 < s2 < e1
    return s1 < e2 and s2 < e1


def _snippet(text: str, pos: int, length: int) -> str:
    return text[max(0, pos - _CONTEXT_CHARS) : pos + length + _CONTEXT_CHARS].replace("\n", " ⏎ ")


def _paragraph_at(text: str, pos: int) -> str:
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    para = text[start : end if end != -1 else len(text)]
    return para if len(para) <= _PARAGRAPH_CLIP else para[:_PARAGRAPH_CLIP] + "…"


def resolve_write_mode(raw: dict[str, Any], mode: ChangeMode, tab_id: str | None, tab_id_only: bool) -> tuple[str, str]:
    """Pick EDIT or SUGGEST: an explicit mode wins; "auto" reads the doc's header line for #suggest (else #edit)."""
    if mode == "edit":
        return "EDIT", "mode=edit was passed"
    if mode == "suggest":
        return "SUGGEST", "mode=suggest was passed"
    doc_tab, _ = select_tab(raw, tab_id=tab_id, id_only=tab_id_only)
    body = doc_tab.get("body", {}).get("content", [])
    # The header block ends at the first horizontal rule. Without one, the header is the doc's metadata line: the
    # first of the first few paragraphs that starts with "Index:" or "Owner:" and carries a #tag. Body prose never
    # counts, even near the top, since it may mention #suggest (as an instructions doc's rules or a checkpoint
    # doc's notes do). Accepted text only, so a pending suggestion can neither add nor hide the tag.
    header_block = _extract_header_elements(body)
    if header_block:
        text, *_ = _build_char_index_map_with_links(header_block, skip_suggested_insertions=True)
    else:
        text = _header_line_text([el for el in body if "paragraph" in el][:_MAX_HEADER_PARAGRAPHS])
    if _SUGGEST_TAG_RE.search(text):
        return "SUGGEST", "the doc's header carries #suggest"
    return "EDIT", "the doc's header has no #suggest tag, so #edit (the default) applies"


def _header_line_text(paragraphs: list[dict[str, Any]]) -> str:
    """Return the accepted text of the first "Index:"/"Owner:" line carrying a #tag, or "" when there is none."""
    for el in paragraphs:
        text, *_ = _build_char_index_map_with_links([el], skip_suggested_insertions=True)
        text = text.strip()
        if _HEADER_LINE_START_RE.match(text) and _ANY_TAG_RE.search(text):
            return text
    return ""


def _refuse(index: int, op: str, status: str, reason: str, **extra: Any) -> dict[str, Any]:
    return {"index": index, "op": op, "status": status, "reason": reason, **extra}


def plan_doc_changes(
    raw: dict[str, Any],
    changes: list[dict[str, Any]],
    *,
    mode: ChangeMode = "auto",
    tab_id: str | None = None,
    tab_id_only: bool = False,
    dry_run: bool = False,
) -> ChangesPlan:
    """Locate every change against one read of the doc and build one index-safe batchUpdate request list."""
    write_mode, mode_reason = resolve_write_mode(raw, mode, tab_id, tab_id_only)
    is_edit = write_mode == "EDIT"
    doc_tab, resolved_tab = select_tab(raw, tab_id=tab_id, id_only=tab_id_only)
    body = doc_tab.get("body", {}).get("content", [])
    full_text, char_starts, *_ = _build_char_index_map_with_links(body, skip_suggested_insertions=is_edit)
    bullet_starts = bulleted_paragraph_starts(body, doc_tab.get("lists") or {})
    pending = _suggestion_spans(doc_tab)
    plan = ChangesPlan(write_mode, mode_reason, raw.get("revisionId"), full_text, results=[])
    replies: list[dict[str, Any]] = []
    appends: list[tuple[int, str]] = []

    for i, change in enumerate(changes):
        op = str(change.get("op", ""))
        text = change.get("text")
        if op not in CHANGE_OPS:
            plan.results.append(_refuse(i, op, "invalid", f"op must be one of {', '.join(CHANGE_OPS)}"))
            continue
        cells = change.get("cells")
        if op == "table_row_insert":
            if not isinstance(cells, list) or not cells or not all(isinstance(c, str) for c in cells):
                plan.results.append(_refuse(i, op, "invalid", "cells must be a non-empty list of strings, one per column"))
                continue
        elif not isinstance(text, str) or (op not in ("replace", "table_cell_set") and not text):
            plan.results.append(_refuse(i, op, "invalid", 'text must be a string, non-empty except for replace and table_cell_set, where "" deletes'))
            continue
        if op == "append":
            appends.append((i, text))
            plan.results.append({"index": i, "op": op, "status": "would_apply"})
            continue
        try:
            if op == "reply":
                replies.extend(
                    build_reply_comment_requests(
                        comment_id=change.get("comment_id"),
                        content=text,
                        suggestion_id=change.get("suggestion_id"),
                        action="RESOLVE" if change.get("resolve") else None,
                    )["requests"]
                )
                plan.results.append({"index": i, "op": op, "status": "would_apply"})
                continue
            if op == "table_cell_set":
                find = str(change.get("row_key") or "")
                found = _plan_table_cell_set(body, change, i, write_mode=write_mode, is_edit=is_edit, tab=resolved_tab, char_starts=char_starts)
                if isinstance(found, dict):
                    plan.results.append(found)
                    continue
                loc, span = found, (found.start, found.end)
            else:
                find = change.get("find")
                if not isinstance(find, str) or not find:
                    plan.results.append(_refuse(i, op, "invalid", "find must be a non-empty string"))
                    continue
                # The same positions find_text_range counts, a read's "- item" matching a real list item included.
                hits = find_needle_positions(full_text, char_starts, find, bullet_starts)
                occurrence = change.get("occurrence")
                if occurrence is not None and (not isinstance(occurrence, int) or isinstance(occurrence, bool) or occurrence < 1):
                    plan.results.append(_refuse(i, op, "invalid", f"occurrence must be a whole number from 1 up, not {occurrence!r}"))
                    continue
                if not hits:
                    plan.results.append(_refuse(i, op, "not_found", f"find text {find!r} is not in the doc as it reads now"))
                    continue
                if occurrence is None and len(hits) > 1:
                    matches = [_snippet(full_text, p, n) for p, n in hits[:3]]
                    reason = f"find text {find!r} occurs {len(hits)} times; pass occurrence (1-based) or a longer find"
                    plan.results.append(_refuse(i, op, "ambiguous", reason, matches=matches))
                    continue
                nth = occurrence or 1
                if not 1 <= nth <= len(hits):
                    plan.results.append(_refuse(i, op, "not_found", f"find text {find!r} occurs {len(hits)} times, so occurrence {nth} does not exist"))
                    continue
                target = find_text_range(raw, find, occurrence=nth, tab_id=tab_id, tab_id_only=tab_id_only, skip_suggested_insertions=is_edit)
                pos, match_len = hits[nth - 1]
                if op == "insert_after":
                    span = (target.end_index, target.end_index)
                    place = paragraph_at(raw, target.end_index, tab_id=tab_id, tab_id_only=tab_id_only)
                    reqs = build_insert_after_requests(
                        target, text, write_mode=write_mode, at_paragraph_start=place.at_start, at_paragraph_end=place.at_text_end
                    )["requests"]
                    new_text = parse_write_text(text, first_line_starts_paragraph=place.at_start)[0]
                    loc = _Located([i], *span, reqs, text_pos=pos + match_len, new_text=new_text)
                elif op == "replace":
                    span = (target.start_index, target.end_index)
                    at_start = paragraph_at(raw, target.start_index, tab_id=tab_id, tab_id_only=tab_id_only).at_start
                    at_end = paragraph_at(raw, target.end_index, tab_id=tab_id, tab_id_only=tab_id_only).at_text_end
                    reqs = build_replace_requests(
                        target,
                        text,
                        write_mode=write_mode,
                        preserve_link=change.get("preserve_link", True),
                        at_paragraph_start=at_start,
                        at_paragraph_end=at_end,
                    )["requests"]
                    new_text = parse_write_text(text, first_line_starts_paragraph=at_start)[0]
                    loc = _Located([i], *span, reqs, text_pos=pos, old_len=match_len, new_text=new_text)
                elif op == "table_row_insert":
                    loc = _plan_table_row_insert(body, target.start_index, cells, i, tab=resolved_tab, char_starts=char_starts)
                    span = (loc.start, loc.end)
                else:  # comment
                    span = (target.start_index, target.end_index)
                    loc = _Located([i], *span, build_insert_comment_requests(target, text)["requests"])
        except ValueError as exc:  # includes TargetNotFoundError and the request builders' refusals
            plan.results.append(_refuse(i, op, "invalid", " ".join(str(exc).split())))
            continue
        if any(_overlaps(span, p) for p in pending):
            plan.results.append(
                _refuse(i, op, "overlaps_pending_suggestion", f"find text {find!r} touches a pending suggestion; resolve that suggestion first")
            )
            continue
        stacked_rows = op == "table_row_insert"  # rows below the same row stack; the write order keeps the caller's order
        clash = next((o for o in plan.located if _overlaps(span, (o.start, o.end)) and not (stacked_rows and o.row_insert)), None)
        if clash is not None:
            plan.results.append(_refuse(i, op, "overlaps_other_change", f"overlaps change {clash.indices[0]} in this batch; merge the two into one change"))
            continue
        plan.located.append(loc)
        plan.results.append({"index": i, "op": op, "status": "would_apply"})

    if appends:  # one append, so several appends keep their order whichever request form the builder picks
        joined = "".join(t for _, t in appends)
        insert_idx, _ = body_end_index(raw, tab_id=tab_id, tab_id_only=tab_id_only)
        ends_in_link = body_ends_in_link(raw, tab_id=tab_id, tab_id_only=tab_id_only)
        place = paragraph_at(raw, insert_idx, tab_id=tab_id, tab_id_only=tab_id_only)
        at_start, ends_in_list_item = place.at_start, place.bulleted
        reqs = build_append_requests(
            joined,
            write_mode=write_mode,
            tab_id=resolved_tab,
            insert_index=insert_idx,
            ends_in_link=ends_in_link,
            at_paragraph_start=at_start,
            ends_in_list_item=ends_in_list_item,
        )["requests"]
        text_pos = max(0, len(full_text) - 1) if full_text.endswith("\n") else len(full_text)
        plan.located.append(
            _Located(
                [i for i, _ in appends],
                insert_idx,
                insert_idx,
                reqs,
                text_pos=text_pos,
                new_text=parse_write_text(joined, first_line_starts_paragraph=at_start)[0],
            )
        )

    text_changes = [o for o in plan.located if o.text_pos is not None]
    if is_edit and text_changes:
        stamp, stamp_range, stamp_reqs = plan_last_edit_stamp(raw, tab_id=tab_id, tab_id_only=tab_id_only, dry_run=dry_run)
        if stamp_range is not None and stamp.action in ("stamp", "would_stamp"):
            if any(_overlaps((stamp_range.start_index, stamp_range.end_index), (o.start, o.end)) for o in text_changes):
                stamp, stamp_reqs = stamp.model_copy(update={"action": "skipped_overlap", "stamped": False}), []
            else:
                m = _HEADER_LAST_EDIT_RE.search(full_text)
                value_pos = m.start("value") if m else None
                old_len = len(m.group("value")) if m else 0
                plan.located.append(_Located([], stamp_range.start_index, stamp_range.end_index, stamp_reqs, value_pos, old_len, stamp.date))
        plan.last_edit = stamp

    # Highest index first, so each write leaves every lower index still valid; on a tie the wider span goes first, and the
    # append goes before an insert_after at the same index, so the appended text still ends up last.
    appended = {i for i, _ in appends}
    # Rows stacked below one row go in last first: each lands directly below the anchor row, above the ones before it.
    key = lambda o: (o.start, o.end, bool(appended & set(o.indices)), o.row_insert and o.indices[0])
    for loc in sorted(plan.located, key=key, reverse=True):
        plan.requests.extend(loc.requests)
    plan.requests.extend(replies)
    return plan


def _cell_text(cell: dict[str, Any], *, is_edit: bool) -> tuple[str, list[int], list[int]]:
    text, starts, ends, *_ = _build_char_index_map_with_links(cell.get("content") or [], skip_suggested_insertions=is_edit)
    return text, starts, ends


def _plan_table_cell_set(
    body: list[dict[str, Any]], change: dict[str, Any], i: int, *, write_mode: str, is_edit: bool, tab: str | None, char_starts: list[int]
) -> _Located | dict[str, Any]:
    """Plan setting one table cell, addressed by its row's first cell and its column's header; refuse unless it reads expect."""
    op, key, column = "table_cell_set", change.get("row_key"), change.get("column")
    if not isinstance(key, str) or not key.strip() or not isinstance(column, str) or not column.strip():
        return _refuse(i, op, "invalid", "row_key and column must be non-empty strings")
    hits = []
    for el in body:
        rows = (el.get("table") or {}).get("tableRows") or []
        if not rows:
            continue
        headers = [_cell_text(c, is_edit=is_edit)[0].strip() for c in rows[0].get("tableCells") or []]
        for row in rows[1:]:
            cells = row.get("tableCells") or []
            if cells and _cell_text(cells[0], is_edit=is_edit)[0].strip() == key.strip():
                hits.append((headers, cells))
    if not hits:
        return _refuse(i, op, "not_found", f"no table row has first cell {key!r}")
    if len(hits) > 1:
        return _refuse(i, op, "ambiguous", f"{len(hits)} table rows have first cell {key!r}; row keys must be unique")
    headers, cells = hits[0]
    cols = [k for k, h in enumerate(headers) if h.lower() == column.strip().lower()]
    if len(cols) != 1 or cols[0] >= len(cells):
        return _refuse(i, op, "not_found", f"column {column!r} is not one header of that table (headers: {headers})")
    cell = cells[cols[0]]
    old, starts, ends = _cell_text(cell, is_edit=is_edit)
    old_body = old.rstrip("\n")
    expect = change.get("expect")
    if expect is not None and (not isinstance(expect, str) or old_body.strip() != expect.strip()):
        return _refuse(i, op, "expect_mismatch", f"cell ({key!r}, {column!r}) reads {old_body!r}, not {expect!r}; someone changed it first", current=old_body)
    new_plain, links = parse_inline_links(change["text"])
    if old_body:
        target = TextRange(start_index=starts[0], end_index=ends[len(old_body) - 1], tab_id=tab)
        reqs = build_replace_requests(target, change["text"], write_mode=write_mode, preserve_link=False, lists=False)["requests"]
        start, end = target.start_index, target.end_index
    else:
        start = end = int(cell["content"][0]["startIndex"])
        reqs = []
        if new_plain:
            reqs.append({"insertText": {"location": {"index": start, **({"tabId": tab} if tab else {})}, "text": new_plain}})
            reqs.extend(
                _build_inline_link_style_requests(
                    base_index=start, plain_text=new_plain, inline_links=links, tab_id=tab, ends_in_link=False, preserve_link=False
                )
            )
    return _Located([i], start, end, reqs, text_pos=bisect.bisect_left(char_starts, start), old_len=len(old_body), new_text=new_plain)


def _plan_table_row_insert(body: list[dict[str, Any]], at_index: int, cells: list[str], i: int, *, tab: str | None, char_starts: list[int]) -> _Located:
    """Plan a new table row below the row holding doc index at_index, with its cells filled, as one write."""
    for el in body:
        for r, row in enumerate((el.get("table") or {}).get("tableRows") or []):
            if not row["startIndex"] <= at_index < row["endIndex"]:
                continue
            width = len(row.get("tableCells") or [])
            if len(cells) != width:
                raise ValueError(f"the table has {width} columns but cells has {len(cells)} entries")
            new_row = row["endIndex"]
            table_loc: dict[str, Any] = {"index": el["startIndex"], **({"tabId": tab} if tab else {})}
            reqs: list[dict[str, Any]] = [
                {"insertTableRow": {"tableCellLocation": {"tableStartLocation": table_loc, "rowIndex": r, "columnIndex": 0}, "insertBelow": True}}
            ]
            # A new row is a row marker, then per cell a cell marker and an empty paragraph; fill the last cell first.
            for k in reversed(range(width)):
                plain, links = parse_inline_links(cells[k])
                if not plain:
                    continue
                idx = new_row + 2 + 2 * k
                reqs.append({"insertText": {"location": {"index": idx, **({"tabId": tab} if tab else {})}, "text": plain}})
                reqs.extend(
                    _build_inline_link_style_requests(base_index=idx, plain_text=plain, inline_links=links, tab_id=tab, ends_in_link=False, preserve_link=False)
                )
            new_text = "".join(parse_inline_links(c)[0] + "\n" for c in cells)
            return _Located([i], new_row, new_row, reqs, text_pos=bisect.bisect_left(char_starts, new_row), new_text=new_text, row_insert=True)
    raise ValueError("the find text is not inside a table row; table_row_insert needs text from the row to insert below")


def _predict_text(plan: ChangesPlan) -> tuple[str, dict[int, int]]:
    """Apply the plan's text edits to the read's visible text; return it and each change's position in it."""
    # On a tie the insert (old_len 0) comes first: the write order puts an insert at X before a replace starting at X.
    edits = sorted((o for o in plan.located if o.text_pos is not None), key=lambda o: (o.text_pos or 0, o.old_len))
    text, shift, where = plan.visible_text, 0, {}
    for o in edits:
        pos = (o.text_pos or 0) + shift
        text = text[:pos] + o.new_text + text[pos + o.old_len :]
        for i in o.indices:
            where[i] = pos
        shift += len(o.new_text) - o.old_len
    return text, where


def apply_doc_changes(
    client: GoogleDocsClient,
    doc_id_or_url: str,
    changes: list[dict[str, Any]],
    *,
    mode: ChangeMode = "auto",
    tab_id: str | None = None,
    dry_run: bool = False,
    index_map: list[int] | None = None,
) -> dict[str, Any]:
    """Read, plan, write once (pinned to the read's revision; one re-plan if another writer got in first), verify.

    index_map[i] is change i's position in the caller's own list, so every result and message uses the caller's numbering.
    """
    if not isinstance(changes, list) or not changes:
        raise ValueError("changes must be a non-empty list of change objects.")
    doc_id, effective_tab, tab_id_only = client._resolve_doc_and_tab(doc_id_or_url, tab_id)
    for attempt in (1, 2):
        raw = client.get_raw_doc(doc_id, include_comments=False)
        plan = plan_doc_changes(raw, changes, mode=mode, tab_id=effective_tab, tab_id_only=tab_id_only, dry_run=dry_run)
        if dry_run or not plan.requests:
            break
        payload = {"requests": plan.requests, "writeControl": {"writeMode": plan.write_mode, "requiredRevisionId": plan.revision_id}}
        try:
            client.batch_update(doc_id, payload, map_revision_conflict=True)
            break
        except ApiNotFoundError as exc:
            threads = [c.get("comment_id") or c.get("suggestion_id") for c in changes if c.get("op") == "reply"]
            if not threads:
                raise
            raise ApiNotFoundError(
                f"Doc {doc_id} was read but Google refused the write as not found, so a reply's thread ID is probably wrong "
                f"(this batch replies to {', '.join(map(str, threads))}); nothing from this batch was written. Read the doc "
                "with include_comments to get the right IDs, then send the batch again."
            ) from exc
        except RevisionConflictError:
            if attempt == 2:
                raise RevisionConflictError(
                    f"Doc {doc_id} changed between read and write twice in a row; nothing from this batch was written. "
                    "Run the same changes again; if it conflicts again, another agent is editing this doc, so wait for it to finish."
                ) from None

    written = not dry_run and bool(plan.requests)
    new_revision = plan.revision_id
    warnings: list[str] = []
    expected, where = _predict_text(plan)
    after_text = expected
    if written:
        after = client.get_raw_doc(doc_id, include_comments=False)
        new_revision = after.get("revisionId") or new_revision
        after_text = _visible_text(after, effective_tab, tab_id_only, skip_insertions=plan.write_mode == "EDIT")
    whole_doc_matches = after_text == expected
    edits_by_index = {i: o for o in plan.located for i in o.indices}
    for res in plan.results:
        local = res["index"]
        res["index"] = index_map[local] if index_map else local
        if res["status"] != "would_apply":
            continue
        res["status"] = "applied" if written else "would_apply"
        loc = edits_by_index.get(local)
        if loc is None or loc.text_pos is None:
            continue
        pos = where[local]
        landed_here = (
            after_text[pos : pos + len(loc.new_text)] == loc.new_text if loc.new_text else _paragraph_at(after_text, pos) == _paragraph_at(expected, pos)
        )
        if whole_doc_matches or landed_here:
            res["paragraph"] = _paragraph_at(after_text, pos + len(loc.new_text) - len(loc.new_text.lstrip("\n")))
        else:
            res["status"] = "unverified"
            warnings.append(
                f"change {res['index']}: the write went through but the re-read differs from the planned text there; read the doc around it before retrying"
            )
    if written and not whole_doc_matches and not warnings:
        warnings.append("The re-read differs from the planned text outside these changes; another writer may have edited the doc at the same time.")

    refused = [r for r in plan.results if r["status"] not in ("applied", "would_apply", "unverified")]
    done = [r for r in plan.results if r["status"] in ("applied", "would_apply")]
    if not refused and not any(r["status"] == "unverified" for r in plan.results):
        state = "applied"
    elif done or any(r["status"] == "unverified" for r in plan.results):
        state = "partly_applied"
    else:
        state = "refused"
    reasons = [f"change {r['index']} ({r['op']}): {r['status']}: {r['reason']}" for r in refused]
    if refused:
        reasons.append("Fix the refused changes and send only those in the next call; the others are already applied." if written else "Nothing was written.")
    return {
        "output_state": state,
        "changed": written or (dry_run and bool(plan.requests)),
        "dry_run": dry_run,
        "document_id": doc_id,
        "url": doc_url(doc_id),
        "write_mode": plan.write_mode,
        "mode_reason": plan.mode_reason,
        "read_revision_id": plan.revision_id,
        "revision_id": new_revision,
        "last_edit": plan.last_edit.model_dump() if plan.last_edit else None,
        "changes": plan.results,
        "reasons": reasons,
        "warnings": warnings,
    }


def apply_change_list(
    client: GoogleDocsClient,
    changes: list[dict[str, Any]],
    *,
    default_doc: str | None = None,
    mode: ChangeMode = "auto",
    tab_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Apply a change list that may span several docs: group by each change's "doc" (else default_doc), one batch per doc.

    One doc returns that doc's result unchanged. Several docs return {"output_state", "docs": [...]}, where each change's
    "index" is its position in the caller's list. A doc that fails is reported and the other docs still run.
    """
    if not isinstance(changes, list) or not changes or not all(isinstance(c, dict) for c in changes):
        raise ValueError("changes must be a non-empty list of change objects.")
    groups: dict[tuple[str, str | None], tuple[str, list[int]]] = {}  # (doc ID, URL tab) -> (doc as first given, indices)
    for i, change in enumerate(changes):
        doc = change.get("doc") or default_doc
        if not doc:
            raise ValueError(f'change {i} names no doc; give it a "doc" field or pass the doc argument.')
        groups.setdefault(extract_doc_and_tab(str(doc)), (str(doc), []))[1].append(i)
    if len(groups) == 1:
        ((doc, _),) = groups.values()
        return apply_doc_changes(client, doc, changes, mode=mode, tab_id=tab_id, dry_run=dry_run)

    docs: list[dict[str, Any]] = []
    for doc, indices in groups.values():
        try:
            out = apply_doc_changes(client, doc, [changes[i] for i in indices], mode=mode, tab_id=tab_id, dry_run=dry_run, index_map=indices)
        except RevisionConflictError as exc:
            out = {"output_state": "conflict", "changed": False, "document_id": doc, "reasons": [" ".join(str(exc).split())]}
        except Exception as exc:  # noqa: BLE001 - one doc's failure must not hide what the other docs did
            out = {"output_state": "error", "changed": False, "document_id": doc, "reasons": [f"{type(exc).__name__}: {' '.join(str(exc).split())}"]}
        docs.append(out)
    states = {d["output_state"] for d in docs}
    if "error" in states:
        state = "error"
    elif states == {"applied"}:
        state = "applied"
    elif not any(d.get("changed") for d in docs):
        state = "refused"
    else:
        state = "partly_applied"
    return {
        "output_state": state,
        "changed": any(d.get("changed") for d in docs),
        "dry_run": dry_run,
        "docs": docs,
        "reasons": [f"{d['document_id']}: {r}" for d in docs for r in d.get("reasons", [])],
    }


if __name__ == "__main__":
    sys.stderr.write("nn-gdocs: Run the CLI instead: nn-gdocs change-list-apply --help\n")
    sys.exit(2)
