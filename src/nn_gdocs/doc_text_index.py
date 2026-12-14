"""Exact UTF-16 index mapping over Google Docs v1 JSON structures.

Google Docs API indices are measured in UTF-16 code units (BMP chars = 1,
supplementary plane chars like emoji = 2). This module walks the document's
structural elements using Google's own ``startIndex`` values so range lookups
never drift across formatting runs, tables, or Unicode characters.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import dataclass
from typing import Any, Literal

from nn_gdocs.nn_gdocs_errors import TargetNotFoundError


@dataclass(frozen=True)
class TextRange:
    """A resolved UTF-16 range inside a Google Doc tab."""

    start_index: int
    end_index: int
    tab_id: str | None = None
    segment_end_index: int | None = None
    ends_on_protected_boundary: bool = False
    link: dict[str, Any] | None = None
    link_url: str | None = None
    ends_in_link: bool = False

    def to_api_range(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "startIndex": self.start_index,
            "endIndex": self.end_index,
        }
        if self.tab_id:
            payload["tabId"] = self.tab_id
        return payload


def utf16_len(text: str) -> int:
    """Return the length of ``text`` in UTF-16 code units."""
    return len(text.encode("utf-16-le")) // 2


def select_tab(
    doc: dict[str, Any],
    tab_id: str | None = None,
    *,
    id_only: bool = False,
) -> tuple[dict[str, Any], str | None]:
    """Return ``(document_tab_dict, resolved_tab_id)`` from a ``documents.get`` response.

    Exact ``tabId`` matches are always resolved before ``title`` matches.
    When ``id_only=True`` (used for URL ``?tab=`` selectors), title fallback is
    disabled so a stale tab ID never routes edits to a surviving tab with the
    same title. Ambiguous titles raise ``ValueError``.
    """
    if tab_id is not None and not tab_id.strip():
        raise ValueError("Tab selector must not be empty.")
    tabs = doc.get("tabs")
    if tabs:
        flat_tabs = _flatten_tabs(tabs)
        if tab_id is not None:
            for tab in flat_tabs:
                props = tab.get("tabProperties", {})
                if props.get("tabId") == tab_id:
                    return tab["documentTab"], props.get("tabId")

            if not id_only:
                title_matches = [tab for tab in flat_tabs if tab.get("tabProperties", {}).get("title") == tab_id]
                if len(title_matches) == 1:
                    tab = title_matches[0]
                    return tab["documentTab"], tab.get("tabProperties", {}).get("tabId")
                if len(title_matches) > 1:
                    ids = [t.get("tabProperties", {}).get("tabId") for t in title_matches]
                    raise ValueError(f"Ambiguous tab title {tab_id!r}; matches multiple tab IDs: {', '.join(map(str, ids))}. Pass an explicit tab ID instead.")

            available = [f"{t.get('tabProperties', {}).get('tabId')} ({t.get('tabProperties', {}).get('title')})" for t in flat_tabs]
            raise TargetNotFoundError(f"Tab {tab_id!r} not found. Available tabs: {', '.join(available)}")
        first = flat_tabs[0]
        return first["documentTab"], first.get("tabProperties", {}).get("tabId")
    if tab_id is not None:
        raise TargetNotFoundError(f"Tab {tab_id!r} not found; document has no tabs.")
    return doc, None


def _flatten_tabs(tabs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for tab in tabs:
        result.append(tab)
        children = tab.get("childTabs") or []
        if children:
            result.extend(_flatten_tabs(children))
    return result


def _has_deletion_marker(obj: dict[str, Any]) -> bool:
    return bool(obj.get("suggestedDeletionIds"))


def _has_insertion_marker(obj: dict[str, Any]) -> bool:
    return bool(obj.get("suggestedInsertionIds"))


def _segment_end_of(content: list[dict[str, Any]]) -> int | None:
    if not content:
        return None
    end_idx = content[-1].get("endIndex")
    return int(end_idx) if end_idx is not None else None


def _iter_container_elements(
    content: list[dict[str, Any]],
    *,
    container_id: str,
    segment_end: int | None,
    skip_suggested_deletions: bool,
    skip_suggested_insertions: bool = False,
    skip_table_of_contents: bool = True,
) -> list[tuple[dict[str, Any], str, int | None, set[int]]]:
    """Yield ``(paragraph_element, container_id, segment_end, protected_end_indices)``.

    Protected end indices include the segment's final newline as well as the
    newline immediately preceding any table, tableOfContents, or sectionBreak
    (which Google Docs refuses to delete or use as an insertion point).
    """
    protected_ends: set[int] = set()
    if segment_end is not None:
        protected_ends.add(segment_end)
    for i in range(len(content) - 1):
        if "paragraph" in content[i] and any(k in content[i + 1] for k in ("table", "tableOfContents", "sectionBreak")):
            p_end = content[i].get("endIndex")
            if p_end is not None:
                protected_ends.add(int(p_end))

    out: list[tuple[dict[str, Any], str, int | None, set[int]]] = []
    for idx, structural in enumerate(content):
        if "paragraph" in structural:
            p = structural["paragraph"]
            if skip_suggested_deletions and _has_deletion_marker(p):
                continue
            if skip_suggested_insertions and _has_insertion_marker(p):
                continue
            for pe in p.get("elements", []):
                out.append((pe, container_id, segment_end, protected_ends))
        elif "table" in structural:
            table = structural["table"]
            if skip_suggested_deletions and _has_deletion_marker(table):
                continue
            if skip_suggested_insertions and _has_insertion_marker(table):
                continue
            for r_idx, row in enumerate(table.get("tableRows", [])):
                if skip_suggested_deletions and _has_deletion_marker(row):
                    continue
                if skip_suggested_insertions and _has_insertion_marker(row):
                    continue
                for c_idx, cell in enumerate(row.get("tableCells", [])):
                    if skip_suggested_deletions and _has_deletion_marker(cell):
                        continue
                    if skip_suggested_insertions and _has_insertion_marker(cell):
                        continue
                    cell_content = cell.get("content", [])
                    cell_container = f"{container_id}/t{idx}r{r_idx}c{c_idx}"
                    cell_end = _segment_end_of(cell_content)
                    out.extend(
                        _iter_container_elements(
                            cell_content,
                            container_id=cell_container,
                            segment_end=cell_end,
                            skip_suggested_deletions=skip_suggested_deletions,
                            skip_suggested_insertions=skip_suggested_insertions,
                            skip_table_of_contents=skip_table_of_contents,
                        )
                    )
        elif "tableOfContents" in structural:
            if skip_table_of_contents:
                continue
            toc = structural["tableOfContents"]
            if skip_suggested_deletions and _has_deletion_marker(toc):
                continue
            if skip_suggested_insertions and _has_insertion_marker(toc):
                continue
            toc_content = toc.get("content", [])
            out.extend(
                _iter_container_elements(
                    toc_content,
                    container_id=f"{container_id}/toc{idx}",
                    segment_end=_segment_end_of(toc_content),
                    skip_suggested_deletions=skip_suggested_deletions,
                    skip_suggested_insertions=skip_suggested_insertions,
                    skip_table_of_contents=skip_table_of_contents,
                )
            )
    return out


def _build_char_index_map_with_links(
    body_content: list[dict[str, Any]],
    *,
    skip_suggested_deletions: bool = True,
    skip_suggested_insertions: bool = False,
    skip_table_of_contents: bool = True,
) -> tuple[
    str,
    list[int],
    list[int],
    list[str],
    list[int | None],
    list[bool],
    list[dict[str, Any] | None],
]:
    """Build character-to-UTF-16 index tables plus structural, boundary, and hyperlink metadata."""
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    containers: list[str] = []
    seg_ends: list[int | None] = []
    protected_flags: list[bool] = []
    link_objs: list[dict[str, Any] | None] = []

    body_end = _segment_end_of(body_content)
    for pe, container_id, seg_end, protected_ends in _iter_container_elements(
        body_content,
        container_id="body",
        segment_end=body_end,
        skip_suggested_deletions=skip_suggested_deletions,
        skip_suggested_insertions=skip_suggested_insertions,
        skip_table_of_contents=skip_table_of_contents,
    ):
        tr = pe.get("textRun")
        if not tr:
            continue
        if skip_suggested_deletions and tr.get("suggestedDeletionIds"):
            continue
        if skip_suggested_insertions and tr.get("suggestedInsertionIds"):
            continue
        text = tr.get("content", "")
        if not text:
            continue
        raw_link_obj = tr.get("textStyle", {}).get("link")
        run_link_obj = dict(raw_link_obj) if isinstance(raw_link_obj, dict) and raw_link_obj else None
        cursor = int(pe["startIndex"])
        for ch in text:
            width = utf16_len(ch)
            end_pos = cursor + width
            chars.append(ch)
            starts.append(cursor)
            ends.append(end_pos)
            containers.append(container_id)
            seg_ends.append(seg_end)
            protected_flags.append(end_pos in protected_ends)
            link_objs.append(run_link_obj)
            cursor = end_pos

    return (
        "".join(chars),
        starts,
        ends,
        containers,
        seg_ends,
        protected_flags,
        link_objs,
    )


def build_char_index_map(
    body_content: list[dict[str, Any]],
    *,
    skip_suggested_deletions: bool = True,
    skip_suggested_insertions: bool = False,
    skip_table_of_contents: bool = True,
) -> tuple[str, list[int], list[int], list[str], list[int | None], list[bool]]:
    """Build character-to-UTF-16 index tables plus structural container & boundary metadata."""
    text, starts, ends, containers, seg_ends, protected_flags, _ = _build_char_index_map_with_links(
        body_content,
        skip_suggested_deletions=skip_suggested_deletions,
        skip_suggested_insertions=skip_suggested_insertions,
        skip_table_of_contents=skip_table_of_contents,
    )
    return text, starts, ends, containers, seg_ends, protected_flags


def _is_contiguous_span(
    start_pos: int,
    length: int,
    starts: list[int],
    ends: list[int],
    containers: list[str],
) -> bool:
    for i in range(start_pos, start_pos + length - 1):
        if containers[i] != containers[i + 1] or ends[i] != starts[i + 1]:
            return False
    return True


def find_text_range(
    doc: dict[str, Any],
    needle: str,
    *,
    occurrence: int = 1,
    tab_id: str | None = None,
    tab_id_only: bool = False,
    skip_suggested_deletions: bool = True,
    skip_suggested_insertions: bool = False,
) -> TextRange:
    """Locate the Nth (1-based) visible occurrence of ``needle`` and validate contiguity.

    Counts visible occurrences first so a discontiguous earlier occurrence never
    silently shifts ``occurrence=1`` onto a later match; instead, the unsafe
    occurrence is rejected cleanly with ``ValueError``.
    """
    if not needle:
        raise ValueError("Search text must not be empty.")
    if occurrence < 1:
        raise ValueError("occurrence must be >= 1.")

    doc_tab, resolved_tab_id = select_tab(doc, tab_id=tab_id, id_only=tab_id_only)
    body_content = doc_tab.get("body", {}).get("content", [])
    full_text, starts, ends, containers, seg_ends, protected_flags, link_objs = _build_char_index_map_with_links(
        body_content,
        skip_suggested_deletions=skip_suggested_deletions,
        skip_suggested_insertions=skip_suggested_insertions,
    )

    hits = find_needle_positions(full_text, starts, needle, bulleted_paragraph_starts(body_content, doc_tab.get("lists") or {}))
    found_pos, needle_len = hits[occurrence - 1] if occurrence <= len(hits) else (-1, len(needle))

    tab_note = f" tab {resolved_tab_id!r}" if resolved_tab_id else ""
    if found_pos == -1:
        raise TargetNotFoundError(f"Text {needle!r} (occurrence {occurrence}) not found in document{tab_note}.")

    if not _is_contiguous_span(found_pos, needle_len, starts, ends, containers):
        raise ValueError(
            f"Text {needle!r} (occurrence {occurrence}) in document{tab_note} is not a contiguous "
            "span (it crosses a pending deletion, inline object, or table-cell boundary) and was "
            "rejected to avoid modifying unselected content."
        )

    last_char_idx = found_pos + needle_len - 1
    span_objs = link_objs[found_pos : last_char_idx + 1]
    first_link = span_objs[0]
    uniform_link = dict(first_link) if first_link is not None and all(obj == first_link for obj in span_objs) else None
    uniform_url = str(uniform_link["url"]) if uniform_link and uniform_link.get("url") else None
    return TextRange(
        start_index=starts[found_pos],
        end_index=ends[last_char_idx],
        tab_id=resolved_tab_id,
        segment_end_index=seg_ends[last_char_idx],
        ends_on_protected_boundary=protected_flags[last_char_idx],
        link=uniform_link,
        link_url=uniform_url,
        ends_in_link=link_objs[last_char_idx] is not None,
    )


LIST_MARKER = "- "
_LIST_LINE_RE = re.compile(r"^- (?=\S)")


def split_list_markers(text: str) -> tuple[str, frozenset[int]]:
    """Strip a line-start ``- `` list marker from each line outside code fences.

    Returns the text without those markers and the 0-based numbers of the lines that
    carried one. The write paths turn those lines into real bullets; a line inside a
    fence, a bare ``-`` and an indented ``  - `` (nesting) stay literal text.
    """
    lines = text.split("\n")
    list_lines: set[int] = set()
    fence: str | None = None
    for n, line in enumerate(lines):
        stripped = line.lstrip()
        if fence is None and stripped[:3] in ("```", "~~~"):
            fence = stripped[:3]
        elif fence is not None:
            if stripped.startswith(fence):
                fence = None
        elif _LIST_LINE_RE.match(line):
            lines[n] = line[len(LIST_MARKER) :]
            list_lines.add(n)
    return "\n".join(lines), frozenset(list_lines)


def _iter_paragraph_elements(content: list[dict[str, Any]]) -> Any:
    """Yield every paragraph structural element, tables' cells included."""
    for el in content:
        if "paragraph" in el:
            yield el
        elif "table" in el:
            for row in el["table"].get("tableRows", []):
                for cell in row.get("tableCells", []):
                    yield from _iter_paragraph_elements(cell.get("content", []))


def bulleted_paragraph_starts(content: list[dict[str, Any]], lists_map: dict[str, Any]) -> frozenset[int]:
    """Start indices of the list items ``read`` shows as ``- item``: top-level bulleted items outside tables.

    A bulleted heading reads as ``# text``, so it is not one.
    """
    return frozenset(
        int(el["startIndex"])
        for el in content
        if "paragraph" in el
        and "startIndex" in el
        and _is_top_level_unordered(el["paragraph"].get("bullet"), lists_map)
        and (el["paragraph"].get("paragraphStyle") or {}).get("namedStyleType") not in _READ_HEADING_STYLES
    )


@dataclass(frozen=True)
class ParagraphPlace:
    """Where a body index sits in its paragraph."""

    at_start: bool = False
    at_text_end: bool = False
    bulleted: bool = False


def paragraph_at(
    doc: dict[str, Any],
    index: int,
    *,
    tab_id: str | None = None,
    tab_id_only: bool = False,
) -> ParagraphPlace:
    """Say whether ``index`` starts its paragraph, sits on its closing newline, and whether it is a real list item."""
    doc_tab, _ = select_tab(doc, tab_id=tab_id, id_only=tab_id_only)
    for el in _iter_paragraph_elements(doc_tab.get("body", {}).get("content", [])):
        start, end = el.get("startIndex"), el.get("endIndex")
        if isinstance(start, int) and isinstance(end, int) and start <= index < end:
            return ParagraphPlace(start == index, index == end - 1, isinstance(el["paragraph"].get("bullet"), dict))
    return ParagraphPlace()


def find_needle_positions(full_text: str, starts: list[int], needle: str, bullet_starts: frozenset[int]) -> list[tuple[int, int]]:
    """Every match of ``needle`` in ``full_text`` as (start position, length), in document order, overlaps included.

    ``read`` shows a real list item as ``- item`` although the doc text holds only
    ``item``. So a needle with line-start ``- `` markers matches two ways, counted
    together: literally, where it begins a line (an old literal ``- item`` paragraph),
    and with the markers dropped, where every marked line begins a real list item (so
    ``- foo`` never lands on the ``foo`` in ``kung foo``). Only when neither form hits
    does a mid-line literal count, so prose such as ``well - foo`` never shadows a
    list item while ``- b`` in ``a - b`` is still found.
    """
    stripped, marked = split_list_markers(needle)
    every_literal = _all_positions(full_text, needle)
    if not marked or not stripped:
        return [(pos, len(needle)) for pos in every_literal]
    hits = [(pos, len(needle)) for pos in every_literal if 0 not in marked or pos == 0 or full_text[pos - 1] == "\n"]
    line_offsets, off = [], 0
    for line in stripped.split("\n"):
        line_offsets.append(off)
        off += len(line) + 1
    hits += [
        (pos, len(stripped))
        for pos in _all_positions(full_text, stripped)
        if all(pos + line_offsets[n] < len(starts) and starts[pos + line_offsets[n]] in bullet_starts for n in marked)
    ]
    if hits:
        return sorted(hits)
    return [(pos, len(needle)) for pos in every_literal]


def _all_positions(text: str, needle: str) -> list[int]:
    out, pos = [], text.find(needle)
    while pos != -1:
        out.append(pos)
        pos = text.find(needle, pos + 1)
    return out


def body_ends_in_link(
    doc: dict[str, Any],
    *,
    tab_id: str | None = None,
    tab_id_only: bool = False,
) -> bool:
    """Return True if the character immediately before the body's final newline has any link."""
    insert_idx, resolved_tab = body_end_index(doc, tab_id=tab_id, tab_id_only=tab_id_only)
    if insert_idx <= 1:
        return False
    doc_tab, _ = select_tab(doc, tab_id=resolved_tab, id_only=bool(resolved_tab))
    body_content = doc_tab.get("body", {}).get("content", [])
    _, _, ends, _, _, _, link_objs = _build_char_index_map_with_links(
        body_content,
        skip_suggested_deletions=True,
        skip_suggested_insertions=False,
    )
    for end_pos, link_obj in zip(ends, link_objs, strict=True):
        if end_pos == insert_idx:
            return link_obj is not None
    return False


def body_end_index(
    doc: dict[str, Any],
    *,
    tab_id: str | None = None,
    tab_id_only: bool = False,
) -> tuple[int, str | None]:
    """Return the insertion index just before the final trailing newline of a body."""
    doc_tab, resolved_tab_id = select_tab(doc, tab_id=tab_id, id_only=tab_id_only)
    content = doc_tab.get("body", {}).get("content", [])
    if not content:
        return 1, resolved_tab_id
    end_idx = int(content[-1].get("endIndex", 2))
    return max(1, end_idx - 1), resolved_tab_id


def _render_paragraph_runs(
    elements: list[dict[str, Any]],
    links: list[dict[str, str]],
    suggestions: list[dict[str, Any]],
    *,
    inherited_deletion_ids: list[str] | None = None,
) -> str:
    parts: list[str] = []
    for pe in elements:
        tr = pe.get("textRun")
        if not tr:
            continue
        txt = tr.get("content", "")
        ins_ids = tr.get("suggestedInsertionIds") or []
        del_ids = tr.get("suggestedDeletionIds") or inherited_deletion_ids or []
        link_url = tr.get("textStyle", {}).get("link", {}).get("url")
        suggested_link_suggested = False
        suggested_link_obj: dict[str, Any] | None = None
        suggested_link_url: str | None = None
        suggested_link_ids: list[str] = []
        if isinstance(tr.get("suggestedTextStyleChanges"), dict):
            # Prefer style changes belonging to this run's own suggested insertion IDs first.
            ordered_items = sorted(
                tr["suggestedTextStyleChanges"].items(),
                key=lambda kv: (0 if kv[0] in ins_ids else 1, kv[0]),
            )
            for sid, change in ordered_items:
                if not isinstance(change, dict):
                    continue
                if change.get("textStyleSuggestionState", {}).get("linkSuggested"):
                    if not suggested_link_suggested:
                        suggested_link_suggested = True
                        raw_s_link = change.get("textStyle", {}).get("link")
                        if isinstance(raw_s_link, dict) and raw_s_link:
                            suggested_link_obj = dict(raw_s_link)
                            s_url = raw_s_link.get("url")
                            suggested_link_url = str(s_url) if s_url else None
                    suggested_link_ids.append(str(sid))
        effective_link_url = suggested_link_url if suggested_link_suggested else link_url
        if effective_link_url and txt.strip():
            links.append({"text": txt.strip(), "url": effective_link_url})
        if ins_ids:
            suggestions.append({"type": "insertion", "ids": ins_ids, "text": txt, "start": pe.get("startIndex")})
        if del_ids:
            suggestions.append({"type": "deletion", "ids": del_ids, "text": txt, "start": pe.get("startIndex")})
        if suggested_link_ids and not ins_ids and not del_ids:
            suggestions.append(
                {
                    "type": "style",
                    "ids": suggested_link_ids,
                    "text": txt,
                    "url": suggested_link_url,
                    "start": pe.get("startIndex"),
                }
            )

        has_nl = txt.endswith("\n")
        body = txt[:-1] if has_nl else txt
        nl = "\n" if has_nl else ""

        if del_ids and body:
            parts.append(f"[-SUGGESTED_DEL:{body}]{nl}")
        elif ins_ids and body:
            rendered = f"[{body}]({effective_link_url})" if (effective_link_url and body.strip()) else body
            parts.append(f"[+SUGGESTED_INS:{rendered}]{nl}")
        elif suggested_link_suggested and suggested_link_url and body.strip():
            parts.append(f"[+SUGGESTED_LINK:[{body}]({suggested_link_url})]{nl}")
        elif suggested_link_suggested and suggested_link_obj and body.strip():
            parts.append(f"[+SUGGESTED_LINK:{body}]{nl}")
        elif suggested_link_suggested and not suggested_link_obj and body.strip():
            parts.append(f"[-SUGGESTED_LINK:{body}]{nl}")
        elif link_url and body.strip():
            parts.append(f"[{body}]({link_url}){nl}")
        else:
            parts.append(txt)
    return "".join(parts).rstrip("\n")


def _render_structural_content(
    content: list[dict[str, Any]],
    links: list[dict[str, str]],
    suggestions: list[dict[str, Any]],
    *,
    inline: bool = False,
    inherited_deletion_ids: list[str] | None = None,
    lists_map: dict[str, Any] | None = None,
) -> list[str]:
    """Recursively render paragraphs and tables (including nested tables inside cells).

    A real top-level bulleted list item outside a table reads as ``- item``, the way a
    heading reads with ``#``, so text read from a doc can be written back without
    losing its lists. Numbered and nested items read as plain text, since the write
    paths cannot make them.
    """
    lines: list[str] = []
    for structural in content:
        if "paragraph" in structural:
            p = structural["paragraph"]
            p_del_ids = p.get("suggestedDeletionIds") or inherited_deletion_ids
            prefix = ""
            bullet = p.get("bullet")
            if not inline:
                style = p.get("paragraphStyle", {}).get("namedStyleType", "NORMAL_TEXT")
                prefix = {
                    "TITLE": "# ",
                    "HEADING_1": "# ",
                    "HEADING_2": "## ",
                    "HEADING_3": "### ",
                    "HEADING_4": "#### ",
                }.get(style, "")
            rendered = _render_paragraph_runs(p.get("elements", []), links, suggestions, inherited_deletion_ids=p_del_ids)
            if not inline and not prefix and rendered and _is_top_level_unordered(bullet, lists_map or {}):
                prefix = LIST_MARKER
                rendered = rendered.removeprefix(LIST_MARKER)
            if inline:
                if rendered:
                    lines.append(rendered)
            else:
                lines.append(f"{prefix}{rendered}" if rendered else "")
        elif "table" in structural:
            table = structural["table"]
            t_del_ids = table.get("suggestedDeletionIds") or inherited_deletion_ids
            rows = table.get("tableRows", [])
            for r_idx, row in enumerate(rows):
                r_del_ids = row.get("suggestedDeletionIds") or t_del_ids
                cells_txt: list[str] = []
                for cell in row.get("tableCells", []):
                    c_del_ids = cell.get("suggestedDeletionIds") or r_del_ids
                    cell_parts = _render_structural_content(
                        cell.get("content", []),
                        links,
                        suggestions,
                        inline=True,
                        inherited_deletion_ids=c_del_ids,
                    )
                    cells_txt.append(" ".join(cell_parts).strip().replace("\n", " ").replace("|", r"\|"))
                if inline:
                    lines.append(" | ".join(cells_txt))
                else:
                    lines.append("| " + " | ".join(cells_txt) + " |")
                    if r_idx == 0:
                        lines.append("| " + " | ".join("---" for _ in cells_txt) + " |")
        elif "tableOfContents" in structural:
            toc = structural["tableOfContents"]
            toc_del_ids = toc.get("suggestedDeletionIds") or inherited_deletion_ids
            lines.extend(
                _render_structural_content(
                    toc.get("content", []),
                    links,
                    suggestions,
                    inline=inline,
                    inherited_deletion_ids=toc_del_ids,
                )
            )
    return lines


def _first_horizontal_rule_index(body_content: list[dict[str, Any]]) -> int | None:
    """Return index of the first top-level paragraph containing a ``horizontalRule`` element."""
    for idx, structural in enumerate(body_content):
        para = structural.get("paragraph")
        if not isinstance(para, dict):
            continue
        if any("horizontalRule" in pe for pe in para.get("elements", [])):
            return idx
    return None


_HEADER_LAST_EDIT_RE = re.compile(r"(?:^|[\n·|])[ \t]*#last-edit:[ \t]*(?P<value>\d{4}-\d{2}-\d{2}|pending)(?![A-Za-z0-9_-])")
_MAX_HEADER_PARAGRAPHS = 5


def _extract_header_elements(body_content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return structural elements forming the doc's top metadata header block.

    Fails closed: a tab has a stampable header block ONLY when it contains a
    ``horizontalRule`` within the first ``_MAX_HEADER_PARAGRAPHS`` non-empty
    top-level paragraphs, with no live heading (``HEADING_*``), table,
    tableOfContents, or mid-doc sectionBreak before that rule. When no
    qualifying rule exists, returns ``[]`` so body mentions of ``#last-edit:``
    can never be stamped.
    """
    hr_idx = _first_horizontal_rule_index(body_content)
    if hr_idx is None:
        return []

    header: list[dict[str, Any]] = []
    non_empty_paras = 0
    for el in body_content[:hr_idx]:
        if "sectionBreak" in el:
            if not header:
                continue
            return []
        if "table" in el or "tableOfContents" in el:
            return []
        para = el.get("paragraph")
        if not isinstance(para, dict):
            return []
        live_text = "".join(
            pe.get("textRun", {}).get("content", "")
            for pe in para.get("elements", [])
            if isinstance(pe.get("textRun"), dict) and not pe["textRun"].get("suggestedDeletionIds") and not pe["textRun"].get("suggestedInsertionIds")
        ).strip()
        style = (para.get("paragraphStyle") or {}).get("namedStyleType", "")
        if live_text and style.startswith("HEADING_"):
            return []
        if live_text:
            non_empty_paras += 1
            if non_empty_paras > _MAX_HEADER_PARAGRAPHS:
                return []
        header.append(el)
    return header


_HEADER_LINE_START_RE = re.compile(r"^(?:Index|Owner):")
_HEADER_TAG_RE = re.compile(r"(?<![\w-])#[a-z]")


def _header_line_without_rule(body_content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return ``[paragraph]`` for a ruleless doc's metadata line, or ``[]`` when it has none.

    The line is the first of the first ``_MAX_HEADER_PARAGRAPHS`` non-empty top-level
    paragraphs whose accepted text starts with ``Index:`` or ``Owner:`` and carries a
    ``#tag``, in a doc with no horizontal rule in its first paragraphs (a doc with one has
    a header rule, and the rule-based check governs). A table or table of contents before
    the line ends the search. Body prose that
    mentions a tag never matches, because it neither starts that way nor comes first.
    """
    if _has_rule_near_top(body_content):
        # The doc has a header rule; the rule-based check governs, and it failed closed.
        return []
    non_empty = 0
    for el in body_content:
        if "sectionBreak" in el:
            continue
        if "paragraph" not in el:
            return []
        text, *_ = _build_char_index_map_with_links([el], skip_suggested_deletions=False, skip_suggested_insertions=True)
        text = text.strip()
        if not text:
            continue
        non_empty += 1
        if non_empty > _MAX_HEADER_PARAGRAPHS:
            return []
        if _HEADER_LINE_START_RE.match(text) and _HEADER_TAG_RE.search(text):
            return [el]
    return []


ChangeMode = Literal["auto", "edit", "suggest"]
_SUGGEST_TAG_RE = re.compile(r"(?<![\w-])#suggest(?![\w-])")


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
        text, *_ = _build_char_index_map_with_links(header_block, skip_suggested_deletions=False, skip_suggested_insertions=True)
    else:
        text = _header_line_text([el for el in body if "paragraph" in el][:_MAX_HEADER_PARAGRAPHS])
    if _SUGGEST_TAG_RE.search(text):
        return "SUGGEST", "the doc's header carries #suggest"
    return "EDIT", "the doc's header has no #suggest tag, so #edit (the default) applies"


def _header_line_text(paragraphs: list[dict[str, Any]]) -> str:
    """Return the accepted text of the first "Index:"/"Owner:" line carrying a #tag, or "" when there is none."""
    for el in paragraphs:
        text, *_ = _build_char_index_map_with_links([el], skip_suggested_deletions=False, skip_suggested_insertions=True)
        text = text.strip()
        if _HEADER_LINE_START_RE.match(text) and _HEADER_TAG_RE.search(text):
            return text
    return ""


def _has_rule_near_top(body_content: list[dict[str, Any]]) -> bool:
    """Return whether a horizontal rule comes within the first ``_MAX_HEADER_PARAGRAPHS`` + 1 non-empty paragraphs."""
    non_empty = 0
    for el in body_content:
        para = el.get("paragraph")
        if not isinstance(para, dict):
            continue
        elements = para.get("elements", [])
        if any("horizontalRule" in pe for pe in elements):
            return True
        if "".join(pe.get("textRun", {}).get("content", "") for pe in elements).strip():
            non_empty += 1
            if non_empty > _MAX_HEADER_PARAGRAPHS:
                return False
    return False


def header_block_elements(body_content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the doc's header: the block before its header rule, else its ruleless metadata line."""
    return _extract_header_elements(body_content) or _header_line_without_rule(body_content)


def find_header_last_edit_range(
    doc: dict[str, Any],
    *,
    tab_id: str | None = None,
    tab_id_only: bool = False,
) -> tuple[TextRange, str] | None:
    """Locate the ``#last-edit: <YYYY-MM-DD|pending>`` value span in the tab's header block.

    Returns ``(value_text_range, current_value)`` when a live, contiguous header
    ``#last-edit`` metadata field is present in the header (the block before the
    first horizontal rule, or a ruleless doc's ``Index:``/``Owner:`` line), or
    ``None`` when the header has no such field, the doc has no qualifying header,
    or the field sits inside a pending suggestion.
    """
    doc_tab, resolved_tab_id = select_tab(doc, tab_id=tab_id, id_only=tab_id_only)
    body_content = doc_tab.get("body", {}).get("content", [])
    header_content = header_block_elements(body_content)
    if not header_content:
        return None

    # Fast-path: skip UTF-16 index mapping when the header block doesn't mention #last-edit.
    raw_header = "".join(
        pe.get("textRun", {}).get("content", "")
        for el in header_content
        if isinstance(el.get("paragraph"), dict)
        for pe in el["paragraph"].get("elements", [])
        if isinstance(pe.get("textRun"), dict)
    )
    if "#last-edit:" not in raw_header:
        return None

    true_body_end = _segment_end_of(body_content)
    text, starts, ends, containers, _seg_ends, protected_flags, link_objs = _build_char_index_map_with_links(
        header_content,
        skip_suggested_deletions=True,
        skip_suggested_insertions=True,
    )

    for match in _HEADER_LAST_EDIT_RE.finditer(text):
        tag_start = text.index("#last-edit:", match.start())
        full_len = match.end() - tag_start
        val_start = match.start("value")
        val_end = match.end("value")
        if not _is_contiguous_span(tag_start, full_len, starts, ends, containers):
            continue
        if protected_flags[val_end - 1]:
            continue
        span_links = link_objs[val_start:val_end]
        first_link = span_links[0] if span_links else None
        uniform_link = dict(first_link) if first_link is not None and all(lk == first_link for lk in span_links) else None
        uniform_url = str(uniform_link["url"]) if uniform_link is not None and isinstance(uniform_link.get("url"), str) else None
        value_range = TextRange(
            start_index=starts[val_start],
            end_index=ends[val_end - 1],
            tab_id=resolved_tab_id,
            segment_end_index=true_body_end,
            ends_on_protected_boundary=False,
            link=uniform_link,
            link_url=uniform_url,
            ends_in_link=bool(span_links and span_links[-1] is not None),
        )
        return value_range, match.group("value")

    return None


_ORDERED_GLYPH_TYPES = frozenset({"DECIMAL", "ZERO_DECIMAL", "UPPER_ALPHA", "ALPHA", "UPPER_ROMAN", "ROMAN"})
_HEADING_PREFIX_MAP = {
    "TITLE": "# ",
    "HEADING_1": "# ",
    "HEADING_2": "## ",
    "HEADING_3": "### ",
    "HEADING_4": "#### ",
    "HEADING_5": "##### ",
    "HEADING_6": "###### ",
}
_MD_ESCAPE_RE = re.compile(r"([\\`*_[\]<>~|])")
_HTML_ENTITY_RE = re.compile(r"&(?=[A-Za-z][A-Za-z0-9]{1,31};|#\d{1,7};|#[xX][0-9A-Fa-f]{1,6};)")
_LINE_START_PUNCT_RE = re.compile(r"^([ \t]*)([#\-+])(?=\s|#|-|$)")
_LINE_START_ORDERED_RE = re.compile(r"^([ \t]*)(\d+)([.)])(?=\s|$)")
_MONOSPACE_FONTS = frozenset(
    {
        "anonymous pro",
        "consolas",
        "courier",
        "courier new",
        "cousine",
        "droid sans mono",
        "fira code",
        "fira mono",
        "ibm plex mono",
        "inconsolata",
        "jetbrains mono",
        "menlo",
        "monaco",
        "overpass mono",
        "pt mono",
        "roboto mono",
        "sf mono",
        "share tech mono",
        "source code pro",
        "space mono",
        "ubuntu mono",
    }
)


@dataclass(frozen=True)
class AcceptedMarkdownResult:
    """Rendered accepted Markdown plus tab and dropped-element metadata."""

    markdown: str
    tab_id: str | None
    tab_count: int
    skipped_tabs: list[dict[str, Any]]
    dropped_elements: dict[str, int]


def _is_monospace_font(font_family: str | None) -> bool:
    if not font_family:
        return False
    low = font_family.strip().lower()
    return low in _MONOSPACE_FONTS or "mono" in low or "courier" in low or "consolas" in low


def _escape_markdown_text(text: str) -> str:
    escaped = _MD_ESCAPE_RE.sub(r"\\\1", text)
    return _HTML_ENTITY_RE.sub(r"\\&", escaped)


def _is_md_punct(ch: str) -> bool:
    return bool(ch) and unicodedata.category(ch)[0] in ("P", "S")


def _escape_line_start(line: str) -> str:
    line = _LINE_START_PUNCT_RE.sub(r"\1\\\2", line)
    return _LINE_START_ORDERED_RE.sub(r"\1\2\\\3", line)


def _format_code_span(text: str, *, in_table: bool) -> str:
    code = text.replace("|", r"\|") if in_table else text
    max_ticks = max((len(m.group(0)) for m in re.finditer(r"`+", code)), default=0)
    fence = "`" * (max_ticks + 1)
    needs_pad = code.startswith("`") or code.endswith("`") or (len(code) >= 2 and code.startswith(" ") and code.endswith(" ") and code.strip())
    if needs_pad:
        return f"{fence} {code} {fence}"
    return f"{fence}{code}{fence}"


def _encode_markdown_url(url: str) -> str:
    return url.replace(" ", "%20").replace("|", "%7C").replace("(", "%28").replace(")", "%29").replace("<", "%3C").replace(">", "%3E")


def _format_inline_code_run(text: str, *, in_table: bool) -> str:
    lead_len = len(text) - len(text.lstrip(" \t\n"))
    trail_len = len(text) - len(text.rstrip(" \t\n"))
    core = text[lead_len : len(text) - trail_len if trail_len else len(text)]
    if not core:
        return text
    lead = text[:lead_len]
    trail = text[len(text) - trail_len :] if trail_len else ""
    return f"{lead}{_format_code_span(core, in_table=in_table)}{trail}"


def _wrap_emphasis(
    inner: str,
    *,
    is_bold: bool,
    is_italic: bool,
    use_html: bool,
) -> str:
    if use_html:
        if is_bold and is_italic:
            return f"<strong><em>{inner}</em></strong>"
        if is_bold:
            return f"<strong>{inner}</strong>"
        return f"<em>{inner}</em>"
    if is_bold and is_italic:
        return f"***{inner}***"
    if is_bold:
        return f"**{inner}**"
    return f"*{inner}*"


def _split_runs_on_soft_breaks(
    runs: list[tuple[str, bool, bool, bool]],
) -> list[list[tuple[str, bool, bool, bool]]]:
    lines: list[list[tuple[str, bool, bool, bool]]] = [[]]
    for txt, is_code, is_bold, is_italic in runs:
        if not txt:
            continue
        pieces = txt.split("\x0b")
        for idx, piece in enumerate(pieces):
            if idx > 0:
                lines.append([])
            if piece:
                lines[-1].append((piece, is_code, is_bold, is_italic))
    return lines


def _render_styled_line_runs(
    line_runs: list[tuple[str, bool, bool, bool]],
    *,
    in_table: bool,
) -> str:
    # Group consecutive runs by outer emphasis (is_bold, is_italic) so code spans inside
    # bold/italic stay under a single outer **...** / *...* wrapper (no split ** or ****).
    emph_groups: list[tuple[bool, bool, list[tuple[str, bool, bool, bool]]]] = []
    for run in line_runs:
        _, _, is_bold, is_italic = run
        if emph_groups and emph_groups[-1][0] == is_bold and emph_groups[-1][1] == is_italic:
            emph_groups[-1][2].append(run)
        else:
            emph_groups.append((is_bold, is_italic, [run]))

    # Pre-split whitespace for emphasized groups so adjacency checks know exact outer chars.
    prepared: list[tuple[bool, bool, str, list[tuple[str, bool, bool, bool]], str]] = []
    for is_bold, is_italic, sub_runs in emph_groups:
        if not is_bold and not is_italic:
            prepared.append((False, False, "", sub_runs, ""))
        else:
            lead, core_runs, trail = _split_runs_whitespace(sub_runs)
            if not core_runs:
                prepared.append((False, False, "", [(f"{lead}{trail}", False, False, False)], ""))
            else:
                prepared.append((is_bold, is_italic, lead, core_runs, trail))

    out: list[str] = []
    count = len(prepared)
    for idx, (is_bold, is_italic, lead, core_runs, trail) in enumerate(prepared):
        merged_code = _merge_styled_runs(core_runs)
        inner = "".join(_format_inline_code_run(txt, in_table=in_table) if is_code else _escape_markdown_text(txt) for txt, is_code, _, _ in merged_code)
        if not is_bold and not is_italic:
            out.append(inner)
            continue

        prev_emph = idx > 0 and (prepared[idx - 1][0] or prepared[idx - 1][1]) and not prepared[idx - 1][4]
        next_emph = idx + 1 < count and (prepared[idx + 1][0] or prepared[idx + 1][1]) and not prepared[idx + 1][2]
        prev_char = (
            lead[-1]
            if lead
            else (
                prepared[idx - 1][4][-1] if idx > 0 and prepared[idx - 1][4] else (prepared[idx - 1][3][-1][0][-1] if idx > 0 and prepared[idx - 1][3] else "")
            )
        )
        next_char = (
            trail[0]
            if trail
            else (
                prepared[idx + 1][2][0]
                if idx + 1 < count and prepared[idx + 1][2]
                else (prepared[idx + 1][3][0][0][0] if idx + 1 < count and prepared[idx + 1][3] else "")
            )
        )

        first_raw = core_runs[0][0][0]
        last_raw = core_runs[-1][0][-1]
        # CommonMark cannot open/close * emphasis when punctuation inside meets an alphanumeric char outside,
        # or when two emphasized spans abut directly with zero separating characters.
        left_blocks = bool(prev_char) and not prev_char.isspace() and not _is_md_punct(prev_char) and _is_md_punct(first_raw)
        right_blocks = bool(next_char) and not next_char.isspace() and not _is_md_punct(next_char) and _is_md_punct(last_raw)
        abuts_emph = (not lead and prev_emph) or (not trail and next_emph)
        wrapped = _wrap_emphasis(inner, is_bold=is_bold, is_italic=is_italic, use_html=left_blocks or right_blocks or abuts_emph)
        out.append(f"{lead}{wrapped}{trail}")
    return "".join(out)


def _render_styled_runs(
    runs: list[tuple[str, bool, bool, bool]],
    *,
    line_break: str,
    in_table: bool,
) -> list[str]:
    lines = _split_runs_on_soft_breaks(runs)
    rendered_lines = [_render_styled_line_runs(line_runs, in_table=in_table) for line_runs in lines]
    return [line_break.join(rendered_lines)]


def _merge_styled_runs(runs: list[tuple[str, bool, bool, bool]]) -> list[tuple[str, bool, bool, bool]]:
    merged: list[tuple[str, bool, bool, bool]] = []
    for txt, is_code, is_bold, is_italic in runs:
        if not txt:
            continue
        if merged and merged[-1][1:] == (is_code, is_bold, is_italic):
            merged[-1] = (merged[-1][0] + txt, is_code, is_bold, is_italic)
        else:
            merged.append((txt, is_code, is_bold, is_italic))
    return merged


def _split_runs_whitespace(
    runs: list[tuple[str, bool, bool, bool]],
) -> tuple[str, list[tuple[str, bool, bool, bool]], str]:
    """Pull leading and trailing whitespace outside a sequence of styled runs."""
    if not runs:
        return "", [], ""
    lead_parts: list[str] = []
    trimmed = list(runs)
    while trimmed:
        txt, is_code, is_bold, is_italic = trimmed[0]
        stripped = txt.lstrip(" \t\n")
        if stripped:
            lead_parts.append(txt[: len(txt) - len(stripped)])
            trimmed[0] = (stripped, is_code, is_bold, is_italic)
            break
        lead_parts.append(txt)
        trimmed.pop(0)
    trail_parts: list[str] = []
    while trimmed:
        txt, is_code, is_bold, is_italic = trimmed[-1]
        stripped = txt.rstrip(" \t\n")
        if stripped:
            trail_parts.append(txt[len(stripped) :])
            trimmed[-1] = (stripped, is_code, is_bold, is_italic)
            break
        trail_parts.append(txt)
        trimmed.pop()
    trail_parts.reverse()
    return "".join(lead_parts), trimmed, "".join(trail_parts)


def _render_accepted_paragraph_runs(
    elements: list[dict[str, Any]],
    *,
    dropped: dict[str, int],
    line_break: str,
    in_table: bool,
    escape_line_starts: bool,
) -> str:
    """Render accepted paragraph elements with Markdown escaping, emphasis, code, links, and smart chips."""
    # Group consecutive runs by link URL (None for unlinked text/chips).
    groups: list[tuple[str | None, list[tuple[str, bool, bool, bool]]]] = []

    def _push(txt: str, link_url: str | None, is_code: bool, is_bold: bool, is_italic: bool) -> None:
        if not txt:
            return
        if groups and groups[-1][0] == link_url:
            groups[-1][1].append((txt, is_code, is_bold, is_italic))
        else:
            groups.append((link_url, [(txt, is_code, is_bold, is_italic)]))

    for pe in elements:
        if "textRun" in pe:
            tr = pe["textRun"]
            txt = tr.get("content", "")
            if not txt:
                continue
            ts = tr.get("textStyle") or {}
            url = (ts.get("link") or {}).get("url")
            link_url = str(url) if isinstance(url, str) and url else None
            font_family = (ts.get("weightedFontFamily") or {}).get("fontFamily")
            _push(
                txt,
                link_url,
                _is_monospace_font(font_family if isinstance(font_family, str) else None),
                bool(ts.get("bold")),
                bool(ts.get("italic")),
            )
        elif "richLink" in pe:
            rl = pe["richLink"]
            props = rl.get("richLinkProperties") or {}
            title = str(props.get("title") or "")
            uri = str(props.get("uri") or "")
            ts = rl.get("textStyle") or {}
            label = title or uri
            if label:
                _push(label, uri or None, False, bool(ts.get("bold")), bool(ts.get("italic")))
        elif "person" in pe:
            person = pe["person"]
            props = person.get("personProperties") or {}
            name = str(props.get("name") or props.get("email") or "")
            ts = person.get("textStyle") or {}
            if name:
                _push(name, None, False, bool(ts.get("bold")), bool(ts.get("italic")))
        elif "dateElement" in pe:
            de = pe["dateElement"]
            display = str((de.get("dateElementProperties") or {}).get("displayText") or "")
            ts = de.get("textStyle") or {}
            if display:
                _push(display, None, False, bool(ts.get("bold")), bool(ts.get("italic")))
        elif "footnoteReference" in pe:
            dropped["footnotes"] = dropped.get("footnotes", 0) + 1
        elif "inlineObjectElement" in pe:
            dropped["images"] = dropped.get("images", 0) + 1
        elif "equation" in pe:
            dropped["equations"] = dropped.get("equations", 0) + 1

    # Strip the paragraph-terminating newline from the very last run before formatting.
    while groups:
        _, last_runs = groups[-1]
        if not last_runs:
            groups.pop()
            continue
        txt, is_code, is_bold, is_italic = last_runs[-1]
        if txt.endswith("\n"):
            trimmed = txt.rstrip("\n")
            if trimmed:
                last_runs[-1] = (trimmed, is_code, is_bold, is_italic)
            else:
                last_runs.pop()
                if not last_runs:
                    groups.pop()
        break

    parts: list[str] = []
    for link_url, raw_runs in groups:
        if not link_url:
            parts.extend(_render_styled_runs(raw_runs, line_break=line_break, in_table=in_table))
            continue

        lead, core_runs, trail = _split_runs_whitespace(raw_runs)
        if not core_runs:
            parts.append(f"{lead}{trail}".replace("\x0b", line_break))
            continue
        label_parts = _render_styled_runs(core_runs, line_break=line_break, in_table=in_table)
        encoded_url = _encode_markdown_url(link_url)
        parts.append(f"{lead.replace(chr(0x0B), line_break)}[{''.join(label_parts)}]({encoded_url}){trail.replace(chr(0x0B), line_break)}")

    rendered = "".join(parts)
    if escape_line_starts and rendered:
        rendered = "\n".join(_escape_line_start(line) for line in rendered.split("\n"))
    return rendered


# Paragraph styles read renders with a "#" prefix (see _render_structural_content).
_READ_HEADING_STYLES = frozenset({"TITLE", "HEADING_1", "HEADING_2", "HEADING_3", "HEADING_4"})


def _is_top_level_unordered(bullet: Any, lists_map: dict[str, Any]) -> bool:
    """True for a real list item at nesting level 0 whose list is bulleted, not numbered."""
    if not isinstance(bullet, dict) or int(bullet.get("nestingLevel") or 0) != 0:
        return False
    list_def = lists_map.get(str(bullet.get("listId") or ""))
    levels = ((list_def or {}).get("listProperties") or {}).get("nestingLevels") or [] if isinstance(list_def, dict) else []
    glyph_type = str(levels[0].get("glyphType") or "") if levels and isinstance(levels[0], dict) else ""
    return glyph_type not in _ORDERED_GLYPH_TYPES


def _list_item_prefix(
    bullet: dict[str, Any],
    lists_map: dict[str, Any],
    ordered_counters: dict[tuple[str, int], int],
    level_marker_widths: dict[int, int],
    *,
    inline: bool = False,
) -> str:
    list_id = str(bullet.get("listId") or "")
    level = max(0, int(bullet.get("nestingLevel") or 0))
    # Reset deeper counters and marker widths on BOTH bullet and ordered paths.
    for k in [k for k in ordered_counters if k[0] == list_id and k[1] > level]:
        del ordered_counters[k]
    for lvl in [lvl for lvl in level_marker_widths if lvl > level]:
        del level_marker_widths[lvl]

    is_ordered = False
    list_def = lists_map.get(list_id)
    if isinstance(list_def, dict):
        levels = (list_def.get("listProperties") or {}).get("nestingLevels") or []
        if 0 <= level < len(levels) and isinstance(levels[level], dict):
            glyph_type = str(levels[level].get("glyphType") or "")
            is_ordered = glyph_type in _ORDERED_GLYPH_TYPES

    if is_ordered:
        key = (list_id, level)
        ordered_counters[key] = ordered_counters.get(key, 0) + 1
        marker = f"{ordered_counters[key]}. "
    else:
        marker = "- "

    level_marker_widths[level] = len(marker)
    if inline:
        return marker
    indent_width = sum(level_marker_widths.get(lvl, 2) for lvl in range(level))
    return f"{' ' * indent_width}{marker}"


def _render_accepted_blocks(
    content: list[dict[str, Any]],
    *,
    lists_map: dict[str, Any],
    dropped: dict[str, int],
    inline: bool = False,
) -> list[tuple[str, str]]:
    """Render accepted structural elements as ``(block_kind, markdown_line)`` tuples."""
    blocks: list[tuple[str, str]] = []
    ordered_counters: dict[tuple[str, int], int] = {}
    level_marker_widths: dict[int, int] = {}

    def _reset_lists() -> None:
        ordered_counters.clear()
        level_marker_widths.clear()

    for structural in content:
        if "paragraph" in structural:
            p = structural["paragraph"]
            elements = p.get("elements", [])
            has_hr = any("horizontalRule" in pe for pe in elements)
            style = (p.get("paragraphStyle") or {}).get("namedStyleType", "NORMAL_TEXT")
            heading_prefix = "" if inline else _HEADING_PREFIX_MAP.get(style, "")
            line_break = "<br>" if inline else (" " if heading_prefix else "  \n")
            bullet = p.get("bullet")
            is_top_level_bullet = not inline and not has_hr and not heading_prefix and isinstance(bullet, dict)
            rendered = _render_accepted_paragraph_runs(
                elements,
                dropped=dropped,
                line_break=line_break,
                in_table=inline,
                escape_line_starts=not bool(heading_prefix) and not inline and not is_top_level_bullet,
            )
            if inline:
                if rendered.strip():
                    if isinstance(bullet, dict):
                        prefix = _list_item_prefix(bullet, lists_map, ordered_counters, level_marker_widths, inline=True)
                        item_body = rendered.strip()
                        if prefix.endswith("- ") and item_body.startswith("- "):
                            item_body = item_body[2:]
                        blocks.append(("inline", f"{prefix}{item_body}"))
                    else:
                        _reset_lists()
                        blocks.append(("inline", rendered.strip()))
                continue
            if has_hr:
                _reset_lists()
                blocks.append(("hr", "---"))
                if rendered.strip():
                    blocks.append(("para", rendered.strip()))
                continue
            if heading_prefix:
                _reset_lists()
                if rendered.strip():
                    blocks.append(("heading", f"{heading_prefix}{rendered.strip()}"))
                continue
            if is_top_level_bullet:
                assert isinstance(bullet, dict)
                if not rendered.strip():
                    continue
                prefix = _list_item_prefix(bullet, lists_map, ordered_counters, level_marker_widths, inline=False)
                item_body = rendered.strip()
                # Strip ONE redundant literal "- " before line-start escaping so "- foo" -> "- foo"
                # and "- - two" -> "- \- two" (never an empty bullet holding a nested bullet).
                if prefix.endswith("- ") and item_body.startswith("- "):
                    item_body = item_body[2:]
                item_body = "\n".join(_escape_line_start(line) for line in item_body.split("\n"))
                blocks.append(("list", f"{prefix}{item_body}"))
                continue
            _reset_lists()
            if rendered.strip():
                blocks.append(("para", rendered.strip()))
        elif "table" in structural:
            _reset_lists()
            table = structural["table"]
            rows = table.get("tableRows", [])
            table_lines: list[str] = []
            for r_idx, row in enumerate(rows):
                cells_txt: list[str] = []
                for cell in row.get("tableCells", []):
                    cell_blocks = _render_accepted_blocks(cell.get("content", []), lists_map=lists_map, dropped=dropped, inline=True)
                    cell_val = "<br>".join(text for _, text in cell_blocks).strip().replace("\n", "<br>")
                    cells_txt.append(cell_val)
                if inline:
                    table_lines.append(" | ".join(cells_txt))
                else:
                    table_lines.append("| " + " | ".join(cells_txt) + " |")
                    if r_idx == 0:
                        table_lines.append("| " + " | ".join("---" for _ in cells_txt) + " |")
            if table_lines:
                if inline:
                    blocks.append(("inline", " ; ".join(table_lines)))
                else:
                    blocks.append(("table", "\n".join(table_lines)))
        elif "tableOfContents" in structural:
            toc = structural["tableOfContents"]
            blocks.extend(_render_accepted_blocks(toc.get("content", []), lists_map=lists_map, dropped=dropped, inline=inline))
    return blocks


def collect_tab_suggestion_ids(
    doc: dict[str, Any],
    *,
    tab_id: str | None = None,
    tab_id_only: bool = False,
) -> list[str]:
    """Return sorted unique suggestion IDs present in rendered structures of the selected tab.

    Walks only ``body``, ``lists``, and ``inlineObjects`` (skipping unrendered ``footnotes``,
    ``headers``, and ``footers``) and accepts list fields (``suggestedInsertionIds``), dict maps
    (``suggestedTextStyleChanges``), and singular string IDs (``suggestedInsertionId``).
    """
    doc_tab, _ = select_tab(doc, tab_id=tab_id, id_only=tab_id_only)
    found: set[str] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key.startswith("suggested"):
                    if isinstance(value, str) and value:
                        found.add(value)
                    elif isinstance(value, list):
                        for item in value:
                            if isinstance(item, str) and item:
                                found.add(item)
                    elif isinstance(value, dict):
                        for sid in value:
                            if isinstance(sid, str) and sid:
                                found.add(sid)
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    for rendered_key in ("body", "lists", "inlineObjects"):
        if rendered_key in doc_tab:
            _walk(doc_tab[rendered_key])
    return sorted(found)


def render_accepted_markdown(
    doc: dict[str, Any],
    *,
    tab_id: str | None = None,
    tab_id_only: bool = False,
) -> AcceptedMarkdownResult:
    """Render a Docs API preview document tab as clean Git Markdown with tab and dropped-element results."""
    doc_tab, resolved_tab_id = select_tab(doc, tab_id=tab_id, id_only=tab_id_only)
    flat_tabs = _flatten_tabs(doc.get("tabs") or [])
    tab_count = len(flat_tabs) if flat_tabs else 1
    skipped_tabs = [
        {
            "tab_id": t.get("tabProperties", {}).get("tabId"),
            "title": t.get("tabProperties", {}).get("title"),
        }
        for t in flat_tabs
        if t.get("tabProperties", {}).get("tabId") != resolved_tab_id
    ]

    body_content = doc_tab.get("body", {}).get("content", [])
    lists_map = doc_tab.get("lists") or {}
    dropped: dict[str, int] = {}
    blocks = _render_accepted_blocks(body_content, lists_map=lists_map, dropped=dropped, inline=False)
    if not blocks:
        markdown = ""
    else:
        out_lines: list[str] = []
        prev_kind: str | None = None
        for kind, text in blocks:
            # Keep consecutive list items tight; separate all other blocks with a blank line.
            if prev_kind is not None and not (prev_kind == "list" and kind == "list"):
                out_lines.append("")
            out_lines.append(text)
            prev_kind = kind
        markdown = "\n".join(out_lines) + "\n"

    return AcceptedMarkdownResult(
        markdown=markdown,
        tab_id=resolved_tab_id,
        tab_count=tab_count,
        skipped_tabs=skipped_tabs,
        dropped_elements=dropped,
    )


def render_document_markdown(
    doc: dict[str, Any],
    *,
    tab_id: str | None = None,
    tab_id_only: bool = False,
) -> dict[str, Any]:
    """Render a readable view of text, inline suggestions, links, comments, and suggestion threads.

    Also computes ``header_before_first_hr``: the exact prefix of ``text`` rendered from
    structural elements up to and including the first ``horizontalRule`` paragraph (matching
    ``GoogleDocsClient.replace_all``'s preserved boundary), or ``""`` when the tab has no
    horizontal rule.
    """
    doc_tab, resolved_tab_id = select_tab(doc, tab_id=tab_id, id_only=tab_id_only)
    body_content = doc_tab.get("body", {}).get("content", [])
    links: list[dict[str, str]] = []
    suggestions: list[dict[str, Any]] = []
    hr_idx = _first_horizontal_rule_index(body_content)
    lists_map = doc_tab.get("lists") or {}
    if hr_idx is None:
        lines = _render_structural_content(body_content, links, suggestions, inline=False, lists_map=lists_map)
        full_text = "\n".join(lines).strip()
        header_before_first_hr = ""
    else:
        header_lines = _render_structural_content(body_content[: hr_idx + 1], links, suggestions, inline=False, lists_map=lists_map)
        body_lines = _render_structural_content(body_content[hr_idx + 1 :], links, suggestions, inline=False, lists_map=lists_map)
        raw_full = "\n".join(header_lines + body_lines)
        full_text = raw_full.strip()
        lead_stripped = len(raw_full) - len(raw_full.lstrip())
        header_end_in_raw = len("\n".join(header_lines)) + (1 if body_lines else 0)
        header_before_first_hr = full_text[: max(0, header_end_in_raw - lead_stripped)]

    available_tabs = [
        {
            "tab_id": t.get("tabProperties", {}).get("tabId"),
            "title": t.get("tabProperties", {}).get("title"),
        }
        for t in _flatten_tabs(doc.get("tabs") or [])
    ]

    return {
        "document_id": doc.get("documentId"),
        "title": doc.get("title"),
        "revision_id": doc.get("revisionId"),
        "tab_id": resolved_tab_id,
        "tabs": available_tabs,
        "text": full_text,
        "header_before_first_hr": header_before_first_hr,
        "links": links,
        "suggestions": suggestions,
        "suggestion_threads": doc.get("suggestions", []),
        "comments": doc.get("comments", []),
    }


if __name__ == "__main__":
    sys.stderr.write("nn-gdocs: Run the CLI instead: nn-gdocs --help\n")
    sys.exit(2)
