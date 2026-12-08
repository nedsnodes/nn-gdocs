"""Exact UTF-16 index mapping over Google Docs v1 JSON structures.

Google Docs API indices are measured in UTF-16 code units (BMP chars = 1,
supplementary plane chars like emoji = 2). This module walks the document's
structural elements using Google's own ``startIndex`` values so range lookups
never drift across formatting runs, tables, or Unicode characters.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from typing import Any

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

    search_from = 0
    found_pos = -1
    for _ in range(occurrence):
        found_pos = full_text.find(needle, search_from)
        if found_pos == -1:
            break
        search_from = found_pos + 1

    tab_note = f" tab {resolved_tab_id!r}" if resolved_tab_id else ""
    if found_pos == -1:
        raise TargetNotFoundError(f"Text {needle!r} (occurrence {occurrence}) not found in document{tab_note}.")

    if not _is_contiguous_span(found_pos, len(needle), starts, ends, containers):
        raise ValueError(
            f"Text {needle!r} (occurrence {occurrence}) in document{tab_note} is not a contiguous "
            "span (it crosses a pending deletion, inline object, or table-cell boundary) and was "
            "rejected to avoid modifying unselected content."
        )

    last_char_idx = found_pos + len(needle) - 1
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
) -> list[str]:
    """Recursively render paragraphs and tables (including nested tables inside cells)."""
    lines: list[str] = []
    for structural in content:
        if "paragraph" in structural:
            p = structural["paragraph"]
            p_del_ids = p.get("suggestedDeletionIds") or inherited_deletion_ids
            prefix = ""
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


def find_header_last_edit_range(
    doc: dict[str, Any],
    *,
    tab_id: str | None = None,
    tab_id_only: bool = False,
) -> tuple[TextRange, str] | None:
    """Locate the ``#last-edit: <YYYY-MM-DD|pending>`` value span in the tab's header block.

    Returns ``(value_text_range, current_value)`` when a live, contiguous header
    ``#last-edit`` metadata field is present before the first horizontal rule,
    or ``None`` when the header has no such field (or when the doc lacks a
    qualifying header rule, or when the field sits inside a pending suggestion).
    """
    doc_tab, resolved_tab_id = select_tab(doc, tab_id=tab_id, id_only=tab_id_only)
    body_content = doc_tab.get("body", {}).get("content", [])
    header_content = _extract_header_elements(body_content)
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


def _render_accepted_paragraph_runs(elements: list[dict[str, Any]]) -> str:
    """Render accepted paragraph runs as plain text + merged inline ``[label](url)`` links.

    Skips any ``suggestedInsertionIds`` runs defensively and merges consecutive runs
    sharing the exact same link URL so split runs never produce broken adjacent links.
    """
    segments: list[tuple[str, str | None]] = []  # (text, link_url)
    for pe in elements:
        tr = pe.get("textRun")
        if not tr:
            continue
        if tr.get("suggestedInsertionIds"):
            continue
        txt = tr.get("content", "")
        if not txt:
            continue
        url = (tr.get("textStyle") or {}).get("link", {}).get("url")
        link_url = str(url) if isinstance(url, str) and url else None
        if segments and segments[-1][1] == link_url:
            segments[-1] = (segments[-1][0] + txt, link_url)
        else:
            segments.append((txt, link_url))

    parts: list[str] = []
    for txt, link_url in segments:
        if not link_url:
            parts.append(txt)
            continue
        # Keep leading/trailing whitespace outside the Markdown link brackets.
        lead_len = len(txt) - len(txt.lstrip(" \t\n"))
        trail_len = len(txt) - len(txt.rstrip(" \t\n"))
        core = txt[lead_len : len(txt) - trail_len if trail_len else len(txt)]
        lead = txt[:lead_len]
        trail = txt[len(txt) - trail_len :] if trail_len else ""
        if core:
            parts.append(f"{lead}[{core}]({link_url}){trail}")
        else:
            parts.append(txt)
    return "".join(parts).rstrip("\n")


def _list_item_prefix(bullet: dict[str, Any], lists_map: dict[str, Any], ordered_counters: dict[tuple[str, int], int]) -> str:
    list_id = str(bullet.get("listId") or "")
    level = int(bullet.get("nestingLevel") or 0)
    indent = "  " * max(0, level)
    is_ordered = False
    list_def = lists_map.get(list_id)
    if isinstance(list_def, dict):
        levels = (list_def.get("listProperties") or {}).get("nestingLevels") or []
        if 0 <= level < len(levels) and isinstance(levels[level], dict):
            glyph_type = str(levels[level].get("glyphType") or "")
            is_ordered = glyph_type in _ORDERED_GLYPH_TYPES
    if is_ordered:
        key = (list_id, level)
        # Reset deeper level counters when returning to an outer level.
        for k in [k for k in ordered_counters if k[0] == list_id and k[1] > level]:
            del ordered_counters[k]
        ordered_counters[key] = ordered_counters.get(key, 0) + 1
        return f"{indent}{ordered_counters[key]}. "
    return f"{indent}- "


def _render_accepted_blocks(
    content: list[dict[str, Any]],
    *,
    lists_map: dict[str, Any],
    inline: bool = False,
) -> list[tuple[str, str]]:
    """Render accepted structural elements as ``(block_kind, markdown_line)`` tuples."""
    blocks: list[tuple[str, str]] = []
    ordered_counters: dict[tuple[str, int], int] = {}

    for structural in content:
        if "paragraph" in structural:
            p = structural["paragraph"]
            if p.get("suggestedInsertionIds"):
                continue
            elements = p.get("elements", [])
            has_hr = any("horizontalRule" in pe for pe in elements)
            rendered = _render_accepted_paragraph_runs(elements)
            if inline:
                if rendered.strip():
                    blocks.append(("inline", rendered.strip()))
                continue
            if has_hr:
                ordered_counters.clear()
                blocks.append(("hr", "---"))
                if rendered.strip():
                    blocks.append(("para", rendered.strip()))
                continue
            style = (p.get("paragraphStyle") or {}).get("namedStyleType", "NORMAL_TEXT")
            heading_prefix = _HEADING_PREFIX_MAP.get(style, "")
            if heading_prefix:
                ordered_counters.clear()
                if rendered.strip():
                    blocks.append(("heading", f"{heading_prefix}{rendered.strip()}"))
                continue
            bullet = p.get("bullet")
            if isinstance(bullet, dict):
                if not rendered.strip():
                    continue
                prefix = _list_item_prefix(bullet, lists_map, ordered_counters)
                blocks.append(("list", f"{prefix}{rendered.strip()}"))
                continue
            ordered_counters.clear()
            if rendered.strip():
                blocks.append(("para", rendered.strip()))
        elif "table" in structural:
            ordered_counters.clear()
            table = structural["table"]
            if table.get("suggestedInsertionIds"):
                continue
            rows = table.get("tableRows", [])
            table_lines: list[str] = []
            for r_idx, row in enumerate(rows):
                if row.get("suggestedInsertionIds"):
                    continue
                cells_txt: list[str] = []
                for cell in row.get("tableCells", []):
                    if cell.get("suggestedInsertionIds"):
                        continue
                    cell_blocks = _render_accepted_blocks(cell.get("content", []), lists_map=lists_map, inline=True)
                    cell_val = " ".join(text for _, text in cell_blocks).strip().replace("\n", " ").replace("|", r"\|")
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
            if toc.get("suggestedInsertionIds"):
                continue
            blocks.extend(_render_accepted_blocks(toc.get("content", []), lists_map=lists_map, inline=inline))
    return blocks


def render_accepted_markdown(
    doc: dict[str, Any],
    *,
    tab_id: str | None = None,
    tab_id_only: bool = False,
) -> str:
    """Render a Docs API ``PREVIEW_WITHOUT_SUGGESTIONS`` document tab as clean Git Markdown.

    Preserves headings, horizontal rules (``---``), bullet/numbered lists, tables,
    and inline clickable ``[label](url)`` hyperlinks while excluding all pending
    suggested insertions and avoiding Drive export artifacts (mashed suggestions,
    ``- ## Heading`` bullets, and backslash escapes).
    """
    doc_tab, _ = select_tab(doc, tab_id=tab_id, id_only=tab_id_only)
    body_content = doc_tab.get("body", {}).get("content", [])
    lists_map = doc_tab.get("lists") or {}
    blocks = _render_accepted_blocks(body_content, lists_map=lists_map, inline=False)
    if not blocks:
        return ""

    out_lines: list[str] = []
    prev_kind: str | None = None
    for kind, text in blocks:
        # Keep consecutive list items tight; separate all other blocks with a blank line.
        if prev_kind is not None and not (prev_kind == "list" and kind == "list"):
            out_lines.append("")
        out_lines.append(text)
        prev_kind = kind
    return "\n".join(out_lines) + "\n"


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
    if hr_idx is None:
        lines = _render_structural_content(body_content, links, suggestions, inline=False)
        full_text = "\n".join(lines).strip()
        header_before_first_hr = ""
    else:
        header_lines = _render_structural_content(body_content[: hr_idx + 1], links, suggestions, inline=False)
        body_lines = _render_structural_content(body_content[hr_idx + 1 :], links, suggestions, inline=False)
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
