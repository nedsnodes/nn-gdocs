"""Exact UTF-16 index mapping over Google Docs v1 JSON structures.

Google Docs API indices are measured in UTF-16 code units (BMP chars = 1,
supplementary plane chars like emoji = 2). This module walks the document's
structural elements using Google's own ``startIndex`` values so range lookups
never drift across formatting runs, tables, or Unicode characters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TextRange:
    """A resolved UTF-16 range inside a Google Doc tab."""

    start_index: int
    end_index: int
    tab_id: str | None = None
    segment_end_index: int | None = None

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


def select_tab(doc: dict[str, Any], tab_id: str | None = None) -> tuple[dict[str, Any], str | None]:
    """Return ``(document_tab_dict, resolved_tab_id)`` from a ``documents.get`` response.

    Exact ``tabId`` matches are always resolved before ``title`` matches, and
    ambiguous titles raise ``ValueError``.
    """
    tabs = doc.get("tabs")
    if tabs:
        flat_tabs = _flatten_tabs(tabs)
        if tab_id:
            for tab in flat_tabs:
                props = tab.get("tabProperties", {})
                if props.get("tabId") == tab_id:
                    return tab["documentTab"], props.get("tabId")

            title_matches = [
                tab for tab in flat_tabs if tab.get("tabProperties", {}).get("title") == tab_id
            ]
            if len(title_matches) == 1:
                tab = title_matches[0]
                return tab["documentTab"], tab.get("tabProperties", {}).get("tabId")
            if len(title_matches) > 1:
                ids = [t.get("tabProperties", {}).get("tabId") for t in title_matches]
                raise ValueError(
                    f"Ambiguous tab title {tab_id!r}; matches multiple tab IDs: {', '.join(map(str, ids))}. "
                    "Pass an explicit tab ID instead."
                )

            available = [
                f"{t.get('tabProperties', {}).get('tabId')} ({t.get('tabProperties', {}).get('title')})"
                for t in flat_tabs
            ]
            raise ValueError(f"Tab {tab_id!r} not found. Available tabs: {', '.join(available)}")
        first = flat_tabs[0]
        return first["documentTab"], first.get("tabProperties", {}).get("tabId")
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
) -> list[tuple[dict[str, Any], str, int | None]]:
    """Yield ``(paragraph_element, container_id, segment_end)`` in document order.

    Table cells receive distinct container IDs and segment end bounds so a text
    match can never silently bridge across cell boundaries or deleted tables/rows/cells.
    """
    out: list[tuple[dict[str, Any], str, int | None]] = []
    for idx, structural in enumerate(content):
        if "paragraph" in structural:
            p = structural["paragraph"]
            if skip_suggested_deletions and _has_deletion_marker(p):
                continue
            for pe in p.get("elements", []):
                out.append((pe, container_id, segment_end))
        elif "table" in structural:
            table = structural["table"]
            if skip_suggested_deletions and _has_deletion_marker(table):
                continue
            for r_idx, row in enumerate(table.get("tableRows", [])):
                if skip_suggested_deletions and _has_deletion_marker(row):
                    continue
                for c_idx, cell in enumerate(row.get("tableCells", [])):
                    if skip_suggested_deletions and _has_deletion_marker(cell):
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
                        )
                    )
        elif "tableOfContents" in structural:
            toc_content = structural["tableOfContents"].get("content", [])
            out.extend(
                _iter_container_elements(
                    toc_content,
                    container_id=f"{container_id}/toc{idx}",
                    segment_end=_segment_end_of(toc_content),
                    skip_suggested_deletions=skip_suggested_deletions,
                )
            )
    return out


def build_char_index_map(
    body_content: list[dict[str, Any]],
    *,
    skip_suggested_deletions: bool = True,
    skip_suggested_insertions: bool = False,
) -> tuple[str, list[int], list[int], list[str], list[int | None]]:
    """Build character-to-UTF-16 index tables plus structural container metadata."""
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    containers: list[str] = []
    seg_ends: list[int | None] = []

    body_end = _segment_end_of(body_content)
    for pe, container_id, seg_end in _iter_container_elements(
        body_content,
        container_id="body",
        segment_end=body_end,
        skip_suggested_deletions=skip_suggested_deletions,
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
        cursor = int(pe["startIndex"])
        for ch in text:
            width = utf16_len(ch)
            chars.append(ch)
            starts.append(cursor)
            ends.append(cursor + width)
            containers.append(container_id)
            seg_ends.append(seg_end)
            cursor += width

    return "".join(chars), starts, ends, containers, seg_ends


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
    skip_suggested_deletions: bool = True,
) -> TextRange:
    """Locate the Nth (1-based) contiguous occurrence of ``needle`` and return its TextRange.

    Matches that bridge across a skipped pending deletion, an inline object, or a
    table-cell boundary are rejected so callers never mutate unselected content.
    """
    if not needle:
        raise ValueError("Search text must not be empty.")
    if occurrence < 1:
        raise ValueError("occurrence must be >= 1.")

    doc_tab, resolved_tab_id = select_tab(doc, tab_id=tab_id)
    body_content = doc_tab.get("body", {}).get("content", [])
    full_text, starts, ends, containers, seg_ends = build_char_index_map(
        body_content, skip_suggested_deletions=skip_suggested_deletions
    )

    contiguous_matches: list[int] = []
    discontiguous_count = 0
    search_from = 0
    while True:
        pos = full_text.find(needle, search_from)
        if pos == -1:
            break
        if _is_contiguous_span(pos, len(needle), starts, ends, containers):
            contiguous_matches.append(pos)
            if len(contiguous_matches) == occurrence:
                last_char_idx = pos + len(needle) - 1
                return TextRange(
                    start_index=starts[pos],
                    end_index=ends[last_char_idx],
                    tab_id=resolved_tab_id,
                    segment_end_index=seg_ends[last_char_idx],
                )
        else:
            discontiguous_count += 1
        search_from = pos + 1

    tab_note = f" tab {resolved_tab_id!r}" if resolved_tab_id else ""
    if discontiguous_count:
        raise ValueError(
            f"Text {needle!r} (occurrence {occurrence}) was not found as a contiguous span in document"
            f"{tab_note} ({discontiguous_count} match(es) spanned a pending deletion, inline object, "
            "or table-cell boundary and were rejected to avoid modifying unselected content)."
        )
    raise ValueError(
        f"Text {needle!r} (occurrence {occurrence}) not found in document{tab_note}."
    )


def body_end_index(doc: dict[str, Any], *, tab_id: str | None = None) -> tuple[int, str | None]:
    """Return the insertion index just before the final trailing newline of a body."""
    doc_tab, resolved_tab_id = select_tab(doc, tab_id=tab_id)
    content = doc_tab.get("body", {}).get("content", [])
    if not content:
        return 1, resolved_tab_id
    end_idx = int(content[-1].get("endIndex", 2))
    return max(1, end_idx - 1), resolved_tab_id


def _render_paragraph_runs(
    elements: list[dict[str, Any]],
    links: list[dict[str, str]],
    suggestions: list[dict[str, Any]],
) -> str:
    parts: list[str] = []
    for pe in elements:
        tr = pe.get("textRun")
        if not tr:
            continue
        txt = tr.get("content", "")
        ins_ids = tr.get("suggestedInsertionIds") or []
        del_ids = tr.get("suggestedDeletionIds") or []
        link_url = tr.get("textStyle", {}).get("link", {}).get("url")
        if link_url and txt.strip():
            links.append({"text": txt.strip(), "url": link_url})
        if ins_ids:
            suggestions.append(
                {"type": "insertion", "ids": ins_ids, "text": txt, "start": pe.get("startIndex")}
            )
            parts.append(f"[+SUGGESTED_INS:{txt}]")
        elif del_ids:
            suggestions.append(
                {"type": "deletion", "ids": del_ids, "text": txt, "start": pe.get("startIndex")}
            )
            parts.append(f"[-SUGGESTED_DEL:{txt}]")
        elif link_url and txt.strip():
            parts.append(f"[{txt}]({link_url})")
        else:
            parts.append(txt)
    return "".join(parts).rstrip("\n")


def render_document_markdown(doc: dict[str, Any], *, tab_id: str | None = None) -> dict[str, Any]:
    """Render a readable view of text, inline suggestions, links, comments, and suggestion threads."""
    doc_tab, resolved_tab_id = select_tab(doc, tab_id=tab_id)
    body_content = doc_tab.get("body", {}).get("content", [])
    lines: list[str] = []
    links: list[dict[str, str]] = []
    suggestions: list[dict[str, Any]] = []

    for structural in body_content:
        if "paragraph" in structural:
            p = structural["paragraph"]
            style = p.get("paragraphStyle", {}).get("namedStyleType", "NORMAL_TEXT")
            prefix = {
                "TITLE": "# ",
                "HEADING_1": "# ",
                "HEADING_2": "## ",
                "HEADING_3": "### ",
                "HEADING_4": "#### ",
            }.get(style, "")
            rendered = _render_paragraph_runs(p.get("elements", []), links, suggestions)
            lines.append(f"{prefix}{rendered}" if rendered else "")
        elif "table" in structural:
            rows = structural["table"].get("tableRows", [])
            for r_idx, row in enumerate(rows):
                cells_txt: list[str] = []
                for cell in row.get("tableCells", []):
                    cell_parts: list[str] = []
                    for cell_el in cell.get("content", []):
                        if "paragraph" in cell_el:
                            rendered_cell = _render_paragraph_runs(
                                cell_el["paragraph"].get("elements", []), links, suggestions
                            )
                            if rendered_cell:
                                cell_parts.append(rendered_cell)
                    cells_txt.append(" ".join(cell_parts).strip().replace("\n", " "))
                lines.append("| " + " | ".join(cells_txt) + " |")
                if r_idx == 0:
                    lines.append("| " + " | ".join("---" for _ in cells_txt) + " |")

    return {
        "document_id": doc.get("documentId"),
        "title": doc.get("title"),
        "revision_id": doc.get("revisionId"),
        "tab_id": resolved_tab_id,
        "text": "\n".join(lines).strip(),
        "links": links,
        "suggestions": suggestions,
        "suggestion_threads": doc.get("suggestions", []),
        "comments": doc.get("comments", []),
    }
