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
    """Return ``(document_tab_dict, resolved_tab_id)`` from a ``documents.get`` response."""
    tabs = doc.get("tabs")
    if tabs:
        flat_tabs = _flatten_tabs(tabs)
        if tab_id:
            for tab in flat_tabs:
                props = tab.get("tabProperties", {})
                if props.get("tabId") == tab_id or props.get("title") == tab_id:
                    return tab["documentTab"], props.get("tabId")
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


def _iter_paragraph_elements(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Yield every paragraph element in document order, including inside tables."""
    elements: list[dict[str, Any]] = []
    for structural in content:
        if "paragraph" in structural:
            elements.extend(structural["paragraph"].get("elements", []))
        elif "table" in structural:
            for row in structural["table"].get("tableRows", []):
                for cell in row.get("tableCells", []):
                    elements.extend(_iter_paragraph_elements(cell.get("content", [])))
        elif "tableOfContents" in structural:
            elements.extend(
                _iter_paragraph_elements(structural["tableOfContents"].get("content", []))
            )
    return elements


def build_char_index_map(
    body_content: list[dict[str, Any]],
    *,
    skip_suggested_deletions: bool = True,
    skip_suggested_insertions: bool = False,
) -> tuple[str, list[int], list[int]]:
    """Build ``(visible_text, char_start_utf16, char_end_utf16)`` for a body.

    For every character ``i`` in ``visible_text``, ``char_start_utf16[i]`` and
    ``char_end_utf16[i]`` give its exact UTF-16 ``[startIndex, endIndex)`` in
    the Google Doc.
    """
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []

    for pe in _iter_paragraph_elements(body_content):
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
            cursor += width

    return "".join(chars), starts, ends


def find_text_range(
    doc: dict[str, Any],
    needle: str,
    *,
    occurrence: int = 1,
    tab_id: str | None = None,
    skip_suggested_deletions: bool = True,
) -> TextRange:
    """Locate the Nth (1-based) occurrence of ``needle`` and return its UTF-16 TextRange."""
    if not needle:
        raise ValueError("Search text must not be empty.")
    if occurrence < 1:
        raise ValueError("occurrence must be >= 1.")

    doc_tab, resolved_tab_id = select_tab(doc, tab_id=tab_id)
    body_content = doc_tab.get("body", {}).get("content", [])
    full_text, starts, ends = build_char_index_map(
        body_content, skip_suggested_deletions=skip_suggested_deletions
    )

    search_from = 0
    found_pos = -1
    for _ in range(occurrence):
        found_pos = full_text.find(needle, search_from)
        if found_pos == -1:
            break
        search_from = found_pos + 1

    if found_pos == -1:
        raise ValueError(
            f"Text {needle!r} (occurrence {occurrence}) not found in document"
            + (f" tab {resolved_tab_id!r}" if resolved_tab_id else "")
            + "."
        )

    last_char_idx = found_pos + len(needle) - 1
    return TextRange(
        start_index=starts[found_pos],
        end_index=ends[last_char_idx],
        tab_id=resolved_tab_id,
    )


def body_end_index(doc: dict[str, Any], *, tab_id: str | None = None) -> tuple[int, str | None]:
    """Return the insertion index just before the final trailing newline of a body."""
    doc_tab, resolved_tab_id = select_tab(doc, tab_id=tab_id)
    content = doc_tab.get("body", {}).get("content", [])
    if not content:
        return 1, resolved_tab_id
    end_idx = int(content[-1].get("endIndex", 2))
    return max(1, end_idx - 1), resolved_tab_id


def render_document_markdown(doc: dict[str, Any], *, tab_id: str | None = None) -> dict[str, Any]:
    """Render a readable view of text, inline suggestions, links, and comments."""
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
            parts: list[str] = []
            for pe in p.get("elements", []):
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
            rendered = "".join(parts).rstrip("\n")
            lines.append(f"{prefix}{rendered}" if rendered else "")
        elif "table" in structural:
            rows = structural["table"].get("tableRows", [])
            for r_idx, row in enumerate(rows):
                cells_txt = []
                for cell in row.get("tableCells", []):
                    c_text, _, _ = build_char_index_map(cell.get("content", []))
                    cells_txt.append(c_text.strip().replace("\n", " "))
                lines.append("| " + " | ".join(cells_txt) + " |")
                if r_idx == 0:
                    lines.append("| " + " | ".join("---" for _ in cells_txt) + " |")

    raw_comments = doc.get("comments", [])
    return {
        "document_id": doc.get("documentId"),
        "title": doc.get("title"),
        "revision_id": doc.get("revisionId"),
        "tab_id": resolved_tab_id,
        "text": "\n".join(lines).strip(),
        "links": links,
        "suggestions": suggestions,
        "comments": raw_comments,
    }
