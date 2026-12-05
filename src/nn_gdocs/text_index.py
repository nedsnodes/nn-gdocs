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
    ends_on_protected_boundary: bool = False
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
    if tab_id is not None:
        raise ValueError(f"Tab {tab_id!r} not found; document has no tabs.")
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
        if "paragraph" in content[i] and any(
            k in content[i + 1] for k in ("table", "tableOfContents", "sectionBreak")
        ):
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
    str, list[int], list[int], list[str], list[int | None], list[bool], list[str | None], list[bool]
]:
    """Build character-to-UTF-16 index tables plus structural, boundary, and hyperlink metadata."""
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    containers: list[str] = []
    seg_ends: list[int | None] = []
    protected_flags: list[bool] = []
    link_urls: list[str | None] = []
    has_any_link: list[bool] = []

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
        any_link = isinstance(raw_link_obj, dict) and bool(raw_link_obj)
        run_link = raw_link_obj.get("url") if isinstance(raw_link_obj, dict) else None
        link_val = str(run_link) if run_link else None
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
            link_urls.append(link_val)
            has_any_link.append(any_link)
            cursor = end_pos

    return (
        "".join(chars),
        starts,
        ends,
        containers,
        seg_ends,
        protected_flags,
        link_urls,
        has_any_link,
    )


def build_char_index_map(
    body_content: list[dict[str, Any]],
    *,
    skip_suggested_deletions: bool = True,
    skip_suggested_insertions: bool = False,
    skip_table_of_contents: bool = True,
) -> tuple[str, list[int], list[int], list[str], list[int | None], list[bool]]:
    """Build character-to-UTF-16 index tables plus structural container & boundary metadata."""
    text, starts, ends, containers, seg_ends, protected_flags, _, _ = (
        _build_char_index_map_with_links(
            body_content,
            skip_suggested_deletions=skip_suggested_deletions,
            skip_suggested_insertions=skip_suggested_insertions,
            skip_table_of_contents=skip_table_of_contents,
        )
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
    full_text, starts, ends, containers, seg_ends, protected_flags, link_urls, has_any_link = (
        _build_char_index_map_with_links(
            body_content,
            skip_suggested_deletions=skip_suggested_deletions,
            skip_suggested_insertions=skip_suggested_insertions,
        )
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
        raise ValueError(
            f"Text {needle!r} (occurrence {occurrence}) not found in document{tab_note}."
        )

    if not _is_contiguous_span(found_pos, len(needle), starts, ends, containers):
        raise ValueError(
            f"Text {needle!r} (occurrence {occurrence}) in document{tab_note} is not a contiguous "
            "span (it crosses a pending deletion, inline object, or table-cell boundary) and was "
            "rejected to avoid modifying unselected content."
        )

    last_char_idx = found_pos + len(needle) - 1
    span_links = set(link_urls[found_pos : last_char_idx + 1])
    uniform_link = next(iter(span_links)) if len(span_links) == 1 else None
    return TextRange(
        start_index=starts[found_pos],
        end_index=ends[last_char_idx],
        tab_id=resolved_tab_id,
        segment_end_index=seg_ends[last_char_idx],
        ends_on_protected_boundary=protected_flags[last_char_idx],
        link_url=uniform_link,
        ends_in_link=has_any_link[last_char_idx],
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
    _, _, ends, _, _, _, _, has_any_link = _build_char_index_map_with_links(
        body_content,
        skip_suggested_deletions=True,
        skip_suggested_insertions=False,
    )
    for end_pos, is_linked in zip(ends, has_any_link, strict=True):
        if end_pos == insert_idx:
            return is_linked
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
                    suggested_link_suggested = True
                    s_url = change.get("textStyle", {}).get("link", {}).get("url")
                    suggested_link_url = str(s_url) if s_url else None
                    suggested_link_ids.append(str(sid))
                    break
        effective_link_url = suggested_link_url if suggested_link_suggested else link_url
        if effective_link_url and txt.strip():
            links.append({"text": txt.strip(), "url": effective_link_url})
        if ins_ids:
            suggestions.append(
                {"type": "insertion", "ids": ins_ids, "text": txt, "start": pe.get("startIndex")}
            )
        if del_ids:
            suggestions.append(
                {"type": "deletion", "ids": del_ids, "text": txt, "start": pe.get("startIndex")}
            )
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
            rendered = _render_paragraph_runs(
                p.get("elements", []), links, suggestions, inherited_deletion_ids=p_del_ids
            )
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
                    cells_txt.append(
                        " ".join(cell_parts).strip().replace("\n", " ").replace("|", r"\|")
                    )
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


def render_document_markdown(
    doc: dict[str, Any],
    *,
    tab_id: str | None = None,
    tab_id_only: bool = False,
) -> dict[str, Any]:
    """Render a readable view of text, inline suggestions, links, comments, and suggestion threads."""
    doc_tab, resolved_tab_id = select_tab(doc, tab_id=tab_id, id_only=tab_id_only)
    body_content = doc_tab.get("body", {}).get("content", [])
    links: list[dict[str, str]] = []
    suggestions: list[dict[str, Any]] = []
    lines = _render_structural_content(body_content, links, suggestions, inline=False)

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
        "text": "\n".join(lines).strip(),
        "links": links,
        "suggestions": suggestions,
        "suggestion_threads": doc.get("suggestions", []),
        "comments": doc.get("comments", []),
    }
