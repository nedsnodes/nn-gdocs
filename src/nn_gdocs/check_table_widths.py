"""Find Pageless tables wider than the cap, whoever widened them.

In Pageless mode a table wider than the reader's window does not shrink: it
scrolls sideways and its cells' text runs off the right edge instead of
wrapping. format-tables and create size tables to the cap, but a column added
or dragged in the Docs UI widens a table later, so this check reads every doc
in a folder and the folders below it and lists the tables over the cap. Fix one with format-tables.
"""

from __future__ import annotations

import sys
from typing import Any, Protocol

from nn_gdocs.google_docs_client import DEFAULT_TARGET_TABLE_WIDTH_PT, GOOGLE_DOC_MIME_TYPE, _validate_positive_pt

# format-tables rounds each column to 0.1 PT, so a formatted table can total a hair over the cap.
WIDTH_SLACK_PT = 1.0


class _DocsReader(Protocol):
    def list_folder(self, folder_id_or_url: str) -> list[dict[str, Any]]: ...

    def get_raw_doc(self, doc_id_or_url: str, *, include_comments: bool = True) -> dict[str, Any]: ...


def _all_tabs(tabs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tab in tabs:
        out.append(tab)
        out.extend(_all_tabs(tab.get("childTabs") or []))
    return out


def table_width_pt(table: dict[str, Any]) -> float:
    """Sum the widths of the table's real columns.

    The Docs API can keep a width entry for a deleted column, so only the first
    ``columns`` entries count. An evenly distributed column has no fixed width
    and fits the page, so it adds nothing.
    """
    props = (table.get("tableStyle") or {}).get("tableColumnProperties") or []
    ncols = table.get("columns") or len(props)
    return round(sum(float((p.get("width") or {}).get("magnitude") or 0.0) for p in props[:ncols]), 1)


def wide_tables(raw_doc: dict[str, Any], *, max_width_pt: float) -> list[dict[str, Any]]:
    """List the top-level tables in Pageless tabs whose width exceeds max_width_pt."""
    found: list[dict[str, Any]] = []
    for tab in _all_tabs(raw_doc.get("tabs") or []):
        doc_tab = tab.get("documentTab") or {}
        mode = ((doc_tab.get("documentStyle") or {}).get("documentFormat") or {}).get("documentMode")
        if mode != "PAGELESS":
            continue
        table_index = 0
        for element in (doc_tab.get("body") or {}).get("content") or []:
            if "table" not in element:
                continue
            table_index += 1
            width = table_width_pt(element["table"])
            if width > max_width_pt + WIDTH_SLACK_PT:
                props = tab.get("tabProperties") or {}
                found.append(
                    {
                        "tab_id": props.get("tabId"),
                        "tab_title": props.get("title"),
                        "table_index": table_index,
                        "start_index": element.get("startIndex"),
                        "width_pt": width,
                    }
                )
    return found


def check_table_widths(
    client: _DocsReader,
    folder_id_or_url: str,
    *,
    max_width_pt: float = DEFAULT_TARGET_TABLE_WIDTH_PT,
) -> dict[str, Any]:
    """Read every Google Doc in the folder and the folders below it, and report its over-wide Pageless tables."""
    _validate_positive_pt("max_width_pt", max_width_pt)
    docs = [f for f in client.list_folder(folder_id_or_url) if f.get("mimeType") == GOOGLE_DOC_MIME_TYPE]
    offenders: list[dict[str, Any]] = []
    for f in docs:
        tables = wide_tables(client.get_raw_doc(f["id"], include_comments=False), max_width_pt=max_width_pt)
        if tables:
            offenders.append({"document_id": f["id"], "title": f.get("name"), "tables": tables})
    return {
        "output_state": "ok" if not offenders else "wide_tables_found",
        "max_width_pt": max_width_pt,
        "docs_checked": len(docs),
        "docs_with_wide_tables": offenders,
    }


if __name__ == "__main__":
    sys.stderr.write("nn-gdocs: Run the CLI instead: nn-gdocs check-table-widths --help\n")
    sys.exit(2)
