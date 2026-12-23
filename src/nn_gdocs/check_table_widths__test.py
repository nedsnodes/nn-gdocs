from __future__ import annotations

import json
from typing import Any, Self

import pytest

from nn_gdocs import nn_gdocs__cli as cli
from nn_gdocs.check_table_widths import check_table_widths, table_width_pt, wide_tables
from nn_gdocs.google_docs_client import GOOGLE_DOC_MIME_TYPE


def _table(widths: list[float | None], *, columns: int | None = None) -> dict[str, Any]:
    props: list[dict[str, Any]] = []
    for w in widths:
        if w is None:
            props.append({"widthType": "EVENLY_DISTRIBUTED"})
        else:
            props.append({"widthType": "FIXED_WIDTH", "width": {"magnitude": w, "unit": "PT"}})
    table: dict[str, Any] = {"tableStyle": {"tableColumnProperties": props}}
    if columns is not None:
        table["columns"] = columns
    return table


def _tab(tables: list[dict[str, Any]], *, mode: str | None = "PAGELESS", tab_id: str = "t.0", children: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"startIndex": 1, "paragraph": {}}]
    content += [{"startIndex": 10 * (i + 1), "table": t} for i, t in enumerate(tables)]
    doc_tab: dict[str, Any] = {"body": {"content": content}}
    if mode:
        doc_tab["documentStyle"] = {"documentFormat": {"documentMode": mode}}
    tab: dict[str, Any] = {"tabProperties": {"tabId": tab_id, "title": f"Tab {tab_id}"}, "documentTab": doc_tab}
    if children:
        tab["childTabs"] = children
    return tab


def test_table_width_ignores_stale_props_past_column_count_and_evenly_distributed() -> None:
    assert table_width_pt(_table([220.4, 719.6, 430.0], columns=2)) == 940.0
    assert table_width_pt(_table([300.0, 400.0])) == 700.0
    assert table_width_pt(_table([None, None], columns=2)) == 0.0
    assert table_width_pt({}) == 0.0


def test_wide_tables_flags_only_pageless_tables_over_the_cap_including_child_tabs() -> None:
    raw = {
        "tabs": [
            _tab(
                [_table([220.0, 720.0], columns=2), _table([300.0, 700.0], columns=2), _table([220.0, 720.5], columns=2)],
                children=[_tab([_table([500.0, 500.0], columns=2)], tab_id="t.child")],
            ),
            _tab([_table([600.0, 600.0], columns=2)], mode=None, tab_id="t.paged"),
        ]
    }
    found = wide_tables(raw, max_width_pt=940.0)
    # 940.5 is within the rounding slack; the Paged tab's table is bounded by its page, so never flagged.
    assert found == [
        {"tab_id": "t.0", "tab_title": "Tab t.0", "table_index": 2, "start_index": 20, "width_pt": 1000.0},
        {"tab_id": "t.child", "tab_title": "Tab t.child", "table_index": 1, "start_index": 10, "width_pt": 1000.0},
    ]


class _FakeReader:
    def __init__(self, files: list[dict[str, Any]], docs: dict[str, dict[str, Any]]) -> None:
        self.files = files
        self.docs = docs
        self.reads: list[str] = []

    def list_folder(self, folder_id_or_url: str) -> list[dict[str, Any]]:
        return self.files

    def get_raw_doc(self, doc_id_or_url: str, *, include_comments: bool = True) -> dict[str, Any]:
        assert include_comments is False
        self.reads.append(doc_id_or_url)
        return self.docs[doc_id_or_url]

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _reader() -> _FakeReader:
    files = [
        {"id": "WIDE", "name": "Wide Doc", "mimeType": GOOGLE_DOC_MIME_TYPE},
        {"id": "OK", "name": "Fine Doc", "mimeType": GOOGLE_DOC_MIME_TYPE},
        {"id": "SHEET", "name": "A Sheet", "mimeType": "application/vnd.google-apps.spreadsheet"},
    ]
    docs = {
        "WIDE": {"tabs": [_tab([_table([75.0, 664.5, 95.9, 152.2], columns=4)])]},
        "OK": {"tabs": [_tab([_table([220.4, 719.6], columns=2)])]},
    }
    return _FakeReader(files, docs)


def test_check_table_widths_reads_only_docs_and_reports_offenders() -> None:
    reader = _reader()
    report = check_table_widths(reader, "FOLDER", max_width_pt=940.0)
    assert reader.reads == ["WIDE", "OK"]
    assert report["output_state"] == "wide_tables_found"
    assert report["docs_checked"] == 2
    assert [d["document_id"] for d in report["docs_with_wide_tables"]] == ["WIDE"]
    assert report["docs_with_wide_tables"][0]["tables"][0]["width_pt"] == 987.6

    assert check_table_widths(reader, "FOLDER", max_width_pt=1000.0)["output_state"] == "ok"


@pytest.mark.parametrize("cap", [0, -5, float("nan"), float("inf")])
def test_check_table_widths_rejects_a_cap_that_is_not_finite_and_positive(cap: float) -> None:
    with pytest.raises(ValueError, match="max_width_pt must be a finite positive number"):
        check_table_widths(_reader(), "FOLDER", max_width_pt=cap)


def test_cli_exit_codes_and_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    reader = _reader()
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: reader)

    assert cli.run_nn_gdocs_cli(["-a", "agy", "check-table-widths", "FOLDER"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["folder_id"] == "FOLDER"
    assert out["output_state"] == "wide_tables_found"

    assert cli.run_nn_gdocs_cli(["-a", "agy", "check-table-widths", "FOLDER", "--max-width", "1000"]) == 0
    assert json.loads(capsys.readouterr().out)["output_state"] == "ok"

    assert cli.run_nn_gdocs_cli(["-a", "agy", "check-table-widths", "FOLDER", "--max-width", "-5"]) == 2
    assert json.loads(capsys.readouterr().out)["output_state"] == "error"


def test_cli_requires_a_folder(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv("NN_GDOCS_DEFAULT_FOLDER", raising=False)
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: _reader())
    with pytest.raises(SystemExit) as exc:
        cli.run_nn_gdocs_cli(["-a", "agy", "check-table-widths"])
    assert exc.value.code == 2
