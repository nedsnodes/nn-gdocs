"""Tests for change-list-apply: planning against one read, refusals, index-safe ordering, one pinned write, verify."""

from __future__ import annotations

from typing import Any, Self

import pytest

from nn_gdocs.change_list_apply import apply_change_list, apply_doc_changes, plan_doc_changes, resolve_write_mode
from nn_gdocs.google_docs_client import WriteResult
from nn_gdocs.nn_gdocs_errors import RevisionConflictError

HEADER_EDIT = "Index: x · #edit · #last-edit: 2026-01-01\n"
HEADER_SUGGEST = "Index: x · #suggest\n"
HR = "<hr>"  # a header-closing horizontal rule paragraph, as NN docs have


def _doc(*paragraphs: str | list[tuple[str, dict[str, Any]]], revision: str = "rev1") -> dict[str, Any]:
    """Build a documents.get body; a paragraph is plain text or a list of (run text, extra textRun fields)."""
    content, idx = [], 1
    for para in paragraphs:
        if para == HR:
            elements = [
                {"startIndex": idx, "endIndex": idx + 1, "horizontalRule": {}},
                {"startIndex": idx + 1, "endIndex": idx + 2, "textRun": {"content": "\n"}},
            ]
            content.append({"startIndex": idx, "endIndex": idx + 2, "paragraph": {"elements": elements}})
            idx += 2
            continue
        runs = [(para, {})] if isinstance(para, str) else para
        elements, start = [], idx
        for text, extra in runs:
            n = len(text.encode("utf-16-le")) // 2
            elements.append({"startIndex": idx, "endIndex": idx + n, "textRun": {"content": text, **extra}})
            idx += n
        content.append({"startIndex": start, "endIndex": idx, "paragraph": {"elements": elements}})
    return {"documentId": "doc1", "revisionId": revision, "body": {"content": content}}


def _first_index(req: dict[str, Any]) -> int:
    body = next(iter(req.values()))
    if "location" in body:
        return body["location"]["index"]
    return body["range"]["startIndex"]


def test_resolve_write_mode_reads_header_tag_and_explicit_mode_wins() -> None:
    assert resolve_write_mode(_doc(HEADER_SUGGEST, "a\n"), "auto", None, False)[0] == "SUGGEST"
    assert resolve_write_mode(_doc(HEADER_EDIT, "a\n"), "auto", None, False)[0] == "EDIT"
    assert resolve_write_mode(_doc("no tags here\n"), "auto", None, False)[0] == "EDIT"
    assert resolve_write_mode(_doc(HEADER_EDIT), "suggest", None, False)[0] == "SUGGEST"


def test_resolve_write_mode_reads_the_whole_header_block_in_accepted_text_only() -> None:
    title_first = _doc("NN Naming Rules\n", "Index: x · Status: #placeholder · #suggest ·\n", HR, "Body mentions #edit.\n")
    assert resolve_write_mode(title_first, "auto", None, False)[0] == "SUGGEST"
    pending_tag = _doc([("Index: x · ", {}), ("#suggest", {"suggestedInsertionIds": ["s1"]}), ("\n", {})], HR, "Body.\n")
    assert resolve_write_mode(pending_tag, "auto", None, False)[0] == "EDIT"
    # A pending deletion or replacement covering #suggest has not been accepted yet, so the accepted header still carries #suggest.
    pending_replace_with_hr = _doc(
        [
            ("Index: x · ", {}),
            ("Status: #placeholder · #suggest", {"suggestedDeletionIds": ["s1"]}),
            ("Status: #live · #suggest", {"suggestedInsertionIds": ["s1"]}),
            ("\n", {}),
        ],
        HR,
        "Body.\n",
    )
    assert resolve_write_mode(pending_replace_with_hr, "auto", None, False)[0] == "SUGGEST"
    pending_delete_with_hr = _doc(
        [("Index: x · ", {}), ("#suggest", {"suggestedDeletionIds": ["s1"]}), ("#edit", {"suggestedInsertionIds": ["s1"]}), ("\n", {})],
        HR,
        "Body.\n",
    )
    assert resolve_write_mode(pending_delete_with_hr, "auto", None, False)[0] == "SUGGEST"
    body_only = _doc("Index: x · #edit\n", HR, "The tags are #suggest and #edit.\n")
    assert resolve_write_mode(body_only, "auto", None, False)[0] == "EDIT"
    assert resolve_write_mode(_doc("Index: x · #suggest-later\n", HR), "auto", None, False)[0] == "EDIT"


def test_resolve_write_mode_without_a_rule_reads_only_the_index_or_owner_line() -> None:
    header = "Index: NN Working Docs · Status: #placeholder · #edit (Drive only) · #last-edit: 2026-12-08\n"
    rules = "A doc's header tag alone sets edit mode: #edit = direct edits; #suggest = Suggested Edits.\n"
    assert resolve_write_mode(_doc(header, "## Role\n", rules), "auto", None, False)[0] == "EDIT"
    titled = _doc("NN Naming Rules\n", "Index: x · #placeholder · #suggest\n", "Body.\n")
    assert resolve_write_mode(titled, "auto", None, False)[0] == "SUGGEST"
    pending_replace_ruleless = _doc(
        "NN Naming Rules\n",
        [
            ("Index: x · ", {}),
            ("Status: #placeholder · #suggest", {"suggestedDeletionIds": ["s1"]}),
            ("Status: #live · #suggest", {"suggestedInsertionIds": ["s1"]}),
            ("\n", {}),
        ],
        "Body.\n",
    )
    assert resolve_write_mode(pending_replace_ruleless, "auto", None, False)[0] == "SUGGEST"
    owner_first = _doc("Owner: tools-manager · Status: #placeholder · #suggest\n", "Body.\n")
    assert resolve_write_mode(owner_first, "auto", None, False)[0] == "SUGGEST"
    # A checkpoint doc with no metadata line: body notes near the top that mention #suggest must not set the mode.
    no_header = _doc("Last updated: 16:24 · Status: active\n", "0. First Actions\n", "3. DONE as Suggested Edits (both docs #suggest)\n")
    assert resolve_write_mode(no_header, "auto", None, False) == (
        "EDIT",
        "the doc's header has no #suggest tag, so #edit (the default) applies",
    )


def test_plan_orders_writes_from_the_end_so_earlier_indices_stay_valid() -> None:
    raw = _doc(HEADER_SUGGEST, "Alpha beta gamma.\n", "Delta epsilon zeta.\n")
    plan = plan_doc_changes(
        raw,
        [
            {"op": "replace", "find": "beta", "text": "BETA"},
            {"op": "comment", "find": "Delta", "text": "why?"},
            {"op": "insert_after", "find": "zeta", "text": " eta"},
        ],
    )
    assert plan.write_mode == "SUGGEST"
    assert [r["status"] for r in plan.results] == ["would_apply"] * 3
    starts = [_first_index(r) for r in plan.requests]
    assert starts == sorted(starts, reverse=True)


def test_plan_refuses_ambiguous_find_but_takes_explicit_occurrence() -> None:
    raw = _doc(HEADER_EDIT, "the cat and the dog\n")
    plan = plan_doc_changes(raw, [{"op": "replace", "find": "the", "text": "a"}])
    res = plan.results[0]
    assert res["status"] == "ambiguous" and "occurs 2 times" in res["reason"] and len(res["matches"]) == 2
    assert not plan.located
    plan = plan_doc_changes(raw, [{"op": "replace", "find": "the", "text": "a", "occurrence": 2}])
    assert plan.results[0]["status"] == "would_apply"


def test_plan_refuses_not_found_invalid_and_overlapping_changes() -> None:
    raw = _doc(HEADER_EDIT, "Alpha beta gamma.\n")
    plan = plan_doc_changes(
        raw,
        [
            {"op": "replace", "find": "omega", "text": "x"},
            {"op": "rename", "find": "Alpha", "text": "x"},
            {"op": "insert_after", "find": "Alpha", "text": ""},
            {"op": "replace", "find": "beta gamma", "text": "B G"},
            {"op": "comment", "find": "gamma", "text": "note"},
        ],
    )
    assert [r["status"] for r in plan.results] == ["not_found", "invalid", "invalid", "would_apply", "overlaps_other_change"]
    assert "change 3" in plan.results[4]["reason"]


def test_plan_refuses_a_change_touching_a_pending_suggestion() -> None:
    raw = _doc(HEADER_SUGGEST, [("Alpha ", {}), ("beta", {"suggestedInsertionIds": ["s1"]}), (" gamma.\n", {})])
    plan = plan_doc_changes(raw, [{"op": "replace", "find": "beta", "text": "B"}, {"op": "replace", "find": "gamma", "text": "G"}])
    assert [r["status"] for r in plan.results] == ["overlaps_pending_suggestion", "would_apply"]


def test_plan_stamps_last_edit_in_edit_mode_and_skips_the_stamp_when_an_edit_overlaps_it() -> None:
    raw = _doc(HEADER_EDIT, HR, "Body text.\n")
    plan = plan_doc_changes(raw, [{"op": "replace", "find": "Body", "text": "New"}])
    assert plan.last_edit is not None and plan.last_edit.action == "stamp"
    assert any(loc.indices == [] for loc in plan.located)
    plan = plan_doc_changes(raw, [{"op": "replace", "find": "2026-01-01", "text": "2026-02-02"}])
    assert plan.last_edit is not None and plan.last_edit.action == "skipped_overlap"
    plan = plan_doc_changes(_doc(HEADER_SUGGEST, "Body.\n"), [{"op": "replace", "find": "Body", "text": "B"}])
    assert plan.last_edit is None


def test_plan_puts_replies_after_the_text_writes() -> None:
    raw = _doc(HEADER_SUGGEST, "Alpha.\n")
    plan = plan_doc_changes(raw, [{"op": "reply", "comment_id": "c1", "text": "done", "resolve": True}, {"op": "replace", "find": "Alpha", "text": "A"}])
    assert "addCommentReply" in plan.requests[-1]
    assert plan.requests[-1]["addCommentReply"]["post"]["commentAction"] == "RESOLVE"


class _FakeClient:
    def __init__(self, reads: list[dict[str, Any]], conflicts: int = 0) -> None:
        self.reads = reads
        self.conflicts = conflicts
        self.writes: list[dict[str, Any]] = []

    def _resolve_doc_and_tab(self, doc: str, tab: str | None) -> tuple[str, str | None, bool]:
        return doc, tab, False

    def get_raw_doc(self, doc_id: str, include_comments: bool = False) -> dict[str, Any]:
        return self.reads.pop(0)

    def batch_update(self, doc_id: str, payload: dict[str, Any], *, map_revision_conflict: bool = False) -> WriteResult:
        assert map_revision_conflict
        self.writes.append(payload)
        if self.conflicts:
            self.conflicts -= 1
            raise RevisionConflictError("changed")
        return WriteResult(document_id=doc_id, url="u", write_mode=payload["writeControl"]["writeMode"], revision_id="rev2")


def test_apply_writes_once_pinned_and_returns_the_edited_paragraph() -> None:
    before = _doc(HEADER_SUGGEST, "Alpha beta gamma.\n")
    after = _doc(HEADER_SUGGEST, "Alpha BETA gamma.\n", revision="rev2")
    client = _FakeClient([before, after])
    out = apply_doc_changes(client, "doc1", [{"op": "replace", "find": "beta", "text": "BETA"}])  # type: ignore[arg-type]
    assert out["output_state"] == "applied" and out["changed"] is True
    assert len(client.writes) == 1 and client.writes[0]["writeControl"] == {"writeMode": "SUGGEST", "requiredRevisionId": "rev1"}
    assert out["changes"][0] == {"index": 0, "op": "replace", "status": "applied", "paragraph": "Alpha BETA gamma."}
    assert out["revision_id"] == "rev2"


def test_apply_replans_once_after_a_revision_conflict_then_gives_up() -> None:
    doc = _doc(HEADER_SUGGEST, "Alpha beta.\n")
    after = _doc(HEADER_SUGGEST, "Alpha B.\n")
    client = _FakeClient([doc, doc, after], conflicts=1)
    out = apply_doc_changes(client, "doc1", [{"op": "replace", "find": "beta", "text": "B"}])  # type: ignore[arg-type]
    assert out["output_state"] == "applied" and len(client.writes) == 2
    client = _FakeClient([doc, doc], conflicts=2)
    with pytest.raises(RevisionConflictError, match="nothing from this batch was written"):
        apply_doc_changes(client, "doc1", [{"op": "replace", "find": "beta", "text": "B"}])  # type: ignore[arg-type]


def test_apply_reports_partial_refusal_and_tells_the_caller_what_to_resend() -> None:
    before = _doc(HEADER_SUGGEST, "Alpha beta.\n")
    after = _doc(HEADER_SUGGEST, "Alpha B.\n")
    client = _FakeClient([before, after])
    out = apply_doc_changes(client, "doc1", [{"op": "replace", "find": "beta", "text": "B"}, {"op": "replace", "find": "omega", "text": "O"}])  # type: ignore[arg-type]
    assert out["output_state"] == "partly_applied"
    assert out["reasons"][0].startswith("change 1 (replace): not_found")
    assert "send only those in the next call" in out["reasons"][-1]


def test_apply_writes_nothing_when_every_change_is_refused() -> None:
    client = _FakeClient([_doc(HEADER_SUGGEST, "Alpha.\n")])
    out = apply_doc_changes(client, "doc1", [{"op": "replace", "find": "omega", "text": "O"}])  # type: ignore[arg-type]
    assert out["output_state"] == "refused" and out["changed"] is False and not client.writes
    assert out["reasons"][-1] == "Nothing was written."


def test_apply_dry_run_reads_but_never_writes() -> None:
    client = _FakeClient([_doc(HEADER_EDIT, HR, "Alpha.\n")])
    out = apply_doc_changes(client, "doc1", [{"op": "replace", "find": "Alpha", "text": "A"}], dry_run=True)  # type: ignore[arg-type]
    assert out["output_state"] == "applied" and out["dry_run"] is True and out["changed"] is True and not client.writes
    assert out["last_edit"]["action"] == "would_stamp"


def test_apply_flags_a_write_the_reread_does_not_show() -> None:
    doc = _doc(HEADER_SUGGEST, "Alpha beta.\n")
    client = _FakeClient([doc, doc])
    out = apply_doc_changes(client, "doc1", [{"op": "replace", "find": "beta", "text": "B"}])  # type: ignore[arg-type]
    assert out["output_state"] == "partly_applied" and out["changes"][0]["status"] == "unverified"
    assert "read the doc around it before retrying" in out["warnings"][0]


def test_apply_rejects_an_empty_change_list() -> None:
    with pytest.raises(ValueError, match="non-empty list"):
        apply_doc_changes(_FakeClient([]), "doc1", [])  # type: ignore[arg-type]


class _CliStub(_FakeClient):
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        pass


def test_cli_exit_codes_follow_the_output_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    from nn_gdocs import nn_gdocs__cli as cli

    before, after = _doc(HEADER_SUGGEST, "Alpha beta.\n"), _doc(HEADER_SUGGEST, "Alpha B.\n")
    changes = tmp_path / "changes.json"
    changes.write_text(json.dumps([{"op": "replace", "find": "beta", "text": "B"}]), encoding="utf-8")
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: _CliStub([before, after]))
    assert cli.run_nn_gdocs_cli(["change-list-apply", "doc1", "--changes", str(changes)]) == 0
    assert json.loads(capsys.readouterr().out)["output_state"] == "applied"

    changes.write_text(json.dumps([{"op": "replace", "find": "omega", "text": "O"}]), encoding="utf-8")
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: _CliStub([before]))
    assert cli.run_nn_gdocs_cli(["change-list-apply", "doc1", "--changes", str(changes)]) == 1
    assert json.loads(capsys.readouterr().out)["output_state"] == "refused"

    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: _CliStub([before, before], conflicts=2))
    changes.write_text(json.dumps([{"op": "replace", "find": "beta", "text": "B"}]), encoding="utf-8")
    assert cli.run_nn_gdocs_cli(["change-list-apply", "doc1", "--changes", str(changes)]) == 1
    assert json.loads(capsys.readouterr().out)["output_state"] == "conflict"

    changes.write_text("[not json", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli.run_nn_gdocs_cli(["change-list-apply", "doc1", "--changes", str(changes)])
    assert exc.value.code == 2 and "not valid JSON" in capsys.readouterr().err


class _MultiDocClient(_FakeClient):
    def __init__(self, reads: dict[str, list[dict[str, Any]]]) -> None:
        super().__init__([])
        self.by_doc = reads

    def get_raw_doc(self, doc_id: str, include_comments: bool = False) -> dict[str, Any]:
        if doc_id == "broken":
            raise RuntimeError("Google API docs.documents.get failed (HTTP 500)")
        return self.by_doc[doc_id].pop(0)


def test_change_list_spans_docs_keeps_caller_numbering_and_reports_each_doc() -> None:
    a_before, a_after = _doc(HEADER_SUGGEST, "Alpha.\n"), _doc(HEADER_SUGGEST, "A.\n")
    b_doc = _doc(HEADER_EDIT, "Beta.\n")
    client = _MultiDocClient({"a": [a_before, a_after], "b": [b_doc]})
    changes = [
        {"doc": "a", "op": "replace", "find": "Alpha", "text": "A"},
        {"doc": "b", "op": "replace", "find": "omega", "text": "O"},
        {"doc": "broken", "op": "comment", "find": "x", "text": "y"},
    ]
    out = apply_change_list(client, changes)  # type: ignore[arg-type]
    assert out["output_state"] == "error" and out["changed"] is True
    a, b, broken = out["docs"]
    assert a["output_state"] == "applied" and a["changes"][0]["index"] == 0
    assert b["output_state"] == "refused" and b["changes"][0]["index"] == 1 and b["reasons"][0].startswith("change 1 (replace): not_found")
    assert broken["output_state"] == "error" and "HTTP 500" in broken["reasons"][0]
    with pytest.raises(ValueError, match="change 0 names no doc"):
        apply_change_list(client, [{"op": "append", "text": "x"}])  # type: ignore[arg-type]


def test_several_appends_become_one_write_in_the_callers_order() -> None:
    plan = plan_doc_changes(_doc(HEADER_SUGGEST, "Alpha.\n"), [{"op": "append", "text": "one "}, {"op": "append", "text": "two"}])
    (loc,) = plan.located
    assert loc.indices == [0, 1] and loc.new_text == "one two"
    assert [r["status"] for r in plan.results] == ["would_apply", "would_apply"]


def test_plan_refuses_an_occurrence_below_one_and_predicts_an_insert_beside_a_replace() -> None:
    raw = _doc(HEADER_SUGGEST, "Alpha beta.\n")
    plan = plan_doc_changes(raw, [{"op": "replace", "find": "beta", "text": "B", "occurrence": 0}])
    assert plan.results[0]["status"] == "invalid" and "not 0" in plan.results[0]["reason"]
    after = _doc(HEADER_SUGGEST, "Alpha xB.\n")
    client = _FakeClient([raw, after])
    out = apply_doc_changes(client, "doc1", [{"op": "replace", "find": "beta", "text": "B"}, {"op": "insert_after", "find": "Alpha ", "text": "x"}])  # type: ignore[arg-type]
    assert out["output_state"] == "applied" and not out["warnings"]


def test_change_list_treats_an_id_and_its_url_as_one_doc() -> None:
    before, after = _doc(HEADER_SUGGEST, "Alpha beta.\n"), _doc(HEADER_SUGGEST, "A B.\n")
    client = _FakeClient([before, after])
    url = "https://docs.google.com/document/d/doc1/edit"
    out = apply_change_list(
        client, [{"doc": "doc1", "op": "replace", "find": "Alpha", "text": "A"}, {"doc": url, "op": "replace", "find": "beta", "text": "B"}]
    )  # type: ignore[arg-type]
    assert out["output_state"] == "applied" and len(client.writes) == 1


def test_mcp_tool_passes_the_change_list_through(monkeypatch: pytest.MonkeyPatch) -> None:
    from nn_gdocs import nn_gdocs_mcp_server as mcp_server

    before, after = _doc(HEADER_SUGGEST, "Alpha.\n"), _doc(HEADER_SUGGEST, "A.\n")
    monkeypatch.setattr(mcp_server, "_client", lambda: _CliStub([before, after]))
    out = mcp_server.gdocs_change_list_apply(changes=[{"op": "replace", "find": "Alpha", "text": "A"}], doc_id_or_url="doc1")
    assert out["output_state"] == "applied" and out["changes"][0]["paragraph"] == "A."


def test_apply_names_the_reply_thread_ids_when_the_write_comes_back_not_found() -> None:
    from nn_gdocs.nn_gdocs_errors import ApiNotFoundError

    class _NotFoundClient(_FakeClient):
        def batch_update(self, doc_id: str, payload: dict[str, Any], *, map_revision_conflict: bool = False) -> WriteResult:
            raise ApiNotFoundError("HTTP 404")

    client = _NotFoundClient([_doc(HEADER_SUGGEST, "Alpha.\n")])
    with pytest.raises(ApiNotFoundError, match="replies to doco.bad.*nothing from this batch was written"):
        apply_doc_changes(client, "doc1", [{"op": "reply", "comment_id": "doco.bad", "text": "x"}])  # type: ignore[arg-type]
    client = _NotFoundClient([_doc(HEADER_SUGGEST, "Alpha.\n")])
    with pytest.raises(ApiNotFoundError, match="^HTTP 404$"):
        apply_doc_changes(client, "doc1", [{"op": "replace", "find": "Alpha", "text": "A"}])  # type: ignore[arg-type]


def _table_doc(table: tuple[list[str], ...] = (["Tool", "Status"], ["alpha", "live"])) -> dict[str, Any]:
    """Header, then a table (default 2x2: | Tool | Status | / | alpha | live |), then a paragraph."""
    doc = _doc(HEADER_EDIT, HR)
    idx = doc["body"]["content"][-1]["endIndex"]
    rows, start = [], idx + 1
    for texts in table:
        cells, pos = [], start + 1
        for t in texts:
            n = len(t) + 1
            para = {
                "startIndex": pos + 1,
                "endIndex": pos + 1 + n,
                "paragraph": {"elements": [{"startIndex": pos + 1, "endIndex": pos + 1 + n, "textRun": {"content": t + "\n"}}]},
            }
            cells.append({"startIndex": pos, "endIndex": pos + 1 + n, "content": [para]})
            pos += 1 + n
        rows.append({"startIndex": start, "endIndex": pos, "tableCells": cells})
        start = pos
    doc["body"]["content"].append({"startIndex": idx, "endIndex": start + 1, "table": {"rows": len(rows), "columns": len(table[0]), "tableRows": rows}})
    doc["body"]["content"].append(
        {
            "startIndex": start + 1,
            "endIndex": start + 8,
            "paragraph": {"elements": [{"startIndex": start + 1, "endIndex": start + 8, "textRun": {"content": "After.\n"}}]},
        }
    )
    return doc


def test_table_row_insert_adds_a_filled_row_below_the_anchor_row() -> None:
    raw = _table_doc()
    row = raw["body"]["content"][2]["table"]["tableRows"][1]
    plan = plan_doc_changes(raw, [{"op": "table_row_insert", "find": "alpha", "cells": ["beta", "[needed](https://x.y)"]}], mode="suggest")
    assert plan.results[0]["status"] == "would_apply"
    first, *inserts = plan.requests
    assert first["insertTableRow"]["tableCellLocation"]["rowIndex"] == 1 and first["insertTableRow"]["insertBelow"] is True
    texts = [(r["insertText"]["location"]["index"], r["insertText"]["text"]) for r in inserts if "insertText" in r]
    assert texts == [(row["endIndex"] + 4, "needed"), (row["endIndex"] + 2, "beta")]
    assert any("updateTextStyle" in r for r in inserts)
    text, _ = __import__("nn_gdocs.change_list_apply", fromlist=["_predict_text"])._predict_text(plan)
    assert "alpha\nlive\nbeta\nneeded\nAfter." in text


def test_table_row_insert_refuses_a_wrong_cell_count_or_an_anchor_outside_a_table() -> None:
    raw = _table_doc()
    plan = plan_doc_changes(
        raw,
        [
            {"op": "table_row_insert", "find": "alpha", "cells": ["only one"]},
            {"op": "table_row_insert", "find": "After", "cells": ["a", "b"]},
            {"op": "table_row_insert", "find": "alpha", "cells": []},
        ],
    )
    assert [r["status"] for r in plan.results] == ["invalid", "invalid", "invalid"]
    assert "2 columns" in plan.results[0]["reason"] and "not inside a table row" in plan.results[1]["reason"]


def test_cli_exits_2_when_a_doc_errors_and_1_when_partly_applied(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    from nn_gdocs import nn_gdocs__cli as cli

    class _MultiCli(_MultiDocClient):
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> None:
            pass

    changes = tmp_path / "changes.json"
    changes.write_text(
        json.dumps([{"doc": "a", "op": "replace", "find": "Alpha", "text": "A"}, {"doc": "broken", "op": "append", "text": "x"}]), encoding="utf-8"
    )
    a = [_doc(HEADER_SUGGEST, "Alpha.\n"), _doc(HEADER_SUGGEST, "A.\n")]
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: _MultiCli({"a": a}))
    assert cli.run_nn_gdocs_cli(["change-list-apply", "--changes", str(changes)]) == 2
    assert json.loads(capsys.readouterr().out)["output_state"] == "error"

    changes.write_text(json.dumps([{"op": "replace", "find": "Alpha", "text": "A"}, {"op": "replace", "find": "omega", "text": "O"}]), encoding="utf-8")
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: _CliStub([_doc(HEADER_SUGGEST, "Alpha.\n"), _doc(HEADER_SUGGEST, "A.\n")]))
    assert cli.run_nn_gdocs_cli(["change-list-apply", "doc1", "--changes", str(changes)]) == 1
    assert json.loads(capsys.readouterr().out)["output_state"] == "partly_applied"


def test_an_append_with_a_link_is_written_before_an_insert_after_at_the_same_index() -> None:
    raw = _doc(HEADER_SUGGEST, "Alpha.\n")
    plan = plan_doc_changes(raw, [{"op": "insert_after", "find": "Alpha.", "text": " B"}, {"op": "append", "text": " [C](https://c.d)"}])
    inserts = [r["insertText"]["text"] for r in plan.requests if "insertText" in r]
    assert inserts == [" C", " B"]
    text, _ = __import__("nn_gdocs.change_list_apply", fromlist=["_predict_text"])._predict_text(plan)
    assert text.endswith("Alpha. B C\n")


def test_plan_refuses_an_occurrence_past_the_last_match() -> None:
    plan = plan_doc_changes(_doc(HEADER_SUGGEST, "a b a\n"), [{"op": "replace", "find": "a", "text": "x", "occurrence": 3}])
    assert plan.results[0]["status"] == "not_found" and "occurrence 3 does not exist" in plan.results[0]["reason"]


def test_change_list_reports_a_doc_that_keeps_conflicting_and_still_runs_the_others() -> None:
    class _ConflictOnB(_MultiDocClient):
        def batch_update(self, doc_id: str, payload: dict[str, Any], *, map_revision_conflict: bool = False) -> WriteResult:
            if doc_id == "b":
                raise RevisionConflictError("changed")
            return super().batch_update(doc_id, payload, map_revision_conflict=map_revision_conflict)

    b = _doc(HEADER_SUGGEST, "Beta.\n")
    client = _ConflictOnB({"a": [_doc(HEADER_SUGGEST, "Alpha.\n"), _doc(HEADER_SUGGEST, "A.\n")], "b": [b, b]})
    out = apply_change_list(client, [{"doc": "a", "op": "replace", "find": "Alpha", "text": "A"}, {"doc": "b", "op": "replace", "find": "Beta", "text": "B"}])  # type: ignore[arg-type]
    assert out["output_state"] == "partly_applied"
    assert [d["output_state"] for d in out["docs"]] == ["applied", "conflict"]
    assert "twice in a row" in out["docs"][1]["reasons"][0]


def test_a_delete_still_verifies_when_another_writer_changed_the_doc_elsewhere() -> None:
    before = _doc(HEADER_SUGGEST, "Alpha beta gamma.\n", "Far away text.\n")
    after = _doc(HEADER_SUGGEST, "Alpha gamma.\n", "Far away TEXT edited by someone else.\n")
    client = _FakeClient([before, after])
    out = apply_doc_changes(client, "doc1", [{"op": "replace", "find": "beta ", "text": ""}])  # type: ignore[arg-type]
    assert out["changes"][0]["status"] == "applied" and out["output_state"] == "applied"
    assert "another writer may have edited" in out["warnings"][0]


def test_table_cell_set_claims_a_cell_only_while_it_still_reads_expect() -> None:
    raw = _table_doc()  # | Tool | Status | / | alpha | live |
    ok = plan_doc_changes(raw, [{"op": "table_cell_set", "row_key": "alpha", "column": "status", "expect": "live", "text": "retired"}])
    assert ok.results[0]["status"] == "would_apply"
    text, _ = __import__("nn_gdocs.change_list_apply", fromlist=["_predict_text"])._predict_text(ok)
    assert "alpha\nretired\nAfter." in text
    lost = plan_doc_changes(raw, [{"op": "table_cell_set", "row_key": "alpha", "column": "Status", "expect": "unclaimed", "text": "me"}])
    assert lost.results[0]["status"] == "expect_mismatch" and lost.results[0]["current"] == "live" and not lost.requests


def test_table_cell_set_refuses_an_unknown_row_or_column_or_a_bad_request() -> None:
    raw = _table_doc()
    plan = plan_doc_changes(
        raw,
        [
            {"op": "table_cell_set", "row_key": "omega", "column": "Status", "text": "x"},
            {"op": "table_cell_set", "row_key": "alpha", "column": "Owner", "text": "x"},
            {"op": "table_cell_set", "row_key": "", "column": "Status", "text": "x"},
            {"op": "table_cell_set", "row_key": "Tool", "column": "Status", "text": "x"},
        ],
    )
    assert [r["status"] for r in plan.results] == ["not_found", "not_found", "invalid", "not_found"]
    assert "headers: ['Tool', 'Status']" in plan.results[1]["reason"]


def test_table_cell_set_refuses_a_row_key_found_in_two_rows() -> None:
    raw = _table_doc()
    rows = raw["body"]["content"][2]["table"]["tableRows"]
    rows.append(rows[1])  # the same "alpha" row twice
    plan = plan_doc_changes(raw, [{"op": "table_cell_set", "row_key": "alpha", "column": "Status", "text": "x"}])
    assert plan.results[0]["status"] == "ambiguous"


def _cell(raw: dict[str, Any], row: int, col: int) -> dict[str, Any]:
    return raw["body"]["content"][2]["table"]["tableRows"][row]["tableCells"][col]["content"][0]


def test_table_cell_set_writes_exactly_the_cell_text_and_keeps_its_newline() -> None:
    raw = _table_doc()
    para = _cell(raw, 1, 1)  # "live\n"
    plan = plan_doc_changes(raw, [{"op": "table_cell_set", "row_key": "alpha", "column": "Status", "expect": "live", "text": "gone"}])
    (cell_write,) = [loc.requests for loc in plan.located if loc.indices == [0]]
    assert cell_write == [
        {"insertText": {"location": {"index": para["endIndex"] - 1}, "text": "gone"}},
        {"deleteContentRange": {"range": {"startIndex": para["startIndex"], "endIndex": para["endIndex"] - 1}}},
    ]
    delete = plan_doc_changes(raw, [{"op": "table_cell_set", "row_key": "alpha", "column": "Status", "text": ""}])
    (delete_write,) = [loc.requests for loc in delete.located if loc.indices == [0]]
    assert delete_write == [{"deleteContentRange": {"range": {"startIndex": para["startIndex"], "endIndex": para["endIndex"] - 1}}}]


def test_table_cell_set_fills_an_empty_cell_matched_by_an_empty_expect() -> None:
    raw = _table_doc((["Task", "Owner"], ["task-a", ""]))
    para = _cell(raw, 1, 1)  # "\n" only
    plan = plan_doc_changes(raw, [{"op": "table_cell_set", "row_key": "task-a", "column": "Owner", "expect": "", "text": "me"}])
    assert plan.results[0]["status"] == "would_apply"
    (cell_write,) = [loc.requests for loc in plan.located if loc.indices == [0]]
    assert cell_write == [{"insertText": {"location": {"index": para["startIndex"]}, "text": "me"}}]
    text, _ = __import__("nn_gdocs.change_list_apply", fromlist=["_predict_text"])._predict_text(plan)
    assert "task-a\nme\nAfter." in text
    bad = plan_doc_changes(raw, [{"op": "table_cell_set", "row_key": "task-a", "column": "Owner", "expect": 3, "text": "me"}])
    assert bad.results[0]["status"] == "expect_mismatch"


def test_several_rows_below_the_same_row_land_in_the_callers_order() -> None:
    raw = _table_doc()
    changes = [{"op": "table_row_insert", "find": "alpha", "cells": [name, "new"]} for name in ("one", "two", "three")]
    plan = plan_doc_changes(raw, changes)
    assert [r["status"] for r in plan.results] == ["would_apply"] * 3
    first_cells = [r["insertText"]["text"] for r in plan.requests if "insertText" in r and r["insertText"]["text"] in ("one", "two", "three")]
    assert first_cells == ["three", "two", "one"]  # each new row goes directly below alpha, so the last is written first
    text, _ = __import__("nn_gdocs.change_list_apply", fromlist=["_predict_text"])._predict_text(plan)
    assert "alpha\nlive\none\nnew\ntwo\nnew\nthree\nnew\nAfter." in text


def _bulleted(raw: dict[str, Any], *paragraph_numbers: int) -> dict[str, Any]:
    for n in paragraph_numbers:
        raw["body"]["content"][n]["paragraph"]["bullet"] = {"listId": "kix.l1"}
    return raw


def test_plan_matches_a_read_list_item_and_keeps_it_a_bullet() -> None:
    raw = _bulleted(_doc(HEADER_EDIT, "Intro\n", "foo item\n", "Tail\n"), 2)
    plan = plan_doc_changes(raw, [{"op": "replace", "find": "- foo item", "text": "- bar item"}])
    assert [r["status"] for r in plan.results] == ["would_apply"]
    inserted = next(r["insertText"] for r in plan.requests if "insertText" in r and r["insertText"]["text"] == "bar item")
    bullets = [r["createParagraphBullets"]["range"] for r in plan.requests if "createParagraphBullets" in r]
    assert bullets and bullets[0]["startIndex"] == inserted["location"]["index"]


def test_plan_append_after_a_list_item_does_not_leave_the_new_paragraphs_bulleted() -> None:
    raw = _bulleted(_doc(HEADER_EDIT, "Intro\n", "last item\n"), 2)
    plan = plan_doc_changes(raw, [{"op": "append", "text": "\n[header] next entry"}])
    assert [r["status"] for r in plan.results] == ["would_apply"]
    assert any("deleteParagraphBullets" in r for r in plan.requests)
    assert not any("createParagraphBullets" in r for r in plan.requests)


def test_table_cell_set_keeps_a_leading_dash_literal() -> None:
    raw = _table_doc()  # | Tool | Status | / | alpha | live |
    plan = plan_doc_changes(raw, [{"op": "table_cell_set", "row_key": "alpha", "column": "Status", "expect": "live", "text": "- x"}])
    assert plan.results[0]["status"] == "would_apply"
    assert any(r.get("insertText", {}).get("text") == "- x" for r in plan.requests)
    assert not any("createParagraphBullets" in r for r in plan.requests)
