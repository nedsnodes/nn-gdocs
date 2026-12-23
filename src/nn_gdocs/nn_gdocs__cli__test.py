"""Tests for NN How to Write a Tool §3 conformance across nn-gdocs CLI and MCP."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Self

import pytest

from nn_gdocs import nn_gdocs__cli as cli
from nn_gdocs import nn_gdocs_mcp_server as mcp_server
from nn_gdocs.google_docs_client import GoogleDocsClient, WriteResult
from nn_gdocs.nn_gdocs_errors import (
    ApiNotFoundError,
    ExportTargetExistsError,
    RenameRefusedError,
    RevisionConflictError,
    SoleEditorRefusedError,
    SuggestionAcceptRefusedError,
    TargetNotFoundError,
)


class _StubClient:
    def __init__(self, account: str | None = None, *, raise_exc: Exception | None = None) -> None:
        self.account = account or "agy"
        self.raise_exc = raise_exc
        self.append_calls: list[str] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        pass

    def _maybe_raise(self) -> None:
        if self.raise_exc is not None:
            raise self.raise_exc

    def whoami(self) -> dict[str, Any]:
        self._maybe_raise()
        return {"output_state": "ok", "account": self.account, "email": "agent@example.com", "name": "Agent"}

    def list_folder(self, _folder: str) -> list[dict[str, Any]]:
        self._maybe_raise()
        return [
            {
                "id": "DOC_1",
                "name": "Doc One",
                "mimeType": "application/vnd.google-apps.document",
                "modifiedTime": "2026-12-08T00:00:00Z",
                "webViewLink": "https://example.com/doc1",
            }
        ]

    def resolve_doc_title(self, doc: str, folder: str | None) -> tuple[str, str | None]:
        self.resolved = (doc, folder)
        return ("DOC_TITLED", doc) if " " in doc else (doc, None)

    def read_doc(self, _doc: str, *, tab_id: str | None = None) -> dict[str, Any]:
        self.read_docs = [*getattr(self, "read_docs", []), _doc]
        self._maybe_raise()
        return {
            "output_state": "ok",
            "document_id": "DOC_1",
            "title": "Doc One",
            "text": "Hello",
            "comments": [],
            "suggestions": [],
            "suggestion_threads": [],
            "links": [],
        }

    def export_markdown(self, _doc: str, **_kw: Any) -> dict[str, Any]:
        self._maybe_raise()
        return {"output_state": "ok", "document_id": "DOC_1", "markdown": "# Hello", "bytes": 7}

    def create_doc(self, title: str, **_kw: Any) -> dict[str, Any]:
        self._maybe_raise()
        return {"output_state": "ok", "changed": True, "document_id": "DOC_NEW", "title": title}

    def _write(self, mode: str = "EDIT") -> WriteResult:
        self._maybe_raise()
        return WriteResult(document_id="DOC_1", url="https://example.com/doc1", write_mode=mode, revision_id="r2")

    def replace_text(self, _doc: str, **kw: Any) -> WriteResult:
        return self._write(kw.get("write_mode", "EDIT"))

    def insert_after(self, _doc: str, **kw: Any) -> WriteResult:
        return self._write(kw.get("write_mode", "EDIT"))

    def append_text(self, _doc: str, **kw: Any) -> WriteResult:
        self._maybe_raise()
        self.append_calls.append(kw["text"])
        return self._write(kw.get("write_mode", "EDIT"))

    def replace_all(self, _doc: str, **_kw: Any) -> WriteResult:
        return self._write("EDIT")

    def link_text(self, _doc: str, **_kw: Any) -> WriteResult:
        return self._write("EDIT")

    def format_tables(self, _doc: str, **kw: Any) -> dict[str, Any]:
        self._maybe_raise()
        return {"output_state": "ok", "dry_run": kw.get("dry_run", False), "changed": False, "tables": []}

    def comment(self, _doc: str, **_kw: Any) -> WriteResult:
        return self._write("COMMENT")

    def reply(self, _doc: str, **_kw: Any) -> WriteResult:
        return self._write("COMMENT")

    def reject_suggestion(self, _doc: str, **_kw: Any) -> WriteResult:
        return self._write("EDIT")

    def accept_suggestions(self, _doc: str, **kw: Any) -> WriteResult:
        if "suggest.human" in kw["suggestion_ids"]:
            raise SuggestionAcceptRefusedError("Refusing: suggest.human was made by Human Reviewer, not an agent account.")
        assert kw["is_agent"]({"displayName": "anyone"}) is False
        return self._write("EDIT")

    def delete_suggestion(self, _doc: str, **_kw: Any) -> WriteResult:
        return self._write("EDIT")


@pytest.mark.parametrize(
    "argv",
    [
        ["auth", "list"],
        ["-a", "agy", "auth", "whoami"],
        ["-a", "agy", "list-folder", "FOLDER_1"],
        ["-a", "agy", "read", "DOC_1"],
        ["-a", "agy", "export", "DOC_1"],
        ["-a", "agy", "create", "--title", "New Doc", "--folder", "FOLDER_1"],
        ["-a", "agy", "suggest-replace", "DOC_1", "--find", "a", "--replace", "b"],
        ["-a", "agy", "edit-replace", "DOC_1", "--find", "a", "--replace", "b"],
        ["-a", "agy", "suggest-insert", "DOC_1", "--after", "a", "--text", "b"],
        ["-a", "agy", "edit-insert", "DOC_1", "--after", "a", "--text", "b"],
        ["-a", "agy", "edit-append", "DOC_1", "--text", "b"],
        ["-a", "agy", "edit-replace-all", "DOC_1", "--text", "body", "--expected-revision-id", "rev-1"],
        ["-a", "agy", "edit-link", "DOC_1", "--text", "Doc", "--url", "https://example.com"],
        ["-a", "agy", "format-tables", "DOC_1", "--dry-run"],
        ["-a", "agy", "comment", "DOC_1", "--quote", "a", "--text", "note"],
        ["-a", "agy", "reply", "DOC_1", "--comment-id", "c1", "--text", "ok"],
        ["-a", "agy", "accept-suggestion", "DOC_1", "--suggestion-id", "suggest.1", "--suggestion-id", "suggest.2"],
        ["-a", "agy", "reject-suggestion", "DOC_1", "--suggestion-id", "suggest.1"],
        ["-a", "agy", "delete-suggestion", "DOC_1", "--suggestion-id", "suggest.1"],
        ["-a", "agy", "entry-post", "DOC_1", "--to", "nn-leader", "hello"],
        ["-a", "agy", "entry-post", "DOC_1", "--to", "nn-leader", "--dry-run", "hello"],
    ],
)
def test_every_non_streaming_subcommand_outputs_json_object_with_output_state_ok(
    argv: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("NN_GDOCS_CONFIG_DIR", str(tmp_path / "cfg"))
    stub = _StubClient(account="agy")
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: stub)

    rc = cli.run_nn_gdocs_cli(argv)
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert isinstance(payload, dict)
    assert payload["output_state"] == "ok"
    if argv[-2:] == ["--dry-run", "hello"]:
        assert payload["dry_run"] is True
        assert payload["changed"] is True
        assert stub.append_calls == []


def test_list_folder_cli_and_mcp_return_dict_with_output_state_and_files(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    stub = _StubClient(account="agy")
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: stub)
    monkeypatch.setattr(mcp_server, "_client", lambda: stub)

    assert cli.run_nn_gdocs_cli(["-a", "agy", "list-folder", "FOLDER_1"]) == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["output_state"] == "ok"
    assert cli_payload["folder_id"] == "FOLDER_1"
    assert cli_payload["files"][0]["id"] == "DOC_1"

    mcp_trimmed = mcp_server.gdocs_list_folder("FOLDER_1")
    assert mcp_trimmed["output_state"] == "ok"
    assert mcp_trimmed["folder_id"] == "FOLDER_1"
    assert mcp_trimmed["files"] == [{"id": "DOC_1", "name": "Doc One", "modifiedTime": "2026-12-08T00:00:00Z"}]

    mcp_full = mcp_server.gdocs_list_folder("FOLDER_1", include_links=True)
    assert mcp_full["output_state"] == "ok"
    assert mcp_full["files"][0]["webViewLink"] == "https://example.com/doc1"

    mcp_dry = mcp_server.gdocs_entry_post("DOC_1", to="nn-leader", text="preview", dry_run=True)
    assert mcp_dry["output_state"] == "ok"
    assert mcp_dry["dry_run"] is True
    assert stub.append_calls == []


@pytest.mark.parametrize(
    ("exc", "expected_rc", "expected_state"),
    [
        (TargetNotFoundError("Text 'missing' not found"), 1, "not_found"),
        (ApiNotFoundError("HTTP 404 NOT_FOUND"), 1, "not_found"),
        (RevisionConflictError("Revision mismatch on DOC_1"), 1, "conflict"),
        (SoleEditorRefusedError("Edited by another account"), 1, "refused"),
        (ExportTargetExistsError("Export target exists"), 1, "refused"),
        (FileExistsError("Cannot mkdir parent: file exists"), 2, "error"),
        (RuntimeError("HTTP 503 UNAVAILABLE"), 2, "error"),
        (KeyError("unexpected internal bug"), 2, "error"),
    ],
)
def test_cli_exit_code_mapping_and_top_level_catch(
    exc: Exception,
    expected_rc: int,
    expected_state: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: _StubClient(account="agy", raise_exc=exc))
    rc = cli.run_nn_gdocs_cli(["-a", "agy", "read", "DOC_1"])
    assert rc == expected_rc
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["output_state"] == expected_state
    assert payload["reasons"]
    assert captured.err.startswith("nn-gdocs: ")
    assert "Traceback" not in captured.err


def test_help_prints_stdout_exit_0_and_usage_error_prints_empty_stdout_exit_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_help:
        cli.run_nn_gdocs_cli(["--help"])
    assert exc_help.value.code == 0
    help_out = capsys.readouterr()
    assert "Exit 0" in " ".join(help_out.out.split())
    assert help_out.err == ""

    with pytest.raises(SystemExit) as exc_usage:
        cli.run_nn_gdocs_cli(["read"])
    assert exc_usage.value.code == 2
    usage_out = capsys.readouterr()
    assert usage_out.out == ""
    assert "usage:" in usage_out.err


def test_auth_status_config_error_exits_2_with_error_state(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def broken_cfg() -> Path:
        raise OSError("unreadable config dir")

    monkeypatch.setattr(cli, "config_dir", broken_cfg)
    rc = cli.run_nn_gdocs_cli(["auth", "status"])
    assert rc == 2
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["output_state"] == "error"
    assert payload["ok"] is False
    assert captured.err.startswith("nn-gdocs: ")


@pytest.mark.parametrize(
    "module",
    ["nn_gdocs.check_table_widths", "nn_gdocs.coordination_doc_entry_post", "nn_gdocs.coordination_doc_entries_watch"],
)
def test_inner_modules_refuse_direct_execution_with_exit_2(module: str) -> None:
    done = subprocess.run(
        [sys.executable, "-m", module],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 2
    assert done.stdout == ""
    assert done.stderr.startswith("nn-gdocs: Run the CLI instead:")


def test_real_client_http_404_maps_to_api_not_found_exit_1_with_account_hint(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import httpx

    class _DummyCreds:
        valid = True
        token = "fake-token"

    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda _acct, **_kw: _DummyCreds())

    def make_404_client(account: str | None = None) -> GoogleDocsClient:
        transport = httpx.MockTransport(lambda _req: httpx.Response(404, json={"error": {"status": "NOT_FOUND", "message": "not found"}}))
        return GoogleDocsClient(account=account or "agy", http_client=httpx.Client(transport=transport))

    # 1. Direct client checks on both _request (read_doc) and _request_text (export_markdown).
    with make_404_client("agy") as client:
        with pytest.raises(ApiNotFoundError, match=r"wrong -a / --account"):
            client.read_doc("DOC_MISSING")
        with pytest.raises(ApiNotFoundError, match=r"wrong -a / --account"):
            client.export_markdown("DOC_MISSING")

    # 2. Through CLI: exit 1, output_state="not_found", wrong -a hint in reasons + stderr.
    monkeypatch.setattr(cli, "GoogleDocsClient", make_404_client)
    rc_read = cli.run_nn_gdocs_cli(["-a", "agy", "read", "DOC_MISSING"])
    assert rc_read == 1
    cap_read = capsys.readouterr()
    out_read = json.loads(cap_read.out)
    assert out_read["output_state"] == "not_found"
    assert "wrong -a / --account" in out_read["reasons"][0]
    assert cap_read.err.startswith("nn-gdocs: ")

    rc_exp = cli.run_nn_gdocs_cli(["-a", "agy", "export", "DOC_MISSING"])
    assert rc_exp == 1
    out_exp = json.loads(capsys.readouterr().out)
    assert out_exp["output_state"] == "not_found"
    assert "wrong -a / --account" in out_exp["reasons"][0]

    rc_exp_drive = cli.run_nn_gdocs_cli(["-a", "agy", "export", "--drive-export", "DOC_MISSING"])
    assert rc_exp_drive == 1
    out_exp_drive = json.loads(capsys.readouterr().out)
    assert out_exp_drive["output_state"] == "not_found"
    assert "wrong -a / --account" in out_exp_drive["reasons"][0]


def test_export_parent_path_is_existing_file_exits_2_not_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import httpx

    class _DummyCreds:
        valid = True
        token = "fake-token"

    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda _acct, **_kw: _DummyCreds())

    def make_export_client(account: str | None = None) -> GoogleDocsClient:
        doc_json = {
            "documentId": "DOC_1",
            "title": "Title",
            "tabs": [
                {"tabProperties": {"tabId": "t.0"}, "documentTab": {"body": {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Title\n"}}]}}]}}}
            ],
        }
        transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=doc_json))
        return GoogleDocsClient(account=account or "agy", http_client=httpx.Client(transport=transport))

    monkeypatch.setattr(cli, "GoogleDocsClient", make_export_client)
    blocker = tmp_path / "a"
    blocker.write_text("i am a file, not a dir", encoding="utf-8")
    rc = cli.run_nn_gdocs_cli(["-a", "agy", "export", "DOC_1", "-o", str(blocker / "b.md")])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["output_state"] == "error"


def _untagged(write_mode: str) -> str:
    """Resolve the client's AUTO mode as a doc with no #suggest tag would."""
    return "EDIT" if write_mode == "AUTO" else write_mode


def test_cli_direct_edit_dry_run_flags_and_last_edit_output(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from nn_gdocs.google_docs_client import LastEditStamp

    recorded: list[tuple[str, dict[str, Any]]] = []

    class _DryRunStub(_StubClient):
        def _stamp_result(self, name: str, kw: dict[str, Any], *, write_mode: str) -> WriteResult:
            recorded.append((name, kw))
            dry = bool(kw.get("dry_run", False))
            stamp = (
                LastEditStamp(
                    action="would_stamp" if dry else "stamp",
                    previous="2026-12-04",
                    date="2026-12-08",
                    stamped=not dry,
                )
                if write_mode == "EDIT"
                else None
            )
            return WriteResult(
                document_id="DOC_1",
                url="https://docs.google.com/document/d/DOC_1/edit",
                write_mode=write_mode,
                dry_run=dry,
                last_edit=stamp,
            )

        def replace_text(self, _doc: str, **kw: Any) -> WriteResult:
            return self._stamp_result("replace_text", kw, write_mode=_untagged(kw.get("write_mode", "EDIT")))

        def insert_after(self, _doc: str, **kw: Any) -> WriteResult:
            return self._stamp_result("insert_after", kw, write_mode=_untagged(kw.get("write_mode", "EDIT")))

        def append_text(self, _doc: str, **kw: Any) -> WriteResult:
            return self._stamp_result("append_text", kw, write_mode=_untagged(kw.get("write_mode", "EDIT")))

        def replace_all(self, _doc: str, **kw: Any) -> WriteResult:
            return self._stamp_result("replace_all", kw, write_mode="EDIT")

        def link_text(self, _doc: str, **kw: Any) -> WriteResult:
            return self._stamp_result("link_text", kw, write_mode="EDIT")

    monkeypatch.setattr(cli, "GoogleDocsClient", _DryRunStub)

    for argv, expect_stamp in [
        (["-a", "agy", "edit-replace", "DOC_1", "--find", "a", "--replace", "b", "--dry-run"], True),
        (["-a", "agy", "edit-insert", "DOC_1", "--after", "a", "--text", "b", "--dry-run"], True),
        (["-a", "agy", "edit-append", "DOC_1", "--text", "b", "--dry-run"], True),
        (["-a", "agy", "edit-replace-all", "DOC_1", "--text", "body", "--expected-revision-id", "rev-1", "--dry-run"], True),
        (["-a", "agy", "edit-link", "DOC_1", "--text", "a", "--url", "https://example.com", "--dry-run"], True),
        (["-a", "agy", "suggest-replace", "DOC_1", "--find", "a", "--replace", "b", "--dry-run"], False),
        (["-a", "agy", "edit-append", "DOC_1", "--text", "b", "--suggest", "--dry-run"], False),
    ]:
        rc = cli.run_nn_gdocs_cli(argv)
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["output_state"] == "ok"
        assert out["dry_run"] is True
        if expect_stamp:
            assert out["last_edit"] == {
                "action": "would_stamp",
                "previous": "2026-12-04",
                "date": "2026-12-08",
                "stamped": False,
            }
        else:
            assert out["last_edit"] is None
    assert all(kw.get("dry_run") is True for _, kw in recorded)


def test_cli_edit_commands_follow_the_tag_unless_mode_edit(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    sent: list[tuple[str, str]] = []

    class _ModeStub(_StubClient):
        def _record(self, name: str, kw: dict[str, Any]) -> WriteResult:
            sent.append((name, kw["write_mode"]))
            return WriteResult(document_id="DOC_1", url="https://docs.google.com/document/d/DOC_1/edit", write_mode="EDIT")

        def replace_text(self, _doc: str, **kw: Any) -> WriteResult:
            return self._record("replace_text", kw)

        def insert_after(self, _doc: str, **kw: Any) -> WriteResult:
            return self._record("insert_after", kw)

        def append_text(self, _doc: str, **kw: Any) -> WriteResult:
            return self._record("append_text", kw)

    monkeypatch.setattr(cli, "GoogleDocsClient", _ModeStub)
    for argv in (
        ["edit-replace", "D", "--find", "a", "--replace", "b"],
        ["edit-insert", "D", "--after", "a", "--text", "b"],
        ["edit-append", "D", "--text", "b"],
        ["edit-replace", "D", "--find", "a", "--replace", "b", "--mode", "edit"],
        ["edit-insert", "D", "--after", "a", "--text", "b", "--mode", "edit"],
        ["edit-append", "D", "--text", "b", "--mode", "edit"],
        ["suggest-replace", "D", "--find", "a", "--replace", "b"],
    ):
        assert cli.run_nn_gdocs_cli(["-a", "agy", *argv]) == 0
        capsys.readouterr()
    assert sent == [
        ("replace_text", "AUTO"),
        ("insert_after", "AUTO"),
        ("append_text", "AUTO"),
        ("replace_text", "EDIT"),
        ("insert_after", "EDIT"),
        ("append_text", "EDIT"),
        ("replace_text", "SUGGEST"),
    ]


def test_mcp_direct_edit_and_suggest_pass_dry_run_and_last_edit(monkeypatch: pytest.MonkeyPatch) -> None:
    from nn_gdocs import nn_gdocs_mcp_server as mcp_mod
    from nn_gdocs.google_docs_client import LastEditStamp

    class _McpStub(_StubClient):
        def replace_text(self, _doc: str, **kw: Any) -> WriteResult:
            sent_modes.append(kw["write_mode"])
            mode = _untagged(kw.get("write_mode", "EDIT"))
            dry = bool(kw.get("dry_run", False))
            return WriteResult(
                document_id="DOC_1",
                url="https://docs.google.com/document/d/DOC_1/edit",
                write_mode=mode,
                dry_run=dry,
                last_edit=(
                    LastEditStamp(action="would_stamp" if dry else "stamp", previous="2026-12-04", date="2026-12-08", stamped=not dry)
                    if mode == "EDIT"
                    else None
                ),
            )

    sent_modes: list[str] = []
    monkeypatch.setattr(mcp_mod, "_client", lambda: _McpStub())
    out_edit = mcp_mod.gdocs_edit_replace("DOC_1", find="a", replace="b", dry_run=True)
    assert out_edit["dry_run"] is True
    assert out_edit["last_edit"]["action"] == "would_stamp"

    out_suggest = mcp_mod.gdocs_suggest_replace("DOC_1", find="a", replace="b", dry_run=True)
    assert out_suggest["dry_run"] is True
    assert out_suggest["last_edit"] is None
    mcp_mod.gdocs_edit_replace("DOC_1", find="a", replace="b", mode="edit", dry_run=True)
    assert sent_modes == ["AUTO", "SUGGEST", "EDIT"]


def test_export_incompatible_flags_refused_in_cli_and_mcp(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import httpx

    from nn_gdocs import nn_gdocs_mcp_server as mcp_mod

    class _DummyCreds:
        valid = True
        token = "fake-token"

    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda _acct, **_kw: _DummyCreds())
    monkeypatch.setattr("nn_gdocs.google_docs_client.resolve_account", lambda _acct: "agy")

    def make_fail_if_called_client(account: str | None = None) -> GoogleDocsClient:
        def fail_handler(req: httpx.Request) -> httpx.Response:
            raise AssertionError(f"Should refuse before hitting network: {req.method} {req.url}")

        return GoogleDocsClient(account=account or "agy", http_client=httpx.Client(transport=httpx.MockTransport(fail_handler)))

    monkeypatch.setattr(cli, "GoogleDocsClient", make_fail_if_called_client)
    monkeypatch.setattr(mcp_mod, "_client", lambda: make_fail_if_called_client("agy"))

    # CLI: all 4 incompatible combinations exit 2 with output_state="error"
    for argv in [
        ["-a", "agy", "export", "DOC_1", "--drive-export", "--tab", "t.0"],
        ["-a", "agy", "export", "https://docs.google.com/document/d/DOC_1/edit?tab=t.0", "--drive-export"],
        ["-a", "agy", "export", "DOC_1", "--drive-export", "--pending-suggestions", "apply"],
        ["-a", "agy", "export", "DOC_1", "--unescape"],
    ]:
        rc = cli.run_nn_gdocs_cli(argv)
        assert rc == 2, f"Expected exit 2 for {argv}, got {rc}"
        payload = json.loads(capsys.readouterr().out)
        assert payload["output_state"] == "error"

    # MCP: incompatible combinations & invalid pending_suggestions raise ValueError
    with pytest.raises(ValueError, match="drive_export"):
        mcp_mod.gdocs_export_md("DOC_1", drive_export=True, tab_id="t.0")
    with pytest.raises(ValueError, match="drive_export"):
        mcp_mod.gdocs_export_md("https://docs.google.com/document/d/DOC_1/edit?tab=t.0", drive_export=True)
    with pytest.raises(ValueError, match="drive_export"):
        mcp_mod.gdocs_export_md("DOC_1", drive_export=True, pending_suggestions="apply")
    with pytest.raises(ValueError, match="unescape"):
        mcp_mod.gdocs_export_md("DOC_1", unescape=True)
    with pytest.raises(ValueError, match="pending_suggestions"):
        mcp_mod.gdocs_export_md("DOC_1", pending_suggestions="bogus")


def test_export_default_tab_errors_and_multitab_dropped_metadata(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import httpx

    class _DummyCreds:
        valid = True
        token = "fake-token"

    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda _acct, **_kw: _DummyCreds())
    monkeypatch.setattr("nn_gdocs.google_docs_client.resolve_account", lambda _acct: "agy")

    multi_tab_doc = {
        "documentId": "DOC_MULTI",
        "title": "Multi Tab",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Notes"},
                "documentTab": {
                    "body": {
                        "content": [
                            {
                                "paragraph": {
                                    "elements": [
                                        {"textRun": {"content": "Hello"}},
                                        {"footnoteReference": {"footnoteId": "kix.f1"}},
                                        {"inlineObjectElement": {"inlineObjectId": "kix.i1"}},
                                        {"textRun": {"content": "\n"}},
                                    ]
                                }
                            }
                        ]
                    }
                },
            },
            {
                "tabProperties": {"tabId": "t.1", "title": "Notes"},
                "documentTab": {"body": {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Second\n"}}]}}]}},
            },
            {
                "tabProperties": {"tabId": "t.2", "title": "t.deleted"},
                "documentTab": {"body": {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Trap title\n"}}]}}]}},
            },
        ],
    }

    def make_client(account: str | None = None) -> GoogleDocsClient:
        transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=multi_tab_doc))
        return GoogleDocsClient(account=account or "agy", http_client=httpx.Client(transport=transport))

    monkeypatch.setattr(cli, "GoogleDocsClient", make_client)

    # Default export reports tab_id, tab_count, skipped_tabs, dropped_elements, and warnings
    rc_ok = cli.run_nn_gdocs_cli(["-a", "agy", "export", "DOC_MULTI"])
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["export_mode"] == "docs_accepted"
    assert out_ok["tab_id"] == "t.0"
    assert out_ok["tab_count"] == 3
    assert len(out_ok["skipped_tabs"]) == 2
    assert out_ok["dropped_elements"] == {"footnotes": 1, "images": 1}
    assert len(out_ok["warnings"]) == 2

    # Unknown --tab -> exit 1 (not_found)
    rc_missing = cli.run_nn_gdocs_cli(["-a", "agy", "export", "DOC_MULTI", "--tab", "t.nonexistent"])
    assert rc_missing == 1
    assert json.loads(capsys.readouterr().out)["output_state"] == "not_found"

    # Ambiguous --tab title -> exit 2 (error)
    rc_ambig = cli.run_nn_gdocs_cli(["-a", "agy", "export", "DOC_MULTI", "--tab", "Notes"])
    assert rc_ambig == 2
    out_ambig = json.loads(capsys.readouterr().out)
    assert out_ambig["output_state"] == "error"
    assert "Ambiguous" in out_ambig["reasons"][0]

    # Empty --tab -> exit 2 (error)
    rc_empty = cli.run_nn_gdocs_cli(["-a", "agy", "export", "DOC_MULTI", "--tab", "   "])
    assert rc_empty == 2
    assert json.loads(capsys.readouterr().out)["output_state"] == "error"

    # Stale ?tab=t.deleted URL must NOT fall back to title "t.deleted" -> exit 1 (not_found)
    rc_stale = cli.run_nn_gdocs_cli(["-a", "agy", "export", "https://docs.google.com/document/d/DOC_MULTI/edit?tab=t.deleted"])
    assert rc_stale == 1
    assert json.loads(capsys.readouterr().out)["output_state"] == "not_found"


def test_export_pending_suggestions_apply_records_applied_suggestion_ids(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import httpx

    class _DummyCreds:
        valid = True
        token = "fake-token"

    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda _acct, **_kw: _DummyCreds())
    monkeypatch.setattr("nn_gdocs.google_docs_client.resolve_account", lambda _acct: "agy")

    seen_modes: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        mode = req.url.params.get("suggestionsViewMode", "")
        seen_modes.append(mode)
        if mode == "PREVIEW_SUGGESTIONS_ACCEPTED":
            return httpx.Response(
                200,
                json={
                    "documentId": "DOC_SUG",
                    "tabs": [
                        {
                            "tabProperties": {"tabId": "t.0", "title": "Main"},
                            "documentTab": {"body": {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Updated text\n"}}]}}]}},
                        },
                        {
                            "tabProperties": {"tabId": "t.1", "title": "Other"},
                            "documentTab": {"body": {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Other\n"}}]}}]}},
                        },
                    ],
                },
            )
        if mode == "SUGGESTIONS_INLINE":
            return httpx.Response(
                200,
                json={
                    "documentId": "DOC_SUG",
                    "tabs": [
                        {
                            "tabProperties": {"tabId": "t.0", "title": "Main"},
                            "documentTab": {
                                "body": {
                                    "content": [
                                        {
                                            "paragraph": {
                                                "elements": [
                                                    {"textRun": {"content": "Old", "suggestedDeletionIds": ["suggest.b"]}},
                                                    {"textRun": {"content": "Updated", "suggestedInsertionIds": ["suggest.b"]}},
                                                    {
                                                        "textRun": {
                                                            "content": " text\n",
                                                            "suggestedTextStyleChanges": {"suggest.a": {"textStyle": {"bold": True}}},
                                                        }
                                                    },
                                                ]
                                            }
                                        }
                                    ]
                                }
                            },
                        },
                        {
                            "tabProperties": {"tabId": "t.1", "title": "Other"},
                            "documentTab": {
                                "body": {
                                    "content": [
                                        {
                                            "paragraph": {
                                                "elements": [{"textRun": {"content": "Skip other tab\n", "suggestedInsertionIds": ["suggest.other_tab"]}}]
                                            }
                                        }
                                    ]
                                }
                            },
                        },
                    ],
                },
            )
        raise AssertionError(f"Unexpected mode: {mode}")

    monkeypatch.setattr(
        cli,
        "GoogleDocsClient",
        lambda account=None: GoogleDocsClient(account=account or "agy", http_client=httpx.Client(transport=httpx.MockTransport(handler))),
    )

    rc = cli.run_nn_gdocs_cli(["-a", "agy", "export", "DOC_SUG", "--pending-suggestions", "apply"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["export_mode"] == "docs_suggestions_applied"
    assert payload["pending_suggestions"] == "apply"
    assert payload["markdown"] == "Updated text\n"
    assert payload["applied_suggestion_ids"] == ["suggest.a", "suggest.b"]
    assert seen_modes == ["PREVIEW_SUGGESTIONS_ACCEPTED", "SUGGESTIONS_INLINE"]


def test_export_apply_retries_once_on_revision_mismatch_and_fails_on_persistent_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import httpx

    class _DummyCreds:
        valid = True
        token = "fake-token"

    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda _acct, **_kw: _DummyCreds())
    monkeypatch.setattr("nn_gdocs.google_docs_client.resolve_account", lambda _acct: "agy")

    def _doc(rev: str, text: str, sids: list[str] | None = None) -> dict[str, Any]:
        run: dict[str, Any] = {"content": text}
        if sids:
            run["suggestedInsertionIds"] = sids
        return {
            "documentId": "DOC_RACE",
            "revisionId": rev,
            "tabs": [
                {
                    "tabProperties": {"tabId": "t.0", "title": "Main"},
                    "documentTab": {"body": {"content": [{"paragraph": {"elements": [{"textRun": run}]}}]}},
                }
            ],
        }

    # Case 1: first pair mismatches (rev-1 vs rev-2), retry matches (rev-2 vs rev-2) -> succeeds
    revs_retry_ok = iter(["rev-1", "rev-2", "rev-2", "rev-2"])

    def handler_retry_ok(req: httpx.Request) -> httpx.Response:
        rev = next(revs_retry_ok)
        mode = req.url.params.get("suggestionsViewMode", "")
        if mode == "SUGGESTIONS_INLINE":
            return httpx.Response(200, json=_doc(rev, "Fresh\n", ["suggest.r2"]))
        return httpx.Response(200, json=_doc(rev, "Fresh\n"))

    monkeypatch.setattr(
        cli,
        "GoogleDocsClient",
        lambda account=None: GoogleDocsClient(account=account or "agy", http_client=httpx.Client(transport=httpx.MockTransport(handler_retry_ok))),
    )
    rc_ok = cli.run_nn_gdocs_cli(["-a", "agy", "export", "DOC_RACE", "--pending-suggestions", "apply"])
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["applied_suggestion_ids"] == ["suggest.r2"]

    # Case 2: persistent revision mismatch across both attempts -> RevisionConflictError (exit 1, conflict)
    revs_fail = iter(["rev-1", "rev-2", "rev-3", "rev-4"])

    def handler_fail(req: httpx.Request) -> httpx.Response:
        rev = next(revs_fail)
        return httpx.Response(200, json=_doc(rev, "Moving\n"))

    monkeypatch.setattr(
        cli,
        "GoogleDocsClient",
        lambda account=None: GoogleDocsClient(account=account or "agy", http_client=httpx.Client(transport=httpx.MockTransport(handler_fail))),
    )
    rc_fail = cli.run_nn_gdocs_cli(["-a", "agy", "export", "DOC_RACE", "--pending-suggestions", "apply"])
    assert rc_fail == 1
    out_fail = json.loads(capsys.readouterr().out)
    assert out_fail["output_state"] == "conflict"
    assert "revision changed" in out_fail["reasons"][0]


def test_edit_replace_all_requires_expected_revision_id_and_refuses_moved_revision_even_when_revisions_list_shows_caller(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import httpx

    from nn_gdocs import nn_gdocs_mcp_server as mcp_mod

    # 1. CLI omits --expected-revision-id -> argparse exits 2 with empty stdout
    with pytest.raises(SystemExit) as exc_info:
        cli.run_nn_gdocs_cli(["-a", "agy", "edit-replace-all", "DOC_1", "--text", "body"])
    assert exc_info.value.code == 2
    assert capsys.readouterr().out == ""

    # 2. revisions.list shows ONLY the caller (merged Drive revision), but documents.get revisionId moved -> exit 1 conflict
    class _DummyCreds:
        valid = True
        token = "fake-token"

    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda _acct, **_kw: _DummyCreds())
    monkeypatch.setattr("nn_gdocs.google_docs_client.resolve_account", lambda _acct: "agy")
    batch_called = False

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal batch_called
        url = str(req.url)
        if "oauth2/v2/userinfo" in url:
            return httpx.Response(200, json={"email": "agy@example.com"})
        if "/revisions" in url:
            return httpx.Response(
                200,
                json={"revisions": [{"id": "1", "lastModifyingUser": {"displayName": "agy Agent", "emailAddress": "agy@example.com"}}]},
            )
        if "docs.googleapis.com/v1/documents/DOC_MOVED" in url and req.method == "GET":
            return httpx.Response(
                200,
                json={
                    "documentId": "DOC_MOVED",
                    "revisionId": "rev-moved-after-user-typed",
                    "tabs": [{"tabProperties": {"tabId": "t.0"}, "documentTab": {"body": {"content": []}}}],
                },
            )
        if ":batchUpdate" in url:
            batch_called = True
            return httpx.Response(200, json={})
        raise AssertionError(f"Unexpected request: {req.method} {url}")

    def make_client(account: str | None = None) -> GoogleDocsClient:
        return GoogleDocsClient(account=account or "agy", http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    monkeypatch.setattr(cli, "GoogleDocsClient", make_client)
    monkeypatch.setattr(mcp_mod, "_client", lambda: make_client("agy"))

    rc = cli.run_nn_gdocs_cli(["-a", "agy", "edit-replace-all", "DOC_MOVED", "--text", "Overwrite", "--expected-revision-id", "rev-before-user"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["output_state"] == "conflict"
    assert "Revision mismatch" in payload["reasons"][0]
    assert batch_called is False

    # 3. MCP blank expected_revision_id raises ValueError without hitting network
    with pytest.raises(ValueError, match="expected_revision_id"):
        mcp_mod.gdocs_replace_all("DOC_MOVED", text="Overwrite", expected_revision_id="  ")
    assert batch_called is False


def test_read_cli_trims_only_when_asked(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    stub = _StubClient(account="agy")
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: stub)

    assert cli.run_nn_gdocs_cli(["read", "DOC_1"]) == 0
    full = json.loads(capsys.readouterr().out)
    assert {"comments", "suggestions", "links"} <= full.keys()

    assert cli.run_nn_gdocs_cli(["read", "DOC_1", "--tail-chars", "3"]) == 0
    trimmed = json.loads(capsys.readouterr().out)
    assert trimmed["text"] == "llo" and "comments" not in trimmed and trimmed["counts"]["open_comments"] == 0

    assert cli.run_nn_gdocs_cli(["read", "DOC_1", "--tail-chars", "0"]) == 2
    assert "tail_chars must be positive" in json.loads(capsys.readouterr().out)["reasons"][0]

    with pytest.raises(SystemExit) as exc:
        cli.run_nn_gdocs_cli(["read", "DOC_1", "--tail-chars", "3", "--outline-only"])
    assert exc.value.code == 2


class _TrashStub:
    def __init__(self, exc: Exception | None = None) -> None:
        self.exc = exc
        self.calls: list[tuple[Any, ...]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        pass

    def trash_doc(self, doc: str, *, dry_run: bool = False, approved_by_user: str | None = None, expect_title: str | None = None) -> dict[str, Any]:
        self.calls.append((doc, dry_run) if approved_by_user is None and expect_title is None else (doc, dry_run, approved_by_user, expect_title))
        if self.exc:
            raise self.exc
        return {"output_state": "would_trash" if dry_run else "trashed", "document_id": doc}


def test_cli_trash_exit_codes(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    ok = _TrashStub()
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: ok)
    assert cli.run_nn_gdocs_cli(["trash", "DOC1", "--dry-run"]) == 0
    assert ok.calls == [("DOC1", True)]
    assert json.loads(capsys.readouterr().out)["output_state"] == "would_trash"
    refused = _TrashStub(SoleEditorRefusedError("Refusing trash on DOC1: not yours"))
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: refused)
    assert cli.run_nn_gdocs_cli(["trash", "DOC1"]) == 1
    assert json.loads(capsys.readouterr().out)["output_state"] == "refused"


def test_cli_trash_approved_by_user_passes_both_flags_and_requires_them_together(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    ok = _TrashStub()
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: ok)
    assert cli.run_nn_gdocs_cli(["trash", "DOC1", "--approved-by-user", "Yes, trash it", "--expect-title", "User Tasks"]) == 0
    assert ok.calls == [("DOC1", False, "Yes, trash it", "User Tasks")]
    capsys.readouterr()
    for flags in (["--approved-by-user", "Yes"], ["--expect-title", "User Tasks"]):
        with pytest.raises(SystemExit) as exc:
            cli.run_nn_gdocs_cli(["trash", "DOC1", *flags])
        assert exc.value.code == 2
    assert len(ok.calls) == 1


def test_mcp_gdocs_trash_passes_approved_by_user_and_expect_title(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _TrashStub()
    monkeypatch.setattr(mcp_server, "_client", lambda: stub)
    mcp_server.gdocs_trash("DOC1", approved_by_user="Yes, trash it", expect_title="User Tasks")
    mcp_server.gdocs_trash("DOC2", dry_run=True)
    assert stub.calls == [("DOC1", False, "Yes, trash it", "User Tasks"), ("DOC2", True)]


class _RenameStub:
    def __init__(self, exc: Exception | None = None) -> None:
        self.exc = exc
        self.calls: list[tuple[Any, ...]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        pass

    def rename_doc(self, doc: str, *, title: str, expect_title: str | None = None, dry_run: bool = False) -> dict[str, Any]:
        self.calls.append((doc, title, expect_title, dry_run))
        if self.exc:
            raise self.exc
        return {"output_state": "would_rename" if dry_run else "renamed", "document_id": doc}


def test_cli_rename_passes_flags_and_maps_exit_codes(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    ok = _RenameStub()
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: ok)
    assert cli.run_nn_gdocs_cli(["rename", "DOC1", "--title", "New", "--expect-title", "Old", "--dry-run"]) == 0
    assert ok.calls == [("DOC1", "New", "Old", True)]
    assert json.loads(capsys.readouterr().out)["output_state"] == "would_rename"
    refused = _RenameStub(RenameRefusedError("Refusing rename of DOC1: its title is 'X'"))
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: refused)
    assert cli.run_nn_gdocs_cli(["rename", "DOC1", "--title", "New"]) == 1
    assert json.loads(capsys.readouterr().out)["output_state"] == "refused"
    with pytest.raises(SystemExit) as exc:
        cli.run_nn_gdocs_cli(["rename", "DOC1"])
    assert exc.value.code == 2


def test_mcp_gdocs_rename_passes_its_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _RenameStub()
    monkeypatch.setattr(mcp_server, "_client", lambda: stub)
    mcp_server.gdocs_rename("DOC1", "New", expect_title="Old")
    mcp_server.gdocs_rename("DOC2", "New", dry_run=True)
    assert stub.calls == [("DOC1", "New", "Old", False), ("DOC2", "New", None, True)]


def test_read_cli_reads_a_doc_by_its_exact_title(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    stub = _StubClient(account="agy")
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: stub)
    monkeypatch.setenv("NN_GDOCS_DEFAULT_FOLDER", "FOLDER_ID")
    assert cli.run_nn_gdocs_cli(["read", "NN Glossary", "--tail-chars", "3"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["resolved_from_title"] == "NN Glossary" and out["output_state"] == "ok"
    assert stub.resolved == ("NN Glossary", "FOLDER_ID") and stub.read_docs == ["DOC_TITLED"]
    assert cli.run_nn_gdocs_cli(["read", "DOC_1"]) == 0
    assert "resolved_from_title" not in json.loads(capsys.readouterr().out)


def test_mcp_edit_tools_follow_the_tag_unless_mode_edit(monkeypatch: pytest.MonkeyPatch) -> None:
    from nn_gdocs import nn_gdocs_mcp_server as mcp_mod

    sent: list[tuple[str, str]] = []

    class _ModeStub(_StubClient):
        def _record(self, name: str, kw: dict[str, Any]) -> WriteResult:
            sent.append((name, kw["write_mode"]))
            return WriteResult(document_id="DOC_1", url="https://docs.google.com/document/d/DOC_1/edit", write_mode="EDIT")

        def replace_text(self, _doc: str, **kw: Any) -> WriteResult:
            return self._record("replace_text", kw)

        def insert_after(self, _doc: str, **kw: Any) -> WriteResult:
            return self._record("insert_after", kw)

        def append_text(self, _doc: str, **kw: Any) -> WriteResult:
            return self._record("append_text", kw)

    monkeypatch.setattr(mcp_mod, "_client", lambda: _ModeStub())
    mcp_mod.gdocs_edit_replace("D", find="a", replace="b")
    mcp_mod.gdocs_edit_insert("D", after="a", text="b")
    mcp_mod.gdocs_edit_append("D", text="b")
    mcp_mod.gdocs_edit_replace("D", find="a", replace="b", mode="edit")
    mcp_mod.gdocs_edit_insert("D", after="a", text="b", mode="edit")
    mcp_mod.gdocs_edit_append("D", text="b", mode="edit")
    mcp_mod.gdocs_edit_append("D", text="b", as_suggestion=True, mode="edit")
    assert sent == [
        ("replace_text", "AUTO"),
        ("insert_after", "AUTO"),
        ("append_text", "AUTO"),
        ("replace_text", "EDIT"),
        ("insert_after", "EDIT"),
        ("append_text", "EDIT"),
        ("append_text", "SUGGEST"),
    ]


def test_accept_suggestion_refusal_exits_1_with_refused_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("NN_GDOCS_CONFIG_DIR", str(tmp_path / "cfg"))
    stub = _StubClient(account="agy")
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: stub)
    monkeypatch.setattr(mcp_server, "_client", lambda: stub)

    assert cli.run_nn_gdocs_cli(["-a", "agy", "accept-suggestion", "DOC_1", "--suggestion-id", "suggest.human"]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"output_state": "refused", "reasons": ["Refusing: suggest.human was made by Human Reviewer, not an agent account."]}
    assert captured.err.startswith("nn-gdocs: Refusing")
    assert mcp_server._agent_facing(mcp_server.gdocs_accept_suggestion)("DOC_1", ["suggest.human"])["output_state"] == "refused"
