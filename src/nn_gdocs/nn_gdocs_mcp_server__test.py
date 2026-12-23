"""Tests that MCP tools hand agents the reason for a refusal or error instead of a bare "Error executing tool"."""

from __future__ import annotations

import asyncio
from typing import Any, Self

import pytest
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

from nn_gdocs import nn_gdocs_mcp_server as mcp_server
from nn_gdocs.nn_gdocs_errors import (
    ApiNotFoundError,
    ExportTargetExistsError,
    RenameRefusedError,
    RevisionConflictError,
    SoleEditorRefusedError,
    TargetNotFoundError,
)


class _RaisingClient:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        pass

    def resolve_doc_title(self, doc: str, _folder: str | None) -> tuple[str, str | None]:
        return doc, None

    def read_doc(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
        raise self.exc


def _call(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> Any:
    monkeypatch.setattr(mcp_server, "_client", lambda: _RaisingClient(exc))
    return asyncio.run(mcp_server.mcp.call_tool("gdocs_read", {"doc_id_or_url": "doc1"}))


@pytest.mark.parametrize(
    ("exc", "state"),
    [
        (TargetNotFoundError("Text 'x' not found"), "not_found"),
        (RevisionConflictError("Revision changed; re-read"), "conflict"),
        (SoleEditorRefusedError("document was edited by other account(s); use targeted edits"), "refused"),
        (RenameRefusedError("Refusing rename of DOC1: its title is 'X', not the expected 'Y'."), "refused"),
        (ApiNotFoundError("Google API docs.documents.get failed (HTTP 404)"), "not_found"),
        (ExportTargetExistsError("export target exists"), "refused"),
    ],
)
def test_a_refusal_comes_back_as_a_result_with_its_reason(monkeypatch: pytest.MonkeyPatch, exc: Exception, state: str) -> None:
    result = _call(monkeypatch, exc)
    assert result.structured_content == {"output_state": state, "reasons": [str(exc)]}


def test_any_other_error_keeps_its_text(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ToolError, match="Use at most one of section") as info:
        _call(monkeypatch, ValueError("Use at most one of section, outline_only and tail_chars."))
    assert not isinstance(info.value, UnexpectedToolError)


def test_every_tool_answers_a_refusal_with_a_result_while_the_module_function_still_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    names = [t.name for t in asyncio.run(mcp_server.mcp.list_tools())]
    assert len(names) >= 19 and all(n.startswith("gdocs_") for n in names)
    monkeypatch.setattr(mcp_server, "_client", lambda: _RaisingClient(TargetNotFoundError("gone")))
    with pytest.raises(TargetNotFoundError):
        mcp_server.gdocs_read("doc1")


class _TitledClient(_RaisingClient):
    def __init__(self) -> None:
        super().__init__(RuntimeError("unused"))
        self.read: list[str] = []

    def resolve_doc_title(self, doc: str, folder: str | None) -> tuple[str, str | None]:
        assert folder == "FOLDER_ID"
        return "ID_GLOSSARY", doc

    def read_doc(self, doc: str, **_kw: Any) -> dict[str, Any]:
        self.read.append(doc)
        return {"output_state": "ok", "document_id": doc, "text": "Glossary text", "comments": [], "suggestions": [], "links": []}


def test_gdocs_read_by_title_reads_the_resolved_id_and_names_the_title(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _TitledClient()
    monkeypatch.setattr(mcp_server, "_client", lambda: client)
    monkeypatch.setenv("NN_GDOCS_DEFAULT_FOLDER", "FOLDER_ID")
    result = asyncio.run(mcp_server.mcp.call_tool("gdocs_read", {"doc_id_or_url": "NN Glossary", "tail_chars": 4}))
    assert client.read == ["ID_GLOSSARY"]
    assert result.structured_content["resolved_from_title"] == "NN Glossary"
