"""Tests that the MCP server sends its packaged instructions, exported from their Google Doc master, to every client."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Self

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from nn_gdocs import nn_gdocs_mcp_server as mcp_server

PACKAGED = Path(mcp_server.__file__).with_name(mcp_server.INSTRUCTIONS_FILE)


def test_the_server_instructions_are_the_packaged_file_stripped() -> None:
    assert mcp_server.mcp.instructions == PACKAGED.read_text(encoding="utf-8").strip()
    assert "gdocs_whoami" in mcp_server.mcp.instructions and "NN Google Docs__runbook" in mcp_server.mcp.instructions


def test_the_instructions_stay_short_enough_to_load_into_every_session() -> None:
    assert len(mcp_server.mcp.instructions.split()) <= 300


@pytest.mark.parametrize("text", ["", "\n  \n"])
def test_an_empty_instructions_file_stops_the_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text: str) -> None:
    (tmp_path / mcp_server.INSTRUCTIONS_FILE).write_text(text, encoding="utf-8")
    monkeypatch.setattr(mcp_server.importlib.resources, "files", lambda _package: tmp_path)
    with pytest.raises(RuntimeError, match="is empty; re-export it"):
        mcp_server.load_server_instructions()


def test_a_missing_instructions_file_stops_the_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(mcp_server.importlib.resources, "files", lambda _package: tmp_path)
    with pytest.raises(FileNotFoundError):
        mcp_server.load_server_instructions()


def test_a_stdio_client_receives_the_instructions_at_initialize() -> None:
    async def initialize() -> str | None:
        params = StdioServerParameters(command=sys.executable, args=["-m", "nn_gdocs.nn_gdocs_mcp_server"], env={**os.environ, "NN_GDOCS_ACCOUNT": "claude"})
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            return (await session.initialize()).instructions

    assert asyncio.run(asyncio.wait_for(initialize(), timeout=30)) == PACKAGED.read_text(encoding="utf-8").strip()


class _WhoamiClient:
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        pass

    def whoami(self) -> dict[str, str]:
        return {"output_state": "ok", "agent": "claude"}


def _whoami(monkeypatch: pytest.MonkeyPatch, client: object) -> dict:
    monkeypatch.setattr(mcp_server, "_client", lambda: client)
    return asyncio.run(mcp_server.mcp.call_tool("gdocs_whoami", {})).structured_content


@pytest.fixture
def fresh_process(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setattr(mcp_server, "_instructions_delivered", False)
    monkeypatch.delenv(mcp_server.INSTRUCTIONS_IN_FIRST_RESULT_ENV, raising=False)
    return monkeypatch


def test_without_the_opt_in_no_result_carries_the_instructions(fresh_process: pytest.MonkeyPatch) -> None:
    assert _whoami(fresh_process, _WhoamiClient()) == {"output_state": "ok", "agent": "claude"}


@pytest.mark.parametrize("value", ["0", "", "true"])
def test_only_the_value_1_opts_in(fresh_process: pytest.MonkeyPatch, value: str) -> None:
    fresh_process.setenv(mcp_server.INSTRUCTIONS_IN_FIRST_RESULT_ENV, value)
    assert "server_instructions" not in _whoami(fresh_process, _WhoamiClient())


def test_with_the_opt_in_only_the_first_result_carries_the_instructions(fresh_process: pytest.MonkeyPatch) -> None:
    fresh_process.setenv(mcp_server.INSTRUCTIONS_IN_FIRST_RESULT_ENV, "1")
    first = _whoami(fresh_process, _WhoamiClient())
    assert first == {"server_instructions": PACKAGED.read_text(encoding="utf-8").strip(), "output_state": "ok", "agent": "claude"}
    assert _whoami(fresh_process, _WhoamiClient()) == {"output_state": "ok", "agent": "claude"}


def test_a_refusal_result_can_carry_the_instructions(fresh_process: pytest.MonkeyPatch) -> None:
    from nn_gdocs.nn_gdocs_errors import RevisionConflictError

    class _Refusing(_WhoamiClient):
        def whoami(self) -> dict[str, str]:
            raise RevisionConflictError("changed")

    fresh_process.setenv(mcp_server.INSTRUCTIONS_IN_FIRST_RESULT_ENV, "1")
    assert _whoami(fresh_process, _Refusing())["server_instructions"] == mcp_server.SERVER_INSTRUCTIONS


def test_an_error_result_leaves_the_instructions_for_the_next_result(fresh_process: pytest.MonkeyPatch) -> None:
    from mcp.server.mcpserver.exceptions import ToolError

    class _Failing(_WhoamiClient):
        def whoami(self) -> dict[str, str]:
            raise OSError("network down")

    fresh_process.setenv(mcp_server.INSTRUCTIONS_IN_FIRST_RESULT_ENV, "1")
    with pytest.raises(ToolError, match="network down"):
        _whoami(fresh_process, _Failing())
    assert "server_instructions" in _whoami(fresh_process, _WhoamiClient())
