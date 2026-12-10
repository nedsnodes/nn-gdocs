"""Tests that the MCP server sends its packaged instructions, exported from their Google Doc master, to every client."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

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
