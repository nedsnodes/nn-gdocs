from __future__ import annotations

import io
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Self
from zoneinfo import ZoneInfo

import pytest

from nn_gdocs import nn_gdocs__cli as cli
from nn_gdocs import nn_gdocs_mcp_server as mcp_server
from nn_gdocs.coordination_doc_entries_watch import dated_entries, watch
from nn_gdocs.coordination_doc_entry_post import (
    format_entry,
    format_timestamp,
    normalize_body,
    normalize_recipients,
    post_entry,
    validate_sender,
)
from nn_gdocs.google_docs_client import WriteResult


class _FakeDocStoreClient:
    """In-memory fake GoogleDocsClient recording appended text for round-trip tests."""

    def __init__(
        self,
        *,
        account: str,
        initial_text: str = "# Scratchpad\n[2026-12-08 09:00 PST — agy → claude] Earlier note.\n",
        fail_with: Exception | None = None,
    ) -> None:
        self.account = account
        self.doc_text = initial_text
        self.calls: list[dict[str, Any]] = []
        self.fail_with = fail_with

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        pass

    def append_text(
        self,
        doc_id_or_url: str,
        *,
        text: str,
        write_mode: Any = "EDIT",
        tab_id: str | None = None,
    ) -> WriteResult:
        self.calls.append(
            {
                "doc": doc_id_or_url,
                "text": text,
                "write_mode": write_mode,
                "tab_id": tab_id,
            }
        )
        if self.fail_with is not None:
            raise self.fail_with
        self.doc_text += text
        return WriteResult(
            document_id=doc_id_or_url,
            url=f"https://docs.google.com/document/d/{doc_id_or_url}/edit",
            write_mode="EDIT",
            revision_id="rev-after-post",
        )


def test_format_timestamp_uses_short_alpha_tz_and_falls_back_to_utc() -> None:
    pst = datetime(2026, 12, 8, 11, 52, tzinfo=ZoneInfo("America/Los_Angeles"))
    assert format_timestamp(pst) == "2026-12-08 11:52 PST"

    # Fixed-offset timezone has tzname like "UTC-08:00" (not 2..5 ASCII letters) -> falls back to UTC.
    offset_tz = timezone(timedelta(hours=-8))
    dt_offset = datetime(2026, 12, 8, 11, 52, tzinfo=offset_tz)
    assert format_timestamp(dt_offset) == "2026-12-08 19:52 UTC"

    # Long non-abbreviated tzname also falls back to UTC so watch's header regex always matches.
    long_tz = timezone(timedelta(hours=2), name="Central European Time")
    dt_long = datetime(2026, 12, 8, 14, 5, tzinfo=long_tz)
    assert format_timestamp(dt_long) == "2026-12-08 12:05 UTC"

    # Naive datetime attaches local timezone cleanly without raising.
    naive_ts = format_timestamp(datetime(2026, 12, 8, 11, 52))
    assert naive_ts.startswith("2026-12-08 ")


def test_format_entry_deduplicates_recipients_and_normalizes_multiline_body() -> None:
    pst = datetime(2026, 12, 8, 11, 55, tzinfo=ZoneInfo("America/Los_Angeles"))
    header, ts, sender, recipients, entry = format_entry(
        sender=" nn-leader ",
        recipients=["agy, codex", "AGY", "maintenance-manager"],
        body="\r\nFirst line.\r\n\r\nSecond line with [link](https://example.com).\r\n",
        now=pst,
    )
    assert ts == "2026-12-08 11:55 PST"
    assert sender == "nn-leader"
    assert recipients == ("agy", "codex", "maintenance-manager")
    assert header == "[2026-12-08 11:55 PST — nn-leader → agy, codex, maintenance-manager]"
    assert entry == f"{header} First line.\n\nSecond line with [link](https://example.com)."


@pytest.mark.parametrize(
    "bad_recipients",
    ["", "   ", " , , ", [], ["", "  "], "agy]bad", "agy[bad", "agy→bad", "agy->bad", "agy\nbad"],
)
def test_normalize_recipients_refuses_empty_and_malformed_values(bad_recipients: str | list[str]) -> None:
    with pytest.raises(ValueError):
        normalize_recipients(bad_recipients)


def test_normalize_recipients_and_body_refuse_wrong_types() -> None:
    with pytest.raises(TypeError):
        normalize_recipients(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        normalize_recipients(["agy", 42])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        normalize_body(None)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_sender", ["", "  ", "a,b", "a]b", "a[b", "a→b", "a->b", "a\nb"])
def test_validate_sender_refuses_empty_and_malformed_values(bad_sender: str) -> None:
    with pytest.raises(ValueError):
        validate_sender(bad_sender)


@pytest.mark.parametrize("bad_body", ["", "   ", "\n\t\r\n", "\x00\x07  "])
def test_normalize_body_refuses_empty_or_control_only_bodies(bad_body: str) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        normalize_body(bad_body)


def test_cli_entry_post_missing_to_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.run_nn_gdocs_cli(["-a", "agy", "entry-post", "DOC_1", "Hello"])
    assert exc_info.value.code == 2
    assert "--to" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "stdin_text", "is_tty", "expected_err"),
    [
        (["-a", "agy", "entry-post", "DOC_1", "--to", "", "Hello"], "", False, "At least one recipient"),
        (["-a", "agy", "entry-post", "DOC_1", "--to", " , ", "Hello"], "", False, "At least one recipient"),
        (["-a", "agy", "entry-post", "DOC_1", "--to", "bad]name", "Hello"], "", False, "Invalid recipient"),
        (["-a", "agy", "entry-post", "DOC_1", "--from", "bad→name", "--to", "claude", "Hello"], "", False, "Invalid sender"),
        (["-a", "agy", "entry-post", "DOC_1", "--to", "claude", "   "], "", False, "must not be empty"),
        (["-a", "agy", "entry-post", "DOC_1", "--to", "claude"], "   \n", False, "must not be empty"),
        (["-a", "agy", "entry-post", "DOC_1", "--to", "claude", "-"], "\n\t\n", False, "must not be empty"),
        (["-a", "agy", "entry-post", "DOC_1", "--to", "claude"], "", True, "pass TEXT or pipe body on stdin"),
    ],
)
def test_cli_entry_post_error_paths_exit_1_without_calling_api(
    argv: list[str],
    stdin_text: str,
    is_tty: bool,
    expected_err: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _FakeStdin(io.StringIO):
        def isatty(self) -> bool:
            return is_tty

    def _should_not_construct(*_a: object, **_kw: object) -> Any:
        raise AssertionError("GoogleDocsClient should not be created for invalid arguments")

    monkeypatch.setattr(cli.sys, "stdin", _FakeStdin(stdin_text))
    monkeypatch.setattr(cli, "GoogleDocsClient", _should_not_construct)
    code = cli.run_nn_gdocs_cli(argv)
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert expected_err in captured.err


def test_cli_entry_post_missing_account_and_api_failure_exit_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("NN_GDOCS_ACCOUNT", raising=False)
    code = cli.run_nn_gdocs_cli(["entry-post", "DOC_1", "--to", "claude", "Hello"])
    assert code == 1
    assert "No agent account specified" in capsys.readouterr().err

    failing = _FakeDocStoreClient(account="agy", fail_with=RuntimeError("Google API 503"))
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: failing)
    code2 = cli.run_nn_gdocs_cli(["-a", "agy", "entry-post", "DOC_1", "--to", "claude", "Hello"])
    assert code2 == 1
    assert "Google API 503" in capsys.readouterr().err


def test_cli_entry_post_positional_and_stdin_emit_one_json_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = _FakeDocStoreClient(account="agy")
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: fake)

    code = cli.run_nn_gdocs_cli(
        ["-a", "agy", "entry-post", "DOC_1", "--to", "nn-leader", "--tab", "t.0", "PR is ready."]
    )
    assert code == 0
    raw_out = capsys.readouterr().out
    lines = raw_out.splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["sender"] == "agy"
    assert payload["recipients"] == ["nn-leader"]
    assert payload["header"].endswith(" — agy → nn-leader]")
    assert payload["document_id"] == "DOC_1"
    assert payload["revision_id"] == "rev-after-post"
    assert fake.calls[0]["tab_id"] == "t.0"
    assert fake.calls[0]["write_mode"] == "EDIT"

    # Piped stdin with --from override and multiple --to recipients.
    class _PipeStdin(io.StringIO):
        def isatty(self) -> bool:
            return False

    monkeypatch.setattr(cli.sys, "stdin", _PipeStdin("Line one.\nLine two.\n"))
    fake_claude = _FakeDocStoreClient(account="claude")
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: fake_claude)
    code2 = cli.run_nn_gdocs_cli(
        [
            "-a",
            "claude",
            "entry-post",
            "DOC_1",
            "--from",
            "nn-leader",
            "--to",
            "agy,codex",
            "--to",
            "agy",
        ]
    )
    assert code2 == 0
    raw_out2 = capsys.readouterr().out
    assert len(raw_out2.splitlines()) == 1
    payload2 = json.loads(raw_out2)
    assert payload2["sender"] == "nn-leader"
    assert payload2["recipients"] == ["agy", "codex"]
    assert payload2["header"].endswith(" — nn-leader → agy, codex]")
    assert fake_claude.calls[0]["text"] == f"\n{payload2['header']} Line one.\nLine two."


def test_mcp_gdocs_entry_post_happy_and_error_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeDocStoreClient(account="claude")
    monkeypatch.setattr(mcp_server, "_client", lambda: fake)

    res = mcp_server.gdocs_entry_post(
        "DOC_MCP",
        to=["agy", "codex"],
        text="Review complete.",
        sender="nn-leader",
    )
    assert res["sender"] == "nn-leader"
    assert res["recipients"] == ["agy", "codex"]
    assert res["header"].endswith(" — nn-leader → agy, codex]")
    assert fake.calls[-1]["text"] == f"\n{res['header']} Review complete."

    res_default_sender = mcp_server.gdocs_entry_post("DOC_MCP", to="agy", text="Ping.")
    assert res_default_sender["sender"] == "claude"
    assert res_default_sender["header"].endswith(" — claude → agy]")

    with pytest.raises(ValueError, match="At least one recipient"):
        mcp_server.gdocs_entry_post("DOC_MCP", to="", text="Ping.")
    with pytest.raises(ValueError, match="At least one recipient"):
        mcp_server.gdocs_entry_post("DOC_MCP", to=[], text="Ping.")
    with pytest.raises(ValueError, match="must not be empty"):
        mcp_server.gdocs_entry_post("DOC_MCP", to="agy", text="   \n")


def test_round_trip_watch_to_recipient_sees_exact_entry_written_by_entry_post(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = _FakeDocStoreClient(account="claude")
    before = fake.doc_text

    # Post a multi-line, multi-recipient entry via CLI entry-post (stdin).
    class _PipeStdin(io.StringIO):
        def isatty(self) -> bool:
            return False

    monkeypatch.setattr(cli.sys, "stdin", _PipeStdin("First line.\n\nSecond paragraph."))
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: fake)
    code = cli.run_nn_gdocs_cli(
        [
            "-a",
            "claude",
            "entry-post",
            "DOC_RT",
            "--from",
            "nn-leader",
            "--to",
            "agy, codex",
        ]
    )
    assert code == 0
    posted = json.loads(capsys.readouterr().out)
    after = fake.doc_text

    expected_entry = f"{posted['header']} First line.\n\nSecond paragraph."
    # Verify dated_entries parses the header and full body cleanly.
    parsed_for_agy = dated_entries(after, recipient="agy")
    assert parsed_for_agy == [(posted["header"], expected_entry)]

    # Verify watch --to RECIPIENT wakes for both listed recipients (after settling across two polls).
    for target in ("agy", "codex"):
        reads = iter([before, after, after])
        out = io.StringIO()
        watch_code = watch(
            lambda r=reads: next(r),
            sender=None,
            recipient=target,
            interval=0,
            once=True,
            max_errors=3,
            out=out,
            sleep=lambda _s: None,
        )
        assert watch_code == 0
        assert out.getvalue() == expected_entry + "\n"

    # Sender itself (nn-leader) must NOT wake even if it watches --to nn-leader.
    class _Done(Exception):
        pass

    # Also test self-addressed post: sender claude -> claude must not wake watch --to claude.
    self_client = _FakeDocStoreClient(account="claude", initial_text=before)
    post_entry(self_client, "DOC_RT", recipients="claude", body="Self note.")
    reads_self = iter([before, self_client.doc_text, self_client.doc_text])
    polls = {"n": 0}

    def _stop_after_three(_s: float) -> None:
        polls["n"] += 1
        if polls["n"] >= 3:
            raise _Done

    out_self = io.StringIO()
    with pytest.raises(_Done):
        watch(
            lambda: next(reads_self),
            sender=None,
            recipient="claude",
            interval=0,
            once=True,
            max_errors=3,
            out=out_self,
            sleep=_stop_after_three,
        )
    assert out_self.getvalue() == ""
