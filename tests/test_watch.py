"""Tests for zero-token Scratchpad watcher (#8)."""

from __future__ import annotations

import io
import json
from typing import Any, Self

import pytest

from nn_gdocs.watch import find_new_entries, parse_dated_entries, watch_doc


class _FakeClient:
    def __init__(self, responses: list[dict[str, Any] | Exception]) -> None:
        self._responses = responses
        self.closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.closed = True

    def read_doc(self, doc_id_or_url: str, *, tab_id: str | None = None) -> dict[str, Any]:
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def test_parse_dated_entries_filters_sender_and_dash_variants() -> None:
    text = (
        "## Messages\n"
        "### [2026-12-04 16:33 PST — agy]\n"
        "Welcome!\n\n"
        "[2026-12-04 17:39 PST - claude] First question.\n"
        "Details here.\n\n"
        "[2026-12-04 17:41 PST – agy] Reply.\n\n"
        "[2026-12-04 21:10 PST — Claude] Second note.\n"
    )
    claude_entries = parse_dated_entries(text, sender="claude")
    assert len(claude_entries) == 2
    assert claude_entries[0].timestamp == "2026-12-04 17:39 PST"
    assert "Details here." in claude_entries[0].body
    assert claude_entries[1].timestamp == "2026-12-04 21:10 PST"
    assert "Second note." in claude_entries[1].body

    all_entries = parse_dated_entries(text)
    assert len(all_entries) == 4


def test_find_new_entries_ignores_earlier_edits_and_detects_appends() -> None:
    base = parse_dated_entries("[2026-12-04 17:39 PST — claude] Hello\n", sender="claude")
    cur = parse_dated_entries(
        "Edited Status Board\n[2026-12-04 17:39 PST — claude] Hello\n"
        "[2026-12-04 18:00 PST — claude] New msg\n",
        sender="claude",
    )
    new = find_new_entries(base, cur)
    assert len(new) == 1
    assert "New msg" in new[0].body


def test_watch_doc_sender_filter_ignores_own_writes_and_exits_once() -> None:
    responses: list[dict[str, Any] | Exception] = [
        {"document_id": "DOC1", "revision_id": "r1", "text": "[2026-12-04 17:00 PST — agy] init"},
        # Own write changes revision_id, must NOT wake when --from claude!
        {
            "document_id": "DOC1",
            "revision_id": "r2",
            "text": "[2026-12-04 17:00 PST — agy] init\n[2026-12-04 17:05 PST — agy] follow up",
        },
        # Claude posts -> should wake and exit 0 with --once
        {
            "document_id": "DOC1",
            "revision_id": "r3",
            "text": (
                "[2026-12-04 17:00 PST — agy] init\n"
                "[2026-12-04 17:05 PST — agy] follow up\n"
                "[2026-12-04 17:10 PST — claude] Ready for review!"
            ),
        },
    ]
    clients_created: list[_FakeClient] = []

    def factory() -> Any:
        cl = _FakeClient(responses)
        clients_created.append(cl)
        return cl

    out = io.StringIO()
    err = io.StringIO()
    rc = watch_doc(
        "DOC1",
        sender="claude",
        interval=1.0,
        once=True,
        client_factory=factory,
        sleep_fn=lambda _: None,
        out=out,
        err=err,
    )
    assert rc == 0
    assert err.getvalue() == ""
    lines = [json.loads(ln) for ln in out.getvalue().splitlines()]
    assert len(lines) == 1
    assert lines[0]["event"] == "new_entry"
    assert lines[0]["sender"] == "claude"
    assert "Ready for review!" in lines[0]["text"]
    # Verify fresh client created & closed on every single poll (3 total: baseline + 2 polls)
    assert len(clients_created) == 3
    assert all(cl.closed for cl in clients_created)


def test_watch_doc_streaming_mode_emits_multiple_entries() -> None:
    responses: list[dict[str, Any] | Exception] = [
        {"document_id": "DOC1", "revision_id": "r1", "text": ""},
        {"document_id": "DOC1", "revision_id": "r2", "text": "[2026-12-04 17:10 PST — claude] Msg 1"},
        {
            "document_id": "DOC1",
            "revision_id": "r3",
            "text": "[2026-12-04 17:10 PST — claude] Msg 1\n[2026-12-04 17:12 PST — claude] Msg 2",
        },
    ]
    out = io.StringIO()
    rc = watch_doc(
        "DOC1",
        sender="claude",
        interval=1.0,
        once=False,
        max_polls=2,
        client_factory=lambda: _FakeClient(responses),
        sleep_fn=lambda _: None,
        out=out,
        err=io.StringIO(),
    )
    assert rc == 0
    lines = [json.loads(ln) for ln in out.getvalue().splitlines()]
    assert [ln["timestamp"] for ln in lines] == ["2026-12-04 17:10 PST", "2026-12-04 17:12 PST"]


def test_watch_doc_fails_loudly_after_max_consecutive_errors() -> None:
    responses: list[dict[str, Any] | Exception] = [
        {"document_id": "DOC1", "revision_id": "r1", "text": "base"},
        RuntimeError("HTTP 401"),
        RuntimeError("HTTP 401"),
        RuntimeError("HTTP 401"),
    ]
    out = io.StringIO()
    err = io.StringIO()
    rc = watch_doc(
        "DOC1",
        interval=1.0,
        max_errors=3,
        client_factory=lambda: _FakeClient(responses),
        sleep_fn=lambda _: None,
        out=out,
        err=err,
    )
    assert rc == 1
    assert out.getvalue() == ""
    err_obj = json.loads(err.getvalue().strip())
    assert err_obj["event"] == "error"
    assert err_obj["consecutive_errors"] == 3
    assert "HTTP 401" in err_obj["error"]


def test_watch_doc_error_counter_resets_after_success() -> None:
    responses: list[dict[str, Any] | Exception] = [
        {"document_id": "DOC1", "revision_id": "r1", "text": "base"},
        RuntimeError("transient"),
        {"document_id": "DOC1", "revision_id": "r1", "text": "base"},
        RuntimeError("transient 2"),
        {"document_id": "DOC1", "revision_id": "r2", "text": "base\nnew line"},
    ]
    out = io.StringIO()
    err = io.StringIO()
    rc = watch_doc(
        "DOC1",
        interval=1.0,
        once=True,
        max_errors=2,
        client_factory=lambda: _FakeClient(responses),
        sleep_fn=lambda _: None,
        out=out,
        err=err,
    )
    assert rc == 0
    assert err.getvalue() == ""
    evt = json.loads(out.getvalue().strip())
    assert evt["event"] == "doc_changed"
    assert evt["text"] == "new line"


def test_watch_doc_baseline_failure_returns_nonzero() -> None:
    err = io.StringIO()
    rc = watch_doc(
        "DOC1",
        client_factory=lambda: _FakeClient([RuntimeError("network down")]),
        sleep_fn=lambda _: None,
        out=io.StringIO(),
        err=err,
    )
    assert rc == 1
    err_obj = json.loads(err.getvalue().strip())
    assert err_obj["phase"] == "baseline"
    assert "network down" in err_obj["error"]


def test_watch_doc_validates_args() -> None:
    with pytest.raises(ValueError, match="interval"):
        watch_doc("DOC1", interval=0)
    with pytest.raises(ValueError, match="max_errors"):
        watch_doc("DOC1", max_errors=0)
    with pytest.raises(ValueError, match="sender"):
        watch_doc("DOC1", sender="   ")
