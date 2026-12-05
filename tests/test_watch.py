from __future__ import annotations

import io
from collections.abc import Callable
from typing import Self

import pytest

from nn_gdocs import cli
from nn_gdocs.watch import entry_first_lines, new_entries, watch

AGY_1 = "[2026-12-04 17:41 PST — agy] Sharp catches."
CLAUDE_1 = "[2026-12-04 17:58 PST — claude] PASS 2 COMPLETE."
AGY_2 = "[2026-12-04 20:26 PST — agy] ACTION COMPLETE."
BASE = f"# Scratchpad\nintro\n{AGY_1}\nbody line\n{CLAUDE_1}\nmore body\n"


class Stop(Exception):
    """Raised by the fake sleep to end a streaming watch after its scripted reads."""


def scripted(reads: list[str | Exception]) -> Callable[[], str]:
    """Return a read_text that yields each scripted text or raises each scripted error."""
    queue = list(reads)

    def read_text() -> str:
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return read_text


def stop_after(polls: int) -> Callable[[float], None]:
    """Return a fake sleep that raises Stop on the given poll so streaming tests end."""
    count = {"n": 0}

    def sleep(_seconds: float) -> None:
        count["n"] += 1
        if count["n"] >= polls:
            raise Stop

    return sleep


def run(reads: list[str | Exception], **kwargs: object) -> tuple[int | None, str]:
    out = io.StringIO()
    options: dict[str, object] = {
        "sender": None,
        "interval": 0,
        "once": False,
        "max_errors": 3,
        "sleep": stop_after(len(reads)),
    }
    options.update(kwargs)
    try:
        code: int | None = watch(scripted(reads), out=out, **options)  # type: ignore[arg-type]
    except Stop:
        code = None
    return code, out.getvalue()


def test_entry_first_lines_finds_headers_and_filters_by_sender() -> None:
    text = BASE + "[2026-12-04 21:00 — codex] no zone\n[2026-12-04 21:01 PST - agy] hyphen\n"
    assert entry_first_lines(text) == [
        AGY_1,
        CLAUDE_1,
        "[2026-12-04 21:00 — codex] no zone",
        "[2026-12-04 21:01 PST - agy] hyphen",
    ]
    assert entry_first_lines(text, "agy") == [AGY_1, "[2026-12-04 21:01 PST - agy] hyphen"]
    assert entry_first_lines("Post dated entries ([YYYY-MM-DD HH:MM PST — agy]).") == []


def test_new_entries_ignores_edits_and_deletions_of_old_entries() -> None:
    assert new_entries([AGY_1, CLAUDE_1], [CLAUDE_1, AGY_2]) == [AGY_2]
    assert new_entries([AGY_1], [AGY_1, AGY_1]) == [AGY_1]
    assert new_entries([AGY_1, CLAUDE_1], [AGY_1]) == []


def test_existing_entries_are_not_reported_and_new_ones_stream() -> None:
    code, out = run([BASE, BASE, BASE + AGY_2 + "\n"])
    assert code is None
    assert out.splitlines() == [AGY_2]


def test_sender_filter_skips_other_senders() -> None:
    later = BASE + "[2026-12-04 21:10 PST — claude] mine\n" + AGY_2 + "\n"
    _code, out = run([BASE, later], sender="agy")
    assert out.splitlines() == [AGY_2]


def test_once_exits_zero_after_first_new_entry() -> None:
    code, out = run([BASE, BASE, BASE + AGY_2 + "\n", BASE + AGY_2 + "\nx\n"], once=True)
    assert code == 0
    assert out.splitlines() == [AGY_2]


def test_first_read_failure_exits_one_immediately() -> None:
    code, out = run([RuntimeError("Google API error 404"), BASE], max_errors=3)
    assert code == 1
    assert "first read failed: Google API error 404" in out


def test_consecutive_failures_exit_one_but_a_success_resets_the_count() -> None:
    err = OSError("network down")
    code, out = run([BASE, err, err, BASE, err, err, err], max_errors=3)
    assert code == 1
    assert "3 reads in a row failed" in out
    assert "network down" in out


def test_cli_watch_builds_a_fresh_client_per_read(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[str | None] = []
    texts = iter([BASE, BASE + AGY_2 + "\n"])

    class FakeClient:
        def __init__(self, account: str | None = None) -> None:
            created.append(account)

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> None:
            pass

        def read_doc(self, _doc: str, *, tab_id: str | None = None) -> dict[str, str]:
            return {"text": next(texts)}

    monkeypatch.setattr(cli, "GoogleDocsClient", FakeClient)
    code = cli.main(["-a", "claude", "watch", "DOC", "--from", "agy", "--once", "--interval", "0"])
    assert code == 0
    assert created == ["claude", "claude"]


def test_cli_watch_returns_130_on_ctrl_c(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(*_a: object, **_kw: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "watch", interrupted)
    assert cli.main(["watch", "DOC"]) == 130
