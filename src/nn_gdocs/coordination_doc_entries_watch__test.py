from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Self

import pytest

from nn_gdocs import coordination_doc_entries_watch as watch_module
from nn_gdocs import nn_gdocs__cli as cli
from nn_gdocs.coordination_doc_entries_watch import WatchState, dated_entries, default_state_file_path, new_entries, watch

AGY_1 = "[2026-12-04 17:41 PST — agy] Sharp catches."
CLAUDE_1 = "[2026-12-04 17:58 PST — claude] PASS 2 COMPLETE."
AGY_2 = "[2026-12-04 20:26 PST — agy] ACTION COMPLETE."
BASE = f"# Scratchpad\nintro\n{AGY_1}\nbody line\n{CLAUDE_1}\nmore body\n"


@pytest.fixture(autouse=True)
def _isolated_state_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep every test's default watch state under tmp_path, never the real ~/.local/state."""
    state_dir = tmp_path / "watch-state"
    monkeypatch.setattr(watch_module, "DEFAULT_STATE_DIR", state_dir)
    return state_dir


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


def entry_texts(text: str, sender: str | None = None, recipient: str | None = None) -> list[str]:
    return [entry for _header, entry in dated_entries(text, sender, recipient)]


def test_dated_entries_finds_headers_and_filters_by_sender() -> None:
    text = BASE + "[2026-12-04 21:00 — codex] no zone\n### [2026-12-04 21:01 PST - agy] heading\n"
    assert entry_texts(text) == [
        f"{AGY_1}\nbody line",
        f"{CLAUDE_1}\nmore body",
        "[2026-12-04 21:00 — codex] no zone",
        "### [2026-12-04 21:01 PST - agy] heading",
    ]
    assert entry_texts(text, "agy") == [f"{AGY_1}\nbody line", "### [2026-12-04 21:01 PST - agy] heading"]
    assert dated_entries(text, "agy")[1][0] == "[2026-12-04 21:01 PST - agy]"
    assert entry_texts("Post dated entries ([YYYY-MM-DD HH:MM PST — agy]).") == []


def test_header_quoted_mid_line_is_not_an_entry() -> None:
    text = BASE + "Per [2026-12-04 22:30 PST — agy], fixed.\n" + "Per [2026-12-08 PST — agy], also quoted.\n"
    assert entry_texts(text, "agy") == [f"{AGY_1}\nbody line"]


def test_dated_entries_allows_optional_time_and_detects_repeated_same_day_headers() -> None:
    no_time_tz = "[2026-12-08 PST — claude] New round."
    no_time_bare = "[2026-12-08 — claude] Bare date."
    single_digit_hour = "[2026-12-08 6:00 PST — claude] Single-digit hour."
    second_same_day = "[2026-12-08 PST — claude] Follow-up in same day."
    text = f"{BASE}{no_time_tz}\n{no_time_bare}\n{single_digit_hour}\n"
    assert entry_texts(text, "claude") == [
        f"{CLAUDE_1}\nmore body",
        no_time_tz,
        no_time_bare,
        single_digit_hour,
    ]
    assert dated_entries(text, "claude")[1][0] == "[2026-12-08 PST — claude]"
    assert dated_entries(text, "claude")[2][0] == "[2026-12-08 — claude]"
    assert dated_entries(text, "claude")[3][0] == "[2026-12-08 6:00 PST — claude]"
    # Multiset diff catches a second same-day entry with the identical header (once settled).
    later = text + second_same_day + "\n"
    code, out = run([text, later, later], sender="claude", once=True)
    assert code == 0
    assert out.splitlines() == [second_same_day]


def test_headers_rendered_with_link_or_suggestion_prefix_are_entries() -> None:
    linked = "[[2026-12-04 22:40 PST — agy]](https://example.com) linked header"
    suggested = "[+SUGGESTED_INS:[2026-12-04 22:41 PST — agy] appended as a suggestion]"
    entries = dated_entries(f"{BASE}{linked}\n{suggested}\n", "agy")
    assert [header for header, _ in entries] == [
        "[2026-12-04 17:41 PST — agy]",
        "[2026-12-04 22:40 PST — agy]",
        "[2026-12-04 22:41 PST — agy]",
    ]


def test_once_prints_every_settled_entry_separated_by_blank_line() -> None:
    second = "[2026-12-04 20:30 PST — agy] second"
    later = BASE + AGY_2 + f"\n{second}\n"
    code, out = run([BASE, later, later], once=True)
    assert code == 0
    assert out == f"{AGY_2}\n\n{second}\n"


def test_new_entries_ignores_edits_and_deletions_of_old_entries() -> None:
    old = dated_entries(BASE)
    edited = dated_entries(BASE.replace("Sharp catches.", "Sharp catches, all fixed."))
    assert new_entries(old, edited) == []
    assert new_entries(old, dated_entries(f"{CLAUDE_1}\n{AGY_2}\n")) == dated_entries(AGY_2)
    assert new_entries(dated_entries(AGY_1), dated_entries(f"{AGY_1}\n{AGY_1}\n")) == dated_entries(AGY_1)


def test_editing_an_old_first_line_does_not_end_a_once_watch() -> None:
    edited = BASE.replace("Sharp catches.", "Sharp catches, all fixed.")
    with_new = edited + AGY_2 + "\n"
    code, out = run([BASE, edited, with_new, with_new], once=True)
    assert code == 0
    assert out.splitlines() == [AGY_2]


def test_existing_entries_are_not_reported_and_new_ones_stream() -> None:
    with_new = BASE + AGY_2 + "\n"
    code, out = run([BASE, BASE, with_new, with_new])
    assert code is None
    assert out.splitlines() == [AGY_2]


def test_sender_filter_skips_other_senders() -> None:
    later = BASE + "[2026-12-04 21:10 PST — claude] mine\n" + AGY_2 + "\n"
    _code, out = run([BASE, later, later], sender="agy")
    assert out.splitlines() == [AGY_2]


def test_once_exits_zero_after_first_settled_entry() -> None:
    with_new = BASE + AGY_2 + "\n"
    code, out = run([BASE, BASE, with_new, with_new, with_new + "x\n"], once=True)
    assert code == 0
    assert out.splitlines() == [AGY_2]


def test_first_read_failure_exits_one_immediately() -> None:
    code, out = run([RuntimeError("Google API error 404"), BASE], max_errors=3)
    assert code == 1
    assert "first read failed: Google API error 404" in out


def test_consecutive_failures_exit_one_but_a_success_resets_the_count() -> None:
    err = OSError("network down")
    reads: list[str | Exception] = [BASE, err, err, BASE, err, err, OSError("third in a row")]
    code, out = run(reads, max_errors=3)
    assert code == 1
    assert "3 reads in a row failed" in out
    assert "third in a row" in out


def test_type_errors_count_as_read_failures() -> None:
    code, out = run([BASE, TypeError("bad token file")], max_errors=1)
    assert code == 1
    assert "bad token file" in out


def test_multi_line_errors_print_as_one_line() -> None:
    code, out = run([RuntimeError("Google API error\n{\n  'status': 500\n}")])
    assert code == 1
    assert len(out.splitlines()) == 1
    assert "Google API error { 'status': 500 }" in out


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--interval", "-1"], "--interval must be"),
        (["--interval", "nan"], "--interval must be"),
        (["--max-errors", "0"], "--max-errors must be"),
    ],
)
def test_cli_watch_rejects_bad_interval_and_max_errors(flags: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.run_nn_gdocs_cli(["watch", "DOC", *flags]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("nn-gdocs: ")
    assert message in captured.err
    assert json.loads(captured.out)["output_state"] == "error"


def test_cli_watch_builds_a_fresh_client_per_read(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[str | None] = []
    with_new = BASE + AGY_2 + "\n"
    texts = iter([BASE, with_new, with_new])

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
    code = cli.run_nn_gdocs_cli(["-a", "claude", "watch", "DOC", "--from", "agy", "--once", "--interval", "0"])
    assert code == 0
    assert created == ["claude", "claude", "claude"]


def test_cli_watch_returns_130_on_ctrl_c(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(*_a: object, **_kw: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "watch", interrupted)
    assert cli.run_nn_gdocs_cli(["watch", "DOC"]) == 130


def test_addressed_headers_unicode_and_ascii_arrows_and_multiple_recipients() -> None:
    to_agy = "[2026-12-08 09:37 PST — claude → agy] Direct to agy."
    to_both_unicode = "[2026-12-08 09:38 PST — claude → agy, codex] For both peers."
    to_both_ascii = "[2026-12-08 09:39 PST — codex -> agy, claude] ASCII arrow to two."
    to_codex_only = "[2026-12-08 09:40 PST — claude -> codex] Only codex."
    no_arrow = "[2026-12-08 09:41 PST — claude] Legacy unaddressed entry."
    quoted_mid_line = "Per [2026-12-08 09:42 PST — claude → agy], already handled."

    text = f"{BASE}\n{to_agy}\n{to_both_unicode}\n{to_both_ascii}\n{to_codex_only}\n{no_arrow}\n{quoted_mid_line}\n"

    # --to agy matches entries addressed to agy (single or multi-recipient, → or ->),
    # ignores unaddressed entries, entries for other recipients, and mid-line quoted headers.
    assert entry_texts(text, recipient="agy") == [to_agy, to_both_unicode, to_both_ascii]
    assert entry_texts(text, recipient="codex") == [to_both_unicode, to_codex_only]
    assert entry_texts(text, recipient="claude") == [to_both_ascii]
    # Exact recipient match only (no substring false positives).
    assert entry_texts(text, recipient="ag") == []

    # --from keeps working across both addressed and unaddressed headers.
    assert entry_texts(text, sender="claude") == [
        f"{CLAUDE_1}\nmore body",
        to_agy,
        to_both_unicode,
        to_codex_only,
        f"{no_arrow}\n{quoted_mid_line}",
    ]
    # Combining --from and --to applies both filters.
    assert entry_texts(text, sender="claude", recipient="agy") == [to_agy, to_both_unicode]
    assert entry_texts(text, sender="codex", recipient="agy") == [to_both_ascii]


def test_recipient_and_sender_matching_are_case_insensitive_and_skip_self_sent() -> None:
    mixed_case = "[2026-12-08 09:51 PST — Claude → Codex, AGY] Case-insensitive match."
    self_sent = "[2026-12-08 09:52 PST — agy → agy, claude] Self-addressed should not wake agy."
    self_sent_mixed = "[2026-12-08 09:53 PST — Codex -> codex, agy] Mixed-case self-send."
    text = f"{BASE}\n{mixed_case}\n{self_sent}\n{self_sent_mixed}\n"

    assert entry_texts(text, recipient="codex") == [mixed_case]
    assert entry_texts(text, recipient="agy") == [mixed_case, self_sent_mixed]
    assert entry_texts(text, recipient="claude") == [self_sent]
    # --from is also case-insensitive across addressed and unaddressed entries.
    assert entry_texts(text, sender="CLAUDE") == [f"{CLAUDE_1}\nmore body", mixed_case]
    assert entry_texts(text, sender="codex") == [self_sent_mixed]
    assert entry_texts(text, sender="AGY") == [f"{AGY_1}\nbody line", self_sent]


def test_watch_emits_full_multiline_body_starting_on_next_line_and_stops_at_next_header() -> None:
    bare_header_entry = "[2026-12-08 10:40 PST — claude → nn-leader]\nClosing note from the outgoing claude session.\n\nSecond paragraph of closing note."
    unrelated_below = "[2026-12-08 10:41 PST — codex → agy]\nUnrelated message that must not bleed into nn-leader's entry."
    later = f"{BASE}\n{bare_header_entry}\n\n{unrelated_below}\n"

    code, out = run([BASE, later, later], recipient="nn-leader", once=True)
    assert code == 0
    assert out == bare_header_entry + "\n"

    # Editing the body of an already-seen multi-line entry must not re-wake watch.
    edited = later.replace("Second paragraph", "Edited second paragraph")
    code2, out2 = run([later, edited, edited], recipient="nn-leader", once=True)
    assert code2 is None
    assert out2 == ""


def test_watch_holds_in_progress_entry_until_two_identical_polls() -> None:
    header = "[2026-12-08 10:44 PST — claude → agy]"
    poll_1 = f"{BASE}\n{header}\n"
    poll_2 = f"{BASE}\n{header}\nFirst paragraph.\n"
    poll_3 = f"{BASE}\n{header}\nFirst paragraph.\nSecond paragraph.\n"
    # Entry changes on polls 1 -> 2 -> 3, then settles on poll 4: emitted once, in full.
    code, out = run([BASE, poll_1, poll_2, poll_3, poll_3], recipient="agy", once=True)
    assert code == 0
    assert out == f"{header}\nFirst paragraph.\nSecond paragraph.\n"


def test_watch_reports_entry_deleted_and_reposted_with_same_header() -> None:
    reposted = "[2026-12-08 11:10 PST — nn-leader → agy] Corrected body."
    original = "[2026-12-08 11:10 PST — nn-leader → agy] Original body."
    with_original = f"{BASE}\n{original}\n"
    without_original = BASE
    with_reposted = f"{BASE}\n{reposted}\n"

    # Entry existed in initial baseline, is deleted, then reposted with the same header:
    # baseline tracks current minus pending, so the repost settles and is emitted.
    code, out = run(
        [with_original, without_original, with_reposted, with_reposted],
        recipient="agy",
        once=True,
    )
    assert code == 0
    assert out == f"{reposted}\n"


def test_watch_deletion_during_pending_entry_preserves_pending_and_reposted_entries() -> None:
    first = "[2026-12-08 11:11 PST — nn-leader → agy] First."
    second = "[2026-12-08 11:12 PST — nn-leader → agy] Second."
    first_reposted = "[2026-12-08 11:11 PST — nn-leader → agy] First reposted."

    poll_0 = f"{BASE}\n{first}\n"
    poll_1 = f"{BASE}\n{second}\n"  # first deleted while second arrives (pending)
    poll_2 = f"{BASE}\n{second}\n{first_reposted}\n"  # second settles, first reposted (pending)
    poll_3 = poll_2  # first_reposted settles

    code, out = run([poll_0, poll_1, poll_2, poll_3], recipient="agy", once=False)
    assert code is None
    assert out == f"{second}\n\n{first_reposted}\n"


@pytest.mark.parametrize(
    ("glitched_poll", "label"),
    [
        ("", "transient_empty_read"),
        (BASE, "truncated_read"),
        (
            f"{BASE}\n[-SUGGESTED_DEL:[2026-12-08 11:20 PST — nn-leader → agy] Old entry.]\n",
            "suggested_deletion_then_rejected",
        ),
        (
            f"{BASE}\n[2026-12-08 [-SUGGESTED_DEL:11:20][+SUGGESTED_INS:11:21] PST — nn-leader → agy] Old entry.\n",
            "suggested_edit_inside_header_then_rejected",
        ),
    ],
)
def test_watch_tombstones_prevent_spurious_rewake_when_seen_entry_returns_unchanged(glitched_poll: str, label: str) -> None:
    seen = "[2026-12-08 11:20 PST — nn-leader → agy] Old entry."
    normal = f"{BASE}\n{seen}\n"
    # Poll 0: normal; Poll 1: glitched/suggested so `seen` disappears; Polls 2-3: `seen` returns unchanged.
    code, out = run([normal, glitched_poll, normal, normal], recipient="agy", once=False)
    assert code is None, label
    assert out == "", label


def test_watch_multi_recipient_header_with_body_on_next_line_wakes_each_recipient() -> None:
    entry = "[2026-12-08 10:45 PST — claude → agy, nn-leader]\nBody starts on the line after a multi-recipient header."
    later = f"{BASE}\n{entry}\n"
    for target in ("agy", "nn-leader"):
        code, out = run([BASE, later, later], recipient=target, once=True)
        assert code == 0
        assert out == entry + "\n"


def test_watch_with_recipient_wakes_only_on_directly_addressed_entries() -> None:
    unaddressed = "[2026-12-08 09:45 PST — claude] Broadcast without arrow."
    for_codex = "[2026-12-08 09:46 PST — claude → codex] For codex only."
    for_agy_and_codex = "[2026-12-08 09:47 PST — codex -> agy, claude] Wake agy."

    step1 = BASE + unaddressed + "\n" + for_codex + "\n"
    step2 = step1 + for_agy_and_codex + "\n"

    code, out = run([BASE, step1, step2, step2], recipient="agy", once=True)
    assert code == 0
    assert out.splitlines() == [for_agy_and_codex]


def test_cli_watch_to_flag_filters_by_recipient_and_rejects_empty(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.run_nn_gdocs_cli(["watch", "DOC", "--to", "   "]) == 2
    captured = capsys.readouterr()
    assert "--to must not be empty" in captured.err
    assert json.loads(captured.out)["output_state"] == "error"

    to_agy = "[2026-12-08 09:50 PST — claude → agy] Ping agy."
    to_codex = "[2026-12-08 09:49 PST — claude → codex] Ping codex."
    with_agy = BASE + to_codex + "\n" + to_agy + "\n"
    texts = iter([BASE, BASE + to_codex + "\n", with_agy, with_agy])

    class FakeClient:
        def __init__(self, account: str | None = None) -> None:
            self.account = account

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> None:
            pass

        def read_doc(self, _doc: str, *, tab_id: str | None = None) -> dict[str, str]:
            return {"text": next(texts)}

    monkeypatch.setattr(cli, "GoogleDocsClient", FakeClient)
    code = cli.run_nn_gdocs_cli(["-a", "agy", "watch", "DOC", "--to", "agy", "--once", "--interval", "0"])
    assert code == 0
    assert capsys.readouterr().out.splitlines() == [to_agy]


TO_ME_1 = "[2026-12-08 18:24 PST — maintenance-manager → agy] Please review PR 50."
TO_ME_2 = "[2026-12-08 18:24 PST — prose-review-manager → agy, nn-leader] Please review PR 54."
TO_ME_3 = "[2026-12-08 18:30 PST — tools-manager → agy] Please review PR 58."
SCOPE: dict[str, str | None] = {"doc": "DOC", "tab": None, "from": None, "to": "agy"}


def _state(tmp_path: Path, scope: dict[str, str | None] = SCOPE) -> WatchState:
    return WatchState(tmp_path / "state.json", scope)


def test_restart_between_two_entries_20s_apart_delivers_both(tmp_path: Path) -> None:
    one = f"{BASE}{TO_ME_1}\n"
    both = f"{one}{TO_ME_2}\n"
    # Run 1: the first entry settles on the poll where the second (posted ~20 s later) first appears.
    code, out = run([BASE, one, both], once=True, recipient="agy", state=_state(tmp_path))
    assert (code, out) == (0, TO_ME_1 + "\n")
    # Run 2 (the restart): the second entry, still settling when run 1 exited, is delivered.
    code, out = run([both, both], once=True, recipient="agy", state=_state(tmp_path))
    assert (code, out) == (0, TO_ME_2 + "\n")


def test_entry_posted_while_no_watch_runs_is_delivered_on_restart(tmp_path: Path) -> None:
    one = f"{BASE}{TO_ME_1}\n"
    assert run([BASE, one, one], once=True, recipient="agy", state=_state(tmp_path))[0] == 0
    gap = f"{one}{TO_ME_3}\n"
    assert run([gap, gap], once=True, recipient="agy", state=_state(tmp_path)) == (0, TO_ME_3 + "\n")


def test_without_a_state_file_the_first_run_baselines_silently_and_saves(tmp_path: Path) -> None:
    text = f"{BASE}{TO_ME_1}\n"
    assert run([text, text], recipient="agy", state=_state(tmp_path)) == (None, "")
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["scope"] == SCOPE
    assert [header for header, _sha in saved["seen"]] == ["[2026-12-08 18:24 PST — maintenance-manager → agy]"]


def test_no_state_keeps_the_old_fresh_baseline_behaviour() -> None:
    one = f"{BASE}{TO_ME_1}\n"
    both = f"{one}{TO_ME_2}\n"
    assert run([BASE, one, both], once=True, recipient="agy")[1] == TO_ME_1 + "\n"
    assert run([both, both], recipient="agy") == (None, "")


def test_saved_entry_missing_from_a_truncated_first_read_returns_silently(tmp_path: Path) -> None:
    one = f"{BASE}{TO_ME_1}\n"
    assert run([one, one], recipient="agy", state=_state(tmp_path)) == (None, "")
    assert run([BASE, one, one], recipient="agy", state=_state(tmp_path)) == (None, "")


def test_first_read_failure_with_saved_state_exits_one(tmp_path: Path) -> None:
    text = f"{BASE}{TO_ME_1}\n"
    run([text], recipient="agy", state=_state(tmp_path))
    code, out = run([RuntimeError("bad login")], recipient="agy", state=_state(tmp_path))
    assert code == 1
    assert "first read failed" in out


def test_state_file_for_another_watch_or_corrupt_is_refused(tmp_path: Path) -> None:
    run([BASE], recipient="agy", state=_state(tmp_path))
    with pytest.raises(ValueError, match="belongs to watch"):
        run([BASE], recipient="codex", state=_state(tmp_path, {**SCOPE, "to": "codex"}))
    (tmp_path / "state.json").write_text("{not json")
    with pytest.raises(ValueError, match="invalid JSON"):
        run([BASE], recipient="agy", state=_state(tmp_path))
    (tmp_path / "state.json").write_text(json.dumps({"version": 1, "scope": SCOPE, "seen": [["h"]]}))
    with pytest.raises(ValueError, match="header, sha256"):
        run([BASE], recipient="agy", state=_state(tmp_path))


def test_default_state_paths_differ_by_recipient_sender_and_tab(_isolated_state_dir: Path) -> None:
    paths = {
        default_state_file_path("DOC", None, None, "agy"),
        default_state_file_path("DOC", None, None, "codex"),
        default_state_file_path("DOC", None, "agy", None),
        default_state_file_path("DOC", "t.1", None, "agy"),
    }
    assert len(paths) == 4
    assert all(p.parent == _isolated_state_dir for p in paths)


def _fake_client(texts: list[str]) -> type:
    queue = iter(texts)

    class FakeClient:
        def __init__(self, account: str | None = None) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> None:
            pass

        def read_doc(self, _doc: str, *, tab_id: str | None = None) -> dict[str, str]:
            text = next(queue, None)
            if text is None:
                raise RuntimeError("no more scripted reads")
            return {"text": text}

    return FakeClient


def test_cli_watch_resumes_from_the_default_state_file(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], _isolated_state_dir: Path) -> None:
    one = f"{BASE}{TO_ME_1}\n"
    both = f"{one}{TO_ME_2}\n"
    argv = ["-a", "claude", "watch", "https://docs.google.com/document/d/DOC123/edit", "--to", "agy", "--once", "--interval", "0"]
    monkeypatch.setattr(cli, "GoogleDocsClient", _fake_client([BASE, one, both]))
    assert cli.run_nn_gdocs_cli(argv) == 0
    monkeypatch.setattr(cli, "GoogleDocsClient", _fake_client([both, both]))
    assert cli.run_nn_gdocs_cli(argv) == 0
    assert capsys.readouterr().out == TO_ME_1 + "\n" + TO_ME_2 + "\n"
    assert [p.name for p in _isolated_state_dir.iterdir()] == ["DOC123__tab-__from-__to-agy.json"]


def test_cli_watch_no_state_file_writes_nothing_and_both_flags_are_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], _isolated_state_dir: Path
) -> None:
    text = f"{BASE}{TO_ME_1}\n"
    monkeypatch.setattr(cli, "GoogleDocsClient", _fake_client([text, f"{text}{TO_ME_2}\n", f"{text}{TO_ME_2}\n"]))
    assert cli.run_nn_gdocs_cli(["watch", "DOC", "--to", "agy", "--once", "--interval", "0", "--no-state-file"]) == 0
    assert not _isolated_state_dir.exists()
    capsys.readouterr()
    code = cli.run_nn_gdocs_cli(["watch", "DOC", "--state-file", "x.json", "--no-state-file"])
    assert code == 2
    assert "Cannot pass both" in capsys.readouterr().out


def test_cli_watch_keeps_separate_state_for_url_tabs(monkeypatch: pytest.MonkeyPatch, _isolated_state_dir: Path) -> None:
    text = f"{BASE}{TO_ME_1}\n"
    for tab in ("t.a", "t.b"):
        monkeypatch.setattr(cli, "GoogleDocsClient", _fake_client([text]))
        url = f"https://docs.google.com/document/d/DOC123/edit?tab={tab}"
        assert cli.run_nn_gdocs_cli(["watch", url, "--to", "agy", "--interval", "0", "--max-errors", "1"]) == 1
    names = sorted(p.name for p in _isolated_state_dir.iterdir())
    assert names == ["DOC123__tab-t.a__from-__to-agy.json", "DOC123__tab-t.b__from-__to-agy.json"]
