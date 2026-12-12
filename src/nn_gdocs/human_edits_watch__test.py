"""Tests for ``human-edits-watch`` (real-time human edit, answer, suggestion, and comment monitor)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from nn_gdocs import nn_gdocs__cli as cli
from nn_gdocs import nn_gdocs_mcp_server as mcp_mod
from nn_gdocs.google_docs_client import GoogleDocsClient
from nn_gdocs.human_edits_watch import (
    IgnoredAccounts,
    parse_doc_snapshot,
    resolve_ignored_accounts,
    watch_human_edits,
)


def _para(text: str, *, bold: bool = False, style: str = "NORMAL_TEXT", ins_id: str | None = None, del_id: str | None = None) -> dict[str, Any]:
    run: dict[str, Any] = {"content": text + "\n"}
    if bold:
        run["textStyle"] = {"bold": True}
    if ins_id:
        run["suggestedInsertionIds"] = [ins_id]
    if del_id:
        run["suggestedDeletionIds"] = [del_id]
    return {
        "paragraph": {
            "paragraphStyle": {"namedStyleType": style},
            "elements": [{"textRun": run}],
        }
    }


def _user_tasks_doc(
    *,
    all_yes: str = "",
    ans1: str = "",
    ans2: str = "",
    ans3: str = "",
    title1: str = "Task: merge three approved PRs",
    include_item2: bool = True,
    extra_prose: str | None = None,
    trailing_note: str | None = None,
    suggestion_threads: list[dict[str, Any]] | None = None,
    extra_elements: list[dict[str, Any]] | None = None,
    rev: str = "rev-1",
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        _para("Index: NN Working Docs · Owner: nn-leader · Status: #placeholder · #edit"),
        {"paragraph": {"elements": [{"horizontalRule": {}}, {"textRun": {"content": "\n"}}]}},
    ]
    if extra_prose:
        content.append(_para(extra_prose))
    content.extend(
        [
            _para('All yes: writing "all yes" here accepts our recommendations.'),
            _para(f"Answer: {all_yes}".rstrip()),
            _para("1. Merging and GitHub", style="HEADING_2"),
            _para(title1, bold=True),
            _para("PRs 20, 22, 21 are approved and green."),
            _para(f"Answer: {ans1}".rstrip()),
        ]
    )
    if include_item2:
        content.extend(
            [
                _para("Question: OK to draft the merge process HLD?", bold=True),
                _para("Recommendation: nn-leader drafts NN Merge__hld."),
                _para(f"Answer: {ans2}".rstrip()),
            ]
        )
    content.extend(
        [
            _para("Suggestion: retire old User Tasks doc", bold=True),
            _para("Recommendation: yes."),
            _para(f"Answer: {ans3}".rstrip()),
        ]
    )
    if trailing_note:
        content.append(_para(trailing_note))
    if extra_elements:
        content.extend(extra_elements)

    doc: dict[str, Any] = {
        "documentId": "DOC_USER_TASKS",
        "title": "NN User Tasks",
        "revisionId": rev,
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Tab 1"},
                "documentTab": {"body": {"content": content}},
            }
        ],
    }
    if suggestion_threads is not None:
        doc["suggestions"] = suggestion_threads
    return doc


def _agent_ignores() -> IgnoredAccounts:
    return IgnoredAccounts(
        emails=frozenset({"agent-alpha@example.com", "agent-beta@example.com", "agent-gamma@example.com"}),
        display_names=frozenset({"agent alpha", "agent beta", "agent gamma"}),
        user_ids=frozenset({"users/agent-beta", "users/agent-alpha"}),
        permission_ids=frozenset({"perm-agent-beta", "perm-agent-alpha"}),
    )


def _human_user() -> dict[str, Any]:
    return {"display_name": "Human Reviewer", "email": "human@example.com", "permission_id": "perm-human"}


def _agent_user() -> dict[str, Any]:
    return {"display_name": "Agent Beta", "email": "agent-beta@example.com", "permission_id": "perm-agent-beta"}


def _run_timeline(
    steps: list[dict[str, Any]],
    *,
    init_doc: dict[str, Any],
    init_user: dict[str, Any] | None = None,
    init_comments: list[dict[str, Any]] | None = None,
    interval: float = 10.0,
    quiet_seconds: float = 60.0,
    settle_seconds: float = 180.0,
    max_errors: int = 10,
    once: bool = False,
    include_unsettled: bool = False,
    state_file: Path | None = None,
    on_read: Any | None = None,
) -> tuple[int, list[dict[str, Any]], str]:
    """Drive ``watch_human_edits`` deterministically over a scripted timeline."""
    clock = [0.0]
    step_idx = [-1]
    reads = [0]
    current_state: dict[str, Any] = {
        "version": "1",
        "user": init_user or _agent_user(),
        "doc": init_doc,
        "comments": list(init_comments or []),
        "probe_error": None,
        "read_error": None,
    }

    class _StopTimeline(BaseException):
        pass

    def fake_sleep(dt: float) -> None:
        clock[0] += dt
        step_idx[0] += 1
        if step_idx[0] >= len(steps):
            raise _StopTimeline
        st = steps[step_idx[0]]
        if "at" in st:
            clock[0] = float(st["at"])
        for k in ("version", "user", "doc", "comments", "probe_error", "read_error"):
            if k in st:
                current_state[k] = st[k]
        if "probe_error" not in st:
            current_state["probe_error"] = None
        if "read_error" not in st:
            current_state["read_error"] = None

    def probe_version() -> dict[str, Any]:
        if current_state["probe_error"] is not None:
            raise current_state["probe_error"]
        return {
            "document_id": "DOC_USER_TASKS",
            "version": current_state["version"],
            "modified_time": "2026-12-08T22:00:00Z",
            "last_modifying_user": current_state["user"],
        }

    def list_comments(_since: str | None) -> list[dict[str, Any]]:
        if current_state["probe_error"] is not None:
            raise current_state["probe_error"]
        return list(current_state["comments"])

    def read_raw_doc() -> dict[str, Any]:
        reads[0] += 1
        if on_read is not None:
            on_read(reads[0], current_state)
        if current_state["read_error"] is not None:
            raise current_state["read_error"]
        override = current_state.pop("_override_return_doc", None)
        return override if override is not None else current_state["doc"]

    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc = 0
    try:
        rc = watch_human_edits(
            probe_version=probe_version,
            list_comments=list_comments,
            read_raw_doc=read_raw_doc,
            ignored_accounts=_agent_ignores(),
            interval=interval,
            quiet_seconds=quiet_seconds,
            settle_seconds=settle_seconds,
            max_errors=max_errors,
            once=once,
            include_unsettled=include_unsettled,
            state_file=state_file,
            out=out_buf,
            err=err_buf,
            sleep=fake_sleep,
            now=lambda: clock[0],
        )
    except _StopTimeline:
        rc = 0

    events = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    return rc, events, err_buf.getvalue()


def test_parse_doc_snapshot_scopes_answers_to_answer_paragraph_and_excludes_trailing_notes() -> None:
    # Soft line breaks (\v) inside an Answer: paragraph stay part of the answer,
    # while separate paragraphs below an Answer: line (e.g. an agent footer note)
    # are NEVER joined onto the answer.
    doc = _user_tasks_doc(all_yes="all yes", ans1="Y\u000bSecond line via Shift+Enter", ans2="", ans3="", trailing_note="Agent footer note at end of doc")
    snap = parse_doc_snapshot(doc)
    assert [(a.item_title, a.text) for a in snap.answers] == [
        ("All yes", "all yes"),
        ("Task: merge three approved PRs", "Y\nSecond line via Shift+Enter"),
        ("Question: OK to draft the merge process HLD?", ""),
        ("Suggestion: retire old User Tasks doc", ""),
    ]
    assert "Agent footer note at end of doc" in snap.non_answer_lines


def test_mid_answer_typing_waits_for_settle_seconds_and_emits_final_text_once() -> None:
    init = _user_tasks_doc()
    partial = _user_tasks_doc(ans1="Y as a stopgap, ")
    final = _user_tasks_doc(ans1="Y as a stopgap, ask agent")

    rc, events, _ = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _human_user(), "doc": partial},
            {"at": 70.0},
            {"at": 90.0, "version": "3", "user": _human_user(), "doc": final},
            {"at": 150.0},
            {"at": 260.0},
            {"at": 270.0},
            {"at": 300.0},
        ],
        init_doc=init,
    )
    assert rc == 0
    assert len(events) == 1
    ev = events[0]
    assert ev["kind"] == "answer"
    assert ev["item_title"] == "Task: merge three approved PRs"
    assert ev["answer"] == "Y as a stopgap, ask agent"
    assert ev["settled"] is True
    assert ev["settle_reason"] == "quiet_timeout"


def test_settled_rule_per_answer_timestamps_prevent_premature_settling_of_earlier_half_typed_answer() -> None:
    # Scenario 4b: Human finishes Item 3 first, then starts half-typing Item 1 above it and pauses 61s.
    # Item 1 MUST NOT settle via later_answer because Item 3 changed BEFORE Item 1!
    init = _user_tasks_doc()
    item3_done = _user_tasks_doc(ans3="Done")
    item1_half = _user_tasks_doc(ans1="I think we sh", ans3="Done")

    rc, events, _ = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _human_user(), "doc": item3_done},
            {"at": 30.0, "version": "3", "user": _human_user(), "doc": item1_half},
            {"at": 95.0},
            {"at": 120.0},
        ],
        init_doc=init,
    )
    assert rc == 0
    assert events == []

    # Conversely, typing Item 2 strictly AFTER Item 1 settles Item 1 via later_answer,
    # while a pre-existing baseline Item 3 does NOT settle Item 1.
    init_with_old = _user_tasks_doc(ans3="pre-existing yesterday answer")
    only_item1 = _user_tasks_doc(ans1="Y on item 1", ans3="pre-existing yesterday answer")
    item1_and_item2 = _user_tasks_doc(ans1="Y on item 1", ans2="Y on item 2", ans3="pre-existing yesterday answer")
    rc2, events2, _ = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _human_user(), "doc": only_item1},
            {"at": 70.0},
            {"at": 80.0, "version": "3", "user": _human_user(), "doc": item1_and_item2},
            {"at": 260.0},
        ],
        init_doc=init_with_old,
    )
    assert rc2 == 0
    assert len(events2) == 2
    assert events2[0]["answer"] == "Y on item 1"
    assert events2[0]["settle_reason"] == "later_answer"
    assert events2[1]["answer"] == "Y on item 2"
    assert events2[1]["settle_reason"] == "quiet_timeout"


def test_concurrent_human_and_agent_edits_never_lose_human_answer_or_attribute_agent_edits() -> None:
    init = _user_tasks_doc()

    # Case A (Scenario 6): Human edits Item 1 and agent edits in the SAME poll window (version 1 -> 3, last modifier = agent).
    # Must NOT be swallowed as a clean agent edit!
    both_in_window = _user_tasks_doc(ans1="Yes please")
    rc_a, ev_a, _ = _run_timeline(
        [
            {"at": 10.0, "version": "3", "user": _agent_user(), "doc": both_in_window},
            {"at": 200.0},
        ],
        init_doc=init,
    )
    assert rc_a == 0
    assert len(ev_a) == 1
    assert ev_a[0]["kind"] == "answer"
    assert ev_a[0]["answer"] == "Yes please"

    # Case B (Scenario 6b): Human edits between agent-bump probe and agent refresh read.
    def inject_human_during_read(read_num: int, state: dict[str, Any]) -> None:
        if read_num == 2:
            state["doc"] = _user_tasks_doc(ans1="Yes", ans3="agent")
            state["version"] = "3"
            state["user"] = _human_user()

    rc_b, ev_b, _ = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _agent_user(), "doc": _user_tasks_doc(ans3="agent")},
            {"at": 200.0},
        ],
        init_doc=init,
        on_read=inject_human_during_read,
    )
    assert rc_b == 0
    assert any(e["kind"] == "answer" and e["answer"] == "Yes" for e in ev_b)

    # Case B2 (post-read race): read_raw_doc() returns v2 (agent edit only), THEN human saves v3
    # BEFORE after_meta = probe_version() runs! Watcher MUST keep last_version=v2 so the next tick
    # re-reads v3 and emits the human's answer instead of losing it!
    def read_returns_v2_then_human_saves_v3(read_num: int, state: dict[str, Any]) -> None:
        if read_num == 2:
            # Return v2 doc on this read, while mutating live state to v3 for the post-read probe!
            v2_doc = state["doc"]
            state["doc"] = _user_tasks_doc(ans1="Saved after read")
            state["version"] = "3"
            state["user"] = _human_user()
            state["_override_return_doc"] = v2_doc

    rc_b2, ev_b2, _ = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _agent_user(), "doc": _user_tasks_doc(extra_prose="agent edit")},
            {"at": 20.0},
            {"at": 210.0},
        ],
        init_doc=init,
        on_read=read_returns_v2_then_human_saves_v3,
    )
    assert rc_b2 == 0
    assert any(e["kind"] == "answer" and e["answer"] == "Saved after read" for e in ev_b2)

    # Case C (Scenario 5b): Clean agent prose edit (delta=1, post-read version unchanged)
    # while human answer is pending must NOT attribute agent prose to human.
    human_only = _user_tasks_doc(ans1="Yes")
    human_plus_agent_prose = _user_tasks_doc(ans1="Yes", extra_prose="agent status note")
    rc_c, ev_c, _ = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _human_user(), "doc": human_only},
            {"at": 20.0, "version": "3", "user": _agent_user(), "doc": human_plus_agent_prose},
            {"at": 200.0},
        ],
        init_doc=init,
    )
    assert rc_c == 0
    assert len(ev_c) == 1
    assert ev_c[0]["kind"] == "answer"
    assert ev_c[0]["answer"] == "Yes"
    assert ev_c[0]["settle_reason"] == "quiet_timeout"

    # Case D (Drive coalescing): Human types an Answer: and agent adds prose in the same ~15s window,
    # coalesced by Google Drive into a SINGLE +1 version bump attributed to the agent!
    # Agent prose is silently absorbed, while the Answer: is NEVER swallowed and is tagged coalesced_with_agent_edit=True.
    coalesced = _user_tasks_doc(ans1="Yes even when coalesced", extra_prose="agent housekeeping")
    rc_d, ev_d, _ = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _agent_user(), "doc": coalesced},
            {"at": 200.0},
        ],
        init_doc=init,
    )
    assert rc_d == 0
    assert len(ev_d) == 1
    assert ev_d[0]["kind"] == "answer"
    assert ev_d[0]["answer"] == "Yes even when coalesced"
    assert ev_d[0]["coalesced_with_agent_edit"] is True


def test_retraction_retype_updated_flag_and_title_edit_stability() -> None:
    init = _user_tasks_doc()
    v1 = _user_tasks_doc(ans1="No")
    cleared = _user_tasks_doc(ans1="")
    retyped = _user_tasks_doc(ans1="No")
    updated = _user_tasks_doc(ans1="Actually yes")
    renamed_title = _user_tasks_doc(ans1="Actually yes", title1="Task: merge three approved PRs (edited title)")

    rc, events, _ = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _human_user(), "doc": v1},
            {"at": 200.0},  # emits "No"
            {"at": 220.0, "version": "3", "user": _human_user(), "doc": cleared},
            {"at": 240.0, "version": "4", "user": _human_user(), "doc": retyped},
            {"at": 430.0},  # re-emits "No" after retraction
            {"at": 450.0, "version": "5", "user": _human_user(), "doc": updated},
            {"at": 640.0},  # emits updated "Actually yes"
            # Editing the item title while body + answer stay identical must NOT re-emit the answer.
            {"at": 660.0, "version": "6", "user": _agent_user(), "doc": renamed_title},
            {"at": 860.0},
        ],
        init_doc=init,
    )
    assert rc == 0
    answers = [e for e in events if e["kind"] == "answer"]
    assert len(answers) == 3
    assert answers[0]["answer"] == "No"
    assert answers[1]["answer"] == "No"
    assert answers[2]["answer"] == "Actually yes"
    assert answers[2]["updated"] is True
    assert answers[2]["previous_answer"] == "No"


def test_state_file_persists_pending_answers_across_once_restart(tmp_path: Path) -> None:
    state_file = tmp_path / "watch-state.json"
    init = _user_tasks_doc()
    step1 = _user_tasks_doc(ans1="A1")
    step2 = _user_tasks_doc(ans1="A1", ans2="A2")

    # Run 1 with once=True: Item 1 settles via later_answer when Item 2 is typed -> exits 0 while Item 2 is still pending.
    rc1, ev1, _ = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _human_user(), "doc": step1},
            {"at": 20.0, "version": "3", "user": _human_user(), "doc": step2},
        ],
        init_doc=init,
        once=True,
        state_file=state_file,
    )
    assert rc1 == 0
    assert len(ev1) == 1
    assert ev1[0]["answer"] == "A1"
    assert ev1[0]["settle_reason"] == "later_answer"
    assert state_file.exists()

    # Corrupt, wrong-doc, or bad-nested-type state file MUST fail loudly with exit 2 (per NN Tool Writing__runbook §3)!
    corrupt_state = tmp_path / "corrupt-state.json"
    corrupt_state.write_text("{corrupt json", encoding="utf-8")
    rc_corrupt, ev_corrupt, err_corrupt = _run_timeline([], init_doc=init, state_file=corrupt_state)
    assert rc_corrupt == 2
    assert len(ev_corrupt) == 1 and ev_corrupt[0]["kind"] == "error"
    assert "Corrupt watch state file" in ev_corrupt[0]["reasons"][0]
    assert err_corrupt.startswith("nn-gdocs: ")

    wrong_doc_state = tmp_path / "wrong-doc-state.json"
    wrong_doc_state.write_text(json.dumps({"document_id": "OTHER_DOC", "emitted_answers": {}, "tracked_comments": {}}), encoding="utf-8")
    rc_wrong, ev_wrong, _ = _run_timeline([], init_doc=init, state_file=wrong_doc_state)
    assert rc_wrong == 2
    assert "belongs to document" in ev_wrong[0]["reasons"][0]

    bad_nested_shas = tmp_path / "bad-shas-state.json"
    bad_nested_shas.write_text(
        json.dumps({"document_id": "DOC_USER_TASKS", "emitted_answers": {}, "tracked_comments": {}, "answer_body_shas": []}), encoding="utf-8"
    )
    rc_shas, ev_shas, _ = _run_timeline([], init_doc=init, state_file=bad_nested_shas)
    assert rc_shas == 2
    assert "answer_body_shas" in ev_shas[0]["reasons"][0]

    bad_nested_replies = tmp_path / "bad-replies-state.json"
    bad_nested_replies.write_text(
        json.dumps({"document_id": "DOC_USER_TASKS", "emitted_answers": {}, "tracked_comments": {"c1": {"replies": []}}}),
        encoding="utf-8",
    )
    rc_rep, ev_rep, _ = _run_timeline([], init_doc=init, state_file=bad_nested_replies)
    assert rc_rep == 2
    assert "replies" in ev_rep[0]["reasons"][0]

    # Run 2 restarts on the resulting doc with the same state_file -> MUST emit Item 2 ("A2"), NOT swallow it!
    rc2, ev2, _ = _run_timeline(
        [
            {"at": 190.0},
        ],
        init_doc=step2,
        once=True,
        state_file=state_file,
    )
    assert rc2 == 0
    assert len(ev2) == 1
    assert ev2[0]["answer"] == "A2"
    assert ev2[0]["settle_reason"] == "quiet_timeout"


def test_comments_replies_permission_id_filtering_and_orphaned_comments() -> None:
    init = _user_tasks_doc()
    after_agent_delete = _user_tasks_doc(include_item2=False)

    human_comment_on_deleted = {
        "id": "doco.del1",
        "modifiedTime": "2026-12-08T22:01:00Z",
        "resolved": False,
        "quotedFileContent": {"value": "Recommendation: nn-leader drafts NN Merge__hld."},
        "author": {"displayName": "Human Reviewer", "permissionId": "perm-human", "me": False},
        "content": "Wait — where did the merge HLD question go?",
        "replies": [],
    }
    human_comment_with_replies = {
        **human_comment_on_deleted,
        "modifiedTime": "2026-12-08T22:02:00Z",
        "replies": [
            {
                "id": "doco.rp_agent",
                "modifiedTime": "2026-12-08T22:01:30Z",
                # Matches via permissionId even when displayName is renamed/different!
                "author": {"displayName": "Renamed Bot", "permissionId": "perm-agent-beta", "me": False},
                "content": "Agent reply should be ignored",
            },
            {
                "id": "doco.rp_human",
                "modifiedTime": "2026-12-08T22:02:00Z",
                "author": {"displayName": "Human Reviewer", "permissionId": "perm-human", "me": False},
                "content": "Got it, thanks",
                "action": "resolve",
            },
        ],
    }

    rc, events, _ = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _agent_user(), "doc": after_agent_delete},
            {"at": 20.0, "comments": [human_comment_on_deleted]},
            {"at": 30.0, "comments": [human_comment_with_replies]},
        ],
        init_doc=init,
    )
    assert rc == 0
    assert len(events) == 2
    assert events[0]["kind"] == "comment"
    assert events[0]["orphaned"] is True
    assert events[1]["kind"] == "reply"
    assert events[1]["reply_id"] == "doco.rp_human"
    assert events[1]["action"] == "resolve"


def test_ignores_agent_edits_comments_suggestions_and_emits_human_suggestion_and_text() -> None:
    init = _user_tasks_doc()
    agent_edited = _user_tasks_doc(extra_prose="Agent added housekeeping line.")
    human_sug_and_text = _user_tasks_doc(
        extra_prose="Human added a standing note.",
        extra_elements=[
            _para("old", del_id="suggest.human1"),
            _para("new", ins_id="suggest.human1"),
            _para("agent ins", ins_id="suggest.agent1"),
        ],
        suggestion_threads=[
            {"suggestionId": "suggest.human1", "headPost": {"author": {"displayName": "Human Reviewer", "user": "users/human"}}},
            {"suggestionId": "suggest.agent1", "headPost": {"author": {"displayName": "Agent Beta", "user": "users/agent-beta"}}},
        ],
    )
    agent_comment = {
        "id": "doco.ag1",
        "modifiedTime": "2026-12-08T22:01:00Z",
        "resolved": False,
        "quotedFileContent": {"value": "PRs 20, 22, 21"},
        "author": {"displayName": "Agent Alpha", "permissionId": "perm-agent-alpha", "me": False},
        "content": "Agent note",
        "replies": [],
    }

    rc, events, _ = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _agent_user(), "doc": agent_edited, "comments": [agent_comment]},
            {"at": 80.0},
            {"at": 100.0, "version": "3", "user": _human_user(), "doc": human_sug_and_text},
            {"at": 160.0},
        ],
        init_doc=init,
    )
    assert rc == 0
    kinds = [e["kind"] for e in events]
    assert kinds == ["suggestion", "text"]
    assert events[0]["suggestion_id"] == "suggest.human1"
    assert any("Human added a standing note." in ln for ln in events[1]["changed_lines"])


def test_error_counting_does_not_reset_on_failed_doc_reads_and_recovers_failed_agent_refresh() -> None:
    # 1. First read fails -> exits 1 immediately with one JSON line on stdout + nn-gdocs: line on stderr.
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc_first = watch_human_edits(
        probe_version=lambda: (_ for _ in ()).throw(RuntimeError("bad auth")),
        list_comments=lambda _s: [],
        read_raw_doc=lambda: _user_tasks_doc(),
        ignored_accounts=_agent_ignores(),
        out=out_buf,
        err=err_buf,
        sleep=lambda _dt: None,
    )
    assert rc_first == 1
    assert len(out_buf.getvalue().splitlines()) == 1
    assert json.loads(out_buf.getvalue())["kind"] == "error"
    assert err_buf.getvalue().startswith("nn-gdocs: ")

    # 2. Failed doc reads while version probe succeeds MUST still hit max_errors and exit 1!
    init = _user_tasks_doc()
    rc_reads_fail, ev_reads_fail, err_reads_fail = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _human_user(), "read_error": RuntimeError("docs 500")},
            {"at": 20.0, "version": "2", "user": _human_user(), "read_error": RuntimeError("docs 500")},
            {"at": 30.0, "version": "2", "user": _human_user(), "read_error": RuntimeError("docs 500")},
        ],
        init_doc=init,
        max_errors=3,
    )
    assert rc_reads_fail == 1
    assert len(ev_reads_fail) == 1
    assert ev_reads_fail[0]["kind"] == "error"
    assert "3 ticks in a row failed" in ev_reads_fail[0]["reasons"][0]
    assert "transient error (1/3, read)" in err_reads_fail
    assert "transient error (2/3, read)" in err_reads_fail
    assert "stopping" in err_reads_fail

    # 3. Failed agent refresh read is NOT swallowed; next tick retries, absorbs agent prose, then human edit emits cleanly.
    agent_note_doc = _user_tasks_doc(extra_prose="agent status note")
    human_after_doc = _user_tasks_doc(extra_prose="agent status note", ans1="Yes")
    rc_f, ev_f, err_f = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _agent_user(), "doc": agent_note_doc, "read_error": RuntimeError("transient")},
            {"at": 20.0, "version": "2", "user": _agent_user(), "doc": agent_note_doc},
            {"at": 100.0, "version": "3", "user": _human_user(), "doc": human_after_doc},
            {"at": 290.0},
        ],
        init_doc=init,
        max_errors=3,
    )
    assert rc_f == 0
    assert "transient error (1/3, read)" in err_f
    assert len(ev_f) == 1
    assert ev_f[0]["kind"] == "answer"
    assert ev_f[0]["answer"] == "Yes"


def test_resolve_ignored_accounts_cli_single_line_errors_print_state_and_mcp_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = tmp_path / "ignore.json"
    cfg.write_text(json.dumps({"ignore_accounts": ["agy"], "ignore_emails": ["bot@example.com"]}), encoding="utf-8")
    resolved = resolve_ignored_accounts(
        ["claude,name:Custom Agent"],
        config_path=cfg,
        installed_accounts=["agy", "claude", "codex"],
        resolve_identity=lambda acct: {
            "email": f"{acct}@example.com",
            "display_name": f"{acct} display",
            "permission_id": f"perm-{acct}",
        },
    )
    assert resolved.matches({"emailAddress": "agy@example.com"}) is True
    assert resolved.matches({"displayName": "claude display"}) is True
    assert resolved.matches({"displayName": "Custom Agent"}) is True
    assert resolved.matches({"email": "bot@example.com"}) is True
    assert resolved.matches({"displayName": "Human Reviewer", "emailAddress": "human@example.com"}) is False

    # Unknown bare account name MUST be refused (not silently treated as a display name).
    with pytest.raises(ValueError, match="Unknown --ignore-accounts entry"):
        resolve_ignored_accounts(["claud"], installed_accounts=["agy", "claude", "codex"])

    # CLI validation rejects bad flags, missing config, and unknown accounts with exit 2,
    # ONE compact JSON line on stdout, and a nn-gdocs: error line on stderr.
    for argv in [
        ["-a", "agy", "human-edits-watch", "DOC_1", "--interval", "0"],
        ["-a", "agy", "human-edits-watch", "DOC_1", "--quiet-seconds", "-1"],
        ["-a", "agy", "human-edits-watch", "DOC_1", "--settle-seconds", "-5"],
        ["-a", "agy", "human-edits-watch", "DOC_1", "--max-errors", "0"],
        ["-a", "agy", "human-edits-watch", "DOC_1", "--ignore-accounts-file", str(tmp_path / "missing.json")],
        ["-a", "agy", "human-edits-watch", "DOC_1", "--ignore-accounts", "nonexistent_acct_typo"],
    ]:
        rc = cli.run_nn_gdocs_cli(argv)
        captured = capsys.readouterr()
        assert rc == 2, f"Expected exit 2 for {argv}, got {rc}"
        assert len(captured.out.splitlines()) == 1, f"Expected single-line JSON for {argv}, got {captured.out!r}"
        assert json.loads(captured.out)["output_state"] == "error"
        assert captured.err.startswith("nn-gdocs: ")

    # MCP gdocs_probe_doc + CLI probe-doc + --print-state
    class _DummyCreds:
        valid = True
        token = "fake-token"

    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda _acct, **_kw: _DummyCreds())
    monkeypatch.setattr("nn_gdocs.google_docs_client.resolve_account", lambda _acct: "agy")

    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        calls.append(url)
        if "/comments" in url:
            assert "permissionId" in url
            return httpx.Response(200, json={"comments": []})
        if "drive/v3/files/DOC_PROBE" in url:
            return httpx.Response(
                200,
                json={
                    "id": "DOC_PROBE",
                    "name": "NN User Tasks",
                    "version": "62",
                    "modifiedTime": "2026-12-08T22:24:49Z",
                    "lastModifyingUser": {"displayName": "Human Reviewer", "emailAddress": "human@example.com"},
                },
            )
        if "docs.googleapis.com/v1/documents/DOC_PROBE" in url:
            return httpx.Response(200, json=_user_tasks_doc(ans1="Yes"))
        raise AssertionError(f"Unexpected request: {req.method} {url}")

    monkeypatch.setattr(
        mcp_mod,
        "_client",
        lambda: GoogleDocsClient(account="agy", http_client=httpx.Client(transport=httpx.MockTransport(handler))),
    )
    # Default gdocs_probe_doc omits comments (does NOT fetch every comment in full).
    probed_meta_only = mcp_mod.gdocs_probe_doc("DOC_PROBE")
    assert probed_meta_only["output_state"] == "ok"
    assert probed_meta_only["version"] == "62"
    assert "comments" not in probed_meta_only
    assert not any("/comments" in u for u in calls)

    # With since_modified_time, gdocs_probe_doc fetches only modified comments.
    probed_with_comments = mcp_mod.gdocs_probe_doc("DOC_PROBE", since_modified_time="2026-12-08T22:00:00Z")
    assert probed_with_comments["comments"] == []
    assert any("/comments" in u for u in calls)

    # CLI probe-doc and --print-state
    monkeypatch.setattr(
        cli,
        "GoogleDocsClient",
        lambda account=None: GoogleDocsClient(account="agy", http_client=httpx.Client(transport=httpx.MockTransport(handler))),
    )
    rc_probe = cli.run_nn_gdocs_cli(["-a", "agy", "probe-doc", "DOC_PROBE"])
    probe_cap = capsys.readouterr()
    assert rc_probe == 0
    probe_obj = json.loads(probe_cap.out)
    assert probe_obj["output_state"] == "ok"
    assert probe_obj["version"] == "62"
    assert "comments" not in probe_obj

    rc_state = cli.run_nn_gdocs_cli(["-a", "agy", "human-edits-watch", "DOC_PROBE", "--print-state"])
    state_cap = capsys.readouterr()
    assert rc_state == 0
    assert len(state_cap.out.splitlines()) == 1
    state_obj = json.loads(state_cap.out)
    assert state_obj["kind"] == "state"
    assert state_obj["version"] == "62"
    assert any(a["text"] == "Yes" for a in state_obj["answers"])


def test_mixed_delta_ge_2_agent_modifier_tags_coalesced_with_agent_edit() -> None:
    """When version jumps by >= 2 and lastModifyingUser is an ignored agent, new Answer: lines still tag coalesced_with_agent_edit=True."""
    init = _user_tasks_doc(ans1="")
    after = _user_tasks_doc(ans1="Approved")
    rc, events, _ = _run_timeline(
        [
            # Version jumps 1 -> 3 (delta=2, hits the mixed/concurrent else branch) with ignored agent as final modifier
            {"at": 10.0, "version": "3", "user": _agent_user(), "doc": after},
            {"at": 200.0},
        ],
        init_doc=init,
    )
    assert rc == 0
    ans_events = [e for e in events if e["kind"] == "answer" and e["settled"]]
    assert len(ans_events) == 1
    assert ans_events[0]["answer"] == "Approved"
    assert ans_events[0].get("coalesced_with_agent_edit") is True


def test_agent_multi_bump_write_is_never_credited_to_the_previous_human() -> None:
    """One agent write can bump the Drive version twice; that window must not reuse the last human's label."""
    init = _user_tasks_doc()
    human = _user_tasks_doc(extra_prose="Human note")
    agent = _user_tasks_doc(extra_prose="Human note", trailing_note="Task: read the messaging design")
    _rc, events, _ = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _human_user(), "doc": human},
            {"at": 100.0},
            {"at": 300.0, "version": "4", "user": _agent_user(), "doc": agent},
            {"at": 500.0},
        ],
        init_doc=init,
    )
    assert [(e["author"], e["changed_lines"]) for e in events if e["kind"] == "text"] == [
        ("Human Reviewer", ["+ Human note"]),
        ("unknown", ["+ Task: read the messaging design"]),
    ]


def test_agent_multi_bump_write_after_an_answer_is_not_credited_to_the_answering_human() -> None:
    """An edit that only fills an Answer: line emits no text event, so its author must not wait for the next one."""
    answered = _user_tasks_doc(ans1="Approved")
    agent = _user_tasks_doc(ans1="Approved", trailing_note="Task: read the messaging design")
    _rc, events, _ = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _human_user(), "doc": answered},
            {"at": 200.0},
            {"at": 300.0, "version": "4", "user": _agent_user(), "doc": agent},
            {"at": 500.0},
        ],
        init_doc=_user_tasks_doc(ans1=""),
    )
    assert [e["answer"] for e in events if e["kind"] == "answer" and e["settled"]] == ["Approved"]
    assert [(e["author"], e["changed_lines"]) for e in events if e["kind"] == "text"] == [("unknown", ["+ Task: read the messaging design"])]


def test_an_answer_given_while_agent_lines_wait_does_not_claim_them() -> None:
    """The answer restarts the quiet timer, so the agent's lines are flushed after it, still without an author."""
    agent = _user_tasks_doc(ans1="", trailing_note="Task: read the messaging design")
    answered = _user_tasks_doc(ans1="Approved", trailing_note="Task: read the messaging design")
    _rc, events, _ = _run_timeline(
        [
            {"at": 10.0, "version": "3", "user": _agent_user(), "doc": agent},
            {"at": 30.0, "version": "4", "user": _human_user(), "doc": answered},
            {"at": 100.0},
            {"at": 300.0},
        ],
        init_doc=_user_tasks_doc(ans1=""),
    )
    assert [(e["author"], e["changed_lines"]) for e in events if e["kind"] == "text"] == [("unknown", ["+ Task: read the messaging design"])]


def test_a_human_edit_while_agent_lines_wait_does_not_claim_them() -> None:
    agent = _user_tasks_doc(trailing_note="Task: read the messaging design")
    both = _user_tasks_doc(extra_prose="Human note", trailing_note="Task: read the messaging design")
    _rc, events, _ = _run_timeline(
        [
            {"at": 10.0, "version": "3", "user": _agent_user(), "doc": agent},
            {"at": 30.0, "version": "4", "user": _human_user(), "doc": both},
            {"at": 200.0},
        ],
        init_doc=_user_tasks_doc(),
    )
    assert [e["author"] for e in events if e["kind"] == "text"] == ["unknown"]


def test_text_changed_while_the_watcher_was_down_has_no_known_author(tmp_path: Path) -> None:
    """The last editor isn't proof of who wrote every line, so a restart doesn't name them."""
    state_file = tmp_path / "watch-state.json"
    _run_timeline([{"at": 10.0}], init_doc=_user_tasks_doc(), state_file=state_file)
    changed = _user_tasks_doc(ans1="Approved", trailing_note="Task: read the messaging design")
    _rc, events, _ = _run_timeline([{"at": 100.0}, {"at": 300.0}], init_doc=changed, init_user=_human_user(), state_file=state_file)
    assert [(e["author"], e["changed_lines"]) for e in events if e["kind"] == "text"] == [("unknown", ["+ Task: read the messaging design"])]


def test_one_human_saving_twice_before_the_flush_is_still_named() -> None:
    first = _user_tasks_doc(extra_prose="Human note")
    second = _user_tasks_doc(extra_prose="Human note, finished")
    _rc, events, _ = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _human_user(), "doc": first},
            {"at": 20.0, "version": "3", "user": _human_user(), "doc": second},
            {"at": 200.0},
        ],
        init_doc=_user_tasks_doc(),
    )
    assert [e["author"] for e in events if e["kind"] == "text"] == ["Human Reviewer"]
