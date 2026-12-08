"""Tests for ``watch-human-edits`` (real-time human edit, answer, suggestion, and comment monitor)."""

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
    include_item2: bool = True,
    extra_prose: str | None = None,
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
            _para("Task: merge three approved PRs", bold=True),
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
    )


def _human_user() -> dict[str, Any]:
    return {"display_name": "Human Reviewer", "email": "human@example.com"}


def _agent_user() -> dict[str, Any]:
    return {"display_name": "Agent Beta", "email": "agent-beta@example.com"}


def _run_timeline(
    steps: list[dict[str, Any]],
    *,
    init_doc: dict[str, Any],
    init_comments: list[dict[str, Any]] | None = None,
    interval: float = 10.0,
    quiet_seconds: float = 60.0,
    settle_seconds: float = 180.0,
    max_errors: int = 10,
    once: bool = False,
    include_unsettled: bool = False,
) -> tuple[int, list[dict[str, Any]]]:
    """Drive ``watch_human_edits`` deterministically over a scripted timeline."""
    clock = [0.0]
    step_idx = [-1]
    current_state: dict[str, Any] = {
        "version": "1",
        "user": _agent_user(),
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
        if current_state["read_error"] is not None:
            raise current_state["read_error"]
        return current_state["doc"]

    buf = io.StringIO()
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
            out=buf,
            sleep=fake_sleep,
            now=lambda: clock[0],
        )
    except _StopTimeline:
        rc = 0

    events = [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
    return rc, events


def test_parse_doc_snapshot_extracts_all_yes_bold_titles_and_multiline_answers() -> None:
    doc = _user_tasks_doc(all_yes="all yes", ans1="Y", ans2="")
    # Append a continuation line right after Item 1's Answer: line
    content = doc["tabs"][0]["documentTab"]["body"]["content"]
    content.insert(8, _para("Second line of answer 1"))
    snap = parse_doc_snapshot(doc)
    assert [(a.item_title, a.text) for a in snap.answers] == [
        ("All yes", "all yes"),
        ("Task: merge three approved PRs", "Y\nSecond line of answer 1"),
        ("Question: OK to draft the merge process HLD?", ""),
        ("Suggestion: retire old User Tasks doc", ""),
    ]


def test_mid_answer_typing_waits_for_settle_seconds_and_emits_final_text_once() -> None:
    init = _user_tasks_doc()
    partial = _user_tasks_doc(ans1="Y as a stopgap, ")
    final = _user_tasks_doc(ans1="Y as a stopgap, ask agy")

    rc, events = _run_timeline(
        [
            # t=10: Ned starts typing in Item 1
            {"at": 10.0, "version": "2", "user": _human_user(), "doc": partial},
            # t=70 (quiet_seconds=60 elapsed, < settle_seconds=180): snapshot taken, still unsettled -> prints nothing
            {"at": 70.0},
            # t=90: Ned resumes typing in Item 1 -> resets quiet clock!
            {"at": 90.0, "version": "3", "user": _human_user(), "doc": final},
            # t=150 (90+60): snapshot updated, still < 90+180 -> prints nothing
            {"at": 150.0},
            # t=260 (90+170): still < 180s quiet -> prints nothing
            {"at": 260.0},
            # t=270 (90+180): doc quiet for settle_seconds -> emits final text ONCE!
            {"at": 270.0},
            # t=300: stays silent after settling
            {"at": 300.0},
        ],
        init_doc=init,
    )
    assert rc == 0
    assert len(events) == 1
    ev = events[0]
    assert ev["kind"] == "answer"
    assert ev["item_title"] == "Task: merge three approved PRs"
    assert ev["answer"] == "Y as a stopgap, ask agy"
    assert ev["settled"] is True
    assert ev["settle_reason"] == "quiet_timeout"


def test_ned_settled_rule_later_answer_settles_earlier_answer_immediately_and_ignores_old_baseline() -> None:
    # Pre-existing baseline answer on Item 3 MUST NOT prematurely settle Item 1!
    init = _user_tasks_doc(ans3="pre-existing yesterday answer")
    only_item1 = _user_tasks_doc(ans1="Y on item 1", ans3="pre-existing yesterday answer")
    item1_and_item2 = _user_tasks_doc(ans1="Y on item 1", ans2="Y on item 2", ans3="pre-existing yesterday answer")

    rc, events = _run_timeline(
        [
            # t=10: Ned types Item 1 only
            {"at": 10.0, "version": "2", "user": _human_user(), "doc": only_item1},
            # t=70: quiet_seconds reached; Item 3 was baseline (not typed since), so Item 1 stays unsettled!
            {"at": 70.0},
            # t=80: Ned types in Item 2 (below Item 1)
            {"at": 80.0, "version": "3", "user": _human_user(), "doc": item1_and_item2},
            # t=140 (80+60): Item 1 settles IMMEDIATELY via later_answer; Item 2 waits for settle_seconds!
            {"at": 140.0},
            # t=260 (80+180): Item 2 settles via quiet_timeout
            {"at": 260.0},
        ],
        init_doc=init,
    )
    assert rc == 0
    assert len(events) == 2
    assert events[0]["item_title"] == "Task: merge three approved PRs"
    assert events[0]["answer"] == "Y on item 1"
    assert events[0]["settled"] is True
    assert events[0]["settle_reason"] == "later_answer"
    assert events[1]["item_title"] == "Question: OK to draft the merge process HLD?"
    assert events[1]["answer"] == "Y on item 2"
    assert events[1]["settled"] is True
    assert events[1]["settle_reason"] == "quiet_timeout"


def test_answer_edited_again_after_emission_reemits_with_updated_flag() -> None:
    init = _user_tasks_doc()
    v1 = _user_tasks_doc(ans1="Y")
    v2 = _user_tasks_doc(ans1="Y, wait for PR 21")

    rc, events = _run_timeline(
        [
            {"at": 10.0, "version": "2", "user": _human_user(), "doc": v1},
            {"at": 70.0},
            {"at": 190.0},  # settles "Y"
            # Later Ned edits Item 1 again
            {"at": 220.0, "version": "3", "user": _human_user(), "doc": v2},
            {"at": 280.0},
            {"at": 400.0},  # settles updated answer
        ],
        init_doc=init,
    )
    assert rc == 0
    assert len(events) == 2
    assert events[0]["answer"] == "Y"
    assert "updated" not in events[0]
    assert events[1]["answer"] == "Y, wait for PR 21"
    assert events[1]["updated"] is True
    assert events[1]["previous_answer"] == "Y"
    assert events[1]["settled"] is True


def test_comments_replies_settle_immediately_and_handle_comment_on_deleted_item() -> None:
    init = _user_tasks_doc()
    after_agent_delete = _user_tasks_doc(include_item2=False)

    ned_comment_on_deleted = {
        "id": "doco.del1",
        "modifiedTime": "2026-12-08T22:01:00Z",
        "resolved": False,
        "quotedFileContent": {"value": "Recommendation: nn-leader drafts NN Merge__hld."},
        "author": {"displayName": "Human Reviewer", "me": False},
        "content": "Wait — where did the merge HLD question go?",
        "replies": [],
    }
    ned_comment_with_reply = {
        **ned_comment_on_deleted,
        "modifiedTime": "2026-12-08T22:02:00Z",
        "replies": [
            {
                "id": "doco.rp_agent",
                "modifiedTime": "2026-12-08T22:01:30Z",
                "author": {"displayName": "Agent Beta", "me": False},
                "content": "Agent reply should be ignored",
            },
            {
                "id": "doco.rp_ned",
                "modifiedTime": "2026-12-08T22:02:00Z",
                "author": {"displayName": "Human Reviewer", "me": False},
                "content": "Got it, thanks",
                "action": "resolve",
            },
        ],
    }

    rc, events = _run_timeline(
        [
            # t=10: Agent deletes Item 2 -> silent baseline refresh (ZERO events!)
            {"at": 10.0, "version": "2", "user": _agent_user(), "doc": after_agent_delete},
            # t=20: Ned posts comment anchored on deleted Item 2 -> emits IMMEDIATELY, orphaned=True!
            {"at": 20.0, "comments": [ned_comment_on_deleted]},
            # t=30: Agent replies (ignored!) and Ned replies -> ONLY Ned's reply emits immediately!
            {"at": 30.0, "comments": [ned_comment_with_reply]},
        ],
        init_doc=init,
    )
    assert rc == 0
    assert len(events) == 2
    assert events[0]["kind"] == "comment"
    assert events[0]["settled"] is True
    assert events[0]["item_title"] is None
    assert events[0]["orphaned"] is True
    assert events[0]["comment_id"] == "doco.del1"
    assert events[1]["kind"] == "reply"
    assert events[1]["settled"] is True
    assert events[1]["reply_id"] == "doco.rp_ned"
    assert events[1]["action"] == "resolve"
    assert events[1]["orphaned"] is True


def test_ignores_agent_edits_comments_suggestions_and_emits_human_suggestion_and_text() -> None:
    init = _user_tasks_doc()
    agent_edited = _user_tasks_doc(extra_prose="Agent added housekeeping line.")
    human_sug_and_text = _user_tasks_doc(
        extra_prose="Ned added a standing note.",
        extra_elements=[
            _para("old", del_id="suggest.ned1"),
            _para("new", ins_id="suggest.ned1"),
            _para("agent ins", ins_id="suggest.agent1"),
        ],
        suggestion_threads=[
            {"suggestionId": "suggest.ned1", "headPost": {"author": {"displayName": "Human Reviewer", "user": "users/human"}}},
            {"suggestionId": "suggest.agent1", "headPost": {"author": {"displayName": "Agent Beta", "user": "users/agent-beta"}}},
        ],
    )
    agent_comment = {
        "id": "doco.ag1",
        "modifiedTime": "2026-12-08T22:01:00Z",
        "resolved": False,
        "quotedFileContent": {"value": "PRs 20, 22, 21"},
        "author": {"displayName": "Agent Alpha", "me": False},
        "content": "Agent note",
        "replies": [],
    }

    rc, events = _run_timeline(
        [
            # Pure agent activity -> ZERO output
            {"at": 10.0, "version": "2", "user": _agent_user(), "doc": agent_edited, "comments": [agent_comment]},
            {"at": 80.0},
            # Human edits prose + adds suggestion (alongside an agent suggestion that must be ignored)
            {"at": 100.0, "version": "3", "user": _human_user(), "doc": human_sug_and_text},
            {"at": 160.0},
        ],
        init_doc=init,
    )
    assert rc == 0
    kinds = [e["kind"] for e in events]
    assert kinds == ["suggestion", "text"]
    assert events[0]["suggestion_id"] == "suggest.ned1"
    assert events[0]["deleted_text"] == "old\n"
    assert events[0]["inserted_text"] == "new\n"
    assert any("Ned added a standing note." in ln for ln in events[1]["changed_lines"])


def test_survives_transient_errors_and_exits_1_on_first_read_or_max_errors() -> None:
    # 1. First read fails -> exits 1 immediately with JSON error line
    buf = io.StringIO()
    rc_first = watch_human_edits(
        probe_version=lambda: (_ for _ in ()).throw(RuntimeError("bad auth")),
        list_comments=lambda _s: [],
        read_raw_doc=lambda: _user_tasks_doc(),
        ignored_accounts=_agent_ignores(),
        out=buf,
        sleep=lambda _dt: None,
    )
    assert rc_first == 1
    err_first = json.loads(buf.getvalue().strip())
    assert err_first["kind"] == "error"
    assert "first read failed" in err_first["reasons"][0]

    # 2. Transient errors < max_errors survive and recover cleanly
    init = _user_tasks_doc()
    ans_doc = _user_tasks_doc(ans1="Yes")
    rc_recover, ev_recover = _run_timeline(
        [
            {"at": 10.0, "probe_error": httpx.ConnectError("blip 1")},
            {"at": 20.0, "probe_error": RuntimeError("503 blip 2")},
            {"at": 30.0, "version": "2", "user": _human_user(), "doc": ans_doc},
            {"at": 90.0},
            {"at": 210.0},
        ],
        init_doc=init,
        max_errors=3,
    )
    assert rc_recover == 0
    assert len(ev_recover) == 1 and ev_recover[0]["answer"] == "Yes"

    # 3. Consecutive failures == max_errors -> emits error JSON line and exits 1
    rc_stop, ev_stop = _run_timeline(
        [
            {"at": 10.0, "probe_error": RuntimeError("err 1")},
            {"at": 20.0, "probe_error": RuntimeError("err 2")},
            {"at": 30.0, "probe_error": RuntimeError("err 3")},
        ],
        init_doc=init,
        max_errors=3,
    )
    assert rc_stop == 1
    assert len(ev_stop) == 1
    assert ev_stop[0]["kind"] == "error"
    assert "3 polls in a row failed" in ev_stop[0]["reasons"][0]


def test_resolve_ignored_accounts_cli_validation_and_mcp_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = tmp_path / "ignore.json"
    cfg.write_text(json.dumps({"ignore_accounts": ["agy"], "ignore_emails": ["bot@example.com"]}), encoding="utf-8")
    resolved = resolve_ignored_accounts(
        ["claude,Custom Agent"],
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

    # CLI validation rejects bad interval / quiet / settle / max-errors / missing config file with exit 2
    for argv in [
        ["-a", "agy", "watch-human-edits", "DOC_1", "--interval", "0"],
        ["-a", "agy", "watch-human-edits", "DOC_1", "--quiet-seconds", "-1"],
        ["-a", "agy", "watch-human-edits", "DOC_1", "--settle-seconds", "-5"],
        ["-a", "agy", "watch-human-edits", "DOC_1", "--max-errors", "0"],
        ["-a", "agy", "watch-human-edits", "DOC_1", "--ignore-accounts-file", str(tmp_path / "missing.json")],
    ]:
        rc = cli.run_nn_gdocs_cli(argv)
        assert rc == 2, f"Expected exit 2 for {argv}, got {rc}"
        out = json.loads(capsys.readouterr().out)
        assert out["output_state"] == "error"

    # MCP gdocs_doc_probe hits Drive files.get + comments.list cleanly
    class _DummyCreds:
        valid = True
        token = "fake-token"

    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda _acct, **_kw: _DummyCreds())
    monkeypatch.setattr("nn_gdocs.google_docs_client.resolve_account", lambda _acct: "agy")

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/comments" in url:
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
        raise AssertionError(f"Unexpected request: {req.method} {url}")

    monkeypatch.setattr(
        mcp_mod,
        "_client",
        lambda: GoogleDocsClient(account="agy", http_client=httpx.Client(transport=httpx.MockTransport(handler))),
    )
    probed = mcp_mod.gdocs_doc_probe("DOC_PROBE", since_modified_time="2026-12-08T22:00:00Z")
    assert probed["output_state"] == "ok"
    assert probed["version"] == "62"
    assert probed["last_modifying_user"]["display_name"] == "Human Reviewer"
    assert probed["comments"] == []
