from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, Self

import httpx
import pytest

from nn_gdocs import nn_gdocs__cli as cli
from nn_gdocs.coordination_doc_entries_archive import (
    archive_entries,
    count_entries_already_copied,
    find_archive_docs,
    header_time,
)
from nn_gdocs.coordination_doc_entries_watch import dated_entries
from nn_gdocs.doc_text_index import render_document_markdown, utf16_len
from nn_gdocs.google_docs_client import FULL_DOC_MIN_CHARS, GOOGLE_DOC_MIME_TYPE, GoogleDocsClient, WriteResult
from nn_gdocs.nn_gdocs_errors import ApiPreconditionError, DocFullError, EntriesArchiveError, RevisionConflictError

LIVE = "LIVE_DOC"
PREFIX = "Test Archive"
NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
OLD_1 = "[2026-12-10 09:00 PST — agy → claude]"
OLD_2 = "[2026-12-11 09:00 PST — claude → agy]"
OLD_3 = "[2026-12-11 10:00 PST — agy]"
YOUNG = "[2026-12-13 01:00 PST — agy → claude]"
PREAMBLE = ["# Scratchpad", "How to use this page 🙂"]


class _FakeDocs:
    """In-memory Docs: each doc is a list of paragraphs with real UTF-16 indices, so deletes cut where the API would."""

    def __init__(self, live: list[str]) -> None:
        self.docs: dict[str, str] = {LIVE: "\n".join(live) + "\n"}
        self.titles: dict[str, str] = {}
        self.revisions: dict[str, int] = {LIVE: 1}
        self.marks: dict[str, dict[str, Any]] = {}  # paragraph text -> extra textRun fields
        self.comments: list[dict[str, Any]] = []
        self.commented_paragraph: str | None = None  # anchors move with their text, as they do in Docs
        self.insert_sizes: list[int] = []
        self.before_delete: list[Any] = []
        self.corrupt_inserts = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        pass

    def get_raw_doc(self, doc_id_or_url: str, *, include_comments: bool = True) -> dict[str, Any]:
        content, anchors, index = [], {}, 1
        for line in self.docs[doc_id_or_url].split("\n")[:-1]:
            end = index + utf16_len(line) + 1
            run = {"content": f"{line}\n", **self.marks.get(line, {})}
            content.append({"startIndex": index, "endIndex": end, "paragraph": {"elements": [{"startIndex": index, "endIndex": end, "textRun": run}]}})
            if line == self.commented_paragraph:
                anchors["kix.a"] = {"anchorId": "kix.a", "ranges": [{"startIndex": index + 3, "endIndex": index + 5}]}
            index = end
        live = doc_id_or_url == LIVE
        tab = {"body": {"content": content}, "commentAnchors": anchors if live else {}}
        return {
            "documentId": doc_id_or_url,
            "revisionId": f"r{self.revisions[doc_id_or_url]}",
            "tabs": [{"tabProperties": {"tabId": "t.0", "title": "Tab 1"}, "documentTab": tab}],
            "comments": self.comments if live and include_comments else [],
        }

    def list_folder(self, _folder: str) -> list[dict[str, Any]]:
        return [{"id": i, "name": t, "mimeType": GOOGLE_DOC_MIME_TYPE} for i, t in self.titles.items()]

    def create_doc(self, title: str, *, folder_id_or_url: str | None = None) -> dict[str, Any]:
        doc_id = f"ARCHIVE_{len(self.titles) + 1}"
        self.docs[doc_id], self.titles[doc_id], self.revisions[doc_id] = "\n", title, 1
        return {"document_id": doc_id}

    def batch_update(self, doc_id_or_url: str, payload: dict[str, Any], *, map_revision_conflict: bool = False) -> WriteResult:
        request = payload["requests"][0]
        if "insertText" in request:
            text = request["insertText"]["text"]
            self.insert_sizes.append(len(text))
            if self.corrupt_inserts:
                text = text.replace("body", "b0dy")
            self.docs[doc_id_or_url] = self.docs[doc_id_or_url][:-1] + text + "\n"
        else:
            if self.before_delete:
                self.before_delete.pop(0)()
            if payload["writeControl"]["requiredRevisionId"] != f"r{self.revisions[doc_id_or_url]}":
                raise RevisionConflictError("Revision changed")
            span = request["deleteContentRange"]["range"]
            units = self.docs[doc_id_or_url].encode("utf-16-le")
            self.docs[doc_id_or_url] = (units[: (span["startIndex"] - 1) * 2] + units[(span["endIndex"] - 1) * 2 :]).decode("utf-16-le")
        self.revisions[doc_id_or_url] += 1
        return WriteResult(document_id=doc_id_or_url, url="", write_mode="EDIT")

    def post(self, entry: str) -> None:
        self.docs[LIVE] += f"{entry}\n"
        self.revisions[LIVE] += 1

    def entries(self, doc_id: str) -> list[tuple[str, str]]:
        return dated_entries(render_document_markdown(self.get_raw_doc(doc_id))["text"])

    def headers(self, doc_id: str) -> list[str]:
        return [header for header, _ in self.entries(doc_id)]


def _live_lines() -> list[str]:
    return [
        *PREAMBLE,
        f"{OLD_1} first body 🚀",
        "- a dash line",
        "",
        "see [label](https://example.com) and | a | table |",
        f"{OLD_2} second body",
        "",
        f"{OLD_3} third body",
        f"{YOUNG} young body",
    ]


def _archive(client: Any, **options: Any) -> dict[str, Any]:
    return archive_entries(client, LIVE, **{"folder": "FOLDER", "title_prefix": PREFIX, "apply": True, "now": lambda: NOW, **options})


def test_moves_old_entries_unchanged_and_keeps_the_preamble_and_young_entries() -> None:
    docs = _FakeDocs(_live_lines())
    before = docs.entries(LIVE)
    result = _archive(docs)
    assert docs.entries("ARCHIVE_1") == before[:3]
    assert docs.docs[LIVE] == "\n".join([*PREAMBLE, f"{YOUNG} young body"]) + "\n"
    assert docs.titles == {"ARCHIVE_1": f"{PREFIX} 2026-12-10"}
    assert (result["output_state"], result["changed"], result["dry_run"], result["moved"], result["kept"]) == ("ok", True, False, 3, 1)
    assert (result["first_moved"], result["last_moved"]) == (OLD_1, OLD_3)
    assert result["stopped_at"] == {"header": YOUNG, "reason": "too_young"}
    assert result["archives"][0] | {"url": ""} == {"document_id": "ARCHIVE_1", "title": f"{PREFIX} 2026-12-10", "url": "", "created": True, "moved": 3}


def test_preview_writes_nothing_and_second_run_changes_nothing() -> None:
    docs = _FakeDocs(_live_lines())
    text = docs.docs[LIVE]
    preview = _archive(docs, apply=False)
    assert (preview["dry_run"], preview["changed"], preview["moved"]) == (True, True, 3)
    assert docs.docs == {LIVE: text}
    _archive(docs)
    state = dict(docs.docs)
    again = _archive(docs)
    assert (again["changed"], again["moved"], again["output_state"]) == (False, 0, "ok")
    assert docs.docs == state


@pytest.mark.parametrize(
    ("prepare", "options", "reason"),
    [
        (lambda docs: None, {"hold_headers": [OLD_2]}, "held"),
        (lambda docs: docs.marks.update({f"{OLD_2} second body": {"suggestedInsertionIds": ["s1"]}}), {}, "pending_suggestion"),
        (lambda docs: docs.marks.update({f"{OLD_2} second body": {"suggestedTextStyleChanges": {"s1": {}}}}), {}, "pending_suggestion"),
    ],
)
def test_stops_at_the_first_entry_that_must_stay(prepare: Any, options: dict[str, Any], reason: str) -> None:
    docs = _FakeDocs(_live_lines())
    prepare(docs)
    result = _archive(docs, **options)
    assert result["moved"] == 1 and result["stopped_at"]["reason"] == reason
    assert docs.headers("ARCHIVE_1") == [OLD_1]
    assert len(docs.entries(LIVE)) == 3


@pytest.mark.parametrize(("status", "moved"), [("OPEN", 1), ("RESOLVED", 3)])
def test_only_an_open_comment_holds_its_entry(status: str, moved: int) -> None:
    docs = _FakeDocs(_live_lines())
    docs.comments = [{"commentId": "c", "anchorId": "kix.a", "status": status}]
    docs.commented_paragraph = f"{OLD_2} second body"
    assert _archive(docs)["moved"] == moved


def test_never_moves_the_newest_entry() -> None:
    docs = _FakeDocs(_live_lines()[:-1])
    result = _archive(docs)
    assert result["moved"] == 2 and result["stopped_at"] == {"header": OLD_3, "reason": "newest_entry"}
    assert docs.headers(LIVE) == [OLD_3]


def test_doc_without_entries_is_left_alone() -> None:
    docs = _FakeDocs(PREAMBLE)
    result = _archive(docs)
    assert (result["changed"], result["stopped_at"], result["kept"]) == (False, None, 0)


def test_fills_the_newest_archive_then_starts_new_ones_with_distinct_titles() -> None:
    lines = [f"[2026-12-10 09:{minute:02d} PST — agy] body {minute} {'x' * 60}" for minute in range(7)]
    docs = _FakeDocs([*PREAMBLE, *lines, f"{YOUNG} young"])
    docs.create_doc(f"{PREFIX} 2026-12-04")
    docs.docs["ARCHIVE_1"] = "[2026-12-04 09:00 PST — agy] earlier\n"
    result = _archive(docs, archive_max_chars=320)
    assert docs.titles == {"ARCHIVE_1": f"{PREFIX} 2026-12-04", "ARCHIVE_2": f"{PREFIX} 2026-12-10", "ARCHIVE_3": f"{PREFIX} 2026-12-10 (2)"}
    moved = [text for doc in ("ARCHIVE_1", "ARCHIVE_2", "ARCHIVE_3") for _, text in docs.entries(doc)]
    assert moved == ["[2026-12-04 09:00 PST — agy] earlier", *lines]
    assert [archive["created"] for archive in result["archives"]] == [False, True, True]
    assert sum(archive["moved"] for archive in result["archives"]) == result["moved"] == 7


def test_an_entry_longer_than_the_limit_gets_its_own_archive() -> None:
    docs = _FakeDocs([f"{OLD_1} {'x' * 500}", f"{OLD_2} body", f"{YOUNG} young"])
    assert _archive(docs, archive_max_chars=100)["moved"] == 2
    assert docs.headers("ARCHIVE_1") == [OLD_1] and docs.headers("ARCHIVE_2") == [OLD_2]


def test_large_batches_are_inserted_in_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nn_gdocs.coordination_doc_entries_archive.INSERT_MAX_CHARS", 120)
    docs = _FakeDocs(_live_lines())
    before = docs.entries(LIVE)
    assert _archive(docs)["moved"] == 3
    assert len(docs.insert_sizes) == 2
    assert docs.entries("ARCHIVE_1") == before[:3]


def test_a_rerun_after_a_stop_before_the_delete_copies_nothing_twice() -> None:
    docs = _FakeDocs(_live_lines())
    before = docs.entries(LIVE)

    def stop() -> None:
        raise httpx.ConnectError("network down")

    docs.before_delete = [stop]
    with pytest.raises(EntriesArchiveError, match=r"stopped after 0 entries moved: network down.*Run the same command again"):
        _archive(docs)
    assert len(docs.entries(LIVE)) == 4 and len(docs.entries("ARCHIVE_1")) == 3
    assert _archive(docs)["moved"] == 3
    assert docs.entries("ARCHIVE_1") == before[:3]
    assert docs.headers(LIVE) == [YOUNG]


def test_an_entry_posted_during_the_move_is_kept() -> None:
    docs = _FakeDocs(_live_lines())
    posted = "[2026-12-13 03:59 PST — codex → agy] posted meanwhile"
    docs.before_delete = [lambda: docs.post(posted)]
    result = _archive(docs)
    assert result["moved"] == 3 and len(docs.entries("ARCHIVE_1")) == 3
    assert docs.entries(LIVE)[-1][1] == posted and len(docs.entries(LIVE)) == 2


def test_gives_up_after_three_revision_conflicts() -> None:
    docs = _FakeDocs(_live_lines())
    docs.before_delete = [lambda n=n: docs.post(f"[2026-12-13 03:5{n} PST — codex] meanwhile") for n in range(3)]
    with pytest.raises(EntriesArchiveError, match="changed during each of 3 tries"):
        _archive(docs)
    assert len(docs.entries(LIVE)) == 7 and len(docs.entries("ARCHIVE_1")) == 3


def test_deletes_nothing_when_the_archive_copy_differs() -> None:
    docs = _FakeDocs(_live_lines())
    docs.corrupt_inserts = True
    before = docs.docs[LIVE]
    with pytest.raises(EntriesArchiveError, match="exact copy"):
        _archive(docs)
    assert docs.docs[LIVE] == before


def test_refuses_a_header_inside_a_paragraph() -> None:
    docs = _FakeDocs([f"{OLD_1} body\v{OLD_2} glued on", f"{YOUNG} young"])
    with pytest.raises(ValueError, match="nothing was moved"):
        _archive(docs)


@pytest.mark.parametrize("options", [{"title_prefix": " "}, {"min_age_hours": -1}, {"archive_max_chars": 0}])
def test_refuses_bad_options(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="must"):
        _archive(_FakeDocs(_live_lines()), **options)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("[2026-12-10 09:00 PST — agy]", datetime(2026, 12, 10, 17, 0, tzinfo=UTC)),
        ("[2026-07-10 09:00 PDT — agy]", datetime(2026, 7, 10, 16, 0, tzinfo=UTC)),
        ("[2026-12-10 09:00 UTC — agy]", datetime(2026, 12, 10, 9, 0, tzinfo=UTC)),
        ("[2026-12-10 09:00 CET — agy]", datetime(2026, 12, 10, 21, 0, tzinfo=UTC)),
        ("[2026-12-10 — agy]", datetime(2026, 12, 11, 11, 59, tzinfo=UTC)),
    ],
)
def test_header_time_never_makes_an_entry_older(header: str, expected: datetime) -> None:
    assert header_time(header) == expected


def test_header_time_refuses_text_without_a_date() -> None:
    with pytest.raises(ValueError, match="Not a dated"):
        header_time("[hello]")


def test_find_archive_docs_orders_by_date_and_ignores_other_files() -> None:
    names = [f"{PREFIX} 2026-12-10 (10)", f"{PREFIX} 2026-12-10 (2)", f"{PREFIX} 2026-12-10", f"{PREFIX} 2026-12-04", f"{PREFIX} notes", "Other 2026-12-11"]
    files = [{"id": n, "name": n, "mimeType": GOOGLE_DOC_MIME_TYPE} for n in names] + [{"id": "x", "name": f"{PREFIX} 2027-01-01", "mimeType": "image/png"}]
    assert [f["name"] for f in find_archive_docs(files, PREFIX)] == [names[3], names[2], names[1], names[0]]


def test_count_entries_already_copied_matches_only_the_archive_end() -> None:
    a, b, c = ("h1", "a"), ("h2", "b"), ("h3", "c")
    assert count_entries_already_copied([c, a, b], [a, b, c]) == 2
    assert count_entries_already_copied([a, b, c], [a, b]) == 0
    assert count_entries_already_copied([], [a]) == 0


def test_cli_previews_by_default_and_reports_a_partial_stop(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    docs = _FakeDocs(_live_lines())
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: docs)
    command = ["archive-entries", LIVE, "--folder", "FOLDER", "--archive-title-prefix", PREFIX, "--hold-header", OLD_3]
    assert cli.run_nn_gdocs_cli(command) == 0
    preview = json.loads(capsys.readouterr().out)
    assert (preview["dry_run"], preview["moved"], preview["stopped_at"]["reason"]) == (True, 2, "held")
    docs.corrupt_inserts = True
    assert cli.run_nn_gdocs_cli([*command, "--apply"]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["output_state"] == "error" and "not deleted" in out["reasons"][0]


def test_cli_needs_a_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NN_GDOCS_DEFAULT_FOLDER", raising=False)
    monkeypatch.setattr(cli, "GoogleDocsClient", lambda account=None: _FakeDocs(_live_lines()))
    with pytest.raises(SystemExit) as stop:
        cli.run_nn_gdocs_cli(["archive-entries", LIVE, "--archive-title-prefix", PREFIX])
    assert stop.value.code == 2


@pytest.mark.parametrize(("size", "error"), [(FULL_DOC_MIN_CHARS + 10, DocFullError), (500, ApiPreconditionError)])
def test_append_names_a_full_doc_only_when_the_doc_is_large(monkeypatch: pytest.MonkeyPatch, size: int, error: type[Exception]) -> None:
    class _Creds:
        valid = True
        token = "fake-token"

    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda _account, **_options: _Creds())
    paragraph = {"startIndex": 1, "endIndex": size, "paragraph": {"elements": [{"startIndex": 1, "endIndex": size, "textRun": {"content": "x\n"}}]}}
    refusal = {"error": {"code": 400, "message": "Precondition check failed.", "status": "FAILED_PRECONDITION"}}

    def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"documentId": "DOC", "revisionId": "r1", "body": {"content": [paragraph]}})
        return httpx.Response(400, json=refusal)

    with GoogleDocsClient(account="claude", http_client=httpx.Client(transport=httpx.MockTransport(answer))) as client, pytest.raises(error) as caught:
        client.append_text("DOC", text="\nan entry")
    assert caught.type is error
    if error is DocFullError:
        message = str(caught.value)
        assert "Nothing was appended" in message and "is full" in message and "scratchpad_entries_archive --apply" in message
