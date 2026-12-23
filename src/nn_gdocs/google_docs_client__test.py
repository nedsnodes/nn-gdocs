"""Unit tests for Google Docs API v1 & Drive v3 requests, safety boundaries, and lifecycle."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import httpx
import pytest

from nn_gdocs import google_docs_client
from nn_gdocs import nn_gdocs_mcp_server as mcp_server
from nn_gdocs.doc_text_index import TextRange, find_text_range, render_document_markdown
from nn_gdocs.google_docs_client import (
    GoogleDocsClient,
    _compute_group_column_widths,
    _share_width_by_weight,
    build_append_requests,
    build_delete_suggestion_requests,
    build_insert_after_requests,
    build_insert_comment_requests,
    build_link_requests,
    build_list_restyle_requests,
    build_list_spacing_requests,
    build_pageless_and_table_width_requests,
    build_reject_suggestion_requests,
    build_replace_all_requests,
    build_replace_requests,
    build_reply_comment_requests,
    extract_doc_and_tab,
    extract_doc_id,
    extract_folder_id,
    parse_inline_links,
    plan_table_column_widths,
    unescape_google_markdown,
)
from nn_gdocs.human_edits_watch import IgnoredAccounts
from nn_gdocs.nn_gdocs_errors import ApiNotFoundError, RenameRefusedError, RevisionConflictError, SoleEditorRefusedError, TargetNotFoundError


def _make_mock_client(handler) -> GoogleDocsClient:
    client = GoogleDocsClient.__new__(GoogleDocsClient)
    client.account = "test"
    client._creds = SimpleNamespace(token="fake-token")
    client._owns_http = False
    client._http = httpx.Client(transport=httpx.MockTransport(handler))
    return client


def _two_tab_doc() -> dict:
    return {
        "documentId": "doc_tabs",
        "title": "Tabbed",
        "revisionId": "rev42",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.first", "title": "First"},
                "documentTab": {
                    "body": {
                        "content": [
                            {
                                "startIndex": 1,
                                "endIndex": 12,
                                "paragraph": {"elements": [{"startIndex": 1, "endIndex": 12, "textRun": {"content": "hello item\n"}}]},
                            }
                        ]
                    }
                },
                "childTabs": [
                    {
                        "tabProperties": {"tabId": "t.nested", "title": "Nested"},
                        "documentTab": {
                            "body": {
                                "content": [
                                    {
                                        "startIndex": 1,
                                        "endIndex": 12,
                                        "paragraph": {"elements": [{"startIndex": 1, "endIndex": 12, "textRun": {"content": "hello item\n"}}]},
                                    }
                                ]
                            }
                        },
                    }
                ],
            }
        ],
    }


def test_url_and_folder_extraction_and_validation() -> None:
    assert extract_doc_and_tab("https://docs.google.com/document/d/doc_example_12345/edit?tab=t.nested#heading=h.1") == ("doc_example_12345", "t.nested")
    assert extract_doc_id("bare_id_123") == "bare_id_123"
    assert extract_folder_id("https://drive.google.com/drive/u/0/folders/folder_example_67890") == "folder_example_67890"
    with pytest.raises(ValueError, match="Invalid Google Drive folder ID"):
        extract_folder_id("abc' or '1'='1")
    for bad_doc in (
        "",
        "   ",
        "ANY_FILE_ID?alt=media#",
        "../files?q=all#",
        "https://drive.google.com/file/d/abc123/view",
        "https://docs.google.com/document/d/doc_123/edit?tab=",
    ):
        with pytest.raises(ValueError):
            extract_doc_and_tab(bad_doc)


def test_suggest_replace_and_protected_newline_bounds() -> None:
    rng = TextRange(start_index=10, end_index=20, tab_id="t.0", segment_end_index=25)
    payload = build_replace_requests(rng, "new text", write_mode="SUGGEST", required_revision_id="rev9")
    assert payload == {
        "requests": [
            {"insertText": {"location": {"index": 20, "tabId": "t.0"}, "text": "new text"}},
            {"deleteContentRange": {"range": {"startIndex": 10, "endIndex": 20, "tabId": "t.0"}}},
        ],
        "writeControl": {"writeMode": "SUGGEST", "requiredRevisionId": "rev9"},
    }

    bad_rng = TextRange(start_index=1, end_index=12, tab_id="t.0", segment_end_index=12)
    with pytest.raises(ValueError, match="protected structural newline"):
        build_replace_requests(bad_rng, "x", write_mode="EDIT")
    with pytest.raises(ValueError, match="protected structural newline"):
        build_insert_after_requests(bad_rng, "x", write_mode="EDIT")


def test_append_comment_reply_and_link_payloads() -> None:
    assert build_append_requests("tail", write_mode="EDIT", tab_id="t.nested") == {
        "requests": [{"insertText": {"endOfSegmentLocation": {"tabId": "t.nested"}, "text": "tail"}}],
        "writeControl": {"writeMode": "EDIT"},
    }

    rng = TextRange(start_index=10, end_index=25, tab_id="t.0")
    assert build_insert_comment_requests(rng, "Clarify this.", assignee_email="reviewer@example.com", required_revision_id="rev42") == {
        "requests": [
            {
                "insertComment": {
                    "content": "Clarify this.",
                    "assigneeEmailAddress": "reviewer@example.com",
                    "range": {"startIndex": 10, "endIndex": 25, "tabId": "t.0"},
                }
            }
        ],
        "writeControl": {"requiredRevisionId": "rev42"},
    }

    assert build_reply_comment_requests(comment_id="doco.abc", content="Done!", action="RESOLVE") == {
        "requests": [
            {
                "addCommentReply": {
                    "commentId": "doco.abc",
                    "post": {"content": "Done!", "commentAction": "RESOLVE"},
                }
            }
        ]
    }
    assert build_reply_comment_requests(suggestion_id="suggest.xyz", content="LGTM") == {
        "requests": [
            {
                "addCommentReply": {
                    "suggestionId": "suggest.xyz",
                    "post": {"content": "LGTM"},
                }
            }
        ]
    }

    with pytest.raises(ValueError, match="exactly one"):
        build_reply_comment_requests(comment_id="c1", suggestion_id="s1", content="bad")
    with pytest.raises(ValueError, match="combining assignee"):
        build_reply_comment_requests(comment_id="c1", content="bad", action="RESOLVE", assignee_email="a@example.com")
    with pytest.raises(ValueError, match="suggestion-thread replies"):
        build_reply_comment_requests(suggestion_id="s1", content="bad", action="RESOLVE")
    with pytest.raises(ValueError, match="suggestion-thread replies"):
        build_reply_comment_requests(suggestion_id="s1", content="bad", assignee_email="a@example.com")

    with pytest.raises(ValueError, match="must not be empty"):
        build_insert_after_requests(rng, "", write_mode="EDIT")
    with pytest.raises(ValueError, match="must not be empty"):
        build_append_requests("", write_mode="EDIT")
    with pytest.raises(ValueError, match="must not be empty"):
        build_insert_comment_requests(rng, "")

    link_payload = build_link_requests(rng, "https://docs.google.com/document/d/abc/edit", required_revision_id="rev42")
    assert link_payload["writeControl"] == {"writeMode": "EDIT", "requiredRevisionId": "rev42"}


def test_url_tab_targeting_revision_control_and_zero_posts_on_rejected_match() -> None:
    posts: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=_two_tab_doc())
        posts.append(json.loads(request.content))
        return httpx.Response(200, json={"commentUpdateState": "ALL_SAVED", "replies": [{}]})

    client = _make_mock_client(handler)
    nested_url = "https://docs.google.com/document/d/doc_tabs/edit?tab=t.nested"

    client.append_text(nested_url, text=" more")
    assert posts[-1]["requests"][0]["insertText"]["endOfSegmentLocation"] == {"tabId": "t.nested"}

    client.comment(nested_url, quote="hello", text="note")
    assert posts[-1]["requests"][0]["insertComment"]["range"]["tabId"] == "t.nested"
    assert posts[-1]["writeControl"] == {"requiredRevisionId": "rev42"}

    client.link_text(nested_url, text="item", url="https://example.com")
    assert posts[-1]["requests"][0]["updateTextStyle"]["range"]["tabId"] == "t.nested"
    assert posts[-1]["writeControl"] == {"writeMode": "EDIT", "requiredRevisionId": "rev42"}

    # Rejected trailing newline sends ZERO POSTs
    before = len(posts)
    with pytest.raises(ValueError, match="protected structural newline"):
        client.replace_text(nested_url, find="hello item\n", replace="x")
    assert len(posts) == before

    # Stale URL ?tab= ID must NOT fall back to a tab whose title matches the stale ID
    doc_with_matching_title = _two_tab_doc()
    doc_with_matching_title["tabs"][0]["tabProperties"]["title"] = "t.deleted"
    stale_client = _make_mock_client(
        lambda r: (
            httpx.Response(200, json=doc_with_matching_title)
            if r.method == "GET"
            else (_ for _ in ()).throw(AssertionError("Should not POST for stale URL tab ID"))
        )
    )
    with pytest.raises(ValueError, match="not found"):
        stale_client.append_text("https://docs.google.com/document/d/doc_tabs/edit?tab=t.deleted", text="nope")

    # Explicitly empty --tab "" must fail with zero POSTs even when URL has ?tab=t.nested
    with pytest.raises(ValueError, match="Tab selector must not be empty"):
        stale_client.append_text(nested_url, text="nope", tab_id="")

    # Comment write_mode reports COMMENT and handles null writeControl safely
    comment_res = client.comment(nested_url, quote="hello", text="note")
    assert comment_res.write_mode == "COMMENT"

    # Direct EDIT mode skips pending insertions when resolving duplicate occurrences
    ins_doc = {
        "documentId": "doc_ins_edit",
        "revisionId": "rev7",
        "body": {
            "content": [
                {
                    "startIndex": 1,
                    "endIndex": 20,
                    "paragraph": {
                        "elements": [
                            {
                                "startIndex": 1,
                                "endIndex": 8,
                                "textRun": {"content": "Budget ", "suggestedInsertionIds": ["sug.1"]},
                            },
                            {"startIndex": 8, "endIndex": 15, "textRun": {"content": "Budget\n"}},
                        ]
                    },
                }
            ]
        },
    }
    edit_posts: list[dict] = []
    edit_client = _make_mock_client(
        lambda r: (
            httpx.Response(200, json=ins_doc)
            if r.method == "GET"
            else (edit_posts.append(json.loads(r.content)) or httpx.Response(200, json={"writeControl": None}))
        )
    )
    edit_client.replace_text("doc_ins_edit", find="Budget", replace="Plan", write_mode="EDIT")
    assert edit_posts[-1]["requests"][1]["deleteContentRange"]["range"] == {"startIndex": 8, "endIndex": 14}
    edit_client.link_text("doc_ins_edit", text="Budget", url="https://example.com")
    assert edit_posts[-1]["requests"][0]["updateTextStyle"]["range"] == {"startIndex": 8, "endIndex": 14}


def test_partial_comment_failure_raises_with_reread_warning() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=_two_tab_doc())
        return httpx.Response(
            200,
            json={"commentUpdateState": "ALL_FAILED_UNKNOWN_REASON", "replies": [{}, {}]},
        )

    client = _make_mock_client(handler)
    with pytest.raises(RuntimeError, match="Re-read the document before retrying"):
        client.replace_text("doc_tabs", find="hello", replace="hi", write_mode="SUGGEST")


def _tree_client(children: dict[str, list[dict[str, Any]]], queries: list[str]) -> GoogleDocsClient:
    """A client whose Drive holds ``children`` (folder ID -> its items)."""

    def handler(request: httpx.Request) -> httpx.Response:
        query = request.url.params["q"]
        queries.append(query)
        assert query.endswith(") and trashed = false")
        found = [{**item, "parents": [parent]} for parent, items in children.items() if f"'{parent}' in parents" in query for item in items]
        return httpx.Response(200, json={"files": found})

    return _make_mock_client(handler)


def test_list_folder_walks_subfolders_and_names_each_files_folder() -> None:
    folder = "application/vnd.google-apps.folder"
    queries: list[str] = []
    client = _tree_client(
        {
            "folder_123": [{"id": "home", "name": "NN_home", "modifiedTime": "2026-01-01"}, {"id": "merge", "name": "merge", "mimeType": folder}],
            "merge": [{"id": "skill", "name": "merge_skill", "modifiedTime": "2026-01-03"}, {"id": "docs", "name": "docs", "mimeType": folder}],
            # a loop back to a folder already listed must not be followed again
            "docs": [{"id": "hld", "name": "merge__hld", "modifiedTime": "2026-01-02"}, {"id": "merge", "name": "merge", "mimeType": folder}],
        },
        queries,
    )
    files = client.list_folder("folder_123")
    assert [(f["id"], f["folder"]) for f in files] == [("skill", "merge"), ("hld", "merge/docs"), ("home", "")]
    assert all("parents" not in f for f in files)
    assert len(queries) == 3


def test_list_folder_splits_many_folders_into_several_queries() -> None:
    folder = "application/vnd.google-apps.folder"
    subfolders = [{"id": f"sub_{n:02}", "name": f"s{n:02}", "mimeType": folder} for n in range(45)]
    queries: list[str] = []
    client = _tree_client({"folder_123": subfolders, "sub_00": [{"id": "a", "name": "A"}], "sub_44": [{"id": "b", "name": "B"}]}, queries)
    assert {(f["id"], f["folder"]) for f in client.list_folder("folder_123")} == {("a", "s00"), ("b", "s44")}
    assert len(queries) == 3


def test_list_folder_pagination_and_create_doc_multipart() -> None:
    seen_create_body: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/drive/v3/files":
            assert request.url.params["supportsAllDrives"] == "true"
            assert request.url.params["includeItemsFromAllDrives"] == "true"
            if request.url.params.get("pageToken") == "p2":
                return httpx.Response(200, json={"files": [{"id": "f2", "name": "Two"}]})
            return httpx.Response(
                200,
                json={"nextPageToken": "p2", "files": [{"id": "f1", "name": "One"}]},
            )
        if request.method == "POST" and request.url.path == "/upload/drive/v3/files":
            assert request.url.params["supportsAllDrives"] == "true"
            seen_create_body.append(request.content)
            return httpx.Response(200, json={"id": "new_doc_1", "name": "Created"})
        if request.method == "GET" and request.url.path == "/v1/documents/new_doc_1":
            return httpx.Response(
                200,
                json={"documentId": "new_doc_1", "tabs": [{"tabProperties": {"tabId": "t.0"}, "documentTab": {"body": {"content": []}}}]},
            )
        if request.method == "POST" and request.url.path == "/v1/documents/new_doc_1:batchUpdate":
            payload = json.loads(request.content)
            assert payload["requests"][0]["updateDocumentStyle"]["documentStyle"]["documentFormat"]["documentMode"] == "PAGELESS"
            return httpx.Response(200, json={"replies": [{}]})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = _make_mock_client(handler)
    files = client.list_folder("folder_123")
    assert [f["id"] for f in files] == ["f1", "f2"]

    created = client.create_doc("Created", folder_id_or_url="folder_123", markdown="# Hi 🚀\n")
    assert created["document_id"] == "new_doc_1"
    raw_body = seen_create_body[0].decode("utf-8")
    assert '"application/vnd.google-apps.document"' in raw_body
    assert '"parents": ["folder_123"]' in raw_body
    assert "# Hi 🚀" in raw_body


@pytest.mark.skipif(
    not hasattr(__import__("os"), "supports_dir_fd") or __import__("os").name != "posix",
    reason="POSIX dir_fd containment test",
)
def test_export_markdown_cli_and_mcp_containment_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/v1/documents/doc_abc"
        assert request.url.params["suggestionsViewMode"] == "PREVIEW_WITHOUT_SUGGESTIONS"
        assert request.url.params["includeTabsContent"] == "true"
        assert "commentsViewMode" not in request.url.params
        return httpx.Response(
            200,
            json={
                "documentId": "doc_abc",
                "title": "Title",
                "tabs": [
                    {
                        "tabProperties": {"tabId": "t.0", "title": "Tab 1"},
                        "documentTab": {
                            "body": {
                                "content": [
                                    {
                                        "paragraph": {
                                            "paragraphStyle": {"namedStyleType": "HEADING_1"},
                                            "elements": [{"textRun": {"content": "Title\n"}}],
                                        }
                                    },
                                    {
                                        "paragraph": {
                                            "paragraphStyle": {"namedStyleType": "NORMAL_TEXT"},
                                            "elements": [
                                                {"textRun": {"content": "Hello "}},
                                                {"textRun": {"content": "world", "textStyle": {"link": {"url": "https://example.com"}}}},
                                                {"textRun": {"content": ".\n"}},
                                            ],
                                        }
                                    },
                                ]
                            }
                        },
                    }
                ],
            },
        )

    client = _make_mock_client(handler)

    inline = client.export_markdown("doc_abc")
    assert inline["export_mode"] == "docs_accepted"
    assert inline["markdown"] == "# Title\n\nHello [world](https://example.com).\n"

    dest = tmp_path / "docs" / "exported.md"
    saved = client.export_markdown("https://docs.google.com/document/d/doc_abc/edit", output_path=dest)
    assert saved["output_path"] == str(dest)
    assert dest.read_text(encoding="utf-8") == "# Title\n\nHello [world](https://example.com).\n"

    # MCP boundary: writing disabled without NN_GDOCS_EXPORT_DIR
    monkeypatch.delenv("NN_GDOCS_EXPORT_DIR", raising=False)
    monkeypatch.setattr(mcp_server, "_client", lambda: _make_mock_client(handler))
    assert mcp_server.gdocs_export_md("doc_abc")["markdown"].startswith("# Title")
    with pytest.raises(ValueError, match="NN_GDOCS_EXPORT_DIR"):
        mcp_server.gdocs_export_md("doc_abc", output_path=str(tmp_path / "out.md"))

    # MCP boundary: containment and no-overwrite by default
    export_root = tmp_path / "exports"
    export_root.mkdir()
    monkeypatch.setenv("NN_GDOCS_EXPORT_DIR", str(export_root))
    with pytest.raises(ValueError, match="escapes configured export directory"):
        mcp_server.gdocs_export_md("doc_abc", output_path="../escape.md")
    with pytest.raises(ValueError, match="export root directory itself"):
        mcp_server.gdocs_export_md("doc_abc", output_path=".")

    existing = export_root / "already.md"
    existing.write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        mcp_server.gdocs_export_md("doc_abc", output_path="already.md")
    assert existing.read_text(encoding="utf-8") == "keep me"

    ok = mcp_server.gdocs_export_md("doc_abc", output_path="already.md", overwrite=True)
    assert ok["output_path"] == str(existing.resolve())
    assert existing.read_text(encoding="utf-8").startswith("# Title")
    assert (existing.stat().st_mode & 0o777) == 0o600

    # New export with overwrite=False creates 0600 file and leaves no temp artifacts
    fresh = export_root / "fresh.md"
    mcp_server.gdocs_export_md("doc_abc", output_path="fresh.md", overwrite=False)
    assert (fresh.stat().st_mode & 0o777) == 0o600
    assert list(export_root.glob("*.tmp")) == []

    # Long valid filename (220 bytes) succeeds because temp filename is fixed-length
    long_name = "a" * 217 + ".md"
    long_res = mcp_server.gdocs_export_md("doc_abc", output_path=long_name, overwrite=False)
    assert Path(long_res["output_path"]).exists()

    # Symlink escape inside export_root must be rejected
    outside = tmp_path / "outside.md"
    outside.write_text("secret", encoding="utf-8")
    symlink_file = export_root / "escape_link.md"
    symlink_file.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes configured export directory"):
        mcp_server.gdocs_export_md("doc_abc", output_path="escape_link.md", overwrite=True)
    assert outside.read_text(encoding="utf-8") == "secret"

    # SMB fallback when os.link raises EOPNOTSUPP preserves overwrite=False and 0600 mode
    import errno as _errno

    def fake_link(*_args, **_kwargs):
        raise OSError(_errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr("nn_gdocs.google_docs_client.os.link", fake_link)
    monkeypatch.setattr("nn_gdocs.google_docs_client._supports_safe_dir_fd", lambda: True)
    smb_file = export_root / "smb_doc.md"
    mcp_server.gdocs_export_md("doc_abc", output_path="smb_doc.md", overwrite=False)
    assert smb_file.read_text(encoding="utf-8").startswith("# Title")
    assert (smb_file.stat().st_mode & 0o777) == 0o600
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        mcp_server.gdocs_export_md("doc_abc", output_path="smb_doc.md", overwrite=False)

    # SMB fallback cleans up partial file on mid-write/fsync failure so retries are not blocked
    real_fsync = __import__("os").fsync
    fsync_calls = 0

    def fail_second_fsync(fd: int) -> None:
        nonlocal fsync_calls
        fsync_calls += 1
        if fsync_calls == 2:
            raise OSError("disk full during smb fallback fsync")
        real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr("nn_gdocs.google_docs_client.os.fsync", fail_second_fsync)
        failed_smb = export_root / "smb_fail.md"
        with pytest.raises(OSError, match="disk full during smb fallback fsync"):
            mcp_server.gdocs_export_md("doc_abc", output_path="smb_fail.md", overwrite=False)
        assert fsync_calls == 2
        assert not failed_smb.exists()

    # CLI atomic export preserves existing file if os.replace fails
    cli_dest = tmp_path / "keep.md"
    cli_dest.write_text("original bytes", encoding="utf-8")
    replace_called = False

    def fail_replace(*_a, **_kw) -> None:
        nonlocal replace_called
        replace_called = True
        raise OSError("disk full during replace")

    with monkeypatch.context() as mp:
        mp.setattr("nn_gdocs.google_docs_client.os.replace", fail_replace)
        with pytest.raises(OSError, match="disk full during replace"):
            client.export_markdown("doc_abc", output_path=cli_dest, overwrite=True)
    assert replace_called is True
    assert cli_dest.read_text(encoding="utf-8") == "original bytes"


def test_unescape_google_markdown_strips_safe_prose_escapes_and_preserves_rendering() -> None:
    raw = (
        r"Status: \#placeholder · run \~/.local/share/nn-gdocs-venv/bin/nn-gdocs \--account claude "
        r"watch 1\_abc\_def \--to nn-leader \--interval 60\." + "\n"
        r"Header: \[YYYY-MM-DD HH:MM PST — nn-leader → agy\] and pull\_request\_merge." + "\n"
        r"Keep HTML \<agent\>, emphasis \*bold\*, newline \n, backslash \\-, and `code \_ stays`." + "\n"
        r"Escaped backtick \` then \--still-unescaped." + "\n"
        r"\# Not a heading" + "\n"
        r"\- Not a bullet" + "\n"
        r"1\. Not an ordered list" + "\n"
        "| col1 | a \\| b \\--flag |\n"
        "````markdown\n"
        "```\n"
        r"echo '\--still-inside-4-tick-fence' \#stay" + "\n"
        "```\n"
        "````\n"
    )
    cleaned = unescape_google_markdown(raw)
    assert cleaned == (
        "Status: #placeholder · run ~/.local/share/nn-gdocs-venv/bin/nn-gdocs --account claude "
        "watch 1_abc_def --to nn-leader --interval 60.\n"
        "Header: [YYYY-MM-DD HH:MM PST — nn-leader → agy] and pull_request_merge.\n"
        r"Keep HTML \<agent\>, emphasis \*bold\*, newline \n, backslash \-, and `code \_ stays`." + "\n"
        r"Escaped backtick \` then --still-unescaped." + "\n"
        r"\# Not a heading" + "\n"
        r"\- Not a bullet" + "\n"
        r"1\. Not an ordered list" + "\n"
        "| col1 | a \\| b --flag |\n"
        "````markdown\n"
        "```\n"
        r"echo '\--still-inside-4-tick-fence' \#stay" + "\n"
        "```\n"
        "````\n"
    )


def test_export_markdown_unescape_option(tmp_path: Path) -> None:
    raw = r"Run \~/.local/bin/nn-gdocs \--to nn-leader 1\_abc." + "\n"
    expected = "Run ~/.local/bin/nn-gdocs --to nn-leader 1_abc.\n"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/drive/v3/files/doc_esc/export"
        return httpx.Response(200, text=raw)

    client = _make_mock_client(handler)
    assert client.export_markdown("doc_esc", drive_export=True)["markdown"] == raw
    res_inline = client.export_markdown("doc_esc", drive_export=True, unescape=True)
    assert res_inline["export_mode"] == "drive_markdown"
    assert res_inline["markdown"] == expected
    assert res_inline["bytes"] == len(expected.encode())
    dest = tmp_path / "inst.md"
    res_file = client.export_markdown("doc_esc", output_path=dest, drive_export=True, unescape=True)
    assert res_file["output_path"] == str(dest)
    assert dest.read_text(encoding="utf-8") == expected


def test_cli_and_mcp_export_wire_unescape_flag(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from nn_gdocs import nn_gdocs__cli as cli

    class _FakeExportClient:
        def __init__(self, account: str | None = None) -> None:
            self.account = account

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> None:
            pass

        def export_markdown(
            self,
            doc: str,
            *,
            output_path: Path | str | None = None,
            allowed_dir: str | None = None,
            overwrite: bool = True,
            unescape: bool = False,
            tab_id: str | None = None,
            drive_export: bool = False,
            pending_suggestions: str = "exclude",
        ) -> dict[str, Any]:
            return {
                "doc": doc,
                "output_path": str(output_path) if output_path else None,
                "unescape": unescape,
                "tab_id": tab_id,
                "drive_export": drive_export,
                "pending_suggestions": pending_suggestions,
            }

    monkeypatch.setattr(cli, "GoogleDocsClient", _FakeExportClient)
    monkeypatch.setattr(mcp_server, "_client", lambda: _FakeExportClient())

    assert cli.run_nn_gdocs_cli(["export", "doc_esc", "--drive-export", "--unescape"]) == 0
    out_drive = json.loads(capsys.readouterr().out)
    assert out_drive["unescape"] is True and out_drive["drive_export"] is True

    assert cli.run_nn_gdocs_cli(["export", "doc_esc", "--tab", "t.1"]) == 0
    out_docs = json.loads(capsys.readouterr().out)
    assert out_docs["unescape"] is False and out_docs["drive_export"] is False and out_docs["tab_id"] == "t.1"

    mcp_drive = mcp_server.gdocs_export_md("doc_esc", drive_export=True, unescape=True)
    assert mcp_drive["unescape"] is True and mcp_drive["drive_export"] is True
    mcp_docs = mcp_server.gdocs_export_md("doc_esc", tab_id="t.1")
    assert mcp_docs["unescape"] is False and mcp_docs["drive_export"] is False and mcp_docs["tab_id"] == "t.1"


def test_drive_error_reasons_are_surfaced_without_raw_message_leak() -> None:
    body = json.dumps(
        {
            "error": {
                "code": 403,
                "message": "PRIVATE_FILENAME_SHOULD_NOT_LEAK",
                "errors": [{"reason": "exportSizeLimitExceeded"}],
            }
        }
    )
    client = _make_mock_client(lambda _r: httpx.Response(403, text=body))
    with pytest.raises(RuntimeError) as exc_info:
        client.export_markdown("doc_big")
    msg = str(exc_info.value)
    assert "exportSizeLimitExceeded" in msg
    assert "PRIVATE_FILENAME_SHOULD_NOT_LEAK" not in msg


def test_mcp_export_unsupported_platform_fails_before_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    export_root = tmp_path / "exports"
    export_root.mkdir()
    monkeypatch.setenv("NN_GDOCS_EXPORT_DIR", str(export_root))
    monkeypatch.setattr("nn_gdocs.google_docs_client._supports_safe_dir_fd", lambda: False)
    fetch_called = False

    def fail_if_fetched(_req: httpx.Request) -> httpx.Response:
        nonlocal fetch_called
        fetch_called = True
        return httpx.Response(200, text="should not run")

    monkeypatch.setattr(mcp_server, "_client", lambda: _make_mock_client(fail_if_fetched))
    with pytest.raises(RuntimeError, match="POSIX dir_fd"):
        mcp_server.gdocs_export_md("doc_abc", output_path="win.md")
    assert fetch_called is False


def test_client_context_manager_closes_only_owned_http_client() -> None:
    injected = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})))
    c_injected = GoogleDocsClient.__new__(GoogleDocsClient)
    c_injected._owns_http = False
    c_injected._http = injected
    with c_injected:
        pass
    assert not injected.is_closed
    injected.close()

    owned = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})))
    c_owned = GoogleDocsClient.__new__(GoogleDocsClient)
    c_owned._owns_http = True
    c_owned._http = owned
    with c_owned:
        pass
    assert owned.is_closed


# Inline clickable links, link preservation, suggestion reject/delete, and auto-Pageless.


def test_parse_inline_links_handles_multiple_links_and_utf16_emoji() -> None:
    plain, spans = parse_inline_links("See 🚀 [NN Glossary](https://docs.google.com/document/d/abc/edit) and [Home](https://example.com).")
    assert plain == "See 🚀 NN Glossary and Home."
    assert len(spans) == 2
    # "See " (4) + "🚀" (2 UTF-16 units) + " " (1) = 7
    assert spans[0].utf16_start == 7
    assert spans[0].utf16_end == 7 + len("NN Glossary")
    assert spans[0].url == "https://docs.google.com/document/d/abc/edit"
    assert spans[1].url == "https://example.com"


def test_parse_inline_links_ignores_non_http_and_plain_brackets() -> None:
    plain, spans = parse_inline_links("[2026-12-04 — agy] click [bad](javascript:alert(1))")
    assert plain == "[2026-12-04 — agy] click [bad](javascript:alert(1))"
    assert spans == []


def test_parse_inline_links_handles_balanced_parens_and_crlf_with_emoji() -> None:
    plain, spans = parse_inline_links("Line 1\r\n🚀 [Mercury](https://en.wikipedia.org/wiki/Mercury_(planet)) ok")
    assert plain == "Line 1\n🚀 Mercury ok"
    assert len(spans) == 1
    # "Line 1\n" (7) + "🚀" (2 UTF-16) + " " (1) = 10
    assert spans[0].utf16_start == 10
    assert spans[0].utf16_end == 10 + len("Mercury")
    assert spans[0].url == "https://en.wikipedia.org/wiki/Mercury_(planet)"


def test_build_replace_clears_inherited_link_on_mixed_trailing_anchor() -> None:
    doc: dict[str, Any] = {
        "body": {
            "content": [
                {
                    "paragraph": {
                        "elements": [
                            {"startIndex": 1, "endIndex": 5, "textRun": {"content": "See "}},
                            {
                                "startIndex": 5,
                                "endIndex": 13,
                                "textRun": {
                                    "content": "Glossary",
                                    "textStyle": {"link": {"url": "https://old.example.com"}},
                                },
                            },
                            {"startIndex": 13, "endIndex": 15, "textRun": {"content": ".\n"}},
                        ]
                    },
                    "startIndex": 1,
                    "endIndex": 15,
                }
            ]
        }
    }
    mixed = find_text_range(doc, "See Gloss")
    assert mixed.link_url is None
    assert mixed.ends_in_link is True

    payload = build_replace_requests(mixed, "Plain replacement", write_mode="EDIT")
    reqs = payload["requests"]
    assert [next(iter(r)) for r in reqs] == ["insertText", "updateTextStyle", "deleteContentRange"]
    assert reqs[1]["updateTextStyle"]["textStyle"] == {}
    assert reqs[1]["updateTextStyle"]["fields"] == "link"

    # Also verify internal link (headingId) clears on insert_after and suggested link removal renders cleanly!
    internal_anchor = TextRange(start_index=1, end_index=8, tab_id="t.0", link_url=None, ends_in_link=True)
    ins_after_link = build_insert_after_requests(internal_anchor, " (note)", write_mode="EDIT")
    assert [next(iter(r)) for r in ins_after_link["requests"]] == ["insertText", "updateTextStyle"]
    assert ins_after_link["requests"][1]["updateTextStyle"]["textStyle"] == {}


def test_render_document_markdown_clears_suggested_removed_link_on_insertion() -> None:
    raw_doc: dict[str, Any] = {
        "documentId": "doc_1",
        "title": "Demo",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Tab 1"},
                "documentTab": {
                    "body": {
                        "content": [
                            {
                                "startIndex": 1,
                                "endIndex": 15,
                                "paragraph": {
                                    "elements": [
                                        {
                                            "startIndex": 1,
                                            "endIndex": 12,
                                            "textRun": {
                                                "content": "Plain text\n",
                                                "suggestedInsertionIds": ["suggest.1"],
                                                "textStyle": {"link": {"url": "https://old.example.com"}},
                                                "suggestedTextStyleChanges": {
                                                    "suggest.1": {
                                                        "textStyle": {},
                                                        "textStyleSuggestionState": {"linkSuggested": True},
                                                    }
                                                },
                                            },
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                },
            }
        ],
    }
    rendered = render_document_markdown(raw_doc)
    assert rendered["links"] == []
    assert "[+SUGGESTED_INS:Plain text]" in rendered["text"]


def test_parse_inline_links_strips_docs_control_and_pua_chars_before_offsets() -> None:
    plain, spans = parse_inline_links("\x0c\ue000[Home](https://example.com) now")
    assert plain == "Home now"
    assert len(spans) == 1
    assert (spans[0].utf16_start, spans[0].utf16_end, spans[0].url) == (0, 4, "https://example.com")

    # Supplementary private-use chars (outside BMP U+E000-U+F8FF) are preserved as 2 UTF-16 units.
    supp_plain, supp_spans = parse_inline_links("\U000f0001[Home](https://example.com) now")
    assert supp_plain == "\U000f0001Home now"
    assert len(supp_spans) == 1
    assert (supp_spans[0].utf16_start, supp_spans[0].utf16_end, supp_spans[0].url) == (
        2,
        6,
        "https://example.com",
    )


def test_build_replace_requests_rejects_replacement_that_normalizes_to_empty() -> None:
    target = TextRange(start_index=1, end_index=5, tab_id="t.0")
    with pytest.raises(ValueError, match="normalizing stripped characters"):
        build_replace_requests(target, "\x0c", write_mode="EDIT")
    # Explicit empty string still performs deletion cleanly.
    deleted = build_replace_requests(target, "", write_mode="EDIT")
    assert [next(iter(r)) for r in deleted["requests"]] == ["deleteContentRange"]


def test_replace_preserves_internal_bookmark_link_by_default() -> None:
    doc: dict[str, Any] = {
        "body": {
            "content": [
                {
                    "paragraph": {
                        "elements": [
                            {"startIndex": 1, "endIndex": 5, "textRun": {"content": "See "}},
                            {
                                "startIndex": 5,
                                "endIndex": 14,
                                "textRun": {
                                    "content": "Section 2",
                                    "textStyle": {"link": {"bookmarkId": "kix.bm42"}},
                                },
                            },
                            {"startIndex": 14, "endIndex": 16, "textRun": {"content": ".\n"}},
                        ]
                    },
                    "startIndex": 1,
                    "endIndex": 16,
                }
            ]
        }
    }
    target = find_text_range(doc, "Section 2")
    assert target.link == {"bookmarkId": "kix.bm42"}
    assert target.link_url is None
    assert target.ends_in_link is True

    preserved = build_replace_requests(target, "Section 2b", write_mode="EDIT", preserve_link=True)
    assert preserved["requests"][1]["updateTextStyle"]["textStyle"] == {"link": {"bookmarkId": "kix.bm42"}}

    cleared = build_replace_requests(target, "Section 2b", write_mode="EDIT", preserve_link=False)
    assert cleared["requests"][1]["updateTextStyle"]["textStyle"] == {}


def test_render_document_markdown_marks_style_only_suggested_link_removal() -> None:
    raw_doc: dict[str, Any] = {
        "documentId": "doc_1",
        "title": "Demo",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Tab 1"},
                "documentTab": {
                    "body": {
                        "content": [
                            {
                                "startIndex": 1,
                                "endIndex": 15,
                                "paragraph": {
                                    "elements": [
                                        {
                                            "startIndex": 1,
                                            "endIndex": 12,
                                            "textRun": {
                                                "content": "NN Glossary\n",
                                                "textStyle": {"link": {"url": "https://old.example.com"}},
                                                "suggestedTextStyleChanges": {
                                                    "suggest.rm1": {
                                                        "textStyle": {},
                                                        "textStyleSuggestionState": {"linkSuggested": True},
                                                    },
                                                    "suggest.rm2": {
                                                        "textStyle": {},
                                                        "textStyleSuggestionState": {"linkSuggested": True},
                                                    },
                                                },
                                            },
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                },
            }
        ],
    }
    rendered = render_document_markdown(raw_doc)
    assert rendered["links"] == []
    assert "[-SUGGESTED_LINK:NN Glossary]" in rendered["text"]
    assert "(https://old.example.com)" not in rendered["text"]
    assert any(s["type"] == "style" and s["ids"] == ["suggest.rm1", "suggest.rm2"] and s["url"] is None for s in rendered["suggestions"])


def test_render_document_markdown_marks_style_only_suggested_internal_link_as_addition() -> None:
    raw_doc: dict[str, Any] = {
        "documentId": "doc_1",
        "title": "Demo",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Tab 1"},
                "documentTab": {
                    "body": {
                        "content": [
                            {
                                "startIndex": 1,
                                "endIndex": 15,
                                "paragraph": {
                                    "elements": [
                                        {
                                            "startIndex": 1,
                                            "endIndex": 10,
                                            "textRun": {
                                                "content": "Section 2\n",
                                                "suggestedTextStyleChanges": {
                                                    "suggest.bm1": {
                                                        "textStyle": {"link": {"bookmarkId": "kix.bm42"}},
                                                        "textStyleSuggestionState": {"linkSuggested": True},
                                                    }
                                                },
                                            },
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                },
            }
        ],
    }
    rendered = render_document_markdown(raw_doc)
    assert "[+SUGGESTED_LINK:Section 2]" in rendered["text"]
    assert "[-SUGGESTED_LINK:" not in rendered["text"]


def test_pageless_builder_resolves_tab_title_on_update_document_style() -> None:
    raw_doc: dict[str, Any] = {
        "tabs": [
            {
                "tabProperties": {"tabId": "t.real", "title": "Notes"},
                "documentTab": {"body": {"content": []}},
            }
        ]
    }
    payload = build_pageless_and_table_width_requests(raw_doc, tab_id="Notes")
    assert payload["requests"][0]["updateDocumentStyle"]["tabId"] == "t.real"


def test_build_append_requests_rejects_inline_links_without_insert_index() -> None:
    with pytest.raises(ValueError, match="insert_index"):
        build_append_requests(
            "See [Home](https://example.com)",
            write_mode="EDIT",
        )


def test_create_doc_pageless_failure_reports_created_doc_id_and_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and "drive/v3/files" in str(request.url):
            return httpx.Response(200, json={"id": "ORPHANDOC1234567890", "name": "Test"})
        if request.method == "POST" and ":batchUpdate" in str(request.url):
            return httpx.Response(
                500,
                json={"error": {"code": 500, "status": "INTERNAL", "message": "secret_internal_detail"}},
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    class _FakeCreds:
        token = "tok"
        valid = True

    monkeypatch.setattr("nn_gdocs.google_docs_client.resolve_account", lambda a: "agy")
    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda a, force_refresh=False: _FakeCreds())

    http = httpx.Client(transport=httpx.MockTransport(handler))
    with GoogleDocsClient("agy", http_client=http) as client, pytest.raises(RuntimeError) as exc_info:
        client.create_doc("Test")
    msg = str(exc_info.value)
    assert "ORPHANDOC1234567890" in msg
    assert "https://docs.google.com/document/d/ORPHANDOC1234567890/edit" in msg
    assert "secret_internal_detail" not in msg


def test_reject_and_delete_suggestion_403_error_does_not_leak_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={
                "error": {
                    "code": 403,
                    "status": "PERMISSION_DENIED",
                    "message": "RAW_SECRET_LEAK_TOKEN_999",
                }
            },
        )

    class _FakeCreds:
        token = "tok"
        valid = True

    monkeypatch.setattr("nn_gdocs.google_docs_client.resolve_account", lambda a: "agy")
    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda a, force_refresh=False: _FakeCreds())

    http = httpx.Client(transport=httpx.MockTransport(handler))
    with GoogleDocsClient("agy", http_client=http) as client:
        with pytest.raises(RuntimeError) as exc1:
            client.delete_suggestion("DOC12345678901234567", suggestion_id="suggest.other")
        with pytest.raises(RuntimeError) as exc2:
            client.reject_suggestion("DOC12345678901234567", suggestion_id="suggest.bad")
    for err in (str(exc1.value), str(exc2.value)):
        assert "HTTP 403" in err
        assert "PERMISSION_DENIED" in err
        assert "RAW_SECRET_LEAK_TOKEN_999" not in err


def test_render_document_markdown_surfaces_style_only_suggested_link() -> None:
    raw_doc: dict[str, Any] = {
        "documentId": "doc_1",
        "title": "Demo",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Tab 1"},
                "documentTab": {
                    "body": {
                        "content": [
                            {
                                "startIndex": 1,
                                "endIndex": 20,
                                "paragraph": {
                                    "elements": [
                                        {
                                            "startIndex": 1,
                                            "endIndex": 12,
                                            "textRun": {
                                                "content": "NN Glossary\n",
                                                "textStyle": {"link": {"url": "https://old.example.com"}},
                                                "suggestedTextStyleChanges": {
                                                    "suggest.link1": {
                                                        "textStyle": {"link": {"url": "https://new.example.com"}},
                                                        "textStyleSuggestionState": {"linkSuggested": True},
                                                    }
                                                },
                                            },
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                },
            }
        ],
    }
    rendered = render_document_markdown(raw_doc)
    assert "[+SUGGESTED_LINK:[NN Glossary](https://new.example.com)]" in rendered["text"]
    assert rendered["links"] == [{"text": "NN Glossary", "url": "https://new.example.com"}]
    assert any(s["type"] == "style" and s["ids"] == ["suggest.link1"] and s["url"] == "https://new.example.com" for s in rendered["suggestions"])


def test_find_text_range_captures_uniform_link_url_only() -> None:
    doc: dict[str, Any] = {
        "body": {
            "content": [
                {
                    "paragraph": {
                        "elements": [
                            {"startIndex": 1, "endIndex": 5, "textRun": {"content": "See "}},
                            {
                                "startIndex": 5,
                                "endIndex": 16,
                                "textRun": {
                                    "content": "NN Glossary",
                                    "textStyle": {"link": {"url": "https://docs.google.com/document/d/GLOSS/edit"}},
                                },
                            },
                            {"startIndex": 16, "endIndex": 18, "textRun": {"content": ".\n"}},
                        ]
                    },
                    "startIndex": 1,
                    "endIndex": 18,
                }
            ]
        }
    }
    linked = find_text_range(doc, "NN Glossary")
    assert linked.link_url == "https://docs.google.com/document/d/GLOSS/edit"

    partial = find_text_range(doc, "See NN Glossary")
    assert partial.link_url is None


def test_build_replace_requests_preserves_existing_link_by_default() -> None:
    target = TextRange(
        start_index=5,
        end_index=16,
        tab_id="t.0",
        link_url="https://docs.google.com/document/d/GLOSS/edit",
    )
    payload = build_replace_requests(target, "NN Glossary (v2)", write_mode="EDIT")
    reqs = payload["requests"]
    assert [next(iter(r)) for r in reqs] == ["insertText", "updateTextStyle", "deleteContentRange"]
    style = reqs[1]["updateTextStyle"]
    assert style["range"] == {"startIndex": 16, "endIndex": 16 + len("NN Glossary (v2)"), "tabId": "t.0"}
    assert style["textStyle"] == {"link": {"url": "https://docs.google.com/document/d/GLOSS/edit"}}


def test_build_replace_requests_inline_link_overrides_old_link_and_clears_plain_text() -> None:
    target = TextRange(
        start_index=5,
        end_index=16,
        tab_id="t.0",
        link_url="https://old.example.com",
    )
    payload = build_replace_requests(
        target,
        "See [New Doc](https://new.example.com) now",
        write_mode="SUGGEST",
    )
    reqs = payload["requests"]
    # insertText -> clear inherited link -> apply inline link -> deleteContentRange
    assert [next(iter(r)) for r in reqs] == [
        "insertText",
        "updateTextStyle",
        "updateTextStyle",
        "deleteContentRange",
    ]
    assert reqs[0]["insertText"]["text"] == "See New Doc now"
    assert reqs[1]["updateTextStyle"]["textStyle"] == {}
    assert reqs[2]["updateTextStyle"]["textStyle"] == {"link": {"url": "https://new.example.com"}}
    assert reqs[2]["updateTextStyle"]["range"]["startIndex"] == 16 + 4
    assert reqs[2]["updateTextStyle"]["range"]["endIndex"] == 16 + 11


def test_build_insert_after_and_append_inline_links() -> None:
    anchor = TextRange(start_index=1, end_index=10, tab_id="t.0")
    ins = build_insert_after_requests(
        anchor,
        " — see [Home](https://docs.google.com/document/d/H/edit)",
        write_mode="SUGGEST",
    )
    assert [next(iter(r)) for r in ins["requests"]] == ["insertText", "updateTextStyle"]
    assert ins["requests"][0]["insertText"]["text"] == " — see Home"
    assert ins["requests"][1]["updateTextStyle"]["range"]["startIndex"] == 10 + 7

    app = build_append_requests(
        "\nSee [Home](https://docs.google.com/document/d/H/edit)",
        write_mode="EDIT",
        tab_id="t.0",
        insert_index=40,
        required_revision_id="rev1",
    )
    assert [next(iter(r)) for r in app["requests"]] == ["insertText", "updateTextStyle"]
    assert app["requests"][0]["insertText"]["location"] == {"index": 40, "tabId": "t.0"}


def test_reject_and_delete_suggestion_builders_and_validation() -> None:
    assert build_reject_suggestion_requests("suggest.abc") == {"requests": [{"rejectSuggestion": {"suggestionId": "suggest.abc"}}]}
    assert build_delete_suggestion_requests("suggest.abc") == {"requests": [{"deleteSuggestion": {"suggestionId": "suggest.abc"}}]}
    with pytest.raises(ValueError, match="suggestion_id"):
        build_reject_suggestion_requests("   ")
    with pytest.raises(ValueError, match="suggestion_id"):
        build_delete_suggestion_requests("")


def test_pageless_and_table_width_requests_builder() -> None:
    raw_doc: dict[str, Any] = {
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Tab 1"},
                "documentTab": {
                    "body": {
                        "content": [
                            {
                                "startIndex": 10,
                                "endIndex": 50,
                                "table": {
                                    "tableRows": [
                                        {
                                            "tableCells": [
                                                {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Name"}}]}}]},
                                                {"content": [{"paragraph": {"elements": [{"textRun": {"content": "A much longer description column"}}]}}]},
                                            ]
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                },
            }
        ]
    }
    payload = build_pageless_and_table_width_requests(raw_doc)
    reqs = payload["requests"]
    assert reqs[0]["updateDocumentStyle"]["documentStyle"]["documentFormat"]["documentMode"] == "PAGELESS"
    assert reqs[0]["updateDocumentStyle"]["tabId"] == "t.0"
    assert len(reqs) == 3  # 1 doc style + 2 columns
    w0 = reqs[1]["updateTableColumnProperties"]["tableColumnProperties"]["width"]["magnitude"]
    w1 = reqs[2]["updateTableColumnProperties"]["tableColumnProperties"]["width"]["magnitude"]
    assert w1 > w0 >= 75.0


def test_create_doc_applies_pageless_by_default_and_skips_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.method == "POST" and "drive/v3/files" in str(request.url):
            return httpx.Response(200, json={"id": "NEWDOC12345678901234", "name": "Test"})
        if request.method == "POST" and ":batchUpdate" in str(request.url):
            return httpx.Response(200, json={"replies": [{}]})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    class _FakeCreds:
        token = "tok"
        valid = True

    monkeypatch.setattr("nn_gdocs.google_docs_client.resolve_account", lambda a: "agy")
    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda a, force_refresh=False: _FakeCreds())

    http = httpx.Client(transport=httpx.MockTransport(handler))
    with GoogleDocsClient("agy", http_client=http) as client:
        res1 = client.create_doc("Test")
        assert res1["pageless"] is True
        assert any(":batchUpdate" in u for _, u in calls)

        calls.clear()
        res2 = client.create_doc("Test Pages", pageless=False)
        assert res2["pageless"] is False
        assert not any(":batchUpdate" in u for _, u in calls)


def test_client_headers_auto_refreshes_expired_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    refreshed = []

    class _ExpiredCreds:
        token = "old_tok"
        valid = False

    class _FreshCreds:
        token = "new_tok"
        valid = True

    def fake_load(account: str, force_refresh: bool = False) -> Any:
        if not refreshed:
            refreshed.append("init")
            return _ExpiredCreds()
        refreshed.append("refreshed")
        return _FreshCreds()

    monkeypatch.setattr("nn_gdocs.google_docs_client.resolve_account", lambda a: "agy")
    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", fake_load)

    with GoogleDocsClient("agy") as client:
        hdrs = client._headers()
        assert hdrs == {"Authorization": "Bearer new_tok"}
        assert refreshed == ["init", "refreshed"]


def test_render_document_markdown_surfaces_suggested_inline_links() -> None:
    raw_doc: dict[str, Any] = {
        "documentId": "doc_1",
        "title": "Demo",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Tab 1"},
                "documentTab": {
                    "body": {
                        "content": [
                            {
                                "startIndex": 1,
                                "endIndex": 20,
                                "paragraph": {
                                    "elements": [
                                        {
                                            "startIndex": 1,
                                            "endIndex": 18,
                                            "textRun": {
                                                "content": "Clickable Target\n",
                                                "suggestedInsertionIds": ["suggest.1"],
                                                "textStyle": {},
                                                "suggestedTextStyleChanges": {
                                                    "suggest.1": {
                                                        "textStyle": {"link": {"url": "https://example.com/new"}},
                                                        "textStyleSuggestionState": {"linkSuggested": True},
                                                    }
                                                },
                                            },
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                },
            }
        ],
    }
    rendered = render_document_markdown(raw_doc)
    assert "[+SUGGESTED_INS:[Clickable Target](https://example.com/new)]" in rendered["text"]
    assert rendered["links"] == [{"text": "Clickable Target", "url": "https://example.com/new"}]


def test_build_replace_all_requests_handles_headings_fences_links_and_empty_body() -> None:
    md = "## 1. Status\nSee [NN Home](https://example.com/home) 🚀.\n```\n# not a heading\n```\n### Details\nDone.\n"
    payload = build_replace_all_requests(md, body_end=42, tab_id="t.0", required_revision_id="rev-9")
    reqs = payload["requests"]
    assert payload["writeControl"] == {"writeMode": "EDIT", "requiredRevisionId": "rev-9"}
    # First op deletes [1, 42); second inserts plain text at index 1
    assert reqs[0] == {"deleteContentRange": {"range": {"startIndex": 1, "endIndex": 42, "tabId": "t.0"}}}
    inserted = reqs[1]["insertText"]["text"]
    assert inserted.startswith("1. Status\nSee NN Home 🚀.\n```\n# not a heading\n```\nDetails\nDone.")
    # Third resets paragraph style to NORMAL_TEXT and spacing; fourth clears old bullets; fifth clears stale links with textStyle={}
    assert reqs[2]["updateParagraphStyle"]["paragraphStyle"] == {"namedStyleType": "NORMAL_TEXT"}
    assert reqs[2]["updateParagraphStyle"]["fields"] == "namedStyleType,spaceBelow"
    assert "deleteParagraphBullets" in reqs[3]
    assert reqs[4]["updateTextStyle"]["textStyle"] == {}
    assert reqs[4]["updateTextStyle"]["fields"] == "link"

    # Headings: only "## 1. Status" (HEADING_2) and "### Details" (HEADING_3); "# not a heading" inside fence ignored!
    heading_ops = [r["updateParagraphStyle"] for r in reqs[5:] if "updateParagraphStyle" in r]
    assert [h["paragraphStyle"]["namedStyleType"] for h in heading_ops] == ["HEADING_2", "HEADING_3"]
    assert heading_ops[0]["range"] == {"startIndex": 1, "endIndex": 1 + len("1. Status") + 1, "tabId": "t.0"}

    # Link span for "NN Home" starts after "1. Status\nSee "
    link_ops = [r["updateTextStyle"] for r in reqs[5:] if "updateTextStyle" in r]
    assert len(link_ops) == 1
    expected_start = 1 + len("1. Status\nSee ")
    assert link_ops[0]["range"] == {"startIndex": expected_start, "endIndex": expected_start + len("NN Home"), "tabId": "t.0"}
    assert link_ops[0]["textStyle"] == {"link": {"url": "https://example.com/home"}}

    # Empty body (body_end == 1) skips deleteContentRange
    empty_payload = build_replace_all_requests("Hello", body_end=1, tab_id="t.0")
    assert "deleteContentRange" not in empty_payload["requests"][0]
    assert "insertText" in empty_payload["requests"][0]

    with pytest.raises(ValueError, match="must not be empty"):
        build_replace_all_requests("   \n\n ", body_end=10)


def test_client_replace_all_enforces_sole_editor_preserves_hr_and_checks_revision() -> None:
    sent_payloads: list[dict[str, Any]] = []
    rev_editors = [{"id": "1", "lastModifyingUser": {"displayName": "agy Agent", "emailAddress": "agy@example.com"}}]

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "GET" and "userinfo" in url:
            return httpx.Response(200, json={"email": "agy@example.com", "name": "agy Agent"})
        if request.method == "GET" and "/revisions" in url:
            return httpx.Response(200, json={"revisions": rev_editors})
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "documentId": "DOC12345678901234567",
                    "revisionId": "rev-current",
                    "tabs": [
                        {
                            "tabProperties": {"tabId": "t.0", "title": "Tab 1"},
                            "documentTab": {
                                "body": {
                                    "content": [
                                        {"startIndex": 1, "endIndex": 15, "paragraph": {"elements": [{"textRun": {"content": "Header block\n"}}]}},
                                        {"startIndex": 15, "endIndex": 17, "paragraph": {"elements": [{"horizontalRule": {}}, {"textRun": {"content": "\n"}}]}},
                                        {"startIndex": 17, "endIndex": 40, "paragraph": {"elements": [{"textRun": {"content": "Old body text below HR\n"}}]}},
                                    ]
                                }
                            },
                        }
                    ],
                },
            )
        if request.method == "POST" and ":batchUpdate" in url:
            body = json.loads(request.content.decode("utf-8"))
            sent_payloads.append(body)
            return httpx.Response(
                200,
                json={"writeControl": {"requiredRevisionId": "rev-next"}, "replies": [{}]},
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = _make_mock_client(handler)

    # 0. Empty/whitespace expected_revision_id refused before any API call
    with pytest.raises(ValueError, match="expected_revision_id"):
        client.replace_all("DOC12345678901234567", text="Wipe attempt", expected_revision_id="   ")
    assert sent_payloads == []

    # 1. Fail closed when another account edited any revision
    rev_editors.append({"id": "2", "lastModifyingUser": {"displayName": "The User", "emailAddress": "user@example.com"}})
    with pytest.raises(PermissionError, match="The User <user@example.com>"):
        client.replace_all("DOC12345678901234567", text="Wipe attempt", expected_revision_id="rev-current")
    assert sent_payloads == []

    # 2. Fail closed when lastModifyingUser is missing
    rev_editors[:] = [{"id": "1"}]
    with pytest.raises(PermissionError, match="unknown editor"):
        client.replace_all("DOC12345678901234567", text="Wipe attempt", expected_revision_id="rev-current")
    assert sent_payloads == []

    # 3. Sole-editor revisions.list shows ONLY caller (simulating Drive merged revision),
    #    yet documents.get revisionId has moved -> refused with RevisionConflictError (including --dry-run)!
    rev_editors[:] = [{"id": "1", "lastModifyingUser": {"displayName": "agy Agent", "emailAddress": "agy@example.com"}}]
    with pytest.raises(RevisionConflictError, match="Revision mismatch"):
        client.replace_all("DOC12345678901234567", text="New body", expected_revision_id="rev-stale")
    with pytest.raises(RevisionConflictError, match="Revision mismatch"):
        client.replace_all("DOC12345678901234567", text="New body", expected_revision_id="rev-stale", dry_run=True)
    assert sent_payloads == []

    # 4. Valid call preserves everything up to and including the first horizontalRule (start=17, end=39)
    res = client.replace_all("DOC12345678901234567", text="## New\nBody", expected_revision_id="rev-current")
    assert res.revision_id == "rev-next"
    assert res.write_mode == "EDIT"
    assert len(sent_payloads) == 1
    assert sent_payloads[0]["writeControl"] == {"writeMode": "EDIT", "requiredRevisionId": "rev-current"}
    assert sent_payloads[0]["requests"][0]["deleteContentRange"]["range"] == {
        "startIndex": 17,
        "endIndex": 39,
        "tabId": "t.0",
    }
    assert sent_payloads[0]["requests"][1]["insertText"]["location"] == {"index": 17, "tabId": "t.0"}

    # 5. Concurrent edit landing between documents.get and batchUpdate:
    #    both live Google Docs API's HTTP 400 INVALID_ARGUMENT ("The required revision ID '...' does not match...")
    #    and HTTP 400 FAILED_PRECONDITION map to RevisionConflictError (exit 1 conflict, not 2 error),
    #    while unrelated HTTP 400 INVALID_ARGUMENT or non-400 errors stay RuntimeError!
    def _make_batch_error_client(status_code: int, err_status: str, err_msg: str) -> GoogleDocsClient:
        def conflict_handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if request.method == "GET" and ("userinfo" in url or "/revisions" in url):
                return handler(request)
            if request.method == "GET":
                return handler(request)
            if request.method == "POST" and ":batchUpdate" in url:
                return httpx.Response(status_code, json={"error": {"code": status_code, "status": err_status, "message": err_msg}})
            raise AssertionError(f"Unexpected request: {request.method} {request.url}")

        return _make_mock_client(conflict_handler)

    with pytest.raises(RevisionConflictError, match="HTTP 400"):
        _make_batch_error_client(
            400,
            "INVALID_ARGUMENT",
            "The required revision ID 'rev-current' does not match the latest revision.",
        ).replace_all("DOC12345678901234567", text="New body", expected_revision_id="rev-current")

    with pytest.raises(RevisionConflictError, match="HTTP 400"):
        _make_batch_error_client(400, "FAILED_PRECONDITION", "revision mismatch").replace_all(
            "DOC12345678901234567", text="New body", expected_revision_id="rev-current"
        )

    # Non-400 FAILED_PRECONDITION, unrelated 400 FAILED_PRECONDITION (no revision message), or
    # unrelated 400 INVALID_ARGUMENT must NOT be misclassified as RevisionConflictError.
    with pytest.raises(RuntimeError, match="HTTP 500"):
        _make_batch_error_client(500, "FAILED_PRECONDITION", "server fault").replace_all(
            "DOC12345678901234567", text="New body", expected_revision_id="rev-current"
        )
    with pytest.raises(RuntimeError, match="HTTP 400"):
        _make_batch_error_client(400, "FAILED_PRECONDITION", "Document is read-only").replace_all(
            "DOC12345678901234567", text="New body", expected_revision_id="rev-current"
        )
    with pytest.raises(RuntimeError, match="HTTP 400"):
        _make_batch_error_client(400, "INVALID_ARGUMENT", "Invalid index out of bounds").replace_all(
            "DOC12345678901234567", text="New body", expected_revision_id="rev-current"
        )

    # 6. Commenter-only account (documents.get omits revisionId) raises PermissionError (exit 2, NOT retryable conflict).
    def no_rev_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "GET" and ("userinfo" in url or "/revisions" in url):
            return handler(request)
        if request.method == "GET":
            return httpx.Response(200, json={"documentId": "DOC12345678901234567", "body": {"content": []}})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with pytest.raises(PermissionError, match="commenter-only"):
        _make_mock_client(no_rev_handler).replace_all("DOC12345678901234567", text="New body", expected_revision_id="rev-current")


def test_export_markdown_apply_warns_when_revision_id_missing() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        return httpx.Response(
            200,
            json={
                "documentId": "DOC_COMMENTER",
                "tabs": [
                    {
                        "tabProperties": {"tabId": "t.0", "title": "Tab 1"},
                        "documentTab": {"body": {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Hello\n"}}]}}]}},
                    }
                ],
            },
        )

    res = _make_mock_client(handler).export_markdown("DOC_COMMENTER", pending_suggestions="apply")
    assert res["markdown"] == "Hello\n"
    assert any("Revision not verified" in w for w in res.get("warnings", []))


def _make_table_element(start_index: int, rows: list[list[str]]) -> dict[str, Any]:
    return {
        "startIndex": start_index,
        "table": {
            "tableRows": [
                {"tableCells": [{"content": [{"paragraph": {"elements": [{"textRun": {"content": text + "\n"}}]}}]} for text in row]} for row in rows
            ],
            "tableStyle": {
                "tableColumnProperties": [{"widthType": "FIXED_WIDTH", "width": {"magnitude": 200.0, "unit": "PT"}} for _ in range(max(len(r) for r in rows))]
            },
        },
    }


def test_plan_table_column_widths_unifies_same_header_tables_and_warns_without_deleting() -> None:
    t1 = _make_table_element(
        10,
        [
            ["Document", "Summary"],
            ["NN Goals", "One-page agent summary of the project goals and operating principles."],
            ["NN Glossary", "Canonical terms used across design documents and code reviews."],
        ],
    )
    t2 = _make_table_element(
        200,
        [
            ["Document", "Summary"],
            [
                "NN Python Tooling & Pre-Tool Hooks",
                "Workflow commands, pyproject settings, ruff rules, and CI checks enforced across all PRs.",
            ],
            [
                "NN Machine Setup (Mac & ned-box)",
                "Dual-machine topology, canonical worktree paths, virtual environments, and bootstrap order.",
            ],
        ],
    )
    t3_short = _make_table_element(
        500,
        [
            ["Key", "Value"],
            ["mode", "pageless"],
            ["owner", "tools-manager"],
        ],
    )
    t4_warn = _make_table_element(
        700,
        [
            ["Item", "Notes", ""],
            ["Alpha", "Longer note text here that wraps nicely across the prose column.", ""],
            ["Beta", "Jagged row missing col 3"],
        ],
    )
    raw_doc = {
        "documentId": "DOC_TBL_1",
        "revisionId": "rev-1",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Main"},
                "documentTab": {"body": {"content": [t1, t2, t3_short, t4_warn]}},
            }
        ],
    }

    plan = plan_table_column_widths(raw_doc)
    tables = plan["tables"]
    assert len(tables) == 4
    # T1 and T2 share ['Document', 'Summary'] -> identical widths across sections!
    assert tables[0]["widths_pt"] == tables[1]["widths_pt"]
    doc_w, sum_w = tables[0]["widths_pt"]
    assert 190.0 <= doc_w <= 245.0  # tight fit for ~32-34 char doc names
    assert sum_w >= 695.0  # wide prose summary column taking remaining budget
    assert round(doc_w + sum_w, 1) == 940.0

    # T3 (['Key', 'Value']) stays tight and independent, not stretched to 940 PT.
    assert sum(tables[2]["widths_pt"]) < 300.0

    # T4 triggers empty-column and jagged-row warnings and NEVER emits deleteTableColumn.
    assert any("Table 4 column 3 is completely empty" in w for w in plan["warnings"])
    assert any("Table 4 row 3 has 2 cell(s), expected 3" in w for w in plan["warnings"])
    assert all("deleteTableColumn" not in req for req in plan["requests"])

    # Invalid widths raise ValueError (including max_label_col_pt).
    with pytest.raises(ValueError, match="target_width_pt"):
        plan_table_column_widths(raw_doc, target_width_pt=0)
    with pytest.raises(ValueError, match="min_col_pt"):
        plan_table_column_widths(raw_doc, min_col_pt=float("nan"))
    with pytest.raises(ValueError, match="max_label_col_pt"):
        plan_table_column_widths(raw_doc, max_label_col_pt=-10)


def test_plan_table_widths_small_group_outlier_nested_table_multiline_bullets_cjk_and_paged() -> None:
    # 1. Small-group outlier (5x 32-char + 1x 46-char): outlier wraps instead of widening col 1.
    outlier_tbl = _make_table_element(
        10,
        [
            ["Document", "Summary"],
            ["A" * 32, "Prose summary text explaining what this document covers in detail."],
            ["B" * 32, "Prose summary text explaining what this document covers in detail."],
            ["C" * 32, "Prose summary text explaining what this document covers in detail."],
            ["D" * 32, "Prose summary text explaining what this document covers in detail."],
            ["E" * 32, "Prose summary text explaining what this document covers in detail."],
            ["F" * 46, "Prose summary text explaining what this document covers in detail."],
        ],
    )
    # 2. Multi-paragraph short-bullet cell: measured by longest paragraph, stays compact label!
    bullet_cell = {"content": [{"paragraph": {"elements": [{"textRun": {"content": f"Item {i}\n"}}]}} for i in range(1, 6)]}
    prose_cell = {
        "content": [{"paragraph": {"elements": [{"textRun": {"content": "Long prose explanation covering all five short bullet items cleanly.\n"}}]}}]
    }
    bullet_tbl = {
        "startIndex": 300,
        "table": {
            "tableRows": [
                {
                    "tableCells": [
                        {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Items\n"}}]}}]},
                        {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Details\n"}}]}}]},
                    ]
                },
                {"tableCells": [bullet_cell, prose_cell]},
            ],
            "tableStyle": {"tableColumnProperties": []},
        },
    }
    # 3. Nested table inside a cell: skipped with a warning (zero resize requests for it).
    nested_tbl = {
        "startIndex": 500,
        "table": {
            "tableRows": [
                {
                    "tableCells": [
                        {"content": [{"table": {"tableRows": []}}]},
                        {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Note\n"}}]}}]},
                    ]
                }
            ],
            "tableStyle": {"tableColumnProperties": []},
        },
    }
    # 4. CJK wide characters get wider allocation than the same number of ASCII chars.
    cjk_tbl = _make_table_element(
        700,
        [
            ["項目", "概要"],
            ["日本語テスト文字列", "ASCII " + "x" * 60],
        ],
    )
    ascii_tbl = _make_table_element(
        900,
        [
            ["Item", "Desc"],
            ["123456789", "ASCII " + "x" * 60],
        ],
    )
    raw_doc = {
        "documentId": "DOC_EDGE_1",
        "revisionId": "rev-1",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Main"},
                "documentTab": {
                    "documentStyle": {
                        "pageSize": {"width": {"magnitude": 612, "unit": "PT"}},
                        "marginLeft": {"magnitude": 72, "unit": "PT"},
                        "marginRight": {"magnitude": 72, "unit": "PT"},
                    },
                    "body": {"content": [outlier_tbl, bullet_tbl, nested_tbl, cjk_tbl, ascii_tbl]},
                },
            }
        ],
    }

    plan = plan_table_column_widths(raw_doc, pageless=True)
    # Outlier table (5x 32-char + 1x 46-char): classified as label and given max_label_col_pt (245 PT)
    # because the 46-char outlier exceeds the 1-line label ceiling (36 chars) without exceeding 2x it.
    assert plan["tables"][0]["widths_pt"] == [245.0, 695.0]
    # Bullet table: col 0 stays compact (< 120 PT), col 1 gets prose width (> 800 PT).
    assert plan["tables"][1]["widths_pt"][0] < 120.0
    assert plan["tables"][1]["widths_pt"][1] > 800.0
    # Nested table was skipped with warning and emitted zero requests for startIndex=500.
    assert any("nested table" in w.lower() for w in plan["warnings"])
    assert all(r["updateTableColumnProperties"]["tableStartLocation"]["index"] != 500 for r in plan["requests"])
    # CJK label column wider than same-char-count ASCII label column.
    assert plan["tables"][2]["widths_pt"][0] > plan["tables"][3]["widths_pt"][0]

    # Paged mode (--no-pageless on a paged doc, target_width_pt=None) uses printable Letter width 468 PT.
    paged = plan_table_column_widths(raw_doc, target_width_pt=None, pageless=False)
    assert paged["target_width_pt"] == 468.0
    assert round(sum(paged["tables"][0]["widths_pt"]), 1) == 468.0


def test_plan_table_widths_n1_n2_long_outliers_and_n3_no_pageless_on_pageless_doc() -> None:
    # N1 probe: Document | Summary with "Short", "Short too", and one 150-char summary ->
    # Summary exceeds 2x label limit so it stays a wide prose column (not squeezed to 77.8 PT!).
    n1_tbl = _make_table_element(
        10,
        [
            ["Document", "Summary"],
            ["Doc A", "Short"],
            ["Doc B", "Short too"],
            ["Doc C", "X" * 150],
        ],
    )
    # N2 probe: Status | Notes with 6x "n/a" and 2 long notes -> NO 75% cliff!
    n2_tbl = _make_table_element(
        200,
        [
            ["Status", "Notes"],
            ["ok", "n/a"],
            ["ok", "n/a"],
            ["ok", "n/a"],
            ["ok", "n/a"],
            ["ok", "n/a"],
            ["ok", "n/a"],
            ["warn", "Long note explaining the exact failure mode and remediation steps in detail."],
            ["warn", "Another long note explaining a separate operational finding and next step."],
        ],
    )
    raw_pageless = {
        "documentId": "DOC_N123",
        "revisionId": "rev-1",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Main"},
                "documentTab": {
                    "documentStyle": {
                        "documentFormat": {"documentMode": "PAGELESS"},
                        "pageSize": {"width": {"magnitude": 612, "unit": "PT"}},
                        "marginLeft": {"magnitude": 72, "unit": "PT"},
                        "marginRight": {"magnitude": 72, "unit": "PT"},
                    },
                    "body": {"content": [n1_tbl, n2_tbl]},
                },
            }
        ],
    }

    # N3 probe: --no-pageless (pageless=False, target_width_pt=None) on an ALREADY-PAGELESS doc
    # keeps the 940 PT Pageless target width instead of shrinking to 468 PT!
    plan = plan_table_column_widths(raw_pageless, target_width_pt=None, pageless=False)
    assert plan["target_width_pt"] == 940.0
    assert plan["tables"][0]["widths_pt"] == [75.0, 865.0]
    assert plan["tables"][1]["widths_pt"] == [75.0, 865.0]


def test_share_width_by_weight_keeps_the_total_when_small_shares_are_raised() -> None:
    assert _share_width_by_weight(900.0, [1.0, 2.0], 75.0) == [300.0, 600.0]
    # Raising the first column pushes the second below the minimum too, so it takes a second pass.
    assert _share_width_by_weight(300.0, [1.0, 26.0, 73.0], 75.0) == [75.0, 75.0, 150.0]
    assert _share_width_by_weight(100.0, [1.0, 9.0], 75.0) == [75.0, 75.0]


@pytest.mark.parametrize("label_units", [[], [10.0]])
def test_column_widths_stay_within_the_target_with_a_narrow_prose_column(label_units: list[float]) -> None:
    # The first column is prose because of one long cell, yet its share is below the minimum.
    row = [80.0, 2000.0, 2000.0, 2000.0, *label_units]
    widths = _compute_group_column_widths([[row, row]], len(row), target_width_pt=940.0, min_col_pt=75.0, max_label_col_pt=245.0)
    assert min(widths) == 75.0
    assert sum(widths) == pytest.approx(940.0, abs=0.5)


def test_plan_table_widths_pins_37_to_72_char_label_column_boundary() -> None:
    # Default label_max_units = (245 - 22) / 6.2 = 35.97 (~36 chars), 2x limit = 71.94 (~72 chars).
    # A column with mostly short rows and a long cell in the 37..71-char range stays a label
    # column and receives max_label_col_pt (245 PT). Once max_units reaches 72 (> 71.94), it
    # switches to a wide prose column taking remaining width (865 PT next to a 75 PT label col).
    def make_boundary_doc(long_len: int) -> dict[str, Any]:
        tbl = _make_table_element(
            10,
            [
                ["Key", "Notes"],
                ["k1", "short"],
                ["k2", "short"],
                ["k3", "short"],
                ["k4", "X" * long_len],
            ],
        )
        return {
            "documentId": f"DOC_BOUNDARY_{long_len}",
            "revisionId": "rev-1",
            "tabs": [
                {
                    "tabProperties": {"tabId": "t.0", "title": "Main"},
                    "documentTab": {"body": {"content": [tbl]}},
                }
            ],
        }

    # <= 35 chars stays tightly fitted BELOW 245 PT (never capped to max_label_col_pt), pinning
    # against any regression that widens every label column to 245 PT:
    # - 3x "short" + 1x 35-char outlier -> rep_units=5 -> min_col_pt (75.0 PT)
    # - 4x 35-char rows -> 35 * 6.2 + 22 = 239.0 PT (< 245.0 PT)
    assert plan_table_column_widths(make_boundary_doc(35))["tables"][0]["widths_pt"] == [75.0, 75.0]
    uniform_35 = {
        "documentId": "DOC_BOUNDARY_ALL35",
        "revisionId": "rev-1",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Main"},
                "documentTab": {
                    "body": {
                        "content": [
                            _make_table_element(
                                10,
                                [["Key", "Notes"], *[(f"k{i}", "X" * 35) for i in range(1, 5)]],
                            )
                        ]
                    }
                },
            }
        ],
    }
    assert plan_table_column_widths(uniform_35)["tables"][0]["widths_pt"] == [75.0, 239.0]
    # 36..71 chars exceed label_max_units (~35.97) while staying <= 2 * label_max_units (~71.94),
    # so they remain label columns pinned at max_label_col_pt (245.0 PT).
    assert plan_table_column_widths(make_boundary_doc(36))["tables"][0]["widths_pt"] == [75.0, 245.0]
    assert plan_table_column_widths(make_boundary_doc(37))["tables"][0]["widths_pt"] == [75.0, 245.0]
    assert plan_table_column_widths(make_boundary_doc(71))["tables"][0]["widths_pt"] == [75.0, 245.0]
    # 72 chars crosses 2 * label_max_units (~71.94) and flips to wide prose (865.0 PT).
    assert plan_table_column_widths(make_boundary_doc(72))["tables"][0]["widths_pt"] == [75.0, 865.0]


def test_format_tables_dry_run_live_apply_cli_and_mcp(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    sent_payloads: list[dict[str, Any]] = []
    raw_doc = {
        "documentId": "DOC_FMT_1",
        "revisionId": "rev-5",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Tab 1"},
                "documentTab": {
                    "body": {
                        "content": [
                            _make_table_element(
                                10,
                                [
                                    ["Document", "Summary"],
                                    [
                                        "NN Named Agents Lifecycle",
                                        "Operational lifecycle of long-lived named agents from creation to retirement.",
                                    ],
                                ],
                            )
                        ]
                    }
                },
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=raw_doc)
        if request.method == "POST" and ":batchUpdate" in str(request.url):
            body = json.loads(request.content.decode("utf-8"))
            sent_payloads.append(body)
            return httpx.Response(
                200,
                json={"writeControl": {"requiredRevisionId": "rev-6"}, "replies": [{}]},
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = _make_mock_client(handler)

    # Dry run makes zero batchUpdate calls.
    dry = client.format_tables("DOC_FMT_1", dry_run=True)
    assert dry["dry_run"] is True
    assert dry["tables_formatted"] == 1
    assert sent_payloads == []

    # Live apply sends updateDocumentStyle (PAGELESS) + updateTableColumnProperties with revision guard
    # and tabId inside tableStartLocation.
    applied = client.format_tables("DOC_FMT_1")
    assert applied["dry_run"] is False
    assert applied["changed"] is True
    assert applied["revision_id"] == "rev-6"
    assert len(sent_payloads) == 1
    assert sent_payloads[0]["writeControl"] == {"requiredRevisionId": "rev-5"}
    reqs = sent_payloads[0]["requests"]
    assert reqs[0]["updateDocumentStyle"]["documentStyle"]["documentFormat"]["documentMode"] == "PAGELESS"
    assert [r["updateTableColumnProperties"]["columnIndices"] for r in reqs[1:]] == [[0], [1]]
    assert all(r["updateTableColumnProperties"]["tableStartLocation"]["tabId"] == "t.0" for r in reqs[1:])

    # Re-running when Pageless and widths already match skips batchUpdate and reports changed=False.
    planned_widths = applied["tables"][0]["widths_pt"]
    raw_doc["tabs"][0]["documentTab"]["documentStyle"] = {"documentFormat": {"documentMode": "PAGELESS"}}
    raw_doc["tabs"][0]["documentTab"]["body"]["content"][0]["table"]["tableStyle"]["tableColumnProperties"] = [
        {"widthType": "FIXED_WIDTH", "width": {"magnitude": w, "unit": "PT"}} for w in planned_widths
    ]
    noop = client.format_tables("DOC_FMT_1")
    assert noop["changed"] is False
    assert len(sent_payloads) == 1  # still only 1 batchUpdate

    # CLI and MCP wire through cleanly (including min_col_pt, max_label_col_pt, expected_revision_id).
    from nn_gdocs import nn_gdocs__cli as cli

    class _FakeFormatClient:
        def __init__(self, account: str | None = None) -> None:
            self.account = account

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> None:
            pass

        def format_tables(
            self,
            doc: str,
            *,
            tab_id: str | None = None,
            target_width_pt: float | None = None,
            min_col_pt: float = 75.0,
            max_label_col_pt: float = 245.0,
            expected_revision_id: str | None = None,
            pageless: bool = True,
            dry_run: bool = False,
        ) -> dict[str, Any]:
            return {
                "doc": doc,
                "target_width_pt": target_width_pt,
                "min_col_pt": min_col_pt,
                "max_label_col_pt": max_label_col_pt,
                "expected_revision_id": expected_revision_id,
                "pageless": pageless,
                "dry_run": dry_run,
            }

    monkeypatch.setattr(cli, "GoogleDocsClient", _FakeFormatClient)
    monkeypatch.setattr(mcp_server, "_client", lambda: _FakeFormatClient())

    assert (
        cli.run_nn_gdocs_cli(
            [
                "format-tables",
                "DOC_FMT_1",
                "--target-width",
                "960",
                "--max-label-col",
                "220",
                "--expected-revision-id",
                "rev-5",
                "--no-pageless",
                "--dry-run",
            ]
        )
        == 0
    )
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out == {
        "output_state": "ok",
        "doc": "DOC_FMT_1",
        "target_width_pt": 960.0,
        "min_col_pt": 75.0,
        "max_label_col_pt": 220.0,
        "expected_revision_id": "rev-5",
        "pageless": False,
        "dry_run": True,
    }

    mcp_out = mcp_server.gdocs_format_tables(
        "DOC_FMT_1",
        target_width_pt=900.0,
        min_col_pt=80.0,
        max_label_col_pt=210.0,
        expected_revision_id="rev-5",
        dry_run=True,
    )
    assert mcp_out == {
        "doc": "DOC_FMT_1",
        "target_width_pt": 900.0,
        "min_col_pt": 80.0,
        "max_label_col_pt": 210.0,
        "expected_revision_id": "rev-5",
        "pageless": True,
        "dry_run": True,
    }


def test_format_tables_error_paths_revision_guards_tabs_and_empty_doc() -> None:
    calls: list[tuple[str, str]] = []
    state: dict[str, Any] = {
        "doc": {
            "documentId": "DOC_ERR_1",
            "revisionId": "rev-10",
            "tabs": [
                {
                    "tabProperties": {"tabId": "t.1", "title": "Dup"},
                    "documentTab": {
                        "body": {
                            "content": [
                                _make_table_element(
                                    10,
                                    [["Doc", "Summary"], ["A", "Long summary text here for testing."]],
                                )
                            ]
                        }
                    },
                },
                {
                    "tabProperties": {"tabId": "t.2", "title": "Dup"},
                    "documentTab": {"body": {"content": []}},
                },
            ],
        },
        "batch_status": 200,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.method == "GET":
            return httpx.Response(200, json=state["doc"])
        if request.method == "POST" and ":batchUpdate" in str(request.url):
            if state["batch_status"] >= 400:
                return httpx.Response(
                    state["batch_status"],
                    json={"error": {"status": "INVALID_ARGUMENT", "message": "revision mismatch"}},
                )
            return httpx.Response(200, json={"writeControl": {"requiredRevisionId": "rev-11"}, "replies": [{}]})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = _make_mock_client(handler)

    # 1. Invalid width rejected BEFORE fetching the doc (zero HTTP calls!).
    with pytest.raises(ValueError, match="max_label_col_pt"):
        client.format_tables("DOC_ERR_1", max_label_col_pt=0)
    assert calls == []

    # 2. expected_revision_id mismatch refuses with zero batchUpdate calls.
    with pytest.raises(ValueError, match="Revision mismatch"):
        client.format_tables("DOC_ERR_1", expected_revision_id="rev-old")
    assert all(":batchUpdate" not in url for _, url in calls)

    # 3. Server-side requiredRevisionId HTTP 400 raises RuntimeError.
    state["batch_status"] = 400
    with pytest.raises(RuntimeError, match="INVALID_ARGUMENT"):
        client.format_tables("DOC_ERR_1", tab_id="t.1")
    state["batch_status"] = 200

    # 4. Missing revisionId refuses without calling batchUpdate.
    calls.clear()
    state["doc"]["revisionId"] = None
    with pytest.raises(ValueError, match="missing revisionId"):
        client.format_tables("DOC_ERR_1", tab_id="t.1")
    assert all(":batchUpdate" not in url for _, url in calls)
    state["doc"]["revisionId"] = "rev-10"

    # 5. Unknown tab, ambiguous tab title, and URL ?tab= id_only title rejection.
    with pytest.raises(ValueError, match="not found"):
        client.format_tables("DOC_ERR_1", tab_id="t.missing")
    with pytest.raises(ValueError, match="Ambiguous tab title"):
        client.format_tables("DOC_ERR_1", tab_id="Dup")
    with pytest.raises(ValueError, match="not found"):
        client.format_tables("https://docs.google.com/document/d/DOC_ERR_1/edit?tab=Dup")

    # 6. --no-pageless on a tab with zero tables sends zero batchUpdate and returns changed=False.
    calls.clear()
    res_empty = client.format_tables("DOC_ERR_1", tab_id="t.2", pageless=False)
    assert res_empty["changed"] is False
    assert res_empty["tables_formatted"] == 0
    assert all(":batchUpdate" not in url for _, url in calls)


def _build_header_doc(
    header_line: str,
    body_line: str = "Body line alpha\n",
    *,
    with_hr: bool = True,
    with_table: bool = False,
    table_widths: tuple[float, float] = (250.0, 250.0),
    pageless: bool = True,
) -> dict[str, Any]:
    """Build a valid UTF-16-indexed Google Doc dict for #last-edit stamping tests."""
    content: list[dict[str, Any]] = [{"endIndex": 1, "sectionBreak": {}}]
    idx = 1

    def add_para(text: str, style: str = "NORMAL_TEXT") -> None:
        nonlocal idx
        end = idx + len(text.encode("utf-16-le")) // 2
        content.append(
            {
                "startIndex": idx,
                "endIndex": end,
                "paragraph": {
                    "paragraphStyle": {"namedStyleType": style},
                    "elements": [{"startIndex": idx, "endIndex": end, "textRun": {"content": text}}],
                },
            }
        )
        idx = end

    add_para(header_line)
    if with_hr:
        content.append(
            {
                "startIndex": idx,
                "endIndex": idx + 2,
                "paragraph": {
                    "elements": [
                        {"startIndex": idx, "endIndex": idx + 1, "horizontalRule": {}},
                        {"startIndex": idx + 1, "endIndex": idx + 2, "textRun": {"content": "\n"}},
                    ]
                },
            }
        )
        idx += 2
    add_para(body_line)
    if with_table:
        t_start = idx
        c00_s = idx + 3
        c00_e = c00_s + 5
        c01_s = c00_e + 2
        c01_e = c01_s + 8
        c10_s = c01_e + 3
        c10_e = c10_s + 6
        c11_s = c10_e + 2
        c11_e = c11_s + 45
        t_end = c11_e + 2
        content.append(
            {
                "startIndex": t_start,
                "endIndex": t_end,
                "table": {
                    "rows": 2,
                    "columns": 2,
                    "tableStyle": {
                        "tableColumnProperties": [
                            {"widthType": "FIXED_WIDTH", "width": {"magnitude": table_widths[0], "unit": "PT"}},
                            {"widthType": "FIXED_WIDTH", "width": {"magnitude": table_widths[1], "unit": "PT"}},
                        ]
                    },
                    "tableRows": [
                        {
                            "tableCells": [
                                {
                                    "content": [
                                        {
                                            "startIndex": c00_s,
                                            "endIndex": c00_e,
                                            "paragraph": {"elements": [{"startIndex": c00_s, "endIndex": c00_e, "textRun": {"content": "Name\n"}}]},
                                        }
                                    ]
                                },
                                {
                                    "content": [
                                        {
                                            "startIndex": c01_s,
                                            "endIndex": c01_e,
                                            "paragraph": {"elements": [{"startIndex": c01_s, "endIndex": c01_e, "textRun": {"content": "Summary\n"}}]},
                                        }
                                    ]
                                },
                            ]
                        },
                        {
                            "tableCells": [
                                {
                                    "content": [
                                        {
                                            "startIndex": c10_s,
                                            "endIndex": c10_e,
                                            "paragraph": {"elements": [{"startIndex": c10_s, "endIndex": c10_e, "textRun": {"content": "Alpha\n"}}]},
                                        }
                                    ]
                                },
                                {
                                    "content": [
                                        {
                                            "startIndex": c11_s,
                                            "endIndex": c11_e,
                                            "paragraph": {
                                                "elements": [
                                                    {
                                                        "startIndex": c11_s,
                                                        "endIndex": c11_e,
                                                        "textRun": {"content": "A longer prose summary for testing widths.\n"},
                                                    }
                                                ]
                                            },
                                        }
                                    ]
                                },
                            ]
                        },
                    ],
                },
            }
        )
        idx = t_end
        add_para("\n")

    doc_style = {"documentFormat": {"documentMode": "PAGELESS"}} if pageless else {}
    return {
        "documentId": "DOC12345678901234567",
        "title": "Test Doc",
        "revisionId": "rev-10",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Tab 1"},
                "documentTab": {"documentStyle": doc_style, "body": {"content": content}},
            }
        ],
    }


def test_direct_edit_replace_stamps_last_edit_and_orders_requests_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("nn_gdocs.google_docs_client._local_today_iso", lambda: "2026-12-08")
    sent: list[dict[str, Any]] = []
    current_doc = _build_header_doc("Owner: alice · #last-edit: 2026-12-04 · #edit\n")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=current_doc)
        if request.method == "POST" and ":batchUpdate" in str(request.url):
            sent.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"writeControl": {"requiredRevisionId": "rev-11"}, "replies": [{}]})
        raise AssertionError(f"Unexpected {request.method} {request.url}")

    client = _make_mock_client(handler)

    # 1. Body edit -> main edit first (higher indices), header stamp second (lower indices)
    res = client.replace_text("DOC12345678901234567", find="alpha", replace="beta", write_mode="EDIT")
    assert res.last_edit is not None
    assert res.last_edit.model_dump() == {
        "action": "stamp",
        "previous": "2026-12-04",
        "date": "2026-12-08",
        "stamped": True,
    }
    reqs = sent[-1]["requests"]
    assert reqs[0]["insertText"]["text"] == "beta"
    assert reqs[2]["insertText"]["text"] == "2026-12-08"

    # 2. Edit BEFORE #last-edit on Line 1 (Owner: alice -> bob) -> stamp first (higher indices), main edit second
    current_doc = _build_header_doc("Owner: alice · #last-edit: pending · #edit\n")
    res_before = client.replace_text("DOC12345678901234567", find="alice", replace="bob", write_mode="EDIT")
    assert res_before.last_edit is not None
    assert res_before.last_edit.action == "stamp"
    assert res_before.last_edit.previous == "pending"
    reqs_before = sent[-1]["requests"]
    assert reqs_before[0]["insertText"]["text"] == "2026-12-08"
    assert reqs_before[2]["insertText"]["text"] == "bob"

    # 3. Direct edit overlapping #last-edit value -> skipped_overlap, only caller's edit sent
    current_doc = _build_header_doc("Owner: alice · #last-edit: 2026-12-04 · #edit\n")
    res_overlap = client.replace_text("DOC12345678901234567", find="#last-edit: 2026-12-04", replace="#last-edit: 2026-12-07", write_mode="EDIT")
    assert res_overlap.last_edit is not None
    assert res_overlap.last_edit.action == "skipped_overlap"
    assert res_overlap.last_edit.stamped is False
    assert len(sent[-1]["requests"]) == 2

    # 4. Already today -> unchanged, no stamp requests added
    current_doc = _build_header_doc("Owner: alice · #last-edit: 2026-12-08 · #edit\n")
    res_same = client.replace_text("DOC12345678901234567", find="alpha", replace="gamma", write_mode="EDIT")
    assert res_same.last_edit is not None
    assert res_same.last_edit.action == "unchanged"
    assert res_same.last_edit.stamped is False
    assert len(sent[-1]["requests"]) == 2

    # 5. Missing #last-edit in header -> missing, never added
    current_doc = _build_header_doc("Owner: alice · #edit\n")
    res_missing = client.replace_text("DOC12345678901234567", find="alpha", replace="delta", write_mode="EDIT")
    assert res_missing.last_edit is not None
    assert res_missing.last_edit.action == "missing"
    assert res_missing.last_edit.previous is None
    assert res_missing.last_edit.stamped is False
    assert len(sent[-1]["requests"]) == 2

    # 6. Dry-run previews would_stamp and sends zero batchUpdate requests
    current_doc = _build_header_doc("Owner: alice · #last-edit: 2026-12-04 · #edit\n")
    before_count = len(sent)
    res_dry = client.replace_text("DOC12345678901234567", find="alpha", replace="beta", write_mode="EDIT", dry_run=True)
    assert len(sent) == before_count
    assert res_dry.dry_run is True
    assert res_dry.last_edit is not None
    assert res_dry.last_edit.model_dump() == {
        "action": "would_stamp",
        "previous": "2026-12-04",
        "date": "2026-12-08",
        "stamped": False,
    }


def test_direct_edit_insert_append_link_replace_all_stamp_last_edit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("nn_gdocs.google_docs_client._local_today_iso", lambda: "2026-12-08")
    sent: list[dict[str, Any]] = []
    current_doc = _build_header_doc("Owner: alice · #last-edit: 2026-12-04 · #edit\n")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "GET" and "userinfo" in url:
            return httpx.Response(200, json={"email": "agy@example.com", "name": "agy"})
        if request.method == "GET" and "/revisions" in url:
            return httpx.Response(
                200,
                json={"revisions": [{"id": "1", "lastModifyingUser": {"emailAddress": "agy@example.com"}}]},
            )
        if request.method == "GET":
            return httpx.Response(200, json=current_doc)
        if request.method == "POST" and ":batchUpdate" in url:
            sent.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"writeControl": {"requiredRevisionId": "rev-11"}, "replies": [{}]})
        raise AssertionError(f"Unexpected {request.method} {request.url}")

    client = _make_mock_client(handler)

    # insert_after EDIT stamps
    res_ins = client.insert_after("DOC12345678901234567", after="alpha", text=" more", write_mode="EDIT")
    assert res_ins.last_edit is not None and res_ins.last_edit.action == "stamp"
    assert sent[-1]["requests"][-2]["insertText"]["text"] == "2026-12-08"

    # append_text EDIT stamps and pins requiredRevisionId
    res_app = client.append_text("DOC12345678901234567", text="Appended line", write_mode="EDIT")
    assert res_app.last_edit is not None and res_app.last_edit.action == "stamp"
    assert sent[-1]["writeControl"]["requiredRevisionId"] == "rev-10"
    assert sent[-1]["requests"][-2]["insertText"]["text"] == "2026-12-08"

    # link_text stamps
    res_lnk = client.link_text("DOC12345678901234567", text="alpha", url="https://example.com")
    assert res_lnk.last_edit is not None and res_lnk.last_edit.action == "stamp"
    assert sent[-1]["requests"][0]["updateTextStyle"]["textStyle"]["link"]["url"] == "https://example.com"
    assert sent[-1]["requests"][1]["insertText"]["text"] == "2026-12-08"

    # replace_all WITH HR stamps header atomically
    res_ra = client.replace_all("DOC12345678901234567", text="## New Body\nUpdated", expected_revision_id="rev-10")
    assert res_ra.last_edit is not None and res_ra.last_edit.action == "stamp"
    assert sent[-1]["requests"][-2]["insertText"]["text"] == "2026-12-08"

    # replace_all dry_run previews would_stamp with zero writes
    before = len(sent)
    res_ra_dry = client.replace_all("DOC12345678901234567", text="## New Body\nUpdated", expected_revision_id="rev-10", dry_run=True)
    assert len(sent) == before
    assert res_ra_dry.dry_run is True
    assert res_ra_dry.last_edit is not None and res_ra_dry.last_edit.action == "would_stamp"

    # replace_all WITHOUT HR: the Owner: line is the header, but the replacement covers it, so it is never stamped
    current_doc = _build_header_doc("Owner: alice · #last-edit: 2026-12-04 · #edit\n", with_hr=False)
    res_ra_no_hr = client.replace_all("DOC12345678901234567", text="Fresh full doc", expected_revision_id="rev-10")
    assert res_ra_no_hr.last_edit is not None and res_ra_no_hr.last_edit.action == "skipped_overlap"
    assert not any(r.get("insertText", {}).get("text") == "2026-12-08" for r in sent[-1]["requests"])


def test_format_tables_stamps_last_edit_only_when_changed_and_previews_in_dry_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("nn_gdocs.google_docs_client._local_today_iso", lambda: "2026-12-08")
    sent: list[dict[str, Any]] = []
    current_doc = _build_header_doc("Owner: alice · #last-edit: 2026-12-04 · #edit\n", with_table=True, table_widths=(250.0, 250.0))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=current_doc)
        if request.method == "POST" and ":batchUpdate" in str(request.url):
            sent.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"writeControl": {"requiredRevisionId": "rev-11"}, "replies": [{}]})
        raise AssertionError(f"Unexpected {request.method} {request.url}")

    client = _make_mock_client(handler)

    # 1. Dry-run when tables would change -> would_stamp, zero writes
    dry = client.format_tables("DOC12345678901234567", dry_run=True)
    assert sent == []
    assert dry["changed"] is True
    assert dry["last_edit"] == {
        "action": "would_stamp",
        "previous": "2026-12-04",
        "date": "2026-12-08",
        "stamped": False,
    }

    # 2. Live run when tables change -> atomic batchUpdate includes #last-edit stamp
    live = client.format_tables("DOC12345678901234567", dry_run=False)
    assert live["changed"] is True
    assert live["last_edit"] == {
        "action": "stamp",
        "previous": "2026-12-04",
        "date": "2026-12-08",
        "stamped": True,
    }
    assert len(sent) == 1
    assert sent[0]["writeControl"]["writeMode"] == "EDIT"
    assert sent[0]["requests"][-2]["insertText"]["text"] == "2026-12-08"

    # 3. Already-formatted tables (no changes) -> skipped_no_changes, zero writes
    fitted = tuple(live["tables"][0]["widths_pt"])
    current_doc = _build_header_doc("Owner: alice · #last-edit: 2026-12-04 · #edit\n", with_table=True, table_widths=fitted)
    noop = client.format_tables("DOC12345678901234567", dry_run=False)
    assert len(sent) == 1
    assert noop["changed"] is False
    assert noop["last_edit"] == {
        "action": "skipped_no_changes",
        "previous": "2026-12-04",
        "date": "2026-12-08",
        "stamped": False,
    }


def test_suggestions_and_comments_never_stamp_last_edit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nn_gdocs.google_docs_client._local_today_iso", lambda: "2026-12-08")
    sent: list[dict[str, Any]] = []
    doc = _build_header_doc("Owner: alice · #last-edit: 2026-12-04 · #suggest\n")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=doc)
        if request.method == "POST" and ":batchUpdate" in str(request.url):
            sent.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"writeControl": {"requiredRevisionId": "rev-11"}, "replies": [{}]})
        raise AssertionError(f"Unexpected {request.method} {request.url}")

    client = _make_mock_client(handler)

    results = [
        client.replace_text("DOC12345678901234567", find="alpha", replace="beta", write_mode="SUGGEST"),
        client.insert_after("DOC12345678901234567", after="alpha", text=" more", write_mode="SUGGEST"),
        client.append_text("DOC12345678901234567", text="Appended", write_mode="SUGGEST"),
        client.comment("DOC12345678901234567", quote="alpha", text="Comment"),
        client.reply("DOC12345678901234567", comment_id="doco.1", text="Reply"),
        client.reject_suggestion("DOC12345678901234567", suggestion_id="suggest.1"),
        client.delete_suggestion("DOC12345678901234567", suggestion_id="suggest.2"),
    ]
    for res in results:
        assert res.last_edit is None
    for payload in sent:
        assert not any(r.get("insertText", {}).get("text") == "2026-12-08" for r in payload.get("requests", []))


def _apply_utf16_text_requests(initial_text: str, requests: list[dict[str, Any]]) -> str:
    """Simulate Google Docs sequential UTF-16 insertText/deleteContentRange requests (1-based index)."""
    # Prefix with a 1-char placeholder for index 0 (Google Docs body text starts at index 1).
    buf = "\x00" + initial_text
    for req in requests:
        if "insertText" in req:
            ins = req["insertText"]
            if "location" in ins:
                idx = ins["location"]["index"]
                buf = buf[:idx] + ins["text"] + buf[idx:]
            elif "endOfSegmentLocation" in ins:
                buf = buf[:-1] + ins["text"] + buf[-1:]
        elif "deleteContentRange" in req:
            rng = req["deleteContentRange"]["range"]
            buf = buf[: rng["startIndex"]] + buf[rng["endIndex"] :]
    return buf[1:]


def test_last_edit_simulated_result_text_non_default_tab_and_insert_start_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("nn_gdocs.google_docs_client._local_today_iso", lambda: "2026-12-08")
    sent: list[dict[str, Any]] = []
    tab0_doc = _build_header_doc("Owner: alice · #last-edit: pending · #edit\n", body_line="Body alpha\n")
    tab1_doc = _build_header_doc("Owner: bob · #last-edit: 2026-12-01 · #edit\n", body_line="Tab1 alpha\n")
    multi_tab_doc = {
        "documentId": "DOC12345678901234567",
        "title": "Multi-tab",
        "revisionId": "rev-20",
        "tabs": [
            tab0_doc["tabs"][0],
            {
                "tabProperties": {"tabId": "t.1", "title": "Second"},
                "documentTab": tab1_doc["tabs"][0]["documentTab"],
            },
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=multi_tab_doc)
        if request.method == "POST" and ":batchUpdate" in str(request.url):
            sent.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"writeControl": {"requiredRevisionId": "rev-21"}, "replies": [{}]})
        raise AssertionError(f"Unexpected {request.method} {request.url}")

    client = _make_mock_client(handler)

    # 1. Replace BEFORE length-changing #last-edit (pending -> 2026-12-08) yields exact resulting text
    res1 = client.replace_text("DOC12345678901234567", find="alice", replace="alicia", write_mode="EDIT")
    assert res1.last_edit is not None and res1.last_edit.action == "stamp"
    initial0 = "Owner: alice · #last-edit: pending · #edit\n\x01\nBody alpha\n"
    assert _apply_utf16_text_requests(initial0, sent[-1]["requests"]) == ("Owner: alicia · #last-edit: 2026-12-08 · #edit\n\x01\nBody alpha\n")

    # 2. Replace AFTER #last-edit on non-default tab t.1 stamps with tabId="t.1" and exact text
    res2 = client.replace_text("DOC12345678901234567", find="alpha", replace="omega", write_mode="EDIT", tab_id="t.1")
    assert res2.last_edit is not None and res2.last_edit.action == "stamp"
    reqs2 = sent[-1]["requests"]
    assert reqs2[2]["insertText"]["location"]["tabId"] == "t.1"
    assert reqs2[3]["deleteContentRange"]["range"]["tabId"] == "t.1"
    initial1 = "Owner: bob · #last-edit: 2026-12-01 · #edit\n\x01\nTab1 alpha\n"
    assert _apply_utf16_text_requests(initial1, reqs2) == ("Owner: bob · #last-edit: 2026-12-08 · #edit\n\x01\nTab1 omega\n")

    # 3. insert_after at exact start of #last-edit value -> skipped_overlap
    res3 = client.insert_after("DOC12345678901234567", after="#last-edit: ", text="X", write_mode="EDIT")
    assert res3.last_edit is not None and res3.last_edit.action == "skipped_overlap"
    assert res3.last_edit.stamped is False
    assert len(sent[-1]["requests"]) == 1


def test_stamped_append_retries_once_on_conflict_and_stamped_replace_surfaces_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("nn_gdocs.google_docs_client._local_today_iso", lambda: "2026-12-08")
    get_count = 0
    post_payloads: list[dict[str, Any]] = []

    def append_handler(request: httpx.Request) -> httpx.Response:
        nonlocal get_count
        if request.method == "GET":
            get_count += 1
            if get_count == 1:
                doc = _build_header_doc("Owner: alice · #last-edit: 2026-12-04 · #edit\n")
                doc["revisionId"] = "rev-stale"
                return httpx.Response(200, json=doc)
            # Concurrent writer already bumped revision and stamped today
            doc2 = _build_header_doc("Owner: alice · #last-edit: 2026-12-08 · #edit\n")
            doc2["revisionId"] = "rev-fresh"
            return httpx.Response(200, json=doc2)
        if request.method == "POST" and ":batchUpdate" in str(request.url):
            body = json.loads(request.content.decode("utf-8"))
            post_payloads.append(body)
            if len(post_payloads) == 1:
                return httpx.Response(
                    400,
                    json={"error": {"code": 400, "status": "FAILED_PRECONDITION", "message": "revision mismatch"}},
                )
            return httpx.Response(200, json={"writeControl": {"requiredRevisionId": "rev-final"}, "replies": [{}]})
        raise AssertionError(f"Unexpected {request.method} {request.url}")

    client = _make_mock_client(append_handler)
    res = client.append_text("DOC12345678901234567", text="New entry", write_mode="EDIT")
    assert get_count == 2
    assert len(post_payloads) == 2
    assert post_payloads[0]["writeControl"]["requiredRevisionId"] == "rev-stale"
    assert "requiredRevisionId" not in post_payloads[1]["writeControl"]
    assert res.last_edit is not None and res.last_edit.action == "unchanged"
    assert res.revision_id == "rev-final"

    # Live Google Docs API returns HTTP 400 INVALID_ARGUMENT ("The required revision ID ... does not match...")
    # on stale requiredRevisionId — append_text must retry on that live shape too!
    live_gets = 0
    live_posts = 0

    def append_live_400_handler(request: httpx.Request) -> httpx.Response:
        nonlocal live_gets, live_posts
        if request.method == "GET":
            live_gets += 1
            doc = _build_header_doc("Owner: alice · #last-edit: 2026-12-04 · #edit\n" if live_gets == 1 else "Owner: alice · #last-edit: 2026-12-08 · #edit\n")
            doc["revisionId"] = "rev-stale" if live_gets == 1 else "rev-fresh"
            return httpx.Response(200, json=doc)
        if request.method == "POST" and ":batchUpdate" in str(request.url):
            live_posts += 1
            if live_posts == 1:
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "code": 400,
                            "status": "INVALID_ARGUMENT",
                            "message": "The required revision ID 'rev-stale' does not match the latest revision.",
                        }
                    },
                )
            return httpx.Response(200, json={"writeControl": {"requiredRevisionId": "rev-after-retry"}, "replies": [{}]})
        raise AssertionError(f"Unexpected {request.method} {request.url}")

    res_live = _make_mock_client(append_live_400_handler).append_text("DOC12345678901234567", text="New entry", write_mode="EDIT")
    assert live_gets == 2 and live_posts == 2 and res_live.revision_id == "rev-after-retry"

    # Stamped replace_text surfaces FAILED_PRECONDITION without silently retrying
    replace_posts = 0

    def replace_conflict_handler(request: httpx.Request) -> httpx.Response:
        nonlocal replace_posts
        if request.method == "GET":
            return httpx.Response(200, json=_build_header_doc("Owner: alice · #last-edit: 2026-12-04 · #edit\n"))
        if request.method == "POST" and ":batchUpdate" in str(request.url):
            replace_posts += 1
            return httpx.Response(
                400,
                json={"error": {"code": 400, "status": "FAILED_PRECONDITION", "message": "revision mismatch"}},
            )
        raise AssertionError(f"Unexpected {request.method} {request.url}")

    client2 = _make_mock_client(replace_conflict_handler)
    with pytest.raises(RuntimeError, match="FAILED_PRECONDITION"):
        client2.replace_text("DOC12345678901234567", find="alpha", replace="beta", write_mode="EDIT")
    assert replace_posts == 1


def _trash_client(meta: dict, revisions: list[dict], sent: list[httpx.Request], folders: dict[str, list[str]] | None = None) -> GoogleDocsClient:
    """Mock Drive. ``folders`` maps a folder ID to its parents; any other folder ID is a 404."""

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        file_id = request.url.path.rsplit("/", 1)[-1]
        if file_id != meta.get("id") and not request.url.path.endswith("/revisions") and "userinfo" not in request.url.path:
            if folders is not None and file_id in folders:
                return httpx.Response(200, json={"id": file_id, "parents": folders[file_id]})
            return httpx.Response(404, json={"error": {"message": "File not found"}})
        if "userinfo" in request.url.path:
            return httpx.Response(200, json={"email": "Me@Example.com"})
        if request.url.path.endswith("/revisions"):
            return httpx.Response(200, json={"revisions": revisions})
        if request.method == "PATCH":
            return httpx.Response(200, json={"id": "DOC1", "trashed": True})
        return httpx.Response(200, json=meta)

    return _make_mock_client(handler)


_MINE = {
    "id": "DOC1",
    "name": "[EXP] smoke",
    "mimeType": "application/vnd.google-apps.document",
    "ownedByMe": True,
    "capabilities": {"canTrash": True},
    "owners": [{"emailAddress": "me@example.com"}],
}
_MY_REVS = [{"id": "1", "lastModifyingUser": {"emailAddress": "me@example.com"}}, {"id": "2", "lastModifyingUser": {"emailAddress": "me@example.com"}}]


def test_trash_doc_trashes_a_doc_the_caller_created_and_alone_edited() -> None:
    sent: list[httpx.Request] = []
    out = _trash_client(_MINE, _MY_REVS, sent).trash_doc("https://docs.google.com/document/d/DOC1/edit")
    assert out["output_state"] == "trashed" and out["changed"] is True and out["name"] == "[EXP] smoke"
    patch = [r for r in sent if r.method == "PATCH"]
    assert len(patch) == 1 and json.loads(patch[0].content) == {"trashed": True}


def test_trash_doc_dry_run_checks_everything_and_sends_no_write() -> None:
    sent: list[httpx.Request] = []
    out = _trash_client(_MINE, _MY_REVS, sent).trash_doc("DOC1", dry_run=True)
    assert out["output_state"] == "would_trash" and out["changed"] is True
    assert not [r for r in sent if r.method == "PATCH"]
    assert any(r.url.path.endswith("/revisions") for r in sent)


@pytest.mark.parametrize(
    ("meta", "revisions", "reason"),
    [
        ({**_MINE, "ownedByMe": False, "owners": [{"emailAddress": "user@example.com"}]}, _MY_REVS, "does not own it (owner: user@example.com)"),
        ({**_MINE, "driveId": "0AShared"}, _MY_REVS, "shared drive"),
        ({**_MINE, "mimeType": "application/vnd.google-apps.folder"}, _MY_REVS, "not a Google Doc"),
        ({**_MINE, "mimeType": None}, _MY_REVS, "not a Google Doc"),
        ({**_MINE, "trashed": True, "ownedByMe": False}, _MY_REVS, "does not own it"),
        ({**_MINE, "capabilities": {"canTrash": False}}, _MY_REVS, "cannot trash it"),
        ({**_MINE, "capabilities": {}}, _MY_REVS, "cannot trash it"),
        (
            _MINE,
            [*_MY_REVS, {"id": "3", "lastModifyingUser": {"displayName": "User", "emailAddress": "user@example.com"}}],
            "edited by other account(s) (User <user@example.com>)",
        ),
        (_MINE, [{"id": "1", "lastModifyingUser": {"emailAddress": "agy@example.com"}}, *_MY_REVS], "edited by other account(s)"),
        (_MINE, [], "no revision history"),
    ],
)
def test_trash_doc_refuses_and_never_writes(meta: dict, revisions: list[dict], reason: str) -> None:
    sent: list[httpx.Request] = []
    with pytest.raises(SoleEditorRefusedError, match=re.escape(reason)) as exc:
        _trash_client(meta, revisions, sent).trash_doc("DOC1")
    assert "Refusing trash on DOC1" in str(exc.value)
    assert not [r for r in sent if r.method == "PATCH"]


def test_trash_doc_repeat_run_on_an_already_trashed_doc_succeeds_without_writing() -> None:
    sent: list[httpx.Request] = []
    out = _trash_client({**_MINE, "trashed": True}, _MY_REVS, sent).trash_doc("DOC1")
    assert out["output_state"] == "trashed" and out["changed"] is False
    assert not [r for r in sent if r.method == "PATCH"]


_NN = "NNFOLDER0000000000000"


@pytest.fixture(autouse=True)
def _nn_folder_env(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.name.startswith("test_trash_doc"):
        monkeypatch.setenv("NN_GDOCS_DEFAULT_FOLDER", _NN)


@pytest.mark.parametrize(
    ("parents", "folders"),
    [
        ([_NN], None),
        (["SUB2"], {"SUB2": ["SUB1"], "SUB1": [_NN], _NN: ["ROOT"]}),
        (["HIDDEN", "SUB1"], {"SUB1": [_NN]}),
    ],
)
@pytest.mark.parametrize("name", ["NN tools-manager__instructions", "NN Agent State — tools-manager", "[EXP] smoke", "nn test — lower", "x [EXP COPY]"])
def test_trash_doc_refuses_a_doc_in_the_nn_folder_without_a_throwaway_title(parents: list[str], folders: dict | None, name: str) -> None:
    sent: list[httpx.Request] = []
    with pytest.raises(SoleEditorRefusedError, match="it is in the NN folder and its title does not start with") as exc:
        _trash_client({**_MINE, "name": name, "parents": parents}, _MY_REVS, sent, folders).trash_doc("DOC1")
    assert "Ask the user to trash it through NN User Tasks." in str(exc.value)
    assert not [r for r in sent if r.method == "PATCH"]


@pytest.mark.parametrize("name", ["NN Test — trash smoke", "[EXP COPY] table cell set smoke"])
def test_trash_doc_trashes_a_throwaway_titled_doc_deep_in_the_nn_folder(name: str) -> None:
    sent: list[httpx.Request] = []
    out = _trash_client({**_MINE, "name": name, "parents": ["SUB1"]}, _MY_REVS, sent, {"SUB1": [_NN]}).trash_doc("DOC1")
    assert out["output_state"] == "trashed" and out["changed"] is True
    assert len([r for r in sent if r.method == "PATCH"]) == 1


def test_trash_doc_outside_the_nn_folder_keeps_the_owner_rules_only() -> None:
    sent: list[httpx.Request] = []
    folders = {"MYFOLDER": ["ROOT"], "ROOT": [], "LOOP1": ["LOOP2"], "LOOP2": ["LOOP1"]}
    out = _trash_client({**_MINE, "name": "Anything at all", "parents": ["MYFOLDER", "LOOP1", "HIDDEN"]}, _MY_REVS, sent, folders).trash_doc("DOC1")
    assert out["output_state"] == "trashed"


def test_trash_doc_fails_closed_on_a_folder_chain_too_deep_to_walk() -> None:
    sent: list[httpx.Request] = []
    folders = {f"F{i}": [f"F{i + 1}"] for i in range(100)}
    with pytest.raises(SoleEditorRefusedError, match="in the NN folder"):
        _trash_client({**_MINE, "name": "Deep", "parents": ["F0"]}, _MY_REVS, sent, folders).trash_doc("DOC1")
    assert not [r for r in sent if r.method == "PATCH"]


def test_trash_doc_refuses_when_the_nn_folder_is_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NN_GDOCS_DEFAULT_FOLDER")
    sent: list[httpx.Request] = []
    with pytest.raises(SoleEditorRefusedError, match="NN_GDOCS_DEFAULT_FOLDER is not set"):
        _trash_client(_MINE, _MY_REVS, sent).trash_doc("DOC1")
    assert not [r for r in sent if r.method == "PATCH"]


def test_trash_doc_accepts_the_nn_folder_as_a_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NN_GDOCS_DEFAULT_FOLDER", f" https://drive.google.com/drive/folders/{_NN}?usp=sharing ")
    sent: list[httpx.Request] = []
    with pytest.raises(SoleEditorRefusedError, match="in the NN folder"):
        _trash_client({**_MINE, "name": "NN tools-manager__instructions", "parents": [_NN]}, _MY_REVS, sent).trash_doc("DOC1")
    assert not [r for r in sent if r.method == "PATCH"]


def test_trash_doc_refuses_an_invalid_nn_folder_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NN_GDOCS_DEFAULT_FOLDER", "not a folder!")
    sent: list[httpx.Request] = []
    with pytest.raises(ValueError, match="Invalid Google Drive folder ID"):
        _trash_client(_MINE, _MY_REVS, sent).trash_doc("DOC1")
    assert not [r for r in sent if r.method == "PATCH"]


_USER_DOC = {**_MINE, "name": "User Tasks", "parents": [_NN]}
_SHARED_REVS = [*_MY_REVS, {"id": "3", "lastModifyingUser": {"displayName": "User", "emailAddress": "user@example.com"}}]


@pytest.fixture
def _approved_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    log = tmp_path / "state" / "trash-approved-by-user.jsonl"
    monkeypatch.setattr("nn_gdocs.google_docs_client.TRASH_APPROVED_BY_USER_LOG", log)
    return log


def test_trash_doc_approved_by_user_trashes_an_nn_folder_doc_others_edited_and_logs_first(_approved_log: Path) -> None:
    sent: list[httpx.Request] = []
    out = _trash_client(_USER_DOC, _SHARED_REVS, sent).trash_doc("DOC1", approved_by_user="  Yes, trash it  ", expect_title="User Tasks")
    assert out["output_state"] == "trashed" and out["changed"] is True
    assert out["approved_by_user"] == "Yes, trash it" and out["log"] == str(_approved_log)
    assert len([r for r in sent if r.method == "PATCH"]) == 1
    assert not any(r.url.path.endswith("/revisions") for r in sent)
    (line,) = _approved_log.read_text(encoding="utf-8").splitlines()
    entry = json.loads(line)
    assert entry["document_id"] == "DOC1" and entry["name"] == "User Tasks" and entry["approved_by_user"] == "Yes, trash it"
    assert entry["account"] and entry["time"].endswith("+00:00")


def test_trash_doc_approved_by_user_dry_run_and_repeat_run_write_nothing(_approved_log: Path) -> None:
    sent: list[httpx.Request] = []
    out = _trash_client(_USER_DOC, _SHARED_REVS, sent).trash_doc("DOC1", dry_run=True, approved_by_user="Yes", expect_title="User Tasks")
    assert out["output_state"] == "would_trash"
    again = _trash_client({**_USER_DOC, "trashed": True}, _SHARED_REVS, sent).trash_doc("DOC1", approved_by_user="Yes", expect_title="User Tasks")
    assert again["output_state"] == "trashed" and again["changed"] is False
    assert not [r for r in sent if r.method == "PATCH"]
    assert not _approved_log.exists()


@pytest.mark.parametrize(
    ("meta", "title", "reason"),
    [
        (_USER_DOC, "User Tasks (old)", "not the expected 'User Tasks (old)'"),
        (_USER_DOC, "user tasks", "not the expected"),
        ({**_USER_DOC, "ownedByMe": False, "owners": [{"emailAddress": "user@example.com"}]}, "User Tasks", "does not own it"),
        ({**_USER_DOC, "driveId": "0AShared"}, "User Tasks", "shared drive"),
        ({**_USER_DOC, "mimeType": "application/vnd.google-apps.folder"}, "User Tasks", "not a Google Doc"),
        ({**_USER_DOC, "capabilities": {"canTrash": False}}, "User Tasks", "cannot trash it"),
    ],
)
def test_trash_doc_approved_by_user_still_refuses_on_title_and_owner_rules(_approved_log: Path, meta: dict, title: str, reason: str) -> None:
    sent: list[httpx.Request] = []
    with pytest.raises(SoleEditorRefusedError, match=re.escape(reason)):
        _trash_client(meta, _SHARED_REVS, sent).trash_doc("DOC1", approved_by_user="Yes", expect_title=title)
    assert not [r for r in sent if r.method == "PATCH"]
    assert not _approved_log.exists()


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"approved_by_user": "Yes"}, "go together"),
        ({"expect_title": "User Tasks"}, "go together"),
        ({"approved_by_user": "   ", "expect_title": "User Tasks"}, "is empty"),
    ],
)
def test_trash_doc_approved_by_user_rejects_bad_arguments_before_any_request(kwargs: dict, reason: str) -> None:
    sent: list[httpx.Request] = []
    with pytest.raises(ValueError, match=reason):
        _trash_client(_USER_DOC, _SHARED_REVS, sent).trash_doc("DOC1", **kwargs)
    assert sent == []


def test_trash_doc_approved_by_user_fails_without_trashing_when_the_log_cannot_be_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setattr("nn_gdocs.google_docs_client.TRASH_APPROVED_BY_USER_LOG", blocker / "log.jsonl")
    sent: list[httpx.Request] = []
    with pytest.raises(OSError):
        _trash_client(_USER_DOC, _SHARED_REVS, sent).trash_doc("DOC1", approved_by_user="Yes", expect_title="User Tasks")
    assert not [r for r in sent if r.method == "PATCH"]


def _rename_client(meta: dict, sent: list[httpx.Request]) -> GoogleDocsClient:
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.method == "PATCH":
            return httpx.Response(200, json={"id": meta["id"], "name": json.loads(request.content)["name"]})
        return httpx.Response(200, json=meta)

    return _make_mock_client(handler)


_RENAMABLE = {"id": "DOC1", "name": "NN Agent State — x", "trashed": False, "capabilities": {"canRename": True}}


def test_rename_doc_patches_only_the_name() -> None:
    sent: list[httpx.Request] = []
    out = _rename_client(_RENAMABLE, sent).rename_doc(
        "https://docs.google.com/document/d/DOC1/edit", title="NN x__checkpoint", expect_title="NN Agent State — x"
    )
    assert out == {
        "output_state": "renamed",
        "changed": True,
        "dry_run": False,
        "document_id": "DOC1",
        "old_title": "NN Agent State — x",
        "title": "NN x__checkpoint",
    }
    patch = [r for r in sent if r.method == "PATCH"]
    assert len(patch) == 1 and json.loads(patch[0].content) == {"name": "NN x__checkpoint"}


def test_rename_doc_dry_run_checks_and_sends_no_write() -> None:
    sent: list[httpx.Request] = []
    out = _rename_client(_RENAMABLE, sent).rename_doc("DOC1", title="New", dry_run=True)
    assert out["output_state"] == "would_rename" and out["changed"] is True
    assert [r.method for r in sent] == ["GET"]


def test_rename_doc_already_titled_new_is_a_no_op_even_with_a_stale_expect_title() -> None:
    sent: list[httpx.Request] = []
    out = _rename_client({**_RENAMABLE, "name": "New"}, sent).rename_doc("DOC1", title="New", expect_title="Old")
    assert out["output_state"] == "renamed" and out["changed"] is False
    assert [r.method for r in sent] == ["GET"]


@pytest.mark.parametrize(
    ("meta", "expect_title", "reason"),
    [
        (_RENAMABLE, "Other", "not the expected 'Other'"),
        ({**_RENAMABLE, "trashed": True}, None, "in the trash"),
        ({**_RENAMABLE, "capabilities": {"canRename": False}}, None, "cannot rename"),
        ({**_RENAMABLE, "capabilities": {}}, None, "cannot rename"),
    ],
)
def test_rename_doc_refuses_and_never_writes(meta: dict, expect_title: str | None, reason: str) -> None:
    sent: list[httpx.Request] = []
    with pytest.raises(RenameRefusedError, match=reason):
        _rename_client(meta, sent).rename_doc("DOC1", title="New", expect_title=expect_title)
    assert [r.method for r in sent] == ["GET"]


def test_rename_doc_rejects_an_empty_title_before_any_request() -> None:
    sent: list[httpx.Request] = []
    with pytest.raises(ValueError, match="title is empty"):
        _rename_client(_RENAMABLE, sent).rename_doc("DOC1", title="  ")
    assert sent == []


def test_rename_doc_missing_file_raises_api_not_found() -> None:
    client = _make_mock_client(lambda request: httpx.Response(404, json={"error": {"message": "File not found"}}))
    with pytest.raises(ApiNotFoundError):
        client.rename_doc("DOC1", title="New")


def _title_client(files: list[dict[str, Any]] | Exception) -> tuple[GoogleDocsClient, list[str]]:
    listed: list[str] = []
    client = GoogleDocsClient.__new__(GoogleDocsClient)

    def list_folder(folder: str) -> list[dict[str, Any]]:
        listed.append(folder)
        if isinstance(files, Exception):
            raise files
        return files

    client.list_folder = list_folder  # type: ignore[method-assign]
    return client, listed


_DOC_MIME = "application/vnd.google-apps.document"


def test_resolve_doc_title_passes_ids_and_urls_through_without_listing() -> None:
    client, listed = _title_client([])
    doc_id = "DOC_ID_FOR_TEST_0123456789"
    assert client.resolve_doc_title(doc_id, "FOLDER") == (doc_id, None)
    url = f"https://docs.google.com/document/d/{doc_id}/edit"
    assert client.resolve_doc_title(url, "FOLDER") == (url, None)
    assert listed == []


def test_resolve_doc_title_looks_up_snake_case_titles() -> None:
    titles = ["merge__hld", "README", "NN_home", "pull_request_mini_agent_review__prompt"]
    client, listed = _title_client([{"id": f"ID_{t}", "name": t, "mimeType": _DOC_MIME} for t in titles])
    assert [client.resolve_doc_title(t, "FOLDER") for t in titles] == [(f"ID_{t}", t) for t in titles]
    assert len(listed) == len(titles)
    assert client.resolve_doc_title("DOC_SHORT", None) == ("DOC_SHORT", None)  # no folder to search: read it as an ID


def test_resolve_doc_title_finds_one_exact_doc_title() -> None:
    files = [
        {"id": "ID_GLOSSARY", "name": "NN Glossary", "mimeType": _DOC_MIME},
        {"id": "ID_HLD", "name": "NN Glossary__hld", "mimeType": _DOC_MIME},
        {"id": "ID_FOLDER", "name": "NN Glossary", "mimeType": "application/vnd.google-apps.folder"},
    ]
    client, listed = _title_client(files)
    assert client.resolve_doc_title(" NN Glossary ", "FOLDER") == ("ID_GLOSSARY", "NN Glossary")
    assert listed == ["FOLDER"]


def test_resolve_doc_title_refuses_no_match_and_several_matches() -> None:
    client, _ = _title_client([{"id": "A", "name": "NN Glossary__hld", "mimeType": _DOC_MIME}])
    with pytest.raises(TargetNotFoundError, match="no Google Doc in the NN folder has exactly that title"):
        client.resolve_doc_title("NN Glossary", "FOLDER")
    twins = [{"id": i, "name": "NN Glossary", "mimeType": _DOC_MIME} for i in ("A", "B")]
    client, _ = _title_client(twins)
    with pytest.raises(ValueError, match=r"2 Google Docs in the NN folder are titled 'NN Glossary' \(A, B\)"):
        client.resolve_doc_title("NN Glossary", "FOLDER")


def test_resolve_doc_title_needs_a_folder_and_surfaces_listing_errors() -> None:
    client, listed = _title_client([])
    with pytest.raises(ValueError, match="set NN_GDOCS_DEFAULT_FOLDER"):
        client.resolve_doc_title("NN Glossary", None)
    assert listed == []
    client, _ = _title_client(RuntimeError("Google API drive.files.list failed (HTTP 500)"))
    with pytest.raises(RuntimeError, match="drive.files.list failed"):
        client.resolve_doc_title("NN Glossary", "FOLDER")


def test_resolve_doc_title_keeps_a_malformed_urls_own_error() -> None:
    client, listed = _title_client([])
    with pytest.raises(ValueError, match="Tab selector in URL must not be empty"):
        client.resolve_doc_title("https://docs.google.com/document/d/DOC_ID_FOR_TEST_0123456789/edit?tab=", "FOLDER")
    assert listed == []


def test_resolve_doc_title_looks_up_a_title_containing_a_slash() -> None:
    client, _ = _title_client([{"id": "ID_CICD", "name": "CI/CD notes", "mimeType": _DOC_MIME}])
    assert client.resolve_doc_title("CI/CD notes", "FOLDER") == ("ID_CICD", "CI/CD notes")


def _kinds(reqs: list[dict[str, Any]]) -> list[str]:
    return [next(iter(r)) for r in reqs]


def _bullet_ranges(reqs: list[dict[str, Any]]) -> list[tuple[int, int]]:
    return [
        (r["createParagraphBullets"]["range"]["startIndex"], r["createParagraphBullets"]["range"]["endIndex"]) for r in reqs if "createParagraphBullets" in r
    ]


def test_replace_turns_dash_lines_into_real_bullets_with_half_line_spacing_before_the_delete() -> None:
    target = TextRange(start_index=10, end_index=20, tab_id="t.0", segment_end_index=40)
    reqs = build_replace_requests(target, "- alpha\nplain\n- beta", write_mode="SUGGEST", at_paragraph_start=True, at_paragraph_end=True)["requests"]
    assert reqs[0]["insertText"]["text"] == "alpha\nplain\nbeta"
    # Lines sit at 20 (alpha), 26 (plain), 32 (beta); paragraph requests come before the delete.
    assert _bullet_ranges(reqs) == [(20, 25), (32, 36)]
    spacing = [r["updateParagraphStyle"] for r in reqs if "updateParagraphStyle" in r and r["updateParagraphStyle"]["paragraphStyle"]]
    assert all(s["paragraphStyle"] == {"spaceBelow": {"magnitude": 6, "unit": "PT"}} for s in spacing) and len(spacing) == 2
    cleared = [r["deleteParagraphBullets"]["range"]["startIndex"] for r in reqs if "deleteParagraphBullets" in r]
    assert cleared == [26]
    assert _kinds(reqs)[-1] == "deleteContentRange"
    assert all(r.get("createParagraphBullets", {}).get("bulletPreset", "BULLET_DISC_CIRCLE_SQUARE") == "BULLET_DISC_CIRCLE_SQUARE" for r in reqs)


def test_replace_leaves_a_mid_paragraph_first_line_and_dashless_text_alone() -> None:
    target = TextRange(start_index=10, end_index=20, segment_end_index=40)
    reqs = build_replace_requests(target, "- alpha\n- beta", write_mode="EDIT")["requests"]
    # Mid-paragraph, the first line's dash stays literal: it would not start a line in the doc.
    assert reqs[0]["insertText"]["text"] == "- alpha\nbeta"
    assert _bullet_ranges(reqs) == [(28, 32)]
    single = build_replace_requests(target, "- b", write_mode="EDIT")["requests"]
    assert single[0]["insertText"]["text"] == "- b" and _bullet_ranges(single) == []
    plain = build_replace_requests(target, "one\ntwo", write_mode="EDIT")["requests"]
    assert _kinds(plain) == ["insertText", "deleteContentRange"]
    literal = build_replace_requests(target, "- cell", write_mode="EDIT", lists=False, at_paragraph_start=True)["requests"]
    assert literal[0]["insertText"]["text"] == "- cell" and _bullet_ranges(literal) == []


def test_insert_after_makes_new_dash_lines_bullets() -> None:
    anchor = TextRange(start_index=5, end_index=9, segment_end_index=40)
    reqs = build_insert_after_requests(anchor, "\n- gamma", write_mode="EDIT")["requests"]
    assert reqs[0]["insertText"]["text"] == "\ngamma"
    assert _bullet_ranges(reqs) == [(10, 15)]


def test_append_pins_an_index_for_list_lines_and_clears_bullets_inherited_from_a_last_list_item() -> None:
    assert _kinds(build_append_requests("\nplain", write_mode="EDIT")["requests"]) == ["insertText"]
    with pytest.raises(ValueError, match="list lines"):
        build_append_requests("\n- x", write_mode="EDIT")
    reqs = build_append_requests("\n- x\n[header] next", write_mode="EDIT", insert_index=50)["requests"]
    assert _bullet_ranges(reqs) == [(51, 52)]
    assert [r["deleteParagraphBullets"]["range"]["startIndex"] for r in reqs if "deleteParagraphBullets" in r] == [53]
    after_list = build_append_requests("\n\n[header] entry", write_mode="EDIT", insert_index=50, ends_in_list_item=True)["requests"]
    assert [r["deleteParagraphBullets"]["range"]["startIndex"] for r in after_list if "deleteParagraphBullets" in r] == [51, 52]
    assert _bullet_ranges(after_list) == []


def test_replace_all_makes_bullets_and_clears_old_ones_first() -> None:
    reqs = build_replace_all_requests("# Head\n- a\n- b\nTail", body_end=30)["requests"]
    assert reqs[1]["insertText"]["text"] == "Head\na\nb\nTail"
    assert _kinds(reqs)[2:4] == ["updateParagraphStyle", "deleteParagraphBullets"]
    assert _bullet_ranges(reqs) == [(6, 7), (8, 9)]


def test_list_spacing_requests_cover_only_list_items_missing_the_spacing() -> None:
    raw = {
        "body": {
            "content": [
                {"startIndex": 1, "endIndex": 4, "paragraph": {"elements": [], "bullet": {"listId": "l"}}},
                {
                    "startIndex": 4,
                    "endIndex": 7,
                    "paragraph": {"elements": [], "bullet": {"listId": "l"}, "paragraphStyle": {"spaceBelow": {"magnitude": 6, "unit": "PT"}}},
                },
                {"startIndex": 7, "endIndex": 9, "paragraph": {"elements": []}},
            ]
        }
    }
    reqs = build_list_spacing_requests(raw)
    assert [r["updateParagraphStyle"]["range"]["startIndex"] for r in reqs] == [1]


def test_create_doc_from_markdown_spaces_its_list_items(monkeypatch: pytest.MonkeyPatch) -> None:
    batches: list[dict[str, Any]] = []
    raw = {
        "documentId": "NEWDOC12345678901234",
        "body": {
            "content": [
                {
                    "startIndex": 1,
                    "endIndex": 3,
                    "paragraph": {"elements": [{"startIndex": 1, "endIndex": 3, "textRun": {"content": "a\n"}}], "bullet": {"listId": "l"}},
                },
            ]
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and "drive/v3/files" in str(request.url):
            return httpx.Response(200, json={"id": "NEWDOC12345678901234", "name": "Test"})
        if request.method == "GET" and "/documents/" in str(request.url):
            return httpx.Response(200, json=raw)
        if request.method == "POST" and ":batchUpdate" in str(request.url):
            batches.append(json.loads(request.content))
            return httpx.Response(200, json={"replies": [{}]})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    class _FakeCreds:
        token = "tok"
        valid = True

    monkeypatch.setattr("nn_gdocs.google_docs_client.resolve_account", lambda a: "agy")
    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda a, force_refresh=False: _FakeCreds())
    with GoogleDocsClient("agy", http_client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
        client.create_doc("Test", markdown="- a\n", pageless=False)
    assert len(batches) == 1
    assert batches[0]["requests"] == [
        {"deleteParagraphBullets": {"range": {"startIndex": 1, "endIndex": 2}}},
        {"createParagraphBullets": {"range": {"startIndex": 1, "endIndex": 2}, "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE"}},
        {
            "updateParagraphStyle": {
                "range": {"startIndex": 1, "endIndex": 3},
                "paragraphStyle": {"spaceBelow": {"magnitude": 6, "unit": "PT"}},
                "fields": "spaceBelow",
            }
        },
    ]


def test_writes_never_clear_the_bullet_of_the_paragraph_they_land_in() -> None:
    # insert "- new\n" at the start of an existing list item: the trailing segment is that item.
    anchor = TextRange(start_index=5, end_index=10, segment_end_index=40)
    reqs = build_insert_after_requests(anchor, "- new\n", write_mode="EDIT", at_paragraph_start=True)["requests"]
    assert _bullet_ranges(reqs) == [(10, 13)]
    assert not any("deleteParagraphBullets" in r for r in reqs)
    # replace a list item's whole text "foo" with "foo\n- bar": the first segment is still the item itself.
    target = TextRange(start_index=20, end_index=23, segment_end_index=40)
    reqs = build_replace_requests(target, "foo\n- bar", write_mode="EDIT", at_paragraph_start=True, at_paragraph_end=True)["requests"]
    assert _bullet_ranges(reqs) == [(27, 30)]
    assert not any("deleteParagraphBullets" in r for r in reqs)
    # A plain line between two list lines is a paragraph the write creates, so it is cleared.
    reqs = build_replace_requests(target, "- a\nplain\n- b", write_mode="EDIT", at_paragraph_start=True, at_paragraph_end=False)["requests"]
    assert [r["deleteParagraphBullets"]["range"]["startIndex"] for r in reqs if "deleteParagraphBullets" in r] == [25]


def _bullet_doc(*paras: tuple[str, bool]) -> dict[str, Any]:
    content, idx = [], 1
    for text, bulleted in paras:
        n = len(text.encode("utf-16-le")) // 2
        p: dict[str, Any] = {"elements": [{"startIndex": idx, "endIndex": idx + n, "textRun": {"content": text}}]}
        if bulleted:
            p["bullet"] = {"listId": "kix.l1"}
        content.append({"startIndex": idx, "endIndex": idx + n, "paragraph": p})
        idx += n
    return {"documentId": "DOC12345678901234567", "revisionId": "rev-1", "body": {"content": content}}


def _sending_client(doc: dict[str, Any], sent: list[dict[str, Any]]) -> GoogleDocsClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=doc)
        if request.method == "POST" and ":batchUpdate" in str(request.url):
            sent.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"writeControl": {"requiredRevisionId": "rev-2"}, "replies": [{}]})
        raise AssertionError(f"Unexpected {request.method} {request.url}")

    return _make_mock_client(handler)


def test_client_replace_and_insert_pass_paragraph_bounds_to_the_builders() -> None:
    sent: list[dict[str, Any]] = []
    client = _sending_client(_bullet_doc(("Intro\n", False), ("- old item\n", False)), sent)
    client.replace_text("DOC12345678901234567", find="- old item", replace="- new item", write_mode="EDIT")
    reqs = sent[-1]["requests"]
    assert reqs[0]["insertText"]["text"] == "new item"
    assert _bullet_ranges(reqs) == [(17, 25)]
    client.insert_after("DOC12345678901234567", after="Intro", text="\n- added", write_mode="EDIT")
    reqs = sent[-1]["requests"]
    assert reqs[0]["insertText"]["text"] == "\nadded"
    assert _bullet_ranges(reqs) == [(7, 12)]


def test_client_append_pins_an_index_after_a_list_item_and_for_list_lines() -> None:
    sent: list[dict[str, Any]] = []
    client = _sending_client(_bullet_doc(("Intro\n", False), ("last item\n", True)), sent)
    client.append_text("DOC12345678901234567", text="\n\n[header] entry", write_mode="EDIT")
    reqs = sent[-1]["requests"]
    assert reqs[0]["insertText"]["location"] == {"index": 16}
    assert [r["deleteParagraphBullets"]["range"]["startIndex"] for r in reqs if "deleteParagraphBullets" in r] == [17, 18]
    client = _sending_client(_bullet_doc(("Intro\n", False)), sent)
    client.append_text("DOC12345678901234567", text="\n- x", write_mode="EDIT")
    reqs = sent[-1]["requests"]
    assert reqs[0]["insertText"] == {"location": {"index": 6}, "text": "\nx"}
    assert _bullet_ranges(reqs) == [(7, 8)]
    client.append_text("DOC12345678901234567", text=" - tail", write_mode="EDIT")
    assert sent[-1]["requests"][0]["insertText"]["text"] == " - tail"


def test_list_restyle_gives_bulleted_lists_disc_glyphs_and_leaves_numbered_lists_alone() -> None:
    def para(start: int, end: int, list_id: str | None, level: int = 0) -> dict[str, Any]:
        p: dict[str, Any] = {"elements": []}
        if list_id:
            p["bullet"] = {"listId": list_id, "nestingLevel": level}
        return {"startIndex": start, "endIndex": end, "paragraph": p}

    raw = {
        "body": {
            "content": [
                para(1, 4, "dash"),
                para(4, 7, "dash", 1),
                para(7, 10, "dash", 2),
                para(10, 12, None),
                para(12, 15, "num"),
                para(15, 18, "disc"),
            ]
        },
        "lists": {
            "dash": {"listProperties": {"nestingLevels": [{"glyphSymbol": "-"}]}},
            "num": {"listProperties": {"nestingLevels": [{"glyphType": "DECIMAL"}]}},
            "disc": {"listProperties": {"nestingLevels": [{"glyphSymbol": "\u25cf"}]}},
        },
    }
    # The numbered list is left alone: re-creating it run by run would restart its numbering.
    assert build_list_restyle_requests(raw) == [
        {"deleteParagraphBullets": {"range": {"startIndex": 1, "endIndex": 9}}},
        {"createParagraphBullets": {"range": {"startIndex": 1, "endIndex": 9}, "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE"}},
    ]


def test_client_append_after_a_list_item_retries_a_revision_conflict_at_the_new_end() -> None:
    docs = [
        _bullet_doc(("Intro\n", False), ("last item\n", True)),
        _bullet_doc(("Intro\n", False), ("last item\n", True), ("posted meanwhile\n", False)),
    ]
    posts: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=docs[min(len(posts), 1)])
        if request.method == "POST" and ":batchUpdate" in str(request.url):
            posts.append(json.loads(request.content.decode("utf-8")))
            if len(posts) == 1:
                return httpx.Response(400, json={"error": {"code": 400, "status": "FAILED_PRECONDITION", "message": "revision mismatch"}})
            return httpx.Response(200, json={"writeControl": {"requiredRevisionId": "rev-3"}, "replies": [{}]})
        raise AssertionError(f"Unexpected {request.method} {request.url}")

    client = _make_mock_client(handler)
    client.append_text("DOC12345678901234567", text="\n[header] entry", write_mode="EDIT")
    assert len(posts) == 2
    assert posts[0]["requests"][0]["insertText"]["location"] == {"index": 16}
    # Rebuilt from the re-read: the last paragraph is now plain, so the retry appends unpinned at the end.
    assert "endOfSegmentLocation" in posts[1]["requests"][0]["insertText"]
    assert not any("deleteParagraphBullets" in r for r in posts[1]["requests"])


def test_client_append_gives_up_after_repeated_revision_conflicts() -> None:
    posts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=_bullet_doc(("Intro\n", False), ("last item\n", True)))
        posts.append(1)
        return httpx.Response(400, json={"error": {"code": 400, "status": "FAILED_PRECONDITION", "message": "revision mismatch"}})

    with pytest.raises(RevisionConflictError):
        _make_mock_client(handler).append_text("DOC12345678901234567", text="\n- x", write_mode="EDIT")
    assert len(posts) == 3


def test_auto_write_mode_follows_the_header_tag_and_explicit_edit_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nn_gdocs.google_docs_client._local_today_iso", lambda: "2026-12-08")
    sent: list[dict[str, Any]] = []
    docs = {
        "suggest": _build_header_doc("Owner: alice · #last-edit: 2026-12-04 · #suggest\n"),
        "edit": _build_header_doc("Owner: alice · #last-edit: 2026-12-04 · #edit\n"),
        "untagged": _build_header_doc("Plain first line\n", with_hr=False),
    }
    current = {"doc": docs["suggest"]}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=current["doc"])
        sent.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"writeControl": {"requiredRevisionId": "rev-11"}, "replies": [{}]})

    client = _make_mock_client(handler)

    # A #suggest doc: every AUTO write becomes a Suggested Edit, with no #last-edit stamp, and says why.
    for call in (
        lambda: client.replace_text("DOC12345678901234567", find="alpha", replace="beta", write_mode="AUTO"),
        lambda: client.insert_after("DOC12345678901234567", after="alpha", text=" gamma", write_mode="AUTO"),
        lambda: client.append_text("DOC12345678901234567", text="tail", write_mode="AUTO"),
    ):
        res = call()
        assert res.write_mode == "SUGGEST"
        assert res.mode_reason == "the doc's header carries #suggest"
        assert res.last_edit is None
    assert [body["writeControl"]["writeMode"] for body in sent] == ["SUGGEST"] * 3
    # An explicit EDIT is the user-approved override: it stays direct on a #suggest doc and has no mode_reason.
    res = client.replace_text("DOC12345678901234567", find="alpha", replace="beta", write_mode="EDIT")
    assert res.mode_reason is None
    assert res.last_edit is not None and res.last_edit.action == "stamp"
    # #edit and untagged docs: AUTO edits directly and stamps #last-edit where the header has one.
    for key in ("edit", "untagged"):
        current["doc"] = docs[key]
        res = client.replace_text("DOC12345678901234567", find="alpha", replace="beta", write_mode="AUTO", dry_run=True)
        assert res.write_mode == "EDIT"
        assert res.mode_reason == "the doc's header has no #suggest tag, so #edit (the default) applies"


def _accept_doc(header: str, threads: list[dict[str, Any]]) -> dict[str, Any]:
    para = {"paragraph": {"elements": [{"startIndex": 1, "textRun": {"content": header + "\n"}}]}}
    body = {"paragraph": {"elements": [{"startIndex": 2 + len(header), "textRun": {"content": "Body text.\n"}}]}}
    return {
        "documentId": "DOC12345678901234567",
        "revisionId": "rev-7",
        "tabs": [{"tabProperties": {"tabId": "t.0"}, "documentTab": {"body": {"content": [para, body]}}}],
        "suggestions": threads,
    }


def _thread(sid: str, name: str, status: str = "OPEN") -> dict[str, Any]:
    return {"suggestionId": sid, "status": status, "headPost": {"author": {"displayName": name, "user": f"users/{name}"}}}


@pytest.mark.parametrize(
    ("header", "sids", "refusal"),
    [
        ("Index: NN Working Docs · Owner: x · Status: #live · #edit", ["suggest.agent"], None),
        ("Index: NN Working Docs · Owner: x · Status: #live · #suggest", ["suggest.agent"], "carries #suggest"),
        ("Index: NN Working Docs · Owner: x · Status: #live · #edit", ["suggest.agent", "suggest.human"], "made by Human Reviewer, not an agent"),
        ("Index: NN Working Docs · Owner: x · Status: #live · #edit", ["suggest.gone"], "not a pending suggestion"),
        ("Index: NN Working Docs · Owner: x · Status: #live · #edit", ["suggest.done"], "not a pending suggestion"),
    ],
)
def test_accept_suggestions_accepts_agent_suggestions_and_refuses_the_rest(
    monkeypatch: pytest.MonkeyPatch, header: str, sids: list[str], refusal: str | None
) -> None:
    from nn_gdocs.nn_gdocs_errors import SuggestionAcceptRefusedError

    raw = _accept_doc(
        header, [_thread("suggest.agent", "Agent Beta"), _thread("suggest.human", "Human Reviewer"), _thread("suggest.done", "Agent Beta", "RESOLVED")]
    )
    batches: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, json=raw)
        batches.append(json.loads(req.content))
        return httpx.Response(200, json={"documentId": "DOC12345678901234567", "writeControl": {"requiredRevisionId": "rev-8"}})

    class _FakeCreds:
        token = "tok"
        valid = True

    monkeypatch.setattr("nn_gdocs.google_docs_client.resolve_account", lambda a: "claude")
    monkeypatch.setattr("nn_gdocs.google_docs_client.load_credentials", lambda a, force_refresh=False: _FakeCreds())

    def is_agent(author: dict[str, Any]) -> bool:
        return author.get("displayName") == "Agent Beta"

    with GoogleDocsClient("claude", http_client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
        if refusal is None:
            assert client.accept_suggestions("DOC12345678901234567", suggestion_ids=sids, is_agent=is_agent, dry_run=True).dry_run is True
            assert batches == []
            client.accept_suggestions("DOC12345678901234567", suggestion_ids=sids, is_agent=is_agent)
            assert batches == [{"requests": [{"acceptSuggestion": {"suggestionId": "suggest.agent"}}], "writeControl": {"requiredRevisionId": "rev-7"}}]
        else:
            with pytest.raises(SuggestionAcceptRefusedError, match=refusal):
                client.accept_suggestions("DOC12345678901234567", suggestion_ids=sids, is_agent=is_agent)
            assert batches == []
        with pytest.raises(ValueError, match="non-empty"):
            client.accept_suggestions("DOC12345678901234567", suggestion_ids=[" "], is_agent=is_agent)


def test_agent_account_matcher_reads_the_watch_config_else_local_accounts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nn_gdocs import google_docs_client as gdc
    from nn_gdocs import human_edits_watch as hew

    cfg = tmp_path / "human-edits-watch.json"
    cfg.write_text(json.dumps({"ignore_display_names": ["agy Lerner"], "ignore_user_ids": ["users/42"]}), encoding="utf-8")
    monkeypatch.setattr(hew, "DEFAULT_IGNORE_CONFIG_PATH", cfg)
    monkeypatch.setattr(hew, "list_accounts", list)
    agents = gdc.agent_account_matcher()
    assert agents.matches({"displayName": "agy Lerner"}) and agents.matches({"displayName": "Someone", "user": "users/42"})
    assert not agents.matches({"displayName": "Human Reviewer", "user": "users/7"})

    # No config file: every locally configured account, by its Drive identity.
    monkeypatch.setattr(hew, "DEFAULT_IGNORE_CONFIG_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(hew, "list_accounts", lambda: ["claude"])
    monkeypatch.setattr(gdc, "resolve_account", lambda a: a)
    monkeypatch.setattr(gdc, "load_credentials", lambda a, force_refresh=False: type("C", (), {"token": "t", "valid": True})())
    monkeypatch.setattr(gdc.GoogleDocsClient, "get_drive_user_identity", lambda self: {"display_name": "Hearo Live", "email": "claude@example.com"})
    local = gdc.agent_account_matcher()
    assert local.matches({"displayName": "Hearo Live"})
    assert not local.matches({"displayName": "agy Lerner"})


def _read_result(author: dict[str, Any]) -> dict[str, Any]:
    comment = {"commentId": "c1", "status": "OPEN", "headPost": {"author": author, "content": "Hi"}}
    return {"document_id": "DOC_1", "text": "Body", "comments": [comment], "suggestion_threads": [], "output_state": "ok", "url": "u"}


def _lookup_fails() -> Any:
    raise RuntimeError("codex's sign-in\nexpired")


def test_add_threads_awaiting_agent_puts_the_list_above_the_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(google_docs_client, "agent_account_matcher", lambda: IgnoredAccounts(display_names=frozenset({"other agent"})))
    out = google_docs_client.add_threads_awaiting_agent(_read_result({"displayName": "Pat Person"}))
    assert [t["id"] for t in out["threads_awaiting_agent"]] == ["c1"]
    assert list(out)[:5] == ["output_state", "document_id", "url", "threads_awaiting_agent", "text"]
    assert out["comments"]
    assert google_docs_client.add_threads_awaiting_agent(_read_result({"displayName": "Other Agent"}))["threads_awaiting_agent"] == []


def test_add_threads_awaiting_agent_skips_the_account_lookup_for_its_own_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(google_docs_client, "agent_account_matcher", _lookup_fails)
    out = google_docs_client.add_threads_awaiting_agent(_read_result({"me": True}))
    assert out["threads_awaiting_agent"] == []
    assert "threads_awaiting_agent_warning" not in out


def test_add_threads_awaiting_agent_survives_a_failed_account_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(google_docs_client, "agent_account_matcher", _lookup_fails)
    out = google_docs_client.add_threads_awaiting_agent(_read_result({"displayName": "Other Agent"}))
    assert [t["id"] for t in out["threads_awaiting_agent"]] == ["c1"]
    assert out["threads_awaiting_agent_warning"].endswith("codex's sign-in expired")
    assert out["text"] == "Body"
