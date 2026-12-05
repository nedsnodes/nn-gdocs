"""Unit tests for Google Docs API v1 & Drive v3 requests, safety boundaries, and lifecycle."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from nn_gdocs import mcp_server
from nn_gdocs.client import (
    GoogleDocsClient,
    build_append_requests,
    build_insert_after_requests,
    build_insert_comment_requests,
    build_link_requests,
    build_replace_requests,
    build_reply_comment_requests,
    extract_doc_and_tab,
    extract_doc_id,
    extract_folder_id,
)
from nn_gdocs.text_index import TextRange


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
                                "paragraph": {
                                    "elements": [
                                        {"startIndex": 1, "endIndex": 12, "textRun": {"content": "hello item\n"}}
                                    ]
                                },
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
                                        "paragraph": {
                                            "elements": [
                                                {"startIndex": 1, "endIndex": 12, "textRun": {"content": "hello item\n"}}
                                            ]
                                        },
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
    assert extract_doc_and_tab(
        "https://docs.google.com/document/d/doc_example_12345/edit?tab=t.nested#heading=h.1"
    ) == ("doc_example_12345", "t.nested")
    assert extract_doc_id("bare_id_123") == "bare_id_123"
    assert (
        extract_folder_id("https://drive.google.com/drive/u/0/folders/folder_example_67890")
        == "folder_example_67890"
    )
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
    assert build_insert_comment_requests(
        rng, "Clarify this.", assignee_email="reviewer@example.com", required_revision_id="rev42"
    ) == {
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
        build_reply_comment_requests(
            comment_id="c1", content="bad", action="RESOLVE", assignee_email="a@example.com"
        )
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
        lambda r: httpx.Response(200, json=doc_with_matching_title)
        if r.method == "GET"
        else (_ for _ in ()).throw(AssertionError("Should not POST for stale URL tab ID"))
    )
    with pytest.raises(ValueError, match="not found"):
        stale_client.append_text(
            "https://docs.google.com/document/d/doc_tabs/edit?tab=t.deleted", text="nope"
        )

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
        lambda r: httpx.Response(200, json=ins_doc)
        if r.method == "GET"
        else (edit_posts.append(json.loads(r.content)) or httpx.Response(200, json={"writeControl": None}))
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
    not hasattr(__import__("os"), "supports_dir_fd")
    or __import__("os").name != "posix",
    reason="POSIX dir_fd containment test",
)
def test_export_markdown_cli_and_mcp_containment_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/drive/v3/files/doc_abc/export"
        assert request.url.params["mimeType"] == "text/markdown"
        return httpx.Response(200, text="# Title\n\nHello [world](https://example.com).\n")

    client = _make_mock_client(handler)

    inline = client.export_markdown("doc_abc")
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

    monkeypatch.setattr("nn_gdocs.client.os.link", fake_link)
    monkeypatch.setattr("nn_gdocs.client._supports_safe_dir_fd", lambda: True)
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
        mp.setattr("nn_gdocs.client.os.fsync", fail_second_fsync)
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
        mp.setattr("nn_gdocs.client.os.replace", fail_replace)
        with pytest.raises(OSError, match="disk full during replace"):
            client.export_markdown("doc_abc", output_path=cli_dest, overwrite=True)
    assert replace_called is True
    assert cli_dest.read_text(encoding="utf-8") == "original bytes"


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


def test_mcp_export_unsupported_platform_fails_before_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export_root = tmp_path / "exports"
    export_root.mkdir()
    monkeypatch.setenv("NN_GDOCS_EXPORT_DIR", str(export_root))
    monkeypatch.setattr("nn_gdocs.client._supports_safe_dir_fd", lambda: False)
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
