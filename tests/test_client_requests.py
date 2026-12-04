"""Unit tests for Google Docs API v1 batchUpdate request builders and Markdown export."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import httpx

from nn_gdocs.client import (
    GoogleDocsClient,
    build_insert_after_requests,
    build_insert_comment_requests,
    build_link_requests,
    build_replace_requests,
    build_reply_comment_requests,
    extract_doc_id,
    extract_folder_id,
)
from nn_gdocs.text_index import TextRange


def test_url_extraction() -> None:
    assert (
        extract_doc_id("https://docs.google.com/document/d/doc_example_12345/edit?usp=drivesdk")
        == "doc_example_12345"
    )
    assert extract_doc_id("bare_id_123") == "bare_id_123"
    assert (
        extract_folder_id("https://drive.google.com/drive/u/0/folders/folder_example_67890")
        == "folder_example_67890"
    )


def test_suggest_replace_payload() -> None:
    rng = TextRange(start_index=10, end_index=20, tab_id="t.0")
    payload = build_replace_requests(rng, "new text", write_mode="SUGGEST", required_revision_id="rev9")
    assert payload == {
        "requests": [
            {"insertText": {"location": {"index": 20, "tabId": "t.0"}, "text": "new text"}},
            {"deleteContentRange": {"range": {"startIndex": 10, "endIndex": 20, "tabId": "t.0"}}},
        ],
        "writeControl": {"writeMode": "SUGGEST", "requiredRevisionId": "rev9"},
    }


def test_edit_insert_after_payload() -> None:
    rng = TextRange(start_index=5, end_index=12)
    payload = build_insert_after_requests(rng, " added", write_mode="EDIT")
    assert payload == {
        "requests": [{"insertText": {"location": {"index": 12}, "text": " added"}}],
        "writeControl": {"writeMode": "EDIT"},
    }


def test_insert_comment_payload() -> None:
    rng = TextRange(start_index=10, end_index=25, tab_id="t.0")
    payload = build_insert_comment_requests(rng, "Clarify this.", assignee_email="reviewer@example.com")
    assert payload == {
        "requests": [
            {
                "insertComment": {
                    "content": "Clarify this.",
                    "assigneeEmailAddress": "reviewer@example.com",
                    "range": {"startIndex": 10, "endIndex": 25, "tabId": "t.0"},
                }
            }
        ]
    }


def test_reply_comment_payload() -> None:
    payload = build_reply_comment_requests("doco.abc", "Done!", action="RESOLVE")
    assert payload == {
        "requests": [
            {
                "addCommentReply": {
                    "commentId": "doco.abc",
                    "post": {"content": "Done!", "commentAction": "RESOLVE"},
                }
            }
        ]
    }


def test_link_payload() -> None:
    rng = TextRange(start_index=3, end_index=18, tab_id="t.0")
    payload = build_link_requests(rng, "https://docs.google.com/document/d/abc/edit")
    assert payload["writeControl"] == {"writeMode": "EDIT"}
    assert payload["requests"][0]["updateTextStyle"]["textStyle"] == {
        "link": {"url": "https://docs.google.com/document/d/abc/edit"}
    }


def test_export_markdown_inline_and_to_file(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/drive/v3/files/doc_abc/export"
        assert request.url.params["mimeType"] == "text/markdown"
        assert request.headers["Authorization"] == "Bearer fake-token"
        return httpx.Response(200, text="# Title\n\nHello [world](https://example.com).\n")

    client = GoogleDocsClient.__new__(GoogleDocsClient)
    client.account = "test"
    client._creds = SimpleNamespace(token="fake-token")
    client._http = httpx.Client(transport=httpx.MockTransport(handler))

    inline = client.export_markdown("doc_abc")
    assert inline["document_id"] == "doc_abc"
    assert inline["markdown"] == "# Title\n\nHello [world](https://example.com).\n"
    assert "output_path" not in inline

    dest = tmp_path / "docs" / "exported.md"
    saved = client.export_markdown("https://docs.google.com/document/d/doc_abc/edit", output_path=dest)
    assert saved["output_path"] == str(dest)
    assert "markdown" not in saved
    assert dest.read_text(encoding="utf-8") == "# Title\n\nHello [world](https://example.com).\n"
