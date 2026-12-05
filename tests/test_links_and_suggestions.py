"""Tests for #7: inline clickable links, link preservation, suggestion reject/delete, and auto-Pageless."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from nn_gdocs.client import (
    GoogleDocsClient,
    build_append_requests,
    build_delete_suggestion_requests,
    build_insert_after_requests,
    build_pageless_and_table_width_requests,
    build_reject_suggestion_requests,
    build_replace_requests,
    parse_inline_links,
)
from nn_gdocs.text_index import TextRange, find_text_range, render_document_markdown


def test_parse_inline_links_handles_multiple_links_and_utf16_emoji() -> None:
    plain, spans = parse_inline_links(
        "See 🚀 [NN Glossary](https://docs.google.com/document/d/abc/edit) and [Home](https://example.com)."
    )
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
    assert build_reject_suggestion_requests("suggest.abc") == {
        "requests": [{"rejectSuggestion": {"suggestionId": "suggest.abc"}}]
    }
    assert build_delete_suggestion_requests("suggest.abc") == {
        "requests": [{"deleteSuggestion": {"suggestionId": "suggest.abc"}}]
    }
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

    monkeypatch.setattr("nn_gdocs.client.resolve_account", lambda a: "agy")
    monkeypatch.setattr("nn_gdocs.client.load_credentials", lambda a, force_refresh=False: _FakeCreds())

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

    monkeypatch.setattr("nn_gdocs.client.resolve_account", lambda a: "agy")
    monkeypatch.setattr("nn_gdocs.client.load_credentials", fake_load)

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
                                                        "textStyle": {
                                                            "link": {"url": "https://example.com/new"}
                                                        },
                                                        "textStyleSuggestionState": {
                                                            "linkSuggested": True
                                                        },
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
