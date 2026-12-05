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


def test_parse_inline_links_handles_balanced_parens_and_crlf_with_emoji() -> None:
    plain, spans = parse_inline_links(
        "Line 1\r\n🚀 [Mercury](https://en.wikipedia.org/wiki/Mercury_(planet)) ok"
    )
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
    assert preserved["requests"][1]["updateTextStyle"]["textStyle"] == {
        "link": {"bookmarkId": "kix.bm42"}
    }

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
                                                "textStyle": {
                                                    "link": {"url": "https://old.example.com"}
                                                },
                                                "suggestedTextStyleChanges": {
                                                    "suggest.rm1": {
                                                        "textStyle": {},
                                                        "textStyleSuggestionState": {
                                                            "linkSuggested": True
                                                        },
                                                    },
                                                    "suggest.rm2": {
                                                        "textStyle": {},
                                                        "textStyleSuggestionState": {
                                                            "linkSuggested": True
                                                        },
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
    assert any(
        s["type"] == "style" and s["ids"] == ["suggest.rm1", "suggest.rm2"] and s["url"] is None
        for s in rendered["suggestions"]
    )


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
                                                        "textStyle": {
                                                            "link": {"bookmarkId": "kix.bm42"}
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

    monkeypatch.setattr("nn_gdocs.client.resolve_account", lambda a: "agy")
    monkeypatch.setattr("nn_gdocs.client.load_credentials", lambda a, force_refresh=False: _FakeCreds())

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

    monkeypatch.setattr("nn_gdocs.client.resolve_account", lambda a: "agy")
    monkeypatch.setattr("nn_gdocs.client.load_credentials", lambda a, force_refresh=False: _FakeCreds())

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
                                                        "textStyle": {
                                                            "link": {"url": "https://new.example.com"}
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
    assert "[+SUGGESTED_LINK:[NN Glossary](https://new.example.com)]" in rendered["text"]
    assert rendered["links"] == [{"text": "NN Glossary", "url": "https://new.example.com"}]
    assert any(
        s["type"] == "style" and s["ids"] == ["suggest.link1"] and s["url"] == "https://new.example.com"
        for s in rendered["suggestions"]
    )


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
