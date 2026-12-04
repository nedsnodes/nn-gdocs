"""Unit tests for UTF-16 index mapping and document rendering."""

from __future__ import annotations

import pytest

from nn_gdocs.text_index import (
    body_end_index,
    find_text_range,
    render_document_markdown,
    utf16_len,
)


def _sample_tabbed_doc() -> dict:
    # "Hi 🚀 " -> H(1), i(2), space(3), 🚀(4..6), space(6)
    # "bold"  -> 7..11
    # " old"  -> 11..15 (suggested deletion - skipped!)
    # " world\n" -> 15..22
    return {
        "documentId": "doc123",
        "title": "Sample Doc",
        "revisionId": "rev1",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Main"},
                "documentTab": {
                    "body": {
                        "content": [
                            {
                                "startIndex": 1,
                                "endIndex": 22,
                                "paragraph": {
                                    "paragraphStyle": {"namedStyleType": "NORMAL_TEXT"},
                                    "elements": [
                                        {"startIndex": 1, "endIndex": 7, "textRun": {"content": "Hi 🚀 "}},
                                        {"startIndex": 7, "endIndex": 11, "textRun": {"content": "bold"}},
                                        {
                                            "startIndex": 11,
                                            "endIndex": 15,
                                            "textRun": {
                                                "content": " old",
                                                "suggestedDeletionIds": ["sug.1"],
                                            },
                                        },
                                        {
                                            "startIndex": 15,
                                            "endIndex": 22,
                                            "textRun": {
                                                "content": " world\n",
                                                "textStyle": {"link": {"url": "https://example.com"}},
                                            },
                                        },
                                    ],
                                },
                            }
                        ]
                    }
                },
            }
        ],
        "comments": [{"id": "c1", "content": "check this"}],
    }


def test_utf16_len_surrogate_pair() -> None:
    assert utf16_len("abc") == 3
    assert utf16_len("🚀") == 2
    assert utf16_len("Hi 🚀") == 5


def test_find_text_range_across_runs_emoji_and_deleted_suggestion() -> None:
    doc = _sample_tabbed_doc()
    # Spans across "bold" (7..11), skips " old" (11..15), continues into " world" (15..21)
    rng = find_text_range(doc, "bold world")
    assert rng.start_index == 7
    assert rng.end_index == 21
    assert rng.tab_id == "t.0"
    assert rng.to_api_range() == {"startIndex": 7, "endIndex": 21, "tabId": "t.0"}


def test_find_text_range_not_found() -> None:
    doc = _sample_tabbed_doc()
    with pytest.raises(ValueError, match="not found"):
        find_text_range(doc, "nonexistent")


def test_body_end_index() -> None:
    doc = _sample_tabbed_doc()
    idx, tab_id = body_end_index(doc)
    assert idx == 21
    assert tab_id == "t.0"


def test_render_document_markdown_includes_suggestions_links_comments() -> None:
    rendered = render_document_markdown(_sample_tabbed_doc())
    assert "[-SUGGESTED_DEL: old]" in rendered["text"]
    assert rendered["links"] == [{"text": "world", "url": "https://example.com"}]
    assert len(rendered["suggestions"]) == 1
    assert rendered["comments"] == [{"id": "c1", "content": "check this"}]
