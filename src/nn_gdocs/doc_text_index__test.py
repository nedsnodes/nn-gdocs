"""Unit tests for UTF-16 index mapping, contiguity, tab selection, and rendering."""

from __future__ import annotations

from typing import Any

import pytest

from nn_gdocs.doc_text_index import (
    ParagraphPlace,
    body_end_index,
    find_needle_positions,
    find_text_range,
    paragraph_at,
    render_document_markdown,
    select_tab,
    split_list_markers,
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
        "suggestions": [{"suggestionId": "sug.1", "status": "OPEN"}],
    }


def test_utf16_len_surrogate_pair() -> None:
    assert utf16_len("abc") == 3
    assert utf16_len("🚀") == 2
    assert utf16_len("Hi 🚀") == 5


def test_find_text_range_contiguous_across_emoji_and_runs() -> None:
    doc = _sample_tabbed_doc()
    rng = find_text_range(doc, "Hi 🚀 bold")
    assert rng.start_index == 1
    assert rng.end_index == 11
    assert rng.tab_id == "t.0"
    assert rng.segment_end_index == 22
    assert rng.to_api_range() == {"startIndex": 1, "endIndex": 11, "tabId": "t.0"}


def test_find_text_range_rejects_match_spanning_pending_deletion() -> None:
    doc = _sample_tabbed_doc()
    with pytest.raises(ValueError, match="contiguous"):
        find_text_range(doc, "bold world")


def test_find_text_range_does_not_shift_occurrence_past_discontiguous_first_match() -> None:
    doc = {
        "documentId": "doc_occ",
        "body": {
            "content": [
                {
                    "startIndex": 1,
                    "endIndex": 20,
                    "paragraph": {
                        "elements": [
                            {"startIndex": 1, "endIndex": 2, "textRun": {"content": "A"}},
                            {
                                "startIndex": 2,
                                "endIndex": 5,
                                "textRun": {"content": "del", "suggestedDeletionIds": ["s1"]},
                            },
                            {"startIndex": 5, "endIndex": 10, "textRun": {"content": "B AB\n"}},
                        ]
                    },
                }
            ]
        },
    }
    # Occurrence 1 is the discontiguous "AB" across [1..2) + [5..6) and must be rejected,
    # NOT silently shifted onto the second contiguous "AB" at [7..9).
    with pytest.raises(ValueError, match="contiguous"):
        find_text_range(doc, "AB", occurrence=1)
    occ2 = find_text_range(doc, "AB", occurrence=2)
    assert (occ2.start_index, occ2.end_index) == (7, 9)


def test_find_text_range_flags_newline_before_table_as_protected() -> None:
    doc = {
        "documentId": "doc_pretable",
        "body": {
            "content": [
                {
                    "startIndex": 1,
                    "endIndex": 7,
                    "paragraph": {"elements": [{"startIndex": 1, "endIndex": 7, "textRun": {"content": "intro\n"}}]},
                },
                {
                    "startIndex": 7,
                    "endIndex": 16,
                    "table": {
                        "tableRows": [
                            {
                                "tableCells": [
                                    {
                                        "content": [
                                            {
                                                "startIndex": 9,
                                                "endIndex": 14,
                                                "paragraph": {"elements": [{"startIndex": 9, "endIndex": 14, "textRun": {"content": "cell\n"}}]},
                                            }
                                        ]
                                    }
                                ]
                            }
                        ]
                    },
                },
                {
                    "startIndex": 16,
                    "endIndex": 20,
                    "paragraph": {"elements": [{"startIndex": 16, "endIndex": 20, "textRun": {"content": "end\n"}}]},
                },
            ]
        },
    }
    rng = find_text_range(doc, "intro\n")
    assert rng.ends_on_protected_boundary is True
    safe_rng = find_text_range(doc, "intro")
    assert safe_rng.ends_on_protected_boundary is False


def test_render_document_markdown_recurses_nested_tables() -> None:
    doc = {
        "documentId": "doc_nested",
        "body": {
            "content": [
                {
                    "startIndex": 1,
                    "endIndex": 30,
                    "table": {
                        "tableRows": [
                            {
                                "tableCells": [
                                    {
                                        "content": [
                                            {
                                                "startIndex": 3,
                                                "endIndex": 20,
                                                "table": {
                                                    "tableRows": [
                                                        {
                                                            "tableCells": [
                                                                {
                                                                    "content": [
                                                                        {
                                                                            "startIndex": 5,
                                                                            "endIndex": 15,
                                                                            "paragraph": {
                                                                                "elements": [
                                                                                    {
                                                                                        "startIndex": 5,
                                                                                        "endIndex": 15,
                                                                                        "textRun": {
                                                                                            "content": "NestedLink",
                                                                                            "textStyle": {"link": {"url": "https://nested.example"}},
                                                                                        },
                                                                                    }
                                                                                ]
                                                                            },
                                                                        }
                                                                    ]
                                                                }
                                                            ]
                                                        }
                                                    ]
                                                },
                                            }
                                        ]
                                    }
                                ]
                            }
                        ]
                    },
                }
            ]
        },
    }
    rendered = render_document_markdown(doc)
    assert "[NestedLink](https://nested.example)" in rendered["text"]
    assert rendered["links"] == [{"text": "NestedLink", "url": "https://nested.example"}]


def test_deleted_table_of_contents_is_marked_in_read_and_skipped_in_find() -> None:
    doc = {
        "documentId": "doc_toc",
        "body": {
            "content": [
                {
                    "startIndex": 1,
                    "endIndex": 10,
                    "tableOfContents": {
                        "suggestedDeletionIds": ["sug.toc"],
                        "content": [
                            {
                                "startIndex": 1,
                                "endIndex": 8,
                                "paragraph": {"elements": [{"startIndex": 1, "endIndex": 8, "textRun": {"content": "Budget\n"}}]},
                            }
                        ],
                    },
                },
                {
                    "startIndex": 10,
                    "endIndex": 18,
                    "paragraph": {"elements": [{"startIndex": 10, "endIndex": 17, "textRun": {"content": "Budget\n"}}]},
                },
            ]
        },
    }
    rendered = render_document_markdown(doc)
    assert "[-SUGGESTED_DEL:Budget]" in rendered["text"]
    rng = find_text_range(doc, "Budget", occurrence=1)
    assert (rng.start_index, rng.end_index) == (10, 16)


def test_live_table_of_contents_is_skipped_in_find_and_newline_before_toc_protected() -> None:
    doc = {
        "documentId": "doc_live_toc",
        "body": {
            "content": [
                {
                    "startIndex": 1,
                    "endIndex": 7,
                    "paragraph": {"elements": [{"startIndex": 1, "endIndex": 7, "textRun": {"content": "Title\n"}}]},
                },
                {
                    "startIndex": 7,
                    "endIndex": 20,
                    "tableOfContents": {
                        "content": [
                            {
                                "startIndex": 8,
                                "endIndex": 20,
                                "paragraph": {"elements": [{"startIndex": 8, "endIndex": 20, "textRun": {"content": "Architecture\n"}}]},
                            }
                        ]
                    },
                },
                {
                    "startIndex": 20,
                    "endIndex": 33,
                    "paragraph": {"elements": [{"startIndex": 20, "endIndex": 33, "textRun": {"content": "Architecture\n"}}]},
                },
            ]
        },
    }
    rng = find_text_range(doc, "Architecture", occurrence=1)
    assert (rng.start_index, rng.end_index) == (20, 32)
    pre_toc = find_text_range(doc, "Title\n")
    assert pre_toc.ends_on_protected_boundary is True


def test_skip_suggested_insertions_for_direct_edit_targeting() -> None:
    doc = {
        "documentId": "doc_ins",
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
    suggest_rng = find_text_range(doc, "Budget", occurrence=1, skip_suggested_insertions=False)
    assert (suggest_rng.start_index, suggest_rng.end_index) == (1, 7)
    live_rng = find_text_range(doc, "Budget", occurrence=1, skip_suggested_insertions=True)
    assert (live_rng.start_index, live_rng.end_index) == (8, 14)

    # Row-level suggestedInsertionIds must also be skipped when skip_suggested_insertions=True
    row_ins_doc = {
        "documentId": "doc_row_ins",
        "body": {
            "content": [
                {
                    "startIndex": 1,
                    "endIndex": 25,
                    "table": {
                        "tableRows": [
                            {
                                "suggestedInsertionIds": ["sug.row_ins"],
                                "tableCells": [
                                    {
                                        "content": [
                                            {
                                                "startIndex": 3,
                                                "endIndex": 10,
                                                "paragraph": {"elements": [{"startIndex": 3, "endIndex": 10, "textRun": {"content": "Budget\n"}}]},
                                            }
                                        ]
                                    }
                                ],
                            },
                            {
                                "tableCells": [
                                    {
                                        "content": [
                                            {
                                                "startIndex": 14,
                                                "endIndex": 21,
                                                "paragraph": {"elements": [{"startIndex": 14, "endIndex": 21, "textRun": {"content": "Budget\n"}}]},
                                            }
                                        ]
                                    }
                                ],
                            },
                        ]
                    },
                }
            ]
        },
    }
    row_live = find_text_range(row_ins_doc, "Budget", occurrence=1, skip_suggested_insertions=True)
    assert (row_live.start_index, row_live.end_index) == (14, 20)


def test_select_tab_rejects_explicit_tab_on_legacy_doc_without_tabs() -> None:
    legacy_doc = {"documentId": "legacy", "body": {"content": []}}
    with pytest.raises(ValueError, match="document has no tabs"):
        select_tab(legacy_doc, tab_id="t.0")


def test_render_escapes_table_pipes_and_lists_tabs() -> None:
    doc = _sample_tabbed_doc()
    doc["tabs"][0]["documentTab"]["body"]["content"].append(
        {
            "startIndex": 22,
            "endIndex": 40,
            "table": {
                "tableRows": [
                    {
                        "tableCells": [
                            {
                                "content": [
                                    {
                                        "startIndex": 24,
                                        "endIndex": 39,
                                        "paragraph": {"elements": [{"startIndex": 24, "endIndex": 39, "textRun": {"content": "Sales | Support\n"}}]},
                                    }
                                ]
                            }
                        ]
                    }
                ]
            },
        }
    )
    rendered = render_document_markdown(doc)
    assert r"Sales \| Support" in rendered["text"]
    assert rendered["tabs"] == [{"tab_id": "t.0", "title": "Main"}]
    assert "[ world](https://example.com)" in rendered["text"]


def test_enclosing_deletion_takes_precedence_over_inner_suggested_insertion() -> None:
    doc = {
        "documentId": "doc_mixed_sug",
        "body": {
            "content": [
                {
                    "startIndex": 1,
                    "endIndex": 15,
                    "table": {
                        "tableRows": [
                            {
                                "suggestedDeletionIds": ["sug.del_row"],
                                "tableCells": [
                                    {
                                        "content": [
                                            {
                                                "startIndex": 3,
                                                "endIndex": 10,
                                                "paragraph": {
                                                    "elements": [
                                                        {
                                                            "startIndex": 3,
                                                            "endIndex": 10,
                                                            "textRun": {
                                                                "content": "Target\n",
                                                                "suggestedInsertionIds": ["sug.ins_run"],
                                                            },
                                                        }
                                                    ]
                                                },
                                            }
                                        ]
                                    }
                                ],
                            }
                        ]
                    },
                },
                {
                    "startIndex": 15,
                    "endIndex": 23,
                    "paragraph": {"elements": [{"startIndex": 15, "endIndex": 22, "textRun": {"content": "Target\n"}}]},
                },
            ]
        },
    }
    rendered = render_document_markdown(doc)
    assert "[-SUGGESTED_DEL:Target]" in rendered["text"]
    assert "[+SUGGESTED_INS:Target" not in rendered["text"]
    assert any(s["type"] == "insertion" and s["ids"] == ["sug.ins_run"] for s in rendered["suggestions"])
    assert any(s["type"] == "deletion" and s["ids"] == ["sug.del_row"] for s in rendered["suggestions"])
    rng = find_text_range(doc, "Target", occurrence=1)
    assert (rng.start_index, rng.end_index) == (15, 21)


def test_find_text_range_rejects_inline_object_and_cell_boundary_gaps() -> None:
    doc = {
        "documentId": "doc_gap",
        "body": {
            "content": [
                {
                    "startIndex": 1,
                    "endIndex": 12,
                    "paragraph": {
                        "elements": [
                            {"startIndex": 1, "endIndex": 5, "textRun": {"content": "left"}},
                            {"startIndex": 5, "endIndex": 6, "inlineObjectElement": {"inlineObjectId": "img1"}},
                            {"startIndex": 6, "endIndex": 12, "textRun": {"content": "right\n"}},
                        ]
                    },
                },
                {
                    "startIndex": 12,
                    "endIndex": 30,
                    "table": {
                        "tableRows": [
                            {
                                "tableCells": [
                                    {
                                        "content": [
                                            {
                                                "startIndex": 14,
                                                "endIndex": 18,
                                                "paragraph": {"elements": [{"startIndex": 14, "endIndex": 18, "textRun": {"content": "foo\n"}}]},
                                            }
                                        ]
                                    },
                                    {
                                        "content": [
                                            {
                                                "startIndex": 18,
                                                "endIndex": 22,
                                                "paragraph": {"elements": [{"startIndex": 18, "endIndex": 22, "textRun": {"content": "bar\n"}}]},
                                            }
                                        ]
                                    },
                                ]
                            },
                            {
                                "suggestedDeletionIds": ["sug.row"],
                                "tableCells": [
                                    {
                                        "content": [
                                            {
                                                "startIndex": 23,
                                                "endIndex": 29,
                                                "paragraph": {"elements": [{"startIndex": 23, "endIndex": 29, "textRun": {"content": "ghost\n"}}]},
                                            }
                                        ]
                                    }
                                ],
                            },
                        ]
                    },
                },
            ]
        },
    }
    with pytest.raises(ValueError, match="contiguous"):
        find_text_range(doc, "leftright")
    with pytest.raises(ValueError, match="contiguous"):
        find_text_range(doc, "foo\nbar")
    with pytest.raises(ValueError, match="not found"):
        find_text_range(doc, "ghost")

    cell_match = find_text_range(doc, "foo")
    assert (cell_match.start_index, cell_match.end_index, cell_match.segment_end_index) == (14, 17, 18)


def test_select_tab_id_precedence_nested_and_ambiguous_titles() -> None:
    doc = {
        "tabs": [
            {
                "tabProperties": {"tabId": "t.first", "title": "t.second"},
                "documentTab": {"body": {"content": []}},
                "childTabs": [
                    {
                        "tabProperties": {"tabId": "t.second", "title": "Shared"},
                        "documentTab": {"body": {"content": []}},
                    }
                ],
            },
            {
                "tabProperties": {"tabId": "t.third", "title": "Shared"},
                "documentTab": {"body": {"content": []}},
            },
        ]
    }
    _, resolved = select_tab(doc, tab_id="t.second")
    assert resolved == "t.second"

    with pytest.raises(ValueError, match="Ambiguous tab title"):
        select_tab(doc, tab_id="Shared")


def test_find_text_range_not_found() -> None:
    doc = _sample_tabbed_doc()
    with pytest.raises(ValueError, match="not found"):
        find_text_range(doc, "nonexistent")


def test_body_end_index() -> None:
    doc = _sample_tabbed_doc()
    idx, tab_id = body_end_index(doc)
    assert idx == 21
    assert tab_id == "t.0"


def test_render_document_markdown_preserves_table_links_suggestions_and_threads() -> None:
    doc = _sample_tabbed_doc()
    doc["tabs"][0]["documentTab"]["body"]["content"].append(
        {
            "startIndex": 22,
            "endIndex": 40,
            "table": {
                "tableRows": [
                    {
                        "tableCells": [
                            {
                                "content": [
                                    {
                                        "startIndex": 24,
                                        "endIndex": 39,
                                        "paragraph": {
                                            "elements": [
                                                {
                                                    "startIndex": 24,
                                                    "endIndex": 31,
                                                    "textRun": {
                                                        "content": "DocLink",
                                                        "textStyle": {"link": {"url": "https://docs.example/1"}},
                                                    },
                                                },
                                                {
                                                    "startIndex": 31,
                                                    "endIndex": 39,
                                                    "textRun": {
                                                        "content": " added\n",
                                                        "suggestedInsertionIds": ["sug.cell"],
                                                    },
                                                },
                                            ]
                                        },
                                    }
                                ]
                            }
                        ]
                    }
                ]
            },
        }
    )
    rendered = render_document_markdown(doc)
    assert "[-SUGGESTED_DEL: old]" in rendered["text"]
    assert "[DocLink](https://docs.example/1)" in rendered["text"]
    assert "[+SUGGESTED_INS: added]" in rendered["text"]
    assert any(s["ids"] == ["sug.cell"] for s in rendered["suggestions"])
    assert {"text": "DocLink", "url": "https://docs.example/1"} in rendered["links"]
    assert rendered["suggestion_threads"] == [{"suggestionId": "sug.1", "status": "OPEN"}]
    assert rendered["comments"] == [{"id": "c1", "content": "check this"}]


def test_render_document_markdown_records_exact_header_before_first_hr() -> None:
    doc = {
        "documentId": "doc_hr",
        "title": "With HR",
        "revisionId": "rev-1",
        "body": {
            "content": [
                {"paragraph": {"elements": [{"textRun": {"content": "\n"}}]}},
                {"paragraph": {"elements": [{"textRun": {"content": "Index: Home\n"}}]}},
                {"paragraph": {"elements": [{"textRun": {"content": "\n"}}]}},
                {"paragraph": {"elements": [{"textRun": {"content": "Related: Goals\n"}}]}},
                {"paragraph": {"elements": [{"horizontalRule": {}}, {"textRun": {"content": "\n"}}]}},
                {"paragraph": {"elements": [{"textRun": {"content": "\n"}}]}},
                {
                    "paragraph": {
                        "paragraphStyle": {"namedStyleType": "HEADING_2"},
                        "elements": [{"textRun": {"content": "Body\n"}}],
                    }
                },
                {"paragraph": {"elements": [{"textRun": {"content": "Body text.\n"}}]}},
            ]
        },
    }
    rendered = render_document_markdown(doc)
    hdr = rendered["header_before_first_hr"]
    assert rendered["text"].startswith(hdr)
    assert hdr == "Index: Home\n\nRelated: Goals\n\n"
    # Stripping the exact header prefix preserves the intentional blank line above "## Body".
    assert rendered["text"][len(hdr) :] == "\n## Body\nBody text."


def test_render_document_markdown_returns_empty_header_when_no_hr_exists() -> None:
    doc = {
        "documentId": "doc_no_hr",
        "title": "No HR",
        "revisionId": "rev-2",
        "body": {
            "content": [
                {"paragraph": {"elements": [{"textRun": {"content": "Index: Home\n"}}]}},
                {"paragraph": {"elements": [{"textRun": {"content": "\n"}}]}},
                {"paragraph": {"elements": [{"textRun": {"content": "Body text.\n"}}]}},
            ]
        },
    }
    rendered = render_document_markdown(doc)
    assert rendered["header_before_first_hr"] == ""
    assert rendered["text"] == "Index: Home\n\nBody text."


def test_render_document_markdown_handles_doc_ending_at_hr() -> None:
    doc = {
        "documentId": "doc_only_hr",
        "title": "Only HR",
        "revisionId": "rev-3",
        "body": {
            "content": [
                {"paragraph": {"elements": [{"textRun": {"content": "Index: Home\n"}}]}},
                {"paragraph": {"elements": [{"horizontalRule": {}}, {"textRun": {"content": "\n"}}]}},
            ]
        },
    }
    rendered = render_document_markdown(doc)
    assert rendered["text"] == "Index: Home"
    assert rendered["header_before_first_hr"] == "Index: Home"


def _doc_from_elements(elements: list[dict[str, Any]], *, tab_id: str = "t.0") -> dict[str, Any]:
    return {
        "documentId": "DOC12345678901234567",
        "revisionId": "rev-1",
        "tabs": [
            {
                "tabProperties": {"tabId": tab_id, "title": "Tab 1"},
                "documentTab": {"body": {"content": elements}},
            }
        ],
    }


def _para(text: str, start: int, *, style: str = "NORMAL_TEXT") -> tuple[dict[str, Any], int]:
    end = start + len(text.encode("utf-16-le")) // 2
    return (
        {
            "startIndex": start,
            "endIndex": end,
            "paragraph": {
                "paragraphStyle": {"namedStyleType": style},
                "elements": [{"startIndex": start, "endIndex": end, "textRun": {"content": text}}],
            },
        },
        end,
    )


def _hr(start: int) -> tuple[dict[str, Any], int]:
    return (
        {
            "startIndex": start,
            "endIndex": start + 2,
            "paragraph": {
                "elements": [
                    {"startIndex": start, "endIndex": start + 1, "horizontalRule": {}},
                    {"startIndex": start + 1, "endIndex": start + 2, "textRun": {"content": "\n"}},
                ]
            },
        },
        start + 2,
    )


def test_find_header_last_edit_range_before_hr_ignores_body() -> None:
    from nn_gdocs.doc_text_index import find_header_last_edit_range

    p1, idx = _para("Index: NN Home · #last-edit: 2026-12-04 · #live\n", 1)
    hr, idx = _hr(idx)
    p2, _ = _para("Body mentions #last-edit: 2020-01-01 as example\n", idx)
    doc = _doc_from_elements([{"endIndex": 1, "sectionBreak": {}}, p1, hr, p2])

    found = find_header_last_edit_range(doc)
    assert found is not None
    rng, value = found
    assert value == "2026-12-04"
    assert rng.tab_id == "t.0"
    assert rng.start_index == 1 + len("Index: NN Home · #last-edit: ")
    assert rng.end_index == rng.start_index + len("2026-12-04")

    # Doc with #last-edit ONLY in body after HR returns None
    p_no_tag, idx2 = _para("Index: NN Home · #live\n", 1)
    hr2, idx2 = _hr(idx2)
    p_body, _ = _para("Body mentions #last-edit: 2026-12-04\n", idx2)
    assert find_header_last_edit_range(_doc_from_elements([p_no_tag, hr2, p_body])) is None

    # A pending suggested-deleted H1 title before the header line does not block stamping
    del_h1 = {
        "startIndex": 1,
        "endIndex": 8,
        "paragraph": {
            "paragraphStyle": {"namedStyleType": "HEADING_1"},
            "elements": [
                {
                    "startIndex": 1,
                    "endIndex": 8,
                    "textRun": {"content": "Title\n", "suggestedDeletionIds": ["suggest.del1"]},
                }
            ],
        },
    }
    p_meta, idx3 = _para("Index: NN Home · #last-edit: 2026-12-04 · #edit\n", 8)
    hr3, _ = _hr(idx3)
    found_del_h1 = find_header_last_edit_range(_doc_from_elements([del_h1, p_meta, hr3]))
    assert found_del_h1 is not None and found_del_h1[1] == "2026-12-04"


def test_find_header_last_edit_range_split_runs_and_pending() -> None:
    from nn_gdocs.doc_text_index import find_header_last_edit_range

    # Split across three runs before a horizontal rule: "#last-edit:" + " " + "pending\n"
    p1 = {
        "startIndex": 1,
        "endIndex": 21,
        "paragraph": {
            "paragraphStyle": {"namedStyleType": "NORMAL_TEXT"},
            "elements": [
                {"startIndex": 1, "endIndex": 12, "textRun": {"content": "#last-edit:"}},
                {"startIndex": 12, "endIndex": 13, "textRun": {"content": " "}},
                {"startIndex": 13, "endIndex": 21, "textRun": {"content": "pending\n"}},
            ],
        },
    }
    hr, _ = _hr(21)
    found = find_header_last_edit_range(_doc_from_elements([p1, hr]))
    assert found is not None
    rng, value = found
    assert value == "pending"
    assert rng.start_index == 13
    assert rng.end_index == 20


def test_find_header_last_edit_range_fails_closed_on_body_prose_and_missing_hr() -> None:
    from nn_gdocs.doc_text_index import find_header_last_edit_range

    # Reproduction 1: no HR at all, header has no tag, paragraph 3 explains #last-edit in prose
    p1, idx = _para("Index: NN Home · Owner: alice · #edit\n", 1)
    p2, idx = _para("Related: NN Glossary\n", idx)
    p3, _ = _para("To mark freshness write #last-edit: pending in the header.\n", idx)
    assert find_header_last_edit_range(_doc_from_elements([{"endIndex": 1, "sectionBreak": {}}, p1, p2, p3])) is None

    # Reproduction 2: HR appears AFTER paragraph 3 prose mentioning #last-edit: pending
    p1, idx = _para("Index: NN Home · Owner: alice · #edit\n", 1)
    p2, idx = _para("Related: NN Glossary\n", idx)
    p3, idx = _para("To mark freshness write #last-edit: pending in the header.\n", idx)
    hr, _ = _hr(idx)
    assert find_header_last_edit_range(_doc_from_elements([{"endIndex": 1, "sectionBreak": {}}, p1, p2, p3, hr])) is None

    # Heading before HR fails closed (returns None)
    p1, idx = _para("Title\n", 1, style="HEADING_1")
    p2, idx = _para("Owner: alice · #last-edit: 2026-12-04\n", idx)
    hr, _ = _hr(idx)
    assert find_header_last_edit_range(_doc_from_elements([{"endIndex": 1, "sectionBreak": {}}, p1, p2, hr])) is None

    # Table before HR fails closed (returns None)
    p1, idx = _para("Owner: alice · #last-edit: 2026-12-04\n", 1)
    tbl = {"startIndex": idx, "endIndex": idx + 5, "table": {"tableRows": []}}
    hr, _ = _hr(idx + 5)
    assert find_header_last_edit_range(_doc_from_elements([p1, tbl, hr])) is None

    # More than 5 non-empty paragraphs before HR fails closed
    elems: list[dict[str, Any]] = [{"endIndex": 1, "sectionBreak": {}}]
    cur = 1
    for i in range(5):
        p, cur = _para(f"Line {i}\n", cur)
        elems.append(p)
    p6, cur = _para("Owner: alice · #last-edit: 2026-12-04\n", cur)
    hr, _ = _hr(cur)
    elems.extend([p6, hr])
    assert find_header_last_edit_range(_doc_from_elements(elems)) is None

    # Literal placeholder YYYY-MM-DD in header before HR is ignored
    p_lit, idx = _para("Format · #last-edit: YYYY-MM-DD\n", 1)
    hr, _ = _hr(idx)
    assert find_header_last_edit_range(_doc_from_elements([p_lit, hr])) is None


def test_find_header_last_edit_range_skips_pending_suggestions() -> None:
    from nn_gdocs.doc_text_index import find_header_last_edit_range

    # Suggested insertion of #last-edit should be ignored
    p_ins = {
        "startIndex": 1,
        "endIndex": 25,
        "paragraph": {
            "elements": [
                {
                    "startIndex": 1,
                    "endIndex": 24,
                    "textRun": {"content": "#last-edit: 2026-12-04", "suggestedInsertionIds": ["suggest.1"]},
                },
                {"startIndex": 24, "endIndex": 25, "textRun": {"content": "\n"}},
            ]
        },
    }
    hr_ins, _ = _hr(25)
    assert find_header_last_edit_range(_doc_from_elements([p_ins, hr_ins])) is None

    # Suggested deletion in the middle of the date breaks contiguity and is skipped
    p_mid = {
        "startIndex": 1,
        "endIndex": 27,
        "paragraph": {
            "elements": [
                {"startIndex": 1, "endIndex": 18, "textRun": {"content": "#last-edit: 2026-"}},
                {
                    "startIndex": 18,
                    "endIndex": 20,
                    "textRun": {"content": "11", "suggestedDeletionIds": ["suggest.2"]},
                },
                {"startIndex": 20, "endIndex": 26, "textRun": {"content": "12-04\n"}},
            ]
        },
    }
    hr_mid, _ = _hr(27)
    assert find_header_last_edit_range(_doc_from_elements([p_mid, hr_mid])) is None

    # A pending deletion elsewhere on a ruleless header line still lets accepted header text match
    p_ruleless = {
        "startIndex": 1,
        "endIndex": 46,
        "paragraph": {
            "elements": [
                {"startIndex": 1, "endIndex": 12, "textRun": {"content": "Owner: old ", "suggestedDeletionIds": ["suggest.3"]}},
                {"startIndex": 12, "endIndex": 23, "textRun": {"content": "Owner: new ", "suggestedInsertionIds": ["suggest.3"]}},
                {"startIndex": 23, "endIndex": 46, "textRun": {"content": "· #last-edit: 2026-12-04\n"}},
            ]
        },
    }
    found = find_header_last_edit_range(_doc_from_elements([p_ruleless]))
    assert found is not None and found[1] == "2026-12-04"


def test_render_accepted_markdown_headings_lists_hr_tables_and_links() -> None:
    from nn_gdocs.doc_text_index import render_accepted_markdown

    doc = {
        "documentId": "DOC_EXP",
        "title": "Export Test",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Main"},
                "documentTab": {
                    "lists": {
                        "kix.ord": {"listProperties": {"nestingLevels": [{"glyphType": "DECIMAL"}]}},
                        "kix.bul": {"listProperties": {"nestingLevels": [{"glyphSymbol": "•"}, {"glyphSymbol": "◦"}]}},
                    },
                    "body": {
                        "content": [
                            {
                                "paragraph": {
                                    "paragraphStyle": {"namedStyleType": "NORMAL_TEXT"},
                                    "elements": [
                                        {"textRun": {"content": "Owner: "}},
                                        {"textRun": {"content": "documentation-expert"}},
                                        {"textRun": {"content": " · "}},
                                        # Split link across two consecutive runs sharing one URL -> merged into one link
                                        {"textRun": {"content": "NN ", "textStyle": {"link": {"url": "https://example.com/home"}}}},
                                        {"textRun": {"content": "Home\n", "textStyle": {"link": {"url": "https://example.com/home"}}}},
                                    ],
                                }
                            },
                            {"paragraph": {"elements": [{"horizontalRule": {}}, {"textRun": {"content": "\n"}}]}},
                            {
                                "paragraph": {
                                    "paragraphStyle": {"namedStyleType": "HEADING_2"},
                                    "bullet": {"listId": "kix.bul", "nestingLevel": 0},
                                    "elements": [{"textRun": {"content": "1. Steps\n"}}],
                                }
                            },
                            {
                                "paragraph": {
                                    "bullet": {"listId": "kix.ord", "nestingLevel": 0},
                                    "elements": [{"textRun": {"content": "First step\n"}}],
                                }
                            },
                            {
                                "paragraph": {
                                    "bullet": {"listId": "kix.ord", "nestingLevel": 0},
                                    "elements": [{"textRun": {"content": "Second step\n"}}],
                                }
                            },
                            # Empty bullet should be skipped (no stray "-")
                            {
                                "paragraph": {
                                    "bullet": {"listId": "kix.bul", "nestingLevel": 0},
                                    "elements": [{"textRun": {"content": "\n"}}],
                                }
                            },
                            {
                                "paragraph": {
                                    "bullet": {"listId": "kix.bul", "nestingLevel": 0},
                                    "elements": [{"textRun": {"content": "Outer bullet\n"}}],
                                }
                            },
                            {
                                "paragraph": {
                                    "bullet": {"listId": "kix.bul", "nestingLevel": 1},
                                    "elements": [{"textRun": {"content": "Nested bullet\n"}}],
                                }
                            },
                            {
                                "table": {
                                    "tableRows": [
                                        {
                                            "tableCells": [
                                                {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Col A\n"}}]}}]},
                                                {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Col B\n"}}]}}]},
                                            ]
                                        },
                                        {
                                            "tableCells": [
                                                {"content": [{"paragraph": {"elements": [{"textRun": {"content": "a|b\n"}}]}}]},
                                                {
                                                    "content": [
                                                        {
                                                            "paragraph": {
                                                                "elements": [
                                                                    {"textRun": {"content": "See "}},
                                                                    {"textRun": {"content": "Doc", "textStyle": {"link": {"url": "https://example.com/doc"}}}},
                                                                    {"textRun": {"content": "\n"}},
                                                                ]
                                                            }
                                                        }
                                                    ]
                                                },
                                            ]
                                        },
                                    ]
                                }
                            },
                        ]
                    },
                },
            }
        ],
    }

    md = render_accepted_markdown(doc).markdown
    assert md == (
        "Owner: documentation-expert · [NN Home](https://example.com/home)\n"
        "\n"
        "---\n"
        "\n"
        "## 1. Steps\n"
        "\n"
        "1. First step\n"
        "2. Second step\n"
        "- Outer bullet\n"
        "  - Nested bullet\n"
        "\n"
        "| Col A | Col B |\n"
        "| --- | --- |\n"
        "| a\\|b | See [Doc](https://example.com/doc) |\n"
    )


def test_render_accepted_markdown_escaping_styles_soft_breaks_and_chips() -> None:
    from nn_gdocs.doc_text_index import render_accepted_markdown

    doc = {
        "documentId": "DOC_RICH",
        "title": "Rich Export",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Main"},
                "documentTab": {
                    "body": {
                        "content": [
                            # 1. Markdown escaping in plain text + line-start escaping
                            {
                                "paragraph": {
                                    "elements": [
                                        {"textRun": {"content": "Path src/nn/<system>/<node>/ and ~/NN, ~/NN-worktrees/ with *a* _b_ `c` [d] \\e|f\n"}},
                                    ]
                                }
                            },
                            {"paragraph": {"elements": [{"textRun": {"content": "# Not a heading\n"}}]}},
                            {"paragraph": {"elements": [{"textRun": {"content": "- Not a bullet\n"}}]}},
                            {"paragraph": {"elements": [{"textRun": {"content": "+ Not a plus bullet\n"}}]}},
                            {"paragraph": {"elements": [{"textRun": {"content": "1. Not a list\n"}}]}},
                            {"paragraph": {"elements": [{"textRun": {"content": "1) Not an ordered paren list\n"}}]}},
                            {"paragraph": {"elements": [{"textRun": {"content": "  # Leading space not heading\n"}}]}},
                            # 2. Bold, italic, bold+italic, monospace code (adjacent merge + outer whitespace)
                            {
                                "paragraph": {
                                    "elements": [
                                        {"textRun": {"content": "Use "}},
                                        {"textRun": {"content": "bold ", "textStyle": {"bold": True}}},
                                        {"textRun": {"content": "span ", "textStyle": {"bold": True}}},
                                        {"textRun": {"content": "and "}},
                                        {"textRun": {"content": " italic ", "textStyle": {"italic": True}}},
                                        {"textRun": {"content": "and "}},
                                        {"textRun": {"content": "both", "textStyle": {"bold": True, "italic": True}}},
                                        {"textRun": {"content": " plus "}},
                                        {"textRun": {"content": "src/nn/<node>", "textStyle": {"weightedFontFamily": {"fontFamily": "Roboto Mono"}}}},
                                        {"textRun": {"content": " and "}},
                                        {"textRun": {"content": "a `tick`", "textStyle": {"weightedFontFamily": {"fontFamily": "Courier New"}}}},
                                        {"textRun": {"content": "\n"}},
                                    ]
                                }
                            },
                            # 3. Smart chips, internal heading/bookmark links, and dropped footnotes/images
                            {
                                "paragraph": {
                                    "elements": [
                                        {"textRun": {"content": "Ask "}},
                                        {"person": {"personProperties": {"name": "Alice Smith", "email": "alice@example.com"}}},
                                        {"textRun": {"content": " or see "}},
                                        {"richLink": {"richLinkProperties": {"title": "NN Spec", "uri": "https://example.com/spec_(v2)"}}},
                                        {"textRun": {"content": " ("}},
                                        {"textRun": {"content": "Section 2", "textStyle": {"link": {"headingId": "h.abc"}}}},
                                        {"textRun": {"content": ", "}},
                                        {"textRun": {"content": "Bookmark", "textStyle": {"link": {"bookmarkId": "kix.bm1"}}}},
                                        {"textRun": {"content": ")."}},
                                        {"footnoteReference": {"footnoteId": "kix.fn1", "footnoteNumber": "1"}},
                                        {"inlineObjectElement": {"inlineObjectId": "kix.img1"}},
                                        {"inlineObjectElement": {"inlineObjectId": "kix.img2"}},
                                        {"textRun": {"content": "\n"}},
                                    ]
                                }
                            },
                            # 4. Soft line breaks (\x0b) inside paragraph + bold + line-start escaping
                            {
                                "paragraph": {
                                    "elements": [
                                        {"textRun": {"content": "First line\x0b# Second line\x0b1) Third line\x0b"}},
                                        {"textRun": {"content": "Bold A\x0bBold B\n", "textStyle": {"bold": True}}},
                                    ]
                                }
                            },
                        ]
                    }
                },
            },
            {
                "tabProperties": {"tabId": "t.1", "title": "Appendix"},
                "documentTab": {"body": {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Extra tab\n"}}]}}]}},
            },
        ],
    }

    res = render_accepted_markdown(doc)
    assert res.tab_id == "t.0"
    assert res.tab_count == 2
    assert res.skipped_tabs == [{"tab_id": "t.1", "title": "Appendix"}]
    assert res.dropped_elements == {"footnotes": 1, "images": 2}
    assert res.markdown == (
        "Path src/nn/\\<system\\>/\\<node\\>/ and \\~/NN, \\~/NN-worktrees/ with \\*a\\* \\_b\\_ \\`c\\` \\[d\\] \\\\e\\|f\n"
        "\n"
        "\\# Not a heading\n"
        "\n"
        "\\- Not a bullet\n"
        "\n"
        "\\+ Not a plus bullet\n"
        "\n"
        "1\\. Not a list\n"
        "\n"
        "1\\) Not an ordered paren list\n"
        "\n"
        "\\# Leading space not heading\n"
        "\n"
        "Use **bold span** and  *italic* and ***both*** plus `src/nn/<node>` and `` a `tick` ``\n"
        "\n"
        "Ask Alice Smith or see [NN Spec](https://example.com/spec_%28v2%29) (Section 2, Bookmark).\n"
        "\n"
        "First line  \n"
        "\\# Second line  \n"
        "1\\) Third line  \n"
        "**Bold A**  \n"
        "**Bold B**\n"
    )


def test_render_accepted_markdown_nested_list_indentation_counter_reset_and_rich_table_cells() -> None:
    from nn_gdocs.doc_text_index import render_accepted_markdown

    doc = {
        "documentId": "DOC_LISTS",
        "title": "Lists and Tables",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Main"},
                "documentTab": {
                    "lists": {
                        "kix.mix": {
                            "listProperties": {
                                "nestingLevels": [
                                    {"glyphType": "DECIMAL"},
                                    {"glyphSymbol": "•"},
                                    {"glyphType": "DECIMAL"},
                                ]
                            }
                        },
                        "kix.bul_ord": {
                            "listProperties": {
                                "nestingLevels": [
                                    {"glyphSymbol": "•"},
                                    {"glyphType": "DECIMAL"},
                                ]
                            }
                        },
                    },
                    "body": {
                        "content": [
                            # Child of ordered "1. " must indent by 3 spaces; grandchild by 5 spaces
                            {"paragraph": {"bullet": {"listId": "kix.mix", "nestingLevel": 0}, "elements": [{"textRun": {"content": "Step one\n"}}]}},
                            {"paragraph": {"bullet": {"listId": "kix.mix", "nestingLevel": 1}, "elements": [{"textRun": {"content": "Sub bullet\n"}}]}},
                            {"paragraph": {"bullet": {"listId": "kix.mix", "nestingLevel": 2}, "elements": [{"textRun": {"content": "Grandchild\n"}}]}},
                            # Bullet at level 0 resets deeper ordered counter at level 1
                            {"paragraph": {"bullet": {"listId": "kix.bul_ord", "nestingLevel": 0}, "elements": [{"textRun": {"content": "Group A\n"}}]}},
                            {"paragraph": {"bullet": {"listId": "kix.bul_ord", "nestingLevel": 1}, "elements": [{"textRun": {"content": "Item A1\n"}}]}},
                            {"paragraph": {"bullet": {"listId": "kix.bul_ord", "nestingLevel": 1}, "elements": [{"textRun": {"content": "Item A2\n"}}]}},
                            {"paragraph": {"bullet": {"listId": "kix.bul_ord", "nestingLevel": 0}, "elements": [{"textRun": {"content": "Group B\n"}}]}},
                            {"paragraph": {"bullet": {"listId": "kix.bul_ord", "nestingLevel": 1}, "elements": [{"textRun": {"content": "Item B1\n"}}]}},
                            # Table cell with multiple paragraphs, soft break, list markers, and code with pipe
                            {
                                "table": {
                                    "tableRows": [
                                        {
                                            "tableCells": [
                                                {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Topic\n"}}]}}]},
                                                {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Details\n"}}]}}]},
                                            ]
                                        },
                                        {
                                            "tableCells": [
                                                {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Line1\x0bLine2\n"}}]}}]},
                                                {
                                                    "content": [
                                                        {
                                                            "paragraph": {
                                                                "elements": [
                                                                    {"textRun": {"content": "Intro "}},
                                                                    {
                                                                        "textRun": {
                                                                            "content": "a|b",
                                                                            "textStyle": {"weightedFontFamily": {"fontFamily": "Roboto Mono"}},
                                                                        }
                                                                    },
                                                                    {"textRun": {"content": "\n"}},
                                                                ]
                                                            }
                                                        },
                                                        {
                                                            "paragraph": {
                                                                "bullet": {"listId": "kix.bul_ord", "nestingLevel": 0},
                                                                "elements": [{"textRun": {"content": "Bullet one\n"}}],
                                                            }
                                                        },
                                                        {
                                                            "paragraph": {
                                                                "bullet": {"listId": "kix.bul_ord", "nestingLevel": 1},
                                                                "elements": [{"textRun": {"content": "Num one\n"}}],
                                                            }
                                                        },
                                                    ]
                                                },
                                            ]
                                        },
                                    ]
                                }
                            },
                        ]
                    },
                },
            }
        ],
    }

    md = render_accepted_markdown(doc).markdown
    assert md == (
        "1. Step one\n"
        "   - Sub bullet\n"
        "     1. Grandchild\n"
        "- Group A\n"
        "  1. Item A1\n"
        "  2. Item A2\n"
        "- Group B\n"
        "  1. Item B1\n"
        "\n"
        "| Topic | Details |\n"
        "| --- | --- |\n"
        "| Line1<br>Line2 | Intro `a\\|b`<br>- Bullet one<br>1. Num one |\n"
    )


def test_render_accepted_markdown_entities_intraword_punct_and_scoped_suggestion_ids() -> None:
    from nn_gdocs.doc_text_index import collect_tab_suggestion_ids, render_accepted_markdown

    doc = {
        "documentId": "DOC_D",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Main"},
                "documentTab": {
                    "body": {
                        "content": [
                            {
                                "paragraph": {
                                    "elements": [
                                        {"textRun": {"content": "Literal &lt; &#60; &#x3C; and A & B\n"}},
                                    ]
                                }
                            },
                            {
                                "paragraph": {
                                    "elements": [
                                        {"textRun": {"content": "foo.", "textStyle": {"bold": True}}},
                                        {"textRun": {"content": "bar and "}},
                                        {"textRun": {"content": "foo"}},
                                        {"textRun": {"content": ".bar", "textStyle": {"italic": True}}},
                                        {"textRun": {"content": " and "}},
                                        {"textRun": {"content": "ok.", "textStyle": {"bold": True}}},
                                        {"textRun": {"content": " normal\n"}},
                                    ]
                                }
                            },
                        ]
                    },
                    "lists": {
                        "kix.list1": {"suggestedInsertionId": "suggest.list_singular"},
                    },
                    "inlineObjects": {
                        "kix.img1": {"suggestedDeletionId": "suggest.img_singular"},
                    },
                    "footnotes": {
                        "kix.fn1": {
                            "content": [{"paragraph": {"elements": [{"textRun": {"content": "fn", "suggestedInsertionIds": ["suggest.in_footnote"]}}]}}]
                        },
                    },
                    "headers": {
                        "kix.hd1": {"content": [{"paragraph": {"elements": [{"textRun": {"content": "hd", "suggestedInsertionIds": ["suggest.in_header"]}}]}}]},
                    },
                    "footers": {
                        "kix.ft1": {"content": [{"paragraph": {"elements": [{"textRun": {"content": "ft", "suggestedInsertionIds": ["suggest.in_footer"]}}]}}]},
                    },
                },
            }
        ],
    }

    md = render_accepted_markdown(doc).markdown
    assert md == ("Literal \\&lt; \\&#60; \\&#x3C; and A & B\n\n<strong>foo.</strong>bar and foo<em>.bar</em> and **ok.** normal\n")
    assert collect_tab_suggestion_ids(doc) == ["suggest.img_singular", "suggest.list_singular"]


def test_render_accepted_markdown_merges_emphasis_around_code_and_avoids_double_bullets() -> None:
    from nn_gdocs.doc_text_index import render_accepted_markdown

    doc = {
        "documentId": "DOC_EMPH",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "Main"},
                "documentTab": {
                    "lists": {
                        "kix.bul": {"listProperties": {"nestingLevels": [{"glyphSymbol": "•"}]}},
                    },
                    "body": {
                        "content": [
                            # Italic wrapping inline code span -> single outer *...* (no split * or **))
                            {
                                "paragraph": {
                                    "elements": [
                                        {"textRun": {"content": "(this doc exports to ", "textStyle": {"italic": True}}},
                                        {
                                            "textRun": {
                                                "content": "docs/tags__glossary.md",
                                                "textStyle": {"italic": True, "weightedFontFamily": {"fontFamily": "Roboto Mono"}},
                                            }
                                        },
                                        {"textRun": {"content": ")\n", "textStyle": {"italic": True}}},
                                    ]
                                }
                            },
                            # Bold wrapping inline code span + trailing colon -> single outer **...** (no ****)
                            {
                                "paragraph": {
                                    "elements": [
                                        {"textRun": {"content": "Requires ", "textStyle": {"bold": True}}},
                                        {
                                            "textRun": {
                                                "content": "approval_mode",
                                                "textStyle": {"bold": True, "weightedFontFamily": {"fontFamily": "Roboto Mono"}},
                                            }
                                        },
                                        {"textRun": {"content": ":", "textStyle": {"bold": True}}},
                                        {"textRun": {"content": " set in config.\n"}},
                                    ]
                                }
                            },
                            # Unordered bullet whose text starts with literal "- " -> single bullet (no "- \- ")
                            {
                                "paragraph": {
                                    "bullet": {"listId": "kix.bul", "nestingLevel": 0},
                                    "elements": [{"textRun": {"content": "- Already dashed\n"}}],
                                }
                            },
                            # Unordered bullet starting with a CLI flag "-o" must NOT be stripped
                            {
                                "paragraph": {
                                    "bullet": {"listId": "kix.bul", "nestingLevel": 0},
                                    "elements": [{"textRun": {"content": "-o sets output\n"}}],
                                }
                            },
                            # Unordered bullet "- - two": strip ONE leading "- " BEFORE escaping so the remaining "- two" is escaped ("- \- two")
                            {
                                "paragraph": {
                                    "bullet": {"listId": "kix.bul", "nestingLevel": 0},
                                    "elements": [{"textRun": {"content": "- - two\n"}}],
                                }
                            },
                        ]
                    },
                },
            }
        ],
    }

    md = render_accepted_markdown(doc).markdown
    assert md == (
        "*(this doc exports to `docs/tags__glossary.md`)*\n\n**Requires `approval_mode`:** set in config.\n\n- Already dashed\n- -o sets output\n- \\- two\n"
    )


def test_find_header_last_edit_range_reads_a_ruleless_index_line_only() -> None:
    from nn_gdocs.doc_text_index import find_header_last_edit_range

    # An instructions doc: no rule, the Index: line carries #last-edit, the body explains the tags.
    p1, idx = _para("Index: NN Working Docs · Status: #placeholder · #edit · #last-edit: 2026-12-04\n", 1)
    p2, idx = _para("Role\n", idx, style="HEADING_2")
    p3, _ = _para("Stamp #last-edit: 2020-01-01 on every edit.\n", idx)
    found = find_header_last_edit_range(_doc_from_elements([{"endIndex": 1, "sectionBreak": {}}, p1, p2, p3]))
    assert found is not None and found[1] == "2026-12-04"

    # Prose first, no Index:/Owner: line: never stamped.
    p1, idx = _para("To mark freshness write #last-edit: pending in the header.\n", 1)
    p2, _ = _para("More prose.\n", idx)
    assert find_header_last_edit_range(_doc_from_elements([p1, p2])) is None

    # The first Index: line is the header even when a later Owner: line carries #last-edit.
    p1, idx = _para("Index: NN Home · #edit\n", 1)
    p2, _ = _para("Owner: alice · #last-edit: 2026-12-04\n", idx)
    assert find_header_last_edit_range(_doc_from_elements([p1, p2])) is None

    # A table before the line ends the search.
    tbl = {"startIndex": 1, "endIndex": 6, "table": {"tableRows": []}}
    p1, _ = _para("Owner: alice · #last-edit: 2026-12-04\n", 6)
    assert find_header_last_edit_range(_doc_from_elements([tbl, p1])) is None


def _list_doc(*paras: tuple[str, bool]) -> dict[str, Any]:
    """A one-tab doc whose paragraphs are (text with its newline, is a real bullet)."""
    content, idx = [], 1
    for text, bulleted in paras:
        n = utf16_len(text)
        p: dict[str, Any] = {"elements": [{"startIndex": idx, "endIndex": idx + n, "textRun": {"content": text}}]}
        if bulleted:
            p["bullet"] = {"listId": "kix.l1"}
        content.append({"startIndex": idx, "endIndex": idx + n, "paragraph": p})
        idx += n
    lists = {"kix.l1": {"listProperties": {"nestingLevels": [{"glyphSymbol": "●"}]}}}
    return {"documentId": "d", "revisionId": "r", "tabs": [{"tabProperties": {"tabId": "t.0"}, "documentTab": {"body": {"content": content}, "lists": lists}}]}


def test_split_list_markers_strips_only_top_level_markers_outside_fences() -> None:
    text = "- one\nplain\n-not\n- \n  - nested\n```\n- fenced\n```\n- two"
    stripped, lines = split_list_markers(text)
    assert stripped == "one\nplain\n-not\n- \n  - nested\n```\n- fenced\n```\ntwo"
    assert lines == frozenset({0, 8})


def test_read_shows_real_list_items_with_their_marker_and_no_doubled_dash() -> None:
    raw = _list_doc(("Intro\n", False), ("alpha\n", True), ("- beta\n", True), ("Tail\n", False))
    assert render_document_markdown(raw)["text"] == "Intro\n- alpha\n- beta\nTail"


def test_find_falls_back_to_a_real_list_item_only_where_one_starts() -> None:
    raw = _list_doc(("kung foo\n", False), ("foo\n", True))
    target = find_text_range(raw, "- foo")
    assert (target.start_index, target.end_index) == (10, 13)
    with pytest.raises(ValueError, match="occurrence 2"):
        find_text_range(raw, "- foo", occurrence=2)
    raw_no_list = _list_doc(("kung foo\n", False), ("foo\n", False))
    with pytest.raises(ValueError, match="not found"):
        find_text_range(raw_no_list, "- foo")


def test_find_needle_positions_prefers_a_literal_dash_and_checks_every_marked_line() -> None:
    starts = list(range(1, 30))
    assert find_needle_positions("x - foo\n", starts, "- foo", frozenset()) == [(2, 5)]
    # "a\nb": line 0 starts at doc index 1 (a bullet), line 1 at index 3 (not one).
    assert find_needle_positions("a\nb\n", starts, "- a\n- b", frozenset({1})) == []
    assert find_needle_positions("a\nb\n", starts, "- a\n- b", frozenset({1, 3})) == [(0, 3)]
    # An old literal "- foo" paragraph and a real list item "foo" both count, in document order.
    assert find_needle_positions("- foo\nfoo\n", starts, "- foo", frozenset({7})) == [(0, 5), (6, 3)]


def test_paragraph_at_reports_paragraph_start_and_bullet() -> None:
    raw = _list_doc(("Intro\n", False), ("alpha\n", True))
    assert paragraph_at(raw, 1) == ParagraphPlace(at_start=True, at_text_end=False, bulleted=False)
    assert paragraph_at(raw, 3) == ParagraphPlace(at_start=False, at_text_end=False, bulleted=False)
    assert paragraph_at(raw, 6) == ParagraphPlace(at_start=False, at_text_end=True, bulleted=False)
    assert paragraph_at(raw, 7) == ParagraphPlace(at_start=True, at_text_end=False, bulleted=True)
    assert paragraph_at(raw, 12) == ParagraphPlace(at_start=False, at_text_end=True, bulleted=True)
    assert paragraph_at(raw, 99) == ParagraphPlace()


def test_find_prefers_a_list_item_over_a_mid_line_dash_but_keeps_mid_line_finds() -> None:
    raw = _list_doc(("well - foo\n", False), ("foo\n", True))
    target = find_text_range(raw, "- foo")
    assert (target.start_index, target.end_index) == (12, 15)
    prose = _list_doc(("a - b\n", False))
    target = find_text_range(prose, "- b")
    assert (target.start_index, target.end_index) == (3, 6)


def test_read_shows_numbered_and_nested_items_as_plain_text() -> None:
    raw = _list_doc(("top\n", True), ("deep\n", True), ("one\n", True))
    content = raw["tabs"][0]["documentTab"]["body"]["content"]
    content[1]["paragraph"]["bullet"]["nestingLevel"] = 1
    content[2]["paragraph"]["bullet"] = {"listId": "kix.num"}
    raw["tabs"][0]["documentTab"]["lists"]["kix.num"] = {"listProperties": {"nestingLevels": [{"glyphType": "DECIMAL"}]}}
    assert render_document_markdown(raw)["text"] == "- top\ndeep\none"


def test_find_fallback_ignores_numbered_and_nested_items_that_read_shows_plain() -> None:
    raw = _list_doc(("foo\n", True), ("bar\n", True))
    content = raw["tabs"][0]["documentTab"]["body"]["content"]
    content[0]["paragraph"]["bullet"] = {"listId": "kix.num"}
    content[1]["paragraph"]["bullet"]["nestingLevel"] = 1
    raw["tabs"][0]["documentTab"]["lists"]["kix.num"] = {"listProperties": {"nestingLevels": [{"glyphType": "DECIMAL"}]}}
    for needle in ("- foo", "- bar"):
        with pytest.raises(ValueError, match="not found"):
            find_text_range(raw, needle)


def test_find_fallback_ignores_bulleted_table_cells_and_headings() -> None:
    raw = _list_doc(("Title\n", True), ("x\n", False))
    tab = raw["tabs"][0]["documentTab"]
    tab["body"]["content"][0]["paragraph"]["paragraphStyle"] = {"namedStyleType": "HEADING_1"}
    cell_para = {
        "startIndex": 10,
        "endIndex": 14,
        "paragraph": {"bullet": {"listId": "kix.l1"}, "elements": [{"startIndex": 10, "endIndex": 14, "textRun": {"content": "foo\n"}}]},
    }
    tab["body"]["content"].append(
        {"startIndex": 8, "endIndex": 16, "table": {"tableRows": [{"tableCells": [{"startIndex": 9, "endIndex": 15, "content": [cell_para]}]}]}}
    )
    with pytest.raises(ValueError, match="not found"):
        find_text_range(raw, "- Title")
    with pytest.raises(ValueError, match="not found"):
        find_text_range(raw, "- foo")
    assert (find_text_range(raw, "foo").start_index, find_text_range(raw, "Title").start_index) == (10, 1)
