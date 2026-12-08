"""Unit tests for UTF-16 index mapping, contiguity, tab selection, and rendering."""

from __future__ import annotations

from typing import Any

import pytest

from nn_gdocs.doc_text_index import (
    body_end_index,
    find_text_range,
    render_document_markdown,
    select_tab,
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
                    "paragraph": {
                        "elements": [{"startIndex": 1, "endIndex": 7, "textRun": {"content": "intro\n"}}]
                    },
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
                                                "paragraph": {
                                                    "elements": [
                                                        {"startIndex": 9, "endIndex": 14, "textRun": {"content": "cell\n"}}
                                                    ]
                                                },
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
                    "paragraph": {
                        "elements": [{"startIndex": 16, "endIndex": 20, "textRun": {"content": "end\n"}}]
                    },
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
                                                                                            "textStyle": {
                                                                                                "link": {"url": "https://nested.example"}
                                                                                            },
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
                                "paragraph": {
                                    "elements": [
                                        {"startIndex": 1, "endIndex": 8, "textRun": {"content": "Budget\n"}}
                                    ]
                                },
                            }
                        ],
                    },
                },
                {
                    "startIndex": 10,
                    "endIndex": 18,
                    "paragraph": {
                        "elements": [
                            {"startIndex": 10, "endIndex": 17, "textRun": {"content": "Budget\n"}}
                        ]
                    },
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
                    "paragraph": {
                        "elements": [{"startIndex": 1, "endIndex": 7, "textRun": {"content": "Title\n"}}]
                    },
                },
                {
                    "startIndex": 7,
                    "endIndex": 20,
                    "tableOfContents": {
                        "content": [
                            {
                                "startIndex": 8,
                                "endIndex": 20,
                                "paragraph": {
                                    "elements": [
                                        {"startIndex": 8, "endIndex": 20, "textRun": {"content": "Architecture\n"}}
                                    ]
                                },
                            }
                        ]
                    },
                },
                {
                    "startIndex": 20,
                    "endIndex": 33,
                    "paragraph": {
                        "elements": [
                            {"startIndex": 20, "endIndex": 33, "textRun": {"content": "Architecture\n"}}
                        ]
                    },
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
                                                "paragraph": {
                                                    "elements": [
                                                        {"startIndex": 3, "endIndex": 10, "textRun": {"content": "Budget\n"}}
                                                    ]
                                                },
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
                                                "paragraph": {
                                                    "elements": [
                                                        {"startIndex": 14, "endIndex": 21, "textRun": {"content": "Budget\n"}}
                                                    ]
                                                },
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
                                        "paragraph": {
                                            "elements": [
                                                {"startIndex": 24, "endIndex": 39, "textRun": {"content": "Sales | Support\n"}}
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
                    "paragraph": {
                        "elements": [
                            {"startIndex": 15, "endIndex": 22, "textRun": {"content": "Target\n"}}
                        ]
                    },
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
                                                "paragraph": {
                                                    "elements": [
                                                        {"startIndex": 14, "endIndex": 18, "textRun": {"content": "foo\n"}}
                                                    ]
                                                },
                                            }
                                        ]
                                    },
                                    {
                                        "content": [
                                            {
                                                "startIndex": 18,
                                                "endIndex": 22,
                                                "paragraph": {
                                                    "elements": [
                                                        {"startIndex": 18, "endIndex": 22, "textRun": {"content": "bar\n"}}
                                                    ]
                                                },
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
                                                "paragraph": {
                                                    "elements": [
                                                        {"startIndex": 23, "endIndex": 29, "textRun": {"content": "ghost\n"}}
                                                    ]
                                                },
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


def test_find_header_last_edit_range_before_hr_ignores_body() -> None:
    from nn_gdocs.doc_text_index import find_header_last_edit_range

    p1, idx = _para("Index: NN Home · #last-edit: 2026-12-04 · #live\n", 1)
    hr = {
        "startIndex": idx,
        "endIndex": idx + 2,
        "paragraph": {
            "elements": [
                {"startIndex": idx, "endIndex": idx + 1, "horizontalRule": {}},
                {"startIndex": idx + 1, "endIndex": idx + 2, "textRun": {"content": "\n"}},
            ]
        },
    }
    p2, _ = _para("Body mentions #last-edit: 2020-01-01 as example\n", idx + 2)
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
    hr2 = {
        "startIndex": idx2,
        "endIndex": idx2 + 2,
        "paragraph": {
            "elements": [
                {"startIndex": idx2, "endIndex": idx2 + 1, "horizontalRule": {}},
                {"startIndex": idx2 + 1, "endIndex": idx2 + 2, "textRun": {"content": "\n"}},
            ]
        },
    }
    p_body, _ = _para("Body mentions #last-edit: 2026-12-04\n", idx2 + 2)
    assert find_header_last_edit_range(_doc_from_elements([p_no_tag, hr2, p_body])) is None


def test_find_header_last_edit_range_split_runs_and_pending() -> None:
    from nn_gdocs.doc_text_index import find_header_last_edit_range

    # Split across three runs: "#last-edit:" + " " + "pending\n"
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
    found = find_header_last_edit_range(_doc_from_elements([p1]))
    assert found is not None
    rng, value = found
    assert value == "pending"
    assert rng.start_index == 13
    assert rng.end_index == 20


def test_find_header_last_edit_range_without_hr_stops_at_heading_table_and_paragraph_limit() -> None:
    from nn_gdocs.doc_text_index import find_header_last_edit_range

    # Stops at HEADING_2 when no HR exists
    p1, idx = _para("Title\n", 1, style="HEADING_1")
    h2, idx = _para("Section\n", idx, style="HEADING_2")
    p2, _ = _para("Example #last-edit: 2026-12-04\n", idx)
    assert find_header_last_edit_range(_doc_from_elements([{"endIndex": 1, "sectionBreak": {}}, p1, h2, p2])) is None

    # Stops after 5 non-empty paragraphs when no HR/H2 exists
    elems: list[dict[str, Any]] = [{"endIndex": 1, "sectionBreak": {}}]
    cur = 1
    for i in range(5):
        p, cur = _para(f"Line {i}\n", cur)
        elems.append(p)
    p6, _ = _para("Later body #last-edit: 2026-12-04\n", cur)
    elems.append(p6)
    assert find_header_last_edit_range(_doc_from_elements(elems)) is None

    # Literal placeholder YYYY-MM-DD in header is ignored
    p_lit, _ = _para("Format: #last-edit: YYYY-MM-DD\n", 1)
    assert find_header_last_edit_range(_doc_from_elements([p_lit])) is None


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
    assert find_header_last_edit_range(_doc_from_elements([p_ins])) is None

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
    assert find_header_last_edit_range(_doc_from_elements([p_mid])) is None
