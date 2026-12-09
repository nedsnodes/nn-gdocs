import pytest

from nn_gdocs.doc_read_trim import extract_section, trim_doc_read

TEXT = """Index: header line
## 1. Purpose
Why this exists.
### 1.1 Detail
A detail.
## 2. Format
How to write it.
## Gotchas
Trap one."""

RESULT = {
    "document_id": "doc1",
    "title": "NN Example",
    "revision_id": "rev",
    "tab_id": "t.0",
    "tabs": [{"tab_id": "t.0", "title": "Tab 1"}],
    "url": "https://docs.google.com/document/d/doc1/edit",
    "text": TEXT,
    "links": [{"text": "NN Home", "url": "https://example.com/home"}],
    "suggestions": [{"type": "insertion", "ids": ["suggest.a"], "text": "x", "start": 3}],
    "suggestion_threads": [{"suggestionId": "suggest.a", "status": "OPEN"}, {"suggestionId": "suggest.b", "status": "RESOLVED"}],
    "comments": [{"commentId": "c1", "status": "OPEN"}, {"commentId": "c2", "status": "RESOLVED"}, {"commentId": "c3"}],
}


def test_default_keeps_text_and_counts_and_drops_the_rest():
    trimmed = trim_doc_read(RESULT)
    assert trimmed["text"] == TEXT
    assert trimmed["counts"] == {"open_comments": 2, "open_suggestion_threads": 1, "inline_suggestion_ranges": 1}
    for dropped in ("comments", "suggestions", "suggestion_threads", "links"):
        assert dropped not in trimmed
    assert trimmed["url"] == RESULT["url"]


def test_included_comments_and_threads_are_open_ones_only():
    trimmed = trim_doc_read(RESULT, include_comments=True, include_suggestions=True, include_links=True)
    assert [c["commentId"] for c in trimmed["comments"]] == ["c1", "c3"]
    assert [t["suggestionId"] for t in trimmed["suggestion_threads"]] == ["suggest.a"]
    assert trimmed["suggestions"] == RESULT["suggestions"]
    assert trimmed["links"] == RESULT["links"]


def test_section_runs_to_the_next_heading_of_the_same_or_higher_level():
    assert trim_doc_read(RESULT, section="purpose")["text"] == "## 1. Purpose\nWhy this exists.\n### 1.1 Detail\nA detail."
    assert extract_section(TEXT, "Detail") == "### 1.1 Detail\nA detail."
    assert extract_section(TEXT, "gotchas") == "## Gotchas\nTrap one."


def test_unknown_section_names_the_headings():
    with pytest.raises(ValueError, match="No heading contains 'nope'.*Purpose"):
        trim_doc_read(RESULT, section="nope")


def test_outline_lists_headings_without_text():
    trimmed = trim_doc_read(RESULT, outline_only=True)
    assert trimmed["outline"] == ["## 1. Purpose", "### 1.1 Detail", "## 2. Format", "## Gotchas"]
    assert "text" not in trimmed


def test_tail_returns_the_end_and_says_how_long_the_text_was():
    trimmed = trim_doc_read(RESULT, tail_chars=9)
    assert trimmed["text"] == "Trap one."
    assert trimmed["text_truncated_from"] == len(TEXT)
    assert trim_doc_read(RESULT, tail_chars=10_000)["text_truncated_from"] is None


@pytest.mark.parametrize("kwargs", [{"section": "x", "outline_only": True}, {"outline_only": True, "tail_chars": 5}, {"tail_chars": 0}])
def test_conflicting_or_bad_narrowing_is_rejected(kwargs):
    with pytest.raises(ValueError):
        trim_doc_read(RESULT, **kwargs)


@pytest.mark.parametrize("kwargs", [{"section": ""}, {"section": "  "}, {"section": "", "outline_only": True}])
def test_empty_section_is_rejected(kwargs):
    with pytest.raises(ValueError):
        trim_doc_read(RESULT, **kwargs)


FENCED = """## 1. Commands
Run these:
```
# install
uv sync
```
Still in section 1.
## 2. Next
Done."""


def test_hash_lines_inside_code_fences_are_not_headings():
    assert extract_section(FENCED, "commands") == "## 1. Commands\nRun these:\n```\n# install\nuv sync\n```\nStill in section 1."
    trimmed = trim_doc_read(dict(RESULT, text=FENCED), outline_only=True)
    assert trimmed["outline"] == ["## 1. Commands", "## 2. Next"]


def test_a_narrowed_read_returns_only_the_suggestions_in_its_text_without_html():
    result = {
        **RESULT,
        "text": "## 1. Old\nfirst [+SUGGESTED_INS:early] line\n## 2. New\nlast [+SUGGESTED_INS:late] line",
        "suggestions": [
            {"type": "insertion", "ids": ["s.early"], "text": "early", "start": 3},
            {"type": "insertion", "ids": ["s.late"], "text": "late", "start": 30},
        ],
        "suggestion_threads": [
            {"suggestionId": "s.early", "status": "OPEN", "summaryText": "Add early", "summaryHtml": "<b>Add early</b>"},
            {"suggestionId": "s.late", "status": "OPEN", "summaryText": "Add late", "summaryHtml": "<b>Add late</b>"},
        ],
    }
    out = trim_doc_read(result, include_suggestions=True, tail_chars=20)
    assert [s["ids"] for s in out["suggestions"]] == [["s.late"]]
    assert out["suggestion_threads"] == [{"suggestionId": "s.late", "status": "OPEN", "summaryText": "Add late"}]
    assert out["counts"]["open_suggestion_threads"] == 2
    full = trim_doc_read(result, include_suggestions=True)
    assert len(full["suggestions"]) == 2 and "suggestions_note" not in full
