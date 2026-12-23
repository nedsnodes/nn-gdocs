import pytest

from nn_gdocs.doc_read_trim import MAX_ON_CHARS, extract_section, threads_awaiting_agent, trim_doc_read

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


PERSON = {"displayName": "Pat Person", "user": "users/1"}
AGENT = {"displayName": "Some Agent", "user": "users/2"}


def _post(author, content="", time="2026-12-22T00:00:00Z"):
    return {"author": author, "createTime": time, **({"content": content} if content else {})}


def _is_agent(author):
    return author == AGENT


def test_threads_awaiting_agent_lists_open_threads_a_person_wrote_in_last():
    result = {
        "comments": [
            {"commentId": "c.person", "status": "OPEN", "plainTextQuote": "the user&#39;s\nrule", "headPost": _post(PERSON, "Why?")},
            {"commentId": "c.answered", "status": "OPEN", "headPost": _post(PERSON, "Why?"), "replies": [_post(AGENT, "Done")]},
            {"commentId": "c.resolved", "status": "RESOLVED", "headPost": _post(PERSON, "Old")},
        ],
        "suggestion_threads": [
            {
                "suggestionId": "s.replied",
                "status": "OPEN",
                "summaryText": "Add: x",
                "headPost": _post(AGENT),
                "replies": [_post(AGENT, "Reason"), _post(PERSON, "Not this", "2026-12-22T01:00:00Z")],
            },
            {"suggestionId": "s.agent", "status": "OPEN", "headPost": _post(AGENT)},
            {"suggestionId": "s.person", "status": "OPEN", "summaryText": "Delete: y", "headPost": _post(PERSON)},
            {"suggestionId": "s.accepted", "status": "ACCEPTED", "headPost": _post(AGENT), "replies": [_post(PERSON, "ok")]},
        ],
    }
    waiting = threads_awaiting_agent(result, _is_agent)
    assert [w["id"] for w in waiting] == ["c.person", "s.replied", "s.person"]
    assert waiting[0]["on"] == "the user's rule"
    assert waiting[1] == {
        "kind": "suggestion",
        "id": "s.replied",
        "on": "Add: x",
        "last_message": "Not this",
        "author": "Pat Person",
        "time": "2026-12-22T01:00:00Z",
    }
    assert waiting[2]["last_message"] == ""


def test_threads_awaiting_agent_shortens_the_quote_but_never_the_message_and_allows_missing_keys():
    long = "z" * 5000
    comment = {"commentId": "c", "plainTextQuote": long, "headPost": _post(PERSON, long)}
    [waiting] = threads_awaiting_agent({"comments": [comment]}, _is_agent)
    assert len(waiting["on"]) == MAX_ON_CHARS + 3
    assert waiting["last_message"] == long
    assert threads_awaiting_agent({}, _is_agent) == []


def test_narrowed_reads_keep_the_whole_docs_waiting_threads_above_the_text():
    waiting = [{"kind": "suggestion", "id": "s.elsewhere"}]
    for narrow in ({}, {"section": "purpose"}, {"tail_chars": 5, "include_suggestions": True}):
        trimmed = trim_doc_read({**RESULT, "threads_awaiting_agent": waiting}, **narrow)
        assert trimmed["threads_awaiting_agent"] == waiting
        assert list(trimmed).index("threads_awaiting_agent") < list(trimmed).index("text")
