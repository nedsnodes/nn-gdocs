"""Trim a read_doc result to what the caller asked for, so MCP reads don't flood agent context.

A full read_doc result repeats a lot: every comment and suggestion thread,
resolved ones included, plus a links list whose URLs are already inline in the
text. Measured on NN Glossary, a 20 KB doc came back as a 151 KB result. An
agent pays for that on every later turn of its session, because the result
stays in context.

trim_doc_read keeps the text and always adds counts (open comments, open
suggestion threads, inline suggestion ranges), so a caller can see that there
is something to read and ask for it. It also keeps threads_awaiting_agent, the
open threads a person wrote in last, so no agent misses a person's reply. It can also narrow the text to one
section, an outline of the headings, or the last N characters.
"""

from __future__ import annotations

import html
import re
import sys
from collections.abc import Callable
from typing import Any

from nn_gdocs.nn_gdocs_errors import TargetNotFoundError

MAX_ON_CHARS = 200  # A comment can be anchored on a whole table; this is enough to find the place.

HEADING = re.compile(r"^(?P<marks>#{1,6})\s+(?P<title>.*\S)\s*$")


def threads_awaiting_agent(result: dict[str, Any], is_agent: Callable[[dict[str, Any]], bool]) -> list[dict[str, str]]:
    """List every open comment and suggestion thread whose last message is from a person, not an agent.

    A person's suggestion that nobody has answered counts too; its last_message is empty, because a
    suggestion's first post has no text. "on" is the commented text or the suggested change.
    """
    waiting: list[dict[str, str]] = []
    for kind, key, id_key, on_key in (
        ("comment", "comments", "commentId", "plainTextQuote"),
        ("suggestion", "suggestion_threads", "suggestionId", "summaryText"),
    ):
        for thread in result.get(key) or []:
            if not _is_open(thread):
                continue
            last = (thread.get("replies") or [thread.get("headPost") or {}])[-1]
            author = last.get("author") or {}
            if is_agent(author):
                continue
            on = " ".join(html.unescape(thread.get(on_key) or "").split())
            waiting.append(
                {
                    "kind": kind,
                    "id": thread.get(id_key) or "",
                    "on": on if len(on) <= MAX_ON_CHARS else on[:MAX_ON_CHARS] + "...",
                    "last_message": last.get("content") or "",
                    "author": author.get("displayName") or "",
                    "time": last.get("createTime") or "",
                }
            )
    return waiting


def trim_doc_read(
    result: dict[str, Any],
    *,
    include_comments: bool = False,
    include_suggestions: bool = False,
    include_links: bool = False,
    section: str | None = None,
    outline_only: bool = False,
    tail_chars: int | None = None,
) -> dict[str, Any]:
    """Return a copy of a read_doc result holding only what was asked for, plus counts.

    Comments and suggestion threads, when included, are the open ones only.
    threads_awaiting_agent always covers the whole doc, however the text is narrowed.
    section, outline_only and tail_chars are mutually exclusive; section matches
    the first heading whose title contains it (ignoring case) and returns that
    heading through the line before the next heading of the same or a higher
    level.
    """
    if section is not None and not section.strip():
        raise ValueError("section must be non-empty.")
    if sum(bool(x) for x in (section is not None, outline_only, tail_chars is not None)) > 1:
        raise ValueError("Use at most one of section, outline_only and tail_chars.")
    if tail_chars is not None and tail_chars <= 0:
        raise ValueError("tail_chars must be positive.")

    open_comments = [c for c in result.get("comments", []) if _is_open(c)]
    open_threads = [t for t in result.get("suggestion_threads", []) if _is_open(t)]
    inline = result.get("suggestions", [])
    trimmed: dict[str, Any] = {
        "output_state": str(result.get("output_state") or "ok"),
        **{key: result[key] for key in ("document_id", "title", "revision_id", "tab_id", "tabs", "url") if key in result},
    }
    trimmed["counts"] = {
        "open_comments": len(open_comments),
        "open_suggestion_threads": len(open_threads),
        "inline_suggestion_ranges": len(inline),
    }
    trimmed.update({key: result[key] for key in ("threads_awaiting_agent", "threads_awaiting_agent_warning") if key in result})

    text = result.get("text", "")
    if section is not None:
        trimmed["section"] = section
        trimmed["text"] = extract_section(text, section)
    elif outline_only:
        trimmed["outline"] = [line for line, is_heading in _lines_with_headings(text) if is_heading]
    elif tail_chars is not None:
        trimmed["text"] = text[-tail_chars:]
        trimmed["text_truncated_from"] = len(text) if len(text) > tail_chars else None
    else:
        trimmed["text"] = text

    if include_comments:
        trimmed["comments"] = [_without_html(c) for c in open_comments]
    if include_suggestions:
        if section is not None or tail_chars is not None:
            # A narrowed read returns only the suggestions shown in its text, and the threads for them.
            window = trimmed.get("text", "")
            # Rendering drops a run's trailing newline from inside the [+SUGGESTED_INS:...] marker, so match without it.
            inline = [s for s in inline if (s.get("text") or "").rstrip("\n") and s["text"].rstrip("\n") in window]
            ids = {i for s in inline for i in s.get("ids", [])}
            open_threads = [t for t in open_threads if t.get("suggestionId") in ids]
            trimmed["suggestions_note"] = "only the suggestions in the returned text; counts cover the whole doc"
        trimmed["suggestions"] = inline
        trimmed["suggestion_threads"] = [_without_html(t) for t in open_threads]
    if include_links:
        trimmed["links"] = result.get("links", [])
    return trimmed


def extract_section(text: str, section: str) -> str:
    """Return the first section whose heading contains `section`; raise ValueError naming the headings if none does."""
    marked = _lines_with_headings(text)
    lines = [line for line, _ in marked]
    wanted = section.strip().lower()
    for start, (line, is_heading) in enumerate(marked):
        heading = HEADING.match(line) if is_heading else None
        if heading and wanted in heading.group("title").lower():
            level = len(heading.group("marks"))
            end = len(lines)
            for later in range(start + 1, len(lines)):
                later_line, later_is_heading = marked[later]
                if later_is_heading and len(HEADING.match(later_line).group("marks")) <= level:
                    end = later
                    break
            return "\n".join(lines[start:end]).strip()
    titles = [HEADING.match(line).group("title") for line, is_heading in marked if is_heading]
    raise TargetNotFoundError(f"No heading contains {section!r}. Headings: {titles}")


def _lines_with_headings(text: str) -> list[tuple[str, bool]]:
    """Pair each line with whether it is a heading; a "# comment" inside a ``` or ~~~ fence is not."""
    marked: list[tuple[str, bool]] = []
    fence: str | None = None
    for line in text.splitlines():
        stripped = line.lstrip()
        if fence is None and stripped[:3] in ("```", "~~~"):
            fence = stripped[:3]
        elif fence is not None and stripped.startswith(fence):
            fence = None
            marked.append((line, False))
            continue
        marked.append((line, fence is None and bool(HEADING.match(line))))
    return marked


def _without_html(thread: dict[str, Any]) -> dict[str, Any]:
    """Drop the *Html copies of each post's text; the plain text is kept and the HTML only repeats it with styling."""

    def strip(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if not k.endswith("Html")}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node

    return strip(thread)


def _is_open(thread: dict[str, Any]) -> bool:
    # Docs API comments and suggestion threads carry status OPEN or RESOLVED.
    return thread.get("status", "OPEN") == "OPEN"


if __name__ == "__main__":
    sys.stderr.write("nn-gdocs: Run the CLI instead: nn-gdocs --help\n")
    sys.exit(2)
