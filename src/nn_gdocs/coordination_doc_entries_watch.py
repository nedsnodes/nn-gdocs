"""Watch a shared coordination doc for new dated entries without spending model tokens.

Agents coordinate on a shared Google Doc by appending entries whose first line starts
with a dated header such as ``[2026-12-04 21:10 PST — claude]`` or an addressed header
such as ``[2026-12-08 09:37 PST — claude → agy]`` or ``[... — claude → agy, codex]``
(with ``→`` or ``->``). ``watch`` polls the doc and prints each new entry (its header
line and every following line up to the next dated header) that appears after the watch
started, so an agent's harness can wake the agent with the complete message.
"""

from __future__ import annotations

import re
import sys
import time
from collections import Counter
from collections.abc import Callable
from typing import TextIO

import httpx

# A dated entry header at the start of a line:
# "[YYYY-MM-DD [HH:MM] [<zone>] — <sender>]" or "[... — <sender> → <r1>, <r2>]" (→ or ->).
# The time (HH:MM) and timezone are optional and the dash may be an em dash, an en dash
# or a plain hyphen.
# read_doc renders some entries with a prefix, which is allowed: a Markdown "#" heading,
# a pending suggested insertion ("[+SUGGESTED_INS:"), or a link ("[[...](url)").
# Anchoring to the line start keeps a header quoted inside another entry
# ("Per [2026-12-04 17:41 PST — agy], ...") from counting as a new entry.
_HEADER = re.compile(
    r"^(?:#+\s*)?(?:\[\+SUGGESTED_INS:)?\[?(?P<header>\[\d{4}-\d{2}-\d{2}(?: \d{1,2}:\d{2})?(?: [A-Za-z]{2,5})? [—–-] "
    r"(?P<participants>[^\]\n]+?)\])"
)
_RECIPIENT_ARROW = re.compile(r"\s*(?:→|->)\s*")

# Read failures that can be transient (expired login being refreshed, network blips,
# Google API errors) and are therefore counted rather than raised on the first one.
READ_ERRORS = (RuntimeError, OSError, ValueError, TypeError, httpx.HTTPError)


def _parse_participants(raw: str) -> tuple[str, tuple[str, ...]]:
    """Split header participants into ``(sender, recipients)``.

    ``"claude"`` -> ``("claude", ())``
    ``"claude → agy, codex"`` -> ``("claude", ("agy", "codex"))``
    ``"claude -> agy"`` -> ``("claude", ("agy",))``
    """
    parts = _RECIPIENT_ARROW.split(raw.strip(), maxsplit=1)
    sender = parts[0].strip()
    if len(parts) == 1:
        return sender, ()
    recipients = tuple(name.strip() for name in parts[1].split(",") if name.strip())
    return sender, recipients


def dated_entries(
    text: str,
    sender: str | None = None,
    recipient: str | None = None,
) -> list[tuple[str, str]]:
    """Return ``(header, entry_text)`` for every dated entry in ``text``, in document order.

    Each entry runs from its dated header line through all following lines up to (but not
    including) the next dated header line, with trailing blank lines trimmed. Entries are
    segmented across all headers before filtering so an unrelated entry below never bleeds
    into a matched entry's body.

    - When ``sender`` is given, keep only entries whose header names that sender
      (matched case-insensitively, whether or not the header also lists recipients after
      ``→`` / ``->``).
    - When ``recipient`` is given, keep only entries whose header addresses that
      recipient after ``→`` / ``->`` (matched case-insensitively), and skip entries
      whose sender is the recipient itself so an agent never wakes on its own message.
      Headers without an arrow have no recipients and are excluded when ``recipient``
      is set.
    """
    blocks: list[tuple[str, str, tuple[str, ...], list[str]]] = []
    for line in text.splitlines():
        stripped = line.strip()
        match = _HEADER.match(stripped)
        if match is not None:
            entry_sender, entry_recipients = _parse_participants(match.group("participants"))
            blocks.append((match.group("header"), entry_sender, entry_recipients, [stripped]))
        elif blocks:
            blocks[-1][3].append(line.rstrip())

    target_sender = sender.strip().lower() if sender is not None else None
    target_recipient = recipient.strip().lower() if recipient is not None else None
    entries: list[tuple[str, str]] = []
    for header, entry_sender, entry_recipients, block_lines in blocks:
        if target_sender is not None and entry_sender.lower() != target_sender:
            continue
        if target_recipient is not None:
            if entry_sender.lower() == target_recipient:
                continue
            if target_recipient not in {r.lower() for r in entry_recipients}:
                continue
        while len(block_lines) > 1 and not block_lines[-1].strip():
            block_lines.pop()
        entries.append((header, "\n".join(block_lines)))
    return entries


def new_entries(
    previous: list[tuple[str, str]], current: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    """Return the entries in ``current`` whose header ``previous`` did not have.

    Entries are identified by their dated header only, compared as a multiset, so
    editing an old entry's text, or deleting it, never reports it as new, and two
    entries with the same header count twice. (If an entry is deleted and reposted
    with the same header between two polls so it is never absent on a poll, the
    repost looks like an in-place edit and is not reported.)
    """
    remaining = Counter(header for header, _ in previous)
    fresh: list[tuple[str, str]] = []
    for header, line in current:
        if remaining[header] > 0:
            remaining[header] -= 1
        else:
            fresh.append((header, line))
    return fresh


def _one_line(message: object) -> str:
    """Collapse whitespace so an error is exactly one output line for line-based harnesses."""
    return " ".join(str(message).split())


def watch(
    read_text: Callable[[], str],
    *,
    sender: str | None,
    recipient: str | None = None,
    interval: float,
    once: bool,
    max_errors: int,
    out: TextIO,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Poll ``read_text`` and print each new entry (header plus body lines) to ``out``.

    Holds each newly seen entry until its full text is identical on two consecutive polls
    so an entry still being written is never emitted half-finished. Separates multiple
    emitted entries with a blank line. Keeps a tombstone of each seen entry that disappears
    from a read (e.g. transient empty/truncated read or a pending suggestion touching the
    header) so if the same header returns with identical text it is restored silently, while
    a repost with different text is reported once settled. (If a delete and repost with the
    same header both land between two polls, the repost is not reported.) Returns 0 after
    emitting when ``once`` is set.
    Returns 1 with an error line on ``out`` if the first read fails, or once
    ``max_errors`` later reads in a row fail, so a dead watcher never looks like a quiet doc.
    """
    baseline: list[tuple[str, str]] | None = None
    tombstones: Counter[tuple[str, str]] = Counter()
    pending: list[tuple[str, str]] = []
    emitted_any = False
    failures = 0
    while True:
        try:
            current = dated_entries(read_text(), sender, recipient)
        except READ_ERRORS as exc:
            if baseline is None:
                # The first read failing means a wrong doc ID, account or login,
                # not a blip: report it now instead of after max_errors polls.
                print(
                    f"nn-gdocs watch: ERROR: first read failed: {_one_line(exc)}",
                    file=out,
                    flush=True,
                )
                return 1
            failures += 1
            if failures >= max_errors:
                print(
                    f"nn-gdocs watch: ERROR: {failures} reads in a row failed; "
                    f"stopping. Last error: {_one_line(exc)}",
                    file=out,
                    flush=True,
                )
                return 1
        else:
            failures = 0
            if baseline is None:
                baseline = current
            else:
                unemitted = new_entries(baseline, current)
                prev_pending = Counter(pending)
                ready: list[tuple[str, str]] = []
                next_pending: list[tuple[str, str]] = []
                for entry_pair in unemitted:
                    if tombstones[entry_pair] > 0:
                        # Same header returned with identical text after a transient
                        # disappearance or rejected suggestion: restore silently.
                        tombstones[entry_pair] -= 1
                        if tombstones[entry_pair] == 0:
                            del tombstones[entry_pair]
                    elif prev_pending[entry_pair] > 0:
                        prev_pending[entry_pair] -= 1
                        ready.append(entry_pair)
                    else:
                        next_pending.append(entry_pair)

                for _header, entry_text in ready:
                    if emitted_any:
                        print(file=out, flush=True)
                    print(entry_text, file=out, flush=True)
                    emitted_any = True
                # Rebuild baseline from current minus still-pending entries and
                # tombstone any previously seen entries whose headers dropped out.
                pending_remaining = Counter(next_pending)
                next_baseline: list[tuple[str, str]] = []
                for entry_pair in current:
                    if pending_remaining[entry_pair] > 0:
                        pending_remaining[entry_pair] -= 1
                    else:
                        next_baseline.append(entry_pair)
                dropped = new_entries(next_baseline, baseline)
                if dropped:
                    tombstones.update(dropped)
                baseline = next_baseline
                pending = next_pending
                if ready and once:
                    return 0
        sleep(interval)


if __name__ == "__main__":
    sys.stderr.write("nn-gdocs: Run the CLI instead: nn-gdocs watch --help\n")
    sys.exit(2)
