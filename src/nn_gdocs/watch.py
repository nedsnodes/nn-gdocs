"""Watch a shared coordination doc for new dated entries without spending model tokens.

Agents coordinate on a shared Google Doc by appending entries whose first line starts
with a dated header such as ``[2026-12-04 21:10 PST — claude]``. ``watch`` polls the
doc and prints the first line of each entry that appears after the watch started, so
an agent's harness can wake the agent only when there is something to read.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Callable
from typing import TextIO

import httpx

# A dated entry header: "[YYYY-MM-DD HH:MM <zone> — <sender>]". The zone is optional
# and the dash may be an em dash, an en dash or a plain hyphen.
_HEADER = re.compile(
    r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2})(?: [A-Za-z]{2,5})? [—–-] (?P<sender>[^\]\n]+?)\]"
)

# Read failures that can be transient (expired login being refreshed, network blips,
# Google API errors) and are therefore counted rather than raised on the first one.
READ_ERRORS = (RuntimeError, OSError, ValueError, httpx.HTTPError)


def entry_first_lines(text: str, sender: str | None = None) -> list[str]:
    """Return the first line of every dated entry in ``text``, in document order.

    When ``sender`` is given, keep only entries whose header names that sender.
    """
    lines: list[str] = []
    for line in text.splitlines():
        match = _HEADER.search(line)
        if match is None:
            continue
        if sender is not None and match.group("sender").strip() != sender:
            continue
        lines.append(line.strip())
    return lines


def new_entries(previous: list[str], current: list[str]) -> list[str]:
    """Return the entries in ``current`` that ``previous`` did not have.

    Entries are compared as a multiset of first lines, so editing or deleting an old
    entry never reports it as new, and two identical first lines count twice.
    """
    remaining = Counter(previous)
    fresh: list[str] = []
    for line in current:
        if remaining[line] > 0:
            remaining[line] -= 1
        else:
            fresh.append(line)
    return fresh


def watch(
    read_text: Callable[[], str],
    *,
    sender: str | None,
    interval: float,
    once: bool,
    max_errors: int,
    out: TextIO,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Poll ``read_text`` and print the first line of each new entry to ``out``.

    Returns 0 after the first new entry when ``once`` is set. Returns 1 with an error
    line on ``out`` if the first read fails, or once ``max_errors`` later reads in a
    row fail, so a dead watcher never looks like a quiet doc.
    """
    baseline: list[str] | None = None
    failures = 0
    while True:
        try:
            current = entry_first_lines(read_text(), sender)
        except READ_ERRORS as exc:
            if baseline is None:
                # The first read failing means a wrong doc ID, account or login,
                # not a blip: report it now instead of after max_errors polls.
                print(f"nn-gdocs watch: ERROR: first read failed: {exc}", file=out, flush=True)
                return 1
            failures += 1
            if failures >= max_errors:
                print(
                    f"nn-gdocs watch: ERROR: {failures} reads in a row failed; "
                    f"stopping. Last error: {exc}",
                    file=out,
                    flush=True,
                )
                return 1
        else:
            failures = 0
            if baseline is None:
                baseline = current
            else:
                fresh = new_entries(baseline, current)
                for line in fresh:
                    print(line, file=out, flush=True)
                baseline = current
                if fresh and once:
                    return 0
        sleep(interval)
