"""Zero-token polling watcher for shared Google Docs scratchpads (#8).

Supports two harness wake styles:
- ``--once``: emit the first batch of new entries and exit 0 (Antigravity exit wakeup).
- default (streaming): flush one line per new entry and keep watching (Claude Code Monitor).

Uses a fresh ``GoogleDocsClient`` per poll so expired 1-hour OAuth access tokens
refresh automatically, and fails loudly (nonzero exit) after ``max_errors``
consecutive read errors so a dead watcher never looks like a quiet document.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TextIO

import httpx

from nn_gdocs.client import GoogleDocsClient

_WATCH_READ_ERRORS = (RuntimeError, FileNotFoundError, ValueError, TypeError, OSError, httpx.HTTPError)

# Matches dated scratchpad headers such as:
#   [2026-12-04 21:10 PST — claude] ...
#   ### [2026-12-04 16:33 PST — agy]
#   [2026-12-04 21:10 - claude]
_ENTRY_HEADER_RE = re.compile(
    r"^(?:#{1,6}\s+)?\[(?P<timestamp>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}(?:\s+[A-Za-z0-9/_+-]+)?)\s*[—–-]\s*(?P<sender>[^\]]+?)\]",
    re.MULTILINE,
)


@dataclass(frozen=True)
class DatedEntry:
    """One dated message block parsed from a shared scratchpad Google Doc."""

    timestamp: str
    sender: str
    header: str
    body: str

    def fingerprint(self) -> tuple[str, str, str]:
        return (self.timestamp, self.sender.lower(), self.body)

    def to_dict(self, *, doc_id: str, revision_id: str | None) -> dict[str, Any]:
        return {
            "event": "new_entry",
            "document_id": doc_id,
            "revision_id": revision_id,
            "timestamp": self.timestamp,
            "sender": self.sender,
            "header": self.header,
            "text": self.body,
        }


def parse_dated_entries(text: str, *, sender: str | None = None) -> list[DatedEntry]:
    """Parse dated ``[YYYY-MM-DD HH:MM ... — <sender>]`` blocks from document text."""
    matches = list(_ENTRY_HEADER_RE.finditer(text))
    wanted = sender.strip().lower() if sender is not None else None
    entries: list[DatedEntry] = []

    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        entry_sender = match.group("sender").strip()
        if wanted is not None and entry_sender.lower() != wanted:
            continue
        body = text[start:end].strip()
        entries.append(
            DatedEntry(
                timestamp=match.group("timestamp").strip(),
                sender=entry_sender,
                header=match.group(0).strip(),
                body=body,
            )
        )
    return entries


def find_new_entries(
    baseline_entries: list[DatedEntry],
    current_entries: list[DatedEntry],
) -> list[DatedEntry]:
    """Return entries present in ``current_entries`` that were not in ``baseline_entries``.

    Matches by occurrence count of ``(timestamp, sender, body)`` fingerprints so
    an appended entry is detected cleanly even if an earlier section of the doc
    was edited or a timestamp repeats with new body text.
    """
    seen_counts: dict[tuple[str, str, str], int] = {}
    for entry in baseline_entries:
        fp = entry.fingerprint()
        seen_counts[fp] = seen_counts.get(fp, 0) + 1

    new_entries: list[DatedEntry] = []
    for entry in current_entries:
        fp = entry.fingerprint()
        if seen_counts.get(fp, 0) > 0:
            seen_counts[fp] -= 1
            continue
        new_entries.append(entry)
    return new_entries


def _read_once(
    client_factory: Callable[[], GoogleDocsClient],
    doc_id_or_url: str,
    *,
    tab_id: str | None = None,
) -> tuple[str, str | None, str]:
    with client_factory() as client:
        doc = client.read_doc(doc_id_or_url, tab_id=tab_id)
    return str(doc["document_id"]), doc.get("revision_id"), str(doc.get("text", ""))


def _emit_event(event: dict[str, Any], *, out: TextIO, plain: bool) -> None:
    if plain:
        out.write(f"{event.get('text', '')}\n")
    else:
        out.write(json.dumps(event, ensure_ascii=False) + "\n")
    out.flush()


def watch_doc(
    doc_id_or_url: str,
    *,
    account: str | None = None,
    sender: str | None = None,
    interval: float = 60.0,
    once: bool = False,
    max_errors: int = 5,
    max_polls: int | None = None,
    tab_id: str | None = None,
    plain: bool = False,
    client_factory: Callable[[], GoogleDocsClient] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """Poll a Google Doc and emit new entries without spending LLM tokens.

    Returns ``0`` on clean exit (``--once`` match or ``max_polls`` reached) and
    ``1`` when ``max_errors`` consecutive read errors occur (or baseline read fails).
    """
    if interval <= 0:
        raise ValueError("interval must be > 0.")
    if max_errors < 1:
        raise ValueError("max_errors must be >= 1.")
    if sender is not None and not sender.strip():
        raise ValueError("sender filter (--from) must not be empty.")

    stdout = out or sys.stdout
    stderr = err or sys.stderr
    factory = client_factory or (lambda: GoogleDocsClient(account=account))

    try:
        doc_id, base_rev, base_text = _read_once(factory, doc_id_or_url, tab_id=tab_id)
    except _WATCH_READ_ERRORS as exc:
        stderr.write(
            json.dumps(
                {
                    "event": "error",
                    "phase": "baseline",
                    "error": f"Failed initial read of {doc_id_or_url!r}: {exc}",
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        stderr.flush()
        return 1

    base_entries = parse_dated_entries(base_text, sender=sender) if sender else []
    consecutive_errors = 0
    polls = 0

    while max_polls is None or polls < max_polls:
        sleep_fn(interval)
        polls += 1
        try:
            doc_id, cur_rev, cur_text = _read_once(factory, doc_id_or_url, tab_id=tab_id)
            consecutive_errors = 0
        except _WATCH_READ_ERRORS as exc:
            consecutive_errors += 1
            if consecutive_errors >= max_errors:
                stderr.write(
                    json.dumps(
                        {
                            "event": "error",
                            "document_id": doc_id,
                            "consecutive_errors": consecutive_errors,
                            "error": (
                                f"Stopping watch after {consecutive_errors} consecutive read failures: {exc}"
                            ),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                stderr.flush()
                return 1
            continue

        if sender:
            cur_entries = parse_dated_entries(cur_text, sender=sender)
            new_entries = find_new_entries(base_entries, cur_entries)
            if new_entries:
                for entry in new_entries:
                    _emit_event(
                        entry.to_dict(doc_id=doc_id, revision_id=cur_rev),
                        out=stdout,
                        plain=plain,
                    )
                base_entries = cur_entries
                base_rev = cur_rev
                base_text = cur_text
                if once:
                    return 0
        else:
            if cur_rev != base_rev or cur_text != base_text:
                delta = cur_text[len(base_text) :].strip() if cur_text.startswith(base_text) else cur_text
                _emit_event(
                    {
                        "event": "doc_changed",
                        "document_id": doc_id,
                        "previous_revision_id": base_rev,
                        "revision_id": cur_rev,
                        "text": delta,
                    },
                    out=stdout,
                    plain=plain,
                )
                base_rev = cur_rev
                base_text = cur_text
                if once:
                    return 0

    return 0
