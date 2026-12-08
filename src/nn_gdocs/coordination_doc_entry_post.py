"""Append a properly formatted dated coordination entry to a shared Google Doc.

Plain code, no model. Builds the dated addressed header from the system clock,
the active ``nn-gdocs`` account handle (or an explicit sender override for named
agents sharing a Google Docs account), and the required ``--to`` recipients:

    [YYYY-MM-DD HH:MM TZ — SENDER → RECIPIENTS] <body>

This is the write-side companion to ``coordination_doc_entries_watch`` so agents
never type headers by hand or guess the time.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Protocol

from nn_gdocs.google_docs_client import WriteResult

_VALID_TZ_RE = re.compile(r"^[A-Za-z]{2,5}$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_FORBIDDEN_PARTICIPANT_RE = re.compile(r"[\[\],\x00-\x1f\x7f]|→|->")


class _AppendClient(Protocol):
    account: str

    def append_text(
        self,
        doc_id_or_url: str,
        *,
        text: str,
        write_mode: Any = "EDIT",
        tab_id: str | None = None,
    ) -> WriteResult: ...


def _validate_participant(raw: str, *, label: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError(f"{label} must not be empty.")
    if _FORBIDDEN_PARTICIPANT_RE.search(cleaned):
        raise ValueError(
            f"Invalid {label} {raw!r}: must not contain brackets, commas, arrows, or control characters."
        )
    return cleaned


def validate_sender(sender: str) -> str:
    """Validate and strip a coordination-entry sender handle."""
    return _validate_participant(sender, label="sender")


def normalize_recipients(recipients: str | Sequence[str]) -> tuple[str, ...]:
    """Parse comma-separated or repeated recipient handles into a deduplicated tuple."""
    raw_items: list[str]
    if isinstance(recipients, str):
        raw_items = [recipients]
    elif isinstance(recipients, Sequence):
        raw_items = list(recipients)
    else:
        raise TypeError("recipients must be a string or sequence of strings.")

    parsed: list[str] = []
    seen_lower: set[str] = set()
    for item in raw_items:
        if not isinstance(item, str):
            raise TypeError(f"Each recipient must be a string, got {type(item).__name__}.")
        for part in item.split(","):
            if not part.strip():
                continue
            handle = _validate_participant(part, label="recipient")
            key = handle.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                parsed.append(handle)

    if not parsed:
        raise ValueError("At least one recipient is required (--to).")
    return tuple(parsed)


def normalize_body(body: str) -> str:
    """Normalize line endings, strip stray control chars, and refuse empty bodies."""
    if not isinstance(body, str):
        raise TypeError(f"Entry body must be a string, got {type(body).__name__}.")
    normalized = body.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_CHARS_RE.sub("", normalized).strip()
    if not normalized:
        raise ValueError("Entry body must not be empty.")
    return normalized


def format_timestamp(now: datetime | None = None) -> str:
    """Format a wall-clock timestamp matching ``coordination_doc_entries_watch``."""
    dt = datetime.now().astimezone() if now is None else now
    if dt.tzinfo is None:
        dt = dt.astimezone()
    tz = (dt.tzname() or "").strip()
    if not _VALID_TZ_RE.match(tz):
        dt = dt.astimezone(UTC)
        tz = "UTC"
    return f"{dt:%Y-%m-%d %H:%M} {tz}"


def format_entry(
    *,
    sender: str,
    recipients: str | Sequence[str],
    body: str,
    now: datetime | None = None,
) -> tuple[str, str, str, tuple[str, ...], str]:
    """Build ``(header, timestamp, sender, recipients, full_entry_text)`` for a coordination post."""
    clean_sender = validate_sender(sender)
    clean_recipients = normalize_recipients(recipients)
    clean_body = normalize_body(body)
    timestamp = format_timestamp(now)
    header = f"[{timestamp} — {clean_sender} → {', '.join(clean_recipients)}]"
    entry_text = f"{header} {clean_body}"
    return header, timestamp, clean_sender, clean_recipients, entry_text


def post_entry(
    client: _AppendClient,
    doc_id_or_url: str,
    *,
    recipients: str | Sequence[str],
    body: str,
    sender: str | None = None,
    tab_id: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build a dated addressed entry and append it to ``doc_id_or_url``."""
    effective_sender = client.account if sender is None else sender
    header, timestamp, clean_sender, clean_recipients, entry_text = format_entry(
        sender=effective_sender,
        recipients=recipients,
        body=body,
        now=now,
    )
    res = client.append_text(
        doc_id_or_url,
        text=f"\n{entry_text}",
        write_mode="EDIT",
        tab_id=tab_id,
    )
    return {
        "header": header,
        "sender": clean_sender,
        "recipients": list(clean_recipients),
        "timestamp": timestamp,
        "document_id": res.document_id,
        "revision_id": res.revision_id,
        "url": res.url,
    }
