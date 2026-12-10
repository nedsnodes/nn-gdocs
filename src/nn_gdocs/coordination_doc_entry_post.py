"""Append a properly formatted dated coordination entry to a shared Google Doc.

Plain code, no model. Builds the dated addressed header from the system clock,
the active ``nn-gdocs`` account handle (or an explicit ``--from`` / ``sender``
override for named agents sharing one Docs account), and the required ``--to``
recipients:

    [YYYY-MM-DD HH:MM TZ — SENDER → RECIPIENTS] <body>

This is the write-side companion to ``coordination_doc_entries_watch`` so agents
never type headers by hand or guess the time. Refuses any body containing a line
that looks like a dated entry header (so quoted or injected headers can never
split an entry or spoof another sender).
"""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Protocol

from nn_gdocs.agent_oauth_tokens import _validate_account_name
from nn_gdocs.coordination_doc_entries_watch import _HEADER
from nn_gdocs.google_docs_client import WriteResult, doc_url, extract_doc_id

_VALID_TZ_RE = re.compile(r"^[A-Za-z]{2,5}$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Every addressed agent wakes, and a parked agent's wake is a whole new session, so an entry for more agents than this
# must say that each of them has work in it (all_must_act / --all-must-act).
MAX_RECIPIENTS_WITHOUT_ALL_MUST_ACT = 3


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


def _validate_handle(raw: str, *, label: str) -> str:
    try:
        return _validate_account_name(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid {label} handle {raw!r}: {exc}") from exc


def validate_sender(sender: str) -> str:
    """Validate and strip a coordination-entry sender handle."""
    return _validate_handle(sender, label="sender")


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
    seen: set[str] = set()
    for item in raw_items:
        if not isinstance(item, str):
            raise TypeError(f"Each recipient must be a string, got {type(item).__name__}.")
        for part in item.split(","):
            if not part.strip():
                continue
            handle = _validate_handle(part, label="recipient")
            if handle not in seen:
                seen.add(handle)
                parsed.append(handle)

    if not parsed:
        raise ValueError("At least one recipient is required (--to).")
    return tuple(parsed)


def check_recipient_count(recipients: Sequence[str], *, all_must_act: bool) -> None:
    """Refuse more than MAX_RECIPIENTS_WITHOUT_ALL_MUST_ACT recipients unless all_must_act is set."""
    if len(recipients) > MAX_RECIPIENTS_WITHOUT_ALL_MUST_ACT and not all_must_act:
        raise ValueError(
            f"{len(recipients)} recipients, and each one wakes. Address only the agents who must act on this entry "
            "(information for everyone goes to nn-leader, or to nobody), or pass --all-must-act (MCP all_must_act=true) "
            f"if all {len(recipients)} have work in it."
        )


def normalize_entry_body(body: str) -> str:
    """Normalize line endings, strip stray control chars, and refuse empty or header-like bodies."""
    if not isinstance(body, str):
        raise TypeError(f"Entry body must be a string, got {type(body).__name__}.")
    normalized = body.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_CHARS_RE.sub("", normalized).strip()
    if not normalized:
        raise ValueError("Entry body must not be empty.")
    for lineno, line in enumerate(normalized.splitlines(), start=1):
        if _HEADER.match(line.strip()) is not None:
            raise ValueError(
                f"Entry body line {lineno} starts with a dated entry header; "
                "quote headers mid-line (e.g. 'Per [2026-...] ...') so watch never splits the entry."
            )
    return normalized


def format_entry_timestamp(now: datetime | None = None) -> str:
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
    all_must_act: bool = False,
) -> tuple[str, str, str, tuple[str, ...], str]:
    """Build ``(header, timestamp, sender, recipients, full_entry_text)`` for a coordination post."""
    clean_sender = validate_sender(sender)
    clean_recipients = normalize_recipients(recipients)
    check_recipient_count(clean_recipients, all_must_act=all_must_act)
    clean_body = normalize_entry_body(body)
    timestamp = format_entry_timestamp(now)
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
    dry_run: bool = False,
    now: datetime | None = None,
    all_must_act: bool = False,
) -> dict[str, Any]:
    """Build a dated addressed entry and append it to ``doc_id_or_url`` (or preview if ``dry_run``)."""
    effective_sender = client.account if sender is None else sender
    header, timestamp, clean_sender, clean_recipients, entry_text = format_entry(
        sender=effective_sender,
        recipients=recipients,
        body=body,
        now=now,
        all_must_act=all_must_act,
    )
    if dry_run:
        doc_id = extract_doc_id(doc_id_or_url)
        return {
            "output_state": "ok",
            "dry_run": True,
            "changed": True,
            "header": header,
            "account": client.account,
            "sender": clean_sender,
            "recipients": list(clean_recipients),
            "timestamp": timestamp,
            "document_id": doc_id,
            "revision_id": None,
            "url": doc_url(doc_id),
        }
    res = client.append_text(
        doc_id_or_url,
        text=f"\n{entry_text}",
        write_mode="EDIT",
        tab_id=tab_id,
    )
    return {
        "output_state": "ok",
        "dry_run": False,
        "changed": True,
        "header": header,
        "account": client.account,
        "sender": clean_sender,
        "recipients": list(clean_recipients),
        "timestamp": timestamp,
        "document_id": res.document_id,
        "revision_id": res.revision_id,
        "url": res.url,
    }


if __name__ == "__main__":
    sys.stderr.write("nn-gdocs: Run the CLI instead: nn-gdocs entry-post --help\n")
    sys.exit(2)
