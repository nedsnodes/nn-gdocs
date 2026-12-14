"""Move old dated entries from a coordination doc to archive docs, so the live doc stays small.

Plain code, no model. Only whole entries move, oldest first, and the move stops at the first
entry that must stay: the doc's newest entry, one younger than ``min_age``, one the caller
holds (``hold_headers``), one with a pending suggestion, or one that anchors an open comment.

Each pass reads the live doc once, copies a batch of entries to the newest archive doc as
plain text, reads the archive back to check the copy, and only then deletes the batch from
the live doc in one request pinned to the revision it read. A stop at any point leaves every
entry in at least one place, and the next run finds entries already copied at the archive's
end and deletes them without copying them again.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from typing import Any, Protocol

import httpx

from nn_gdocs.coordination_doc_entries_watch import _HEADER, dated_entries
from nn_gdocs.doc_text_index import _render_structural_content, body_end_index, collect_tab_suggestion_ids, render_document_markdown, select_tab
from nn_gdocs.google_docs_client import GOOGLE_DOC_MIME_TYPE, WriteResult, doc_url, extract_doc_id
from nn_gdocs.nn_gdocs_errors import EntriesArchiveError, RevisionConflictError

DEFAULT_MIN_AGE_HOURS = 24.0
# Docs slows down on large docs, so a full archive is followed by a new one.
DEFAULT_ARCHIVE_MAX_CHARS = 500_000
INSERT_MAX_CHARS = 200_000
REVISION_CONFLICT_ATTEMPTS = 3

_HEADER_TIME = re.compile(r"^\[(?P<date>\d{4}-\d{2}-\d{2})(?: (?P<time>\d{1,2}:\d{2}))?(?: (?P<zone>[A-Za-z]{2,5}))?")
_ZONE_HOURS = {"UTC": 0, "GMT": 0, "PST": -8, "PDT": -7}
# An unknown zone is read as the one furthest behind UTC, so an entry is never taken for older than it is.
_UNKNOWN_ZONE_HOURS = -12


class _ArchiveClient(Protocol):
    def get_raw_doc(self, doc_id_or_url: str, *, include_comments: bool = True) -> dict[str, Any]: ...

    def list_folder(self, folder_id_or_url: str) -> list[dict[str, Any]]: ...

    def create_doc(self, title: str, *, folder_id_or_url: str | None = None) -> dict[str, Any]: ...

    def batch_update(self, doc_id_or_url: str, payload: dict[str, Any], *, map_revision_conflict: bool = False) -> WriteResult: ...


@dataclass(frozen=True)
class DocEntry:
    """One dated entry and the Docs index range it fills in the live doc."""

    header: str
    text: str
    start_index: int
    end_index: int
    has_suggestion: bool
    has_open_comment: bool


@dataclass
class _Archive:
    document_id: str
    title: str
    created: bool
    copied: int = 0


def header_time(header: str) -> datetime:
    """The header's time in UTC; a missing time or an unknown zone gives the latest moment it could mean."""
    match = _HEADER_TIME.match(header)
    if match is None:
        raise ValueError(f"Not a dated entry header: {header!r}")
    zone = timezone(timedelta(hours=_ZONE_HOURS.get((match["zone"] or "").upper(), _UNKNOWN_ZONE_HOURS)))
    moment = datetime.strptime(f"{match['date']} {match['time'] or '23:59'}", "%Y-%m-%d %H:%M")
    return moment.replace(tzinfo=zone).astimezone(UTC)


def split_doc_entries(raw: dict[str, Any]) -> list[DocEntry]:
    """Every dated entry in the doc's first tab with its index range, split exactly as ``watch`` splits the text."""
    doc_tab, _ = select_tab(raw)
    content = doc_tab.get("body", {}).get("content", [])
    lists_map = doc_tab.get("lists") or {}
    starts: list[int] = []
    for position, element in enumerate(content):
        first_line = next(iter("\n".join(_render_structural_content([element], [], [], lists_map=lists_map)).splitlines()), "")
        if "paragraph" in element and _HEADER.match(first_line.strip()):
            starts.append(position)
    entries = dated_entries(render_document_markdown(raw)["text"])
    if len(entries) != len(starts):
        raise ValueError(
            f"The doc's text holds {len(entries)} dated entries but {len(starts)} of its paragraphs start with a dated header, so the entries' "
            "places in the doc are uncertain and nothing was moved. Look for a header after a line break inside a paragraph, and put it in its own paragraph."
        )
    if not entries:
        return []
    open_anchors = {c.get("anchorId") for c in raw.get("comments") or [] if c.get("status", "OPEN") == "OPEN"}
    comment_ranges = [
        (int(span.get("startIndex", 0)), int(span["endIndex"]))
        for anchor_id, anchor in (doc_tab.get("commentAnchors") or {}).items()
        if anchor_id in open_anchors
        for span in anchor.get("ranges") or []
    ]
    result: list[DocEntry] = []
    for (header, text), first, after in zip(entries, starts, [*starts[1:], len(content)], strict=True):
        elements = content[first:after]
        start, end = int(elements[0]["startIndex"]), int(elements[-1]["endIndex"])
        result.append(
            DocEntry(
                header=header,
                text=text,
                start_index=start,
                end_index=end,
                has_suggestion=bool(collect_tab_suggestion_ids({"body": {"content": elements}})),
                has_open_comment=any(lo < end and hi > start for lo, hi in comment_ranges),
            )
        )
    return result


def find_movable_entries(entries: Sequence[DocEntry], *, oldest_kept: datetime, hold_headers: Collection[str]) -> tuple[list[DocEntry], dict[str, str] | None]:
    """The oldest entries that may move, and the first entry that stays with the reason why (None for a doc with no entries)."""
    for position, entry in enumerate(entries):
        if entry.header in hold_headers:
            reason = "held"
        elif entry.has_suggestion:
            reason = "pending_suggestion"
        elif entry.has_open_comment:
            reason = "open_comment"
        elif header_time(entry.header) > oldest_kept:
            reason = "too_young"
        elif position == len(entries) - 1:
            reason = "newest_entry"
        else:
            continue
        return list(entries[:position]), {"header": entry.header, "reason": reason}
    return [], None


def find_archive_docs(files: Sequence[dict[str, Any]], title_prefix: str) -> list[dict[str, Any]]:
    """The folder's archive docs ("PREFIX YYYY-MM-DD", then "PREFIX YYYY-MM-DD (2)"), oldest first."""
    pattern = re.compile(re.escape(title_prefix) + r" (\d{4}-\d{2}-\d{2})(?: \((\d+)\))?")
    found = []
    for file in files:
        match = pattern.fullmatch(file.get("name") or "")
        if match and file.get("mimeType") == GOOGLE_DOC_MIME_TYPE:
            found.append(((match[1], int(match[2] or 1)), file))
    return [file for _, file in sorted(found, key=lambda pair: pair[0])]


def count_entries_already_copied(archived: Sequence[tuple[str, str]], movable: Sequence[tuple[str, str]]) -> int:
    """How many of the oldest movable entries already end the archive: a run that stopped before its delete left them."""
    for count in range(min(len(archived), len(movable)), 0, -1):
        if list(archived[-count:]) == list(movable[:count]):
            return count
    return 0


def _pairs(entries: Sequence[DocEntry]) -> list[tuple[str, str]]:
    return [(entry.header, entry.text) for entry in entries]


def _insert_texts(entries: Sequence[DocEntry], *, archive_is_empty: bool) -> list[str]:
    """The text of each insert: whole entries, at most INSERT_MAX_CHARS each unless one entry alone is longer."""
    groups: list[str] = []
    for entry in entries:
        if groups and len(groups[-1]) + 1 + len(entry.text) <= INSERT_MAX_CHARS:
            groups[-1] += f"\n{entry.text}"
        else:
            groups.append(entry.text)
    return [text if archive_is_empty and position == 0 else f"\n{text}" for position, text in enumerate(groups)]


def _read_archive(client: _ArchiveClient, document_id: str) -> tuple[list[tuple[str, str]], int]:
    raw = client.get_raw_doc(document_id, include_comments=False)
    return dated_entries(render_document_markdown(raw)["text"]), body_end_index(raw)[0] - 1


def _create_archive(client: _ArchiveClient, folder: str, title_prefix: str, date: str, taken: Collection[str]) -> _Archive:
    title, number = f"{title_prefix} {date}", 2
    while title in taken:
        title, number = f"{title_prefix} {date} ({number})", number + 1
    created = client.create_doc(title, folder_id_or_url=folder)
    return _Archive(document_id=created["document_id"], title=title, created=True)


def archive_entries(
    client: _ArchiveClient,
    doc_id_or_url: str,
    *,
    folder: str,
    title_prefix: str,
    min_age_hours: float = DEFAULT_MIN_AGE_HOURS,
    hold_headers: Collection[str] = (),
    archive_max_chars: int = DEFAULT_ARCHIVE_MAX_CHARS,
    apply: bool = False,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Any]:
    """Move the doc's old entries to archive docs in ``folder``; without ``apply``, only report what would move."""
    if not title_prefix.strip():
        raise ValueError("The archive title prefix must not be empty.")
    if min_age_hours < 0 or archive_max_chars <= 0:
        raise ValueError("The minimum age must not be negative, and the archive size limit must be positive.")
    doc_id = extract_doc_id(doc_id_or_url)
    oldest_kept = now() - timedelta(hours=min_age_hours)
    raw = client.get_raw_doc(doc_id)
    entries = split_doc_entries(raw)
    movable, stopped_at = find_movable_entries(entries, oldest_kept=oldest_kept, hold_headers=hold_headers)
    result: dict[str, Any] = {
        "output_state": "ok",
        "dry_run": not apply,
        "changed": bool(movable),
        "document_id": doc_id,
        "url": doc_url(doc_id),
        "moved": len(movable),
        "moved_chars": sum(len(entry.text) for entry in movable),
        "first_moved": movable[0].header if movable else None,
        "last_moved": movable[-1].header if movable else None,
        "kept": len(entries) - len(movable),
        "stopped_at": stopped_at,
        "archives": [],
    }
    if not movable or not apply:
        return result

    moved: list[DocEntry] = []
    archives: list[_Archive] = []
    try:
        files = find_archive_docs(client.list_folder(folder), title_prefix)
        taken = {file["name"] for file in files}
        if files:
            archives.append(_Archive(document_id=files[-1]["id"], title=files[-1]["name"], created=False))
        conflicts = 0
        while movable:
            archived, size = _read_archive(client, archives[-1].document_id) if archives else ([], archive_max_chars)
            copied = count_entries_already_copied(archived, _pairs(movable))
            batch_size = copied
            for entry in movable[copied:]:
                if size + 1 + len(entry.text) > archive_max_chars:
                    break
                size += 1 + len(entry.text)
                batch_size += 1
            if batch_size == 0 and (archived or not archives):
                archives.append(_create_archive(client, folder, title_prefix, movable[0].header[1:11], taken))
                taken.add(archives[-1].title)
                continue
            batch = movable[: max(batch_size, 1)]  # an entry longer than the limit gets an archive of its own
            archive = archives[-1]
            for text in _insert_texts(batch[copied:], archive_is_empty=not archived):
                client.batch_update(archive.document_id, {"requests": [{"insertText": {"endOfSegmentLocation": {}, "text": text}}]})
            if _read_archive(client, archive.document_id)[0][-len(batch) :] != _pairs(batch):
                raise EntriesArchiveError(
                    f"{archive.title} ({doc_url(archive.document_id)}) doesn't end with an exact copy of the {len(batch)} entries just "
                    f"copied to it ({batch[0].header} to {batch[-1].header}), so they were not deleted"
                )
            try:
                client.batch_update(
                    doc_id,
                    {
                        "requests": [{"deleteContentRange": {"range": {"startIndex": batch[0].start_index, "endIndex": batch[-1].end_index}}}],
                        "writeControl": {"requiredRevisionId": raw["revisionId"]},
                    },
                    map_revision_conflict=True,
                )
            except RevisionConflictError as exc:
                conflicts += 1
                if conflicts == REVISION_CONFLICT_ATTEMPTS:
                    raise EntriesArchiveError(f"the live doc changed during each of {conflicts} tries to delete copied entries") from exc
            else:
                conflicts = 0
                moved.extend(batch)
                archive.copied += len(batch)
            raw = client.get_raw_doc(doc_id)
            entries = split_doc_entries(raw)
            movable, stopped_at = find_movable_entries(entries, oldest_kept=oldest_kept, hold_headers=hold_headers)
    except (RuntimeError, ValueError, OSError, httpx.HTTPError) as exc:
        raise EntriesArchiveError(
            f"Archiving stopped after {len(moved)} entries moved: {exc}. No entry is lost: each is still in {doc_url(doc_id)} or in an archive doc, "
            "and some may be in both. Run the same command again; it picks up where this run stopped. If it stops the same way, tell tools-manager."
        ) from exc
    result.update(
        changed=bool(moved),
        moved=len(moved),
        moved_chars=sum(len(entry.text) for entry in moved),
        first_moved=moved[0].header if moved else None,
        last_moved=moved[-1].header if moved else None,
        kept=len(entries),
        stopped_at=stopped_at,
        archives=[
            {
                "document_id": archive.document_id,
                "title": archive.title,
                "url": doc_url(archive.document_id),
                "created": archive.created,
                "moved": archive.copied,
            }
            for archive in archives
            if archive.copied or archive.created
        ],
    )
    return result


if __name__ == "__main__":
    sys.stderr.write("nn-gdocs: Run the CLI instead: nn-gdocs archive-entries --help\n")
    sys.exit(2)
