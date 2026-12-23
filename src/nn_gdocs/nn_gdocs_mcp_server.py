"""Stdio MCP server exposing nn-gdocs tools pinned to NN_GDOCS_ACCOUNT.

Configure each agent (Antigravity, Claude Code, Codex) with its own
``NN_GDOCS_ACCOUNT`` environment variable (e.g. ``agy``, ``claude``, ``codex``)
so every suggestion, comment, and edit is attributed to that agent's Gmail.
"""

from __future__ import annotations

import functools
import importlib.resources
import os
from collections.abc import Callable
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from nn_gdocs.change_list_apply import apply_change_list
from nn_gdocs.coordination_doc_entry_post import post_entry
from nn_gdocs.doc_read_trim import trim_doc_read
from nn_gdocs.google_docs_client import GoogleDocsClient, add_threads_awaiting_agent, agent_account_matcher
from nn_gdocs.nn_gdocs_errors import (
    ApiNotFoundError,
    ExportTargetExistsError,
    RenameRefusedError,
    RevisionConflictError,
    SoleEditorRefusedError,
    SuggestionAcceptRefusedError,
    TargetNotFoundError,
)

INSTRUCTIONS_FILE = "nn_gdocs_mcp__instructions.md"


def load_server_instructions() -> str:
    """The server instructions every client receives at initialize, from the packaged file.

    The file is exported from its Google Doc master, NN nn-gdocs MCP__instructions, by NN's plain_text_masters_export
    --repo nn-gdocs; edit the doc, never the file. A missing or empty file stops the server, so it never starts silently
    without its instructions.
    """
    text = importlib.resources.files("nn_gdocs").joinpath(INSTRUCTIONS_FILE).read_text(encoding="utf-8").strip()
    if not text:
        raise RuntimeError(f"nn_gdocs/{INSTRUCTIONS_FILE} is empty; re-export it from its Google Doc master")
    return text


mcp = MCPServer("nn-gdocs", instructions=load_server_instructions())


# The CLI's exit-1 outcomes, returned as results so the agent reads why (as the CLI prints them).
_REFUSALS: tuple[tuple[tuple[type[Exception], ...], str], ...] = (
    ((TargetNotFoundError, ApiNotFoundError), "not_found"),
    ((RevisionConflictError,), "conflict"),
    ((SoleEditorRefusedError, RenameRefusedError, SuggestionAcceptRefusedError, ExportTargetExistsError), "refused"),
)


def _agent_facing(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Return a refusal as {"output_state", "reasons"}, and raise any other error as a ToolError that keeps its text.

    The MCP server hides the text of every exception that isn't a ToolError, so without this an agent sees only
    "Error executing tool X" and spends turns guessing why.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except Exception as exc:
            msg = " ".join(str(exc).split()) or type(exc).__name__
            for kinds, state in _REFUSALS:
                if isinstance(exc, kinds):
                    return {"output_state": state, "reasons": [msg]}
            raise ToolError(msg) from exc

    return wrapper


def _tool(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Register fn as an MCP tool behind _agent_facing; the module keeps the plain function for library callers."""
    mcp.tool()(_agent_facing(fn))
    return fn


def _client() -> GoogleDocsClient:
    return GoogleDocsClient(account=os.environ.get("NN_GDOCS_ACCOUNT"))


def _folder(folder_id_or_url: str | None) -> str | None:
    return folder_id_or_url or os.environ.get("NN_GDOCS_DEFAULT_FOLDER")


@_tool
def gdocs_whoami() -> dict[str, Any]:
    """Return the agent handle and Google email currently active for this MCP server."""
    with _client() as client:
        return client.whoami()


@_tool
def gdocs_list_folder(folder_id_or_url: str | None = None, include_links: bool = False) -> dict[str, Any]:
    """List files in the shared folder (default NN_GDOCS_DEFAULT_FOLDER) and every folder below it as {"output_state": "ok", "folder_id": ..., "files": [...]}; include_links adds mimeType and webViewLink."""
    folder = _folder(folder_id_or_url)
    if not folder:
        raise ValueError("Provide folder_id_or_url or set NN_GDOCS_DEFAULT_FOLDER.")
    with _client() as client:
        files = client.list_folder(folder)
    if not include_links:
        files = [{key: f[key] for key in ("id", "name", "folder", "modifiedTime") if key in f} for f in files]
    return {"output_state": "ok", "folder_id": folder, "files": files}


@_tool
def gdocs_read(
    doc_id_or_url: str,
    tab_id: str | None = None,
    include_comments: bool = False,
    include_suggestions: bool = False,
    include_links: bool = False,
    section: str | None = None,
    outline_only: bool = False,
    tail_chars: int | None = None,
) -> dict[str, Any]:
    """Read a Google Doc's text (pending suggestions shown inline) plus counts of open comments and suggestion threads.

    threads_awaiting_agent lists every open comment or suggestion thread in the whole doc whose last
    message is from a person: read it first, and reply on each thread you act on.
    When a count is nonzero and you will act on the doc, read again with include_comments or
    include_suggestions (open threads only). include_links lists link targets. Narrow the text
    with section (a heading's words), outline_only (headings only) or tail_chars (the end); outline_only
    with include_comments fetches the threads without re-reading the text. doc_id_or_url may also be a
    doc's exact title in the NN folder; the result then names it in resolved_from_title.
    A real list item reads as ``- item`` (a heading as ``# ``); every write tool turns a line-start
    ``- `` into a real bullet, so text you read can be written back as is.
    """
    with _client() as client:
        doc_ref, from_title = client.resolve_doc_title(doc_id_or_url, _folder(None))
        result = add_threads_awaiting_agent(client.read_doc(doc_ref, tab_id=tab_id))
    trimmed = trim_doc_read(
        result,
        include_comments=include_comments,
        include_suggestions=include_suggestions,
        include_links=include_links,
        section=section,
        outline_only=outline_only,
        tail_chars=tail_chars,
    )
    return {**trimmed, "resolved_from_title": from_title} if from_title else trimmed


@_tool
def gdocs_probe_doc(
    doc_id_or_url: str,
    since_modified_time: str | None = None,
    include_comments: bool = False,
) -> dict[str, Any]:
    """Lightweight Drive probe returning version, modified_time, last_modifying_user, and optionally comments.

    Pass ``since_modified_time`` (RFC 3339 UTC timestamp) to include only comments modified since then,
    or ``include_comments=True`` to return all comments. By default, returns only file version metadata.
    """
    with _client() as client:
        return client.probe_doc(
            doc_id_or_url,
            since_modified_time=since_modified_time,
            include_comments=include_comments,
        )


@_tool
def gdocs_export_md(
    doc_id_or_url: str,
    output_path: str | None = None,
    overwrite: bool = False,
    unescape: bool = False,
    tab_id: str | None = None,
    drive_export: bool = False,
    pending_suggestions: Literal["exclude", "apply"] = "exclude",
) -> dict[str, Any]:
    """Export Google Doc content to Markdown.

    By default (``drive_export=False``, ``pending_suggestions="exclude"``), exports only
    already-accepted text via Docs API ``PREVIEW_WITHOUT_SUGGESTIONS``. Pass
    ``pending_suggestions="apply"`` to export via ``PREVIEW_SUGGESTIONS_ACCEPTED`` with
    ``applied_suggestion_ids`` recorded in the result JSON. Pass ``drive_export=True`` to
    use Drive's raw Markdown export (with optional ``unescape=True``).
    Writing to ``output_path`` over MCP requires ``NN_GDOCS_EXPORT_DIR``.
    """
    allowed_dir: str | None = None
    if output_path is not None:
        allowed_dir = os.environ.get("NN_GDOCS_EXPORT_DIR")
        if not allowed_dir:
            raise ValueError("Writing exported files over MCP is disabled unless NN_GDOCS_EXPORT_DIR is set. Omit output_path to return Markdown inline.")
    with _client() as client:
        return client.export_markdown(
            doc_id_or_url,
            output_path=output_path,
            allowed_dir=allowed_dir,
            overwrite=overwrite,
            unescape=unescape,
            tab_id=tab_id,
            drive_export=drive_export,
            pending_suggestions=pending_suggestions,
        )


@_tool
def gdocs_create(
    title: str,
    markdown: str | None = None,
    folder_id_or_url: str | None = None,
    pageless: bool = True,
) -> dict[str, Any]:
    """Create a new Google Doc in the shared folder (Pageless + wide tables by default)."""
    with _client() as client:
        return client.create_doc(
            title,
            folder_id_or_url=_folder(folder_id_or_url),
            markdown=markdown,
            pageless=pageless,
        )


@_tool
def gdocs_suggest_replace(
    doc_id_or_url: str,
    find: str,
    replace: str,
    occurrence: int = 1,
    tab_id: str | None = None,
    preserve_link: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Submit a Suggested Edit replacing ``find`` with ``replace`` (leaves ``#last-edit`` untouched).

    Supports inline ``[Title](https://...)`` links. When ``preserve_link=True`` (default),
    replacing a uniformly linked span keeps its existing URL—pass ``preserve_link=False``
    or an inline ``[Title](url)`` when changing the link target.
    """
    with _client() as client:
        return client.replace_text(
            doc_id_or_url,
            find=find,
            replace=replace,
            write_mode="SUGGEST",
            occurrence=occurrence,
            tab_id=tab_id,
            preserve_link=preserve_link,
            dry_run=dry_run,
        ).model_dump()


@_tool
def gdocs_suggest_insert(
    doc_id_or_url: str,
    after: str,
    text: str,
    occurrence: int = 1,
    tab_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Submit a Suggested Insertion immediately after ``after`` (supports inline ``[Title](https://...)`` links; leaves ``#last-edit`` untouched)."""
    with _client() as client:
        return client.insert_after(
            doc_id_or_url,
            after=after,
            text=text,
            write_mode="SUGGEST",
            occurrence=occurrence,
            tab_id=tab_id,
            dry_run=dry_run,
        ).model_dump()


@_tool
def gdocs_change_list_apply(
    changes: list[dict[str, Any]],
    doc_id_or_url: str | None = None,
    mode: Literal["auto", "edit", "suggest"] = "auto",
    tab_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Apply many changes to one doc in one call: one read, one write pinned to that read, one verify.

    Prefer this over several gdocs_edit_* / gdocs_suggest_* / gdocs_comment / gdocs_reply calls, and
    skip the read-back: each applied text change returns its edited ``paragraph``. Each change is
    {"op": "replace", "find": T, "text": NEW, "occurrence": N?} (NEW "" deletes),
    {"op": "insert_after", "find": T, "text": NEW}, {"op": "append", "text": NEW},
    {"op": "comment", "find": T, "text": COMMENT}, or
    {"op": "reply", "comment_id" or "suggestion_id": ID, "text": REPLY, "resolve": true?}, or
    {"op": "table_row_insert", "find": TEXT_IN_A_ROW, "cells": [CELL, ...]} (a new row below that row), or
    {"op": "table_cell_set", "row_key": FIRST_CELL, "column": HEADER, "text": NEW, "expect": OLD} (refused as
    expect_mismatch unless the cell still reads OLD: a compare-and-swap, for example to claim a task row).
    mode "auto" uses Suggested Edits when the doc's header line carries #suggest, else direct edits.
    A change whose find text is missing, occurs several times without occurrence, or touches a
    pending suggestion or another change is refused and listed with the reason; the rest are applied.
    A change list may span docs: give each change a "doc" (ID or URL); doc_id_or_url is the default.
    output_state: applied, partly_applied or refused (dry_run reports what a real run would).
    Skip dry_run as a rule: a real run writes only the changes it can place, so fix and resend the refused
    ones. Dry-run only when the changes must land all together or not at all.
    In text, a line starting ``- `` becomes a real bullet (table cells keep it literal).
    """
    with _client() as client:
        return apply_change_list(client, changes, default_doc=doc_id_or_url, mode=mode, tab_id=tab_id, dry_run=dry_run)


@_tool
def gdocs_edit_replace(
    doc_id_or_url: str,
    find: str,
    replace: str,
    occurrence: int = 1,
    tab_id: str | None = None,
    preserve_link: bool = True,
    mode: Literal["auto", "edit"] = "auto",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Replace live text directly and stamp the header ``#last-edit`` date when present.

    ``mode="auto"`` (default) follows the doc's header tag: on a #suggest doc the change is made as a
    Suggested Edit, and ``write_mode`` and ``mode_reason`` in the result say so. Pass ``mode="edit"`` only
    for a direct edit the user approved on a #suggest doc.

    Supports inline ``[Title](https://...)`` links. When ``preserve_link=True`` (default),
    replacing a uniformly linked span keeps its existing URL—pass ``preserve_link=False``
    or an inline ``[Title](url)`` when changing the link target.
    """
    with _client() as client:
        return client.replace_text(
            doc_id_or_url,
            find=find,
            replace=replace,
            write_mode="AUTO" if mode == "auto" else "EDIT",
            occurrence=occurrence,
            tab_id=tab_id,
            preserve_link=preserve_link,
            dry_run=dry_run,
        ).model_dump()


@_tool
def gdocs_edit_insert(
    doc_id_or_url: str,
    after: str,
    text: str,
    occurrence: int = 1,
    tab_id: str | None = None,
    mode: Literal["auto", "edit"] = "auto",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Insert live text directly after ``after`` (stamps header ``#last-edit`` when present).

    ``mode="auto"`` (default) follows the doc's header tag: on a #suggest doc the change is made as a
    Suggested Edit, and ``write_mode`` and ``mode_reason`` in the result say so. Pass ``mode="edit"`` only
    for a direct edit the user approved on a #suggest doc.
    """
    with _client() as client:
        return client.insert_after(
            doc_id_or_url,
            after=after,
            text=text,
            write_mode="AUTO" if mode == "auto" else "EDIT",
            occurrence=occurrence,
            tab_id=tab_id,
            dry_run=dry_run,
        ).model_dump()


@_tool
def gdocs_edit_append(
    doc_id_or_url: str,
    text: str,
    as_suggestion: bool = False,
    tab_id: str | None = None,
    mode: Literal["auto", "edit"] = "auto",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Append text to the end of a doc/tab (live edit stamps header ``#last-edit`` when present; ``as_suggestion=True`` leaves it untouched).

    ``mode="auto"`` (default) follows the doc's header tag: on a #suggest doc the change is made as a
    Suggested Edit, and ``write_mode`` and ``mode_reason`` in the result say so. Pass ``mode="edit"`` only
    for a direct edit the user approved on a #suggest doc.
    """
    with _client() as client:
        return client.append_text(
            doc_id_or_url,
            text=text,
            write_mode="SUGGEST" if as_suggestion else ("AUTO" if mode == "auto" else "EDIT"),
            tab_id=tab_id,
            dry_run=dry_run,
        ).model_dump()


@_tool
def gdocs_replace_all(
    doc_id_or_url: str,
    text: str,
    expected_revision_id: str,
    tab_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Replace body content below the first horizontal rule in one live edit (Markdown headings, `- ` bullets and inline links; nested or numbered list lines stay literal, no tables, old anchored comments orphan; stamps header `#last-edit` when present). Requires `expected_revision_id` from a recent read and pins `batchUpdate` with `requiredRevisionId`; also runs Drive `revisions.list` as an extra sole-editor check (note: Drive merges Google Docs revisions, so `revisions.list` can miss recent edits by others)."""
    with _client() as client:
        return client.replace_all(
            doc_id_or_url,
            text=text,
            expected_revision_id=expected_revision_id,
            tab_id=tab_id,
            dry_run=dry_run,
        ).model_dump()


@_tool
def gdocs_edit_link(
    doc_id_or_url: str,
    text: str,
    url: str,
    occurrence: int = 1,
    tab_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Make an existing text span in the doc a clickable hyperlink (stamps header ``#last-edit`` when present)."""
    with _client() as client:
        return client.link_text(
            doc_id_or_url,
            text=text,
            url=url,
            occurrence=occurrence,
            tab_id=tab_id,
            dry_run=dry_run,
        ).model_dump()


@_tool
def gdocs_comment(
    doc_id_or_url: str,
    quote: str,
    text: str,
    occurrence: int = 1,
    assignee: str | None = None,
    tab_id: str | None = None,
) -> dict[str, Any]:
    """Add a native inline comment anchored to the exact highlighted ``quote`` text."""
    with _client() as client:
        return client.comment(
            doc_id_or_url,
            quote=quote,
            text=text,
            occurrence=occurrence,
            assignee=assignee,
            tab_id=tab_id,
        ).model_dump()


@_tool
def gdocs_reply(
    doc_id_or_url: str,
    text: str,
    comment_id: str | None = None,
    suggestion_id: str | None = None,
    resolve: bool = False,
    reopen: bool = False,
    assignee: str | None = None,
) -> dict[str, Any]:
    """Reply to (and optionally resolve/reopen) an existing comment or suggestion thread."""
    with _client() as client:
        return client.reply(
            doc_id_or_url,
            comment_id=comment_id,
            suggestion_id=suggestion_id,
            text=text,
            resolve=resolve,
            reopen=reopen,
            assignee=assignee,
        ).model_dump()


@_tool
def gdocs_rename(
    doc_id_or_url: str,
    title: str,
    expect_title: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Rename a doc in Drive (its title only; the body is untouched).

    expect_title (the exact current title) refuses the rename if the title differs. A doc already
    titled `title` reports changed false. Refused for a trashed file or one Drive says you cannot
    rename. dry_run runs every check without renaming.
    """
    with _client() as client:
        return client.rename_doc(doc_id_or_url, title=title, expect_title=expect_title, dry_run=dry_run)


@_tool
def gdocs_trash(
    doc_id_or_url: str,
    dry_run: bool = False,
    approved_by_user: str | None = None,
    expect_title: str | None = None,
) -> dict[str, Any]:
    """Move a doc you created, and only you have edited, to Drive Trash (restorable for 30 days).

    Refused unless the calling account owns it, every Drive revision is its own, and it is
    in My Drive. Inside the NN folder (NN_GDOCS_DEFAULT_FOLDER; refused if unset) it is also refused unless the title starts with
    "NN Test —" or "[EXP COPY]". For a doc the user approved trashing, pass approved_by_user (the user's words,
    quoted) and expect_title (its exact title) together: owner rules still apply, the title must
    match, the throwaway-title and sole-editor rules are skipped, and the trash is logged first.
    dry_run runs every check without trashing.
    """
    with _client() as client:
        return client.trash_doc(doc_id_or_url, dry_run=dry_run, approved_by_user=approved_by_user, expect_title=expect_title)


@_tool
def gdocs_accept_suggestion(
    doc_id_or_url: str,
    suggestion_ids: list[str],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Accept agents' pending suggestions via Google Docs API v1 ``acceptSuggestion``, all or none.

    Refused on a #suggest doc (only the user accepts there) and when any suggestion isn't pending or wasn't
    made by an agent account (the accounts human-edits-watch ignores). dry_run runs every check without accepting.
    """
    with _client() as client:
        return client.accept_suggestions(doc_id_or_url, suggestion_ids=suggestion_ids, is_agent=agent_account_matcher().matches, dry_run=dry_run).model_dump()


@_tool
def gdocs_reject_suggestion(
    doc_id_or_url: str,
    suggestion_id: str,
) -> dict[str, Any]:
    """Reject a pending suggestion via Google Docs API v1 ``rejectSuggestion``."""
    with _client() as client:
        return client.reject_suggestion(
            doc_id_or_url,
            suggestion_id=suggestion_id,
        ).model_dump()


@_tool
def gdocs_delete_suggestion(
    doc_id_or_url: str,
    suggestion_id: str,
) -> dict[str, Any]:
    """Delete this agent's own pending suggestion via Google Docs API v1 ``deleteSuggestion``."""
    with _client() as client:
        return client.delete_suggestion(
            doc_id_or_url,
            suggestion_id=suggestion_id,
        ).model_dump()


@_tool
def gdocs_entry_post(
    doc_id_or_url: str,
    to: str | list[str],
    text: str,
    sender: str | None = None,
    tab_id: str | None = None,
    dry_run: bool = False,
    all_must_act: bool = False,
) -> dict[str, Any]:
    """Append a dated addressed entry (``[YYYY-MM-DD HH:MM TZ — SENDER → RECIPIENTS]``) to a coordination doc.

    Builds the header from the system clock, the active ``NN_GDOCS_ACCOUNT`` (or optional lowercase
    ``sender`` override for named agents sharing one Docs account, such as ``nn-leader`` on
    ``claude``), and required lowercase ``to`` recipient handle(s) (comma-separated string or list).
    Refuses empty bodies and any body line starting with a dated entry header. Pass ``dry_run=True``
    to validate and preview the header without writing. Supports inline ``[Title](https://...)``
    links in ``text``. Refuses more than 3 recipients unless ``all_must_act=True``: every addressed
    agent wakes, so address only the agents who must act on the entry.
    """
    with _client() as client:
        return post_entry(
            client,
            doc_id_or_url,
            recipients=to,
            body=text,
            sender=sender,
            tab_id=tab_id,
            dry_run=dry_run,
            all_must_act=all_must_act,
        )


@_tool
def gdocs_format_tables(
    doc_id_or_url: str,
    tab_id: str | None = None,
    target_width_pt: float | None = None,
    min_col_pt: float = 75.0,
    max_label_col_pt: float = 245.0,
    expected_revision_id: str | None = None,
    pageless: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Resize all tables in one tab (default: first tab) to consistent content-fit widths.

    Tables with the same header row share identical widths; label columns fit tightly and prose
    columns take the remaining width (940 PT by default for Pageless, or printable page width
    when ``pageless=False``). Empty columns, jagged rows, and nested tables are reported as
    warnings and never deleted. Pass ``expected_revision_id`` from a ``dry_run=True`` call to
    pin the revision before applying.
    """
    with _client() as client:
        return client.format_tables(
            doc_id_or_url,
            tab_id=tab_id,
            target_width_pt=target_width_pt,
            min_col_pt=min_col_pt,
            max_label_col_pt=max_label_col_pt,
            expected_revision_id=expected_revision_id,
            pageless=pageless,
            dry_run=dry_run,
        )


def run_nn_gdocs_mcp_server() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    run_nn_gdocs_mcp_server()
