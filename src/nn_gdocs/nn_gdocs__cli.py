"""Command-line interface for nn-gdocs (conforms to NN How to Write a Tool §3)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import httpx

from nn_gdocs.agent_oauth_tokens import (
    client_secret_path,
    config_dir,
    list_accounts,
    login,
    read_token_metadata,
    refresh_token_expires_in,
    token_path,
)
from nn_gdocs.change_list_apply import apply_change_list
from nn_gdocs.check_table_widths import check_table_widths
from nn_gdocs.coordination_doc_entries_archive import DEFAULT_ARCHIVE_MAX_CHARS, DEFAULT_MIN_AGE_HOURS, archive_entries
from nn_gdocs.coordination_doc_entries_watch import WatchState, watch
from nn_gdocs.coordination_doc_entries_watch import default_state_file_path as default_watch_state_file_path
from nn_gdocs.coordination_doc_entry_post import (
    check_recipient_count,
    normalize_entry_body,
    normalize_recipients,
    post_entry,
    validate_sender,
)
from nn_gdocs.doc_read_trim import trim_doc_read
from nn_gdocs.google_docs_client import (
    DEFAULT_TARGET_TABLE_WIDTH_PT,
    GoogleDocsClient,
    add_threads_awaiting_agent,
    agent_account_matcher,
    extract_doc_and_tab,
)
from nn_gdocs.human_edits_watch import (
    build_state_snapshot,
    default_state_file_path,
    parse_doc_snapshot,
    resolve_ignored_accounts,
    watch_human_edits,
)
from nn_gdocs.nn_gdocs_errors import (
    ApiNotFoundError,
    ExportTargetExistsError,
    RenameRefusedError,
    RevisionConflictError,
    SoleEditorRefusedError,
    SuggestionAcceptRefusedError,
    TargetNotFoundError,
)

_TOOL_NAME = "nn-gdocs"


def _one_line(exc: BaseException) -> str:
    return " ".join(str(exc).split()) or type(exc).__name__


def _print_json(data: dict[str, Any], *, compact: bool = False) -> None:
    if compact:
        print(json.dumps(data, ensure_ascii=False))
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False))


def _with_output_state(data: dict[str, Any], state: str = "ok") -> dict[str, Any]:
    if "output_state" in data:
        return data
    return {"output_state": state, **data}


def _edit_write_mode(mode: str) -> str:
    """Map an edit command's --mode to the client's write mode: auto follows the doc's tag, edit forces EDIT."""
    return "AUTO" if mode == "auto" else "EDIT"


def _default_folder(explicit: str | None) -> str | None:
    return explicit or os.environ.get("NN_GDOCS_DEFAULT_FOLDER")


# auth status warns when a refresh token has fewer hours left than this (two days' notice).
REFRESH_TOKEN_WARN_HOURS = 48


def _run_auth_status(explicit_account: str | None) -> int:
    """Verify token refreshability and Google userinfo for one or all accounts."""
    try:
        cfg_dir = str(config_dir())
        secret_exists = client_secret_path().exists()
    except (OSError, RuntimeError, ValueError) as exc:
        msg = f"Failed to resolve nn-gdocs configuration directory: {exc}"
        print(f"{_TOOL_NAME}: {msg}", file=sys.stderr)
        _print_json(
            {
                "output_state": "error",
                "ok": False,
                "config_dir": None,
                "client_secret_exists": False,
                "accounts": [],
                "error": msg,
                "reasons": [msg],
            }
        )
        return 2

    if explicit_account is not None:
        accounts = [explicit_account]
    else:
        try:
            accounts = list_accounts()
        except OSError as exc:
            msg = f"Failed to list configured accounts: {exc}"
            print(f"{_TOOL_NAME}: {msg}", file=sys.stderr)
            _print_json(
                {
                    "output_state": "error",
                    "ok": False,
                    "config_dir": cfg_dir,
                    "client_secret_exists": secret_exists,
                    "accounts": [],
                    "error": msg,
                    "reasons": [msg],
                }
            )
            return 2

    if not accounts:
        msg = "No authenticated accounts found. Run: nn-gdocs auth login <account>"
        print(f"{_TOOL_NAME}: {msg}", file=sys.stderr)
        _print_json(
            {
                "output_state": "unhealthy",
                "ok": False,
                "config_dir": cfg_dir,
                "client_secret_exists": secret_exists,
                "accounts": [],
                "error": msg,
                "reasons": [msg],
            }
        )
        return 1

    results: list[dict[str, Any]] = []
    reasons: list[str] = []
    warnings: list[str] = []
    all_ok = True
    for acct in accounts:
        entry: dict[str, Any] = {"account": acct}
        try:
            entry["token_path"] = str(token_path(acct))
        except ValueError:
            pass

        try:
            meta = read_token_metadata(acct)
            entry["has_refresh_token"] = bool(meta.get("has_refresh_token"))
        except (OSError, ValueError, TypeError):
            entry["has_refresh_token"] = False

        try:
            with GoogleDocsClient(account=acct, force_refresh=True) as client:
                who = client.whoami()
            email = who.get("email")
            if not email:
                raise RuntimeError(f"Google userinfo did not return an email address for account {acct!r}.")
            entry["status"] = "ok"
            entry["email"] = email
            entry["has_refresh_token"] = True
            try:
                expires_in = refresh_token_expires_in(acct)
            except (RuntimeError, OSError, ValueError, TypeError) as exc:
                # The token works; only the optional expiry lookup failed, so warn without failing the account.
                expires_in = None
                entry["refresh_token_expiry_error"] = _one_line(exc)
                warnings.append(f"{acct}: could not check the refresh token expiry: {_one_line(exc)}")
            if expires_in is not None:
                expires_at = dt.datetime.now(dt.UTC) + dt.timedelta(seconds=expires_in)
                entry["refresh_token_expires_at"] = expires_at.isoformat(timespec="minutes").replace("+00:00", "Z")
                hours = expires_in / 3600
                warning = (
                    f"{acct}: refresh token expires in {hours:.1f} h ({entry['refresh_token_expires_at']}): a 7-day grant from when "
                    f"the OAuth app was in Testing. Publish the app In production, then run: nn-gdocs auth login {acct}"
                )
                if hours < REFRESH_TOKEN_WARN_HOURS:
                    entry["warning"] = warning
                    warnings.append(warning)
        except (RuntimeError, FileNotFoundError, ValueError, TypeError, OSError, httpx.HTTPError) as exc:
            err_text = _one_line(exc)
            entry["status"] = "error"
            entry["error"] = err_text
            reasons.append(f"{acct}: {err_text}")
            all_ok = False

        results.append(entry)

    payload: dict[str, Any] = {
        "output_state": "ok" if all_ok else "unhealthy",
        "ok": all_ok,
        "config_dir": cfg_dir,
        "client_secret_exists": secret_exists,
        "accounts": results,
    }
    if warnings:
        payload["warnings"] = warnings
    if reasons:
        payload["reasons"] = reasons
    for line in warnings + reasons:
        print(f"{_TOOL_NAME}: {line}", file=sys.stderr)
    _print_json(payload)
    return 0 if all_ok else 1


def _run_watch(args: argparse.Namespace) -> int:
    """Run ``watch`` with a fresh client per read, so hour-long OAuth tokens refresh."""
    if not math.isfinite(args.interval) or args.interval < 0:
        raise ValueError("--interval must be a finite number of seconds, 0 or more.")
    if args.max_errors < 1:
        raise ValueError("--max-errors must be 1 or more.")
    if args.recipient is not None and not args.recipient.strip():
        raise ValueError("--to must not be empty.")
    if args.sender is not None and not args.sender.strip():
        raise ValueError("--from must not be empty.")

    if args.no_state_file and args.state_file is not None:
        raise ValueError("Cannot pass both --state-file and --no-state-file.")
    sender = args.sender.strip() if args.sender is not None else None
    recipient = args.recipient.strip() if args.recipient is not None else None
    state = None
    if not args.no_state_file:
        # The tab a read uses: --tab, else a ?tab= in the URL, so watches on two tabs never share state.
        doc_id, url_tab = extract_doc_and_tab(args.doc)
        tab = args.tab or url_tab
        scope = {"doc": doc_id, "tab": tab, "from": sender, "to": recipient}
        path = args.state_file or default_watch_state_file_path(doc_id, tab, sender, recipient)
        state = WatchState(path, scope)

    def read_text() -> str:
        with GoogleDocsClient(account=args.account) as client:
            return str(client.read_doc(args.doc, tab_id=args.tab)["text"])

    try:
        return watch(
            read_text,
            sender=sender,
            recipient=recipient,
            interval=args.interval,
            once=args.once,
            max_errors=args.max_errors,
            out=sys.stdout,
            state=state,
        )
    except KeyboardInterrupt:
        return 130


def _run_human_edits_watch(args: argparse.Namespace) -> int:
    """Run ``human-edits-watch`` with fresh clients per probe/read so OAuth tokens auto-refresh."""
    if not math.isfinite(args.interval) or args.interval <= 0:
        raise ValueError("--interval must be a finite number of seconds > 0.")
    if not math.isfinite(args.quiet_seconds) or args.quiet_seconds < 0:
        raise ValueError("--quiet-seconds must be a finite number of seconds >= 0.")
    if not math.isfinite(args.settle_seconds) or args.settle_seconds < 0:
        raise ValueError("--settle-seconds must be a finite number of seconds >= 0.")
    if args.max_errors < 1:
        raise ValueError("--max-errors must be 1 or more.")
    if args.tab is not None and not args.tab.strip():
        raise ValueError("--tab must not be empty.")
    if args.no_state_file and args.state_file is not None:
        raise ValueError("Cannot pass both --state-file and --no-state-file.")

    doc_id, url_tab = extract_doc_and_tab(args.doc)
    effective_tab = args.tab.strip() if args.tab is not None else url_tab
    tab_id_only = args.tab is None and url_tab is not None

    def _probe_version() -> dict[str, Any]:
        with GoogleDocsClient(account=args.account) as c:
            return c.probe_file_version(doc_id)

    def _list_comments(since: str | None) -> list[dict[str, Any]]:
        with GoogleDocsClient(account=args.account) as c:
            return c.list_comments_since(doc_id, start_modified_time=since)

    def _read_raw_doc() -> dict[str, Any]:
        with GoogleDocsClient(account=args.account) as c:
            return c.get_raw_doc(doc_id, include_comments=True, suggestions_view_mode="SUGGESTIONS_INLINE")

    if args.print_state:
        meta = _probe_version()
        comments = _list_comments(None)
        raw_doc = _read_raw_doc()
        snap = parse_doc_snapshot(raw_doc, comments=comments, tab_id=effective_tab, tab_id_only=tab_id_only)
        _print_json(build_state_snapshot(meta=meta, snapshot=snap, comments=comments), compact=True)
        return 0

    def _resolve_identity(acct: str) -> dict[str, Any]:
        with GoogleDocsClient(account=acct) as c:
            return c.get_drive_user_identity()

    ignored = resolve_ignored_accounts(
        args.ignore_accounts,
        config_path=args.ignore_accounts_file,
        resolve_identity=_resolve_identity,
    )

    effective_state_file: Path | None
    if args.no_state_file:
        effective_state_file = None
    elif args.state_file is not None:
        effective_state_file = args.state_file
    else:
        effective_state_file = default_state_file_path(doc_id)

    try:
        return watch_human_edits(
            probe_version=_probe_version,
            list_comments=_list_comments,
            read_raw_doc=_read_raw_doc,
            ignored_accounts=ignored,
            interval=args.interval,
            quiet_seconds=args.quiet_seconds,
            settle_seconds=args.settle_seconds,
            max_errors=args.max_errors,
            once=args.once,
            include_unsettled=args.include_unsettled,
            tab_id=effective_tab,
            tab_id_only=tab_id_only,
            state_file=effective_state_file,
            out=sys.stdout,
            err=sys.stderr,
        )
    except KeyboardInterrupt:
        return 130


def _run_entry_post(args: argparse.Namespace) -> int:
    """Append a dated addressed coordination entry and print one JSON line."""
    recipients = normalize_recipients(args.recipients)
    check_recipient_count(recipients, all_must_act=args.all_must_act)
    sender = validate_sender(args.sender) if args.sender is not None else None
    if args.text is None or args.text == "-":
        if args.text is None and sys.stdin.isatty():
            raise ValueError("Entry body is required: pass TEXT or pipe body on stdin.")
        raw_body = sys.stdin.read()
    else:
        raw_body = args.text
    body = normalize_entry_body(raw_body)
    with GoogleDocsClient(account=args.account) as client:
        result = post_entry(
            client,
            args.doc,
            recipients=recipients,
            body=body,
            sender=sender,
            tab_id=args.tab,
            dry_run=args.dry_run,
            all_must_act=args.all_must_act,
        )
    _print_json(_with_output_state(result), compact=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nn-gdocs",
        description=(
            "Shared Google Docs CLI with native Suggested Edits and anchored comments. "
            "Exit 0 if the command succeeded, 1 if the target was not found / check failed / "
            "write was refused, 2 on usage, config, auth, API, or unexpected error "
            "(watch streams events and may exit 130 on Ctrl-C)."
        ),
    )
    parser.add_argument(
        "--account",
        "-a",
        help="Agent account name (or set NN_GDOCS_ACCOUNT, e.g. agy, claude, codex).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # auth
    auth_p = sub.add_parser(
        "auth",
        help="Manage per-agent Google OAuth logins.",
        description="Manage per-agent Google OAuth logins. Exit 0 if healthy/succeeded, 1 if unhealthy, 2 on error.",
    )
    auth_sub = auth_p.add_subparsers(dest="auth_cmd", required=True)
    login_p = auth_sub.add_parser(
        "login",
        help="Sign in a named agent via browser OAuth.",
        description="Sign in a named agent via browser OAuth. Exit 0 if signed in, 2 on error.",
    )
    login_p.add_argument("agent_name", help="Short handle, e.g. agy, claude, codex.")
    login_p.add_argument("--no-browser", action="store_true", help="Print URL instead of opening browser.")
    auth_sub.add_parser(
        "list",
        help="List locally authenticated agent accounts.",
        description="List locally authenticated agent accounts. Exit 0 on success, 2 on error.",
    )
    auth_sub.add_parser(
        "whoami",
        help="Verify active token identity against Google userinfo.",
        description="Verify active token identity. Exit 0 if authenticated, 2 on error.",
    )
    status_p = auth_sub.add_parser(
        "status",
        help="Force-refresh and verify all (or one) configured agent OAuth tokens.",
        description=(
            "Force-refresh and verify configured agent OAuth tokens. "
            "Exit 0 if all checked accounts are healthy, 1 if any account is unhealthy or none exist, 2 on config/OS error."
        ),
    )
    status_p.add_argument(
        "--account",
        "-a",
        default=argparse.SUPPRESS,
        help="Optional single account handle to check (defaults to all saved accounts).",
    )

    # list-folder
    lf = sub.add_parser(
        "list-folder",
        help="List files in a shared Google Drive folder and the folders below it.",
        description='List files in a shared Drive folder and every folder below it (each file names its folder path) as {"output_state": "ok", "files": [...]}. Exit 0 if listed, 1 if folder not found, 2 on error.',
    )
    lf.add_argument("folder", nargs="?", help="Folder ID or URL (defaults to NN_GDOCS_DEFAULT_FOLDER).")

    # check-table-widths
    twc = sub.add_parser(
        "check-table-widths",
        help="List Pageless tables wider than the cap in every doc in a folder and the folders below it.",
        description=(
            "Read every Google Doc in a Drive folder and every folder below it, and list its Pageless tables wider than the cap "
            "(a table wider than the reader's window scrolls sideways instead of wrapping). Fix one with format-tables. "
            "Exit 0 if none, 1 if any (or folder not found), 2 on error."
        ),
    )
    twc.add_argument("folder", nargs="?", help="Folder ID or URL (defaults to NN_GDOCS_DEFAULT_FOLDER).")
    twc.add_argument(
        "--max-width",
        type=float,
        default=DEFAULT_TARGET_TABLE_WIDTH_PT,
        help=f"Widest allowed table in points (default: {DEFAULT_TARGET_TABLE_WIDTH_PT:g}, format-tables' Pageless width).",
    )

    # read
    rd = sub.add_parser(
        "read",
        help="Read doc text, inline suggestions, links, and comments.",
        description="Read a Google Doc. threads_awaiting_agent, above the text, lists every open comment or suggestion thread "
        "whose last message is from a person. Exit 0 if read, 1 if doc or tab not found, 2 on error.",
    )
    rd.add_argument("doc", help="Document ID or URL, or a doc's exact title in the NN folder (NN_GDOCS_DEFAULT_FOLDER), such as 'NN Glossary'.")
    rd.add_argument("--tab", help="Optional tab ID or title.")
    trim = rd.add_argument_group(
        "trimmed read",
        "Any of these returns only what is asked for plus counts of open comments and suggestion threads, "
        "like the MCP gdocs_read; without them the full read is returned.",
    )
    narrow = trim.add_mutually_exclusive_group()
    narrow.add_argument("--section", help="Only the section under the first heading containing this text (any case).")
    narrow.add_argument("--tail-chars", type=int, help="Only the last N characters of the text.")
    narrow.add_argument("--outline-only", action="store_true", help="Only the headings.")
    trim.add_argument("--include-comments", action="store_true", help="Add the open comment threads.")
    trim.add_argument("--include-suggestions", action="store_true", help="Add the open suggestion threads.")
    trim.add_argument("--include-links", action="store_true", help="Add the link targets.")

    # probe-doc
    pd = sub.add_parser(
        "probe-doc",
        help="Lightweight Drive probe returning version, modified_time, last_modifying_user, and optional comments.",
        description="Probe a Google Doc's Drive metadata without fetching the full doc body. Exit 0 if probed, 1 if not found, 2 on error.",
    )
    pd.add_argument("doc", help="Document ID or URL.")
    pd.add_argument("--since-modified-time", help="Optional RFC 3339 UTC timestamp; when set, includes comments modified since then.")
    pd.add_argument("--include-comments", action="store_true", help="Include all comments even without --since-modified-time.")

    # watch
    wt = sub.add_parser(
        "watch",
        help="Print each new dated entry ([YYYY-MM-DD HH:MM ... — sender] or [... — sender → recipient]) added to a doc.",
        description=(
            "Stream new dated coordination entries as they settle (streaming exception to single-JSON stdout). "
            "Exit 0 after emitting with --once, 1 after read failure(s), 2 on invalid arguments, 130 on Ctrl-C."
        ),
    )
    wt.add_argument("doc", help="Document ID or URL.")
    wt.add_argument("--tab", help="Optional tab ID or title.")
    wt.add_argument(
        "--from",
        dest="sender",
        help="Only report entries whose header names this sender, e.g. agy.",
    )
    wt.add_argument(
        "--to",
        dest="recipient",
        help="Only report entries addressed to this recipient (after → or ->), e.g. agy.",
    )
    wt.add_argument("--interval", type=float, default=60.0, help="Seconds between reads (default: 60).")
    wt.add_argument(
        "--once",
        action="store_true",
        help="Exit 0 after the first read that finds new entries (prints every entry it found).",
    )
    wt.add_argument(
        "--state-file",
        type=Path,
        help=(
            "JSON file recording the entries already printed, so a restart (--once, a re-armed watcher) delivers "
            "entries that were still settling or arrived in between, instead of skipping them "
            "(default: ~/.local/state/nn-gdocs/watch/<doc>__tab-__from-__to-<recipient>.json)."
        ),
    )
    wt.add_argument(
        "--no-state-file",
        action="store_true",
        help="Start fresh from the live doc on every launch (entries posted while no watch ran are not printed).",
    )
    wt.add_argument(
        "--max-errors",
        type=int,
        default=5,
        help="Exit 1 after this many failed reads in a row (default: 5).",
    )

    # human-edits-watch
    wh = sub.add_parser(
        "human-edits-watch",
        help="Monitor a Google Doc for human answers, comments, replies, suggestions, and prose edits (one JSON line per event).",
        description=(
            "Poll lightweight Drive version metadata + comments delta without spending model tokens, "
            "print nothing when quiet, and emit one JSON line per settled human event "
            "(kind: answer, comment, reply, suggestion, or text). "
            "Exit 0 after emitting with --once or --print-state, 1 after read failure(s), 2 on invalid arguments, 130 on Ctrl-C."
        ),
    )
    wh.add_argument("doc", help="Document ID or URL.")
    wh.add_argument("--tab", help="Optional tab ID or title.")
    wh.add_argument(
        "--ignore-accounts",
        action="append",
        help=(
            "Comma-separated or repeated agent accounts to ignore (configured local nn-gdocs account names, "
            "emails, users/<id>, or name:<display name>). Unknown bare account names are refused. "
            "Defaults to ~/.config/nedsnodes/human-edits-watch.json if present, else all locally configured nn-gdocs accounts."
        ),
    )
    wh.add_argument(
        "--ignore-accounts-file",
        type=Path,
        help="Optional JSON config file listing ignore_accounts / ignore_emails / ignore_display_names.",
    )
    wh.add_argument(
        "--state-file",
        type=Path,
        help=(
            "JSON state file persisting emitted answers and tracked comments across --once, --max-errors, "
            "and restarts (default: ~/.local/state/nn-gdocs/human-edits-watch/<doc_id>.json)."
        ),
    )
    wh.add_argument(
        "--no-state-file",
        action="store_true",
        help="Disable state-file persistence (start fresh from the live doc on every launch).",
    )
    wh.add_argument("--interval", type=float, default=10.0, help="Seconds between lightweight probes (default: 10).")
    wh.add_argument(
        "--quiet-seconds",
        type=float,
        default=60.0,
        help="Seconds of quiet after a human edit before flushing non-answer prose/suggestions or unsettled answers (default: 60).",
    )
    wh.add_argument(
        "--settle-seconds",
        type=float,
        default=180.0,
        help="Seconds of doc-wide quiet after which an Answer: line without a later answer below it settles (default: 180).",
    )
    wh.add_argument(
        "--max-errors",
        type=int,
        default=10,
        help="Exit 1 with a JSON error line after this many consecutive probe/read failures (default: 10).",
    )
    wh.add_argument("--once", action="store_true", help="Exit 0 after the first poll tick that emits event(s).")
    wh.add_argument(
        "--print-state",
        action="store_true",
        help="Print one compact JSON line with current parsed answers and hashes, then exit 0 immediately.",
    )
    wh.add_argument(
        "--include-unsettled",
        action="store_true",
        help="Also emit Answer: edits with settled=false before they settle (default: emit only once settled).",
    )

    # entry-post
    ep = sub.add_parser(
        "entry-post",
        help=(
            "Append a dated addressed entry ([YYYY-MM-DD HH:MM TZ — SENDER → RECIPIENTS]) built from "
            "the clock and active account; refuses empty bodies or body lines starting with a dated header."
        ),
        description=(
            "Append a dated addressed coordination entry built from the system clock and active account, "
            "printing one JSON line. Exit 0 if posted (or dry-run previewed), 1 if target doc/tab not found, "
            "2 on usage, invalid handle/body, auth, or API error."
        ),
    )
    ep.add_argument("doc", help="Document ID or URL.")
    ep.add_argument(
        "text",
        nargs="?",
        default=None,
        help="Entry body text (omit or pass '-' to read body from stdin; body lines must not start with a dated header).",
    )
    ep.add_argument(
        "--to",
        dest="recipients",
        action="append",
        required=True,
        help="Lowercase recipient handle(s), comma-separated or repeated (e.g. --to agy or --to agy,codex).",
    )
    ep.add_argument(
        "--from",
        dest="sender",
        default=None,
        help="Optional lowercase sender handle override for named agents sharing one Docs account (defaults to the signed-in account).",
    )
    ep.add_argument("--tab", help="Optional tab ID or title.")
    ep.add_argument(
        "--all-must-act",
        action="store_true",
        help=(
            "Allow more than 3 recipients: says each of them has work in this entry. Every addressed agent wakes, so without it entry-post refuses more than 3."
        ),
    )
    ep.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the formatted header JSON without appending to the doc.",
    )

    # archive-entries
    ea = sub.add_parser(
        "archive-entries",
        help="Move a coordination doc's old dated entries to archive docs (previews unless --apply).",
        description=(
            "Move a coordination doc's oldest dated entries to the newest archive doc in a folder, titled 'PREFIX YYYY-MM-DD', starting a new "
            "one when it is full. Entries are copied as plain text, read back, and only then deleted from the doc. Stops at the first entry that "
            "is too young, held, the doc's newest, or has a pending suggestion or an open comment. Previews unless --apply. "
            "Exit 0 if done (or nothing to move), 1 if the doc or folder was not found, 2 on usage, auth or API error or if it stopped partway."
        ),
    )
    ea.add_argument("doc", help="Document ID or URL.")
    ea.add_argument("--archive-title-prefix", required=True, help="Archive docs are titled 'PREFIX YYYY-MM-DD', by their first entry's date.")
    ea.add_argument("--folder", help="Folder ID or URL of the archive docs (default: NN_GDOCS_DEFAULT_FOLDER).")
    ea.add_argument("--min-age-hours", type=float, default=DEFAULT_MIN_AGE_HOURS, help="Move only entries older than this (default: %(default)g).")
    ea.add_argument(
        "--hold-header",
        dest="hold_headers",
        action="append",
        default=[],
        help="Keep the entry with this exact [header] and every later one (repeatable).",
    )
    ea.add_argument("--archive-max-chars", type=int, default=DEFAULT_ARCHIVE_MAX_CHARS, help="Start a new archive doc past this size (default: %(default)s).")
    ea.add_argument("--apply", action="store_true", help="Move the entries (default: only print what would move).")

    # export
    ex = sub.add_parser(
        "export",
        help="Export accepted Google Doc content to Markdown (.md).",
        description=(
            "Export accepted Google Doc content to Markdown via Docs API PREVIEW_WITHOUT_SUGGESTIONS "
            "(omitting pending Suggested Edits and comments by default; pass --drive-export for raw Drive Markdown export). "
            "Exit 0 if exported, 1 if doc/tab not found or target exists without overwrite, 2 on error."
        ),
    )
    ex.add_argument("doc", help="Document ID or URL.")
    ex.add_argument("-o", "--output", type=Path, help="Optional destination .md file path.")
    ex.add_argument("--tab", help="Optional tab ID or title (used in default Docs API export).")
    ex.add_argument(
        "--pending-suggestions",
        choices=["exclude", "apply"],
        default="exclude",
        help=(
            "How to handle pending Suggested Edits in Docs API export: "
            "'exclude' (default, PREVIEW_WITHOUT_SUGGESTIONS) exports already-accepted text only; "
            "'apply' (PREVIEW_SUGGESTIONS_ACCEPTED) applies pending suggestions and lists applied_suggestion_ids."
        ),
    )
    ex.add_argument(
        "--drive-export",
        action="store_true",
        help="Use legacy Drive API text/markdown export instead of Docs API export (incompatible with --tab or --pending-suggestions apply).",
    )
    ex.add_argument(
        "--unescape",
        action="store_true",
        help="With --drive-export, strip Google Markdown export backslash escapes (\\--, \\~/, \\_, \\#, etc.) in prose.",
    )

    # create
    cr = sub.add_parser(
        "create",
        help="Create a new Google Doc in a shared folder.",
        description="Create a new Google Doc. Exit 0 if created, 1 if folder not found, 2 on error.",
    )
    cr.add_argument("--title", required=True, help="Document title.")
    cr.add_argument("--folder", help="Folder ID or URL (defaults to NN_GDOCS_DEFAULT_FOLDER).")
    cr.add_argument("--from-md", type=Path, help="Optional Markdown file to import with formatting & links.")
    cr.add_argument(
        "--no-pageless",
        action="store_true",
        help="Keep default Google Docs Pages mode instead of enabling Pageless + wide tables.",
    )

    # suggest-replace / edit-replace
    for name, mode_desc in [
        ("suggest-replace", "Submit a native Suggested Edit replacing text."),
        ("edit-replace", "Replace live text directly (a Suggested Edit on a #suggest doc unless --mode edit)."),
    ]:
        rp = sub.add_parser(
            name,
            help=mode_desc,
            description=f"{mode_desc} Exit 0 if applied, 1 if doc/tab/text not found, 2 on error.",
        )
        rp.add_argument("doc", help="Document ID or URL.")
        rp.add_argument("--find", required=True, help="Exact substring to replace.")
        rp.add_argument("--replace", required=True, help="Replacement text.")
        rp.add_argument("--occurrence", type=int, default=1, help="1-based occurrence (default: 1).")
        rp.add_argument("--tab", help="Optional tab ID or title.")
        if name == "edit-replace":
            rp.add_argument(
                "--mode",
                choices=("auto", "edit"),
                default="auto",
                help="auto (default): a Suggested Edit if the doc's header carries #suggest, else a direct edit. edit: always direct; only for a direct edit the user approved on a #suggest doc.",
            )
        rp.add_argument(
            "--no-preserve-link",
            action="store_true",
            help="Do not preserve an existing hyperlink when replacing uniformly linked text.",
        )
        rp.add_argument(
            "--dry-run",
            action="store_true",
            help="Validate inputs and preview the edit (including any #last-edit stamp) without modifying the doc.",
        )

    # suggest-insert / edit-insert
    for name, mode_desc in [
        ("suggest-insert", "Submit a native Suggested Insertion after anchor text."),
        ("edit-insert", "Insert text after anchor text directly (a Suggested Edit on a #suggest doc unless --mode edit)."),
    ]:
        ins = sub.add_parser(
            name,
            help=mode_desc,
            description=f"{mode_desc} Exit 0 if applied, 1 if doc/tab/anchor not found, 2 on error.",
        )
        ins.add_argument("doc", help="Document ID or URL.")
        ins.add_argument("--after", required=True, help="Exact substring to insert after.")
        ins.add_argument("--text", required=True, help="Text to insert.")
        ins.add_argument("--occurrence", type=int, default=1, help="1-based occurrence (default: 1).")
        ins.add_argument("--tab", help="Optional tab ID or title.")
        if name == "edit-insert":
            ins.add_argument(
                "--mode",
                choices=("auto", "edit"),
                default="auto",
                help="auto (default): a Suggested Edit if the doc's header carries #suggest, else a direct edit. edit: always direct; only for a direct edit the user approved on a #suggest doc.",
            )
        ins.add_argument(
            "--dry-run",
            action="store_true",
            help="Validate inputs and preview the insertion (including any #last-edit stamp) without modifying the doc.",
        )

    # edit-append
    ap = sub.add_parser(
        "edit-append",
        help="Append text to the end of a doc/tab.",
        description="Append text to a doc/tab. Exit 0 if appended, 1 if doc/tab not found, 2 on error.",
    )
    ap.add_argument("doc", help="Document ID or URL.")
    ap.add_argument("--text", required=True, help="Text to append.")
    ap.add_argument("--suggest", action="store_true", help="Append as a Suggested Edit instead of live edit.")
    ap.add_argument("--tab", help="Optional tab ID or title.")
    ap.add_argument(
        "--mode",
        choices=("auto", "edit"),
        default="auto",
        help="auto (default): a Suggested Edit if the doc's header carries #suggest, else a direct edit. edit: always direct; only for a direct edit the user approved on a #suggest doc.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and preview the append (including any #last-edit stamp) without modifying the doc.",
    )

    # edit-replace-all
    ra = sub.add_parser(
        "edit-replace-all",
        help="Replace an entire working doc/tab body in one live edit (requires --expected-revision-id).",
        description=(
            "Replace body below the first horizontal rule in one live edit. "
            "Requires --expected-revision-id from a recent read and pins the batchUpdate with requiredRevisionId. "
            "Also runs Drive revisions.list as an extra sole-editor check (note: Drive merges Google Docs revisions, "
            "so that check can miss recent edits by others and is not a safety guarantee on its own). "
            "Exit 0 if replaced, 1 if refused or revision/target conflict, 2 on error."
        ),
    )
    ra.add_argument("doc", help="Document ID or URL.")
    ra_src = ra.add_mutually_exclusive_group(required=True)
    ra_src.add_argument("--text", help="Full replacement text.")
    ra_src.add_argument("--from-md", type=Path, help="Read replacement Markdown from a local file.")
    ra.add_argument(
        "--expected-revision-id",
        required=True,
        help="Required revision ID from a recent read; pinned via writeControl.requiredRevisionId so any concurrent edit fails cleanly.",
    )
    ra.add_argument("--tab", help="Optional tab ID or title.")
    ra.add_argument(
        "--dry-run",
        action="store_true",
        help="Run sole-editor/revision checks and preview the replace-all (including any #last-edit stamp) without modifying the doc.",
    )

    # change-list-apply
    ca = sub.add_parser(
        "change-list-apply",
        help="Apply a batch of replace/insert/append/comment/reply changes in one read, one pinned write, and one verify.",
        description=(
            "Apply a JSON list of changes to one doc: read once, locate every change, write them all in one batchUpdate "
            "pinned to that read, then re-read to confirm each text change. Changes that can't be placed safely are refused "
            'and listed; the rest are applied. A change list may span docs: give each change a "doc" field (one write per doc). Exit 0 if every change was applied (or would be, with --dry-run), '
            "1 if any change was refused or the doc kept changing under the write, 2 on error. "
            'Change objects: {"op": "replace", "find": T, "text": NEW, "occurrence": N?} (NEW "" deletes), '
            '{"op": "insert_after", "find": T, "text": NEW}, {"op": "append", "text": NEW}, '
            '{"op": "comment", "find": T, "text": COMMENT}, {"op": "reply", "comment_id" or "suggestion_id": ID, "text": REPLY, "resolve": true?}, '
            '{"op": "table_row_insert", "find": TEXT_IN_A_ROW, "cells": [CELL, ...]}, '
            '{"op": "table_cell_set", "row_key": FIRST_CELL, "column": HEADER, "text": NEW, "expect": OLD} (refused unless the cell reads OLD).'
        ),
    )
    ca.add_argument("doc", nargs="?", help='Document ID or URL for every change that has no "doc" field of its own.')
    ca.add_argument("--changes", required=True, help="Path to a JSON file holding the list of changes, or - to read it from stdin.")
    ca.add_argument(
        "--mode",
        choices=("auto", "edit", "suggest"),
        default="auto",
        help="auto (default): Suggested Edits if the doc's header line carries #suggest, else direct edits.",
    )
    ca.add_argument("--tab", help="Optional tab ID or title.")
    ca.add_argument(
        "--dry-run",
        action="store_true",
        help="Read and plan every change, report what would happen, write nothing. Rarely needed: a real run writes only the changes it can place, so fix and resend the refused ones; dry-run when the changes must land all together.",
    )

    # edit-link
    lk = sub.add_parser(
        "edit-link",
        help="Turn an existing text span into a clickable hyperlink.",
        description="Turn an existing text span into a hyperlink. Exit 0 if linked, 1 if doc/tab/text not found, 2 on error.",
    )
    lk.add_argument("doc", help="Document ID or URL.")
    lk.add_argument("--text", required=True, help="Exact text to hyperlink.")
    lk.add_argument("--url", required=True, help="Target URL.")
    lk.add_argument("--occurrence", type=int, default=1, help="1-based occurrence (default: 1).")
    lk.add_argument("--tab", help="Optional tab ID or title.")
    lk.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and preview the hyperlink (including any #last-edit stamp) without modifying the doc.",
    )

    # format-tables
    ft = sub.add_parser(
        "format-tables",
        help="Resize all tables in one tab (default: first tab) to consistent content-fit widths.",
        description=(
            "Resize all tables in one tab to consistent content-fit widths. "
            "Exit 0 if formatted (or unchanged / dry-run), 1 if doc/tab not found or revision conflict, 2 on error."
        ),
    )
    ft.add_argument("doc", help="Document ID or URL.")
    ft.add_argument("--tab", help="Optional tab ID or title (defaults to the first tab).")
    ft.add_argument(
        "--target-width",
        type=float,
        default=None,
        help=f"Target total table width in points (default: {DEFAULT_TARGET_TABLE_WIDTH_PT:g} for Pageless, or page width minus margins with --no-pageless).",
    )
    ft.add_argument(
        "--min-col",
        type=float,
        default=75.0,
        help="Minimum column width in points (default: 75).",
    )
    ft.add_argument(
        "--max-label-col",
        type=float,
        default=245.0,
        help="Maximum tight-fit width for short/label columns in points (default: 245).",
    )
    ft.add_argument(
        "--expected-revision-id",
        help="Fail cleanly if the document revision changed since this revision ID (e.g. from --dry-run).",
    )
    ft.add_argument(
        "--no-pageless",
        action="store_true",
        help="Keep existing page mode (using printable page width by default) and only update table column widths.",
    )
    ft.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan widths and warnings without modifying the Google Doc.",
    )

    # comment
    cm = sub.add_parser(
        "comment",
        help="Add a native text-anchored inline comment.",
        description="Add a native text-anchored inline comment. Exit 0 if added, 1 if doc/tab/quote not found, 2 on error.",
    )
    cm.add_argument("doc", help="Document ID or URL.")
    cm.add_argument("--quote", required=True, help="Exact text in doc to highlight and anchor to.")
    cm.add_argument("--text", required=True, help="Comment body.")
    cm.add_argument("--occurrence", type=int, default=1, help="1-based occurrence (default: 1).")
    cm.add_argument("--assignee", help="Optional email address to assign the comment to.")
    cm.add_argument("--tab", help="Optional tab ID or title.")

    # reply
    ry = sub.add_parser(
        "reply",
        help="Reply to (or resolve/reopen) an existing comment or suggestion thread.",
        description="Reply to a comment or suggestion thread. Exit 0 if posted, 1 if doc/thread not found, 2 on error.",
    )
    ry.add_argument("doc", help="Document ID or URL.")
    thread_group = ry.add_mutually_exclusive_group(required=True)
    thread_group.add_argument("--comment-id", help="Comment thread ID.")
    thread_group.add_argument("--suggestion-id", help="Suggestion thread ID.")
    ry.add_argument("--text", required=True, help="Reply body.")
    ry.add_argument("--resolve", action="store_true", help="Resolve the thread with this reply.")
    ry.add_argument("--reopen", action="store_true", help="Reopen the thread with this reply.")
    ry.add_argument("--assignee", help="Optional email address to reassign the thread to.")

    # rename
    rn = sub.add_parser(
        "rename",
        help="Rename a doc in Drive (its title only).",
        description=(
            "Rename one Drive file; the doc's body is untouched. With --expect-title, refuses unless the current "
            "title is exactly OLD. A doc already titled NEW reports renamed with changed false. Refuses a trashed "
            "file or one Drive says you cannot rename. "
            "Exit 0 if renamed (or would be, with --dry-run), 1 if refused or not found, 2 on error."
        ),
    )
    rn.add_argument("doc", help="Document ID or URL.")
    rn.add_argument("--title", required=True, metavar="NEW", help="The new title.")
    rn.add_argument("--expect-title", metavar="OLD", help="The doc's exact current title; refuse if it differs.")
    rn.add_argument("--dry-run", action="store_true", help="Run every check and report, without renaming.")

    # trash
    tr = sub.add_parser(
        "trash",
        help="Move a doc you created, and only you have edited, to Drive Trash (restorable for 30 days).",
        description=(
            "Move one doc to Drive Trash. Refuses unless the calling account owns it, created it and is its only "
            "editor in Drive's revision history, and it is in My Drive (not a shared drive). Drive keeps trashed "
            "files restorable for 30 days. Inside the NN folder (NN_GDOCS_DEFAULT_FOLDER; refused if unset), at any depth, it also refuses unless the title starts "
            "with 'NN Test \u2014' or '[EXP COPY]', unless the user approved the trash (--approved-by-user with --expect-title). "
            "A doc of yours already in the trash reports trashed with changed false. "
            "Exit 0 if trashed (or would be, with --dry-run), 1 if refused or not found, 2 on error."
        ),
    )
    tr.add_argument("doc", help="Document ID or URL.")
    tr.add_argument("--dry-run", action="store_true", help="Run every check and report, without trashing.")
    tr.add_argument(
        "--approved-by-user",
        metavar="QUOTE",
        help=(
            "The user's words approving this trash, quoted. With --expect-title, trashes a doc in the NN folder "
            "that the user approved: the doc must still be yours and in My Drive, the title must match exactly, "
            "the throwaway-title and sole-editor rules are skipped, and the trash is logged to "
            "~/.local/state/nn-gdocs/trash-approved-by-user.jsonl first."
        ),
    )
    tr.add_argument("--expect-title", metavar="TITLE", help="The doc's exact current title; required with --approved-by-user.")

    acc = sub.add_parser(
        "accept-suggestion",
        help="Accept agents' pending suggestions via Google Docs API acceptSuggestion.",
        description=(
            "Accept one or more pending suggestions, all or none, pinned to one read. Refused (exit 1) on a #suggest doc, "
            "where only the user accepts, and when any suggestion isn't pending or wasn't made by an agent account. "
            "Agent accounts are the ones human-edits-watch ignores: ~/.config/nedsnodes/human-edits-watch.json "
            "(ignore_display_names, ignore_user_ids, ...) if present, else every locally configured nn-gdocs account."
        ),
    )
    acc.add_argument("doc", help="Document ID or URL.")
    acc.add_argument("--suggestion-id", required=True, action="append", dest="suggestion_ids", help="Suggestion ID (e.g. suggest.abc123); repeat for several.")
    acc.add_argument("--dry-run", action="store_true", help="Run every check without accepting.")

    # reject-suggestion / delete-suggestion
    for name, desc in [
        ("reject-suggestion", "Reject a pending suggestion via Google Docs API rejectSuggestion."),
        ("delete-suggestion", "Delete your own pending suggestion via Google Docs API deleteSuggestion."),
    ]:
        sp = sub.add_parser(
            name,
            help=desc,
            description=f"{desc} Exit 0 if applied, 1 if doc/suggestion not found, 2 on error.",
        )
        sp.add_argument("doc", help="Document ID or URL.")
        sp.add_argument("--suggestion-id", required=True, help="Suggestion ID (e.g. suggest.abc123).")

    return parser


def _dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.command == "auth":
        if args.auth_cmd == "login":
            saved = login(args.agent_name, open_browser=not args.no_browser)
            with GoogleDocsClient(account=args.agent_name) as client:
                who = client.whoami()
            _print_json(_with_output_state({"saved_token": str(saved), **who}))
            return 0
        if args.auth_cmd == "list":
            _print_json(
                {
                    "output_state": "ok",
                    "client_secret": str(client_secret_path()),
                    "client_secret_exists": client_secret_path().exists(),
                    "accounts": list_accounts(),
                }
            )
            return 0
        if args.auth_cmd == "whoami":
            with GoogleDocsClient(account=args.account) as client:
                _print_json(_with_output_state(client.whoami()))
            return 0
        if args.auth_cmd == "status":
            return _run_auth_status(args.account)

    if args.command == "watch":
        return _run_watch(args)
    if args.command == "human-edits-watch":
        return _run_human_edits_watch(args)
    if args.command == "entry-post":
        return _run_entry_post(args)

    with GoogleDocsClient(account=args.account) as client:
        if args.command == "list-folder":
            folder = _default_folder(args.folder)
            if not folder:
                parser.error("Pass a folder ID/URL or set NN_GDOCS_DEFAULT_FOLDER.")
            files = client.list_folder(folder)
            _print_json({"output_state": "ok", "folder_id": folder, "files": files})
        elif args.command == "check-table-widths":
            folder = _default_folder(args.folder)
            if not folder:
                parser.error("Pass a folder ID/URL or set NN_GDOCS_DEFAULT_FOLDER.")
            report = check_table_widths(client, folder, max_width_pt=args.max_width)
            _print_json({"folder_id": folder, **report})
            return 0 if report["output_state"] == "ok" else 1
        elif args.command == "read":
            doc_ref, from_title = client.resolve_doc_title(args.doc, _default_folder(None))
            result = add_threads_awaiting_agent(client.read_doc(doc_ref, tab_id=args.tab))
            trim_args = {
                "include_comments": args.include_comments,
                "include_suggestions": args.include_suggestions,
                "include_links": args.include_links,
                "section": args.section,
                "outline_only": args.outline_only,
                "tail_chars": args.tail_chars,
            }
            if any(v is not None and v is not False for v in trim_args.values()):
                result = trim_doc_read(result, **trim_args)
            if from_title:
                result = {**result, "resolved_from_title": from_title}
            _print_json(_with_output_state(result))
        elif args.command == "probe-doc":
            _print_json(
                _with_output_state(
                    client.probe_doc(
                        args.doc,
                        since_modified_time=args.since_modified_time,
                        include_comments=args.include_comments,
                    )
                )
            )
        elif args.command == "export":
            _print_json(
                _with_output_state(
                    client.export_markdown(
                        args.doc,
                        output_path=args.output,
                        unescape=args.unescape,
                        tab_id=args.tab,
                        drive_export=args.drive_export,
                        pending_suggestions=args.pending_suggestions,
                    )
                )
            )
        elif args.command == "create":
            md = args.from_md.read_text(encoding="utf-8") if args.from_md else None
            _print_json(
                _with_output_state(
                    client.create_doc(
                        args.title,
                        folder_id_or_url=_default_folder(args.folder),
                        markdown=md,
                        pageless=not args.no_pageless,
                    )
                )
            )
        elif args.command in ("suggest-replace", "edit-replace"):
            mode = "SUGGEST" if args.command == "suggest-replace" else _edit_write_mode(args.mode)
            res = client.replace_text(
                args.doc,
                find=args.find,
                replace=args.replace,
                write_mode=mode,
                occurrence=args.occurrence,
                tab_id=args.tab,
                preserve_link=not args.no_preserve_link,
                dry_run=args.dry_run,
            )
            _print_json(_with_output_state(res.model_dump()))
        elif args.command in ("suggest-insert", "edit-insert"):
            mode = "SUGGEST" if args.command == "suggest-insert" else _edit_write_mode(args.mode)
            res = client.insert_after(
                args.doc,
                after=args.after,
                text=args.text,
                write_mode=mode,
                occurrence=args.occurrence,
                tab_id=args.tab,
                dry_run=args.dry_run,
            )
            _print_json(_with_output_state(res.model_dump()))
        elif args.command == "edit-append":
            res = client.append_text(
                args.doc,
                text=args.text,
                write_mode="SUGGEST" if args.suggest else _edit_write_mode(args.mode),
                tab_id=args.tab,
                dry_run=args.dry_run,
            )
            _print_json(_with_output_state(res.model_dump()))
        elif args.command == "edit-replace-all":
            new_text = args.from_md.read_text(encoding="utf-8") if args.from_md else args.text
            res = client.replace_all(
                args.doc,
                text=new_text,
                expected_revision_id=args.expected_revision_id,
                tab_id=args.tab,
                dry_run=args.dry_run,
            )
            _print_json(_with_output_state(res.model_dump()))
        elif args.command == "change-list-apply":
            raw_json = sys.stdin.read() if args.changes == "-" else Path(args.changes).read_text(encoding="utf-8")
            try:
                changes = json.loads(raw_json)
            except json.JSONDecodeError as exc:
                parser.error(f"--changes is not valid JSON ({exc.msg} at line {exc.lineno}); pass a JSON list of change objects.")
            out = apply_change_list(client, changes, default_doc=args.doc, mode=args.mode, tab_id=args.tab, dry_run=args.dry_run)
            _print_json(out)
            return {"applied": 0, "error": 2}.get(out["output_state"], 1)
        elif args.command == "edit-link":
            res = client.link_text(
                args.doc,
                text=args.text,
                url=args.url,
                occurrence=args.occurrence,
                tab_id=args.tab,
                dry_run=args.dry_run,
            )
            _print_json(_with_output_state(res.model_dump()))
        elif args.command == "format-tables":
            _print_json(
                _with_output_state(
                    client.format_tables(
                        args.doc,
                        tab_id=args.tab,
                        target_width_pt=args.target_width,
                        min_col_pt=args.min_col,
                        max_label_col_pt=args.max_label_col,
                        expected_revision_id=args.expected_revision_id,
                        pageless=not args.no_pageless,
                        dry_run=args.dry_run,
                    )
                )
            )
        elif args.command == "comment":
            res = client.comment(
                args.doc,
                quote=args.quote,
                text=args.text,
                occurrence=args.occurrence,
                assignee=args.assignee,
                tab_id=args.tab,
            )
            _print_json(_with_output_state(res.model_dump()))
        elif args.command == "reply":
            res = client.reply(
                args.doc,
                comment_id=args.comment_id,
                suggestion_id=args.suggestion_id,
                text=args.text,
                resolve=args.resolve,
                reopen=args.reopen,
                assignee=args.assignee,
            )
            _print_json(_with_output_state(res.model_dump()))
        elif args.command == "rename":
            _print_json(client.rename_doc(args.doc, title=args.title, expect_title=args.expect_title, dry_run=args.dry_run))
        elif args.command == "archive-entries":
            folder = _default_folder(args.folder)
            if not folder:
                parser.error("Pass --folder or set NN_GDOCS_DEFAULT_FOLDER.")
            _print_json(
                archive_entries(
                    client,
                    args.doc,
                    folder=folder,
                    title_prefix=args.archive_title_prefix,
                    min_age_hours=args.min_age_hours,
                    hold_headers=args.hold_headers,
                    archive_max_chars=args.archive_max_chars,
                    apply=args.apply,
                )
            )
        elif args.command == "trash":
            if (args.approved_by_user is None) != (args.expect_title is None):
                parser.error("--approved-by-user and --expect-title go together.")
            _print_json(client.trash_doc(args.doc, dry_run=args.dry_run, approved_by_user=args.approved_by_user, expect_title=args.expect_title))
        elif args.command == "accept-suggestion":
            res = client.accept_suggestions(args.doc, suggestion_ids=args.suggestion_ids, is_agent=agent_account_matcher().matches, dry_run=args.dry_run)
            _print_json(_with_output_state(res.model_dump()))
        elif args.command == "reject-suggestion":
            res = client.reject_suggestion(args.doc, suggestion_id=args.suggestion_id)
            _print_json(_with_output_state(res.model_dump()))
        elif args.command == "delete-suggestion":
            res = client.delete_suggestion(args.doc, suggestion_id=args.suggestion_id)
            _print_json(_with_output_state(res.model_dump()))
    return 0


def run_nn_gdocs_cli(argv: list[str] | None = None) -> int:
    parser = build_parser()
    # Let argparse SystemExit (--help -> 0, usage errors -> 2 with empty stdout) pass through.
    args = parser.parse_args(argv)
    compact = args.command in {"entry-post", "human-edits-watch"}
    try:
        return _dispatch(args, parser)
    except (TargetNotFoundError, ApiNotFoundError) as exc:
        msg = _one_line(exc)
        print(f"{_TOOL_NAME}: {msg}", file=sys.stderr)
        _print_json({"output_state": "not_found", "reasons": [msg]}, compact=compact)
        return 1
    except RevisionConflictError as exc:
        msg = _one_line(exc)
        print(f"{_TOOL_NAME}: {msg}", file=sys.stderr)
        _print_json({"output_state": "conflict", "reasons": [msg]}, compact=compact)
        return 1
    except (SoleEditorRefusedError, RenameRefusedError, SuggestionAcceptRefusedError, ExportTargetExistsError) as exc:
        msg = _one_line(exc)
        print(f"{_TOOL_NAME}: {msg}", file=sys.stderr)
        _print_json({"output_state": "refused", "reasons": [msg]}, compact=compact)
        return 1
    except Exception as exc:  # noqa: BLE001 - required top-level CLI catch (JSON error + exit 2)
        msg = _one_line(exc)
        print(f"{_TOOL_NAME}: {msg}", file=sys.stderr)
        _print_json({"output_state": "error", "reasons": [msg]}, compact=compact)
        return 2


if __name__ == "__main__":
    sys.exit(run_nn_gdocs_cli())
