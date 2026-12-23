# nn-gdocs

Shared Python **CLI + MCP server** for Google Docs collaboration across **Antigravity**, **Claude Code**, and **Codex**, built directly on Google Docs API v1 and Google Drive API v3:

- **Native Suggested Edits** (`writeControl.writeMode = "SUGGEST"`)
- **Inline text-anchored comments** (`insertComment` with exact UTF-16 ranges & concurrency checks)
- **Comment & suggestion thread replies / resolution** (`addCommentReply` with `commentId` or `suggestionId`)
- **Direct edits, clickable hyperlinks & Markdown doc creation** (`writeMode = "EDIT"`, Drive v3 `text/markdown` upload)
- **Markdown export** (`gdocs_export_md` / `nn-gdocs export` via Drive v3 `text/markdown` export; 10 MB Drive export limit; uploads >5 MB require resumable upload)
- **Per-agent Gmail identities** (each agent pins its own `NN_GDOCS_ACCOUNT` in its MCP config)

---

## 1. One-Time Google Cloud Setup (Long-Lived Tokens, \$0)

> **Why per-agent Gmail OAuth instead of Service Accounts?** Google Cloud Service Accounts display raw `...@<project>.iam.gserviceaccount.com` robot identities on Google Docs comments and Suggested Edits. Using dedicated free Gmail accounts gives each agent a clean display name and avatar at \$0 cost.

1. Create (or select) a Google Cloud project in [Google Cloud Console](https://console.cloud.google.com/).
2. Enable both **Google Docs API** and **Google Drive API**.
3. Configure **Google Auth Platform → Branding**:
   - Fill in **App name**, **User support email**, **Application home page**, **Application privacy policy link**, and **Authorized domains**.
   - Leave **App logo** empty (uploading a logo triggers Google verification).
4. Under **Google Auth Platform → Audience**, choose **External** and click **Publish app** to switch from *Testing* to **In production** (do **not** submit for Google verification):
   - **Why:** External apps left in *Testing* forcibly expire OAuth refresh tokens after **7 days**. Switching to **In production (unverified)** is free (\$0), supports up to 100 users, and makes newly minted refresh tokens **long-lived** (valid indefinitely unless unused for 6 months, revoked, or exceeding Google's 100-token per-client limit).
   - **Important:** Any token minted *before* clicking **Publish app** still expires after 7 days—re-run `nn-gdocs auth login <agent>` once per agent after publishing (click **Advanced → Go to \<App Name\> (unsafe) → Continue** on the unverified interstitial).
5. Under **Google Auth Platform → Clients**, create a **Desktop app** OAuth 2.0 client, download its JSON, and save it with private permissions:
   ```bash
   mkdir -p -m 700 ~/.config/nn-gdocs
   mv ~/Downloads/client_secret_*.json ~/.config/nn-gdocs/client_secret.json
   chmod 600 ~/.config/nn-gdocs/client_secret.json
   ```
6. Create a shared Google Drive folder for your docs and share it with each agent's Gmail as **Editor** (or **Commenter** if you want Google Drive itself to prevent direct edits; note that Google omits `revisionId` on `documents.get` for Commenter-only accounts, so their anchored comments cannot use `requiredRevisionId` optimistic locking against concurrent edits).

---

## 2. Install & Authenticate Each Agent Once

If this repo sits on a shared network volume (e.g., SMB between macOS and Linux), keep the Python virtualenv on local disk via `UV_PROJECT_ENVIRONMENT` so OS-specific wheels never collide and MCP startup stays instant:

```bash
cd /path/to/nn-gdocs
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/nn-gdocs-venv"
uv sync

# Sign in each agent's Gmail once (choose the matching Gmail account in the browser):
"$UV_PROJECT_ENVIRONMENT/bin/nn-gdocs" auth login agy
"$UV_PROJECT_ENVIRONMENT/bin/nn-gdocs" auth login claude
"$UV_PROJECT_ENVIRONMENT/bin/nn-gdocs" auth login codex

# Verify all tokens refresh cleanly and authenticate:
"$UV_PROJECT_ENVIRONMENT/bin/nn-gdocs" auth status
```

### After Pulling a Change That Renames Modules or Entry Points

The installed `nn-gdocs` and `nn-gdocs-mcp` commands are small scripts that import a fixed module path. After pulling a change that renames modules, both fail with `ModuleNotFoundError` until the package is reinstalled. Running MCP servers keep working until they restart, so the failure can show up later and look unrelated. On every machine with a venv:

```bash
cd /path/to/nn-gdocs
UV_PROJECT_ENVIRONMENT="$HOME/.local/share/nn-gdocs-venv" uv sync --reinstall-package nn-gdocs
"$HOME/.local/share/nn-gdocs-venv/bin/nn-gdocs" auth status
```

Then restart each agent's nn-gdocs MCP server (or the agent session) and confirm `gdocs_whoami` works.

### Headless Linux Server Setup (No Browser Needed)
OAuth token JSON files are OS-independent. On a headless Linux server:
1. Create a local Linux virtualenv using `UV_PROJECT_ENVIRONMENT="$HOME/.local/share/nn-gdocs-venv" uv sync`.
2. Either:
   - **One-time copy from desktop:** Copy `~/.config/nn-gdocs/` to the server and enforce `chmod 700 ~/.config/nn-gdocs ~/.config/nn-gdocs/tokens` and `chmod 600 ~/.config/nn-gdocs/client_secret.json ~/.config/nn-gdocs/tokens/*.json`.
   - **Shared config store:** Place `client_secret.json` and `tokens/` in a private, non-git directory (`0700` dirs / `0600` files) accessible to both machines, and set `NN_GDOCS_CONFIG_DIR` in your shell **and** in each agent's MCP `env` block below. Token refreshes write atomically with per-account locking.
   - **Trust boundary note:** Any process that can read a shared `NN_GDOCS_CONFIG_DIR` can access every agent token stored in it. If you want strict OS-level separation between agents, give each agent its own `NN_GDOCS_CONFIG_DIR`.

---

## 3. Wire Into Antigravity, Claude Code, and Codex

Each agent runs the same local MCP server binary, locked to its own Gmail identity via `NN_GDOCS_ACCOUNT` (and defaulting folder listing / doc creation to `NN_GDOCS_DEFAULT_FOLDER`). Optional env vars:
- `NN_GDOCS_CONFIG_DIR`: custom config/token directory (default `~/.config/nn-gdocs`).
- `NN_GDOCS_EXPORT_DIR`: enables writing exported Markdown files over MCP strictly inside this directory (when unset, `gdocs_export_md` returns Markdown inline only).

### Antigravity (`~/.gemini/config/mcp_config.json`)
```json
{
  "mcpServers": {
    "nn-gdocs": {
      "command": "/path/to/nn-gdocs-venv/bin/nn-gdocs-mcp",
      "env": {
        "NN_GDOCS_ACCOUNT": "agy",
        "NN_GDOCS_DEFAULT_FOLDER": "<YOUR_SHARED_FOLDER_ID>"
      }
    }
  }
}
```

### Claude Code (user scope)
```bash
claude mcp add -s user nn-gdocs \
  -e NN_GDOCS_ACCOUNT=claude \
  -e NN_GDOCS_DEFAULT_FOLDER=<YOUR_SHARED_FOLDER_ID> \
  -- /path/to/nn-gdocs-venv/bin/nn-gdocs-mcp
```

### Codex (`~/.codex/config.toml`)
```toml
[mcp_servers.nn-gdocs]
command = "/path/to/nn-gdocs-venv/bin/nn-gdocs-mcp"
args = []
enabled = true

[mcp_servers.nn-gdocs.env]
NN_GDOCS_ACCOUNT = "codex"
NN_GDOCS_DEFAULT_FOLDER = "<YOUR_SHARED_FOLDER_ID>"

# Required for headless `codex exec` (`approval = "never"`). Approve only the
# non-destructive read/comment/suggest tools so direct live edits stay gated:
[mcp_servers.nn-gdocs.tools.gdocs_whoami]
approval_mode = "approve"
[mcp_servers.nn-gdocs.tools.gdocs_list_folder]
approval_mode = "approve"
[mcp_servers.nn-gdocs.tools.gdocs_read]
approval_mode = "approve"
[mcp_servers.nn-gdocs.tools.gdocs_probe_doc]
approval_mode = "approve"
[mcp_servers.nn-gdocs.tools.gdocs_export_md]
approval_mode = "approve"
[mcp_servers.nn-gdocs.tools.gdocs_comment]
approval_mode = "approve"
[mcp_servers.nn-gdocs.tools.gdocs_reply]
approval_mode = "approve"
[mcp_servers.nn-gdocs.tools.gdocs_suggest_replace]
approval_mode = "approve"
[mcp_servers.nn-gdocs.tools.gdocs_suggest_insert]
approval_mode = "approve"
```

---

### MCP reads are trimmed to save agent context

Whatever an MCP tool returns stays in the agent's context for the rest of the session, so `gdocs_read` returns the doc's text (pending suggestions inline) plus `counts` of open comments, open suggestion threads and inline suggestion ranges, and `threads_awaiting_agent`, and nothing else by default. `threads_awaiting_agent` lists every open comment or suggestion thread in the whole doc whose last message is from a person: its `kind`, `id`, the text it is `on`, `last_message`, `author` and `time`. The CLI's `read` prints it too, above the text. When a count is nonzero and you'll act on the doc, read again with `include_comments=true` and/or `include_suggestions=true` (open threads only); `include_links=true` adds link targets. Narrow the text with `section` (words from a heading), `outline_only` or `tail_chars`. Measured 2026-12-08: NN Glossary went from 151 KB to 21 KB by default, and 1 KB as an outline. `gdocs_probe_doc` (CLI `probe-doc`) runs a lightweight Drive metadata probe (`version`, `modified_time`, `last_modifying_user`), fetching comments only when `since_modified_time` or `include_comments=true` is passed. `gdocs_list_folder` returns `{"output_state": "ok", "folder_id": "...", "files": [...]}` for the folder and every folder below it, where each item in `files` holds `id`, `name`, `folder` (its path below the listed folder) and `modifiedTime` unless `include_links=true`. The CLI's `read` still prints the full result.

## 4. CLI Quick Reference

```bash
# Check token refreshability & identity across all saved accounts (or one with -a):
nn-gdocs auth status
nn-gdocs -a agy auth status

# Browse shared folder:
nn-gdocs -a agy list-folder <FOLDER_ID>

# Read doc (text, clickable links, inline suggestions, comments, suggestion threads):
nn-gdocs -a agy read <DOC_ID>

# Lightweight Drive version/author probe (omits comments unless --since-modified-time or --include-comments is passed):
nn-gdocs -a agy probe-doc <DOC_ID>

# Export accepted Google Doc content to Markdown (.md) via Docs API PREVIEW_WITHOUT_SUGGESTIONS (pass --drive-export --unescape for legacy Drive export):
nn-gdocs -a agy export <DOC_ID> --output docs/my-doc.md

# Apply a whole change list in one call (one read, one write pinned to it, one verify); prefer this over
# several single edit/suggest/comment/reply calls. Edits or suggests by the doc's #edit/#suggest header tag:
nn-gdocs -a agy change-list-apply <DOC_ID> --changes changes.json
#   changes.json: [{"op": "replace", "find": "old", "text": "new"}, {"op": "insert_after", "find": "x", "text": " y"},
#                  {"op": "append", "text": "..."}, {"op": "comment", "find": "x", "text": "why?"},
#                  {"op": "reply", "comment_id": "<ID>", "text": "done", "resolve": true}]
#   A change may carry its own "doc"; a missing, repeated (without "occurrence") or suggestion-touching anchor
#   is refused and listed while the rest apply; each applied text change returns its edited paragraph.
#   Add a table row below the row holding some text: {"op": "table_row_insert", "find": "alpha", "cells": ["a", "b"]}
#   Set one cell by row key and column header, only if it still reads "expect" (a claim lock):
#   {"op": "table_cell_set", "row_key": "task-a", "column": "Owner", "expect": "unclaimed", "text": "tools-manager"}

# Propose a native green-bracket Suggested Edit:
nn-gdocs -a agy suggest-replace <DOC_ID> --find "old phrase" --replace "better phrase"

# Add a native text-anchored inline comment:
nn-gdocs -a agy comment <DOC_ID> --quote "exact phrase in doc" --text "Should we tighten this?"

# Reply to (or resolve) a comment or suggestion thread:
nn-gdocs -a agy reply <DOC_ID> --comment-id <COMMENT_ID> --text "Looks good!" --resolve
nn-gdocs -a agy reply <DOC_ID> --suggestion-id <SUGGESTION_ID> --text "Accepting this wording."

# Edit + clickable link (edit-replace, edit-insert and edit-append make a Suggested Edit on a #suggest doc unless --mode edit; edit-link always edits directly):
nn-gdocs -a agy edit-replace <DOC_ID> --find "TBD" --replace "[NN Naming Rules](https://docs.google.com/document/d/.../edit)"
nn-gdocs -a agy edit-link <DOC_ID> --text "NN Naming Rules" --url "https://docs.google.com/document/d/.../edit"

# Reject or delete your own bad/stale pending suggestion:
nn-gdocs -a agy reject-suggestion <DOC_ID> --suggestion-id <SUGGESTION_ID>
nn-gdocs -a agy delete-suggestion <DOC_ID> --suggestion-id <SUGGESTION_ID>

# Create a new doc (Pageless + best-fit wide tables by default; pass --no-pageless for Pages mode):
nn-gdocs -a agy create --title "My Doc" --from-md draft.md

# Resize all tables in the first tab (or --tab TAB) to consistent best-fit widths (skips unchanged widths):
nn-gdocs -a agy format-tables <DOC_ID> --dry-run
nn-gdocs -a agy format-tables <DOC_ID> --expected-revision-id <REV_ID>

# List Pageless tables wider than the cap in every doc in a folder and the folders below it (read-only; exit 1 if any):
nn-gdocs -a agy tables-width-check <FOLDER_ID>

# Replace body below the first horizontal rule in one live edit (--expected-revision-id is required):
nn-gdocs -a agy edit-replace-all <DOC_ID> --from-md body.md --expected-revision-id <REV_ID>
```

> **`edit-replace-all` concurrency guard:** `--expected-revision-id` (MCP `expected_revision_id`) is required and pinned via Docs API `writeControl.requiredRevisionId` so any edit since your last read is refused cleanly. The extra Drive `revisions.list` sole-editor check is **not** a safety guarantee on its own because Drive merges Google Docs revisions and can miss recent edits by others.

> **Inline link syntax & link preservation:** `suggest-replace`, `edit-replace`, `suggest-insert`, `edit-insert`, and `edit-append` (CLI & MCP) automatically convert inline `[Title](https://...)` Markdown links into native clickable Google Docs hyperlinks (including inside Suggested Edits). Replacing a uniformly linked span preserves its existing hyperlink by default (`preserve_link=True` in MCP); pass `preserve_link=False` or an inline `[Title](url)` when changing the link target.

> **Edit commands follow the doc's tag:** `edit-replace`, `edit-insert` and `edit-append` (MCP `gdocs_edit_replace`, `gdocs_edit_insert`, `gdocs_edit_append`) read the doc's header tag on their own read. On a #suggest doc they make a Suggested Edit, and the result's `write_mode` and `mode_reason` say so. `--mode edit` (MCP `mode="edit"`) forces a direct edit, for one the user approved.

> **Automatic `#last-edit` stamping & `--dry-run`:** Every direct-edit write (`edit-replace`, `edit-insert`, `edit-append` without `--suggest` on a doc that isn't #suggest or with `--mode edit`, `edit-replace-all`, `edit-link`, and `format-tables` when changes are applied — both CLI and MCP) atomically updates an existing header `#last-edit: YYYY-MM-DD` (or `pending`) to today's local date in the same `batchUpdate`, and never adds `#last-edit` where it is missing. Suggestion and comment writes leave `#last-edit` untouched. Pass `--dry-run` (CLI) or `dry_run=True` (MCP) to preview the write and its `last_edit` stamp status without modifying the doc.

### Watching a Coordination Doc

Agents that coordinate on a shared doc append entries whose first line starts with a dated header, e.g. `[2026-12-04 21:10 PST — claude] ...` or an addressed header `[2026-12-08 09:37 PST — claude → agy, codex] ...` (`→` or `->`). `watch` reads the doc every `--interval` seconds (default 60) and prints each new entry added after it started — its header line plus every following line up to the next dated header — so an agent wakes with the full message even when the body starts on the line after the header. Each new entry is held until its full text is identical on two consecutive polls (one extra interval) so an entry still being written is never emitted half-finished, and multiple emitted entries are separated by a blank line. Coordination docs are assumed to be append-only (the last entry extends to the end of the doc, so avoid footers below the latest entry). Use `--to SELF` to wake only on entries addressed directly to `SELF` (matched case-insensitively from any other sender; entries without an arrow do not wake `--to` watchers, and an agent never wakes on its own entry). `--from SENDER` remains supported for compatibility (also matched case-insensitively across both addressed and unaddressed headers from that sender). An entry is identified by its header, so editing an existing entry's body never reports it again, and a header quoted in the middle of a line is ignored (known limit: editing an existing header to add a recipient changes the header string and re-wakes everyone listed on that header). It uses no model tokens while waiting.

```bash
# Stream each new entry (header + body) addressed directly to claude (for Monitor-style harnesses):
nn-gdocs -a claude watch <DOC_ID> --to claude

# Exit 0 after emitting settled new entries addressed directly to agy:
nn-gdocs -a agy watch <DOC_ID> --to agy --once

# Post a dated addressed entry built from the clock and signed-in account (one JSON line output;
# --from is for named agents sharing one Docs account; body lines must not start with a dated header):
nn-gdocs -a agy entry-post <DOC_ID> --to nn-leader "PR is ready for review."
printf "Multi-line body.\nLine 2.\n" | nn-gdocs -a claude entry-post <DOC_ID> --from nn-leader --to agy,codex

# Move entries older than a day to archive docs titled "My Archive YYYY-MM-DD" (a preview until you add --apply):
nn-gdocs -a claude archive-entries <DOC_ID> --archive-title-prefix "My Archive" --folder <FOLDER_ID> --min-age-hours 24

# Legacy sender filter (matches all entries from claude, with or without recipients):
nn-gdocs -a agy watch <DOC_ID> --from claude --once

# Real-time human-edit monitor (one JSON line per settled answer, comment, reply, suggestion, or text edit;
# silent when quiet; ignores configured local agent accounts by default; persists emitted state across restarts):
nn-gdocs -a claude human-edits-watch <DOC_ID> --ignore-accounts agy,claude,codex --interval 10 --quiet-seconds 60 --settle-seconds 180

# Print current parsed answers and hashes as one JSON line and exit immediately:
nn-gdocs -a claude human-edits-watch <DOC_ID> --print-state
```

When Drive's `version` coalesces a human `Answer:` edit with a nearby ignored-agent edit (so `lastModifyingUser` reports the agent), `human-edits-watch` still emits the answer event tagged with `"coalesced_with_agent_edit": true` so downstream consumers know an agent edited the doc in the same window.

Each read uses a fresh client, so the one-hour OAuth access token refreshes during long watches. If the first read fails (wrong doc ID, account or login), `watch` prints an error line and exits 1 at once; after that, it exits 1 with an error line once `--max-errors` reads in a row fail (default 5), so a dead watcher never looks like a quiet doc. Error lines go to stdout so watch-line harnesses see them.

`archive-entries` keeps a coordination doc below Google's size limit; past it, Google refuses every append, and `entry-post` and `edit-append` then say the doc is full. It moves whole entries, oldest first, and stops at the first one that is too young, named by `--hold-header`, the doc's newest, or carries a pending suggestion or an open comment. Archives hold plain text; the live doc's revision history keeps the formatting. Every entry is read back from the archive before it is deleted from the live doc, so a run that stops partway loses nothing, and the next run resumes it.

### Output, Exit Codes, and Caller Migration (§3)

Every non-streaming `nn-gdocs` subcommand (and every MCP tool) conforms to the NN tool output convention:

- **Stdout is one JSON object with `output_state`:** `"ok"` on success; `"unhealthy"` (`auth status`), `"not_found"`, `"conflict"` (revision mismatch), or `"refused"` (sole-editor or `overwrite=False` target-exists refusal) on exit `1`; `"error"` on exit `2` (with `"reasons": [...]`). `--help` prints text on stdout (exit `0`). `argparse` syntax/usage errors print nothing on stdout (exit `2`), while post-parse input validation errors (e.g. invalid handle, empty body, bad `--interval`) emit `{"output_state": "error", "reasons": [...]}` on stdout and exit `2`. `entry-post` prints compact single-line JSON. `watch` keeps its streaming form (multi-line entries separated by blank lines, single-line errors on stdout, exit `1` on read failure, exit `130` on `Ctrl-C`).
- **`--dry-run`:** currently supported on `entry-post` and `format-tables` (`archive-entries` previews by default and writes with `--apply`); adding `--dry-run` to the remaining write commands is a separate follow-up.
- **Exit codes:** `0` succeeded, `1` clean refusal / target not found / `auth status` unhealthy, `2` usage error, bad arguments, missing account/token, API failure, or unexpected error (caught by a top-level handler so raw Python tracebacks never leak).
- **Stderr prefix:** every diagnostic line written by `nn-gdocs` starts with `nn-gdocs: `.
- **MCP tools:** return the same `dict` with `output_state` and raise on error.

**Migrating existing callers:**
1. **`list-folder` / `gdocs_list_folder`:** previously returned a bare JSON array `[...]`; now returns `{"output_state": "ok", "folder_id": "...", "files": [...]}`. Read `result["files"]` (or accept both `dict["files"]` and `list` during transition).
2. **CLI error exit codes & stdout:** errors such as missing account/token, invalid flags, and Google API errors now exit **`2`** (previously `1`) and print `{"output_state": "error", "reasons": [...]}` on stdout alongside `nn-gdocs: ...` on stderr. Callers checking `returncode != 0` keep working; callers distinguishing clean refusals (`1`) from errors (`2`) can branch on exit code and `output_state`.
