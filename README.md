# nn-gdocs

Shared Python **CLI + MCP server** for Google Docs collaboration across **Antigravity**, **Claude Code**, and **Codex**, built directly on Google Docs API v1 and Google Drive API v3:

- **Native Suggested Edits** (`writeControl.writeMode = "SUGGEST"`)
- **Inline text-anchored comments** (`insertComment` with exact UTF-16 ranges)
- **Thread replies & resolution** (`addCommentReply`)
- **Direct edits, clickable hyperlinks & Markdown doc creation** (`writeMode = "EDIT"`, Drive v3 `text/markdown` upload)
- **Markdown export** (`gdocs_export_md` / `nn-gdocs export` via Drive v3 `text/markdown` export)
- **Per-agent Gmail identities** (each agent pins its own `NN_GDOCS_ACCOUNT` in its MCP config)

---

## 1. One-Time Google Cloud Setup

1. Create (or select) a Google Cloud project in [Google Cloud Console](https://console.cloud.google.com/).
2. Enable both **Google Docs API** and **Google Drive API**.
3. Under **Google Auth Platform → Audience**, choose **External**, keep publishing status in **Testing**, and add your personal Gmail plus each agent's dedicated Gmail under **Test users**.
4. Under **Google Auth Platform → Clients**, create a **Desktop app** OAuth 2.0 client, download its JSON, and save it with `0600` permissions:
   ```bash
   mkdir -p ~/.config/nn-gdocs
   mv ~/Downloads/client_secret_*.json ~/.config/nn-gdocs/client_secret.json
   chmod 600 ~/.config/nn-gdocs/client_secret.json
   ```
5. Create a shared Google Drive folder for your docs and share it with each agent's Gmail as **Editor** (or **Commenter** if you want Google Drive itself to prevent direct edits).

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

# Verify:
"$UV_PROJECT_ENVIRONMENT/bin/nn-gdocs" auth list
"$UV_PROJECT_ENVIRONMENT/bin/nn-gdocs" -a agy auth whoami
```

---

## 3. Wire Into Antigravity, Claude Code, and Codex

Each agent runs the same local MCP server binary, locked to its own Gmail identity via `NN_GDOCS_ACCOUNT` (and defaulting folder listing / doc creation to `NN_GDOCS_DEFAULT_FOLDER`):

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
```

---

## 4. CLI Quick Reference

```bash
# Browse shared folder:
nn-gdocs -a agy list-folder <FOLDER_ID>

# Read doc (text, clickable links, inline suggestions, comments):
nn-gdocs -a agy read <DOC_ID>

# Export a Google Doc straight to Markdown (.md):
nn-gdocs -a agy export <DOC_ID> --output docs/my-doc.md

# Propose a native green-bracket Suggested Edit:
nn-gdocs -a agy suggest-replace <DOC_ID> --find "old phrase" --replace "better phrase"

# Add a native text-anchored inline comment:
nn-gdocs -a agy comment <DOC_ID> --quote "exact phrase in doc" --text "Should we tighten this?"

# Reply to (or resolve) a comment thread:
nn-gdocs -a agy reply <DOC_ID> --comment-id <COMMENT_ID> --text "Looks good!" --resolve

# Direct edit + clickable link (when explicitly writing/editing):
nn-gdocs -a agy edit-replace <DOC_ID> --find "TBD" --replace "NN Naming Rules"
nn-gdocs -a agy edit-link <DOC_ID> --text "NN Naming Rules" --url "https://docs.google.com/document/d/.../edit"
```
