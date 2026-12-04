"""Per-agent OAuth 2.0 credential storage for nn-gdocs.

Each agent (e.g. ``agy``, ``claude``, ``codex``) stores its own refreshable
token file under ``~/.config/nn-gdocs/tokens/<agent>.json`` using a single
shared Desktop OAuth client at ``~/.config/nn-gdocs/client_secret.json``.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/documents",
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/userinfo.email",
)

_SAFE_ACCOUNT_RE = re.compile(r"^[A-Za-z0-9._@-]+$")


def config_dir() -> Path:
    """Return the nn-gdocs configuration directory."""
    override = os.environ.get("NN_GDOCS_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "nn-gdocs"


def client_secret_path() -> Path:
    """Return path to the GCP Desktop OAuth client_secret.json file."""
    override = os.environ.get("NN_GDOCS_CLIENT_SECRET")
    if override:
        return Path(override).expanduser()
    return config_dir() / "client_secret.json"


def _validate_account_name(account: str) -> str:
    cleaned = account.strip()
    if not cleaned or not _SAFE_ACCOUNT_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(
            f"Invalid account name {account!r}; use letters, digits, '.', '_', '-', or '@'."
        )
    return cleaned


def token_path(account: str) -> Path:
    """Return the token file path for a named agent account."""
    safe = _validate_account_name(account)
    return config_dir() / "tokens" / f"{safe}.json"


def resolve_account(account: str | None = None) -> str:
    """Resolve the active agent account from explicit arg or NN_GDOCS_ACCOUNT."""
    chosen = account or os.environ.get("NN_GDOCS_ACCOUNT")
    if not chosen:
        raise RuntimeError(
            "No agent account specified. Pass --account <name> or set NN_GDOCS_ACCOUNT "
            "(e.g. agy, claude, codex)."
        )
    return _validate_account_name(chosen)


def _write_private_json(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


def login(account: str, *, open_browser: bool = True) -> Path:
    """Run an interactive Desktop OAuth flow and save credentials for ``account``."""
    secret = client_secret_path()
    if not secret.exists():
        raise FileNotFoundError(
            f"OAuth client file not found at {secret}. "
            "Download your Desktop App OAuth JSON from Google Cloud Console and save it there."
        )
    # Google routinely appends "openid" to userinfo.email grants; relax oauthlib's strict check.
    os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"
    flow = InstalledAppFlow.from_client_secrets_file(str(secret), scopes=list(SCOPES))
    creds = flow.run_local_server(
        port=0,
        open_browser=open_browser,
        access_type="offline",
        prompt="select_account consent",
    )
    out = token_path(account)
    _write_private_json(out, creds.to_json())
    return out


def load_credentials(account: str | None = None) -> Credentials:
    """Load and refresh OAuth credentials for the target agent account."""
    acct = resolve_account(account)
    path = token_path(acct)
    if not path.exists():
        raise FileNotFoundError(
            f"No token found for account {acct!r} at {path}. "
            f"Run: uv run nn-gdocs auth login {acct}"
        )
    creds = Credentials.from_authorized_user_file(str(path), scopes=list(SCOPES))
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        _write_private_json(path, creds.to_json())
    if not creds.valid:
        raise RuntimeError(
            f"Credentials for {acct!r} are invalid. Re-run: uv run nn-gdocs auth login {acct}"
        )
    return creds


def list_accounts() -> list[str]:
    """List all agent accounts that currently have saved tokens."""
    tdir = config_dir() / "tokens"
    if not tdir.exists():
        return []
    return sorted(p.stem for p in tdir.glob("*.json"))


def read_token_metadata(account: str) -> dict[str, object]:
    """Read non-secret metadata about a stored token."""
    path = token_path(account)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        "account": account,
        "token_path": str(path),
        "scopes": raw.get("scopes", []),
        "has_refresh_token": bool(raw.get("refresh_token")),
    }
