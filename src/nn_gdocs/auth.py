"""Per-agent OAuth 2.0 credential storage for nn-gdocs.

Each agent (e.g. ``agy``, ``claude``, ``codex``) stores its own refreshable
token file under ``~/.config/nn-gdocs/tokens/<agent>.json`` using a single
shared Desktop OAuth client at ``~/.config/nn-gdocs/client_secret.json``.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from google.auth.exceptions import RefreshError, TransportError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/documents",
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/userinfo.email",
)

_SAFE_ACCOUNT_RE = re.compile(r"^[A-Za-z0-9._@-]+$")
_ALLOWLISTED_OAUTH_ERRORS: tuple[str, ...] = (
    "invalid_grant",
    "unauthorized_client",
    "invalid_client",
    "access_denied",
    "invalid_scope",
)


def config_dir() -> Path:
    """Return the nn-gdocs configuration directory."""
    override = os.environ.get("NN_GDOCS_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "nn-gdocs"


def tokens_dir() -> Path:
    """Return the directory holding per-agent OAuth token files."""
    return config_dir() / "tokens"


def client_secret_path() -> Path:
    """Return path to the GCP Desktop OAuth client_secret.json file."""
    override = os.environ.get("NN_GDOCS_CLIENT_SECRET")
    if override:
        return Path(override).expanduser()
    return config_dir() / "client_secret.json"


def _validate_account_name(account: str) -> str:
    cleaned = account.strip()
    if not cleaned or cleaned.startswith(".") or not _SAFE_ACCOUNT_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(
            f"Invalid account name {account!r}; use letters, digits, '.', '_', '-', or '@'."
        )
    return cleaned


def token_path(account: str) -> Path:
    """Return the token file path for a named agent account."""
    safe = _validate_account_name(account)
    return tokens_dir() / f"{safe}.json"


def resolve_account(account: str | None = None) -> str:
    """Resolve the active agent account from explicit arg or NN_GDOCS_ACCOUNT."""
    chosen = account or os.environ.get("NN_GDOCS_ACCOUNT")
    if not chosen:
        raise RuntimeError(
            "No agent account specified. Pass --account <name> or set NN_GDOCS_ACCOUNT "
            "(e.g. agy, claude, codex)."
        )
    return _validate_account_name(chosen)


def _ensure_private_app_dirs(target: Path) -> None:
    """Ensure app-owned config/tokens directories exist with mode 0700."""
    cfg = config_dir()
    tok = tokens_dir()
    cfg.mkdir(parents=True, exist_ok=True)
    os.chmod(cfg, 0o700)
    if target.parent == tok or tok in target.parents:
        tok.mkdir(parents=True, exist_ok=True)
        os.chmod(tok, 0o700)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)


def _write_private_json(path: Path, data: str) -> None:
    """Atomically write ``data`` to ``path`` with mode 0600."""
    _ensure_private_app_dirs(path)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@contextmanager
def _account_lock(account: str) -> Iterator[None]:
    """Serialize token refresh and login writes per account."""
    safe = _validate_account_name(account)
    lock_file = tokens_dir() / f".{safe}.lock"
    _ensure_private_app_dirs(lock_file)
    fd = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _sanitized_oauth_reason(exc: Exception) -> str | None:
    text = str(exc).lower()
    for code in _ALLOWLISTED_OAUTH_ERRORS:
        if code in text:
            return code
    return None


def login(account: str, *, open_browser: bool = True) -> Path:
    """Run an interactive Desktop OAuth flow and save credentials for ``account``."""
    safe = _validate_account_name(account)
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
    out = token_path(safe)
    with _account_lock(safe):
        _write_private_json(out, creds.to_json())
    return out


def load_credentials(
    account: str | None = None,
    *,
    force_refresh: bool = False,
) -> Credentials:
    """Load and refresh OAuth credentials for the target agent account."""
    acct = resolve_account(account)
    path = token_path(acct)
    if not path.exists():
        raise FileNotFoundError(
            f"No token found for account {acct!r} at {path}. "
            f"Run: nn-gdocs auth login {acct}"
        )

    with _account_lock(acct):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Token file for account {acct!r} at {path} contains malformed JSON. "
                f"Re-authenticate with: nn-gdocs auth login {acct}"
            ) from exc

        if not isinstance(raw, dict):
            raise TypeError(
                f"Token file for account {acct!r} at {path} must be a JSON object. "
                f"Re-authenticate with: nn-gdocs auth login {acct}"
            )

        try:
            creds = Credentials.from_authorized_user_info(raw, scopes=list(SCOPES))
        except ValueError as exc:
            raise RuntimeError(
                f"Token file for account {acct!r} at {path} is missing required OAuth fields "
                f"(such as refresh_token). Re-authenticate with: nn-gdocs auth login {acct}"
            ) from exc

        if force_refresh and not creds.refresh_token:
            raise RuntimeError(
                f"Token for account {acct!r} at {path} has no refresh_token and cannot be refreshed. "
                f"Re-authenticate with: nn-gdocs auth login {acct}"
            )

        if (creds.expired or force_refresh) and creds.refresh_token:
            try:
                creds.refresh(Request())
            except RefreshError as exc:
                reason = _sanitized_oauth_reason(exc)
                reason_clause = f" ({reason})" if reason else ""
                raise RuntimeError(
                    f"Failed to refresh OAuth token for account {acct!r} at {path}{reason_clause}. "
                    "Likely cause: the token was minted while the Google Cloud OAuth app was in "
                    "Testing mode (7-day expiry) or access was revoked. "
                    f"Re-authenticate with: nn-gdocs auth login {acct}"
                ) from exc
            except TransportError as exc:
                raise RuntimeError(
                    f"Network error while refreshing OAuth token for account {acct!r} at {path}. "
                    "Check internet connectivity and retry."
                ) from exc
            _write_private_json(path, creds.to_json())

        if not creds.valid:
            raise RuntimeError(
                f"Credentials for account {acct!r} at {path} are invalid or expired without a "
                f"usable refresh_token. Re-authenticate with: nn-gdocs auth login {acct}"
            )
        return creds


def list_accounts() -> list[str]:
    """List all agent accounts that currently have saved tokens."""
    tdir = tokens_dir()
    if not tdir.exists():
        return []
    return sorted(p.stem for p in tdir.glob("*.json") if not p.name.startswith("."))


def read_token_metadata(account: str) -> dict[str, object]:
    """Read non-secret metadata about a stored token."""
    path = token_path(account)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Token file at {path} is not a JSON object.")
    return {
        "account": account,
        "token_path": str(path),
        "scopes": raw.get("scopes", []),
        "has_refresh_token": bool(raw.get("refresh_token")),
    }
