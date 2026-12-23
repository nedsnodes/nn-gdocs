"""Per-agent OAuth 2.0 credential storage for nn-gdocs.

Each agent (e.g. ``agy``, ``claude``, ``codex``) stores its own refreshable
token file under ``~/.config/nn-gdocs/tokens/<agent>.json`` using a single
shared Desktop OAuth client at ``~/.config/nn-gdocs/client_secret.json``.
"""

from __future__ import annotations

import json
import os
import re
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
from google.auth.exceptions import RefreshError, TransportError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from oauthlib.oauth2 import OAuth2Error

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None  # type: ignore[assignment]

SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/documents",
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/userinfo.email",
)

_SAFE_ACCOUNT_RE = re.compile(r"^[a-z0-9][a-z0-9._@-]*$")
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
    if not cleaned or cleaned in (".", "..") or not _SAFE_ACCOUNT_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid account name {account!r}; start with a lowercase letter or digit and use lowercase letters, digits, '.', '_', '-', or '@'.")
    return cleaned


def token_path(account: str) -> Path:
    """Return the token file path for a named agent account."""
    safe = _validate_account_name(account)
    return tokens_dir() / f"{safe}.json"


def resolve_account(account: str | None = None) -> str:
    """Resolve the active agent account from explicit arg or NN_GDOCS_ACCOUNT."""
    if account is not None:
        return _validate_account_name(account)
    chosen = os.environ.get("NN_GDOCS_ACCOUNT")
    if not chosen:
        raise RuntimeError("No agent account specified. Pass --account <name> or set NN_GDOCS_ACCOUNT (e.g. agy, claude, codex).")
    return _validate_account_name(chosen)


def _ensure_private_app_dirs(target: Path) -> None:
    """Ensure app-owned config/tokens directories exist with mode 0700 on POSIX."""
    cfg = config_dir()
    tok = tokens_dir()
    cfg.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix":
        os.chmod(cfg, 0o700)
    if target.parent == tok or tok in target.parents:
        tok.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name == "posix":
            os.chmod(tok, 0o700)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)


def _write_private_json(path: Path, data: str) -> None:
    """Atomically write ``data`` to ``path`` with mode 0600."""
    _ensure_private_app_dirs(path)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(tmp_path, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if os.name == "posix":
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
    """Serialize token refresh and login writes per account (POSIX flock / Windows msvcrt)."""
    safe = _validate_account_name(account)
    lock_file = tokens_dir() / f".{safe}.lock"
    _ensure_private_app_dirs(lock_file)
    lock_flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        lock_flags |= os.O_NOFOLLOW
    fd = os.open(lock_file, lock_flags, 0o600)
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        elif msvcrt is not None:  # pragma: no cover - Windows
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        yield
    finally:
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
            elif msvcrt is not None:  # pragma: no cover - Windows
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        finally:
            os.close(fd)


def _sanitized_oauth_reason(exc: Exception) -> str | None:
    text = str(exc).lower()
    for code in _ALLOWLISTED_OAUTH_ERRORS:
        if code in text:
            return code
    return None


def _validate_token_fields(raw: dict[str, object], acct: str, path: Path) -> None:
    for field in ("token", "refresh_token", "client_id", "client_secret", "token_uri", "expiry"):
        val = raw.get(field)
        if val is not None and not isinstance(val, str):
            raise RuntimeError(
                f"Token file for account {acct!r} at {path} has invalid type for field {field!r}. Re-authenticate with: nn-gdocs auth login {acct}"
            )


def login(account: str, *, open_browser: bool = True) -> Path:
    """Run an interactive Desktop OAuth flow and save credentials for ``account``."""
    safe = _validate_account_name(account)
    secret = client_secret_path()
    if not secret.exists():
        raise FileNotFoundError(f"OAuth client file not found at {secret}. Download your Desktop App OAuth JSON from Google Cloud Console and save it there.")
    # Google routinely appends "openid" to userinfo.email grants; relax oauthlib's strict check.
    os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"
    flow = InstalledAppFlow.from_client_secrets_file(str(secret), scopes=list(SCOPES))
    try:
        creds = flow.run_local_server(
            port=0,
            open_browser=open_browser,
            access_type="offline",
            prompt="select_account consent",
        )
    except (OAuth2Error, RefreshError) as exc:
        reason = _sanitized_oauth_reason(exc)
        reason_clause = f" ({reason})" if reason else ""
        raise RuntimeError(f"OAuth login for account {safe!r} did not complete{reason_clause}. Retry with: nn-gdocs auth login {safe}") from exc

    if not creds.valid or not creds.refresh_token:
        raise RuntimeError(
            f"OAuth login for account {safe!r} did not return a valid refreshable credential. "
            f"Ensure offline consent is granted and retry: nn-gdocs auth login {safe}"
        )

    raw_granted = getattr(creds, "granted_scopes", None)
    if raw_granted is None:
        raw_granted = creds.scopes
    granted_scopes = set(raw_granted or ())
    missing_scopes = [scope for scope in SCOPES if scope not in granted_scopes]
    if missing_scopes:
        raise RuntimeError(
            f"OAuth login for account {safe!r} did not grant all required scopes "
            f"(missing: {', '.join(missing_scopes)}). "
            f"Check all permission boxes on the consent screen and retry: nn-gdocs auth login {safe}"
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
        raise FileNotFoundError(f"No token found for account {acct!r} at {path}. Run: nn-gdocs auth login {acct}")

    with _account_lock(acct):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RuntimeError(f"Token file for account {acct!r} at {path} contains malformed JSON. Re-authenticate with: nn-gdocs auth login {acct}") from exc

        if not isinstance(raw, dict):
            raise TypeError(f"Token file for account {acct!r} at {path} must be a JSON object. Re-authenticate with: nn-gdocs auth login {acct}")
        _validate_token_fields(raw, acct, path)

        try:
            creds = Credentials.from_authorized_user_info(raw, scopes=list(SCOPES))
        except (ValueError, TypeError, AttributeError) as exc:
            raise RuntimeError(
                f"Token file for account {acct!r} at {path} is missing or has invalid OAuth fields "
                f"(such as refresh_token). Re-authenticate with: nn-gdocs auth login {acct}"
            ) from exc

        if force_refresh and not creds.refresh_token:
            raise RuntimeError(
                f"Token for account {acct!r} at {path} has no refresh_token and cannot be refreshed. Re-authenticate with: nn-gdocs auth login {acct}"
            )

        refreshed = False
        if (not creds.valid or force_refresh) and creds.refresh_token:
            try:
                creds.refresh(Request())
            except RefreshError as exc:
                if getattr(exc, "retryable", False):
                    raise RuntimeError(f"Transient error while refreshing OAuth token for account {acct!r} at {path}. Retry the command in a moment.") from exc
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
                    f"Network error while refreshing OAuth token for account {acct!r} at {path}. Check internet connectivity and retry."
                ) from exc
            refreshed = True

        if not creds.valid or ((force_refresh or refreshed) and not creds.refresh_token):
            raise RuntimeError(
                f"Credentials for account {acct!r} at {path} are invalid or missing a usable "
                f"refresh_token after refresh. Re-authenticate with: nn-gdocs auth login {acct}"
            )

        if refreshed:
            _write_private_json(path, creds.to_json())
        return creds


def refresh_token_expires_in(account: str, *, http_client: httpx.Client | None = None) -> int | None:
    """Return seconds until ``account``'s refresh token expires, or ``None`` if it has no fixed expiry.

    Google sends ``refresh_token_expires_in`` in a refresh reply only for time-limited grants,
    such as one minted while the OAuth app was in Testing mode (7 days). google-auth drops
    that field, so this makes its own refresh request. Raises ``RuntimeError`` on failure.
    """
    path = token_path(account)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Token file for account {account!r} at {path} must be a JSON object.")
    _validate_token_fields(raw, account, path)
    form = {"grant_type": "refresh_token", **{k: str(raw.get(k) or "") for k in ("refresh_token", "client_id", "client_secret")}}
    client = http_client or httpx.Client(timeout=20)
    try:
        resp = client.post(str(raw.get("token_uri") or "https://oauth2.googleapis.com/token"), data=form)
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Network error checking the refresh token expiry for account {account!r}: {type(exc).__name__}") from exc
    finally:
        if http_client is None:
            client.close()
    try:
        reply = resp.json()
    except ValueError:
        reply = {}
    if resp.status_code != 200 or not isinstance(reply, dict):
        error = reply.get("error") if isinstance(reply, dict) and reply.get("error") in _ALLOWLISTED_OAUTH_ERRORS else None
        raise RuntimeError(f"Refresh request for account {account!r} failed (HTTP {resp.status_code}{', ' + error if error else ''}).")
    secs = reply.get("refresh_token_expires_in")
    return int(secs) if isinstance(secs, (int, float, str)) and str(secs).strip().isdigit() else None


def list_accounts() -> list[str]:
    """List all agent accounts that currently have saved tokens.

    Uses ``os.scandir`` so permission errors on an unreadable tokens directory
    propagate loudly instead of silently returning an empty list.
    """
    tdir = tokens_dir()
    if not tdir.exists():
        return []
    accounts: list[str] = []
    with os.scandir(tdir) as entries:
        for entry in entries:
            name = entry.name
            if name.startswith(".") or not name.endswith(".json") or not entry.is_file():
                continue
            accounts.append(name[:-5])
    return sorted(accounts)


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


if __name__ == "__main__":
    sys.stderr.write("nn-gdocs: Run the CLI instead: nn-gdocs --help\n")
    sys.exit(2)
