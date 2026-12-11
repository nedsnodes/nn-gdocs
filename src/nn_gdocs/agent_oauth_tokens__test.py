"""Offline unit tests for OAuth token persistence, refresh errors, and CLI auth status."""

from __future__ import annotations

import datetime as dt
import json
import os
import stat
from pathlib import Path

import httpx
import pytest
from google.auth.exceptions import RefreshError, TransportError

from nn_gdocs import agent_oauth_tokens as auth
from nn_gdocs import google_docs_client as client_mod
from nn_gdocs import nn_gdocs__cli as cli

_FORBIDDEN_SECRET_KEYS = {"refresh_token", "client_secret", "token", "access_token"}


def _write_token_file(
    cfg_dir: Path,
    account: str,
    payload: dict | str,
    *,
    mode: int = 0o600,
) -> Path:
    tdir = cfg_dir / "tokens"
    tdir.mkdir(parents=True, exist_ok=True)
    p = tdir / f"{account}.json"
    if isinstance(payload, str):
        p.write_text(payload, encoding="utf-8")
    else:
        p.write_text(json.dumps(payload), encoding="utf-8")
    os.chmod(p, mode)
    return p


def _valid_token_payload(*, expired: bool = False, refresh_token: str | None = "FIXTURE_REFRESH_SECRET") -> dict:
    expiry = dt.datetime.now(dt.UTC) - dt.timedelta(hours=1) if expired else dt.datetime.now(dt.UTC) + dt.timedelta(hours=1)
    data = {
        "token": "FIXTURE_ACCESS_SECRET",
        "client_id": "fixture-client-id",
        "client_secret": "FIXTURE_CLIENT_SECRET",
        "token_uri": "https://oauth2.googleapis.com/token",
        "scopes": list(auth.SCOPES),
        "expiry": expiry.replace(tzinfo=None).isoformat() + "Z",
    }
    if refresh_token is not None:
        data["refresh_token"] = refresh_token
    return data


def _collect_keys(obj: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_collect_keys(item))
    return keys


def test_load_credentials_refresh_errors_and_atomic_tightening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("NN_GDOCS_CONFIG_DIR", str(cfg))

    # Pre-existing loose 0644 token file should be tightened to 0600 on refresh
    tok_file = _write_token_file(cfg, "agy", _valid_token_payload(expired=True), mode=0o644)

    def fake_refresh(self, _req) -> None:
        self.token = "NEW_ACCESS_TOKEN"
        self.expiry = (dt.datetime.now(dt.UTC) + dt.timedelta(hours=1)).replace(tzinfo=None)

    monkeypatch.setattr(auth.Credentials, "refresh", fake_refresh)
    creds = auth.load_credentials("agy")
    assert creds.token == "NEW_ACCESS_TOKEN"
    assert stat.S_IMODE(tok_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o700
    assert stat.S_IMODE((cfg / "tokens").stat().st_mode) == 0o700

    # Valid (non-expired) token still refreshes when force_refresh=True
    refresh_calls = 0

    def counting_refresh(self, _req) -> None:
        nonlocal refresh_calls
        refresh_calls += 1
        self.token = "FORCED_ACCESS_TOKEN"

    monkeypatch.setattr(auth.Credentials, "refresh", counting_refresh)
    creds2 = auth.load_credentials("agy", force_refresh=True)
    assert refresh_calls == 1
    assert creds2.token == "FORCED_ACCESS_TOKEN"

    # RefreshError -> actionable RuntimeError mentioning invalid_grant & recovery command
    def fail_refresh(_self, _req) -> None:
        raise RefreshError("invalid_grant: Token has been expired or revoked. FIXTURE_CLIENT_SECRET")

    monkeypatch.setattr(auth.Credentials, "refresh", fail_refresh)
    with pytest.raises(RuntimeError) as exc_info:
        auth.load_credentials("agy", force_refresh=True)
    msg = str(exc_info.value)
    assert "agy" in msg
    assert "invalid_grant" in msg
    assert "nn-gdocs auth login agy" in msg
    assert "FIXTURE_CLIENT_SECRET" not in msg

    # TransportError -> retry guidance
    def fail_transport(_self, _req) -> None:
        raise TransportError("DNS failure")

    monkeypatch.setattr(auth.Credentials, "refresh", fail_transport)
    with pytest.raises(RuntimeError, match="retry"):
        auth.load_credentials("agy", force_refresh=True)


def test_load_credentials_missing_refresh_and_malformed_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("NN_GDOCS_CONFIG_DIR", str(cfg))

    # Missing refresh_token key fails during from_authorized_user_info
    _write_token_file(cfg, "no_key", _valid_token_payload(refresh_token=None))
    with pytest.raises(RuntimeError, match="nn-gdocs auth login no_key"):
        auth.load_credentials("no_key", force_refresh=True)

    # Empty refresh_token string
    _write_token_file(cfg, "empty_rt", _valid_token_payload(refresh_token=""))
    with pytest.raises(RuntimeError, match="nn-gdocs auth login empty_rt"):
        auth.load_credentials("empty_rt", force_refresh=True)

    # Malformed JSON & wrong field type ("expiry": 123)
    _write_token_file(cfg, "bad_json", "{not valid json")
    with pytest.raises(RuntimeError, match="malformed JSON"):
        auth.load_credentials("bad_json")

    bad_expiry = _valid_token_payload()
    bad_expiry["expiry"] = 123
    _write_token_file(cfg, "bad_expiry", bad_expiry)
    with pytest.raises(RuntimeError, match="invalid type for field 'expiry'"):
        auth.load_credentials("bad_expiry")

    # Retryable RefreshError advises retry instead of re-login
    _write_token_file(cfg, "retry_acct", _valid_token_payload(expired=True))

    def fail_retryable(_self, _req) -> None:
        raise RefreshError("temporary 503", retryable=True)

    monkeypatch.setattr(auth.Credentials, "refresh", fail_retryable)
    with pytest.raises(RuntimeError, match="Retry the command"):
        auth.load_credentials("retry_acct", force_refresh=True)

    # Expiry-triggered refresh (force_refresh=False) that wipes refresh_token must NOT overwrite file
    auto_file = _write_token_file(cfg, "auto_wipe", _valid_token_payload(expired=True))
    original_bytes = auto_file.read_bytes()

    def wipe_refresh_token(self, _req) -> None:
        self.token = "NEW_TEMP_TOKEN"
        self._refresh_token = ""
        self.expiry = (dt.datetime.now(dt.UTC) + dt.timedelta(hours=1)).replace(tzinfo=None)

    monkeypatch.setattr(auth.Credentials, "refresh", wipe_refresh_token)
    with pytest.raises(RuntimeError, match="refresh_token"):
        auth.load_credentials("auto_wipe", force_refresh=False)
    assert auto_file.read_bytes() == original_bytes

    # Handles ending in .tmp or .lock remain valid and loadable
    _write_token_file(cfg, "review.tmp", _valid_token_payload(expired=False))
    _write_token_file(cfg, "review.lock", _valid_token_payload(expired=False))
    assert "review.tmp" in auth.list_accounts()
    assert "review.lock" in auth.list_accounts()
    assert auth.load_credentials("review.tmp").token == "FIXTURE_ACCESS_SECRET"
    assert auth.load_credentials("review.lock").token == "FIXTURE_ACCESS_SECRET"

    # macOS AppleDouble dotfiles (._*.json) and .json subdirectories are ignored by list_accounts()
    (cfg / "tokens" / "._agy.json").write_bytes(b"\x00\x05\x16\x07\xff\xfe")
    (cfg / "tokens" / "dir.json").mkdir()
    listed = auth.list_accounts()
    assert "._agy" not in listed
    assert "dir" not in listed
    with pytest.raises(ValueError, match="Invalid account name"):
        auth.token_path("._agy")

    # Uppercase handles are rejected explicitly so mixed-case configs cannot silently switch accounts
    with pytest.raises(ValueError, match="Invalid account name"):
        auth.resolve_account("Codex")

    # Refresh-only authorized_user token (missing token & expiry) refreshes cleanly on normal load
    refresh_only = {
        "refresh_token": "FIXTURE_REFRESH_SECRET",
        "client_id": "fixture-client-id",
        "client_secret": "FIXTURE_CLIENT_SECRET",
        "token_uri": "https://oauth2.googleapis.com/token",
        "scopes": list(auth.SCOPES),
    }
    _write_token_file(cfg, "refresh_only", refresh_only)

    def populate_token(self, _req) -> None:
        self.token = "MINTED_ON_DEMAND"
        self.expiry = (dt.datetime.now(dt.UTC) + dt.timedelta(hours=1)).replace(tzinfo=None)

    monkeypatch.setattr(auth.Credentials, "refresh", populate_token)
    assert auth.load_credentials("refresh_only", force_refresh=False).token == "MINTED_ON_DEMAND"

    # Non-UTF-8 token file produces clean RuntimeError instead of UnicodeDecodeError
    (cfg / "tokens" / "binary_bad.json").write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(RuntimeError, match="malformed JSON"):
        auth.load_credentials("binary_bad")


def test_login_rejects_partial_oauth_scope_grant_without_overwriting_existing_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("NN_GDOCS_CONFIG_DIR", str(cfg))
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "client_secret.json").write_text('{"installed":{}}', encoding="utf-8")
    existing = _write_token_file(cfg, "agy", {"keep": "working"})
    original_bytes = existing.read_bytes()

    partial_creds = auth.Credentials(
        token="PARTIAL_ACCESS",
        refresh_token="PARTIAL_REFRESH",
        token_uri="https://oauth2.googleapis.com/token",
        client_id="cid",
        client_secret="csec",
        scopes=list(auth.SCOPES),
        granted_scopes=[auth.SCOPES[0], auth.SCOPES[2]],  # Missing Drive scope in granted_scopes!
        expiry=(dt.datetime.now(dt.UTC) + dt.timedelta(hours=1)).replace(tzinfo=None),
    )

    class FakeFlow:
        def run_local_server(self, **_kwargs):
            return partial_creds

    monkeypatch.setattr(auth.InstalledAppFlow, "from_client_secrets_file", lambda *_a, **_kw: FakeFlow())
    with pytest.raises(RuntimeError, match="did not grant all required scopes"):
        auth.login("agy", open_browser=False)
    assert existing.read_bytes() == original_bytes


def test_api_failure_body_secrets_never_leak_to_stdout_or_stderr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("NN_GDOCS_CONFIG_DIR", str(cfg))
    _write_token_file(cfg, "agy", _valid_token_payload(expired=False))
    monkeypatch.setattr(auth.Credentials, "refresh", lambda self, _r: None)

    secret_body = json.dumps(
        {
            "error": {
                "code": 401,
                "status": "UNAUTHENTICATED",
                "message": "SUPER_SECRET_API_BODY_VALUE should never leak",
                "errors": [{"reason": "authError"}],
            }
        }
    )
    orig_init = client_mod.GoogleDocsClient.__init__

    def failing_init(self, account=None, *, http_client=None, force_refresh=False):
        orig_init(
            self,
            account=account,
            http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(401, text=secret_body))),
            force_refresh=force_refresh,
        )

    monkeypatch.setattr(client_mod.GoogleDocsClient, "__init__", failing_init)

    assert cli.run_nn_gdocs_cli(["auth", "status"]) == 1
    cap = capsys.readouterr()
    assert "SUPER_SECRET_API_BODY_VALUE" not in cap.out
    assert "SUPER_SECRET_API_BODY_VALUE" not in cap.err
    parsed = json.loads(cap.out)
    assert parsed["output_state"] == "unhealthy"
    assert parsed["ok"] is False
    assert "UNAUTHENTICATED" in parsed["accounts"][0]["error"]

    # Explicit empty -a "" must fail instead of falling through to all accounts
    assert cli.run_nn_gdocs_cli(["-a", "", "auth", "status"]) == 1
    empty_flag = json.loads(capsys.readouterr().out)
    assert empty_flag["output_state"] == "unhealthy"
    assert empty_flag["ok"] is False
    assert empty_flag["accounts"][0]["status"] == "error"


def test_atomic_write_preserves_existing_file_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("NN_GDOCS_CONFIG_DIR", str(cfg))
    existing = _write_token_file(cfg, "agy", {"keep": "original"})

    def boom(_src, _dst) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(auth.os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        auth._write_private_json(existing, '{"keep": "corrupted"}')

    assert json.loads(existing.read_text(encoding="utf-8")) == {"keep": "original"}
    # Temp file cleaned up
    assert list((cfg / "tokens").glob("*.tmp")) == []


def test_cli_auth_status_all_mixed_single_empty_and_no_secret_leaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("NN_GDOCS_CONFIG_DIR", str(cfg))
    monkeypatch.setenv("NN_GDOCS_ACCOUNT", "agy")

    # Empty accounts -> valid JSON + exit 1
    assert cli.run_nn_gdocs_cli(["auth", "status"]) == 1
    out_empty = json.loads(capsys.readouterr().out)
    assert out_empty["output_state"] == "unhealthy"
    assert out_empty["ok"] is False
    assert out_empty["accounts"] == []

    # Populate two valid accounts; mock refresh + userinfo
    _write_token_file(cfg, "agy", _valid_token_payload(expired=False))
    _write_token_file(cfg, "codex", _valid_token_payload(expired=False))

    def ok_refresh(self, _req) -> None:
        self.token = "REFRESHED_ACCESS_SECRET"

    monkeypatch.setattr(auth.Credentials, "refresh", ok_refresh)
    monkeypatch.setattr(cli, "refresh_token_expires_in", lambda _acct: None)

    def make_transport(email: str) -> httpx.MockTransport:
        return httpx.MockTransport(lambda _r: httpx.Response(200, json={"email": email, "name": "Agent"}))

    orig_init = client_mod.GoogleDocsClient.__init__

    def patched_init(self, account=None, *, http_client=None, force_refresh=False):
        email = f"{account}@example.com"
        orig_init(
            self,
            account=account,
            http_client=httpx.Client(transport=make_transport(email)),
            force_refresh=force_refresh,
        )

    monkeypatch.setattr(client_mod.GoogleDocsClient, "__init__", patched_init)

    # Omitting -a ignores NN_GDOCS_ACCOUNT and checks BOTH accounts
    assert cli.run_nn_gdocs_cli(["auth", "status"]) == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["output_state"] == "ok"
    assert parsed["ok"] is True
    assert [a["account"] for a in parsed["accounts"]] == ["agy", "codex"]
    assert all(a["status"] == "ok" and a["has_refresh_token"] for a in parsed["accounts"])
    assert not (_collect_keys(parsed) & _FORBIDDEN_SECRET_KEYS)
    for secret_val in ("FIXTURE_REFRESH_SECRET", "FIXTURE_ACCESS_SECRET", "FIXTURE_CLIENT_SECRET", "REFRESHED_ACCESS_SECRET"):
        assert secret_val not in captured.out
        assert secret_val not in captured.err

    # Explicit -a (both before and after `auth status`) checks only that account
    assert cli.run_nn_gdocs_cli(["-a", "codex", "auth", "status"]) == 0
    only_codex = json.loads(capsys.readouterr().out)
    assert [a["account"] for a in only_codex["accounts"]] == ["codex"]

    assert cli.run_nn_gdocs_cli(["auth", "status", "-a", "agy"]) == 0
    only_agy = json.loads(capsys.readouterr().out)
    assert [a["account"] for a in only_agy["accounts"]] == ["agy"]

    # Mixed accounts: one malformed JSON, one good -> both reported, exit 1
    _write_token_file(cfg, "broken", "{corrupt")
    assert cli.run_nn_gdocs_cli(["auth", "status"]) == 1
    mixed_cap = capsys.readouterr()
    mixed = json.loads(mixed_cap.out)
    assert mixed["output_state"] == "unhealthy"
    assert mixed["ok"] is False
    by_name = {a["account"]: a for a in mixed["accounts"]}
    assert by_name["agy"]["status"] == "ok"
    assert by_name["codex"]["status"] == "ok"
    assert by_name["broken"]["status"] == "error"
    assert "email" not in by_name["broken"]
    assert not (_collect_keys(mixed) & _FORBIDDEN_SECRET_KEYS)


def test_cli_prints_clean_stderr_no_traceback_on_auth_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("NN_GDOCS_CONFIG_DIR", str(cfg))
    rc = cli.run_nn_gdocs_cli(["-a", "missing", "auth", "whoami"])
    assert rc == 2
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["output_state"] == "error"
    assert parsed["reasons"]
    assert captured.err.startswith("nn-gdocs: ")
    assert "Traceback" not in captured.err


def test_refresh_token_expires_in_reads_googles_field_and_never_leaks_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("NN_GDOCS_CONFIG_DIR", str(cfg))
    _write_token_file(cfg, "claude", _valid_token_payload(expired=False))
    sent: list[str] = []

    def client(status: int, body: object) -> httpx.Client:
        def handler(req: httpx.Request) -> httpx.Response:
            sent.append(req.content.decode())
            return httpx.Response(status, json=body)

        return httpx.Client(transport=httpx.MockTransport(handler))

    assert auth.refresh_token_expires_in("claude", http_client=client(200, {"access_token": "x", "refresh_token_expires_in": 1629})) == 1629
    assert "grant_type=refresh_token" in sent[0] and "FIXTURE_REFRESH_SECRET" in sent[0]
    assert auth.refresh_token_expires_in("claude", http_client=client(200, {"access_token": "x"})) is None

    with pytest.raises(RuntimeError, match=r"HTTP 400, invalid_grant") as bad:
        auth.refresh_token_expires_in("claude", http_client=client(400, {"error": "invalid_grant", "error_description": "FIXTURE_REFRESH_SECRET"}))
    assert "SECRET" not in str(bad.value)
    with pytest.raises(RuntimeError, match=r"HTTP 500\)"):
        auth.refresh_token_expires_in("claude", http_client=client(500, {"error": "weird FIXTURE_CLIENT_SECRET"}))

    def down(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("FIXTURE_REFRESH_SECRET unreachable")

    with pytest.raises(RuntimeError, match="Network error") as net:
        auth.refresh_token_expires_in("claude", http_client=httpx.Client(transport=httpx.MockTransport(down)))
    assert "SECRET" not in str(net.value)


def test_cli_auth_status_warns_two_days_before_a_testing_grant_expires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("NN_GDOCS_CONFIG_DIR", str(cfg))
    for acct in ("agy", "claude", "codex"):
        _write_token_file(cfg, acct, _valid_token_payload(expired=False))
    monkeypatch.setattr(auth.Credentials, "refresh", lambda self, _req: None)
    expiry = {"agy": None, "claude": 1629, "codex": 5 * 24 * 3600}
    monkeypatch.setattr(cli, "refresh_token_expires_in", lambda acct: expiry[acct])
    orig_init = client_mod.GoogleDocsClient.__init__

    def patched_init(self, account=None, *, http_client=None, force_refresh=False):
        transport = httpx.MockTransport(lambda _r: httpx.Response(200, json={"email": f"{account}@example.com"}))
        orig_init(self, account=account, http_client=httpx.Client(transport=transport), force_refresh=force_refresh)

    monkeypatch.setattr(client_mod.GoogleDocsClient, "__init__", patched_init)

    assert cli.run_nn_gdocs_cli(["auth", "status"]) == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    by_name = {a["account"]: a for a in parsed["accounts"]}
    assert parsed["output_state"] == "ok"
    assert "refresh_token_expires_at" not in by_name["agy"]
    assert "refresh_token_expires_at" in by_name["codex"] and "warning" not in by_name["codex"]
    assert by_name["claude"]["warning"].startswith("claude: refresh token expires in 0.5 h (")
    assert "nn-gdocs auth login claude" in by_name["claude"]["warning"]
    assert parsed["warnings"] == [by_name["claude"]["warning"]]
    assert captured.err == f"nn-gdocs: {by_name['claude']['warning']}\n"

    # A failed expiry lookup warns but leaves a working account ok and the exit code 0.
    def lookup_fails(acct: str) -> int | None:
        raise RuntimeError(f"Refresh request for account {acct!r} failed (HTTP 500).")

    monkeypatch.setattr(cli, "refresh_token_expires_in", lookup_fails)
    assert cli.run_nn_gdocs_cli(["-a", "agy", "auth", "status"]) == 0
    failed = json.loads(capsys.readouterr().out)
    assert failed["output_state"] == "ok"
    assert failed["accounts"][0]["status"] == "ok"
    assert failed["accounts"][0]["refresh_token_expiry_error"] == "Refresh request for account 'agy' failed (HTTP 500)."
    assert failed["warnings"] == ["agy: could not check the refresh token expiry: Refresh request for account 'agy' failed (HTTP 500)."]
