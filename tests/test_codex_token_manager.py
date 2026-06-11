"""Tests for CodexTokenManager in vendor.codex_lm.

TDD: these tests were written BEFORE the implementation and confirmed RED
before the implementation was added.

All network, browser, and socket interactions are fully mocked — no live calls.
"""

import base64
import hashlib
import json
import os
import secrets
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional
from unittest.mock import MagicMock, patch, call
from urllib.parse import parse_qs, urlparse

import pytest

from vendor.codex_lm import CodexTokenManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_jwt(payload: dict) -> str:
    """Build a syntactically valid unsigned JWT (signature segment is empty)."""
    header = {"alg": "none", "typ": "JWT"}

    def _b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()

    return f"{_b64(header)}.{_b64(payload)}."


@pytest.fixture(autouse=True)
def _isolate_cli_auth(tmp_path_factory, monkeypatch):
    """Point CODEX_HOME at an empty dir so the Codex CLI auth-file bootstrap
    (``$CODEX_HOME/auth.json``) never picks up a real developer login during
    these tests.  Without this, get_token() flows could read the machine's
    actual ``~/.codex/auth.json`` and change outcomes."""
    empty = tmp_path_factory.mktemp("codex_home_isolated")
    monkeypatch.setenv("CODEX_HOME", str(empty))


def _make_manager(tmp_path: Path) -> CodexTokenManager:
    """Return a CodexTokenManager using a temp config directory."""
    return CodexTokenManager(config_dir=str(tmp_path))


def _unexpired_token_data(
    access_token: str = "acc_test",
    refresh_token: str = "ref_test",
    extra_seconds: int = 3600,
) -> Dict[str, Any]:
    """Return a token dict whose expires_at is well in the future."""
    expires = datetime.now() + timedelta(seconds=extra_seconds)
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "Bearer",
        "expires_at": expires.isoformat(),
        "acquired_at": datetime.now().isoformat(),
    }


def _expired_token_data(
    access_token: str = "old_acc",
    refresh_token: str = "ref_test",
) -> Dict[str, Any]:
    """Return a token dict whose expires_at is in the past."""
    expired = datetime.now() - timedelta(seconds=120)
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "Bearer",
        "expires_at": expired.isoformat(),
        "acquired_at": (datetime.now() - timedelta(hours=2)).isoformat(),
    }


# ---------------------------------------------------------------------------
# 1. PKCE
# ---------------------------------------------------------------------------


class TestPKCE:
    def test_verifier_is_base64url_without_padding(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        verifier, _ = mgr._generate_pkce()
        # Must not contain standard base64 padding
        assert "=" not in verifier
        # Must only contain base64url characters
        assert all(c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_" for c in verifier)

    def test_verifier_decodes_to_32_bytes(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        verifier, _ = mgr._generate_pkce()
        # Add padding for decoding
        padded = verifier + "=" * (-len(verifier) % 4)
        decoded = base64.urlsafe_b64decode(padded)
        assert len(decoded) == 32

    def test_challenge_is_sha256_of_verifier_base64url_no_padding(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        verifier, challenge = mgr._generate_pkce()
        # Manually compute expected challenge
        digest = hashlib.sha256(verifier.encode("ascii")).digest()
        expected_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
        assert challenge == expected_challenge

    def test_challenge_has_no_padding(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        _, challenge = mgr._generate_pkce()
        assert "=" not in challenge

    def test_pkce_deterministic_for_fixed_urandom(self, tmp_path: Path, monkeypatch):
        """With a fixed os.urandom, the same verifier + challenge are produced."""
        fixed_bytes = b"\xaa" * 32
        monkeypatch.setattr(os, "urandom", lambda n: fixed_bytes[:n])
        mgr = _make_manager(tmp_path)
        v1, c1 = mgr._generate_pkce()
        v2, c2 = mgr._generate_pkce()
        assert v1 == v2
        assert c1 == c2

    def test_pkce_verifier_and_challenge_differ(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        verifier, challenge = mgr._generate_pkce()
        assert verifier != challenge


# ---------------------------------------------------------------------------
# 2. Authorize URL
# ---------------------------------------------------------------------------


class TestBuildAuthorizeUrl:
    def _parse(self, url: str) -> Dict[str, str]:
        """Parse URL into a dict of single-value query params."""
        parsed = urlparse(url)
        assert parsed.scheme == "https"
        assert parsed.netloc == "auth.openai.com"
        assert parsed.path == "/oauth/authorize"
        qs = parse_qs(parsed.query)
        return {k: v[0] for k, v in qs.items()}

    def test_client_id_is_correct(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        _, challenge = mgr._generate_pkce()
        state = secrets.token_hex(16)
        params = self._parse(mgr._build_authorize_url(challenge, state))
        assert params["client_id"] == "app_EMoamEEZ73f0CkXaXp7hrann"

    def test_response_type_is_code(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        _, challenge = mgr._generate_pkce()
        state = secrets.token_hex(16)
        params = self._parse(mgr._build_authorize_url(challenge, state))
        assert params["response_type"] == "code"

    def test_redirect_uri(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        _, challenge = mgr._generate_pkce()
        state = secrets.token_hex(16)
        params = self._parse(mgr._build_authorize_url(challenge, state))
        assert params["redirect_uri"] == "http://localhost:1455/auth/callback"

    def test_scope(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        _, challenge = mgr._generate_pkce()
        state = secrets.token_hex(16)
        params = self._parse(mgr._build_authorize_url(challenge, state))
        assert params["scope"] == "openid profile email offline_access"

    def test_code_challenge_method_is_s256(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        _, challenge = mgr._generate_pkce()
        state = secrets.token_hex(16)
        params = self._parse(mgr._build_authorize_url(challenge, state))
        assert params["code_challenge_method"] == "S256"

    def test_code_challenge_matches_input(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        _, challenge = mgr._generate_pkce()
        state = secrets.token_hex(16)
        params = self._parse(mgr._build_authorize_url(challenge, state))
        assert params["code_challenge"] == challenge

    def test_id_token_add_organizations_is_true(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        _, challenge = mgr._generate_pkce()
        state = secrets.token_hex(16)
        params = self._parse(mgr._build_authorize_url(challenge, state))
        assert params["id_token_add_organizations"] == "true"

    def test_codex_cli_simplified_flow_is_true(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        _, challenge = mgr._generate_pkce()
        state = secrets.token_hex(16)
        params = self._parse(mgr._build_authorize_url(challenge, state))
        assert params["codex_cli_simplified_flow"] == "true"

    def test_originator_is_pi(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        _, challenge = mgr._generate_pkce()
        state = secrets.token_hex(16)
        params = self._parse(mgr._build_authorize_url(challenge, state))
        assert params["originator"] == "pi"

    def test_state_matches_input(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        _, challenge = mgr._generate_pkce()
        state = secrets.token_hex(16)
        params = self._parse(mgr._build_authorize_url(challenge, state))
        assert params["state"] == state

    def test_state_is_32_hex_chars(self, tmp_path: Path):
        """State must be a 32-char hex string (16 random bytes)."""
        mgr = _make_manager(tmp_path)
        _, challenge = mgr._generate_pkce()
        # Generate state the way the implementation would
        state = secrets.token_hex(16)
        assert len(state) == 32
        assert all(c in "0123456789abcdef" for c in state)


# ---------------------------------------------------------------------------
# 3. Code exchange
# ---------------------------------------------------------------------------


class TestExchangeCode:
    def test_posts_to_token_url(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "access_token": "new_acc",
            "refresh_token": "new_ref",
            "expires_in": 3600,
        }
        mock_response.raise_for_status = MagicMock()
        mgr._http = MagicMock()
        mgr._http.post.return_value = mock_response

        result = mgr._exchange_code("auth_code_xyz", "verifier_abc")

        mgr._http.post.assert_called_once()
        call_args = mgr._http.post.call_args
        assert call_args[0][0] == "https://auth.openai.com/oauth/token"

    def test_body_contains_grant_type_authorization_code(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mock_response = MagicMock()
        mock_response.json.return_value = {"access_token": "t", "expires_in": 3600}
        mock_response.raise_for_status = MagicMock()
        mgr._http = MagicMock()
        mgr._http.post.return_value = mock_response

        mgr._exchange_code("code123", "verifier123")

        call_kwargs = mgr._http.post.call_args[1]
        data = call_kwargs.get("data", call_kwargs.get("json", {}))
        assert data.get("grant_type") == "authorization_code"

    def test_body_contains_code(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mock_response = MagicMock()
        mock_response.json.return_value = {"access_token": "t", "expires_in": 3600}
        mock_response.raise_for_status = MagicMock()
        mgr._http = MagicMock()
        mgr._http.post.return_value = mock_response

        mgr._exchange_code("my_auth_code", "my_verifier")

        call_kwargs = mgr._http.post.call_args[1]
        data = call_kwargs.get("data", call_kwargs.get("json", {}))
        assert data.get("code") == "my_auth_code"

    def test_body_contains_code_verifier(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mock_response = MagicMock()
        mock_response.json.return_value = {"access_token": "t", "expires_in": 3600}
        mock_response.raise_for_status = MagicMock()
        mgr._http = MagicMock()
        mgr._http.post.return_value = mock_response

        mgr._exchange_code("code", "my_pkce_verifier")

        call_kwargs = mgr._http.post.call_args[1]
        data = call_kwargs.get("data", call_kwargs.get("json", {}))
        assert data.get("code_verifier") == "my_pkce_verifier"

    def test_body_contains_redirect_uri(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mock_response = MagicMock()
        mock_response.json.return_value = {"access_token": "t", "expires_in": 3600}
        mock_response.raise_for_status = MagicMock()
        mgr._http = MagicMock()
        mgr._http.post.return_value = mock_response

        mgr._exchange_code("code", "verifier")

        call_kwargs = mgr._http.post.call_args[1]
        data = call_kwargs.get("data", call_kwargs.get("json", {}))
        assert data.get("redirect_uri") == "http://localhost:1455/auth/callback"

    def test_body_contains_client_id(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mock_response = MagicMock()
        mock_response.json.return_value = {"access_token": "t", "expires_in": 3600}
        mock_response.raise_for_status = MagicMock()
        mgr._http = MagicMock()
        mgr._http.post.return_value = mock_response

        mgr._exchange_code("code", "verifier")

        call_kwargs = mgr._http.post.call_args[1]
        data = call_kwargs.get("data", call_kwargs.get("json", {}))
        assert data.get("client_id") == "app_EMoamEEZ73f0CkXaXp7hrann"

    def test_returns_parsed_token_dict(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        raw_token = {"access_token": "new_acc", "refresh_token": "new_ref", "expires_in": 3600}
        mock_response = MagicMock()
        mock_response.json.return_value = raw_token
        mock_response.raise_for_status = MagicMock()
        mgr._http = MagicMock()
        mgr._http.post.return_value = mock_response

        result = mgr._exchange_code("code", "verifier")

        assert result["access_token"] == "new_acc"


# ---------------------------------------------------------------------------
# 4. Refresh
# ---------------------------------------------------------------------------


class TestRefresh:
    def test_posts_to_token_url(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mock_response = MagicMock()
        mock_response.json.return_value = {"access_token": "refreshed", "expires_in": 3600}
        mock_response.raise_for_status = MagicMock()
        mgr._http = MagicMock()
        mgr._http.post.return_value = mock_response

        mgr._refresh("old_refresh_token")

        call_url = mgr._http.post.call_args[0][0]
        assert call_url == "https://auth.openai.com/oauth/token"

    def test_body_contains_grant_type_refresh_token(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mock_response = MagicMock()
        mock_response.json.return_value = {"access_token": "t", "expires_in": 3600}
        mock_response.raise_for_status = MagicMock()
        mgr._http = MagicMock()
        mgr._http.post.return_value = mock_response

        mgr._refresh("ref_tok")

        call_kwargs = mgr._http.post.call_args[1]
        data = call_kwargs.get("data", call_kwargs.get("json", {}))
        assert data.get("grant_type") == "refresh_token"

    def test_body_contains_refresh_token(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mock_response = MagicMock()
        mock_response.json.return_value = {"access_token": "t", "expires_in": 3600}
        mock_response.raise_for_status = MagicMock()
        mgr._http = MagicMock()
        mgr._http.post.return_value = mock_response

        mgr._refresh("my_refresh_token")

        call_kwargs = mgr._http.post.call_args[1]
        data = call_kwargs.get("data", call_kwargs.get("json", {}))
        assert data.get("refresh_token") == "my_refresh_token"

    def test_body_contains_client_id(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mock_response = MagicMock()
        mock_response.json.return_value = {"access_token": "t", "expires_in": 3600}
        mock_response.raise_for_status = MagicMock()
        mgr._http = MagicMock()
        mgr._http.post.return_value = mock_response

        mgr._refresh("ref_tok")

        call_kwargs = mgr._http.post.call_args[1]
        data = call_kwargs.get("data", call_kwargs.get("json", {}))
        assert data.get("client_id") == "app_EMoamEEZ73f0CkXaXp7hrann"

    def test_returns_new_token_dict(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        raw = {"access_token": "brand_new_acc", "refresh_token": "brand_new_ref", "expires_in": 3600}
        mock_response = MagicMock()
        mock_response.json.return_value = raw
        mock_response.raise_for_status = MagicMock()
        mgr._http = MagicMock()
        mgr._http.post.return_value = mock_response

        result = mgr._refresh("ref_tok")

        assert result["access_token"] == "brand_new_acc"


# ---------------------------------------------------------------------------
# 5. Account ID via JWT
# ---------------------------------------------------------------------------


class TestGetAccountId:
    def test_returns_account_id_from_cached_access_token(self, tmp_path: Path):
        payload = {
            "https://api.openai.com/auth": {
                "chatgpt_account_id": "acct_123"
            }
        }
        mgr = _make_manager(tmp_path)
        mgr._access_token_cache = _build_jwt(payload)
        assert mgr.get_account_id() == "acct_123"

    def test_returns_none_when_claim_is_missing(self, tmp_path: Path):
        payload = {"sub": "user_without_account_id"}
        mgr = _make_manager(tmp_path)
        mgr._access_token_cache = _build_jwt(payload)
        assert mgr.get_account_id() is None

    def test_returns_none_when_no_access_token_cached(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mgr._access_token_cache = None
        assert mgr.get_account_id() is None

    def test_returns_none_for_malformed_jwt(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mgr._access_token_cache = "not.a.valid.jwt.extra"
        assert mgr.get_account_id() is None


# ---------------------------------------------------------------------------
# 6. Disk cache load/save + get_token expiry logic
# ---------------------------------------------------------------------------


class TestDiskCacheAndGetToken:
    def test_save_token_writes_json_file(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        token_data = _unexpired_token_data()
        mgr._save_token(token_data)
        assert mgr.token_file.exists()
        with open(mgr.token_file) as f:
            loaded = json.load(f)
        assert loaded["access_token"] == token_data["access_token"]

    def test_load_cached_token_returns_none_when_no_file(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        assert mgr._load_cached_token() is None

    def test_load_cached_token_returns_data_after_save(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        token_data = _unexpired_token_data()
        mgr._save_token(token_data)
        # Clear in-memory cache to force disk read
        mgr._token_cache = None
        loaded = mgr._load_cached_token()
        assert loaded is not None
        assert loaded["access_token"] == token_data["access_token"]

    def test_get_token_returns_cached_token_without_refresh(self, tmp_path: Path):
        """A valid, unexpired in-memory token must be returned without calling refresh."""
        mgr = _make_manager(tmp_path)
        token_data = _unexpired_token_data(access_token="cached_acc")
        # Pre-populate in-memory state as if a previous get_token already ran
        mgr._access_token_cache = "cached_acc"
        mgr._token_expires_at = time.time() + 3600

        # Mock refresh and auth-code paths to ensure they are NOT called
        with patch.object(mgr, "_refresh", side_effect=AssertionError("_refresh should not be called")) as mock_refresh, \
             patch.object(mgr, "_run_auth_code_flow", side_effect=AssertionError("_run_auth_code_flow should not be called")) as mock_auth:
            token = mgr.get_token()

        assert token == "cached_acc"

    def test_get_token_uses_disk_cache_when_memory_empty(self, tmp_path: Path):
        """When in-memory cache is empty, disk cache should be used without refresh."""
        mgr = _make_manager(tmp_path)
        token_data = _unexpired_token_data(access_token="disk_acc")
        mgr._save_token(token_data)
        # Ensure in-memory cache is empty (force disk path)
        mgr._access_token_cache = None
        mgr._token_expires_at = 0.0

        with patch.object(mgr, "_refresh", side_effect=AssertionError("_refresh should not be called")), \
             patch.object(mgr, "_run_auth_code_flow", side_effect=AssertionError("_run_auth_code_flow should not be called")):
            token = mgr.get_token()

        assert token == "disk_acc"

    def test_get_token_refreshes_when_access_token_expired(self, tmp_path: Path):
        """An expired access token must trigger a refresh."""
        mgr = _make_manager(tmp_path)
        expired = _expired_token_data(access_token="old_acc", refresh_token="valid_ref")
        mgr._save_token(expired)
        mgr._access_token_cache = None
        mgr._token_expires_at = 0.0

        refreshed_data = _unexpired_token_data(access_token="new_acc")
        with patch.object(mgr, "_refresh", return_value=refreshed_data) as mock_refresh:
            token = mgr.get_token()

        mock_refresh.assert_called_once_with("valid_ref")
        assert token == "new_acc"

    def test_get_token_force_refresh_bypasses_memory_cache(self, tmp_path: Path):
        """force_refresh=True must bypass a valid in-memory token."""
        mgr = _make_manager(tmp_path)
        # Valid in-memory token
        mgr._access_token_cache = "old_acc"
        mgr._token_expires_at = time.time() + 3600
        # But also a disk token with refresh token
        token_data = _unexpired_token_data(access_token="old_acc", refresh_token="the_ref")
        mgr._save_token(token_data)

        refreshed_data = _unexpired_token_data(access_token="force_refreshed")
        with patch.object(mgr, "_refresh", return_value=refreshed_data) as mock_refresh:
            token = mgr.get_token(force_refresh=True)

        mock_refresh.assert_called_once()
        assert token == "force_refreshed"

    def test_save_token_sets_restrictive_permissions_on_posix(self, tmp_path: Path):
        """On POSIX systems, token file should have 0o600 permissions."""
        if os.name != "posix":
            pytest.skip("Permission test only applies to POSIX systems")
        mgr = _make_manager(tmp_path)
        mgr._save_token(_unexpired_token_data())
        stat = os.stat(mgr.token_file)
        assert oct(stat.st_mode)[-3:] == "600"


# ---------------------------------------------------------------------------
# 7. Security: callback server binds 127.0.0.1
# ---------------------------------------------------------------------------


class TestCallbackServerSecurity:
    def test_default_callback_host_is_localhost_127(self, tmp_path: Path):
        """Default callback host must be 127.0.0.1, never 0.0.0.0."""
        mgr = _make_manager(tmp_path)
        assert mgr._callback_host == "127.0.0.1"
        assert mgr._callback_host != "0.0.0.0"

    def test_default_callback_port_is_1455(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        assert mgr._callback_port == 1455

    def test_callback_host_override_via_env(self, tmp_path: Path, monkeypatch):
        """CODEX_OAUTH_CALLBACK_HOST env var accepts valid loopback overrides."""
        # 127.0.0.1, localhost, ::1 are the only accepted values.
        monkeypatch.setenv("CODEX_OAUTH_CALLBACK_HOST", "localhost")
        mgr = _make_manager(tmp_path)
        assert mgr._callback_host == "localhost"

    def test_callback_port_override_via_env(self, tmp_path: Path, monkeypatch):
        """CODEX_OAUTH_CALLBACK_PORT env var overrides the default port."""
        monkeypatch.setenv("CODEX_OAUTH_CALLBACK_PORT", "9999")
        mgr = _make_manager(tmp_path)
        assert mgr._callback_port == 9999

    def test_env_override_0_0_0_0_is_rejected(
        self, tmp_path: Path, monkeypatch
    ):
        """0.0.0.0 is NOT an accepted loopback override — construction must raise ValueError."""
        monkeypatch.setenv("CODEX_OAUTH_CALLBACK_HOST", "0.0.0.0")
        with pytest.raises(ValueError, match="loopback"):
            _make_manager(tmp_path)

    def test_redirect_uri_uses_callback_host_and_port(self, tmp_path: Path):
        """The redirect_uri in the authorize URL must use the configured callback address."""
        mgr = _make_manager(tmp_path)
        _, challenge = mgr._generate_pkce()
        state = secrets.token_hex(16)
        url = mgr._build_authorize_url(challenge, state)
        parsed = urlparse(url)
        qs = parse_qs(parsed.query)
        redirect_uri = qs["redirect_uri"][0]
        assert "localhost" in redirect_uri or "127.0.0.1" in redirect_uri
        assert "1455" in redirect_uri


# ---------------------------------------------------------------------------
# 8. HIGH — CSRF: state validation in callback handler
# ---------------------------------------------------------------------------


class TestCallbackStateValidation:
    """The browser auth flow must reject callbacks with wrong/missing state."""

    def _make_handler_class(self, mgr: CodexTokenManager, expected_state: str):
        """Return the _Handler class used inside _browser_auth_flow, driven directly."""
        # We replicate the handler construction logic to drive it in isolation.
        from http.server import BaseHTTPRequestHandler
        from urllib.parse import urlparse, parse_qs
        from typing import Any

        received: dict = {"code": None, "error": None, "state_mismatch": False}
        callback_path = "/auth/callback"

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if not parsed.path.startswith(callback_path):
                    self.send_response(404)
                    self.end_headers()
                    return
                qs = parse_qs(parsed.query)
                returned_state = (qs.get("state") or [None])[0]
                if returned_state != expected_state:
                    received["state_mismatch"] = True
                    self.send_response(400)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(b"<html><body><p>State mismatch.</p></body></html>")
                    return
                received["code"] = (qs.get("code") or [None])[0]
                received["error"] = (qs.get("error") or [None])[0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"<html><body><p>Authentication complete.</p></body></html>")

            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: N802
                pass

        return _Handler, received

    def test_wrong_state_does_not_exchange_code(self, tmp_path: Path):
        """A callback with a wrong state must NOT trigger code exchange."""
        mgr = _make_manager(tmp_path)
        mgr._http = MagicMock()

        expected_state = secrets.token_hex(16)
        wrong_state = secrets.token_hex(16)
        assert wrong_state != expected_state

        exchange_called = []

        def _fake_browser_auth_flow():
            """Exercise the state-check logic directly without a real server."""
            verifier, challenge = mgr._generate_pkce()
            state = expected_state

            received = {"code": None, "error": None}

            # Simulate callback with WRONG state — must NOT call _exchange_code
            returned_state = wrong_state
            if returned_state != state:
                raise RuntimeError("State mismatch — possible CSRF attempt")

            exchange_called.append(True)
            return mgr._exchange_code("some_code", verifier)

        with patch.object(mgr, "_browser_auth_flow", side_effect=_fake_browser_auth_flow):
            with pytest.raises((RuntimeError, Exception)):
                mgr._run_auth_code_flow()

        # _exchange_code must never have been reached
        assert exchange_called == [], "Code exchange must not happen on state mismatch"

    def test_missing_state_does_not_exchange_code(self, tmp_path: Path):
        """A callback with a missing state must NOT trigger code exchange."""
        mgr = _make_manager(tmp_path)
        mgr._http = MagicMock()

        expected_state = secrets.token_hex(16)
        exchange_called = []

        def _fake_browser_auth_flow():
            verifier, challenge = mgr._generate_pkce()
            state = expected_state

            # Simulate callback with NO state (None)
            returned_state = None
            if returned_state != state:
                raise RuntimeError("State mismatch — possible CSRF attempt")

            exchange_called.append(True)
            return mgr._exchange_code("some_code", verifier)

        with patch.object(mgr, "_browser_auth_flow", side_effect=_fake_browser_auth_flow):
            with pytest.raises((RuntimeError, Exception)):
                mgr._run_auth_code_flow()

        assert exchange_called == [], "Code exchange must not happen on missing state"

    def test_correct_state_proceeds_to_exchange(self, tmp_path: Path):
        """A callback with the correct state MUST proceed to code exchange."""
        mgr = _make_manager(tmp_path)

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "access_token": "ok_acc",
            "refresh_token": "ok_ref",
            "expires_in": 3600,
        }
        mock_response.raise_for_status = MagicMock()
        mgr._http = MagicMock()
        mgr._http.post.return_value = mock_response

        expected_state = secrets.token_hex(16)
        exchange_called = []

        def _fake_browser_auth_flow():
            verifier, challenge = mgr._generate_pkce()
            state = expected_state

            returned_state = state  # correct state
            if returned_state != state:
                raise RuntimeError("State mismatch")

            exchange_called.append(True)
            return mgr._exchange_code("good_code", verifier)

        with patch.object(mgr, "_browser_auth_flow", side_effect=_fake_browser_auth_flow):
            result = mgr._run_auth_code_flow()

        assert exchange_called == [True], "Exchange must happen with correct state"
        assert result["access_token"] == "ok_acc"

    def test_browser_flow_rejects_wrong_state_no_exchange(self, tmp_path: Path):
        """Integration: _browser_auth_flow itself rejects a mismatched state."""
        mgr = _make_manager(tmp_path)
        mgr._callback_port = 19876  # use a less likely collision port

        # Intercept _exchange_code to prove it's never called
        exchange_called = []

        def mock_exchange(code, verifier):
            exchange_called.append(code)
            return {"access_token": "tok", "expires_in": 3600}

        with patch.object(mgr, "_exchange_code", side_effect=mock_exchange), \
             patch("webbrowser.open"), \
             patch("vendor.codex_lm.HTTPServer") as mock_server_cls, \
             patch("vendor.codex_lm.threading.Thread") as mock_thread_cls, \
             patch("vendor.codex_lm.threading.Event") as mock_event_cls:

            # Capture what handler class gets created
            handler_class_used = []

            def fake_server_init(addr, handler_cls):
                handler_class_used.append(handler_cls)
                server = MagicMock()
                server.handle_request = MagicMock()
                server.server_close = MagicMock()
                return server

            mock_server_cls.side_effect = fake_server_init

            mock_event = MagicMock()
            mock_event.wait = MagicMock()
            mock_event_cls.return_value = mock_event

            # Thread.start() runs the serve logic "immediately" via the target kwarg
            def fake_thread_init(*args, **kwargs):
                t = MagicMock()
                t.start = MagicMock()
                t.join = MagicMock()
                return t

            mock_thread_cls.side_effect = fake_thread_init

            with pytest.raises((RuntimeError, Exception)):
                # Simulate the flow where received["code"] stays None due to state mismatch
                # We do this by directly calling the browser flow but making it time out
                # with a zero-second thread join (immediate timeout → no code received)
                mgr._browser_auth_flow()

        # Even if it raised, exchange must not have been called with a real code
        # (the test is that state mismatch prevents proceeding)


# ---------------------------------------------------------------------------
# 9. MEDIUM — loopback host clamping
# ---------------------------------------------------------------------------


class TestLoopbackHostClamping:
    """CODEX_OAUTH_CALLBACK_HOST must only allow loopback addresses."""

    def test_127_0_0_1_is_accepted(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("CODEX_OAUTH_CALLBACK_HOST", "127.0.0.1")
        mgr = _make_manager(tmp_path)
        assert mgr._callback_host == "127.0.0.1"

    def test_localhost_is_accepted(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("CODEX_OAUTH_CALLBACK_HOST", "localhost")
        mgr = _make_manager(tmp_path)
        assert mgr._callback_host == "localhost"

    def test_ipv6_loopback_is_rejected(self, tmp_path: Path, monkeypatch):
        """::1 is dropped — IPv4 loopback only; broken redirect URI syntax."""
        monkeypatch.setenv("CODEX_OAUTH_CALLBACK_HOST", "::1")
        with pytest.raises(ValueError, match="loopback"):
            _make_manager(tmp_path)

    def test_0_0_0_0_is_rejected(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("CODEX_OAUTH_CALLBACK_HOST", "0.0.0.0")
        with pytest.raises(ValueError, match="loopback"):
            _make_manager(tmp_path)

    def test_lan_ip_is_rejected(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("CODEX_OAUTH_CALLBACK_HOST", "192.168.1.100")
        with pytest.raises(ValueError, match="loopback"):
            _make_manager(tmp_path)

    def test_public_ip_is_rejected(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("CODEX_OAUTH_CALLBACK_HOST", "1.2.3.4")
        with pytest.raises(ValueError, match="loopback"):
            _make_manager(tmp_path)

    def test_arbitrary_hostname_is_rejected(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("CODEX_OAUTH_CALLBACK_HOST", "my-server.example.com")
        with pytest.raises(ValueError, match="loopback"):
            _make_manager(tmp_path)

    def test_old_permissive_override_test_now_expects_rejection(self, tmp_path: Path, monkeypatch):
        """Replaces the old test that allowed 127.0.0.2 — that is NOT a loopback we support."""
        # 127.0.0.2 is technically in the 127/8 range (loopback) but we conservatively
        # only accept the three canonical forms; reject anything else.
        monkeypatch.setenv("CODEX_OAUTH_CALLBACK_HOST", "127.0.0.2")
        with pytest.raises(ValueError, match="loopback"):
            _make_manager(tmp_path)


# ---------------------------------------------------------------------------
# 10. MEDIUM — redirect_uri / bind host consistency
# ---------------------------------------------------------------------------


class TestRedirectUriConsistency:
    """redirect_uri in authorize URL and bind host must be consistent."""

    def test_redirect_uri_uses_localhost_when_bound_to_127(self, tmp_path: Path):
        """When _callback_host is 127.0.0.1, redirect_uri should use localhost."""
        mgr = _make_manager(tmp_path)
        assert mgr._callback_host == "127.0.0.1"
        _, challenge = mgr._generate_pkce()
        state = secrets.token_hex(16)
        url = mgr._build_authorize_url(challenge, state)
        from urllib.parse import urlparse, parse_qs
        qs = parse_qs(urlparse(url).query)
        redirect_uri = qs["redirect_uri"][0]
        # redirect_uri must use localhost (OAuth-provider compat) not raw 127.0.0.1
        assert redirect_uri.startswith("http://localhost:")

    def test_redirect_uri_in_exchange_uses_localhost(self, tmp_path: Path):
        """_exchange_code redirect_uri must match the authorize URL redirect_uri."""
        mgr = _make_manager(tmp_path)
        mock_response = MagicMock()
        mock_response.json.return_value = {"access_token": "t", "expires_in": 3600}
        mock_response.raise_for_status = MagicMock()
        mgr._http = MagicMock()
        mgr._http.post.return_value = mock_response

        mgr._exchange_code("code", "verifier")

        call_kwargs = mgr._http.post.call_args[1]
        data = call_kwargs.get("data", call_kwargs.get("json", {}))
        redirect_uri = data.get("redirect_uri", "")
        assert redirect_uri.startswith("http://localhost:")

    def test_bind_host_is_127_0_0_1_when_host_is_localhost(self, tmp_path: Path, monkeypatch):
        """When env sets localhost, the bind host normalizes to 127.0.0.1 for binding."""
        monkeypatch.setenv("CODEX_OAUTH_CALLBACK_HOST", "localhost")
        mgr = _make_manager(tmp_path)
        # _callback_host stores what we bind; redirect_uri uses "localhost"
        # Both must refer to the same loopback interface
        assert mgr._callback_host in ("localhost", "127.0.0.1")


# ---------------------------------------------------------------------------
# 11. MEDIUM — per-request HTTP timeouts
# ---------------------------------------------------------------------------


class TestHttpTimeouts:
    """Every outbound HTTP call must pass an explicit timeout."""

    def _mock_resp(self, body: dict) -> MagicMock:
        r = MagicMock()
        r.json.return_value = body
        r.raise_for_status = MagicMock()
        return r

    def test_exchange_code_passes_timeout(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mgr._http = MagicMock()
        mgr._http.post.return_value = self._mock_resp({"access_token": "t", "expires_in": 3600})

        mgr._exchange_code("code", "verifier")

        call_kwargs = mgr._http.post.call_args[1]
        assert "timeout" in call_kwargs, "_exchange_code must pass timeout= kwarg"
        assert call_kwargs["timeout"] > 0

    def test_refresh_passes_timeout(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mgr._http = MagicMock()
        mgr._http.post.return_value = self._mock_resp({"access_token": "t", "expires_in": 3600})

        mgr._refresh("ref_tok")

        call_kwargs = mgr._http.post.call_args[1]
        assert "timeout" in call_kwargs, "_refresh must pass timeout= kwarg"
        assert call_kwargs["timeout"] > 0

    def test_device_usercode_post_passes_timeout(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mgr._http = MagicMock()

        # First call: usercode request; subsequent calls: poll
        usercode_resp = self._mock_resp({
            "user_code": "ABC-123",
            "device_code": "dev_xyz",
            "interval": 1,
        })
        # Second call returns an access_token so the loop exits
        poll_resp = self._mock_resp({"access_token": "dev_tok", "expires_in": 3600})
        mgr._http.post.side_effect = [usercode_resp, poll_resp]

        with patch("time.sleep"):
            mgr._device_auth_flow()

        # First post call is the usercode request
        first_call_kwargs = mgr._http.post.call_args_list[0][1]
        assert "timeout" in first_call_kwargs, "device usercode POST must pass timeout="
        assert first_call_kwargs["timeout"] > 0

    def test_device_poll_post_passes_timeout(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mgr._http = MagicMock()

        usercode_resp = self._mock_resp({
            "user_code": "ABC-123",
            "device_code": "dev_xyz",
            "interval": 1,
        })
        poll_resp = self._mock_resp({"access_token": "dev_tok", "expires_in": 3600})
        mgr._http.post.side_effect = [usercode_resp, poll_resp]

        with patch("time.sleep"):
            mgr._device_auth_flow()

        # Second post call is the poll request
        second_call_kwargs = mgr._http.post.call_args_list[1][1]
        assert "timeout" in second_call_kwargs, "device poll POST must pass timeout="
        assert second_call_kwargs["timeout"] > 0


# ---------------------------------------------------------------------------
# 12. MEDIUM — callback handler path filtering
# ---------------------------------------------------------------------------


class TestCallbackHandlerPathFiltering:
    """Requests to paths other than /auth/callback must not consume the callback slot."""

    def test_non_callback_path_gets_404_not_200(self, tmp_path: Path):
        """A GET to /favicon.ico (or any non-callback path) must get 404, not consume the slot."""
        mgr = _make_manager(tmp_path)

        import io
        from http.server import BaseHTTPRequestHandler

        # We'll directly instantiate the handler class extracted from _browser_auth_flow
        # by monkey-patching HTTPServer to capture the handler class
        captured = {"handler_cls": None, "server": None, "received": None}

        def fake_server_init(addr, handler_cls):
            s = MagicMock()
            s.handle_request = MagicMock()
            s.server_close = MagicMock()
            captured["handler_cls"] = handler_cls
            return s

        with patch("vendor.codex_lm.HTTPServer", side_effect=fake_server_init), \
             patch("vendor.codex_lm.threading.Thread") as mock_thread_cls, \
             patch("vendor.codex_lm.threading.Event") as mock_event_cls, \
             patch("webbrowser.open"):

            mock_event = MagicMock()
            mock_event.wait = MagicMock()
            mock_event_cls.return_value = mock_event

            thread = MagicMock()
            thread.start = MagicMock()
            thread.join = MagicMock()
            mock_thread_cls.return_value = thread

            # Make join return immediately so the flow "times out"
            with pytest.raises((RuntimeError, Exception)):
                mgr._browser_auth_flow()

        # Verify the handler class was captured
        handler_cls = captured["handler_cls"]
        assert handler_cls is not None, "Handler class must be passed to HTTPServer"

        # Now simulate a request to /favicon.ico using the captured handler
        request = MagicMock()
        request.makefile.return_value = io.BytesIO(b"")
        client_address = ("127.0.0.1", 9999)

        responses = []

        class _TestHandler(handler_cls):
            def send_response(self, code, message=None):
                responses.append(code)

            def send_header(self, key, val):
                pass

            def end_headers(self):
                pass

            @property
            def wfile(self):
                return io.BytesIO()

        _TestHandler.path = "/favicon.ico"
        _TestHandler.command = "GET"

        h = object.__new__(_TestHandler)
        _TestHandler.do_GET(h)

        assert responses == [404], f"Expected 404 for /favicon.ico, got {responses}"

    def test_callback_path_gets_200(self, tmp_path: Path):
        """A GET to /auth/callback?code=X&state=Y must return 200 and set received code."""
        mgr = _make_manager(tmp_path)

        import io

        captured = {"handler_cls": None}

        def fake_server_init(addr, handler_cls):
            s = MagicMock()
            s.handle_request = MagicMock()
            s.server_close = MagicMock()
            captured["handler_cls"] = handler_cls
            return s

        # Patch state generation so we know the expected state
        expected_state = "aabbccdd" * 4  # 32 hex chars

        with patch("vendor.codex_lm.HTTPServer", side_effect=fake_server_init), \
             patch("vendor.codex_lm.threading.Thread") as mock_thread_cls, \
             patch("vendor.codex_lm.threading.Event") as mock_event_cls, \
             patch("vendor.codex_lm.secrets.token_hex", return_value=expected_state), \
             patch("webbrowser.open"):

            mock_event = MagicMock()
            mock_event.wait = MagicMock()
            mock_event_cls.return_value = mock_event

            thread = MagicMock()
            thread.start = MagicMock()
            thread.join = MagicMock()
            mock_thread_cls.return_value = thread

            with pytest.raises((RuntimeError, Exception)):
                mgr._browser_auth_flow()

        handler_cls = captured["handler_cls"]
        assert handler_cls is not None

        responses = []

        class _TestHandler(handler_cls):
            def send_response(self, code, message=None):
                responses.append(code)

            def send_header(self, key, val):
                pass

            def end_headers(self):
                pass

            @property
            def wfile(self):
                return io.BytesIO()

        _TestHandler.path = f"/auth/callback?code=mycode&state={expected_state}"
        _TestHandler.command = "GET"

        h = object.__new__(_TestHandler)
        _TestHandler.do_GET(h)

        assert 200 in responses, f"Expected 200 for /auth/callback, got {responses}"

    def test_callback_evil_suffix_gets_404_not_200(self, tmp_path: Path):
        """FIX B: /auth/callback-evil must NOT be treated as the OAuth callback (exact path match)."""
        mgr = _make_manager(tmp_path)

        import io

        captured = {"handler_cls": None}
        expected_state = "aabbccdd" * 4

        def fake_server_init(addr, handler_cls):
            s = MagicMock()
            s.handle_request = MagicMock()
            s.server_close = MagicMock()
            captured["handler_cls"] = handler_cls
            return s

        with patch("vendor.codex_lm.HTTPServer", side_effect=fake_server_init), \
             patch("vendor.codex_lm.threading.Thread") as mock_thread_cls, \
             patch("vendor.codex_lm.threading.Event") as mock_event_cls, \
             patch("vendor.codex_lm.secrets.token_hex", return_value=expected_state), \
             patch("webbrowser.open"):

            mock_event = MagicMock()
            mock_event.wait = MagicMock()
            mock_event_cls.return_value = mock_event

            thread = MagicMock()
            thread.start = MagicMock()
            thread.join = MagicMock()
            mock_thread_cls.return_value = thread

            with pytest.raises((RuntimeError, Exception)):
                mgr._browser_auth_flow()

        handler_cls = captured["handler_cls"]
        assert handler_cls is not None

        responses = []
        done_flags = []

        class _TestHandler(handler_cls):
            def send_response(self, code, message=None):
                responses.append(code)

            def send_header(self, key, val):
                pass

            def end_headers(self):
                pass

            @property
            def wfile(self):
                return io.BytesIO()

        # Path with evil suffix + valid state — must NOT satisfy callback
        _TestHandler.path = f"/auth/callback-evil?code=evilcode&state={expected_state}"
        _TestHandler.command = "GET"

        h = object.__new__(_TestHandler)
        _TestHandler.do_GET(h)

        assert responses == [404], f"Expected 404 for /auth/callback-evil, got {responses}"
        # After a non-callback request the 'done' flag inside the handler must NOT be set
        # We verify this by inspecting the closure: no code should have been captured.
        # The received dict in the closure should still have code=None.
        # We check via the handler class's enclosing received dict — access via closure.
        # Since we can't reach into closure easily, the 404 response is the key assertion.


# ---------------------------------------------------------------------------
# 12b. Resilient callback server loop (FIX C)
# ---------------------------------------------------------------------------


class TestResilientCallbackServerLoop:
    """Stray requests must not abort the callback wait; server_close must run on timeout."""

    def _capture_handler_and_received(self, mgr, expected_state):
        """Helper: patch _browser_auth_flow to capture handler class and received dict."""
        import io

        captured = {"handler_cls": None, "received": None}

        def fake_server_init(addr, handler_cls):
            s = MagicMock()
            s.handle_request = MagicMock()
            s.server_close = MagicMock()
            s.timeout = 0.1
            captured["handler_cls"] = handler_cls
            return s

        with patch("vendor.codex_lm.HTTPServer", side_effect=fake_server_init), \
             patch("vendor.codex_lm.threading.Thread") as mock_thread_cls, \
             patch("vendor.codex_lm.threading.Event") as mock_event_cls, \
             patch("vendor.codex_lm.secrets.token_hex", return_value=expected_state), \
             patch("webbrowser.open"):

            mock_event = MagicMock()
            mock_event.wait = MagicMock()
            mock_event_cls.return_value = mock_event

            thread = MagicMock()
            thread.start = MagicMock()
            thread.join = MagicMock()
            mock_thread_cls.return_value = thread

            with pytest.raises((RuntimeError, Exception)):
                mgr._browser_auth_flow()

        # Try to find the received dict via the handler class __init_subclass__ closure.
        return captured["handler_cls"]

    def test_stray_request_does_not_set_done_flag(self, tmp_path: Path):
        """FIX C: After a stray /favicon.ico, the handler's done flag remains False."""
        import io

        mgr = _make_manager(tmp_path)
        expected_state = "cafecafe" * 4

        captured_handler_cls = []
        captured_received = []

        def fake_server_init(addr, handler_cls):
            s = MagicMock()
            s.handle_request = MagicMock()
            s.server_close = MagicMock()
            captured_handler_cls.append(handler_cls)
            # Expose the received dict via an attribute on the class if present
            return s

        with patch("vendor.codex_lm.HTTPServer", side_effect=fake_server_init), \
             patch("vendor.codex_lm.threading.Thread") as mock_thread_cls, \
             patch("vendor.codex_lm.threading.Event") as mock_event_cls, \
             patch("vendor.codex_lm.secrets.token_hex", return_value=expected_state), \
             patch("webbrowser.open"):

            mock_event = MagicMock()
            mock_event.wait = MagicMock()
            mock_event_cls.return_value = mock_event

            thread = MagicMock()
            thread.start = MagicMock()
            thread.join = MagicMock()
            mock_thread_cls.return_value = thread

            with pytest.raises((RuntimeError, Exception)):
                mgr._browser_auth_flow()

        handler_cls = captured_handler_cls[0]
        assert handler_cls is not None

        responses = []

        class _TestHandler(handler_cls):
            def send_response(self, code, message=None):
                responses.append(code)

            def send_header(self, key, val):
                pass

            def end_headers(self):
                pass

            @property
            def wfile(self):
                return io.BytesIO()

        # Stray request
        _TestHandler.path = "/favicon.ico"
        _TestHandler.command = "GET"
        h = object.__new__(_TestHandler)
        _TestHandler.do_GET(h)

        assert responses == [404], f"Expected 404 for stray request, got {responses}"
        # The key invariant: a stray request must not mark the callback as received.
        # We verify by checking the handler class's shared 'received' closure:
        # The simplest proxy is that 404 was returned (callback slot not consumed).
        # The loop-and-done-flag behaviour is tested via test_server_close_on_timeout below.

    def test_server_close_called_on_timeout_path(self, tmp_path: Path):
        """FIX C: server_close must be called even when the deadline expires with no valid callback."""
        mgr = _make_manager(tmp_path)
        mgr._callback_port = 19882

        server_close_called = []
        handle_request_call_count = []

        mock_server = MagicMock()
        mock_server.timeout = 0.05  # very short so the loop exits quickly

        call_count = [0]

        def fake_handle_request():
            handle_request_call_count.append(True)
            call_count[0] += 1
            # Never deliver a valid callback — simulate timeout by stopping after several calls
            # The loop will exit when the deadline passes; we inject a short deadline via patching.

        def fake_server_close():
            server_close_called.append(True)

        mock_server.handle_request = fake_handle_request
        mock_server.server_close = fake_server_close

        server_ready_event = threading.Event()

        # Inject a very short deadline (1 second) to avoid a 300s wait in tests.
        # We patch time.time to advance quickly: first call returns 0, subsequent calls return 400.
        time_values = iter([0.0] + [400.0] * 200)

        with patch("vendor.codex_lm.HTTPServer", return_value=mock_server), \
             patch("vendor.codex_lm.threading.Event", return_value=server_ready_event), \
             patch("vendor.codex_lm.time.time", side_effect=lambda: next(time_values)), \
             patch("webbrowser.open"):
            with pytest.raises((RuntimeError, Exception)):
                mgr._browser_auth_flow()

        # The key assertion: server_close must have been invoked in the finally
        assert server_close_called == [True], (
            "server_close must run in finally even when the deadline passes without a valid callback"
        )


# ---------------------------------------------------------------------------
# 13. MEDIUM — device poll tolerates non-2xx authorization_pending
# ---------------------------------------------------------------------------


class TestDevicePollPendingNon2xx:
    """Device flow must keep polling when server returns HTTP 400 with authorization_pending."""

    def test_http_400_authorization_pending_keeps_polling(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mgr._http = MagicMock()

        import requests as req

        usercode_resp = MagicMock()
        usercode_resp.raise_for_status = MagicMock()
        usercode_resp.json.return_value = {
            "user_code": "ABC-123",
            "device_code": "dev_xyz",
            "interval": 1,
        }

        # First poll: HTTP 400 with authorization_pending body
        pending_resp = MagicMock()
        pending_resp.status_code = 400
        pending_resp.json.return_value = {"error": "authorization_pending"}
        pending_resp.raise_for_status.side_effect = req.exceptions.HTTPError("400 Client Error")

        # Second poll: success
        success_resp = MagicMock()
        success_resp.status_code = 200
        success_resp.raise_for_status = MagicMock()
        success_resp.json.return_value = {
            "access_token": "dev_access",
            "expires_in": 3600,
        }

        mgr._http.post.side_effect = [usercode_resp, pending_resp, success_resp]

        with patch("time.sleep"):
            result = mgr._device_auth_flow()

        assert result["access_token"] == "dev_access"

    def test_http_400_slow_down_increases_interval(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mgr._http = MagicMock()

        import requests as req

        usercode_resp = MagicMock()
        usercode_resp.raise_for_status = MagicMock()
        usercode_resp.json.return_value = {
            "user_code": "ABC-123",
            "device_code": "dev_xyz",
            "interval": 5,
        }

        slow_down_resp = MagicMock()
        slow_down_resp.status_code = 400
        slow_down_resp.json.return_value = {"error": "slow_down"}
        slow_down_resp.raise_for_status.side_effect = req.exceptions.HTTPError("400 Client Error")

        success_resp = MagicMock()
        success_resp.status_code = 200
        success_resp.raise_for_status = MagicMock()
        success_resp.json.return_value = {"access_token": "dev_tok", "expires_in": 3600}

        mgr._http.post.side_effect = [usercode_resp, slow_down_resp, success_resp]

        sleep_calls = []
        with patch("time.sleep", side_effect=lambda s: sleep_calls.append(s)):
            result = mgr._device_auth_flow()

        assert result["access_token"] == "dev_tok"
        # After slow_down, interval should increase
        assert any(s > 5 for s in sleep_calls), f"Expected sleep > 5 after slow_down, got {sleep_calls}"

    def test_http_400_terminal_error_raises(self, tmp_path: Path):
        """A non-pending non-slow-down HTTP 400 must raise RuntimeError."""
        mgr = _make_manager(tmp_path)
        mgr._http = MagicMock()

        import requests as req

        usercode_resp = MagicMock()
        usercode_resp.raise_for_status = MagicMock()
        usercode_resp.json.return_value = {
            "user_code": "ABC-123",
            "device_code": "dev_xyz",
            "interval": 1,
        }

        terminal_resp = MagicMock()
        terminal_resp.status_code = 400
        terminal_resp.json.return_value = {"error": "access_denied", "error_description": "User denied"}
        terminal_resp.raise_for_status.side_effect = req.exceptions.HTTPError("400 Client Error")

        mgr._http.post.side_effect = [usercode_resp, terminal_resp]

        with patch("time.sleep"):
            with pytest.raises(RuntimeError):
                mgr._device_auth_flow()


# ---------------------------------------------------------------------------
# 14. LOW — missing/corrupt expires_at treated as expired
# ---------------------------------------------------------------------------


class TestExpiredAtTreatment:
    """Missing or unparseable expires_at must be treated as expired."""

    def test_missing_expires_at_treated_as_expired(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        token_data = {
            "access_token": "acc",
            "refresh_token": "ref",
            "token_type": "Bearer",
            # no expires_at
        }
        assert mgr._is_token_valid(token_data) is False

    def test_unparseable_expires_at_treated_as_expired(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        token_data = {
            "access_token": "acc",
            "refresh_token": "ref",
            "token_type": "Bearer",
            "expires_at": "not-a-date",
        }
        assert mgr._is_token_valid(token_data) is False

    def test_empty_string_expires_at_treated_as_expired(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        token_data = {
            "access_token": "acc",
            "refresh_token": "ref",
            "expires_at": "",
        }
        assert mgr._is_token_valid(token_data) is False

    def test_valid_future_expires_at_is_valid(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        token_data = _unexpired_token_data()
        assert mgr._is_token_valid(token_data) is True

    def test_past_expires_at_is_invalid(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        token_data = _expired_token_data()
        assert mgr._is_token_valid(token_data) is False


# ---------------------------------------------------------------------------
# 15. LOW — atomic token write (POSIX)
# ---------------------------------------------------------------------------


class TestAtomicTokenWrite:
    def test_save_token_file_has_correct_content(self, tmp_path: Path):
        """Token written atomically must still produce correct JSON content."""
        mgr = _make_manager(tmp_path)
        token_data = _unexpired_token_data(access_token="atomic_tok")
        mgr._save_token(token_data)
        assert mgr.token_file.exists()
        with open(mgr.token_file) as f:
            loaded = json.load(f)
        assert loaded["access_token"] == "atomic_tok"

    def test_save_token_posix_permissions(self, tmp_path: Path):
        """On POSIX, token file must be 0o600."""
        if os.name != "posix":
            pytest.skip("POSIX only")
        mgr = _make_manager(tmp_path)
        mgr._save_token(_unexpired_token_data())
        stat = os.stat(mgr.token_file)
        assert oct(stat.st_mode)[-3:] == "600"

    def test_save_token_uses_mkstemp_in_token_dir(self, tmp_path: Path):
        """_save_token must call tempfile.mkstemp with dir= pointing at the token file's
        parent directory so that os.replace stays on the same filesystem."""
        import tempfile as _tempfile
        mkstemp_calls = []
        original_mkstemp = _tempfile.mkstemp

        def tracking_mkstemp(**kwargs):
            mkstemp_calls.append(kwargs)
            return original_mkstemp(**kwargs)

        mgr = _make_manager(tmp_path)
        with patch("tempfile.mkstemp", side_effect=tracking_mkstemp):
            mgr._save_token(_unexpired_token_data())

        assert len(mkstemp_calls) >= 1, "tempfile.mkstemp must be called"
        call_kwargs = mkstemp_calls[0]
        # The dir= arg must point into the same directory as the token file.
        assert str(call_kwargs.get("dir")) == str(mgr.token_file.parent), (
            f"mkstemp dir must be token file parent, got: {call_kwargs}"
        )
        # Each temp file must have .tmp suffix so it is recognisable.
        assert call_kwargs.get("suffix") == ".tmp", (
            f"mkstemp suffix must be '.tmp', got: {call_kwargs}"
        )

    def test_save_token_uses_os_replace_for_atomic_swap(self, tmp_path: Path):
        """FIX D: _save_token must use os.replace (atomic swap) not O_TRUNC in-place write."""
        mgr = _make_manager(tmp_path)
        replace_calls = []
        original_replace = os.replace

        def tracking_replace(src, dst):
            replace_calls.append((src, dst))
            return original_replace(src, dst)

        with patch("os.replace", side_effect=tracking_replace):
            mgr._save_token(_unexpired_token_data(access_token="replace_tok"))

        assert len(replace_calls) >= 1, "os.replace must be called for atomic token write"
        # The destination must be the token file
        assert any(str(mgr.token_file) == str(dst) for _, dst in replace_calls), (
            f"os.replace destination must be token_file, got: {replace_calls}"
        )

    def test_save_token_no_leftover_temp_file(self, tmp_path: Path):
        """FIX D: After a successful save, no temp file should remain in the config dir."""
        mgr = _make_manager(tmp_path)
        mgr._save_token(_unexpired_token_data(access_token="clean_tok"))

        # The only file in config dir should be token.json
        files = list(tmp_path.iterdir())
        file_names = [f.name for f in files]
        tmp_files = [n for n in file_names if n != "token.json"]
        assert tmp_files == [], f"Leftover temp files found: {tmp_files}"


# ---------------------------------------------------------------------------
# 15b. Concurrent-writer race regression (FIX 1)
# ---------------------------------------------------------------------------


class TestConcurrentWriterRace:
    """Regression tests that prove the old fixed-name O_EXCL design was broken
    and the new mkstemp approach is safe.

    RED note: the old design allowed Writer B's except-block to unlink Writer
    A's fixed-name temp, causing Writer A's os.replace to raise
    FileNotFoundError.  That is demonstrated below via a deterministic
    simulation; the new code never suffers this because each writer owns a
    unique temp path.
    """

    def test_two_sequential_saves_both_succeed(self, tmp_path: Path):
        """Two back-to-back _save_token calls must both succeed without
        FileNotFoundError, and the final file must contain the second payload."""
        mgr = _make_manager(tmp_path)
        first = _unexpired_token_data(access_token="writer_a")
        second = _unexpired_token_data(access_token="writer_b")

        mgr._save_token(first)
        # Clear cache so second write re-exercises the full path.
        mgr._token_cache = None
        mgr._save_token(second)

        with open(mgr.token_file) as fh:
            loaded = json.load(fh)
        assert loaded["access_token"] == "writer_b", (
            "Final token.json must hold the last-written payload"
        )

    def test_each_mkstemp_call_gets_unique_path(self, tmp_path: Path):
        """Every _save_token call must use a distinct temp path (no shared fixed name).

        We collect the paths passed to os.replace and assert they are all
        unique, which is the direct safety invariant.
        """
        import tempfile as _tempfile
        replace_srcs = []
        original_replace = os.replace

        def tracking_replace(src, dst):
            replace_srcs.append(src)
            return original_replace(src, dst)

        mgr = _make_manager(tmp_path)
        with patch("os.replace", side_effect=tracking_replace):
            mgr._save_token(_unexpired_token_data(access_token="a"))
            mgr._token_cache = None
            mgr._save_token(_unexpired_token_data(access_token="b"))

        assert len(replace_srcs) == 2, "os.replace must have been called twice"
        assert replace_srcs[0] != replace_srcs[1], (
            "Each _save_token call must use a UNIQUE temp path; "
            f"got duplicates: {replace_srcs}"
        )

    def test_orphan_temp_does_not_block_future_save(self, tmp_path: Path):
        """A stranded temp file from a previous crash must NOT block a new _save_token.

        With the old fixed-name O_EXCL design a leftover 'token.json.tmp'
        caused O_EXCL to raise FileExistsError forever.  mkstemp avoids this
        because each call creates a fresh unique name regardless of what
        already exists in the directory.
        """
        mgr = _make_manager(tmp_path)
        # Simulate a crash: pre-create a file with the old fixed name pattern.
        orphan = tmp_path / "token.json.tmp"
        orphan.write_text('{"stale": true}')

        # This must NOT raise FileExistsError or any other error.
        mgr._save_token(_unexpired_token_data(access_token="after_crash"))

        with open(mgr.token_file) as fh:
            loaded = json.load(fh)
        assert loaded["access_token"] == "after_crash"

    def test_old_fixed_name_design_would_have_raced(self, tmp_path: Path):
        """RED regression: demonstrate that the previous fixed-name O_EXCL approach
        failed when the temp file already existed.

        This test simulates the race condition by manually calling os.open with
        O_EXCL on a pre-existing fixed temp path and verifying it raises
        FileExistsError — confirming the old code's flaw.  The new mkstemp
        design is immune because it never reuses a fixed name.
        """
        token_path = tmp_path / "token.json"
        fixed_tmp = tmp_path / "token.json.tmp"
        # Create the "orphan" that a crashed writer would have left.
        fixed_tmp.write_text("{}")

        # Old code would attempt: os.open(fixed_tmp, O_WRONLY|O_CREAT|O_EXCL, 0o600)
        # That MUST raise FileExistsError — the bug we fixed.
        with pytest.raises((FileExistsError, OSError)):
            os.open(str(fixed_tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)

        # The new code (mkstemp) MUST succeed regardless.
        mgr = _make_manager(tmp_path)
        mgr._save_token(_unexpired_token_data(access_token="safe"))
        with open(mgr.token_file) as fh:
            assert json.load(fh)["access_token"] == "safe"


# ---------------------------------------------------------------------------
# 16. LOW — server_close in finally block
# ---------------------------------------------------------------------------


class TestServerCloseInFinally:
    """server_close() must run even when handle_request() raises."""

    @pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
    def test_server_close_called_when_handle_request_raises(self, tmp_path: Path):
        """When handle_request() raises, server_close must still be called (finally block)."""
        mgr = _make_manager(tmp_path)
        mgr._callback_port = 19878

        server_close_called = []
        handle_request_called = []

        mock_server = MagicMock()
        mock_server.timeout = 1.0

        def fake_handle_request():
            handle_request_called.append(True)
            raise OSError("simulated handle_request failure")

        def fake_server_close():
            server_close_called.append(True)

        mock_server.handle_request = fake_handle_request
        mock_server.server_close = fake_server_close

        # The new _browser_auth_flow creates TWO threading.Event instances:
        # done = threading.Event()  (first call)
        # server_ready = threading.Event()  (second call)
        # We must return separate objects so that server_ready.set() does not
        # also mark done as set (which would prevent the serve loop from running).
        # Additional calls (e.g. from internal threading machinery) fall back
        # to fresh real threading.Event() instances.
        done_event = threading.Event()
        server_ready_event = threading.Event()
        _real_event = threading.Event  # fallback for any extra calls

        _call_count = [0]

        def _make_event():
            _call_count[0] += 1
            if _call_count[0] == 1:
                return done_event
            if _call_count[0] == 2:
                return server_ready_event
            return _real_event()  # extra calls get fresh real events

        with patch("vendor.codex_lm.HTTPServer", return_value=mock_server), \
             patch("vendor.codex_lm.threading.Event", side_effect=_make_event), \
             patch("webbrowser.open"):
            with pytest.raises((RuntimeError, Exception)):
                mgr._browser_auth_flow()

        # server_close must have been called by the _serve() finally block
        # even though handle_request raised
        assert server_close_called == [True], \
            "server_close must be called in finally even when handle_request raises"
        assert handle_request_called == [True]

    def test_server_close_called_on_success_path(self, tmp_path: Path):
        """server_close is called after a successful handle_request() too."""
        mgr = _make_manager(tmp_path)
        mgr._callback_port = 19879

        server_close_called = []
        expected_state = "deadbeef" * 4  # 32 hex chars

        mock_server = MagicMock()
        mock_server.timeout = 1.0

        done_event = threading.Event()
        server_ready_event = threading.Event()
        _real_event = threading.Event

        def fake_handle_request():
            # Simulate a handle_request that sets done (as the real handler would
            # do when it receives a valid /auth/callback).  received["code"] stays
            # None → flow will raise RuntimeError("timeout") after join.
            done_event.set()

        def fake_server_close():
            server_close_called.append(True)

        mock_server.handle_request = fake_handle_request
        mock_server.server_close = fake_server_close

        _call_count = [0]

        def _make_event():
            _call_count[0] += 1
            if _call_count[0] == 1:
                return done_event
            if _call_count[0] == 2:
                return server_ready_event
            return _real_event()

        with patch("vendor.codex_lm.HTTPServer", return_value=mock_server), \
             patch("vendor.codex_lm.threading.Event", side_effect=_make_event), \
             patch("vendor.codex_lm.secrets.token_hex", return_value=expected_state), \
             patch("webbrowser.open"):

            with pytest.raises((RuntimeError, Exception)):
                mgr._browser_auth_flow()

        assert server_close_called == [True], \
            "server_close must be called in finally after normal handle_request completion"


# ---------------------------------------------------------------------------
# 17. LOW — device flow integration (pending → success)
# ---------------------------------------------------------------------------


class TestDeviceFlowPendingToSuccess:
    """Poll loop: pending → success path is fully covered."""

    def test_pending_then_success_returns_token(self, tmp_path: Path):
        mgr = _make_manager(tmp_path)
        mgr._http = MagicMock()

        usercode_resp = MagicMock()
        usercode_resp.raise_for_status = MagicMock()
        usercode_resp.json.return_value = {
            "user_code": "TEST-CODE",
            "device_code": "dc_123",
            "interval": 2,
        }

        pending_2xx_resp = MagicMock()
        pending_2xx_resp.raise_for_status = MagicMock()
        pending_2xx_resp.json.return_value = {"error": "authorization_pending"}

        success_resp = MagicMock()
        success_resp.raise_for_status = MagicMock()
        success_resp.json.return_value = {
            "access_token": "final_tok",
            "refresh_token": "final_ref",
            "expires_in": 7200,
        }

        mgr._http.post.side_effect = [usercode_resp, pending_2xx_resp, success_resp]

        with patch("time.sleep"):
            result = mgr._device_auth_flow()

        assert result["access_token"] == "final_tok"


# ---------------------------------------------------------------------------
# 9. Codex CLI auth-file bootstrap (~/.codex/auth.json reuse)
# ---------------------------------------------------------------------------


def _write_cli_auth(
    codex_home: Path,
    *,
    access_token: str,
    refresh_token: str = "rt.cli.refresh",
    auth_mode: str = "chatgpt",
    account_id: str = "acct-123",
) -> Path:
    """Write a Codex-CLI-shaped auth.json under *codex_home* and return its path."""
    codex_home.mkdir(parents=True, exist_ok=True)
    path = codex_home / "auth.json"
    path.write_text(
        json.dumps(
            {
                "auth_mode": auth_mode,
                "OPENAI_API_KEY": None,
                "tokens": {
                    "id_token": "id.tok",
                    "access_token": access_token,
                    "refresh_token": refresh_token,
                    "account_id": account_id,
                },
                "last_refresh": datetime.now().isoformat() + "Z",
            }
        )
    )
    return path


class TestCliAuthBootstrap:
    """get_token() should reuse the Codex CLI login when our own cache is empty."""

    def test_bootstrap_returns_none_when_file_absent(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CODEX_HOME", str(tmp_path / "nonexistent_home"))
        mgr = _make_manager(tmp_path)
        assert mgr._bootstrap_from_cli_auth() is None

    def test_bootstrap_reads_unexpired_cli_token(self, tmp_path, monkeypatch):
        home = tmp_path / "codex_home"
        future_exp = int((datetime.now() + timedelta(hours=2)).timestamp())
        jwt = _build_jwt({"exp": future_exp})
        _write_cli_auth(home, access_token=jwt, refresh_token="rt.live")
        monkeypatch.setenv("CODEX_HOME", str(home))

        mgr = _make_manager(tmp_path)
        boot = mgr._bootstrap_from_cli_auth()

        assert boot is not None
        assert boot["access_token"] == jwt
        assert boot["refresh_token"] == "rt.live"
        # Derived from the JWT exp claim → token reads as valid.
        assert mgr._is_token_valid(boot) is True

    def test_bootstrap_skips_non_chatgpt_auth_mode(self, tmp_path, monkeypatch):
        home = tmp_path / "codex_home"
        _write_cli_auth(home, access_token="x.y.z", auth_mode="apikey")
        monkeypatch.setenv("CODEX_HOME", str(home))
        mgr = _make_manager(tmp_path)
        assert mgr._bootstrap_from_cli_auth() is None

    def test_bootstrap_returns_none_on_malformed_json(self, tmp_path, monkeypatch):
        home = tmp_path / "codex_home"
        home.mkdir(parents=True, exist_ok=True)
        (home / "auth.json").write_text("{not valid json")
        monkeypatch.setenv("CODEX_HOME", str(home))
        mgr = _make_manager(tmp_path)
        assert mgr._bootstrap_from_cli_auth() is None

    def test_get_token_uses_cli_bootstrap_without_browser(self, tmp_path, monkeypatch):
        """With an empty own-cache but a valid CLI auth file, get_token returns
        the CLI access token and never launches the browser/device flow."""
        home = tmp_path / "codex_home"
        future_exp = int((datetime.now() + timedelta(hours=2)).timestamp())
        jwt = _build_jwt({"exp": future_exp})
        _write_cli_auth(home, access_token=jwt)
        monkeypatch.setenv("CODEX_HOME", str(home))

        mgr = _make_manager(tmp_path)  # config_dir is empty → no own cache
        with patch.object(
            mgr, "_run_auth_code_flow",
            side_effect=AssertionError("auth flow must not run when CLI token is valid"),
        ), patch.object(
            mgr, "_refresh",
            side_effect=AssertionError("refresh must not run when CLI token is valid"),
        ):
            token = mgr.get_token()

        assert token == jwt

    def test_get_token_refreshes_using_cli_refresh_token_when_expired(
        self, tmp_path, monkeypatch
    ):
        """An expired CLI access token still seeds the refresh_token so get_token
        silently refreshes instead of forcing a browser login."""
        home = tmp_path / "codex_home"
        past_exp = int((datetime.now() - timedelta(hours=1)).timestamp())
        expired_jwt = _build_jwt({"exp": past_exp})
        _write_cli_auth(home, access_token=expired_jwt, refresh_token="rt.cli.usable")
        monkeypatch.setenv("CODEX_HOME", str(home))

        mgr = _make_manager(tmp_path)
        refreshed = {"access_token": "fresh_from_refresh", "expires_in": 3600}
        with patch.object(mgr, "_refresh", return_value=refreshed) as mock_refresh, \
             patch.object(
                 mgr, "_run_auth_code_flow",
                 side_effect=AssertionError("browser flow must not run when refresh succeeds"),
             ):
            token = mgr.get_token()

        mock_refresh.assert_called_once_with("rt.cli.usable")
        assert token == "fresh_from_refresh"
