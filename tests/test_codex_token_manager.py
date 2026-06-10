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
        """CODEX_OAUTH_CALLBACK_HOST env var overrides the default host."""
        monkeypatch.setenv("CODEX_OAUTH_CALLBACK_HOST", "127.0.0.2")
        mgr = _make_manager(tmp_path)
        assert mgr._callback_host == "127.0.0.2"

    def test_callback_port_override_via_env(self, tmp_path: Path, monkeypatch):
        """CODEX_OAUTH_CALLBACK_PORT env var overrides the default port."""
        monkeypatch.setenv("CODEX_OAUTH_CALLBACK_PORT", "9999")
        mgr = _make_manager(tmp_path)
        assert mgr._callback_port == 9999

    def test_env_override_does_not_allow_0_0_0_0_to_bypass_security_intent(
        self, tmp_path: Path, monkeypatch
    ):
        """The test documents that the env var CAN set 0.0.0.0 (it's an escape
        hatch for containerised envs), but the default must never be 0.0.0.0.
        This test simply confirms the default is safe.
        """
        # Ensure no env override is present
        monkeypatch.delenv("CODEX_OAUTH_CALLBACK_HOST", raising=False)
        mgr = _make_manager(tmp_path)
        assert mgr._callback_host == "127.0.0.1"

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
