# vendor/codex_lm.py — ChatGPT/Codex DSPy BaseLM adapter (Phase 2: token manager only).
# CodexLM (BaseLM inference class) is Phase 3 and is NOT implemented here.
"""CodexTokenManager — PKCE / device-flow OAuth for the ChatGPT-Codex path.

Manages the two-step token lifecycle:

1. Authorization-code + PKCE flow (browser-based) → access + refresh tokens
   cached on disk at ``~/.config/codex-dspy/token.json``.
2. Automatic silent refresh via the stored refresh_token when the access
   token nears expiry.  Falls back to a headless device-auth flow when
   no browser is available.

Usage (Phase 3 will wrap this in a ``CodexLM(BaseLM)`` class)::

    from vendor.codex_lm import CodexTokenManager

    mgr = CodexTokenManager()
    token = mgr.get_token()       # triggers auth on first run
    acct  = mgr.get_account_id()  # JWT-decode the cached access token
"""

import base64
import hashlib
import json
import logging
import os
import secrets
import socket
import threading
import time
import webbrowser
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlencode, urlparse

import requests

from vendor._lm_common import _make_retry_session, decode_jwt_claim

logger = logging.getLogger(__name__)


class CodexTokenManager:
    """
    Manages the ChatGPT / Codex OAuth PKCE token lifecycle.

    Three-step flow (mirrors ``CopilotTokenManager`` structure):

    1. In-memory cache with expiry check (~60s buffer).
    2. Disk cache (``~/.config/codex-dspy/token.json``).
    3. Refresh via ``refresh_token``; fall back to full PKCE auth-code flow
       (browser + localhost callback) or headless device-auth flow.

    Security note: The localhost callback server *always* binds to
    ``127.0.0.1`` (or the ``CODEX_OAUTH_CALLBACK_HOST`` override) and never
    to ``0.0.0.0``.
    """

    # -----------------------------------------------------------------------
    # OAuth constants — do NOT alter; ported verbatim from the pi project.
    # -----------------------------------------------------------------------

    CLIENT_ID: str = "app_EMoamEEZ73f0CkXaXp7hrann"
    ORIGINATOR: str = "pi"  # Class constant — trivially swappable if upstream changes.

    AUTHORIZE_URL: str = "https://auth.openai.com/oauth/authorize"
    TOKEN_URL: str = "https://auth.openai.com/oauth/token"

    # Headless / device-auth fallback endpoints.
    DEVICE_USERCODE_URL: str = "https://auth.openai.com/api/accounts/deviceauth/usercode"
    DEVICE_POLL_URL: str = "https://auth.openai.com/api/accounts/deviceauth/token"
    DEVICE_VERIFY_URL: str = "https://auth.openai.com/codex/device"
    DEVICE_REDIRECT_URI: str = "https://auth.openai.com/deviceauth/callback"

    SCOPE: str = "openid profile email offline_access"

    # How many seconds before actual expiry we consider the token stale.
    _EXPIRY_BUFFER_SECONDS: int = 60

    # -----------------------------------------------------------------------
    # JWT claim path for the Codex account id.
    # -----------------------------------------------------------------------

    _ACCOUNT_ID_PATH: List[str] = ["https://api.openai.com/auth", "chatgpt_account_id"]

    def __init__(self, config_dir: Optional[str] = None) -> None:
        """
        Args:
            config_dir: Directory used for the on-disk token cache.
                        Defaults to ``~/.config/codex-dspy``.
        """
        self.config_dir = Path(config_dir or Path.home() / ".config" / "codex-dspy")
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.token_file = self.config_dir / "token.json"

        self.lock = threading.Lock()

        # In-memory access token state.
        self._access_token_cache: Optional[str] = None
        self._token_expires_at: float = 0.0

        # On-disk token cache (populated by _load_cached_token / _save_token).
        self._token_cache: Optional[Dict[str, Any]] = None

        # Callback server configuration (overridable via env for containers).
        self._callback_host: str = os.environ.get("CODEX_OAUTH_CALLBACK_HOST", "127.0.0.1")
        self._callback_port: int = int(os.environ.get("CODEX_OAUTH_CALLBACK_PORT", "1455"))

        self._http = _make_retry_session()

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def get_token(self, force_refresh: bool = False) -> str:
        """Return a valid access token, refreshing as necessary.

        Flow:
          1. Return the in-memory cached token if it has not yet expired
             (unless *force_refresh* is ``True``).
          2. Load the disk-cached token if it is still valid.
          3. Try a silent refresh using the stored refresh_token.
          4. Fall back to the full PKCE auth-code / device-auth flow.

        Args:
            force_refresh: When ``True`` skip the in-memory and disk caches
                           and always acquire a fresh token.

        Returns:
            A valid access token string.
        """
        with self.lock:
            # 1. In-memory cache (skipped when force_refresh=True).
            if not force_refresh:
                if (
                    self._access_token_cache is not None
                    and time.time() < self._token_expires_at - self._EXPIRY_BUFFER_SECONDS
                ):
                    logger.debug("Using cached in-memory access token")
                    return self._access_token_cache

            # 2. Disk cache (skipped when force_refresh=True).
            if not force_refresh:
                disk = self._load_cached_token()
                if disk and self._is_token_valid(disk):
                    self._update_memory_cache(disk)
                    logger.debug("Using disk-cached access token")
                    return disk["access_token"]

            # 3. Try refresh.
            disk = self._load_cached_token()
            refresh_token_val = disk.get("refresh_token") if disk else None
            if refresh_token_val:
                try:
                    token_data = self._refresh(refresh_token_val)
                    prepared = self._prepare_token_data(token_data)
                    self._save_token(prepared)
                    self._update_memory_cache(prepared)
                    logger.info("Access token refreshed successfully")
                    return prepared["access_token"]
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Token refresh failed: %s — falling back to auth-code flow", exc
                    )

            # 4. Full auth-code / device flow.
            token_data = self._run_auth_code_flow()
            prepared = self._prepare_token_data(token_data)
            self._save_token(prepared)
            self._update_memory_cache(prepared)
            return prepared["access_token"]

    def get_account_id(self) -> Optional[str]:
        """JWT-decode the cached access token and return the Codex account id.

        Returns ``None`` if no token is cached or the claim is absent.
        No signature verification is performed.
        """
        if not self._access_token_cache:
            return None
        return decode_jwt_claim(self._access_token_cache, self._ACCOUNT_ID_PATH)

    # -----------------------------------------------------------------------
    # PKCE helpers
    # -----------------------------------------------------------------------

    def _generate_pkce(self) -> Tuple[str, str]:
        """Generate a PKCE (verifier, challenge) pair.

        Returns:
            A ``(verifier, challenge)`` tuple where both values are
            base64url-encoded strings without padding (RFC 7636).

            * verifier  — 32 random bytes → base64url (no padding)
            * challenge — SHA-256(verifier.encode('ascii')) → base64url (no padding)
        """
        raw = os.urandom(32)
        verifier = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
        digest = hashlib.sha256(verifier.encode("ascii")).digest()
        challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
        return verifier, challenge

    def _build_authorize_url(self, challenge: str, state: str) -> str:
        """Assemble the PKCE authorization URL with all required parameters.

        Args:
            challenge: The PKCE code_challenge (base64url, no padding).
            state: A random hex state value (16 bytes → 32 hex chars).

        Returns:
            The full authorization URL as a string.
        """
        params: Dict[str, str] = {
            "client_id": self.CLIENT_ID,
            "response_type": "code",
            "redirect_uri": f"http://localhost:{self._callback_port}/auth/callback",
            "scope": self.SCOPE,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "id_token_add_organizations": "true",
            "codex_cli_simplified_flow": "true",
            "originator": self.ORIGINATOR,
            "state": state,
        }
        return f"{self.AUTHORIZE_URL}?{urlencode(params)}"

    # -----------------------------------------------------------------------
    # Token exchange / refresh
    # -----------------------------------------------------------------------

    def _exchange_code(self, code: str, verifier: str) -> Dict[str, Any]:
        """Exchange an authorization code for tokens (PKCE auth-code flow).

        Args:
            code: The authorization code received in the callback.
            verifier: The PKCE code_verifier matching the challenge used in the
                      authorization request.

        Returns:
            The raw token response dict from the authorization server.
        """
        redirect_uri = f"http://localhost:{self._callback_port}/auth/callback"
        resp = self._http.post(
            self.TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
                "client_id": self.CLIENT_ID,
                "code_verifier": verifier,
            },
        )
        resp.raise_for_status()
        return resp.json()

    def _refresh(self, refresh_token: str) -> Dict[str, Any]:
        """Silently refresh the access token using a stored refresh_token.

        Args:
            refresh_token: The refresh token from a previous token response.

        Returns:
            The raw token response dict from the authorization server.
        """
        resp = self._http.post(
            self.TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": self.CLIENT_ID,
            },
        )
        resp.raise_for_status()
        return resp.json()

    # -----------------------------------------------------------------------
    # Auth-code flow (browser + localhost callback server)
    # -----------------------------------------------------------------------

    def _run_auth_code_flow(self) -> Dict[str, Any]:
        """Run the PKCE authorization-code flow.

        Opens a browser window at the authorization URL and starts a temporary
        HTTP server on ``_callback_host:_callback_port`` to receive the redirect.

        Falls back to the device-auth flow if the browser cannot be opened or
        the callback server fails to start.

        Returns:
            The raw token response dict (includes access_token, refresh_token,
            expires_in, …).
        """
        try:
            return self._browser_auth_flow()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Browser auth flow failed: %s — falling back to device auth", exc
            )
            return self._device_auth_flow()

    def _browser_auth_flow(self) -> Dict[str, Any]:
        """Start the PKCE browser-based flow.

        1. Generate PKCE pair + state.
        2. Build authorize URL.
        3. Open browser.
        4. Start a one-shot HTTP server on 127.0.0.1:_callback_port.
        5. Extract ?code= from the callback.
        6. Exchange code for tokens.

        Returns:
            Raw token response dict.

        Raises:
            RuntimeError: If no authorization code is received in time.
        """
        verifier, challenge = self._generate_pkce()
        state = secrets.token_hex(16)
        url = self._build_authorize_url(challenge, state)

        received: Dict[str, Optional[str]] = {"code": None, "error": None}
        server_ready = threading.Event()

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                received["code"] = (qs.get("code") or [None])[0]
                received["error"] = (qs.get("error") or [None])[0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(
                    b"<html><body><p>Authentication complete. "
                    b"You may close this window.</p></body></html>"
                )

            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: N802
                pass  # Suppress default access log output.

        # Bind to the configured host (always 127.0.0.1 by default).
        server = HTTPServer((self._callback_host, self._callback_port), _Handler)

        def _serve() -> None:
            server_ready.set()
            server.handle_request()  # Process exactly one callback request.
            server.server_close()

        thread = threading.Thread(target=_serve, daemon=True)
        thread.start()
        server_ready.wait(timeout=5)

        logger.info("Opening browser for Codex authentication …")
        print(
            f"\n{'=' * 60}\n"
            f"Authenticate with ChatGPT / Codex:\n\n"
            f"  {url}\n\n"
            f"Waiting for callback on "
            f"http://{self._callback_host}:{self._callback_port}/auth/callback …\n"
            f"{'=' * 60}\n",
            flush=True,
        )
        webbrowser.open(url)

        thread.join(timeout=300)  # 5-minute window.

        code = received.get("code")
        if not code:
            error = received.get("error") or "timeout"
            raise RuntimeError(f"Browser auth flow did not receive a code: {error}")

        return self._exchange_code(code, verifier)

    # -----------------------------------------------------------------------
    # Device-auth fallback (headless / no browser)
    # -----------------------------------------------------------------------

    def _device_auth_flow(self) -> Dict[str, Any]:
        """Headless device-auth fallback (no browser required).

        1. POST to DEVICE_USERCODE_URL → get user_code.
        2. Display verification URL to the user.
        3. Poll DEVICE_POLL_URL until authorized.
        4. Exchange the device token using DEVICE_REDIRECT_URI.

        Returns:
            Raw token response dict.

        Raises:
            RuntimeError: If authorization times out or fails.
        """
        resp = self._http.post(
            self.DEVICE_USERCODE_URL,
            json={"client_id": self.CLIENT_ID},
        )
        resp.raise_for_status()
        device_data = resp.json()

        user_code = device_data.get("user_code", "")
        device_code = device_data.get("device_code", "")
        interval = int(device_data.get("interval", 5))

        print(
            f"\n{'=' * 60}\n"
            f"Authenticate with ChatGPT / Codex (headless):\n\n"
            f"1. Visit: {self.DEVICE_VERIFY_URL}\n"
            f"2. Enter code: {user_code}\n"
            f"3. Authorize the application\n"
            f"{'=' * 60}\n",
            flush=True,
        )

        for _ in range(120):  # 10-minute polling window.
            time.sleep(interval)
            poll_resp = self._http.post(
                self.DEVICE_POLL_URL,
                json={
                    "client_id": self.CLIENT_ID,
                    "device_code": device_code,
                    "redirect_uri": self.DEVICE_REDIRECT_URI,
                },
            )
            poll_resp.raise_for_status()
            poll_data = poll_resp.json()

            if "access_token" in poll_data:
                logger.info("Device auth flow completed successfully.")
                return poll_data

            error = poll_data.get("error", "")
            if error == "authorization_pending":
                continue
            if error == "slow_down":
                interval += 5
                continue
            raise RuntimeError(
                f"Device auth failed: {poll_data.get('error_description', error)}"
            )

        raise RuntimeError("Device auth flow timed out after 10 minutes.")

    # -----------------------------------------------------------------------
    # Token persistence helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _prepare_token_data(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Build a storable token dict from a raw OAuth response payload.

        Args:
            raw: The token response dict as returned by the authorization server.

        Returns:
            A normalized dict with ``access_token``, ``refresh_token``,
            ``token_type``, ``expires_at`` (ISO 8601) and ``acquired_at``.
        """
        now = datetime.now()
        expires_in = int(raw.get("expires_in", 3600))
        return {
            "access_token": raw["access_token"],
            "refresh_token": raw.get("refresh_token"),
            "token_type": raw.get("token_type", "Bearer"),
            "expires_at": (now + timedelta(seconds=expires_in)).isoformat(),
            "acquired_at": now.isoformat(),
        }

    def _save_token(self, token_data: Dict[str, Any]) -> None:
        """Persist *token_data* to disk with owner-only permissions (0o600).

        The ``chmod`` call is a no-op on Windows but harmless.

        Args:
            token_data: A normalized token dict (as returned by _prepare_token_data).
        """
        with open(self.token_file, "w") as fh:
            json.dump(token_data, fh, indent=2)
        try:
            os.chmod(self.token_file, 0o600)
        except OSError:
            pass  # Windows; best-effort only.
        self._token_cache = token_data
        logger.debug("Token persisted to %s", self.token_file)

    def _load_cached_token(self) -> Optional[Dict[str, Any]]:
        """Load the token from the in-memory cache or from disk.

        Returns ``None`` on any failure (missing file, JSON error, …).
        """
        if self._token_cache is not None:
            return self._token_cache
        if not self.token_file.exists():
            return None
        try:
            with open(self.token_file, "r") as fh:
                self._token_cache = json.load(fh)
            return self._token_cache
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to load token file: %s", exc)
            return None

    def _is_token_valid(self, token_data: Dict[str, Any]) -> bool:
        """Return ``True`` if *token_data* has a valid, non-expiring access token.

        Tokens with no ``expires_at`` field are treated as valid (the server
        will return 401 if they are actually stale, which will trigger a forced
        refresh).  Tokens with a parseable ``expires_at`` must have more than
        ``_EXPIRY_BUFFER_SECONDS`` remaining.
        """
        raw_expiry = token_data.get("expires_at")
        if not raw_expiry:
            return True
        try:
            expires_at = datetime.fromisoformat(raw_expiry)
        except ValueError:
            return True
        return datetime.now() < (expires_at - timedelta(seconds=self._EXPIRY_BUFFER_SECONDS))

    def _update_memory_cache(self, token_data: Dict[str, Any]) -> None:
        """Populate ``_access_token_cache`` and ``_token_expires_at`` from *token_data*.

        Args:
            token_data: A normalized token dict with at least ``access_token``
                        and an optional ``expires_at`` ISO string.
        """
        self._access_token_cache = token_data["access_token"]
        raw_expiry = token_data.get("expires_at")
        if raw_expiry:
            try:
                expires_at = datetime.fromisoformat(raw_expiry)
                self._token_expires_at = expires_at.timestamp()
            except ValueError:
                self._token_expires_at = time.time() + 3600
        else:
            self._token_expires_at = time.time() + 3600
