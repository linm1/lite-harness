# vendor/codex_lm.py — ChatGPT/Codex DSPy BaseLM adapter.
# Phase 2: CodexTokenManager.  Phase 3: CodexLM (BaseLM inference class).
"""CodexTokenManager and CodexLM — PKCE / device-flow OAuth and DSPy BaseLM for the ChatGPT-Codex path.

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
import tempfile
import threading
import time
import webbrowser
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlencode, urlparse

import requests

import asyncio

import dspy
from dspy.clients.base_lm import BaseLM

from vendor._lm_common import (
    ResponseCache,
    _ChatResponse,
    _make_retry_session,
    decode_jwt_claim,
)

logger = logging.getLogger(__name__)

# Loopback hosts accepted by CODEX_OAUTH_CALLBACK_HOST env override.
# IPv6 ::1 is intentionally excluded: it produces an invalid redirect URI
# (``http://::1:1455/...`` is broken IPv6 URL syntax) and the OAuth provider
# only needs ``localhost`` registered anyway.
_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})


def _validate_callback_host(host: str) -> str:
    """Validate that *host* is a loopback address; raise ``ValueError`` if not.

    Only ``127.0.0.1`` and ``localhost`` are accepted.  ``::1`` is explicitly
    rejected because an unbracketed IPv6 address in a redirect URI
    (``http://::1:1455/...``) is invalid URL syntax and the server setup is
    not IPv6-safe.  Any other value (including ``0.0.0.0`` or a LAN/public
    IP) is also rejected to prevent the OAuth callback server from binding on
    a non-loopback interface.

    Args:
        host: The host string to validate.

    Returns:
        The host string unchanged when valid.

    Raises:
        ValueError: When *host* is not a recognised loopback address.
    """
    if host not in _ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(
            f"CODEX_OAUTH_CALLBACK_HOST={host!r} is not a loopback address. "
            "Only '127.0.0.1' and 'localhost' are permitted (IPv6 ::1 is "
            "excluded — use 127.0.0.1 or localhost instead). "
            "Set CODEX_OAUTH_CALLBACK_HOST to one of those values (or leave "
            "it unset to use the default 127.0.0.1)."
        )
    return host


def _redirect_uri_host(callback_host: str) -> str:
    """Return the host to use in the OAuth redirect_uri for *callback_host*.

    When *callback_host* is ``127.0.0.1`` (the default bind address), the
    redirect_uri must use ``localhost`` for OAuth-provider compatibility.
    ``localhost`` is passed through unchanged.  Only ``127.0.0.1`` and
    ``localhost`` are valid inputs; ``::1`` is rejected at construction time
    by :func:`_validate_callback_host`.

    Args:
        callback_host: The validated loopback host string (``127.0.0.1`` or
            ``localhost``).

    Returns:
        ``"localhost"`` for ``127.0.0.1``; the input value otherwise.
    """
    if callback_host == "127.0.0.1":
        return "localhost"
    return callback_host


class CodexTokenManager:
    """
    Manages the ChatGPT / Codex OAuth PKCE token lifecycle.

    Three-step flow (mirrors ``CopilotTokenManager`` structure):

    1. In-memory cache with expiry check (~60s buffer).
    2. Disk cache (``~/.config/codex-dspy/token.json``).
    3. Refresh via ``refresh_token``; fall back to full PKCE auth-code flow
       (browser + localhost callback) or headless device-auth flow.

    Security note: The localhost callback server *always* binds to
    ``127.0.0.1`` (never ``0.0.0.0``).  The ``CODEX_OAUTH_CALLBACK_HOST``
    env override is validated at construction time — only ``127.0.0.1``
    and ``localhost`` are accepted (IPv6 ``::1`` is excluded due to broken
    redirect URI syntax); anything else raises ``ValueError`` immediately
    (fail-closed).
    """

    # -----------------------------------------------------------------------
    # OAuth constants — do NOT alter; ported verbatim from the pi project.
    # -----------------------------------------------------------------------

    CLIENT_ID: str = "app_EMoamEEZ73f0CkXaXp7hrann"
    ORIGINATOR: str = "pi"  # Class constant — trivially swappable if upstream changes.

    AUTHORIZE_URL: str = "https://auth.openai.com/oauth/authorize"
    TOKEN_URL: str = "https://auth.openai.com/oauth/token"

    # Codex CLI auth file — reused to bootstrap a token when our own cache is
    # empty, so a user already logged in via the Codex CLI (ChatGPT
    # subscription) is not forced through a fresh browser PKCE login.
    # Overridable via the CODEX_HOME env var (mirrors the Codex CLI itself).
    _CLI_AUTH_FILENAME: str = "auth.json"

    # Headless / device-auth fallback endpoints.
    DEVICE_USERCODE_URL: str = "https://auth.openai.com/api/accounts/deviceauth/usercode"
    DEVICE_POLL_URL: str = "https://auth.openai.com/api/accounts/deviceauth/token"
    DEVICE_VERIFY_URL: str = "https://auth.openai.com/codex/device"
    DEVICE_REDIRECT_URI: str = "https://auth.openai.com/deviceauth/callback"

    SCOPE: str = "openid profile email offline_access"

    # How many seconds before actual expiry we consider the token stale.
    _EXPIRY_BUFFER_SECONDS: int = 60

    # Timeout (seconds) applied to every outbound HTTP request.  A hung
    # connection will be aborted after this many seconds.
    REQUEST_TIMEOUT: int = 30

    # -----------------------------------------------------------------------
    # JWT claim path for the Codex account id.
    # -----------------------------------------------------------------------

    _ACCOUNT_ID_PATH: List[str] = ["https://api.openai.com/auth", "chatgpt_account_id"]

    def __init__(self, config_dir: Optional[str] = None) -> None:
        """
        Args:
            config_dir: Directory used for the on-disk token cache.
                        Defaults to ``~/.config/codex-dspy``.

        Raises:
            ValueError: If ``CODEX_OAUTH_CALLBACK_HOST`` is set to a
                        non-loopback address or to the unsupported ``::1``.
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

        # Callback server configuration — validated; only loopback addresses
        # are accepted.  Raises ValueError for non-loopback overrides.
        raw_host = os.environ.get("CODEX_OAUTH_CALLBACK_HOST", "127.0.0.1")
        self._callback_host: str = _validate_callback_host(raw_host)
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

            # 2. Disk cache (skipped when force_refresh=True).  Fall back to the
            #    Codex CLI's auth.json so an existing ChatGPT-subscription login
            #    is reused instead of forcing a fresh browser PKCE flow.
            if not force_refresh:
                disk = self._load_cached_token() or self._bootstrap_from_cli_auth()
                if disk and self._is_token_valid(disk):
                    self._update_memory_cache(disk)
                    logger.debug("Using disk-cached access token")
                    return disk["access_token"]

            # 3. Try refresh — prefer our own cache, then the CLI auth file.
            disk = self._load_cached_token() or self._bootstrap_from_cli_auth()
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

        The ``redirect_uri`` always uses ``localhost`` (not the raw bind
        address ``127.0.0.1``) for OAuth-provider compatibility, while the
        server actually binds to ``127.0.0.1`` — both refer to the same
        loopback interface.

        Args:
            challenge: The PKCE code_challenge (base64url, no padding).
            state: A random hex state value (16 bytes → 32 hex chars).

        Returns:
            The full authorization URL as a string.
        """
        redirect_host = _redirect_uri_host(self._callback_host)
        params: Dict[str, str] = {
            "client_id": self.CLIENT_ID,
            "response_type": "code",
            "redirect_uri": f"http://{redirect_host}:{self._callback_port}/auth/callback",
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

        The ``redirect_uri`` matches the one used in the authorization request
        (uses ``localhost`` regardless of bind address for provider compat).

        Args:
            code: The authorization code received in the callback.
            verifier: The PKCE code_verifier matching the challenge used in the
                      authorization request.

        Returns:
            The raw token response dict from the authorization server.
        """
        redirect_host = _redirect_uri_host(self._callback_host)
        redirect_uri = f"http://{redirect_host}:{self._callback_port}/auth/callback"
        resp = self._http.post(
            self.TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
                "client_id": self.CLIENT_ID,
                "code_verifier": verifier,
            },
            timeout=self.REQUEST_TIMEOUT,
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
            timeout=self.REQUEST_TIMEOUT,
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

    # How long (seconds) the callback server waits for a valid OAuth callback.
    _CALLBACK_TIMEOUT_SECONDS: int = 300

    def _browser_auth_flow(self) -> Dict[str, Any]:
        """Start the PKCE browser-based flow.

        1. Generate PKCE pair + state.
        2. Build authorize URL.
        3. Open browser.
        4. Start a bounded-loop HTTP server on ``_callback_host:_callback_port``
           that handles requests until a valid ``/auth/callback`` arrives OR the
           ``_CALLBACK_TIMEOUT_SECONDS`` deadline passes.
        5. Extract ?code= and validate ?state= from the callback.
        6. Exchange code for tokens.

        Security: the callback handler validates that the returned ``state``
        matches the one we sent; a mismatch is treated as a possible CSRF
        attempt and the flow fails without exchanging the code.

        Only requests whose path is *exactly* ``/auth/callback`` are treated
        as the OAuth callback.  Any other path (e.g. ``/favicon.ico``,
        ``/auth/callback-evil``) gets a 404 and does NOT end the wait — the
        loop continues until a valid callback or the deadline.

        ``server_close()`` is guaranteed to run in a ``finally`` block so
        the ephemeral port is always released, even when the deadline expires
        with no callback received.

        Returns:
            Raw token response dict.

        Raises:
            RuntimeError: If ``webbrowser.open()`` returns ``False`` (no browser
                          available), if no authorization code is received in time,
                          or if the returned state does not match the expected state.
        """
        verifier, challenge = self._generate_pkce()
        state = secrets.token_hex(16)
        url = self._build_authorize_url(challenge, state)

        received: Dict[str, Optional[str]] = {"code": None, "error": None}
        done = threading.Event()
        server_ready = threading.Event()

        # Capture ``state`` in the closure so the handler can validate it.
        expected_state = state
        callback_path = "/auth/callback"

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                # FIX B: exact path match — prefix match wrongly accepts
                # paths like /auth/callback-evil.
                if parsed.path != callback_path:
                    self.send_response(404)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(b"<html><body><p>Not found.</p></body></html>")
                    # Do NOT set done — loop continues to wait for real callback.
                    return

                qs = parse_qs(parsed.query)
                returned_state = (qs.get("state") or [None])[0]

                # CSRF check: reject if state is missing or doesn't match.
                if returned_state != expected_state:
                    received["error"] = "state_mismatch"
                    self.send_response(400)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(
                        b"<html><body><p>Authentication failed: state mismatch. "
                        b"Possible CSRF attempt. You may close this window.</p></body></html>"
                    )
                    done.set()
                    return

                received["code"] = (qs.get("code") or [None])[0]
                received["error"] = (qs.get("error") or [None])[0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(
                    b"<html><body><p>Authentication complete. "
                    b"You may close this window.</p></body></html>"
                )
                done.set()

            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: N802
                pass  # Suppress default access log output.

        # Bind to the configured host (always a loopback address).
        server = HTTPServer((self._callback_host, self._callback_port), _Handler)
        # Use a short per-call timeout so handle_request() is non-blocking-ish;
        # the loop checks the deadline after each call.
        server.timeout = 1.0

        def _serve() -> None:
            server_ready.set()
            deadline = time.time() + self._CALLBACK_TIMEOUT_SECONDS
            try:
                # FIX C: loop until done or deadline — a stray request does NOT
                # end the wait because the handler only sets done for a valid
                # /auth/callback.  server.timeout ensures handle_request() yields
                # periodically so the deadline check runs.
                while not done.is_set() and time.time() < deadline:
                    server.handle_request()
            finally:
                # FIX C: server_close() ALWAYS runs here — even on deadline
                # expiry — so the ephemeral port is always released.
                server.server_close()

        thread = threading.Thread(target=_serve, daemon=True)
        thread.start()
        server_ready.wait(timeout=5)

        logger.info("Opening browser for Codex authentication …")
        redirect_host = _redirect_uri_host(self._callback_host)
        print(
            f"\n{'=' * 60}\n"
            f"Authenticate with ChatGPT / Codex:\n\n"
            f"  {url}\n\n"
            f"Waiting for callback on "
            f"http://{redirect_host}:{self._callback_port}/auth/callback …\n"
            f"{'=' * 60}\n",
            flush=True,
        )
        browser_launched = webbrowser.open(url)
        if not browser_launched:
            # Stop the callback server promptly instead of leaving the serving
            # thread looping until the full callback deadline: signal the serve
            # loop to exit and explicitly close the server to release the
            # ephemeral port, then raise WITHOUT joining so the fallback is
            # immediate (the serve thread is a daemon and server_close() is
            # idempotent, so its own finally closing again is harmless).
            done.set()
            server.server_close()
            raise RuntimeError(
                "browser launch failed: webbrowser.open() returned False "
                "(headless environment?). Falling back to device auth."
            )

        thread.join(timeout=self._CALLBACK_TIMEOUT_SECONDS + 5)

        code = received.get("code")
        error = received.get("error")

        if error == "state_mismatch":
            raise RuntimeError(
                "Browser auth flow aborted: state parameter mismatch (possible CSRF attempt)"
            )
        if not code:
            raise RuntimeError(
                f"Browser auth flow did not receive a code: {error or 'timeout'}"
            )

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

        The poll loop handles ``authorization_pending`` and ``slow_down``
        responses whether they arrive as HTTP 2xx or HTTP 400 bodies (the
        OAuth device-flow spec allows either; providers differ).  Only
        genuinely terminal errors cause the loop to abort.

        Returns:
            Raw token response dict.

        Raises:
            RuntimeError: If authorization times out or fails.
        """
        resp = self._http.post(
            self.DEVICE_USERCODE_URL,
            json={"client_id": self.CLIENT_ID},
            timeout=self.REQUEST_TIMEOUT,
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
                timeout=self.REQUEST_TIMEOUT,
            )

            # Parse the body BEFORE raising so we can handle authorization_pending
            # and slow_down which may arrive as HTTP 400 bodies (RFC 8628 §3.5).
            try:
                poll_data = poll_resp.json()
            except Exception:  # noqa: BLE001
                poll_data = {}

            if "access_token" in poll_data:
                logger.info("Device auth flow completed successfully.")
                return poll_data

            error = poll_data.get("error", "")
            if error == "authorization_pending":
                continue
            if error == "slow_down":
                interval += 5
                continue

            # Not a pending/slow-down state — check for HTTP errors now.
            try:
                poll_resp.raise_for_status()
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"Device auth failed: {poll_data.get('error_description', error or str(exc))}"
                ) from exc

            # 2xx but with an unrecognised error field.
            if error:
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

        Atomic write via a **unique** sibling temp file + ``os.replace``:

        1. ``tempfile.mkstemp(prefix=…, suffix=".tmp", dir=…)`` creates an
           owner-only (0o600) temp file with a **unique name** in the same
           directory as the token file.  Because each call gets a distinct
           path, two concurrent writers never race on the same temp file, and
           a stranded orphan from a previous crash cannot block future saves
           (there is no fixed-name ``O_EXCL`` deadlock).
        2. Write JSON via ``os.fdopen(fd, "w")`` (takes ownership of *fd*).
        3. ``os.replace(unique_tmp, token_file)`` — atomic swap; readers never
           see a half-written file.
        4. On any error, best-effort unlink **only this call's own** unique
           temp path; a failure there is swallowed so the original exception
           propagates cleanly.

        On POSIX ``mkstemp`` already creates the file 0o600; the trailing
        ``os.chmod`` is belt-and-suspenders for filesystems that ignore umask.
        On Windows ``os.chmod`` mode bits are silently ignored.

        Args:
            token_data: A normalized token dict (as returned by
                _prepare_token_data).
        """
        token_path = self.token_file
        # mkstemp creates a unique file in the same directory (same filesystem)
        # so os.replace is guaranteed to be an atomic rename on POSIX.
        fd, tmp_str = tempfile.mkstemp(
            prefix=token_path.name + ".",
            suffix=".tmp",
            dir=str(token_path.parent),
        )
        try:
            # os.fdopen takes ownership of fd; do not close fd separately.
            with os.fdopen(fd, "w") as fh:
                json.dump(token_data, fh, indent=2)
            os.replace(tmp_str, str(token_path))
        except Exception:
            # Best-effort cleanup of THIS call's unique temp — never touches
            # any other writer's temp file.
            try:
                os.unlink(tmp_str)
            except OSError:
                pass
            raise
        try:
            os.chmod(token_path, 0o600)
        except OSError:
            pass  # Windows; best-effort only.
        self._token_cache = token_data
        logger.debug("Token persisted to %s", token_path)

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

    def _cli_auth_path(self) -> Path:
        """Return the path to the Codex CLI auth file (``~/.codex/auth.json``).

        Honours the ``CODEX_HOME`` environment variable (as the Codex CLI does)
        and falls back to ``~/.codex`` when it is unset.
        """
        codex_home = os.environ.get("CODEX_HOME")
        base = Path(codex_home) if codex_home else Path.home() / ".codex"
        return base / self._CLI_AUTH_FILENAME

    def _bootstrap_from_cli_auth(self) -> Optional[Dict[str, Any]]:
        """Load a token from the Codex CLI's ``auth.json``, if present and usable.

        The Codex CLI stores ChatGPT-subscription OAuth tokens under
        ``~/.codex/auth.json`` (``$CODEX_HOME/auth.json``) in the shape::

            {"auth_mode": "chatgpt",
             "tokens": {"access_token": ..., "refresh_token": ..., ...},
             "last_refresh": "<ISO-8601>"}

        We reuse those tokens so a user already logged in via the Codex CLI is
        not forced through a fresh browser PKCE login.  Only the ChatGPT
        (subscription) auth mode is bootstrapped; an API-key auth file is
        ignored (it carries no OAuth tokens for the Responses endpoint).

        The access token's own ``exp`` JWT claim is used to derive
        ``expires_at`` (the CLI file does not store an explicit expiry), so the
        normal validity / refresh machinery applies.  Returns ``None`` on any
        problem (missing file, wrong mode, malformed JSON, no access token).
        """
        path = self._cli_auth_path()
        if not path.exists():
            return None
        try:
            with open(path, "r") as fh:
                cli = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            logger.debug("Could not read Codex CLI auth file %s: %s", path, exc)
            return None

        if cli.get("auth_mode") and cli.get("auth_mode") != "chatgpt":
            logger.debug(
                "Codex CLI auth_mode=%r is not 'chatgpt' — skipping bootstrap",
                cli.get("auth_mode"),
            )
            return None

        tokens = cli.get("tokens") or {}
        access_token = tokens.get("access_token")
        if not access_token:
            return None

        # Derive expiry from the access token's own ``exp`` claim.
        exp = decode_jwt_claim(access_token, ["exp"])
        if isinstance(exp, (int, float)):
            expires_at = datetime.fromtimestamp(float(exp)).isoformat()
        else:
            # Unknown expiry → leave it out so _is_token_valid fails closed and
            # a refresh is attempted using the refresh_token below.
            expires_at = None

        logger.info("Bootstrapped Codex token from CLI auth file %s", path)
        return {
            "access_token": access_token,
            "refresh_token": tokens.get("refresh_token"),
            "token_type": "Bearer",
            "expires_at": expires_at,
            "acquired_at": datetime.now().isoformat(),
        }

    def _is_token_valid(self, token_data: Dict[str, Any]) -> bool:
        """Return ``True`` if *token_data* has a valid, non-expiring access token.

        A missing or unparseable ``expires_at`` is treated as EXPIRED so that
        a corrupt cache forces a fresh token fetch rather than silently
        returning a potentially stale token.

        Args:
            token_data: A token dict, typically from ``_load_cached_token``.

        Returns:
            ``True`` when the token has a parseable ``expires_at`` that is
            more than ``_EXPIRY_BUFFER_SECONDS`` in the future; ``False``
            otherwise (including when ``expires_at`` is missing or invalid).
        """
        raw_expiry = token_data.get("expires_at")
        if not raw_expiry:
            # Missing expiry → treat as expired (fail closed).
            return False
        try:
            expires_at = datetime.fromisoformat(raw_expiry)
        except ValueError:
            # Unparseable expiry → treat as expired (fail closed).
            return False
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


# ---------------------------------------------------------------------------
# CodexLM — DSPy BaseLM backed by the OpenAI Responses API (SSE streaming)
# ---------------------------------------------------------------------------

# SSE event types that signal end-of-stream.
_SSE_TERMINAL_EVENTS = frozenset(
    {"response.completed", "response.done", "response.incomplete"}
)


class CodexLM(BaseLM):
    """DSPy BaseLM implementation backed by the ChatGPT/Codex Responses API.

    Authenticates via ``CodexTokenManager`` (PKCE/device-flow OAuth) and
    communicates with the OpenAI Responses API endpoint over SSE.

    Usage::

        from vendor.codex_lm import CodexLM
        import dspy

        lm = CodexLM(model="o4-mini")
        dspy.configure(lm=lm)

        predict = dspy.Predict("question -> answer")
        print(predict(question="What is 2+2?").answer)

    The first run triggers the PKCE browser auth flow; subsequent runs reuse
    the token cached at ``~/.config/codex-dspy/token.json``.
    """

    RESPONSES_ENDPOINT: str = "https://chatgpt.com/backend-api/codex/responses"
    REQUEST_TIMEOUT: int = 120

    def __init__(
        self,
        model: str = "o4-mini",
        cache_ttl: int = 3600,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 1.0,
        token_manager: Optional["CodexTokenManager"] = None,
    ) -> None:
        """
        Args:
            model: Codex / OpenAI model name (e.g. ``"o4-mini"``, ``"o3"``).
            cache_ttl: Response cache TTL in seconds. Set to 0 to disable.
            temperature: Sampling temperature (0.0–2.0).
            max_tokens: Maximum output tokens (maps to ``max_output_tokens``).
            top_p: Nucleus sampling parameter.
            token_manager: Optional custom token manager (default: new instance).
        """
        super().__init__(model=model)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.token_manager = token_manager or CodexTokenManager()
        self.cache = ResponseCache(ttl_seconds=cache_ttl)
        self._http = _make_retry_session()
        self._metrics_lock = threading.Lock()
        self.request_count: int = 0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        logger.info("Initialized CodexLM with model=%s", model)

    # ------------------------------------------------------------------
    # DSPy BaseLM interface: forward / aforward
    # ------------------------------------------------------------------

    def forward(
        self,
        prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> _ChatResponse:
        """Synchronous forward pass — returns a ``_ChatResponse``.

        This method must NOT call ``self.__call__()`` to avoid infinite
        recursion through the inherited ``BaseLM.__call__`` machinery.
        """
        if messages is None:
            messages = [{"role": "user", "content": prompt}] if prompt else []

        request_body = self._build_request(messages, **kwargs)
        cache_key = self.cache.make_key(request_body)
        cached = self.cache.get(cache_key)
        if cached is not None:
            logger.debug("Cache hit (sync)")
            resp = _ChatResponse(cached)
            resp.cache_hit = True
            return resp

        raw = self._make_request(request_body)

        usage = raw.get("usage", {})
        with self._metrics_lock:
            self.request_count += 1
            self.total_input_tokens += usage.get("prompt_tokens", 0)
            self.total_output_tokens += usage.get("completion_tokens", 0)

        self.cache.set(cache_key, raw)
        return _ChatResponse(raw)

    async def aforward(
        self,
        prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> _ChatResponse:
        """Async forward pass — offloads the blocking SSE call to a thread."""
        if messages is None:
            messages = [{"role": "user", "content": prompt}] if prompt else []

        request_body = self._build_request(messages, **kwargs)
        cache_key = self.cache.make_key(request_body)
        cached = self.cache.get(cache_key)
        if cached is not None:
            logger.debug("Cache hit (async)")
            resp = _ChatResponse(cached)
            resp.cache_hit = True
            return resp

        def _run(body: Dict[str, Any]) -> Dict[str, Any]:
            with _make_retry_session() as per_call_session:
                return self._make_request(body, session=per_call_session)

        raw = await asyncio.to_thread(_run, request_body)

        usage = raw.get("usage", {})
        with self._metrics_lock:
            self.request_count += 1
            self.total_input_tokens += usage.get("prompt_tokens", 0)
            self.total_output_tokens += usage.get("completion_tokens", 0)

        self.cache.set(cache_key, raw)
        return _ChatResponse(raw)

    def __deepcopy__(self, memo: dict) -> "CodexLM":
        """Return a fresh CodexLM sharing the same token manager.

        ``copy.deepcopy`` cannot pickle ``threading.Lock`` objects held by
        this class.  We override it to rebuild a clean instance that reuses
        the same ``token_manager`` so all copies share one auth state.
        """
        new = CodexLM(
            model=self.model,
            cache_ttl=self.cache.ttl,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            token_manager=self.token_manager,
        )
        memo[id(self)] = new
        return new

    # ------------------------------------------------------------------
    # Usage tracking
    # ------------------------------------------------------------------

    def get_usage(self) -> Dict[str, int]:
        """Return cumulative token usage since construction or last reset_usage()."""
        with self._metrics_lock:
            return {
                "requests": self.request_count,
                "input_tokens": self.total_input_tokens,
                "output_tokens": self.total_output_tokens,
                "total_tokens": self.total_input_tokens + self.total_output_tokens,
            }

    def reset_usage(self) -> None:
        """Reset all usage counters to zero."""
        with self._metrics_lock:
            self.request_count = 0
            self.total_input_tokens = 0
            self.total_output_tokens = 0

    # ------------------------------------------------------------------
    # Request building
    # ------------------------------------------------------------------

    def _build_request(
        self,
        messages: List[Dict[str, Any]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Build an OpenAI Responses API request body from *messages*.

        System messages are concatenated (newline-joined) into the
        ``instructions`` field; all other messages become the ``input`` array.
        Each non-system message content is wrapped as
        ``[{"type": "input_text", "text": ...}]`` unless it is already a list.

        Sampling parameters (``temperature``, ``top_p``, ``max_output_tokens``)
        are OMITTED by default: the ChatGPT-subscription Codex Responses
        endpoint rejects them with HTTP 400 ("Unsupported parameter: …").  Set
        ``CODEX_SEND_SAMPLING_PARAMS=1`` to include them for backends that do
        accept them (e.g. an API-key OpenAI Responses endpoint).

        Args:
            messages: List of ``{"role": ..., "content": ...}`` dicts.
            **kwargs: Per-call overrides for ``temperature``, ``top_p``,
                      and ``max_tokens`` (only used when sampling params are
                      enabled).

        Returns:
            A Responses-API-shaped request body dict.
        """
        system_parts: List[str] = []
        input_items: List[Dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "system":
                if isinstance(content, str):
                    system_parts.append(content)
                # If content is a list, join text parts for system prompt.
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            system_parts.append(part.get("text", ""))
            else:
                # Non-system messages go into input.
                if isinstance(content, list):
                    wrapped_content = content  # already structured; pass through
                else:
                    wrapped_content = [{"type": "input_text", "text": content}]
                input_items.append({"role": role, "content": wrapped_content})

        body: Dict[str, Any] = {
            "model": self.model,
            "store": False,
            "stream": True,
            "instructions": "\n".join(system_parts),
            "input": input_items,
        }

        # The ChatGPT-subscription Codex endpoint rejects these as
        # "Unsupported parameter"; only include them when explicitly opted in.
        if os.environ.get("CODEX_SEND_SAMPLING_PARAMS") == "1":
            body["temperature"] = kwargs.get("temperature", self.temperature)
            body["top_p"] = kwargs.get("top_p", self.top_p)
            body["max_output_tokens"] = kwargs.get("max_tokens", self.max_tokens)

        return body

    # ------------------------------------------------------------------
    # SSE parsing (pure; no I/O)
    # ------------------------------------------------------------------

    def _parse_sse_stream(self, lines: List[str]) -> Dict[str, Any]:
        """Parse an SSE event stream into an OpenAI-compatible response dict.

        Accumulates text from ``response.output_text.delta`` events and
        finalizes on any terminal event (``response.completed``,
        ``response.done``, ``response.incomplete``).

        Usage is extracted from the ``response.completed`` event's
        ``data.response.usage`` key when present.

        Implements correct SSE framing: multiple ``data:`` lines within one
        event block (separated by blank lines) are concatenated with ``"\\n"``
        before JSON-parsing, per the SSE specification.  A malformed JSON
        payload for one event is logged at debug level and skipped; later
        events continue normally.  ``data: [DONE]`` sentinels are handled
        gracefully (stream terminates, no JSONDecodeError).

        Args:
            lines: Iterable of raw SSE lines as returned by
                ``requests.Response.iter_lines()``.  Lines may be ``str``
                or ``bytes``; bytes are decoded as UTF-8 (with replacement).

        Returns:
            A raw dict shaped for ``_ChatResponse``::

                {
                    "choices": [{"message": {"role": "assistant", "content": ...},
                                 "finish_reason": "stop" | "length"}],
                    "model": self.model,
                    "usage": {"prompt_tokens": int, "completion_tokens": int},
                }

            ``finish_reason`` is ``"stop"`` when a terminal event
            (``response.completed`` or ``response.done``) was seen, ``"length"``
            when the terminal event was ``response.incomplete`` OR when the
            stream ended at EOF without any terminal event (truncated stream).
        """
        accumulated_text = ""
        usage: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}
        finish_reason = "stop"
        done = False
        terminal_event_seen = False  # True once a response.completed/done/incomplete event fires

        # Per-event state (reset at each blank-line boundary).
        current_event_type: Optional[str] = None
        data_buffer: List[str] = []

        def _flush_event() -> None:
            """Process the buffered data lines for the current event."""
            nonlocal accumulated_text, usage, finish_reason, done, terminal_event_seen

            if not data_buffer:
                return

            joined = "\n".join(data_buffer)

            # Handle the [DONE] sentinel (OpenAI-style end-of-stream marker).
            # Treat [DONE] as a clean terminal event so the EOF-fallback path
            # (`if not terminal_event_seen: finish_reason="length"`) does NOT
            # override the result to "length" — [DONE] is a clean stop.
            if joined.strip() == "[DONE]":
                finish_reason = "stop"
                terminal_event_seen = True
                done = True
                return

            try:
                data = json.loads(joined)
            except json.JSONDecodeError:
                logger.debug("SSE: malformed JSON event skipped: %r", joined[:120])
                return

            # Determine the event type from the JSON payload's "type" field
            # first, falling back to the event: header line.
            payload_type = data.get("type") or current_event_type or ""

            if payload_type == "response.output_text.delta":
                delta = data.get("delta", "")
                if isinstance(delta, str):
                    accumulated_text += delta

            elif payload_type in _SSE_TERMINAL_EVENTS:
                # Extract usage when present.
                response_obj = data.get("response", {}) or {}
                raw_usage = response_obj.get("usage", {}) or {}
                if raw_usage:
                    usage = {
                        "prompt_tokens": int(raw_usage.get("input_tokens", 0)),
                        "completion_tokens": int(raw_usage.get("output_tokens", 0)),
                    }
                # Map the terminal event type to a finish_reason.
                if payload_type == "response.incomplete":
                    finish_reason = "length"
                else:
                    finish_reason = "stop"
                terminal_event_seen = True
                done = True

        for line in lines:
            # Decode bytes if needed (iter_lines can yield bytes on some platforms).
            if isinstance(line, bytes):
                line = line.decode("utf-8", errors="replace")

            line = line.rstrip("\r")

            if line.startswith("event:"):
                current_event_type = line[len("event:"):].strip()

            elif line.startswith("data:"):
                # Strip the "data:" prefix and one optional leading space per spec.
                raw_value = line[len("data:"):]
                if raw_value.startswith(" "):
                    raw_value = raw_value[1:]
                data_buffer.append(raw_value)

            elif line == "":
                # Blank line = event boundary: flush and reset per-event state.
                _flush_event()
                current_event_type = None
                data_buffer = []
                if done:
                    break

        # Flush any trailing event not followed by a blank line (EOF case).
        if not done:
            _flush_event()

        # If we reached EOF without ever seeing a terminal event (response.completed /
        # response.done / response.incomplete), the stream was truncated.  Report
        # finish_reason="length" so callers can distinguish a clean stop from a
        # dropped/truncated connection.  The accumulated text is still returned.
        if not terminal_event_seen:
            finish_reason = "length"

        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": accumulated_text},
                    "finish_reason": finish_reason,
                }
            ],
            "model": self.model,
            "usage": usage,
        }

    # ------------------------------------------------------------------
    # HTTP transport
    # ------------------------------------------------------------------

    def _build_headers(self, token: str) -> Dict[str, str]:
        """Build the request headers required by the Codex Responses endpoint."""
        account_id = self.token_manager.get_account_id()
        headers: Dict[str, str] = {
            "Authorization": f"Bearer {token}",
            "originator": CodexTokenManager.ORIGINATOR,
            "OpenAI-Beta": "responses=experimental",
            "accept": "text/event-stream",
            "content-type": "application/json",
        }
        if account_id:
            headers["chatgpt-account-id"] = account_id
        return headers

    def _make_request(
        self,
        request_body: Dict[str, Any],
        session: Optional[requests.Session] = None,
    ) -> Dict[str, Any]:
        """POST to the Codex Responses endpoint, stream SSE, and parse.

        On HTTP 401 the token is force-refreshed and the request retried up to
        3 attempts total.  On persistent failure a ``RuntimeError`` is raised.

        Args:
            request_body: The JSON body to POST (as built by ``_build_request``).
            session: Optional per-call session (used by ``aforward`` to avoid
                     concurrent access to the shared ``self._http`` session).

        Returns:
            A raw response dict shaped for ``_ChatResponse``.
        """
        http = session if session is not None else self._http
        token = self.token_manager.get_token()

        for attempt in range(3):
            headers = self._build_headers(token)
            try:
                with http.post(
                    self.RESPONSES_ENDPOINT,
                    json=request_body,
                    headers=headers,
                    stream=True,
                    timeout=self.REQUEST_TIMEOUT,
                ) as response:
                    if response.status_code == 401:
                        logger.warning(
                            "Access token rejected (401) — refreshing (attempt %d/3)", attempt + 1
                        )
                        token = self.token_manager.get_token(force_refresh=True)
                        continue

                    response.raise_for_status()
                    lines = list(response.iter_lines())

                return self._parse_sse_stream(lines)

            except requests.exceptions.Timeout:
                if attempt < 2:
                    wait = 2 ** attempt
                    logger.warning("Request timed out — retrying in %ds", wait)
                    time.sleep(wait)
                else:
                    raise

            except requests.exceptions.RequestException as exc:
                if attempt < 2:
                    wait = 2 ** attempt
                    logger.warning("Request failed: %s — retrying in %ds", exc, wait)
                    time.sleep(wait)
                else:
                    raise

        raise RuntimeError("Codex Responses API request failed after 3 attempts")
