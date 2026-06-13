# Vendored from ../copilot-dspy/copilot_dspy_client.py (GitHub Copilot DSPy BaseLM adapter).
# Source of truth lives in the copilot-dspy project; update there and re-vendor if auth changes.
# Provides CopilotLM(model=...) — a dspy BaseLM backed by the GitHub Copilot Chat API via OAuth device flow.
# Enterprise/business Copilot is supported via COPILOT_ENTERPRISE_DOMAIN (per-domain endpoints +
# proxy-ep API base with SSRF guard + per-domain token cache).
"""DSPy GitHub Copilot Language Model Client

A portable DSPy BaseLM implementation that authenticates via GitHub's
OAuth device flow and routes requests through the Copilot chat API.

Usage::

    from copilot_dspy_client import CopilotLM
    import dspy

    lm = CopilotLM(model="gpt-4o")
    dspy.configure(lm=lm)

    predict = dspy.Predict("question -> answer")
    print(predict(question="What is DSPy?").answer)

Auth:
    First run triggers GitHub device flow — a code is displayed in the
    terminal and the user enters it at github.com/login/device. The
    resulting token is cached at ~/.config/copilot-dspy/token-<domain>-<hash>.json
    for subsequent runs (per-domain cache — a stale token.json from an older
    version is not reused).

Enterprise:
    Set COPILOT_ENTERPRISE_DOMAIN (or pass enterprise_domain= to CopilotLM)
    to point at a GitHub Enterprise Server instance. The per-domain token
    cache, device flow, and proxy-ep API base discovery all activate
    automatically.
"""

import asyncio
import hashlib
import os
import json
import re
import time
import logging
from typing import Optional, Any, Dict, List, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import threading
from urllib.parse import urlparse

import requests

import dspy
from dspy.clients.base_lm import BaseLM

from vendor._lm_common import (
    ResponseCache,
    _ChatResponse,
    _make_retry_session,
)

logger = logging.getLogger(__name__)

# Back-compat aliases so existing code that imports the old names still works.
CopilotLMCache = ResponseCache
_CopilotResponse = _ChatResponse

_GPT5_RE = re.compile(r"^gpt-5(?:[.\-o]|$)")

# Identity headers required by the Copilot API gateway on every request.
# These identify this client as VS Code — the only client type GitHub
# currently authorises for third-party Copilot API access.
VS_CODE_HEADERS: Dict[str, str] = {
    "Editor-Version": "vscode/1.99.3",
    "Editor-Plugin-Version": "copilot-chat/0.26.7",
    "Copilot-Integration-Id": "vscode-chat",
    "User-Agent": "GitHubCopilotChat/0.26.7",
}


def uses_max_completion_tokens(model: str) -> bool:
    """GPT-5 family rejects `max_tokens`; needs `max_completion_tokens`."""
    return bool(_GPT5_RE.match(model))


class CopilotTokenManager:
    """
    Manages the three-step GitHub Copilot token lifecycle:

    1. OAuth device flow → long-lived ``ghu_*`` token (cached to disk).
    2. ``/copilot_internal/v2/token`` exchange → short-lived session token (~25 min).
    3. Automatic re-exchange when the session token nears expiry.

    The VS Code GitHub App client ID (``Iv1.b507a08c87ecfe98``) is the only
    client ID GitHub authorises for third-party Copilot access; you cannot
    substitute your own OAuth app here.

    Enterprise: pass ``enterprise_domain`` (or set ``COPILOT_ENTERPRISE_DOMAIN``)
    to target a GitHub Enterprise Server instance. The token cache filename is
    per-domain (``token-<domain>-<hash>.json``) so switching domains does not
    reuse a stale token from the previous domain. A plain ``token.json`` created
    by older versions of this client is therefore no longer loaded automatically.
    """

    _FALLBACK_CLIENT_ID = "Iv1.b507a08c87ecfe98"
    GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code"

    def __init__(self, config_dir: Optional[str] = None, enterprise_domain: Optional[str] = None):
        self.config_dir = Path(config_dir or Path.home() / ".config" / "copilot-dspy")
        self.config_dir.mkdir(parents=True, exist_ok=True)

        # Resolve domain: explicit arg > env var > default.
        candidates = (enterprise_domain, os.environ.get("COPILOT_ENTERPRISE_DOMAIN"), "github.com")
        raw_domain = next((c.strip() for c in candidates if c and c.strip()), "github.com")
        self.domain = self._normalize_domain(raw_domain) or "github.com"

        # Per-domain endpoint URLs (instance attrs, replacing the removed class constants).
        self.device_code_url = f"https://{self.domain}/login/device/code"
        self.device_auth_url = f"https://{self.domain}/login/oauth/access_token"
        self.copilot_token_url = f"https://api.{self.domain}/copilot_internal/v2/token"

        # Per-domain token cache (avoids stale token.json from an older client version).
        safe_domain = re.sub(r"[^A-Za-z0-9.\-]", "_", self.domain)
        domain_hash = hashlib.sha256(self.domain.encode()).hexdigest()[:8]
        self.token_file = self.config_dir / f"token-{safe_domain}-{domain_hash}.json"

        self.lock = threading.Lock()
        self._token_cache: Optional[Dict[str, Any]] = None
        self.CLIENT_ID = os.environ.get("GITHUB_CLIENT_ID", self._FALLBACK_CLIENT_ID)
        self._session_token: Optional[str] = None
        self._session_token_expires_at: float = 0.0
        self._http = _make_retry_session()

    def get_token(self, force_refresh: bool = False) -> str:
        """
        Return a valid short-lived Copilot session token, refreshing as needed.

        Flow:
          1. Load (or acquire via device flow) the long-lived OAuth token.
          2. Exchange it for a session token (~25 min TTL).
          3. Cache in memory; only re-exchange when it nears expiry.
        """
        with self.lock:
            if not force_refresh:
                if self._session_token and time.time() < self._session_token_expires_at - 60:
                    logger.debug("Using cached session token")
                    return self._session_token

            if not force_refresh:
                token_data = self._load_cached_token()
                if token_data and self._is_token_valid(token_data):
                    oauth_token = token_data["access_token"]
                else:
                    logger.info("Initiating token refresh...")
                    oauth_token = self._acquire_or_refresh_token()
            else:
                logger.info("Forcing token refresh...")
                oauth_token = self._acquire_or_refresh_token()

            session_token, expires_at = self._get_session_token(oauth_token)
            self._session_token = session_token
            self._session_token_expires_at = expires_at
            return session_token

    def _get_session_token(self, oauth_token: str) -> Tuple[str, float]:
        """Exchange an OAuth ghu_* token for a short-lived Copilot session token."""
        response = self._http.get(
            self.copilot_token_url,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {oauth_token}",
                **VS_CODE_HEADERS,
            },
        )
        response.raise_for_status()
        data = response.json()
        token = data["token"]
        expires_at = float(data.get("expires_at", time.time() + 1500))
        logger.debug("Obtained session token (expires in ~%.0fs)", expires_at - time.time())
        return token, expires_at

    def _load_cached_token(self) -> Optional[Dict[str, Any]]:
        """Load the OAuth token from disk, returning None on any failure."""
        if self._token_cache is not None:
            return self._token_cache
        if not self.token_file.exists():
            return None
        try:
            with open(self.token_file, "r") as f:
                self._token_cache = json.load(f)
            return self._token_cache
        except (json.JSONDecodeError, IOError) as e:
            logger.warning("Failed to load token file: %s", e)
            return None

    def _is_token_valid(self, token_data: Dict[str, Any]) -> bool:
        """Return True if the token is considered usable.

        Tokens with a parseable ``expires_at`` must have more than 5 minutes
        remaining. Tokens without an expiry field (e.g. ``ghu_*`` device-flow
        tokens from some GitHub responses) are treated as valid; the API will
        return 401 if they are actually stale, triggering a forced refresh.
        """
        raw = token_data.get("expires_at")
        if not raw:
            return True  # No expiry set — treat as valid; 401 will force refresh
        try:
            expires_at = datetime.fromisoformat(raw)
        except ValueError:
            return True  # Unparseable — treat as valid
        return datetime.now() < (expires_at - timedelta(minutes=5))

    def _acquire_or_refresh_token(self) -> str:
        """Try refresh token first; fall back to device flow."""
        token_data = self._load_cached_token()
        refresh_token = token_data.get("refresh_token") if token_data else None
        if refresh_token:
            try:
                return self._refresh_token(refresh_token)
            except Exception as e:
                logger.warning("Token refresh failed: %s — falling back to device flow", e)
        return self._device_flow_auth()

    def _device_flow_auth(self) -> str:
        """Run GitHub OAuth device flow and return the new ghu_* access token."""
        response = self._http.post(
            self.device_code_url,
            data={"client_id": self.CLIENT_ID, "scope": "read:user"},
            headers={"Accept": "application/json"},
        )
        response.raise_for_status()
        device_response = response.json()

        device_code = device_response["device_code"]
        user_code = device_response["user_code"]
        verification_uri = device_response["verification_uri"]

        print(
            f"\n{'=' * 60}\n"
            f"Authenticate with GitHub Copilot:\n\n"
            f"1. Visit: {verification_uri}\n"
            f"2. Enter code: {user_code}\n"
            f"3. Authorize the application\n"
            f"{'=' * 60}\n",
            flush=True,
        )

        interval = device_response.get("interval", 5)
        for _ in range(120):  # 10-minute window
            time.sleep(interval)
            resp = self._http.post(
                self.device_auth_url,
                data={
                    "client_id": self.CLIENT_ID,
                    "device_code": device_code,
                    "grant_type": self.GRANT_TYPE,
                },
                headers={"Accept": "application/json"},
            )
            resp.raise_for_status()
            auth_response = resp.json()

            if "access_token" in auth_response:
                token_data = self._prepare_token_data(auth_response)
                self._save_token(token_data)
                logger.info("Successfully authenticated!")
                return token_data["access_token"]

            error = auth_response.get("error")
            if error == "authorization_pending":
                continue
            if error == "slow_down":
                # GitHub is asking us to poll less frequently.
                interval += 5
                continue
            raise RuntimeError(
                f"Authentication failed: {auth_response.get('error_description', error)}"
            )

        raise RuntimeError("Device flow authentication timed out after 10 minutes")

    def _refresh_token(self, refresh_token: str) -> str:
        """Attempt to renew the OAuth token using a stored refresh_token."""
        resp = self._http.post(
            self.device_auth_url,
            data={
                "client_id": self.CLIENT_ID,
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            },
            headers={"Accept": "application/json"},
        )
        resp.raise_for_status()
        auth_response = resp.json()
        if "access_token" in auth_response:
            token_data = self._prepare_token_data(auth_response)
            self._save_token(token_data)
            return token_data["access_token"]
        raise RuntimeError(
            f"Token refresh failed: {auth_response.get('error_description')}"
        )

    @staticmethod
    def _prepare_token_data(auth_response: Dict[str, Any]) -> Dict[str, Any]:
        """Build a storable token dict from an OAuth response payload."""
        now = datetime.now()
        expires_in = auth_response.get("expires_in", 28800)
        return {
            "access_token": auth_response["access_token"],
            "refresh_token": auth_response.get("refresh_token"),
            "token_type": auth_response.get("token_type", "Bearer"),
            "expires_at": (now + timedelta(seconds=expires_in)).isoformat(),
            "acquired_at": now.isoformat(),
        }

    def _save_token(self, token_data: Dict[str, Any]) -> None:
        """Persist token to disk. Permissions are owner-only on POSIX; no-op on Windows."""
        with open(self.token_file, "w") as f:
            json.dump(token_data, f, indent=2)
        try:
            os.chmod(self.token_file, 0o600)
        except OSError:
            pass
        self._token_cache = token_data

    @staticmethod
    def _normalize_domain(raw: str) -> str:
        """Normalise a user-supplied domain or URL to a bare, lowercased host."""
        raw = raw.strip()
        if not raw:
            return raw
        if "://" in raw:
            parsed = urlparse(raw)
        else:
            parsed = urlparse(f"//{raw.lstrip('/')}")
        host = parsed.hostname
        if host:
            return host.lower()
        stripped = raw.lstrip("/").rstrip("/")
        return stripped.lower()

    @staticmethod
    def _parse_proxy_ep(session_token: str) -> Optional[str]:
        """Extract the ``proxy-ep`` host from a session token, or None.

        The token is a ``;``-delimited list of ``key=value`` pairs.
        """
        for pair in session_token.split(";"):
            key, sep, value = pair.partition("=")
            if sep and key.strip() == "proxy-ep":
                return value.strip()
        return None

    def _is_trusted_api_host(self, host: str) -> bool:
        """Return True only for hosts we are willing to route chat traffic to (SSRF guard)."""
        if not host:
            return False
        if host == "githubcopilot.com" or host.endswith(".githubcopilot.com"):
            return True
        # The leading dot ensures e.g. "evilparexel.ghe.com" is NOT trusted for domain "parexel.ghe.com".
        if self.domain != "github.com" and (
            host == self.domain or host.endswith(f".{self.domain}")
        ):
            return True
        return False

    def get_api_base(self) -> str:
        """Return the Copilot chat API base URL for this domain.

        1. For default github.com, always return the hardcoded public endpoint
           (proxy-ep is intentionally NOT consulted — preserves the byte-for-byte
           default and avoids any token fetch on the consumer path).
        2. For an enterprise domain, parse proxy-ep from the session token, swap a
           leading ``proxy.`` for ``api.``, and use it ONLY if the host passes trust
           validation (prevents SSRF via a hostile token).
        3. Otherwise fall back to ``https://copilot-api.<domain>``.
        """
        if self.domain == "github.com":
            return "https://api.githubcopilot.com"
        self.get_token()
        if self._session_token:
            proxy_host = self._parse_proxy_ep(self._session_token)
            if proxy_host:
                api_host = re.sub(r"^proxy\.", "api.", proxy_host, count=1)
                if self._is_trusted_api_host(api_host):
                    return f"https://{api_host}"
                logger.warning(
                    "Ignoring untrusted proxy-ep host %r — falling back to enterprise default",
                    api_host,
                )
        return f"https://copilot-api.{self.domain}"


class CopilotLM(BaseLM):
    """
    DSPy BaseLM implementation backed by the GitHub Copilot Chat API.

    Drop this into any DSPy project::

        from copilot_dspy_client import CopilotLM
        import dspy

        lm = CopilotLM(model="gpt-4o")
        dspy.configure(lm=lm)

        predict = dspy.Predict("question -> answer")
        print(predict(question="What is 2+2?").answer)

    On first run the GitHub device flow prompts you to authorise in a
    browser; subsequent runs reuse the cached token from
    ``~/.config/copilot-dspy/token.json``.
    """

    # Documented default; get_api_base() is the runtime source of truth and may
    # return a different URL for enterprise domains.
    COPILOT_API_BASE = "https://api.githubcopilot.com"
    REQUEST_TIMEOUT = 60

    def __init__(
        self,
        model: str = "gpt-4o",
        cache_ttl: int = 3600,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 1.0,
        token_manager: Optional[CopilotTokenManager] = None,
        enterprise_domain: Optional[str] = None,
    ):
        """
        Args:
            model: Copilot model name (e.g. ``"gpt-4o"``, ``"gpt-3.5-turbo"``).
            cache_ttl: Response cache TTL in seconds. Set to 0 to disable.
            temperature: Sampling temperature (0.0–2.0).
            max_tokens: Maximum tokens in each response.
            top_p: Nucleus sampling parameter.
            token_manager: Optional custom token manager (default: new instance).
            enterprise_domain: Optional GitHub Enterprise Server domain (e.g.
                ``"parexel.ghe.com"``). Overrides the ``COPILOT_ENTERPRISE_DOMAIN``
                env var. When unset, routes to the public github.com Copilot API.
        """
        super().__init__(model=model)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self._enterprise_domain = enterprise_domain
        self.token_manager = token_manager or CopilotTokenManager(enterprise_domain=enterprise_domain)
        self.cache = CopilotLMCache(ttl_seconds=cache_ttl)
        self._http = _make_retry_session()
        self._metrics_lock = threading.Lock()
        self.request_count = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        logger.info("Initialized CopilotLM with model=%s", model)

    async def aforward(
        self,
        prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        **kwargs: Any,
    ) -> _CopilotResponse:
        """Async forward pass for DSPy's async LM interface.

        This method offloads the synchronous ``requests`` call to the default
        executor so the event loop is not blocked.
        """
        if messages is None:
            messages = [{"role": "user", "content": prompt}] if prompt else []

        request_body = self._build_request(messages, **kwargs)
        cache_key = self.cache.make_key(request_body)
        cached = self.cache.get(cache_key)
        if cached is not None:
            logger.debug("Cache hit (async)")
            resp = _CopilotResponse(cached)
            resp.cache_hit = True  # signals dspy usage_tracker to skip counting (getattr check in lm.py)
            return resp

        # Create a dedicated session for this call so concurrent aforward()
        # invocations do not share state through the singleton self._http session.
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
        return _CopilotResponse(raw)

    def __deepcopy__(self, memo: dict) -> "CopilotLM":
        """Return a fresh CopilotLM with the same config.

        ``copy.deepcopy`` cannot pickle ``threading.Lock`` objects held by this
        class and its nested ``CopilotTokenManager``.  DSPy's ``BaseLM.copy()``
        calls ``deepcopy``, so we override it to reconstruct a clean instance
        that reuses the on-disk token cache instead.
        """
        new = CopilotLM(
            model=self.model,
            cache_ttl=self.cache.ttl,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            token_manager=self.token_manager,
            enterprise_domain=self._enterprise_domain,
        )
        # Share the token manager so all copies authenticate only once and
        # reuse the same in-memory token state (avoids parallel device-flow
        # prompts when PredictRLM deep-copies the LM on init).
        memo[id(self)] = new
        return new

    def forward(
        self,
        prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        **kwargs: Any,
    ) -> "_CopilotResponse":
        """Sync forward pass — returns a ``_CopilotResponse`` so that the
        inherited ``BaseLM.__call__`` can hand it to ``_process_lm_response``
        (which writes ``self.history``, fires callbacks, and tracks cost).

        This method must NOT call ``self.__call__()`` — that would bypass the
        inherited machinery and create an infinite-recursion trap.
        """
        if messages is None:
            messages = [{"role": "user", "content": prompt}] if prompt else []

        request_body = self._build_request(messages, **kwargs)
        cache_key = self.cache.make_key(request_body)
        cached = self.cache.get(cache_key)
        if cached is not None:
            logger.debug("Cache hit")
            resp = _CopilotResponse(cached)
            resp.cache_hit = True  # signals dspy usage_tracker to skip counting (getattr check in lm.py)
            return resp

        response = self._make_request(request_body)

        usage = response.get("usage", {})
        with self._metrics_lock:
            self.request_count += 1
            self.total_input_tokens += usage.get("prompt_tokens", 0)
            self.total_output_tokens += usage.get("completion_tokens", 0)

        self.cache.set(cache_key, response)
        return _CopilotResponse(response)

    def _build_request(self, messages: List[Dict[str, str]], **kwargs: Any) -> Dict[str, Any]:
        request: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "top_p": kwargs.get("top_p", self.top_p),
        }
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        if uses_max_completion_tokens(self.model):
            request["max_completion_tokens"] = max_tokens
        else:
            request["max_tokens"] = max_tokens
        return request

    def _make_request(
        self,
        request_body: Dict[str, Any],
        session: Optional[requests.Session] = None,
    ) -> Dict[str, Any]:
        """POST to the Copilot chat completions endpoint with retry and token refresh.

        Args:
            request_body: The JSON body to POST.
            session: Optional requests.Session to use.  Pass a dedicated
                per-call session when calling from a thread pool to avoid
                concurrent access to the shared ``self._http`` session.
                Defaults to ``self._http`` for the synchronous code path.
        """
        http = session if session is not None else self._http
        token = self.token_manager.get_token()
        base = self.token_manager.get_api_base()
        url = f"{base}/chat/completions"

        for attempt in range(3):
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Openai-Intent": "conversation-edits",
                **VS_CODE_HEADERS,
            }
            try:
                response = http.post(
                    url,
                    json=request_body,
                    headers=headers,
                    timeout=self.REQUEST_TIMEOUT,
                )

                if response.status_code == 401:
                    logger.warning(
                        "Session token rejected (401) — refreshing (attempt %d/3)", attempt + 1
                    )
                    time.sleep(2 ** attempt)
                    token = self.token_manager.get_token(force_refresh=True)
                    continue

                response.raise_for_status()
                return response.json()

            except requests.exceptions.Timeout:
                if attempt < 2:
                    wait = 2 ** attempt
                    logger.warning("Request timed out — retrying in %ds", wait)
                    time.sleep(wait)
                else:
                    raise

            except requests.exceptions.RequestException as e:
                if attempt < 2:
                    wait = 2 ** attempt
                    logger.warning("Request failed: %s — retrying in %ds", e, wait)
                    time.sleep(wait)
                else:
                    raise

        raise RuntimeError("Copilot API request failed after 3 attempts")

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
