"""Provider-agnostic shared layer for DSPy LM adapters.

Contains utilities reused by all vendor LM adapter siblings
(``copilot_lm.py``, ``codex_lm.py``, …):

* ``_make_retry_session`` — ``requests.Session`` with urllib3 retry policy.
* ``ResponseCache`` — thread-safe in-memory TTL cache.
* ``_ChatResponse`` — attribute-access wrapper for OpenAI-compatible chat
  completion response dicts (satisfies DSPy ``BaseLM._process_completion``).
* ``decode_jwt_claim`` — base64url-decode a JWT payload and walk a key path.
"""

import base64
import binascii
import hashlib
import json
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HTTP session factory
# ---------------------------------------------------------------------------


def _make_retry_session() -> requests.Session:
    """Create a requests.Session with automatic retry on transient errors."""
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


# ---------------------------------------------------------------------------
# Response cache
# ---------------------------------------------------------------------------


class ResponseCache:
    """Thread-safe in-memory response cache with TTL.

    Provider-agnostic replacement for ``CopilotLMCache``.
    """

    def __init__(self, ttl_seconds: int = 3600) -> None:
        self.ttl = ttl_seconds
        self._cache: Dict[str, Tuple[Any, float]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        """Return the cached value for *key*, or ``None`` if missing/expired."""
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            value, ts = entry
            if time.time() - ts < self.ttl:
                return value
            del self._cache[key]
        return None

    def set(self, key: str, value: Any) -> None:
        """Store *value* under *key* with the current timestamp."""
        with self._lock:
            self._cache[key] = (value, time.time())

    def make_key(self, request_body: Dict[str, Any]) -> str:
        """Return a deterministic SHA-256 hex digest for *request_body*."""
        content = json.dumps(request_body, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Chat response wrapper
# ---------------------------------------------------------------------------


class _ChatResponse:
    """Attribute-access wrapper around a raw OpenAI-compatible response dict.

    DSPy's ``BaseLM._process_completion`` uses attribute access
    (``response.choices[i].message.content``) rather than dict-key access, so
    we wrap the raw JSON dict returned by ``_make_request`` before handing it
    to ``BaseLM.acall``.

    Provider-agnostic replacement for ``_CopilotResponse``.
    """

    class _Message:
        def __init__(self, d: Dict[str, Any]) -> None:
            self.content = d.get("content", "")
            self.role = d.get("role", "assistant")
            self.tool_calls = d.get("tool_calls")
            self.reasoning_content = d.get("reasoning_content")

    class _Choice:
        def __init__(self, d: Dict[str, Any]) -> None:
            self.message = _ChatResponse._Message(d.get("message", {}))
            self.logprobs = d.get("logprobs")
            self.finish_reason = d.get("finish_reason")

    def __init__(self, d: Dict[str, Any]) -> None:
        self.choices = [_ChatResponse._Choice(c) for c in d.get("choices", [])]
        self.model = d.get("model", "")
        self.usage = d.get("usage", {})  # kept as dict so dict() cast in BaseLM works
        self._hidden_params: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# JWT helper
# ---------------------------------------------------------------------------

# Characters allowed in a base64url-encoded string (RFC 4648 §5).
_BASE64URL_RE = re.compile(r"^[A-Za-z0-9_-]*$")


def decode_jwt_claim(token: str, path: List[str]) -> Any:
    """Base64url-decode the payload segment of *token* and walk *path*.

    No signature verification is performed — this is for reading claims only.

    Args:
        token: A JWT string in ``header.payload.signature`` form.
        path:  Sequence of dict keys to walk into the decoded payload,
               e.g. ``["https://api.openai.com/auth", "chatgpt_account_id"]``.

    Returns:
        The value at *path* inside the decoded payload, or ``None`` if:
        * the token is malformed (not three dot-separated segments),
        * the payload segment contains characters outside the base64url alphabet,
        * the payload is not valid base64url or valid JSON,
        * any key in *path* is absent from the payload.
    """
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        payload_b64 = parts[1]

        # Reject any character outside the base64url alphabet (A-Za-z0-9-_)
        # *before* decoding.  urlsafe_b64decode silently ignores stray chars,
        # so this explicit guard is required.
        if not _BASE64URL_RE.match(payload_b64):
            return None

        # Add padding so that len is a multiple of 4.
        padding = -len(payload_b64) % 4
        if padding:
            payload_b64 += "=" * padding
        payload_bytes = base64.urlsafe_b64decode(payload_b64)
        payload: Any = json.loads(payload_bytes)
    except (ValueError, binascii.Error, json.JSONDecodeError, TypeError, KeyError):
        return None

    # Walk the path.
    node: Any = payload
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node
