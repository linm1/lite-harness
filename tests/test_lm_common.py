"""Tests for vendor._lm_common — provider-agnostic LM adapter utilities."""

import base64
import json
import time

import pytest

from vendor._lm_common import (
    ResponseCache,
    _ChatResponse,
    _make_retry_session,
    decode_jwt_claim,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_jwt(payload: dict, header: dict | None = None) -> str:
    """Build a syntactically-valid unsigned JWT (signature segment is empty)."""
    if header is None:
        header = {"alg": "none", "typ": "JWT"}

    def _b64(d: dict) -> str:
        encoded = base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=")
        return encoded.decode()

    return f"{_b64(header)}.{_b64(payload)}."


# ---------------------------------------------------------------------------
# ResponseCache
# ---------------------------------------------------------------------------


class TestResponseCache:
    def test_get_returns_none_for_missing_key(self):
        cache = ResponseCache()
        assert cache.get("nonexistent") is None

    def test_set_then_get_returns_value(self):
        cache = ResponseCache()
        cache.set("k", {"answer": 42})
        assert cache.get("k") == {"answer": 42}

    def test_get_returns_none_after_ttl_expires(self, monkeypatch):
        cache = ResponseCache(ttl_seconds=1)
        cache.set("k", "hello")
        # Wind the clock forward past TTL.
        fake_time = time.time() + 2
        monkeypatch.setattr("vendor._lm_common.time", type("T", (), {"time": staticmethod(lambda: fake_time)})())
        assert cache.get("k") is None

    def test_get_returns_value_within_ttl(self, monkeypatch):
        cache = ResponseCache(ttl_seconds=60)
        cache.set("k", "still-valid")
        # Just 10 seconds later — well within TTL.
        fake_time = time.time() + 10
        monkeypatch.setattr("vendor._lm_common.time", type("T", (), {"time": staticmethod(lambda: fake_time)})())
        assert cache.get("k") == "still-valid"

    def test_make_key_is_deterministic(self):
        cache = ResponseCache()
        body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
        assert cache.make_key(body) == cache.make_key(body)

    def test_make_key_differs_for_different_bodies(self):
        cache = ResponseCache()
        key1 = cache.make_key({"a": 1})
        key2 = cache.make_key({"a": 2})
        assert key1 != key2

    def test_make_key_is_order_independent(self):
        cache = ResponseCache()
        key1 = cache.make_key({"b": 2, "a": 1})
        key2 = cache.make_key({"a": 1, "b": 2})
        assert key1 == key2


# ---------------------------------------------------------------------------
# _ChatResponse
# ---------------------------------------------------------------------------


def _sample_raw() -> dict:
    return {
        "model": "gpt-4o",
        "choices": [
            {
                "message": {"role": "assistant", "content": "The answer is 42."},
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


class TestChatResponse:
    def test_choices_content(self):
        resp = _ChatResponse(_sample_raw())
        assert resp.choices[0].message.content == "The answer is 42."

    def test_choices_role(self):
        resp = _ChatResponse(_sample_raw())
        assert resp.choices[0].message.role == "assistant"

    def test_model_attribute(self):
        resp = _ChatResponse(_sample_raw())
        assert resp.model == "gpt-4o"

    def test_usage_is_dict(self):
        resp = _ChatResponse(_sample_raw())
        # BaseLM does dict(response.usage) — must stay a plain dict.
        assert isinstance(resp.usage, dict)
        assert dict(resp.usage)["total_tokens"] == 15

    def test_hidden_params_exists_and_is_dict(self):
        resp = _ChatResponse(_sample_raw())
        assert isinstance(resp._hidden_params, dict)

    def test_empty_choices(self):
        resp = _ChatResponse({"model": "m", "choices": [], "usage": {}})
        assert resp.choices == []

    def test_finish_reason(self):
        resp = _ChatResponse(_sample_raw())
        assert resp.choices[0].finish_reason == "stop"

    def test_tool_calls_defaults_to_none(self):
        resp = _ChatResponse(_sample_raw())
        assert resp.choices[0].message.tool_calls is None

    def test_nested_message_class_references_correctly(self):
        """_Choice._message must be a _ChatResponse._Message, not a stale _CopilotResponse._Message."""
        resp = _ChatResponse(_sample_raw())
        assert isinstance(resp.choices[0].message, _ChatResponse._Message)


# ---------------------------------------------------------------------------
# decode_jwt_claim
# ---------------------------------------------------------------------------


class TestDecodeJwtClaim:
    def test_extracts_simple_top_level_claim(self):
        token = _build_jwt({"sub": "user123"})
        assert decode_jwt_claim(token, ["sub"]) == "user123"

    def test_extracts_nested_claim(self):
        """Simulate the real use-case: https://api.openai.com/auth → chatgpt_account_id."""
        payload = {
            "https://api.openai.com/auth": {
                "chatgpt_account_id": "acc_abc123"
            }
        }
        token = _build_jwt(payload)
        result = decode_jwt_claim(
            token,
            ["https://api.openai.com/auth", "chatgpt_account_id"],
        )
        assert result == "acc_abc123"


    def test_malformed_token_too_few_parts_returns_none(self):
        assert decode_jwt_claim("not.a.valid.jwt.thing", ["any"]) is None

    def test_malformed_token_one_segment_returns_none(self):
        assert decode_jwt_claim("onlyone", ["any"]) is None

    def test_malformed_token_two_segments_returns_none(self):
        assert decode_jwt_claim("only.two", ["any"]) is None

    def test_malformed_payload_not_valid_base64_returns_none(self):
        assert decode_jwt_claim("hdr.!!!not-base64!!!.sig", ["any"]) is None

    def test_missing_top_level_key_returns_none(self):
        token = _build_jwt({"sub": "user"})
        assert decode_jwt_claim(token, ["nonexistent"]) is None

    def test_missing_nested_key_returns_none(self):
        token = _build_jwt({"outer": {"inner": 1}})
        assert decode_jwt_claim(token, ["outer", "missing_inner"]) is None

    def test_path_into_non_dict_returns_none(self):
        """Walking into a scalar (string/int) should return None, not raise."""
        token = _build_jwt({"outer": "string_not_dict"})
        assert decode_jwt_claim(token, ["outer", "deeper"]) is None

    def test_empty_path_returns_full_payload(self):
        payload = {"a": 1, "b": 2}
        token = _build_jwt(payload)
        assert decode_jwt_claim(token, []) == payload

    # --- Fix #1: base64url validation (stray non-alphabet chars) ---

    def test_stray_non_alphabet_char_in_payload_returns_none(self):
        """eyJ4IjoieSJ9$ contains a $ which is not in the base64url alphabet.

        Before the fix this silently decoded because urlsafe_b64decode ignores
        non-alphabet characters.  After the fix it must return None.
        """
        assert decode_jwt_claim("hdr.eyJ4IjoieSJ9$.sig", ["x"]) is None

    # --- Fix #2: padding residue coverage (deterministic residues) ---

    def test_base64url_pad_residue_0(self):
        """Payload whose base64url (no-pad) length % 4 == 0 — no padding needed."""
        # {"k": "abc"} encodes to length 16, residue 0.
        payload = {"k": "abc"}
        token = _build_jwt(payload)
        assert decode_jwt_claim(token, ["k"]) == "abc"

    def test_base64url_pad_residue_2(self):
        """Payload whose base64url (no-pad) length % 4 == 2 — 2 '=' chars added."""
        # {"x": "y"} encodes to length 14, residue 2.
        payload = {"x": "y"}
        token = _build_jwt(payload)
        assert decode_jwt_claim(token, ["x"]) == "y"

    def test_base64url_pad_residue_3(self):
        """Payload whose base64url (no-pad) length % 4 == 3 — 1 '=' char added."""
        # {"k": "ab"} encodes to length 15, residue 3.
        payload = {"k": "ab"}
        token = _build_jwt(payload)
        assert decode_jwt_claim(token, ["k"]) == "ab"
