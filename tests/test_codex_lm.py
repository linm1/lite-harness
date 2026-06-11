"""Tests for CodexLM in vendor.codex_lm.

TDD: these tests were written BEFORE the CodexLM implementation and confirmed RED
before CodexLM was added.

All HTTP/SSE interactions are fully mocked — no live network calls.
"""

import asyncio
import copy
import json
import threading
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from vendor.codex_lm import CodexTokenManager, CodexLM
from vendor._lm_common import _ChatResponse


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_token_manager(
    token: str = "fake_access_token",
    account_id: Optional[str] = "acct_test123",
) -> MagicMock:
    """Return a mock CodexTokenManager."""
    mgr = MagicMock(spec=CodexTokenManager)
    mgr.get_token.return_value = token
    mgr.get_account_id.return_value = account_id
    mgr.ORIGINATOR = "pi"
    return mgr


def _make_lm(
    model: str = "o4-mini",
    token_manager: Optional[MagicMock] = None,
    cache_ttl: int = 3600,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    top_p: float = 1.0,
) -> CodexLM:
    """Return a CodexLM with a mocked token manager."""
    tm = token_manager or _make_mock_token_manager()
    return CodexLM(
        model=model,
        cache_ttl=cache_ttl,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        token_manager=tm,
    )


def _build_sse_text(events: List[Dict[str, Any]]) -> str:
    """Build a raw SSE text string from a list of {event_type, data} dicts."""
    lines = []
    for ev in events:
        lines.append(f"event: {ev['type']}")
        lines.append(f"data: {json.dumps(ev['data'])}")
        lines.append("")  # blank line = event separator
    return "\n".join(lines)


def _sse_lines(events: List[Dict[str, Any]]) -> List[str]:
    """Return SSE as a list of lines (as iter_lines would yield)."""
    text = _build_sse_text(events)
    return [line for line in text.splitlines()]


def _cm_mock_response(status_code: int = 200, events: Optional[List[Dict[str, Any]]] = None) -> MagicMock:
    """Return a MagicMock response with context-manager support (__enter__ returns self).

    This is required because ``_make_request`` now uses ``with http.post(...) as response``
    and the response object must return *itself* from ``__enter__`` so attribute accesses
    (status_code, iter_lines, raise_for_status) remain on the correct mock.
    """
    resp = MagicMock()
    resp.status_code = status_code
    resp.raise_for_status = MagicMock()
    if events is not None:
        resp.iter_lines.return_value = iter(_sse_lines(events))
    resp.__enter__ = MagicMock(return_value=resp)
    resp.__exit__ = MagicMock(return_value=False)
    return resp


def _make_sse_response(events: List[Dict[str, Any]]) -> MagicMock:
    """Mock requests.Response that streams the given SSE events via iter_lines().

    The mock supports the context-manager protocol (``with http.post(...) as r``),
    returning *itself* from ``__enter__`` so that callers see the same object.
    """
    return _cm_mock_response(status_code=200, events=events)


def _typical_sse_events(
    deltas: List[str] = ("Hel", "lo", " world"),
    input_tokens: int = 5,
    output_tokens: int = 3,
) -> List[Dict[str, Any]]:
    """Return a canonical SSE event sequence for testing."""
    events = [{"type": "response.created", "data": {"id": "resp_1"}}]
    for delta in deltas:
        events.append({
            "type": "response.output_text.delta",
            "data": {"delta": delta, "item_id": "item_1"},
        })
    events.append({
        "type": "response.completed",
        "data": {
            "response": {
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                }
            }
        },
    })
    return events


# ---------------------------------------------------------------------------
# 1. _build_request
# ---------------------------------------------------------------------------


class TestBuildRequest:
    def test_system_message_becomes_instructions(self):
        lm = _make_lm()
        body = lm._build_request(
            [{"role": "system", "content": "You are X"}, {"role": "user", "content": "hi"}]
        )
        assert body["instructions"] == "You are X"

    def test_non_system_message_becomes_input(self):
        lm = _make_lm()
        body = lm._build_request(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        )
        assert body["input"] == [
            {"role": "user", "content": [{"type": "input_text", "text": "hi"}]}
        ]

    def test_multiple_system_messages_joined_with_newline(self):
        lm = _make_lm()
        body = lm._build_request([
            {"role": "system", "content": "First instruction"},
            {"role": "system", "content": "Second instruction"},
            {"role": "user", "content": "hello"},
        ])
        assert body["instructions"] == "First instruction\nSecond instruction"

    def test_no_system_message_instructions_empty_string(self):
        lm = _make_lm()
        body = lm._build_request([{"role": "user", "content": "hello"}])
        assert body["instructions"] == ""

    def test_store_is_false(self):
        lm = _make_lm()
        body = lm._build_request([{"role": "user", "content": "hi"}])
        assert body["store"] is False

    def test_stream_is_true(self):
        lm = _make_lm()
        body = lm._build_request([{"role": "user", "content": "hi"}])
        assert body["stream"] is True

    def test_model_is_set(self):
        lm = _make_lm(model="o3")
        body = lm._build_request([{"role": "user", "content": "hi"}])
        assert body["model"] == "o3"

    def test_sampling_params_omitted_by_default(self, monkeypatch):
        """The ChatGPT-account Codex endpoint rejects temperature/top_p/
        max_output_tokens with HTTP 400, so they are omitted unless explicitly
        opted in via CODEX_SEND_SAMPLING_PARAMS=1."""
        monkeypatch.delenv("CODEX_SEND_SAMPLING_PARAMS", raising=False)
        lm = _make_lm(temperature=0.5, top_p=0.8, max_tokens=1024)
        body = lm._build_request([{"role": "user", "content": "hi"}])
        assert "temperature" not in body
        assert "top_p" not in body
        assert "max_output_tokens" not in body
        assert "max_tokens" not in body
        assert "max_completion_tokens" not in body

    def test_temperature_defaults_to_self_when_opted_in(self, monkeypatch):
        monkeypatch.setenv("CODEX_SEND_SAMPLING_PARAMS", "1")
        lm = _make_lm(temperature=0.5)
        body = lm._build_request([{"role": "user", "content": "hi"}])
        assert body["temperature"] == 0.5

    def test_temperature_overridable_via_kwargs_when_opted_in(self, monkeypatch):
        monkeypatch.setenv("CODEX_SEND_SAMPLING_PARAMS", "1")
        lm = _make_lm(temperature=0.5)
        body = lm._build_request([{"role": "user", "content": "hi"}], temperature=0.9)
        assert body["temperature"] == 0.9

    def test_top_p_defaults_to_self_when_opted_in(self, monkeypatch):
        monkeypatch.setenv("CODEX_SEND_SAMPLING_PARAMS", "1")
        lm = _make_lm(top_p=0.8)
        body = lm._build_request([{"role": "user", "content": "hi"}])
        assert body["top_p"] == 0.8

    def test_top_p_overridable_via_kwargs_when_opted_in(self, monkeypatch):
        monkeypatch.setenv("CODEX_SEND_SAMPLING_PARAMS", "1")
        lm = _make_lm(top_p=0.8)
        body = lm._build_request([{"role": "user", "content": "hi"}], top_p=0.3)
        assert body["top_p"] == 0.3

    def test_uses_max_output_tokens_not_max_tokens_when_opted_in(self, monkeypatch):
        monkeypatch.setenv("CODEX_SEND_SAMPLING_PARAMS", "1")
        lm = _make_lm(max_tokens=1024)
        body = lm._build_request([{"role": "user", "content": "hi"}])
        assert "max_output_tokens" in body
        assert "max_tokens" not in body
        assert "max_completion_tokens" not in body
        assert body["max_output_tokens"] == 1024

    def test_max_output_tokens_overridable_via_kwargs_when_opted_in(self, monkeypatch):
        monkeypatch.setenv("CODEX_SEND_SAMPLING_PARAMS", "1")
        lm = _make_lm(max_tokens=1024)
        body = lm._build_request([{"role": "user", "content": "hi"}], max_tokens=512)
        assert body["max_output_tokens"] == 512

    def test_assistant_message_also_mapped_to_input_text(self):
        """Assistant turns in input are also mapped to input_text for simplicity."""
        lm = _make_lm()
        body = lm._build_request([
            {"role": "user", "content": "ping"},
            {"role": "assistant", "content": "pong"},
            {"role": "user", "content": "ping2"},
        ])
        assert len(body["input"]) == 3
        for item in body["input"]:
            assert item["content"] == [{"type": "input_text", "text": item["content"][0]["text"]}]

    def test_content_already_list_passed_through(self):
        """If message content is already a list, pass it through unchanged."""
        lm = _make_lm()
        content_list = [{"type": "input_text", "text": "prebuilt"}]
        body = lm._build_request([{"role": "user", "content": content_list}])
        assert body["input"][0]["content"] == content_list


# ---------------------------------------------------------------------------
# 2. _parse_sse_stream
# ---------------------------------------------------------------------------


class TestParseSseStream:
    def test_delta_events_concatenated(self):
        lm = _make_lm()
        events = _typical_sse_events(deltas=["Hel", "lo", " world"])
        lines = _sse_lines(events)
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["message"]["content"] == "Hello world"

    def test_usage_extracted_from_completed_event(self):
        lm = _make_lm()
        events = _typical_sse_events(input_tokens=5, output_tokens=3)
        lines = _sse_lines(events)
        result = lm._parse_sse_stream(lines)
        assert result["usage"] == {"prompt_tokens": 5, "completion_tokens": 3}

    def test_finish_reason_is_stop(self):
        lm = _make_lm()
        events = _typical_sse_events()
        lines = _sse_lines(events)
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["finish_reason"] == "stop"

    def test_model_is_set_in_result(self):
        lm = _make_lm(model="o4-mini")
        events = _typical_sse_events()
        lines = _sse_lines(events)
        result = lm._parse_sse_stream(lines)
        assert result["model"] == "o4-mini"

    def test_response_done_terminates_and_returns_text(self):
        """A stream ending with response.done finalizes with accumulated text."""
        lm = _make_lm()
        events = [
            {"type": "response.output_text.delta", "data": {"delta": "partial"}},
            {"type": "response.done", "data": {}},
        ]
        lines = _sse_lines(events)
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["message"]["content"] == "partial"

    def test_response_incomplete_terminates_and_returns_text(self):
        """A stream ending with response.incomplete finalizes with accumulated text."""
        lm = _make_lm()
        events = [
            {"type": "response.output_text.delta", "data": {"delta": "partial2"}},
            {"type": "response.incomplete", "data": {}},
        ]
        lines = _sse_lines(events)
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["message"]["content"] == "partial2"

    def test_no_usage_defaults_to_zeros(self):
        """A stream with no usage data defaults to zeros."""
        lm = _make_lm()
        events = [
            {"type": "response.output_text.delta", "data": {"delta": "text"}},
            {"type": "response.completed", "data": {}},  # no usage field
        ]
        lines = _sse_lines(events)
        result = lm._parse_sse_stream(lines)
        assert result["usage"] == {"prompt_tokens": 0, "completion_tokens": 0}

    def test_non_delta_events_ignored(self):
        """Events like response.created are silently ignored."""
        lm = _make_lm()
        events = [
            {"type": "response.created", "data": {"id": "resp_1"}},
            {"type": "response.output_text.delta", "data": {"delta": "hello"}},
            {"type": "response.output_item.added", "data": {"something": "else"}},
            {"type": "response.completed", "data": {}},
        ]
        lines = _sse_lines(events)
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["message"]["content"] == "hello"

    def test_result_has_choices_list(self):
        lm = _make_lm()
        events = _typical_sse_events()
        lines = _sse_lines(events)
        result = lm._parse_sse_stream(lines)
        assert "choices" in result
        assert len(result["choices"]) == 1
        assert result["choices"][0]["message"]["role"] == "assistant"

    def test_usage_nested_in_response_completed_response_key(self):
        """Usage comes from response.completed event's data.response.usage."""
        lm = _make_lm()
        events = [
            {"type": "response.output_text.delta", "data": {"delta": "xyz"}},
            {
                "type": "response.completed",
                "data": {
                    "response": {
                        "usage": {"input_tokens": 10, "output_tokens": 7}
                    }
                },
            },
        ]
        lines = _sse_lines(events)
        result = lm._parse_sse_stream(lines)
        assert result["usage"] == {"prompt_tokens": 10, "completion_tokens": 7}

    def test_empty_stream_returns_empty_content(self):
        """An empty stream returns empty content without error."""
        lm = _make_lm()
        result = lm._parse_sse_stream([])
        assert result["choices"][0]["message"]["content"] == ""
        assert result["usage"] == {"prompt_tokens": 0, "completion_tokens": 0}


# ---------------------------------------------------------------------------
# 3. forward
# ---------------------------------------------------------------------------


class TestForward:
    def _make_lm_with_mock_request(self, raw_response: Dict[str, Any]) -> CodexLM:
        lm = _make_lm()
        lm._make_request = MagicMock(return_value=raw_response)
        return lm

    def _typical_raw_response(self, content: str = "Hello world") -> Dict[str, Any]:
        return {
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "model": "o4-mini",
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        }

    def test_forward_prompt_returns_chat_response(self):
        raw = self._typical_raw_response("Hello world")
        lm = self._make_lm_with_mock_request(raw)
        resp = lm.forward(prompt="hi")
        assert isinstance(resp, _ChatResponse)
        assert resp.choices[0].message.content == "Hello world"

    def test_forward_messages_returns_chat_response(self):
        raw = self._typical_raw_response("Hello world")
        lm = self._make_lm_with_mock_request(raw)
        resp = lm.forward(messages=[{"role": "user", "content": "hi"}])
        assert isinstance(resp, _ChatResponse)
        assert resp.choices[0].message.content == "Hello world"

    def test_usage_counters_incremented(self):
        raw = self._typical_raw_response()
        lm = self._make_lm_with_mock_request(raw)
        lm.forward(prompt="hi")
        usage = lm.get_usage()
        assert usage["requests"] == 1
        assert usage["input_tokens"] == 5
        assert usage["output_tokens"] == 3

    def test_usage_counters_accumulate_across_calls(self):
        raw = self._typical_raw_response()
        lm = self._make_lm_with_mock_request(raw)
        lm.forward(prompt="hi")
        lm.forward(prompt="hi2")
        usage = lm.get_usage()
        assert usage["requests"] == 2
        assert usage["input_tokens"] == 10
        assert usage["output_tokens"] == 6

    def test_forward_does_not_call_self_call(self):
        """Ensure forward does NOT call self.__call__ (infinite recursion guard)."""
        raw = self._typical_raw_response()
        lm = self._make_lm_with_mock_request(raw)
        lm.__call__ = MagicMock(side_effect=RuntimeError("should not call __call__"))
        # forward must not raise
        lm.forward(prompt="hi")

    def test_make_request_called_with_built_request_body(self):
        raw = self._typical_raw_response()
        lm = self._make_lm_with_mock_request(raw)
        lm.forward(messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}])
        lm._make_request.assert_called_once()
        body = lm._make_request.call_args[0][0]
        assert body["instructions"] == "sys"
        assert body["input"][0]["role"] == "user"

    def test_headers_include_authorization(self):
        """_make_request must be called with correct headers via the POST."""
        tm = _make_mock_token_manager(token="mytoken123", account_id="acct_456")
        lm = _make_lm(token_manager=tm)

        captured_headers = {}

        def fake_post(url, json=None, headers=None, stream=None, timeout=None):
            captured_headers.update(headers or {})
            return _cm_mock_response(status_code=200, events=_typical_sse_events())

        lm._http = MagicMock()
        lm._http.post.side_effect = fake_post

        lm.forward(prompt="hello")

        assert captured_headers.get("Authorization") == "Bearer mytoken123"
        assert captured_headers.get("chatgpt-account-id") == "acct_456"
        assert captured_headers.get("originator") == "pi"
        assert captured_headers.get("OpenAI-Beta") == "responses=experimental"
        assert captured_headers.get("accept") == "text/event-stream"

    def test_forward_passes_timeout(self):
        """Every HTTP POST must include an explicit timeout."""
        tm = _make_mock_token_manager()
        lm = _make_lm(token_manager=tm)

        captured_kwargs = {}

        def fake_post(url, json=None, headers=None, stream=None, timeout=None):
            captured_kwargs["timeout"] = timeout
            return _cm_mock_response(status_code=200, events=_typical_sse_events())

        lm._http = MagicMock()
        lm._http.post.side_effect = fake_post

        lm.forward(prompt="hello")

        assert "timeout" in captured_kwargs
        assert captured_kwargs["timeout"] is not None
        assert captured_kwargs["timeout"] > 0


# ---------------------------------------------------------------------------
# 4. Cache
# ---------------------------------------------------------------------------


class TestForwardCaching:
    def test_second_identical_call_returns_cache_hit(self):
        tm = _make_mock_token_manager()
        lm = _make_lm(token_manager=tm)
        lm._make_request = MagicMock(return_value={
            "choices": [{"message": {"role": "assistant", "content": "cached"}, "finish_reason": "stop"}],
            "model": "o4-mini",
            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        })

        lm.forward(prompt="test prompt")
        resp2 = lm.forward(prompt="test prompt")

        # _make_request must have been called only once
        assert lm._make_request.call_count == 1
        assert getattr(resp2, "cache_hit", False) is True

    def test_different_prompts_call_make_request_twice(self):
        lm = _make_lm()
        lm._make_request = MagicMock(return_value={
            "choices": [{"message": {"role": "assistant", "content": "resp"}, "finish_reason": "stop"}],
            "model": "o4-mini",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })

        lm.forward(prompt="prompt A")
        lm.forward(prompt="prompt B")

        assert lm._make_request.call_count == 2

    def test_cache_hit_does_not_increment_usage(self):
        """Cache hits should NOT count against usage (since no actual LM call was made)."""
        lm = _make_lm()
        lm._make_request = MagicMock(return_value={
            "choices": [{"message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}],
            "model": "o4-mini",
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        })

        lm.forward(prompt="same prompt")  # first call — increments
        lm.forward(prompt="same prompt")  # cache hit — must NOT increment

        usage = lm.get_usage()
        assert usage["requests"] == 1


# ---------------------------------------------------------------------------
# 5. 401 handling
# ---------------------------------------------------------------------------


class TestForward401Handling:
    def test_401_triggers_force_refresh_and_retries(self):
        """A 401 on first POST must force-refresh the token and retry."""
        tm = _make_mock_token_manager()
        lm = _make_lm(token_manager=tm)

        # First call returns 401, second returns success
        success_events = _typical_sse_events(deltas=["ok"])
        call_count = [0]

        def fake_post(url, json=None, headers=None, stream=None, timeout=None):
            call_count[0] += 1
            if call_count[0] == 1:
                return _cm_mock_response(status_code=401)
            return _cm_mock_response(status_code=200, events=success_events)

        lm._http = MagicMock()
        lm._http.post.side_effect = fake_post

        result = lm.forward(prompt="hello")

        # Token manager must have been called with force_refresh=True on retry
        assert tm.get_token.call_count >= 2
        force_calls = [c for c in tm.get_token.call_args_list if c.kwargs.get("force_refresh")]
        assert len(force_calls) >= 1

        assert result.choices[0].message.content == "ok"

    def test_persistent_401_raises(self):
        """If all attempts return 401, a RuntimeError must be raised."""
        tm = _make_mock_token_manager()
        lm = _make_lm(token_manager=tm)

        def fake_post(url, json=None, headers=None, stream=None, timeout=None):
            return _cm_mock_response(status_code=401)

        lm._http = MagicMock()
        lm._http.post.side_effect = fake_post

        with pytest.raises(RuntimeError):
            lm.forward(prompt="hello")


# ---------------------------------------------------------------------------
# 6. aforward
# ---------------------------------------------------------------------------


class TestAforward:
    def test_aforward_returns_same_content_as_forward(self):
        lm = _make_lm()
        raw = {
            "choices": [{"message": {"role": "assistant", "content": "async result"}, "finish_reason": "stop"}],
            "model": "o4-mini",
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }
        lm._make_request = MagicMock(return_value=raw)

        result = asyncio.run(lm.aforward(prompt="hi"))
        assert result.choices[0].message.content == "async result"

    def test_aforward_cache_hit_sets_cache_hit_flag(self):
        """Second async call to same prompt gets cache_hit=True."""
        lm = _make_lm()
        raw = {
            "choices": [{"message": {"role": "assistant", "content": "cached async"}, "finish_reason": "stop"}],
            "model": "o4-mini",
            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        }
        lm._make_request = MagicMock(return_value=raw)

        async def _run():
            await lm.aforward(prompt="async cache test")
            resp2 = await lm.aforward(prompt="async cache test")
            return resp2

        resp2 = asyncio.run(_run())
        assert lm._make_request.call_count == 1
        assert getattr(resp2, "cache_hit", False) is True

    def test_aforward_increments_usage_on_miss(self):
        lm = _make_lm()
        raw = {
            "choices": [{"message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}],
            "model": "o4-mini",
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }
        lm._make_request = MagicMock(return_value=raw)

        asyncio.run(lm.aforward(prompt="unique async prompt 1234"))
        usage = lm.get_usage()
        assert usage["input_tokens"] == 4
        assert usage["output_tokens"] == 2


# ---------------------------------------------------------------------------
# 7. __deepcopy__
# ---------------------------------------------------------------------------


class TestDeepcopy:
    def test_deepcopy_shares_same_token_manager(self):
        tm = _make_mock_token_manager()
        lm = _make_lm(token_manager=tm)
        lm_copy = copy.deepcopy(lm)
        assert lm_copy.token_manager is tm

    def test_deepcopy_produces_equal_config(self):
        tm = _make_mock_token_manager()
        lm = _make_lm(model="o3", temperature=0.3, max_tokens=512, top_p=0.9, token_manager=tm)
        lm_copy = copy.deepcopy(lm)
        assert lm_copy.model == "o3"
        assert lm_copy.temperature == 0.3
        assert lm_copy.max_tokens == 512
        assert lm_copy.top_p == 0.9

    def test_deepcopy_is_separate_instance(self):
        lm = _make_lm()
        lm_copy = copy.deepcopy(lm)
        assert lm_copy is not lm

    def test_deepcopy_memo_populated(self):
        """memo[id(original)] must point to the new instance (DSPy convention)."""
        lm = _make_lm()
        memo: Dict[int, Any] = {}
        lm_copy = lm.__deepcopy__(memo)
        assert memo[id(lm)] is lm_copy

    def test_deepcopy_has_independent_usage_counters(self):
        """Deepcopy's usage counters start fresh and don't affect original."""
        lm = _make_lm()
        lm._make_request = MagicMock(return_value={
            "choices": [{"message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}],
            "model": "o4-mini",
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        })
        lm.forward(prompt="hello")

        lm_copy = copy.deepcopy(lm)
        assert lm_copy.get_usage()["requests"] == 0
        assert lm.get_usage()["requests"] == 1


# ---------------------------------------------------------------------------
# 8. get_usage / reset_usage
# ---------------------------------------------------------------------------


class TestUsageTracking:
    def test_get_usage_initial_state(self):
        lm = _make_lm()
        usage = lm.get_usage()
        assert usage == {"requests": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    def test_reset_usage_zeroes_counters(self):
        lm = _make_lm()
        lm._make_request = MagicMock(return_value={
            "choices": [{"message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}],
            "model": "o4-mini",
            "usage": {"prompt_tokens": 7, "completion_tokens": 4},
        })
        lm.forward(prompt="hello")
        lm.reset_usage()
        usage = lm.get_usage()
        assert usage["requests"] == 0
        assert usage["input_tokens"] == 0
        assert usage["output_tokens"] == 0
        assert usage["total_tokens"] == 0

    def test_total_tokens_is_sum(self):
        lm = _make_lm()
        lm._make_request = MagicMock(return_value={
            "choices": [{"message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}],
            "model": "o4-mini",
            "usage": {"prompt_tokens": 7, "completion_tokens": 4},
        })
        lm.forward(prompt="hello")
        usage = lm.get_usage()
        assert usage["total_tokens"] == 11

    def test_usage_thread_safe(self):
        """Concurrent forwards must not corrupt the counters."""
        lm = _make_lm()
        call_count = [0]
        lock = threading.Lock()

        def fake_make_request(body):
            with lock:
                call_count[0] += 1
                n = call_count[0]
            return {
                "choices": [{"message": {"role": "assistant", "content": f"r{n}"}, "finish_reason": "stop"}],
                "model": "o4-mini",
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            }

        lm._make_request = fake_make_request

        threads = [
            threading.Thread(target=lm.forward, kwargs={"prompt": f"unique prompt {i}"})
            for i in range(10)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        usage = lm.get_usage()
        assert usage["requests"] == 10
        assert usage["input_tokens"] == 10
        assert usage["output_tokens"] == 10


# ---------------------------------------------------------------------------
# 9. Integration: _make_request drives SSE parsing
# ---------------------------------------------------------------------------


class TestMakeRequest:
    def test_make_request_parses_sse_and_returns_dict(self):
        """_make_request must feed SSE stream to _parse_sse_stream and return raw dict."""
        tm = _make_mock_token_manager()
        lm = _make_lm(token_manager=tm)

        events = _typical_sse_events(deltas=["foo", " bar"], input_tokens=8, output_tokens=4)
        mock_resp = _make_sse_response(events)
        lm._http = MagicMock()
        lm._http.post.return_value = mock_resp

        result = lm._make_request(lm._build_request([{"role": "user", "content": "test"}]))

        assert result["choices"][0]["message"]["content"] == "foo bar"
        assert result["usage"]["prompt_tokens"] == 8
        assert result["usage"]["completion_tokens"] == 4

    def test_make_request_posts_to_correct_url(self):
        tm = _make_mock_token_manager()
        lm = _make_lm(token_manager=tm)

        events = _typical_sse_events()
        mock_resp = _make_sse_response(events)
        lm._http = MagicMock()
        lm._http.post.return_value = mock_resp

        lm._make_request(lm._build_request([{"role": "user", "content": "hi"}]))

        call_url = lm._http.post.call_args[0][0]
        assert call_url == "https://chatgpt.com/backend-api/codex/responses"

    def test_make_request_passes_stream_true_to_requests(self):
        tm = _make_mock_token_manager()
        lm = _make_lm(token_manager=tm)

        events = _typical_sse_events()
        mock_resp = _make_sse_response(events)
        lm._http = MagicMock()
        lm._http.post.return_value = mock_resp

        lm._make_request(lm._build_request([{"role": "user", "content": "hi"}]))

        call_kwargs = lm._http.post.call_args[1]
        assert call_kwargs.get("stream") is True


# ---------------------------------------------------------------------------
# 10. SSE multi-line framing (FIX 1) — RED-first for multi-line frame test
# ---------------------------------------------------------------------------


class TestSseMultiLineFraming:
    """Tests for proper SSE event framing (multi-line data: lines joined before parse)."""

    def test_multi_line_data_frame_parsed_correctly(self):
        """RED-first: an event whose JSON is split across two data: lines must be
        joined before parsing and the delta contribution collected.

        Current (broken) behaviour: each data: line is parsed independently, so
        the first half-JSON raises JSONDecodeError and the delta is silently
        dropped.  After FIX 1 the two lines must be joined to produce valid JSON
        and "hi" must appear in the accumulated text.
        """
        lm = _make_lm()
        # Split JSON across two data: lines — valid once joined with "\n".
        lines = [
            'event: response.output_text.delta',
            'data: {"type":"response.output_text.delta",',
            'data:  "delta":"hi"}',
            '',  # blank line = event boundary
            'event: response.completed',
            'data: {}',
            '',
        ]
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["message"]["content"] == "hi"

    def test_bytes_input_decoded_correctly(self):
        """Feed b"data: {...}" bytes lines; parser must decode and parse them."""
        lm = _make_lm()
        payload = json.dumps({"type": "response.output_text.delta", "delta": "byte"})
        lines: List[Any] = [
            b"event: response.output_text.delta",
            f"data: {payload}".encode("utf-8"),
            b"",
            b"event: response.completed",
            b"data: {}",
            b"",
        ]
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["message"]["content"] == "byte"

    def test_malformed_json_in_one_event_does_not_crash(self):
        """Malformed JSON in one event must be skipped; later valid events still
        accumulate.  The parse error must NOT propagate as an exception."""
        lm = _make_lm()
        good_payload = json.dumps({"type": "response.output_text.delta", "delta": "good"})
        lines = [
            # Bad event — malformed JSON
            'event: response.output_text.delta',
            'data: {this is not valid json}',
            '',
            # Good event after the bad one
            'event: response.output_text.delta',
            f'data: {good_payload}',
            '',
            'event: response.completed',
            'data: {}',
            '',
        ]
        result = lm._parse_sse_stream(lines)
        # No exception, and "good" delta from the valid event is present
        assert result["choices"][0]["message"]["content"] == "good"

    def test_done_sentinel_terminates_cleanly(self):
        """data: [DONE] must terminate the stream without raising JSONDecodeError."""
        lm = _make_lm()
        good_payload = json.dumps({"type": "response.output_text.delta", "delta": "text"})
        lines = [
            'event: response.output_text.delta',
            f'data: {good_payload}',
            '',
            'data: [DONE]',
            '',
        ]
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["message"]["content"] == "text"

    def test_delta_event_missing_delta_field_contributes_nothing(self):
        """A delta event without a 'delta' key must not crash and contributes nothing."""
        lm = _make_lm()
        no_delta_payload = json.dumps({"type": "response.output_text.delta"})
        lines = [
            'event: response.output_text.delta',
            f'data: {no_delta_payload}',
            '',
            'event: response.completed',
            'data: {}',
            '',
        ]
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["message"]["content"] == ""

    def test_delta_event_non_string_delta_ignored(self):
        """A delta event whose 'delta' is a non-string (e.g. number) is ignored safely."""
        lm = _make_lm()
        numeric_delta_payload = json.dumps({"type": "response.output_text.delta", "delta": 42})
        lines = [
            'event: response.output_text.delta',
            f'data: {numeric_delta_payload}',
            '',
            'event: response.completed',
            'data: {}',
            '',
        ]
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["message"]["content"] == ""

    def test_eof_without_trailing_blank_flushes_last_event(self):
        """EOF without a trailing blank line must still flush the buffered event."""
        lm = _make_lm()
        good_payload = json.dumps({"type": "response.output_text.delta", "delta": "flush"})
        # No trailing blank after the last event
        lines = [
            'event: response.output_text.delta',
            f'data: {good_payload}',
            # NO blank line here — EOF
        ]
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["message"]["content"] == "flush"

    def test_type_field_in_data_drives_delta_detection(self):
        """When the JSON payload's 'type' field is response.output_text.delta the
        delta must be accumulated even if the event: line type is absent."""
        lm = _make_lm()
        # No event: line — rely on type field in JSON only
        payload = json.dumps({"type": "response.output_text.delta", "delta": "typedriven"})
        completed = json.dumps({"type": "response.completed"})
        lines = [
            f'data: {payload}',
            '',
            f'data: {completed}',
            '',
        ]
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["message"]["content"] == "typedriven"


# ---------------------------------------------------------------------------
# 11. finish_reason from terminal event type (FIX 3)
# ---------------------------------------------------------------------------


class TestFinishReasonFromTerminalEvent:
    def test_response_completed_yields_stop(self):
        lm = _make_lm()
        events = [
            {"type": "response.output_text.delta", "data": {"delta": "x"}},
            {"type": "response.completed", "data": {}},
        ]
        result = lm._parse_sse_stream(_sse_lines(events))
        assert result["choices"][0]["finish_reason"] == "stop"

    def test_response_done_yields_stop(self):
        lm = _make_lm()
        events = [
            {"type": "response.output_text.delta", "data": {"delta": "x"}},
            {"type": "response.done", "data": {}},
        ]
        result = lm._parse_sse_stream(_sse_lines(events))
        assert result["choices"][0]["finish_reason"] == "stop"

    def test_response_incomplete_yields_length(self):
        """RED-first: response.incomplete must produce finish_reason='length', not 'stop'."""
        lm = _make_lm()
        events = [
            {"type": "response.output_text.delta", "data": {"delta": "partial"}},
            {"type": "response.incomplete", "data": {}},
        ]
        result = lm._parse_sse_stream(_sse_lines(events))
        assert result["choices"][0]["finish_reason"] == "length"


# ---------------------------------------------------------------------------
# 12. _make_request closes streaming response (FIX 2)
# ---------------------------------------------------------------------------


class TestMakeRequestClosesResponse:
    def test_streaming_response_closed_on_success_path(self):
        """The streaming Response's __exit__ must be called on the success path."""
        tm = _make_mock_token_manager()
        lm = _make_lm(token_manager=tm)

        events = _typical_sse_events(deltas=["ok"])
        mock_resp = _cm_mock_response(status_code=200, events=events)
        lm._http = MagicMock()
        lm._http.post.return_value = mock_resp

        lm._make_request(lm._build_request([{"role": "user", "content": "hi"}]))

        mock_resp.__exit__.assert_called_once()

    def test_streaming_response_closed_on_401_then_retry(self):
        """Both the 401 response and the success response must have __exit__ called."""
        tm = _make_mock_token_manager()
        lm = _make_lm(token_manager=tm)

        responses: List[MagicMock] = []
        call_count = [0]

        def fake_post(url, json=None, headers=None, stream=None, timeout=None):
            call_count[0] += 1
            if call_count[0] == 1:
                r = _cm_mock_response(status_code=401)
            else:
                r = _cm_mock_response(status_code=200, events=_typical_sse_events(deltas=["ok"]))
            responses.append(r)
            return r

        lm._http = MagicMock()
        lm._http.post.side_effect = fake_post

        lm._make_request(lm._build_request([{"role": "user", "content": "hi"}]))

        # Two POST calls made (401 attempt + success attempt)
        assert call_count[0] == 2
        # Both responses must have had __exit__ called (i.e. the context manager closed)
        for r in responses:
            r.__exit__.assert_called_once()


# ---------------------------------------------------------------------------
# 13. EOF without terminal event → truncated stream (FIX 1, HIGH)
# ---------------------------------------------------------------------------


class TestEofWithoutTerminalEvent:
    def test_eof_without_terminal_event_yields_length_finish_reason(self):
        """RED-first: EOF after only delta events (no terminal event) must yield
        finish_reason='length' (truncation), NOT 'stop'."""
        lm = _make_lm()
        good_payload = json.dumps({"type": "response.output_text.delta", "delta": "partial"})
        # Only a delta event — NO response.completed / response.done / response.incomplete
        lines = [
            'event: response.output_text.delta',
            f'data: {good_payload}',
            '',
            # EOF with no terminal event
        ]
        result = lm._parse_sse_stream(lines)
        # Must not silently present truncation as success
        assert result["choices"][0]["finish_reason"] != "stop", (
            "Expected finish_reason != 'stop' for truncated stream (EOF before terminal event)"
        )
        assert result["choices"][0]["finish_reason"] == "length"
        # Partial text must still be returned (don't discard accumulated deltas)
        assert result["choices"][0]["message"]["content"] == "partial"

    def test_eof_without_terminal_event_no_trailing_blank_yields_length(self):
        """EOF without trailing blank AND without terminal event → finish_reason='length'."""
        lm = _make_lm()
        good_payload = json.dumps({"type": "response.output_text.delta", "delta": "flush"})
        # No trailing blank, no terminal event — pure truncation
        lines = [
            'event: response.output_text.delta',
            f'data: {good_payload}',
            # NO blank line, NO terminal event — EOF
        ]
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["finish_reason"] == "length"
        assert result["choices"][0]["message"]["content"] == "flush"

    def test_terminal_event_at_eof_no_trailing_blank_still_stop(self):
        """A final event that has a terminal type but lacks a trailing blank line
        (EOF flushes it) must still yield finish_reason='stop' — it IS a clean end."""
        lm = _make_lm()
        delta_payload = json.dumps({"type": "response.output_text.delta", "delta": "done_text"})
        completed_payload = json.dumps({"type": "response.completed"})
        # The response.completed event has no trailing blank — EOF flushes it
        lines = [
            'event: response.output_text.delta',
            f'data: {delta_payload}',
            '',
            'event: response.completed',
            f'data: {completed_payload}',
            # NO trailing blank — EOF flush triggers here, but terminal event IS present
        ]
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["finish_reason"] == "stop"
        assert result["choices"][0]["message"]["content"] == "done_text"

    def test_stream_with_terminal_event_properly_terminated_still_stop(self):
        """A normally-terminated stream (terminal event + trailing blank) must
        still yield finish_reason='stop' — regression guard."""
        lm = _make_lm()
        events = [
            {"type": "response.output_text.delta", "data": {"delta": "hello"}},
            {"type": "response.completed", "data": {}},
        ]
        result = lm._parse_sse_stream(_sse_lines(events))
        assert result["choices"][0]["finish_reason"] == "stop"
        assert result["choices"][0]["message"]["content"] == "hello"


# ---------------------------------------------------------------------------
# 14. webbrowser.open() False → fall back to device auth (FIX 2, MEDIUM)
# ---------------------------------------------------------------------------


def _make_patched_token_manager_instance():
    """Return a bare CodexTokenManager instance with infrastructure attributes set,
    suitable for testing _browser_auth_flow and _run_auth_code_flow in isolation."""
    import vendor.codex_lm as _mod

    mgr = _mod.CodexTokenManager.__new__(_mod.CodexTokenManager)
    mgr._callback_host = "127.0.0.1"
    mgr._callback_port = 0
    mgr._CALLBACK_TIMEOUT_SECONDS = 1  # short so tests don't hang
    return mgr


def _base_server_patches():
    """Return a dict of common patch context-manager mocks needed to prevent
    the real HTTPServer / threading from running in tests."""
    import threading as _threading

    class _FakeThread:
        def __init__(self, **kwargs):
            self.daemon = kwargs.get("daemon", False)

        def start(self) -> None:
            pass

        def join(self, timeout: Optional[float] = None) -> None:
            pass  # Return immediately — no wait

    fake_event = MagicMock()
    fake_event.wait.return_value = True
    fake_event.is_set.return_value = False

    fake_server = MagicMock()

    return _FakeThread, fake_event, fake_server


class TestBrowserOpenFallback:
    """webbrowser.open() returning False must trigger device-auth fallback
    promptly instead of blocking on the callback server for the full timeout.

    All tests operate at _browser_auth_flow level with HTTPServer and threading
    fully mocked to prevent any real network or blocking activity.
    """

    def test_webbrowser_open_false_raises_promptly_in_browser_flow(self):
        """RED-first: when webbrowser.open returns False, _browser_auth_flow must
        raise RuntimeError promptly (before thread.join blocks for the full timeout)
        rather than blocking for _CALLBACK_TIMEOUT_SECONDS seconds."""
        import vendor.codex_lm as _mod

        mgr = _make_patched_token_manager_instance()
        FakeThread, fake_event, fake_server = _base_server_patches()

        join_called = []
        original_join = FakeThread.join

        class TrackingThread(FakeThread):
            def join(self, timeout=None):
                join_called.append(timeout)
                super().join(timeout=timeout)

        with (
            patch.object(mgr.__class__, "_generate_pkce", return_value=("verifier", "challenge")),
            patch.object(mgr.__class__, "_build_authorize_url", return_value="https://example.com/auth"),
            patch("vendor.codex_lm.webbrowser.open", return_value=False),
            patch("vendor.codex_lm.threading.Thread", TrackingThread),
            patch("vendor.codex_lm.threading.Event", return_value=fake_event),
            patch("vendor.codex_lm.HTTPServer", return_value=fake_server),
        ):
            with pytest.raises(RuntimeError, match="[Bb]rowser"):
                mgr._browser_auth_flow()

        # The join must NOT have been called (we raised before entering the wait)
        assert not join_called, (
            "thread.join must NOT be called when webbrowser.open returns False; "
            "the flow should raise immediately to avoid blocking"
        )

    def test_webbrowser_open_false_triggers_device_auth_via_run_flow(self):
        """_run_auth_code_flow must call _device_auth_flow when webbrowser.open
        returns False (i.e. the browser launch failure propagates to fallback)."""
        import vendor.codex_lm as _mod

        mgr = _make_patched_token_manager_instance()
        FakeThread, fake_event, fake_server = _base_server_patches()

        device_called = []

        def fake_device_auth():
            device_called.append(True)
            return {"access_token": "device_tok"}

        mgr._device_auth_flow = fake_device_auth  # type: ignore[method-assign]

        with (
            patch.object(mgr.__class__, "_generate_pkce", return_value=("verifier", "challenge")),
            patch.object(mgr.__class__, "_build_authorize_url", return_value="https://example.com/auth"),
            patch("vendor.codex_lm.webbrowser.open", return_value=False),
            patch("vendor.codex_lm.threading.Thread", FakeThread),
            patch("vendor.codex_lm.threading.Event", return_value=fake_event),
            patch("vendor.codex_lm.HTTPServer", return_value=fake_server),
        ):
            result = mgr._run_auth_code_flow()

        assert device_called, "_device_auth_flow must be called when webbrowser.open returns False"
        assert result == {"access_token": "device_tok"}

    def test_webbrowser_open_true_proceeds_to_thread_join(self):
        """When webbrowser.open returns True the code must enter thread.join
        (callback-wait path), not raise before joining."""
        import vendor.codex_lm as _mod

        mgr = _make_patched_token_manager_instance()
        FakeThread, fake_event, fake_server = _base_server_patches()

        join_called = []

        class TrackingThread(FakeThread):
            def join(self, timeout=None):
                join_called.append(timeout)

        with (
            patch.object(mgr.__class__, "_generate_pkce", return_value=("verifier", "challenge")),
            patch.object(mgr.__class__, "_build_authorize_url", return_value="https://example.com/auth"),
            patch("vendor.codex_lm.webbrowser.open", return_value=True),
            patch("vendor.codex_lm.threading.Thread", TrackingThread),
            patch("vendor.codex_lm.threading.Event", return_value=fake_event),
            patch("vendor.codex_lm.HTTPServer", return_value=fake_server),
        ):
            # No code received → RuntimeError from _browser_auth_flow. That's fine.
            with pytest.raises(RuntimeError):
                mgr._browser_auth_flow()

        assert join_called, "thread.join must be called when webbrowser.open returns True"


# ---------------------------------------------------------------------------
# 15. [DONE] sentinel must yield finish_reason="stop" (FIX 1 regression)
# ---------------------------------------------------------------------------


class TestDoneSentinelFinishReason:
    """Regression: data: [DONE] sentinel must be treated as a clean terminal event,
    yielding finish_reason='stop', not 'length'."""

    def test_done_sentinel_yields_stop_finish_reason(self):
        """RED-first: a stream ending in data: [DONE] (after delta events) must
        yield finish_reason='stop', not 'length'.

        Before the fix, the [DONE] path set done=True but NOT terminal_event_seen=True,
        so the EOF fallback `if not terminal_event_seen: finish_reason='length'` ran
        and wrongly overwrote the result to 'length'."""
        lm = _make_lm()
        good_payload = json.dumps({"type": "response.output_text.delta", "delta": "text"})
        lines = [
            "event: response.output_text.delta",
            f"data: {good_payload}",
            "",
            "data: [DONE]",
            "",
        ]
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["finish_reason"] == "stop", (
            "data: [DONE] is a clean terminator and must yield finish_reason='stop', not 'length'"
        )
        # Content must still be accumulated correctly (regression guard)
        assert result["choices"][0]["message"]["content"] == "text"

    def test_done_sentinel_no_delta_yields_stop(self):
        """[DONE] with no preceding delta events must still yield finish_reason='stop'."""
        lm = _make_lm()
        lines = [
            "data: [DONE]",
            "",
        ]
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["finish_reason"] == "stop"

    def test_done_sentinel_vs_response_incomplete_still_length(self):
        """response.incomplete (not [DONE]) must still yield finish_reason='length'
        (regression guard for the other terminal-event path)."""
        lm = _make_lm()
        events = [
            {"type": "response.output_text.delta", "data": {"delta": "partial"}},
            {"type": "response.incomplete", "data": {}},
        ]
        result = lm._parse_sse_stream(_sse_lines(events))
        assert result["choices"][0]["finish_reason"] == "length"

    def test_eof_no_terminal_still_length_after_done_fix(self):
        """EOF without any terminal event (no [DONE], no response.*) must still
        yield finish_reason='length' (regression guard)."""
        lm = _make_lm()
        good_payload = json.dumps({"type": "response.output_text.delta", "delta": "partial"})
        lines = [
            "event: response.output_text.delta",
            f"data: {good_payload}",
            "",
        ]
        result = lm._parse_sse_stream(lines)
        assert result["choices"][0]["finish_reason"] == "length"


# ---------------------------------------------------------------------------
# 16. Browser-launch-failure closes callback server (FIX 2 regression)
# ---------------------------------------------------------------------------


class TestBrowserLaunchFailureClosesServer:
    """Regression: when webbrowser.open() returns False, the callback HTTPServer
    must be closed (server_close called) before falling back to device auth,
    so the ephemeral port is released immediately rather than being held until
    the serve loop's deadline expires."""

    def test_server_close_called_on_browser_open_false(self):
        """RED-first: server.server_close() must be called when webbrowser.open()
        returns False.

        Before the fix, the early-exit path (raise RuntimeError) jumped out of
        _browser_auth_flow without calling server.server_close(), leaving the
        daemon thread bound to the port until its deadline."""
        import vendor.codex_lm as _mod

        mgr = _make_patched_token_manager_instance()
        FakeThread, fake_event, fake_server = _base_server_patches()

        with (
            patch.object(mgr.__class__, "_generate_pkce", return_value=("verifier", "challenge")),
            patch.object(mgr.__class__, "_build_authorize_url", return_value="https://example.com/auth"),
            patch("vendor.codex_lm.webbrowser.open", return_value=False),
            patch("vendor.codex_lm.threading.Thread", FakeThread),
            patch("vendor.codex_lm.threading.Event", return_value=fake_event),
            patch("vendor.codex_lm.HTTPServer", return_value=fake_server),
        ):
            with pytest.raises(RuntimeError, match="[Bb]rowser"):
                mgr._browser_auth_flow()

        # server_close() must have been called to release the port
        fake_server.server_close.assert_called(), (
            "server.server_close() must be called on the browser-launch-failed path "
            "to release the ephemeral port before the device-auth fallback"
        )

    def test_done_event_set_on_browser_open_false(self):
        """The done/stop threading.Event must be set when webbrowser.open() returns
        False so the serve loop in the daemon thread exits promptly."""
        import vendor.codex_lm as _mod

        mgr = _make_patched_token_manager_instance()
        FakeThread, fake_event, fake_server = _base_server_patches()

        with (
            patch.object(mgr.__class__, "_generate_pkce", return_value=("verifier", "challenge")),
            patch.object(mgr.__class__, "_build_authorize_url", return_value="https://example.com/auth"),
            patch("vendor.codex_lm.webbrowser.open", return_value=False),
            patch("vendor.codex_lm.threading.Thread", FakeThread),
            patch("vendor.codex_lm.threading.Event", return_value=fake_event),
            patch("vendor.codex_lm.HTTPServer", return_value=fake_server),
        ):
            with pytest.raises(RuntimeError, match="[Bb]rowser"):
                mgr._browser_auth_flow()

        # done event must be set so the serve loop stops
        fake_event.set.assert_called(), (
            "done event must be set when browser launch fails so the serve thread exits"
        )
