"""Offline real-predictor regression test for CodexLM (Phase 4b).

Proves that ``dspy.Predict("question -> answer")`` works end-to-end THROUGH a
real ``CodexLM`` instance with:

- a stub token_manager (no auth / network),
- a monkeypatched ``_make_request`` that returns a canned parsed-SSE response
  without hitting any HTTP endpoint.

Mirrors the pattern used in ``test_self_improving_agent_bdd.py``
(``test_forward_runs_through_real_dspy_predictors_without_config_none_crash``):
a real ``dspy.Predict`` + ``dspy.JSONAdapter`` is wired, a custom ``BaseLM``
subclass handles the forward call, and no live network calls are made.

All tests are offline-safe.  The live smoke test is skipped by default and
gated behind the ``CODEX_LIVE_TEST`` environment variable.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest

import dspy
from vendor.codex_lm import CodexLM, CodexTokenManager


# ---------------------------------------------------------------------------
# Stub helpers
# ---------------------------------------------------------------------------


def _make_stub_token_manager(
    token: str = "fake-token",
    account_id: str = "acct_test",
) -> MagicMock:
    """Return a stub token manager that never touches the network."""
    mgr = MagicMock(spec=CodexTokenManager)
    mgr.get_token.return_value = token
    mgr.get_account_id.return_value = account_id
    mgr.ORIGINATOR = "pi"
    return mgr


def _build_canned_raw_response(answer_text: str) -> Dict[str, Any]:
    """Return a raw response dict (as CodexLM._parse_sse_stream produces) with a known answer.

    We patch ``_make_request`` to return this directly, bypassing all HTTP / SSE
    so the test stays fully offline while still exercising the real
    ``_ChatResponse`` → dspy adapter → ``Predict`` parsing path.
    """
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": answer_text},
                "finish_reason": "stop",
            }
        ],
        "model": "gpt-5.3-codex-spark",
        "usage": {"prompt_tokens": 4, "completion_tokens": 8},
    }


# ---------------------------------------------------------------------------
# Test 1: Basic Predict path through CodexLM
# ---------------------------------------------------------------------------

# A JSON blob satisfying the `question -> answer` signature output field.
_CANNED_ANSWER = "Paris"
_CANNED_CONTENT = json.dumps({"answer": _CANNED_ANSWER})


def test_dspy_predict_through_codex_lm_returns_expected_answer(monkeypatch):
    """dspy.Predict("question -> answer") routed through a real CodexLM must
    parse the canned response and expose `out.answer`.

    No HTTP calls are made: ``_make_request`` is replaced by a stub that returns
    the canned raw response dict, exercising the real BaseLM contract
    (history / _process_completion / adapter parsing).
    """
    stub_tm = _make_stub_token_manager()
    lm = CodexLM(model="gpt-5.3-codex-spark", token_manager=stub_tm, cache_ttl=0)

    # Patch _make_request to return the canned raw response (no HTTP).
    monkeypatch.setattr(lm, "_make_request", lambda body: _build_canned_raw_response(_CANNED_CONTENT))

    dspy.configure(lm=lm, adapter=dspy.JSONAdapter())
    pred = dspy.Predict("question -> answer")
    out = pred(question="What is the capital of France?")

    assert out.answer == _CANNED_ANSWER


def test_codex_lm_history_populated_after_predict(monkeypatch):
    """After a Predict call the LM's history must be non-empty (BaseLM contract)."""
    stub_tm = _make_stub_token_manager()
    lm = CodexLM(model="gpt-5.3-codex-spark", token_manager=stub_tm, cache_ttl=0)

    monkeypatch.setattr(lm, "_make_request", lambda body: _build_canned_raw_response(_CANNED_CONTENT))

    dspy.configure(lm=lm, adapter=dspy.JSONAdapter())
    pred = dspy.Predict("question -> answer")
    pred(question="What is 2+2?")

    assert len(lm.history) > 0, "BaseLM history must be populated after a successful forward"


def test_codex_lm_usage_incremented_after_predict(monkeypatch):
    """Usage counters must increment once after a real Predict call."""
    stub_tm = _make_stub_token_manager()
    lm = CodexLM(model="gpt-5.3-codex-spark", token_manager=stub_tm, cache_ttl=0)

    monkeypatch.setattr(lm, "_make_request", lambda body: _build_canned_raw_response(_CANNED_CONTENT))

    dspy.configure(lm=lm, adapter=dspy.JSONAdapter())
    pred = dspy.Predict("question -> answer")
    pred(question="Does usage tracking work?")

    usage = lm.get_usage()
    assert usage["requests"] == 1


# ---------------------------------------------------------------------------
# Test 2: SSE-fixture variant (monkeypatching _http.post)
#
# This variant patches ``lm._http.post`` with a context-manager mock whose
# ``iter_lines()`` yields fixture SSE lines — the same style used throughout
# test_codex_lm.py — so that ``_make_request`` and ``_parse_sse_stream`` are
# both exercised for real (deeper integration than the _make_request stub above).
# ---------------------------------------------------------------------------


def _sse_lines_for_answer(answer_text: str) -> List[str]:
    """Build canned SSE lines that yield a single assistant text delta."""
    canned_json = json.dumps({"answer": answer_text})
    events = [
        {
            "type": "response.output_text.delta",
            "data": json.dumps({"type": "response.output_text.delta", "delta": canned_json}),
        },
        {
            "type": "response.completed",
            "data": json.dumps(
                {
                    "type": "response.completed",
                    "response": {
                        "usage": {"input_tokens": 4, "output_tokens": 8}
                    },
                }
            ),
        },
    ]
    lines: List[str] = []
    for ev in events:
        lines.append(f"event: {ev['type']}")
        lines.append(f"data: {ev['data']}")
        lines.append("")  # blank line = event separator
    return lines


def _make_http_mock(sse_lines: List[str]) -> MagicMock:
    """Return a MagicMock that emulates ``requests.Session.post`` as a context manager."""
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status = MagicMock()
    resp.iter_lines.return_value = iter(sse_lines)
    resp.__enter__ = MagicMock(return_value=resp)
    resp.__exit__ = MagicMock(return_value=False)

    session = MagicMock()
    session.post.return_value = resp
    return session


def test_dspy_predict_through_codex_lm_with_sse_fixture(monkeypatch):
    """Deep integration: _http.post is stubbed with SSE fixture lines so both
    ``_make_request`` and ``_parse_sse_stream`` run for real.

    This is the deepest offline test — only actual HTTP transport is bypassed.
    The cache is ENABLED (default TTL) so that any dspy-internal second call
    hits the cache rather than re-consuming the exhausted iter_lines iterator.
    """
    stub_tm = _make_stub_token_manager()
    # Use default cache_ttl (3600) so repeated internal calls hit the cache
    # rather than trying to re-read the already-exhausted iter_lines iterator.
    lm = CodexLM(model="gpt-5.3-codex-spark", token_manager=stub_tm)

    # Pass the plain answer string. _sse_lines_for_answer internally wraps it
    # as json.dumps({"answer": answer_text}) to produce the SSE delta content.
    # The JSONAdapter then parses that JSON and extracts out.answer == "Berlin".
    sse_lines = _sse_lines_for_answer("Berlin")
    lm._http = _make_http_mock(sse_lines)

    dspy.configure(lm=lm, adapter=dspy.JSONAdapter())
    pred = dspy.Predict("question -> answer")
    out = pred(question="What is the capital of Germany?")

    # The SSE fixture produces {"answer": "Berlin"} as the delta content, which
    # the JSON adapter parses into out.answer.
    assert out.answer == "Berlin"


# ---------------------------------------------------------------------------
# Live smoke test — SKIPPED by default; set CODEX_LIVE_TEST=1 to enable.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("CODEX_LIVE_TEST", "").strip().lower() not in {"1", "true", "yes", "on"},
    reason="live Codex test disabled — set CODEX_LIVE_TEST=1 (or true/yes/on) to run",
)
def test_codex_live_smoke():  # pragma: no cover
    """Live end-to-end smoke test.

    Builds a real CodexLM (triggers PKCE browser auth if no cached token),
    calls a trivial dspy.Predict, and asserts a non-empty answer is returned.

    NOT run in CI.  Execute manually with::

        CODEX_LIVE_TEST=1 python -m pytest tests/test_codex_real_predictor.py::test_codex_live_smoke -v
    """
    lm = CodexLM(model="gpt-5.3-codex-spark", temperature=0.0, max_tokens=64)
    dspy.configure(lm=lm, adapter=dspy.JSONAdapter())
    pred = dspy.Predict("question -> answer")
    out = pred(question="What is 1+1? Reply with a single integer.")
    assert out.answer, "Live smoke test: expected a non-empty answer"
