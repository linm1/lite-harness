# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A DSPy/Python port of an Ax-style **self-improving agent**: it recalls verified
rules, runs sandbox experiments, grades evidence against a rubric with an
*independent* judge LM, self-corrects within a bounded retry loop, and persists
only distilled reusable rules. The package name is `self-improving-agent`; the
repo nickname is "lite-harness".

The implementation plan that this codebase realizes is checked in at
[2026-06-10_090350-dspy-self-improving-agent-bdd.md](2026-06-10_090350-dspy-self-improving-agent-bdd.md) — read its
"BDD Acceptance Criteria" and "Handoff Summary" sections before changing agent
control flow; the scenarios there are the spec the tests enforce.

## Commands

```bash
# Install (editable) with test extras — uses uv (uv.lock present) or pip
uv pip install -e ".[test]"     # or: pip install -e ".[test]"

# Run the full unit suite (no network — see "Test isolation" below)
pytest -q

# Single test / single test by node id
pytest tests/test_self_improving_agent_bdd.py -q
pytest "tests/test_demo_models.py::test_build_agent_uses_correct_provider_models[copilot-expected_models0]" -q

# Run the live demo (makes real LLM calls — never in CI)
python examples/self_improving_agent_demo.py --provider copilot   # default
python examples/self_improving_agent_demo.py --provider codex
python examples/self_improving_agent_demo.py --provider hybrid    # Copilot generator + Codex judge

# Enterprise Copilot (set domain before running)
COPILOT_ENTERPRISE_DOMAIN=parexel.ghe.com python examples/self_improving_agent_demo.py --provider copilot
```

`pyproject.toml` sets `pythonpath = ["src", "."]`, so `self_improving_agent`
(from `src/`) and `vendor` / `examples` (from repo root) import without
installation during tests.

## Architecture

Two independent layers. Keep them independent.

### 1. The agent (`src/self_improving_agent/`) — provider-agnostic

A deterministic `dspy.Module` controller, **not** a single unconstrained
`dspy.ReAct` agent. Python control flow enforces the invariants; DSPy predictors
only do generation/grading/distillation. The central loop lives in
[agent.py](src/self_improving_agent/agent.py) `SelfImprovingAgent.forward`:

```
recall(goal)                                  # memory.recall, exactly once, before generation
for attempt in range(max_steps):
    generate(goal, rubric, recalled_rules, evidence, feedback)
    run every proposed experiment via lab.run_experiment
    grade with judge_lm against rubric + THIS attempt's evidence  # independent verifier
    if passed: distill reusable rules -> memory.remember only those -> return
    feedback = grade.feedback
return best failed prediction (no memory writes)
```

Invariants that the BDD tests pin (don't break these):
- **Recall happens once, before the first generation.**
- **The judge runs inside `with dspy.context(lm=self.judge_lm)`** — grading must
  be a separate model context from generation, not self-critique. When
  `judge_lm is None` the primary LM grades (test-only path).
- **`evidence` fed to the judge is THIS attempt only**; `prior_evidence`
  (accumulated across attempts) is fed only to the *generator* next round.
- **Memory is written only after a passing grade.** Failed attempts never call
  `memory.remember`. All distilled rules are Pydantic-validated *before* any are
  persisted, so a malformed rule can't leave memory half-written.
- **`max_steps` strictly bounds attempts**; on exhaustion return the best-scoring
  prediction via `_choose_better`.

Module responsibilities:
- [models.py](src/self_improving_agent/models.py) — Pydantic v2 DTOs
  (`ExperimentResult`, `GradeResult`, `LearnedRule`). `GradeResult` is
  `strict=True` and `score` is constrained to `[0.0, 1.0]`.
- [interfaces.py](src/self_improving_agent/interfaces.py) — `Memory` and `Lab`
  `Protocol`s. `Lab.run_experiment` is deliberately an interface: the demo stub
  is **not** sandboxed; a production `Lab` must isolate filesystem/network/process.
- [signatures.py](src/self_improving_agent/signatures.py) — the three
  `dspy.Signature`s. Their input/output field names are asserted exactly by
  `tests/test_signatures.py`; renaming a field is a contract change.
- The agent takes injectable `generate`/`grade`/`distill` callables (default
  `dspy.ChainOfThought`). Tests inject scripted predictors so no network is hit.

### 2. Vendored LM adapters (`vendor/`) — the OAuth "harness"

DSPy `BaseLM` implementations that authenticate against consumer subscriptions
instead of API keys. This is where the project's recent work concentrated.

- [_lm_common.py](vendor/_lm_common.py) — shared, provider-agnostic layer:
  `_make_retry_session`, `ResponseCache` (TTL), `_ChatResponse` (attribute-access
  wrapper DSPy's `BaseLM._process_completion` requires), `decode_jwt_claim`.
  **Put shared adapter logic here, not in a sibling.**
- [copilot_lm.py](vendor/copilot_lm.py) — `CopilotLM` over the GitHub Copilot
  chat-completions API; GitHub OAuth **device flow**. GPT-5 family needs
  `max_completion_tokens` (see `uses_max_completion_tokens`). The VS Code client
  ID and `VS_CODE_HEADERS` are the only ones GitHub authorizes — don't substitute.
  Enterprise/business Copilot is supported via `COPILOT_ENTERPRISE_DOMAIN` (or
  the `enterprise_domain=` constructor arg): per-domain endpoints are built at
  init time, the API base is resolved dynamically via `proxy-ep` from the session
  token with an SSRF guard (`_is_trusted_api_host`), and the token cache is
  per-domain (`token-<domain>-<hash>.json`) so switching domains never reuses a
  stale credential.
- [codex_lm.py](vendor/codex_lm.py) — `CodexLM` over the ChatGPT/Codex
  **Responses API with SSE streaming**; PKCE auth-code flow (browser) with a
  headless device-auth fallback. `CodexTokenManager` bootstraps from the Codex
  CLI's `~/.codex/auth.json` (honoring `$CODEX_HOME`) so a user already logged
  in via the Codex CLI skips the browser entirely.

The two `*TokenManager` classes share a structure (in-memory cache → disk cache →
refresh → full flow) but their endpoints/flows differ; keep them as siblings.

### How the layers meet

Only [examples/self_improving_agent_demo.py](examples/self_improving_agent_demo.py)
`build_agent(provider=...)` wires a vendored LM into the agent. The agent core
never imports `vendor`.

## ChatGPT/Codex endpoint constraints (hard-won, easy to regress)

The ChatGPT-*subscription* Codex Responses endpoint differs from an API-key
OpenAI endpoint. These are encoded in the code and the tests:

- It **rejects** `temperature`, `top_p`, and `max_output_tokens` with HTTP 400.
  `_build_request` omits them by default; opt back in only via
  `CODEX_SEND_SAMPLING_PARAMS=1` (for API-key backends).
- It **rejects codex-only model names** (e.g. `gpt-5.3-codex-spark`). The demo
  default is `CODEX_MODEL=gpt-5.4`, a model ChatGPT accounts actually serve.
- SSE terminal handling: a `[DONE]` sentinel is a *clean* stop (`finish_reason
  "stop"`); EOF before any terminal event is a *truncated* stream
  (`finish_reason "length"`). `_parse_sse_stream` distinguishes these and the
  tests assert it — don't collapse the two.
- OAuth callback host is validated fail-closed to `127.0.0.1`/`localhost` only
  (IPv6 `::1` is rejected by design). `CODEX_OAUTH_CALLBACK_HOST` overrides.

## Test isolation (a project rule, not a default)

Unit tests must make **zero network calls and trigger no auth flow**. Enforced by:
- Scripted predictors injected into the agent (BDD tests).
- Patching `CopilotLM`/`CodexLM`/`dspy.configure` in `test_demo_models.py`;
  these tests also assert **provider isolation** — selecting one provider must
  never construct the other, and an unknown provider raises `ValueError` before
  any LM is built or `dspy.configure` runs.
- `tests/test_vendor_exports.py` keeps vendor imports lazy/import-safe and
  asserts importing `vendor` triggers no network. When adding a vendor symbol,
  update `vendor/__init__.py.__all__` and that test together.

When touching `vendor/`, run `tests/test_codex_lm.py`,
`tests/test_codex_token_manager.py`, and `tests/test_vendor_exports.py`. SSE
parsing and token-lifecycle logic are pure/mocked — test them without live auth.
