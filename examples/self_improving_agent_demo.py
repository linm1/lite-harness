"""Runnable demo: self-improving agent with selectable LM provider.

Primary generator and the INDEPENDENT judge use different model instances so
the verifier is genuinely separate from the generator (not self-critique).

Run from the repo root:
  python examples/self_improving_agent_demo.py [--provider {copilot,codex,hybrid}]

Auth:
  * ``--provider codex`` uses your ChatGPT/Codex subscription via OAuth.  If
    you are already logged in with the Codex CLI, the existing token at
    ``~/.codex/auth.json`` (``$CODEX_HOME/auth.json``) is reused automatically —
    no browser login is required.  Otherwise the first run triggers the
    PKCE browser (or headless device) auth flow.
  * ``--provider copilot`` (default) uses GitHub Copilot models (gpt-5-mini).
    Set ``COPILOT_ENTERPRISE_DOMAIN`` to target a GitHub Enterprise Server instance.
  * ``--provider hybrid`` uses Copilot as the generator and Codex as the
    independent judge (cross-vendor verifier).

Env overrides (codex / hybrid):
  * ``CODEX_MODEL``  — model name (default ``gpt-5.4``; codex-only names such
    as ``gpt-5.3-codex-spark`` are NOT served for ChatGPT accounts).
  * ``CODEX_SEND_SAMPLING_PARAMS=1`` — include temperature/top_p/max_output_tokens
    (the ChatGPT-account Codex endpoint rejects these, so they are omitted by
    default).

Env overrides (copilot / hybrid):
  * ``COPILOT_ENTERPRISE_DOMAIN`` — route to a GitHub Enterprise Server instance
    (e.g. ``parexel.ghe.com``).  Per-domain token cache and proxy-ep API base
    discovery activate automatically.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Make `src/` and the vendored adapter importable when run as a script.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import dspy

from self_improving_agent import ExperimentResult, SelfImprovingAgent
from vendor.copilot_lm import CopilotLM
from vendor.codex_lm import CodexLM


class InMemoryRules:
    """Trivial Memory: substring recall, append-only remember."""
    def __init__(self) -> None:
        self.rules: list[tuple[str, str]] = []

    def recall(self, topic: str) -> list[str]:
        return [rule for rule, _ in self.rules if topic.lower() in rule.lower()]

    def remember(self, rule: str, evidence: str) -> str:
        self.rules.append((rule, evidence))
        return "stored"


class LocalLab:
    """Demo Lab stub. Replace with a real, isolated sandbox runner in production."""
    def run_experiment(self, plan: str) -> ExperimentResult:
        return ExperimentResult(plan=plan, logs="demo sandbox executed", score=1.0, artifact_notes=[])


def build_agent(provider: str = "copilot") -> SelfImprovingAgent:
    """Build a SelfImprovingAgent backed by the selected LM provider.

    Args:
        provider: ``"copilot"`` (default), ``"codex"``, or ``"hybrid"``.
            When ``"copilot"`` the agent uses CopilotLM with gpt-5-mini for
            both generator and judge; when ``"codex"`` it uses CodexLM backed
            by the ChatGPT/Codex Responses API; when ``"hybrid"`` it uses
            CopilotLM as the generator and CodexLM as the independent judge
            (cross-vendor verifier).

    Raises:
        ValueError: If ``provider`` is not ``"copilot"``, ``"codex"``, or
            ``"hybrid"``.

    Returns:
        A configured :class:`SelfImprovingAgent` instance.
    """
    if provider == "codex":
        # ChatGPT-subscription Codex (OAuth).  Auth is reused from the Codex
        # CLI login (``~/.codex/auth.json``) when present, so no fresh browser
        # flow is required on first run.
        #
        # Model default is ``gpt-5.4`` — a model the ChatGPT-account Codex
        # Responses endpoint actually serves (codex-only model names such as
        # ``gpt-5.3-codex-spark`` are rejected for ChatGPT accounts).  Override
        # with CODEX_MODEL.  Primary generator and independent judge are
        # separate instances; if only one model name is available both share
        # the same string while remaining independent instances.
        codex_model = os.environ.get("CODEX_MODEL", "gpt-5.4")
        primary_lm = CodexLM(model=codex_model, temperature=0.2)
        judge_lm = CodexLM(model=codex_model, temperature=0.0)
    elif provider == "copilot":
        # Primary generator and independent judge both use gpt-5-mini.
        # Model strings intentionally match the tests/test_demo_models.py contract.
        primary_lm = CopilotLM(model="gpt-5-mini", temperature=0.2)
        judge_lm = CopilotLM(model="gpt-5-mini", temperature=0.0)
    elif provider == "hybrid":
        # Cross-vendor independent verifier: Copilot generator + Codex judge.
        primary_lm = CopilotLM(model="gpt-5-mini", temperature=0.2)
        judge_lm = CodexLM(model=os.environ.get("CODEX_MODEL", "gpt-5.4"), temperature=0.0)
    else:
        raise ValueError(
            f"Unknown provider: {provider!r}; expected 'copilot', 'codex', or 'hybrid'"
        )

    dspy.configure(lm=primary_lm)
    return SelfImprovingAgent(memory=InMemoryRules(), lab=LocalLab(), judge_lm=judge_lm, max_steps=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Self-improving agent demo")
    parser.add_argument(
        "--provider",
        choices=["copilot", "codex", "hybrid"],
        default="copilot",
        help="LM provider to use: copilot (default), codex, or hybrid (Copilot generator + Codex judge)",
    )
    args = parser.parse_args()

    agent = build_agent(provider=args.provider)
    result = agent(
        goal="Improve the test strategy for the package",
        rubric="Answer must cite executed experiments and persist only reusable rules.",
    )
    print(result)
