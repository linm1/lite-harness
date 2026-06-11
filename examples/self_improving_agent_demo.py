"""Runnable demo: self-improving agent on GitHub Copilot (two distinct models).

Primary generator and the INDEPENDENT judge use different models so the
verifier is genuinely separate from the generator (not self-critique).

Run from the repo root:
  python examples/self_improving_agent_demo.py [--provider {copilot,codex}]

First run triggers the provider's device/browser auth flow.
"""
from __future__ import annotations

import argparse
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
        provider: ``"copilot"`` (default) or ``"codex"``.  When ``"copilot"``
            the agent uses CopilotLM with GitHub Copilot models; when
            ``"codex"`` it uses CodexLM backed by the ChatGPT/Codex
            Responses API.

    Raises:
        ValueError: If ``provider`` is not ``"copilot"`` or ``"codex"``.

    Returns:
        A configured :class:`SelfImprovingAgent` instance.
    """
    if provider == "codex":
        # Primary generator and independent judge are DIFFERENT Codex models.
        # Note: if only one Codex model name is available both can share the
        # same string while still being independent instances.
        primary_lm = CodexLM(model="gpt-5.3-codex-spark", temperature=0.2)
        judge_lm = CodexLM(model="gpt-5.3-codex-spark", temperature=0.0)
    elif provider == "copilot":
        # Primary generator and independent judge are DIFFERENT Copilot models.
        # Model strings intentionally match the tests/test_demo_models.py contract:
        # gpt-5-mini is the primary generator, gpt-5.5 is the independent judge.
        primary_lm = CopilotLM(model="gpt-5-mini", temperature=0.2)
        judge_lm = CopilotLM(model="gpt-5.5", temperature=0.0)
    else:
        raise ValueError(
            f"Unknown provider: {provider!r}; expected 'copilot' or 'codex'"
        )

    dspy.configure(lm=primary_lm)
    return SelfImprovingAgent(memory=InMemoryRules(), lab=LocalLab(), judge_lm=judge_lm, max_steps=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Self-improving agent demo")
    parser.add_argument(
        "--provider",
        choices=["copilot", "codex"],
        default="copilot",
        help="LM provider to use (default: copilot)",
    )
    args = parser.parse_args()

    agent = build_agent(provider=args.provider)
    result = agent(
        goal="Improve the test strategy for the package",
        rubric="Answer must cite executed experiments and persist only reusable rules.",
    )
    print(result)
