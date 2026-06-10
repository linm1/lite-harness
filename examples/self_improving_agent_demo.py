"""Runnable demo: self-improving agent on GitHub Copilot (two distinct models).

Primary generator and the INDEPENDENT judge use different Copilot models so the
verifier is genuinely separate from the generator (not self-critique).

Run from the repo root:  python examples/self_improving_agent_demo.py
First run triggers the GitHub Copilot device-flow auth prompt.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make `src/` and the vendored adapter importable when run as a script.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import dspy

from self_improving_agent import ExperimentResult, SelfImprovingAgent
from vendor.copilot_lm import CopilotLM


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


def build_agent() -> SelfImprovingAgent:
    # Primary generator and independent judge are DIFFERENT Copilot models.
    primary_lm = CopilotLM(model="gpt-4o", temperature=0.2)
    judge_lm = CopilotLM(model="gpt-5", temperature=0.0)
    dspy.configure(lm=primary_lm)
    return SelfImprovingAgent(memory=InMemoryRules(), lab=LocalLab(), judge_lm=judge_lm, max_steps=3)


if __name__ == "__main__":
    agent = build_agent()
    result = agent(
        goal="Improve the test strategy for the package",
        rubric="Answer must cite executed experiments and persist only reusable rules.",
    )
    print(result)
