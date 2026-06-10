from __future__ import annotations
import dspy
from .models import LearnedRule


class GenerateAnswer(dspy.Signature):
    """Solve the goal according to the rubric using recalled rules and experiment evidence."""
    goal: str = dspy.InputField(desc="User goal to solve")
    rubric: str = dspy.InputField(desc="Rubric used by the independent verifier")
    recalled_rules: list[str] = dspy.InputField(desc="Relevant verified memory rules recalled before generation")
    evidence: list[str] = dspy.InputField(desc="Observed experiment results and prior answer evidence")
    feedback: str = dspy.InputField(desc="Verifier feedback from the previous failed attempt, empty on first attempt")
    answer: str = dspy.OutputField(desc="Best current answer to the goal")
    experiments: list[str] = dspy.OutputField(desc="Sandbox experiment plans to run before grading")
    learned_rules: list[LearnedRule] = dspy.OutputField(desc="Candidate reusable rules; only persist after verification passes")


class GradeEvidence(dspy.Signature):
    """Independently grade answer and experiment evidence against the rubric."""
    rubric: str = dspy.InputField()
    evidence: list[str] = dspy.InputField(desc="Answer plus observed experiment results")
    passed: bool = dspy.OutputField()
    feedback: str = dspy.OutputField()
    missing: list[str] = dspy.OutputField()
    score: float | None = dspy.OutputField(desc="Optional confidence/quality score from 0.0 to 1.0")


class DistillRules(dspy.Signature):
    """Distill reusable verified rules from a successful attempt without storing raw failure notes."""
    goal: str = dspy.InputField()
    rubric: str = dspy.InputField()
    answer: str = dspy.InputField()
    evidence: list[str] = dspy.InputField()
    recalled_rules: list[str] = dspy.InputField()
    learned_rules: list[LearnedRule] = dspy.OutputField(desc="Reusable rules supported by successful evidence")
