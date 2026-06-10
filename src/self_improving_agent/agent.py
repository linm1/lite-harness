from __future__ import annotations
from collections.abc import Callable
from typing import Any
import dspy
from .interfaces import Lab, Memory
from .models import GradeResult, LearnedRule
from .signatures import DistillRules, GenerateAnswer, GradeEvidence


class SelfImprovingAgent(dspy.Module):
    """DSPy implementation of the Ax-style self-improving agent."""

    def __init__(
        self,
        *,
        memory: Memory,
        lab: Lab,
        judge_lm: Any,
        max_steps: int = 3,
        pass_threshold: float | None = None,
        generate: Callable[..., Any] | None = None,
        grade: Callable[..., Any] | None = None,
        distill: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__()
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.memory = memory
        self.lab = lab
        self.judge_lm = judge_lm
        self.max_steps = max_steps
        self.pass_threshold = pass_threshold
        self.generate = generate or dspy.ChainOfThought(GenerateAnswer)
        self.grade = grade or dspy.ChainOfThought(GradeEvidence)
        self.distill = distill or dspy.ChainOfThought(DistillRules)
