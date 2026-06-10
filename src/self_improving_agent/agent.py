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

    # ------------------------------------------------------------------
    # Main control flow
    # ------------------------------------------------------------------

    def forward(self, *, goal: str, rubric: str) -> dspy.Prediction:
        recalled_rules = self.memory.recall(topic=goal)
        feedback: str = ""
        prior_evidence: list[str] = []
        best: dspy.Prediction | None = None

        for attempt in range(self.max_steps):
            gen_kwargs: dict[str, Any] = dict(
                goal=goal,
                rubric=rubric,
                recalled_rules=recalled_rules,
                evidence=prior_evidence,
                feedback=feedback,
            )
            if attempt > 0:
                gen_kwargs["config"] = {"rollout_id": attempt}
            prediction = self.generate(**gen_kwargs)

            experiment_results = [
                self.lab.run_experiment(plan) for plan in prediction.experiments
            ]

            # Evidence for THIS attempt only (fed to judge)
            evidence = [
                prediction.answer,
                *[r.model_dump_json() for r in experiment_results],
            ]

            # Accumulate across attempts (fed to generator next round)
            prior_evidence = prior_evidence + evidence

            raw_grade = self._grade(rubric=rubric, evidence=evidence)
            grade = self._coerce_grade(raw_grade)

            current = dspy.Prediction(
                answer=prediction.answer,
                experiments=experiment_results,
                learned_rules=list(prediction.learned_rules or []),
                grade=grade,
                attempts=attempt + 1,
            )
            best = self._choose_better(best, current)

            if self._passed(grade):
                learned_rules = self._distill_and_remember(
                    goal=goal,
                    rubric=rubric,
                    answer=prediction.answer,
                    evidence=evidence,
                    recalled_rules=recalled_rules,
                )
                return dspy.Prediction(
                    answer=prediction.answer,
                    experiments=experiment_results,
                    learned_rules=learned_rules,
                    grade=grade,
                    attempts=attempt + 1,
                )

            feedback = grade.feedback

        # All attempts exhausted without passing — return best failed prediction
        return best  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def _grade(self, *, rubric: str, evidence: list[str]) -> Any:
        if self.judge_lm is None:
            return self.grade(rubric=rubric, evidence=evidence)
        with dspy.context(lm=self.judge_lm):
            return self.grade(rubric=rubric, evidence=evidence)

    @staticmethod
    def _coerce_grade(raw: Any) -> GradeResult:
        if isinstance(raw, GradeResult):
            return raw
        if isinstance(raw, dict):
            payload = raw
        else:
            payload = {
                attr: getattr(raw, attr)
                for attr in ("passed", "feedback", "missing", "score")
                if hasattr(raw, attr)
            }
        return GradeResult.model_validate(payload)

    def _passed(self, grade: GradeResult) -> bool:
        if self.pass_threshold is not None:
            return (
                grade.passed
                and grade.score is not None
                and grade.score >= self.pass_threshold
            )
        return grade.passed

    @staticmethod
    def _choose_better(
        best: dspy.Prediction | None,
        current: dspy.Prediction,
    ) -> dspy.Prediction:
        if best is None:
            return current
        best_grade: GradeResult = best.grade
        cur_grade: GradeResult = current.grade
        best_score = best_grade.score if best_grade.score is not None else (1.0 if best_grade.passed else 0.0)
        cur_score = cur_grade.score if cur_grade.score is not None else (1.0 if cur_grade.passed else 0.0)
        return current if cur_score >= best_score else best

    def _distill_and_remember(
        self,
        *,
        goal: str,
        rubric: str,
        answer: str,
        evidence: list[str],
        recalled_rules: list[str],
    ) -> list[LearnedRule]:
        raw = self.distill(
            goal=goal,
            rubric=rubric,
            answer=answer,
            evidence=evidence,
            recalled_rules=recalled_rules,
        )
        # Validate every rule BEFORE persisting any, so a malformed rule cannot
        # leave memory in a partially-written state.
        learned_rules = [
            rule if isinstance(rule, LearnedRule) else LearnedRule.model_validate(rule)
            for rule in list(raw.learned_rules or [])
        ]
        for lr in learned_rules:
            self.memory.remember(rule=lr.rule, evidence=lr.evidence)
        return learned_rules
