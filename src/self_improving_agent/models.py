from __future__ import annotations
from pydantic import BaseModel, ConfigDict, Field


class ExperimentResult(BaseModel):
    """Observed result from one sandbox experiment."""
    plan: str
    logs: str = ""
    score: float | None = None
    artifact_notes: list[str] = Field(default_factory=list)


class GradeResult(BaseModel):
    """Independent verifier result for rubric/evidence."""
    model_config = ConfigDict(strict=True)
    passed: bool
    feedback: str
    missing: list[str]
    score: float | None = Field(default=None, ge=0.0, le=1.0)


class LearnedRule(BaseModel):
    """Reusable verified rule distilled from successful evidence."""
    rule: str
    evidence: str
