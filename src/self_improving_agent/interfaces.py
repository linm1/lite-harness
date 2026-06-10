from __future__ import annotations
from typing import Protocol
from .models import ExperimentResult


class Memory(Protocol):
    def recall(self, topic: str) -> list[str]:
        """Return relevant verified rules for the topic."""
        ...

    def remember(self, rule: str, evidence: str) -> str:
        """Persist one reusable verified rule and return a storage identifier/status."""
        ...


class Lab(Protocol):
    def run_experiment(self, plan: str) -> ExperimentResult:
        """Run one sandbox experiment and return observed evidence."""
        ...
