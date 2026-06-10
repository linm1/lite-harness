# DSPy Self-Improving Agent Implementation Plan

> **For Hermes:** Use a fresh implementation agent per task. Follow strict TDD: write the failing BDD-style test first, verify RED, implement the smallest GREEN code, then refactor.

**Goal:** Build a DSPy/Python equivalent of the attached AxJS self-improving agent: recall verified rules, run sandbox experiments, independently grade against a rubric, self-correct within a bounded loop, and persist only reusable learned rules.

**Architecture:** Implement a deterministic top-level `dspy.Module` controller instead of a single unconstrained ReAct agent. DSPy predictors handle generation/grading/distillation, while Python control flow enforces recall-first, experiment execution, independent judge grading, bounded retries, and memory persistence.

**Tech Stack:** Python 3.10+, DSPy (`dspy`), Pydantic v2, pytest. Optional production adapter: `dspy.JSONAdapter()` for structured outputs.

---

## 0. Validation Notes From Research

### Source basis

Context7 tooling was requested but was not exposed in the Hermes/subagent toolset. Research was performed against the official public repositories/docs instead:

- Ax repo/package: `https://github.com/ax-llm/ax`, npm package observed by subagent as `@ax-llm/ax@22.0.3`.
- DSPy repo: `https://github.com/stanfordnlp/dspy`, subagent clone at commit `e6cda7614818a0999afe6cc633fc0cab168b99ef`, package version in repo `3.3.0b1`.

### Attached AxJS script semantics validated

The screenshot uses this shape:

```ts
import { AxJSRuntime, agent, ax, f, fn } from "@ax-llm/ax";

const verifier = ax(
  `rubric:string, evidence:string[] ->
   passed:boolean, feedback:string, missing:string[]`
);

const grade = fn("grade")
  .namespace("verifier")
  .description("Independent rubric grader, not self-critique")
  .arg("rubric", f.string())
  .arg("evidence", f.string("Observed experiment results").array())
  .returns(f.json("Verifier result"))
  .handler((x) => verifier.forward(judgeLLM, x))
  .build();
```

Validated Ax concepts:

- `ax(signature)` creates a typed generator with `.forward(ai, values, options?)`.
- `fn(...).namespace(...).arg(...).returns(...).handler(...).build()` is the current fluent tool/function builder style.
- `agent(signature, { runtime, functions, contextPolicy, maxSteps })` is consistent with current Ax agent/RLM examples.
- `AxJSRuntime` is a JavaScript execution runtime used by Ax agents.
- `contextPolicy: { preset: "adaptive", budget: "balanced" }` is valid shape, but it controls context handling, not learning.
- `maxSteps: 40` is accepted, but Ax also has `maxTurns`; exact step-vs-turn semantics should be checked if porting back to Ax.

Issues/ambiguities that the DSPy design must correct:

1. `judgeLLM`, `runInSandbox`, `recall`, and `remember` are external dependencies, not shown in the snippet.
2. The long quoted instruction after the Ax output fields is likely a field description, not guaranteed agent-wide control flow.
3. `.returns(f.json(...))` is loose; DSPy should use typed Pydantic models for verifier and experiment results.
4. The Ax script relies on LLM policy to retry after failed grading. The DSPy version should enforce the retry loop in Python.
5. Memory tools are custom; successful learning depends on the external `remember(...)` implementation.

### DSPy research conclusions

Use these APIs:

- `dspy.Signature`, `dspy.InputField`, `dspy.OutputField` for typed inputs/outputs.
- `dspy.Module.forward(...)` for deterministic orchestration.
- `dspy.Predict` or `dspy.ChainOfThought` for answer generation, grading, and rule distillation.
- `dspy.Prediction(...)` for return values.
- `dspy.LM(...)`, `dspy.configure(lm=...)`, and `with dspy.context(lm=judge_lm): ...` for independent judge calls.
- `dspy.JSONAdapter()` for structured production output when supported.
- Avoid new code based on old `dspy.Assert`/`dspy.Suggest`; current docs/source prefer `dspy.Refine` / `dspy.BestOfN` if using built-in retry helpers. For this feature, explicit Python control flow is clearer.

---

## 1. Target File Layout

If the target repo already has a package layout, adapt the package prefix but keep the same module boundaries.

```text
src/self_improving_agent/
  __init__.py
  models.py
  interfaces.py
  signatures.py
  agent.py

tests/
  test_self_improving_agent_bdd.py
  test_signatures.py
```

Optional examples/docs after the core is green:

```text
examples/self_improving_agent_demo.py
README.md or docs/self_improving_agent.md
```

---

## 2. BDD Acceptance Criteria

### Feature: DSPy self-improving agent

The agent solves a goal against a rubric by consulting verified memory, running experiments, grading independently, retrying with feedback, and saving only distilled reusable rules.

#### Background

Given a configured primary DSPy LM  
And a distinct judge LM is available for verification  
And memory exposes `recall(topic: str) -> list[str]` and `remember(rule: str, evidence: str) -> str`  
And lab exposes `run_experiment(plan: str) -> ExperimentResult`  
And `max_steps` bounds the retry loop

#### Scenario 1: Memory recall happens before generation

Given memory contains verified rules for the goal  
When the agent is invoked with a goal and rubric  
Then `memory.recall(topic=goal)` is called exactly once before the first generation attempt  
And recalled rules are passed into answer generation

#### Scenario 2: Experiment plans are executed and become evidence

Given generation returns two experiment plans  
When the agent runs  
Then `lab.run_experiment(plan)` is called once for each plan in order  
And each experiment result is included in the evidence sent to the verifier

#### Scenario 3: Grading uses an independent judge

Given primary LM and judge LM are distinct  
When grading occurs  
Then the grade predictor runs inside `dspy.context(lm=judge_lm)`  
And the grade receives the rubric plus answer/experiment evidence

#### Scenario 4: Failed grading triggers bounded self-correction

Given the first grade fails with feedback  
And the second grade passes  
When `max_steps` is at least 2  
Then the agent performs exactly two attempts  
And the second generation receives the first grade feedback  
And the loop stops immediately after the pass

#### Scenario 5: Learned rules are persisted only after verification passes

Given grading passes  
And distillation returns reusable rules  
When the agent completes  
Then `memory.remember(rule, evidence)` is called for each distilled rule  
And raw failure notes are not written to memory

#### Scenario 6: Exhausting max steps returns best available result without infinite loop

Given every grade fails  
When `max_steps=2`  
Then exactly two attempts occur  
And the returned prediction includes the best/final answer, experiments, learned rules, and grade metadata  
And no verified learned rules are remembered unless explicitly configured later

#### Scenario 7: Structured outputs are typed

Given predictors return experiment records, grade results, and learned rules  
When outputs are parsed  
Then they conform to Pydantic models  
And malformed required fields fail fast in tests

---

## 3. Implementation Tasks

### Task 1: Add package skeleton and dependencies

**Objective:** Create the importable package and test files.

**Files:**
- Create: `src/self_improving_agent/__init__.py`
- Create: `src/self_improving_agent/models.py`
- Create: `src/self_improving_agent/interfaces.py`
- Create: `src/self_improving_agent/signatures.py`
- Create: `src/self_improving_agent/agent.py`
- Create: `tests/test_self_improving_agent_bdd.py`
- Create: `tests/test_signatures.py`
- Modify: `pyproject.toml` or equivalent dependency file

**Dependencies:**

```toml
# pyproject.toml
[project]
dependencies = [
  "dspy>=2.6",  # or pin to the repo/version used by the host project
  "pydantic>=2",
]

[project.optional-dependencies]
test = ["pytest>=8"]
```

**BDD test first:**

```python
# tests/test_signatures.py

def test_package_imports():
    import self_improving_agent

    assert self_improving_agent is not None
```

**Run RED:**

```bash
pytest tests/test_signatures.py::test_package_imports -q
```

Expected before implementation: FAIL because package does not exist.

**Implement GREEN:**

```python
# src/self_improving_agent/__init__.py
"""DSPy self-improving agent package."""
```

Do not import `SelfImprovingAgent` or models in Task 1; those files are still empty. Add public exports after Tasks 2 and 5 make them real. This keeps the first RED/GREEN cycle honest.

**Verify:**

```bash
pytest tests/test_signatures.py::test_package_imports -q
```

Expected: PASS.

---

### Task 2: Define typed domain models

**Objective:** Replace loose Ax `f.json(...)` returns with explicit Pydantic models.

**Files:**
- Modify: `src/self_improving_agent/models.py`
- Test: `tests/test_signatures.py`

**BDD test first:**

```python
# tests/test_signatures.py

import pytest
from pydantic import ValidationError

from self_improving_agent.models import ExperimentResult, GradeResult, LearnedRule


def test_grade_result_requires_passed_feedback_and_missing():
    grade = GradeResult(passed=True, feedback="meets rubric", missing=[])

    assert grade.passed is True
    assert grade.feedback == "meets rubric"
    assert grade.missing == []


def test_grade_result_rejects_missing_required_fields():
    with pytest.raises(ValidationError):
        GradeResult(passed=True)


def test_experiment_result_and_learned_rule_are_typed():
    experiment = ExperimentResult(plan="run unit test", logs="ok", score=1.0, artifact_notes=["none"])
    rule = LearnedRule(rule="Prefer small tests", evidence="unit test passed")

    assert experiment.score == 1.0
    assert rule.rule == "Prefer small tests"
```

**Run RED:**

```bash
pytest tests/test_signatures.py -q
```

Expected: FAIL because models are missing.

**Implement GREEN:**

```python
# src/self_improving_agent/models.py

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
```

**Verify:**

```bash
pytest tests/test_signatures.py -q
```

Expected: PASS.

After this task, optionally update `src/self_improving_agent/__init__.py` to export only the models that now exist:

```python
"""DSPy self-improving agent package."""

from .models import ExperimentResult, GradeResult, LearnedRule

__all__ = ["ExperimentResult", "GradeResult", "LearnedRule"]
```

---

### Task 3: Define memory and lab interfaces

**Objective:** Make external dependencies explicit instead of hidden globals like `recall`, `remember`, and `runInSandbox`.

**Files:**
- Modify: `src/self_improving_agent/interfaces.py`
- Test: `tests/test_self_improving_agent_bdd.py`

**BDD test first:**

```python
# tests/test_self_improving_agent_bdd.py

from self_improving_agent.interfaces import Lab, Memory
from self_improving_agent.models import ExperimentResult


class FakeMemory:
    def recall(self, topic: str) -> list[str]:
        return [f"rule for {topic}"]

    def remember(self, rule: str, evidence: str) -> str:
        return f"remembered:{rule}:{evidence}"


class FakeLab:
    def run_experiment(self, plan: str) -> ExperimentResult:
        return ExperimentResult(plan=plan, logs="ok", score=1.0)


def test_fake_dependencies_satisfy_protocols():
    memory: Memory = FakeMemory()
    lab: Lab = FakeLab()

    assert memory.recall("topic") == ["rule for topic"]
    assert lab.run_experiment("plan").logs == "ok"
```

**Run RED:**

```bash
pytest tests/test_self_improving_agent_bdd.py::test_fake_dependencies_satisfy_protocols -q
```

Expected: FAIL because protocols do not exist.

**Implement GREEN:**

```python
# src/self_improving_agent/interfaces.py

from __future__ import annotations

from typing import Protocol

from .models import ExperimentResult


class Memory(Protocol):
    def recall(self, topic: str) -> list[str]:
        """Return relevant verified rules for the topic."""

    def remember(self, rule: str, evidence: str) -> str:
        """Persist one reusable verified rule and return a storage identifier/status."""


class Lab(Protocol):
    def run_experiment(self, plan: str) -> ExperimentResult:
        """Run one sandbox experiment and return observed evidence."""
```

**Verify:**

```bash
pytest tests/test_self_improving_agent_bdd.py::test_fake_dependencies_satisfy_protocols -q
```

Expected: PASS.

---

### Task 4: Define DSPy signatures

**Objective:** Capture the Ax typed signatures in idiomatic DSPy.

**Files:**
- Modify: `src/self_improving_agent/signatures.py`
- Test: `tests/test_signatures.py`

**BDD test first:**

```python
# tests/test_signatures.py

from self_improving_agent.signatures import DistillRules, GenerateAnswer, GradeEvidence


def test_signatures_expose_expected_fields():
    assert set(GenerateAnswer.input_fields) == {"goal", "rubric", "recalled_rules", "evidence", "feedback"}
    assert set(GenerateAnswer.output_fields) == {"answer", "experiments", "learned_rules"}

    assert set(GradeEvidence.input_fields) == {"rubric", "evidence"}
    assert set(GradeEvidence.output_fields) == {"passed", "feedback", "missing", "score"}

    assert set(DistillRules.input_fields) == {"goal", "rubric", "answer", "evidence", "recalled_rules"}
    assert set(DistillRules.output_fields) == {"learned_rules"}
```

**Run RED:**

```bash
pytest tests/test_signatures.py::test_signatures_expose_expected_fields -q
```

Expected: FAIL because signatures do not exist.

**Implement GREEN:**

```python
# src/self_improving_agent/signatures.py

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
    score: float = dspy.OutputField(desc="Optional confidence/quality score from 0.0 to 1.0")


class DistillRules(dspy.Signature):
    """Distill reusable verified rules from a successful attempt without storing raw failure notes."""

    goal: str = dspy.InputField()
    rubric: str = dspy.InputField()
    answer: str = dspy.InputField()
    evidence: list[str] = dspy.InputField()
    recalled_rules: list[str] = dspy.InputField()

    learned_rules: list[LearnedRule] = dspy.OutputField(desc="Reusable rules supported by successful evidence")
```

**Verify:**

```bash
pytest tests/test_signatures.py::test_signatures_expose_expected_fields -q
```

Expected: PASS.

---

### Task 5: Implement `SelfImprovingAgent` constructor with dependency injection

**Objective:** Allow deterministic BDD tests with scripted predictors while production uses DSPy predictors.

**Files:**
- Modify: `src/self_improving_agent/agent.py`
- Test: `tests/test_self_improving_agent_bdd.py`

**BDD test first:**

```python
# tests/test_self_improving_agent_bdd.py

from self_improving_agent.agent import SelfImprovingAgent


def test_agent_stores_configuration(fake_memory, fake_lab):
    agent = SelfImprovingAgent(memory=fake_memory, lab=fake_lab, judge_lm="judge", max_steps=3)

    assert agent.memory is fake_memory
    assert agent.lab is fake_lab
    assert agent.judge_lm == "judge"
    assert agent.max_steps == 3
```

Add reusable fixtures at the top of `tests/test_self_improving_agent_bdd.py`:

```python
import pytest

from self_improving_agent.models import ExperimentResult


class RecordingMemory:
    def __init__(self, rules=None):
        self.rules = rules or []
        self.calls = []
        self.remembered = []

    def recall(self, topic: str) -> list[str]:
        self.calls.append(("recall", topic))
        return list(self.rules)

    def remember(self, rule: str, evidence: str) -> str:
        self.calls.append(("remember", rule, evidence))
        self.remembered.append((rule, evidence))
        return "ok"


class RecordingLab:
    def __init__(self):
        self.calls = []

    def run_experiment(self, plan: str) -> ExperimentResult:
        self.calls.append(plan)
        return ExperimentResult(plan=plan, logs=f"logs:{plan}", score=1.0, artifact_notes=[])


@pytest.fixture
def fake_memory():
    return RecordingMemory(rules=["Prefer small experiments"])


@pytest.fixture
def fake_lab():
    return RecordingLab()
```

**Run RED:**

```bash
pytest tests/test_self_improving_agent_bdd.py::test_agent_stores_configuration -q
```

Expected: FAIL because class does not exist or constructor differs.

**Implement GREEN:**

```python
# src/self_improving_agent/agent.py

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
```

**Verify:**

```bash
pytest tests/test_self_improving_agent_bdd.py::test_agent_stores_configuration -q
```

Expected: PASS.

After this task, update `src/self_improving_agent/__init__.py` to expose the final public API:

```python
"""DSPy self-improving agent package."""

from .agent import SelfImprovingAgent
from .models import ExperimentResult, GradeResult, LearnedRule

__all__ = [
    "SelfImprovingAgent",
    "ExperimentResult",
    "GradeResult",
    "LearnedRule",
]
```

---

### Task 6: Enforce recall-first and experiment execution

**Objective:** Implement the first half of the control flow: recall, generate, run experiments, collect evidence.

**Files:**
- Modify: `src/self_improving_agent/agent.py`
- Test: `tests/test_self_improving_agent_bdd.py`

**BDD test first:**

```python
# tests/test_self_improving_agent_bdd.py

import dspy

from self_improving_agent.agent import SelfImprovingAgent
from self_improving_agent.models import GradeResult


class ScriptedGenerate:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return dspy.Prediction(
            answer="answer v1",
            experiments=["plan A", "plan B"],
            learned_rules=[],
        )


class PassingGrade:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return dspy.Prediction(passed=True, feedback="ok", missing=[], score=1.0)


class EmptyDistill:
    def __call__(self, **kwargs):
        return dspy.Prediction(learned_rules=[])


def test_recall_happens_before_generation_and_experiments_become_evidence(fake_memory, fake_lab):
    generate = ScriptedGenerate()
    grade = PassingGrade()

    agent = SelfImprovingAgent(
        memory=fake_memory,
        lab=fake_lab,
        judge_lm=None,
        generate=generate,
        grade=grade,
        distill=EmptyDistill(),
    )

    result = agent(goal="improve tests", rubric="must pass")

    assert fake_memory.calls[0] == ("recall", "improve tests")
    assert generate.calls[0]["recalled_rules"] == ["Prefer small experiments"]
    assert fake_lab.calls == ["plan A", "plan B"]
    assert "answer v1" in grade.calls[0]["evidence"]
    assert any("logs:plan A" in item for item in grade.calls[0]["evidence"])
    assert result.answer == "answer v1"
```

**Run RED:**

```bash
pytest tests/test_self_improving_agent_bdd.py::test_recall_happens_before_generation_and_experiments_become_evidence -q
```

Expected: FAIL because `forward` is missing.

**Implement GREEN:**

Add to `SelfImprovingAgent`:

```python
    def forward(self, goal: str, rubric: str) -> dspy.Prediction:
        recalled_rules = self.memory.recall(topic=goal)
        feedback = ""
        prior_evidence: list[str] = []
        best: dspy.Prediction | None = None

        for attempt in range(self.max_steps):
            prediction = self.generate(
                goal=goal,
                rubric=rubric,
                recalled_rules=recalled_rules,
                evidence=prior_evidence,
                feedback=feedback,
                config={"rollout_id": attempt} if attempt else None,
            )

            experiment_results = [self.lab.run_experiment(plan) for plan in prediction.experiments]
            evidence = [prediction.answer, *[result.model_dump_json() for result in experiment_results]]
            prior_evidence.extend(evidence)

            grade_prediction = self._grade(rubric=rubric, evidence=evidence)
            grade = self._coerce_grade(grade_prediction)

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

        assert best is not None
        return best
```

Also add helper stubs in the same class:

```python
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
                field: getattr(raw, field)
                for field in ("passed", "feedback", "missing", "score")
                if hasattr(raw, field)
            }
        return GradeResult.model_validate(payload)

    def _passed(self, grade: GradeResult) -> bool:
        if self.pass_threshold is not None and grade.score is not None:
            return grade.passed and grade.score >= self.pass_threshold
        return grade.passed

    @staticmethod
    def _choose_better(best: dspy.Prediction | None, current: dspy.Prediction) -> dspy.Prediction:
        if best is None:
            return current
        best_score = best.grade.score if best.grade.score is not None else (1.0 if best.grade.passed else 0.0)
        current_score = current.grade.score if current.grade.score is not None else (1.0 if current.grade.passed else 0.0)
        return current if current_score >= best_score else best

    def _distill_and_remember(
        self,
        *,
        goal: str,
        rubric: str,
        answer: str,
        evidence: list[str],
        recalled_rules: list[str],
    ) -> list[LearnedRule]:
        distilled = self.distill(
            goal=goal,
            rubric=rubric,
            answer=answer,
            evidence=evidence,
            recalled_rules=recalled_rules,
        )
        learned_rules = [
            rule if isinstance(rule, LearnedRule) else LearnedRule.model_validate(rule)
            for rule in list(distilled.learned_rules or [])
        ]
        for learned_rule in learned_rules:
            self.memory.remember(rule=learned_rule.rule, evidence=learned_rule.evidence)
        return learned_rules
```

**Verify:**

```bash
pytest tests/test_self_improving_agent_bdd.py::test_recall_happens_before_generation_and_experiments_become_evidence -q
```

Expected: PASS.

---

### Task 7: Verify independent judge context

**Objective:** Prove grading is run through `dspy.context(lm=judge_lm)` rather than the primary generator context.

**Files:**
- Modify only if needed: `src/self_improving_agent/agent.py`
- Test: `tests/test_self_improving_agent_bdd.py`

**BDD test first:**

```python
# tests/test_self_improving_agent_bdd.py

from unittest.mock import patch


def test_grading_runs_inside_judge_lm_context(fake_memory, fake_lab):
    generate = ScriptedGenerate()
    grade = PassingGrade()
    judge_lm = object()

    agent = SelfImprovingAgent(
        memory=fake_memory,
        lab=fake_lab,
        judge_lm=judge_lm,
        generate=generate,
        grade=grade,
        distill=EmptyDistill(),
    )

    with patch("self_improving_agent.agent.dspy.context") as context_mock:
        context_mock.return_value.__enter__.return_value = None
        context_mock.return_value.__exit__.return_value = None

        agent(goal="goal", rubric="rubric")

    context_mock.assert_called_with(lm=judge_lm)
```

**Run RED/GREEN:**

```bash
pytest tests/test_self_improving_agent_bdd.py::test_grading_runs_inside_judge_lm_context -q
```

Expected: PASS if Task 6 helper used `with dspy.context(lm=self.judge_lm)`; otherwise implement that helper now.

---

### Task 8: Enforce retry-on-fail and max-step bounds

**Objective:** Replace Ax’s policy-level retry instruction with deterministic Python loop behavior.

**Files:**
- Modify only if needed: `src/self_improving_agent/agent.py`
- Test: `tests/test_self_improving_agent_bdd.py`

**BDD test first:**

```python
# tests/test_self_improving_agent_bdd.py

class SequentialGrade:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        return dspy.Prediction(**outcome)


def test_failed_grade_retries_with_feedback_then_stops_on_pass(fake_memory, fake_lab):
    generate = ScriptedGenerate()
    grade = SequentialGrade([
        {"passed": False, "feedback": "missing evidence", "missing": ["evidence"], "score": 0.2},
        {"passed": True, "feedback": "ok", "missing": [], "score": 1.0},
    ])

    agent = SelfImprovingAgent(
        memory=fake_memory,
        lab=fake_lab,
        judge_lm=None,
        max_steps=3,
        generate=generate,
        grade=grade,
        distill=EmptyDistill(),
    )

    result = agent(goal="goal", rubric="rubric")

    assert len(generate.calls) == 2
    assert generate.calls[1]["feedback"] == "missing evidence"
    assert result.attempts == 2
    assert result.grade.passed is True


def test_max_steps_bounds_failed_attempts(fake_memory, fake_lab):
    generate = ScriptedGenerate()
    grade = SequentialGrade([
        {"passed": False, "feedback": "bad 1", "missing": [], "score": 0.1},
        {"passed": False, "feedback": "bad 2", "missing": [], "score": 0.2},
        {"passed": True, "feedback": "should not be reached", "missing": [], "score": 1.0},
    ])

    agent = SelfImprovingAgent(
        memory=fake_memory,
        lab=fake_lab,
        judge_lm=None,
        max_steps=2,
        generate=generate,
        grade=grade,
        distill=EmptyDistill(),
    )

    result = agent(goal="goal", rubric="rubric")

    assert len(generate.calls) == 2
    assert len(grade.calls) == 2
    assert result.attempts == 2
    assert result.grade.feedback == "bad 2"
    assert result.experiments
    assert result.learned_rules == []
    assert fake_memory.remembered == []
```

**Run:**

```bash
pytest tests/test_self_improving_agent_bdd.py::test_failed_grade_retries_with_feedback_then_stops_on_pass \
       tests/test_self_improving_agent_bdd.py::test_max_steps_bounds_failed_attempts -q
```

Expected: PASS after Task 6 loop is complete.

---

### Task 9: Persist distilled rules only after passing

**Objective:** Match the attached script’s instruction: “When verified, distill reusable rules into memory instead of storing raw failure notes.”

**Files:**
- Modify only if needed: `src/self_improving_agent/agent.py`
- Test: `tests/test_self_improving_agent_bdd.py`

**BDD test first:**

```python
# tests/test_self_improving_agent_bdd.py

from self_improving_agent.models import LearnedRule


class RuleDistill:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return dspy.Prediction(
            learned_rules=[LearnedRule(rule="Use evidence-backed retries", evidence="grade passed after experiment")]
        )


def test_rules_are_remembered_only_after_pass(fake_memory, fake_lab):
    distill = RuleDistill()
    agent = SelfImprovingAgent(
        memory=fake_memory,
        lab=fake_lab,
        judge_lm=None,
        generate=ScriptedGenerate(),
        grade=PassingGrade(),
        distill=distill,
    )

    result = agent(goal="goal", rubric="rubric")

    assert fake_memory.remembered == [("Use evidence-backed retries", "grade passed after experiment")]
    assert result.learned_rules[0].rule == "Use evidence-backed retries"
    assert len(distill.calls) == 1


def test_failed_attempts_do_not_write_raw_failure_notes(fake_memory, fake_lab):
    agent = SelfImprovingAgent(
        memory=fake_memory,
        lab=fake_lab,
        judge_lm=None,
        max_steps=1,
        generate=ScriptedGenerate(),
        grade=SequentialGrade([
            {"passed": False, "feedback": "raw failure note", "missing": ["x"], "score": 0.0},
        ]),
        distill=RuleDistill(),
    )

    result = agent(goal="goal", rubric="rubric")

    assert result.grade.passed is False
    assert fake_memory.remembered == []
```

**Run:**

```bash
pytest tests/test_self_improving_agent_bdd.py::test_rules_are_remembered_only_after_pass \
       tests/test_self_improving_agent_bdd.py::test_failed_attempts_do_not_write_raw_failure_notes -q
```

Expected: PASS.

---

### Task 10: Add production usage helper/documentation

**Objective:** Give the handoff agent a clear production invocation path.

**Files:**
- Create: `examples/self_improving_agent_demo.py` or project-equivalent example path
- Optional modify: `README.md` / docs page

**BDD-style smoke test first:**

```python
# tests/test_self_improving_agent_bdd.py


def test_public_constructor_can_be_used_with_real_dspy_predictors(fake_memory, fake_lab):
    agent = SelfImprovingAgent(memory=fake_memory, lab=fake_lab, judge_lm=None, max_steps=1)

    assert agent.max_steps == 1
    assert callable(agent.generate)
    assert callable(agent.grade)
    assert callable(agent.distill)
```

**Example code:**

```python
# examples/self_improving_agent_demo.py

import dspy

from self_improving_agent import ExperimentResult, SelfImprovingAgent


class InMemoryRules:
    def __init__(self):
        self.rules: list[tuple[str, str]] = []

    def recall(self, topic: str) -> list[str]:
        return [rule for rule, _ in self.rules if topic.lower() in rule.lower()]

    def remember(self, rule: str, evidence: str) -> str:
        self.rules.append((rule, evidence))
        return "stored"


class LocalLab:
    def run_experiment(self, plan: str) -> ExperimentResult:
        # Replace with the host project's real sandbox runner.
        return ExperimentResult(plan=plan, logs="demo sandbox executed", score=1.0, artifact_notes=[])


def build_agent() -> SelfImprovingAgent:
    primary_lm = dspy.LM("openai/gpt-4o-mini", temperature=0.2, max_tokens=2000)
    judge_lm = dspy.LM("openai/gpt-4o-mini", temperature=0.0, max_tokens=1000)
    dspy.configure(lm=primary_lm, adapter=dspy.JSONAdapter())

    return SelfImprovingAgent(
        memory=InMemoryRules(),
        lab=LocalLab(),
        judge_lm=judge_lm,
        max_steps=3,
    )


if __name__ == "__main__":
    agent = build_agent()
    result = agent(
        goal="Improve the test strategy for the package",
        rubric="Answer must cite executed experiments and persist only reusable rules.",
    )
    print(result)
```

**Verify:**

```bash
pytest tests/test_self_improving_agent_bdd.py::test_public_constructor_can_be_used_with_real_dspy_predictors -q
```

Expected: PASS. Do not run the example in CI unless LLM credentials are available.

---

## 4. Final Validation Commands

Run after all tasks:

```bash
pytest tests/test_signatures.py tests/test_self_improving_agent_bdd.py -q
```

If the host project has type checking:

```bash
python -m compileall src/self_improving_agent tests
```

If using pyright/mypy/ruff in the host project, also run the existing project commands, for example:

```bash
ruff check src/self_improving_agent tests
mypy src/self_improving_agent
```

Expected final state:

- All BDD tests pass.
- No network LLM calls occur in unit tests.
- The production path can use real `dspy.LM` objects and `dspy.JSONAdapter()`.
- Memory writes happen only after a passing independent grade.
- Retry count is bounded by `max_steps`.

---

## 5. Risks and Tradeoffs

1. **DSPy version drift:** The researched repo main branch reports `3.3.0b1`; installed stable DSPy may differ. If `dspy.JSONAdapter()` or signature field introspection differs, pin DSPy or adapt tests to the installed version.
2. **Structured output reliability:** Typed Pydantic outputs are preferred, but some LMs/adapters may produce malformed output. Keep deterministic tests around parsing/coercion.
3. **Judge independence:** `with dspy.context(lm=judge_lm)` separates the verifier call, but the judge can still share the same model family. For stronger independence, configure a distinct provider/model.
4. **Sandbox safety:** `Lab.run_experiment` is intentionally an interface. The actual implementation must isolate filesystem/network/process side effects.
5. **Learning quality:** The code enforces when memory is written, not whether the learned rules are globally good. Keep `DistillRules` conservative and evidence-backed.
6. **ReAct temptation:** DSPy `ReAct` is available, but a single ReAct loop would reintroduce Ax’s ambiguity: the LM may skip recall, skip grading, or finish early. Use explicit Python control flow for this feature.

---

## 6. Handoff Summary for the Coding Agent

Build `SelfImprovingAgent` as a deterministic DSPy module with injectable dependencies and scripted predictors for tests. Start with BDD pytest scenarios, not production code. The central invariant is:

```text
recall(goal)
for attempt in range(max_steps):
    generate(goal, rubric, recalled_rules, evidence, feedback)
    run every proposed experiment
    grade with judge_lm against rubric + answer + experiment evidence
    if passed:
        distill reusable rules
        remember only those rules
        return successful prediction
    feedback = grade.feedback
return best/final failed prediction without memory writes
```

Do not implement this as only a `dspy.ReAct` agent. ReAct can be used internally later, but the top-level workflow must be explicit so the BDD scenarios are enforceable.
