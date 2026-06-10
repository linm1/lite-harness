import pytest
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


from self_improving_agent.agent import SelfImprovingAgent


def test_agent_stores_configuration(fake_memory, fake_lab):
    agent = SelfImprovingAgent(memory=fake_memory, lab=fake_lab, judge_lm="judge", max_steps=3)
    assert agent.memory is fake_memory
    assert agent.lab is fake_lab
    assert agent.judge_lm == "judge"
    assert agent.max_steps == 3


# ---------------------------------------------------------------------------
# Scripted predictor test doubles
# ---------------------------------------------------------------------------

import dspy


class ScriptedGenerate:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return dspy.Prediction(answer="answer v1", experiments=["plan A", "plan B"], learned_rules=[])


class PassingGrade:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return dspy.Prediction(passed=True, feedback="ok", missing=[], score=1.0)


class EmptyDistill:
    def __call__(self, **kwargs):
        return dspy.Prediction(learned_rules=[])


class SequentialGrade:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return dspy.Prediction(**self.outcomes.pop(0))


# ---------------------------------------------------------------------------
# Scenario 1+2: recall-first + experiments-as-evidence
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Scenario 3: independent judge context
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Scenario 4: retry with feedback, stop on pass
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Scenario 6: max_steps bounds failed attempts
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Scenario 5: persist distilled rules only after pass
# ---------------------------------------------------------------------------

from self_improving_agent.models import LearnedRule


class RuleDistill:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return dspy.Prediction(
            learned_rules=[
                LearnedRule(
                    rule="Use evidence-backed retries",
                    evidence="grade passed after experiment",
                )
            ]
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


# ---------------------------------------------------------------------------
# Decision #5 locking test: evidence-scope split
# ---------------------------------------------------------------------------

def test_generator_sees_history_but_judge_sees_only_current_attempt(fake_memory, fake_lab):
    generate = ScriptedGenerate()
    grade = SequentialGrade([
        {"passed": False, "feedback": "need more", "missing": [], "score": 0.2},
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
    agent(goal="g", rubric="r")
    # attempt 1 generator sees empty history; attempt 2 generator sees attempt-1 evidence accumulated
    assert generate.calls[0]["evidence"] == []
    assert len(generate.calls[1]["evidence"]) > 0
    assert any("answer v1" in str(x) or "logs:" in str(x) for x in generate.calls[1]["evidence"])
    # judge sees ONLY the current attempt each time -> equal length both calls (no growing concatenation)
    assert len(grade.calls[0]["evidence"]) == len(grade.calls[1]["evidence"])
    # Judge must see ONLY the current attempt, never accumulated history:
    # the two judge calls must receive evidence of identical content shape (same answer + 2 experiment plans),
    # NOT a growing concatenation. Assert the second judge call did not grow.
    assert len(grade.calls[1]["evidence"]) == 3  # answer + plan A logs + plan B logs, current attempt only
    assert grade.calls[1]["evidence"][0] == "answer v1"  # not prefixed by attempt-1 material


# ---------------------------------------------------------------------------
# pass_threshold strict mode: missing score must NOT count as passing
# ---------------------------------------------------------------------------

def test_pass_threshold_requires_a_score(fake_memory, fake_lab):
    # threshold set, but judge returns passed=True with NO score -> must NOT pass
    grade = SequentialGrade([
        {"passed": True, "feedback": "no score given", "missing": [], "score": None},
        {"passed": True, "feedback": "ok", "missing": [], "score": 0.9},
    ])
    agent = SelfImprovingAgent(memory=fake_memory, lab=fake_lab, judge_lm=None,
                               max_steps=2, pass_threshold=0.8,
                               generate=ScriptedGenerate(), grade=grade, distill=EmptyDistill())
    result = agent(goal="g", rubric="r")
    # first attempt (score None) rejected by threshold; second attempt (0.9>=0.8) passes
    assert result.attempts == 2
    assert result.grade.passed is True
    assert result.grade.score == 0.9


# ---------------------------------------------------------------------------
# Smoke test: default DSPy predictors are wired and callable (no LLM calls)
# ---------------------------------------------------------------------------

def test_public_constructor_can_be_used_with_real_dspy_predictors(fake_memory, fake_lab):
    agent = SelfImprovingAgent(memory=fake_memory, lab=fake_lab, judge_lm=None, max_steps=1)
    assert agent.max_steps == 1
    assert callable(agent.generate)
    assert callable(agent.grade)
    assert callable(agent.distill)


# ---------------------------------------------------------------------------
# Regression: config=None must not crash _forward_preprocess (real dspy path)
# ---------------------------------------------------------------------------

import json as _json


class _FakeMsg:
    """Minimal message object matching OpenAI chat completion message shape."""
    def __init__(self, content: str) -> None:
        self.content = content
        self.tool_calls = None
        self.reasoning_content = None


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = _FakeMsg(content)
        self.finish_reason = "stop"
        self.logprobs = None


class _FakeResponse:
    """Minimal OpenAI chat-completion-style response that dspy.BaseLM._process_completion accepts."""
    def __init__(self, content: str) -> None:
        self.choices = [_FakeChoice(content)]
        self.model = "fake"
        self.usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        self._hidden_params = {}


# A single JSON blob that satisfies all three signatures' output fields:
# GenerateAnswer  -> answer, experiments, learned_rules
# GradeEvidence   -> passed, feedback, missing, score
# DistillRules    -> learned_rules
# JSONAdapter filters to only the fields in the active signature, so extra fields are harmless.
_ALL_FIELDS_CONTENT = _json.dumps({
    "answer": "test answer",
    "experiments": [],
    "learned_rules": [],
    "passed": True,
    "feedback": "ok",
    "missing": [],
    "score": 1.0,
    "reasoning": "canned",  # ChainOfThought may inject this field
})


class _FakeBaseLM(dspy.BaseLM):
    """Returns canned JSON so dspy adapters can parse it without a network call.
    Exercises the REAL dspy.Predict._forward_preprocess path.
    """
    def __init__(self) -> None:
        super().__init__(model="fake", cache=False)
        self.calls: list[dict] = []

    def forward(self, prompt=None, messages=None, **kwargs):
        self.calls.append(dict(kwargs))
        return _FakeResponse(_ALL_FIELDS_CONTENT)


def test_forward_runs_through_real_dspy_predictors_without_config_none_crash(
    fake_memory, fake_lab
):
    """Regression: passing config=None to dspy.Predict raised TypeError on attempt 0.

    This test exercises the REAL dspy.Predict._forward_preprocess path (via a
    FakeBaseLM, not a **kwargs double) so the bug would have been caught.
    """
    lm = _FakeBaseLM()
    # Use ChainOfThought + JSONAdapter so _forward_preprocess is invoked for real.
    dspy.configure(lm=lm, adapter=dspy.JSONAdapter())
    agent = SelfImprovingAgent(
        memory=fake_memory,
        lab=fake_lab,
        judge_lm=None,
        max_steps=1,
        # Do NOT inject scripted doubles — let the agent use default dspy predictors.
    )
    # Must NOT raise: TypeError: 'NoneType' object is not a mapping
    result = agent(goal="g", rubric="r")
    assert result is not None
