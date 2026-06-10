def test_package_imports():
    import self_improving_agent
    assert self_improving_agent is not None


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


from self_improving_agent.signatures import DistillRules, GenerateAnswer, GradeEvidence


def test_signatures_expose_expected_fields():
    assert set(GenerateAnswer.input_fields) == {"goal", "rubric", "recalled_rules", "evidence", "feedback"}
    assert set(GenerateAnswer.output_fields) == {"answer", "experiments", "learned_rules"}
    assert set(GradeEvidence.input_fields) == {"rubric", "evidence"}
    assert set(GradeEvidence.output_fields) == {"passed", "feedback", "missing", "score"}
    assert set(DistillRules.input_fields) == {"goal", "rubric", "answer", "evidence", "recalled_rules"}
    assert set(DistillRules.output_fields) == {"learned_rules"}
