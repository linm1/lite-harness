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
