"""Tests for build_agent() provider wiring in self_improving_agent_demo.

Verifies that:
- The default (copilot) provider builds CopilotLM instances with the expected models.
- The codex provider builds CodexLM instances with the expected models.
- In both cases dspy.configure is called with the primary LM.
"""
import pytest

from examples import self_improving_agent_demo as demo


class FakeCopilotLM:
    instances: list = []

    def __init__(self, *, model: str, temperature: float):
        self.model = model
        self.temperature = temperature
        self.__class__.instances.append(self)


class FakeCodexLM:
    instances: list = []

    def __init__(self, *, model: str, temperature: float):
        self.model = model
        self.temperature = temperature
        self.__class__.instances.append(self)


@pytest.mark.parametrize(
    "provider, fake_cls_attr, expected_models",
    [
        (
            "copilot",
            ("CopilotLM", FakeCopilotLM),
            ["gpt-5-mini", "gpt-5.5"],
        ),
        (
            "codex",
            ("CodexLM", FakeCodexLM),
            ["gpt-5.3-codex-spark", "gpt-5.3-codex-spark"],
        ),
    ],
)
def test_build_agent_uses_correct_provider_models(
    monkeypatch, provider, fake_cls_attr, expected_models
):
    attr_name, fake_cls = fake_cls_attr
    fake_cls.instances = []
    configured: dict = {}

    monkeypatch.setattr(demo, attr_name, fake_cls)
    monkeypatch.setattr(demo.dspy, "configure", lambda **kwargs: configured.update(kwargs))

    agent = demo.build_agent(provider=provider)

    assert [lm.model for lm in fake_cls.instances] == expected_models
    assert configured["lm"] is fake_cls.instances[0]
    assert agent.judge_lm is fake_cls.instances[1]


def test_demo_uses_requested_copilot_models(monkeypatch):
    """Preserve the original test by name so any external reference still works."""
    FakeCopilotLM.instances = []
    configured: dict = {}

    monkeypatch.setattr(demo, "CopilotLM", FakeCopilotLM)
    monkeypatch.setattr(demo.dspy, "configure", lambda **kwargs: configured.update(kwargs))

    agent = demo.build_agent()

    assert [lm.model for lm in FakeCopilotLM.instances] == ["gpt-5-mini", "gpt-5.5"]
    assert configured["lm"] is FakeCopilotLM.instances[0]
    assert agent.judge_lm is FakeCopilotLM.instances[1]
