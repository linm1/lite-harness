"""Tests for build_agent() provider wiring in self_improving_agent_demo.

Verifies that:
- The default (copilot) provider builds CopilotLM instances with the expected models.
- The codex provider builds CodexLM instances with the expected models.
- In both cases dspy.configure is called with the primary LM.
- The NON-selected provider is never instantiated (provider isolation).
- An unknown provider raises ValueError immediately.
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
    "provider, expected_models",
    [
        (
            "copilot",
            ["gpt-5-mini", "gpt-5-mini"],
        ),
        (
            "codex",
            ["gpt-5.4", "gpt-5.4"],
        ),
    ],
)
def test_build_agent_uses_correct_provider_models(
    monkeypatch, provider, expected_models
):
    """Both LMs are patched; the non-selected provider must never be instantiated."""
    FakeCopilotLM.instances = []
    FakeCodexLM.instances = []
    configured: dict = {}

    # Isolate from an ambient CODEX_MODEL override so the default-model
    # contract is exercised deterministically.
    monkeypatch.delenv("CODEX_MODEL", raising=False)
    monkeypatch.delenv("COPILOT_ENTERPRISE_DOMAIN", raising=False)
    monkeypatch.setattr(demo, "CopilotLM", FakeCopilotLM)
    monkeypatch.setattr(demo, "CodexLM", FakeCodexLM)
    monkeypatch.setattr(demo.dspy, "configure", lambda **kwargs: configured.update(kwargs))

    agent = demo.build_agent(provider=provider)

    if provider == "copilot":
        selected_instances = FakeCopilotLM.instances
        unselected_instances = FakeCodexLM.instances
    else:
        selected_instances = FakeCodexLM.instances
        unselected_instances = FakeCopilotLM.instances

    # Selected provider: models and wiring must match the contract.
    assert [lm.model for lm in selected_instances] == expected_models
    assert configured["lm"] is selected_instances[0]
    assert agent.judge_lm is selected_instances[1]

    # Non-selected provider: must never have been instantiated (provider isolation).
    assert unselected_instances == [], (
        f"Non-selected provider was unexpectedly instantiated: {unselected_instances}"
    )


def test_demo_uses_requested_copilot_models(monkeypatch):
    """Preserve the original test by name so any external reference still works.

    Also patches both LMs for provider isolation (FIX 4).
    Model strings gpt-5-mini (primary) / gpt-5-mini (judge) intentionally match
    the tests/test_demo_models.py contract — see build_agent copilot branch.
    """
    FakeCopilotLM.instances = []
    FakeCodexLM.instances = []
    configured: dict = {}

    monkeypatch.delenv("COPILOT_ENTERPRISE_DOMAIN", raising=False)
    monkeypatch.setattr(demo, "CopilotLM", FakeCopilotLM)
    monkeypatch.setattr(demo, "CodexLM", FakeCodexLM)
    monkeypatch.setattr(demo.dspy, "configure", lambda **kwargs: configured.update(kwargs))

    agent = demo.build_agent()

    assert [lm.model for lm in FakeCopilotLM.instances] == ["gpt-5-mini", "gpt-5-mini"]
    assert configured["lm"] is FakeCopilotLM.instances[0]
    assert agent.judge_lm is FakeCopilotLM.instances[1]
    # Provider isolation: CodexLM must never have been touched.
    assert FakeCodexLM.instances == [], (
        f"CodexLM was unexpectedly instantiated: {FakeCodexLM.instances}"
    )


def test_build_agent_hybrid_uses_both_providers(monkeypatch):
    """Hybrid provider must build exactly one CopilotLM (gpt-5-mini) and one CodexLM (gpt-5.4).

    Unlike the parametrized isolation test, hybrid intentionally builds BOTH providers,
    so this is a separate test that does not assert provider isolation.
    """
    FakeCopilotLM.instances = []
    FakeCodexLM.instances = []
    configured: dict = {}

    monkeypatch.delenv("CODEX_MODEL", raising=False)
    monkeypatch.delenv("COPILOT_ENTERPRISE_DOMAIN", raising=False)
    monkeypatch.setattr(demo, "CopilotLM", FakeCopilotLM)
    monkeypatch.setattr(demo, "CodexLM", FakeCodexLM)
    monkeypatch.setattr(demo.dspy, "configure", lambda **kwargs: configured.update(kwargs))

    agent = demo.build_agent(provider="hybrid")

    assert len(FakeCopilotLM.instances) == 1, (
        f"Expected exactly one CopilotLM instance, got {FakeCopilotLM.instances}"
    )
    assert FakeCopilotLM.instances[0].model == "gpt-5-mini"

    assert len(FakeCodexLM.instances) == 1, (
        f"Expected exactly one CodexLM instance, got {FakeCodexLM.instances}"
    )
    assert FakeCodexLM.instances[0].model == "gpt-5.4"

    assert configured["lm"] is FakeCopilotLM.instances[0], (
        "dspy.configure must be called with the CopilotLM generator as primary lm"
    )
    assert agent.judge_lm is FakeCodexLM.instances[0], (
        "judge_lm must be the CodexLM instance"
    )


def test_build_agent_raises_on_unknown_provider(monkeypatch):
    """build_agent with an unrecognised provider must raise ValueError immediately.

    Neither CopilotLM nor CodexLM should be instantiated, and dspy.configure
    must not be called.
    """
    FakeCopilotLM.instances = []
    FakeCodexLM.instances = []
    configure_called: list = []

    monkeypatch.setattr(demo, "CopilotLM", FakeCopilotLM)
    monkeypatch.setattr(demo, "CodexLM", FakeCodexLM)
    monkeypatch.setattr(demo.dspy, "configure", lambda **kwargs: configure_called.append(kwargs))

    with pytest.raises(ValueError, match="Unknown provider"):
        demo.build_agent(provider="bogus")

    assert FakeCopilotLM.instances == [], "CopilotLM must not be constructed on unknown provider"
    assert FakeCodexLM.instances == [], "CodexLM must not be constructed on unknown provider"
    assert configure_called == [], "dspy.configure must not be called on unknown provider"
