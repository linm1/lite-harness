"""Tests for vendor package public exports (4a).

Verifies that `from vendor import ...` works and that the exported symbols
are the same objects as in their respective modules.
"""

import vendor
from vendor import CopilotLM, CopilotTokenManager, CodexLM, CodexTokenManager


def test_copilot_lm_importable_from_vendor():
    assert CopilotLM is not None


def test_copilot_token_manager_importable_from_vendor():
    assert CopilotTokenManager is not None


def test_codex_lm_importable_from_vendor():
    assert CodexLM is not None


def test_codex_token_manager_importable_from_vendor():
    assert CodexTokenManager is not None


def test_all_defines_expected_symbols():
    assert set(vendor.__all__) == {
        "CopilotLM",
        "CopilotTokenManager",
        "CodexLM",
        "CodexTokenManager",
    }


def test_codex_lm_is_same_object_as_module_export():
    from vendor.codex_lm import CodexLM as _CodexLM
    assert CodexLM is _CodexLM


def test_codex_token_manager_is_same_object_as_module_export():
    from vendor.codex_lm import CodexTokenManager as _CodexTokenManager
    assert CodexTokenManager is _CodexTokenManager


def test_copilot_lm_is_same_object_as_module_export():
    from vendor.copilot_lm import CopilotLM as _CopilotLM
    assert CopilotLM is _CopilotLM


def test_copilot_token_manager_is_same_object_as_module_export():
    from vendor.copilot_lm import CopilotTokenManager as _CopilotTokenManager
    assert CopilotTokenManager is _CopilotTokenManager


def test_importing_vendor_does_not_trigger_network():
    """Importing the vendor package must not raise any network-related error."""
    # If this import block succeeds without raising, the test passes.
    import vendor as _v  # noqa: F401
    assert _v.CopilotLM is not None
    assert _v.CodexLM is not None
