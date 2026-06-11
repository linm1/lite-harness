"""Tests for vendor package public exports (4a).

Verifies that `from vendor import ...` works and that the exported symbols
are the same objects as in their respective modules.

Note: vendor is NOT imported at module level so that merely collecting this
file does not trigger any import-time side-effects.  Each test function
imports what it needs locally, keeping collection import-safe.
"""


def test_copilot_lm_importable_from_vendor():
    from vendor import CopilotLM
    assert CopilotLM is not None


def test_copilot_token_manager_importable_from_vendor():
    from vendor import CopilotTokenManager
    assert CopilotTokenManager is not None


def test_codex_lm_importable_from_vendor():
    from vendor import CodexLM
    assert CodexLM is not None


def test_codex_token_manager_importable_from_vendor():
    from vendor import CodexTokenManager
    assert CodexTokenManager is not None


def test_all_defines_expected_symbols():
    import vendor
    assert set(vendor.__all__) == {
        "CopilotLM",
        "CopilotTokenManager",
        "CodexLM",
        "CodexTokenManager",
    }


def test_codex_lm_is_same_object_as_module_export():
    from vendor import CodexLM
    from vendor.codex_lm import CodexLM as _CodexLM
    assert CodexLM is _CodexLM


def test_codex_token_manager_is_same_object_as_module_export():
    from vendor import CodexTokenManager
    from vendor.codex_lm import CodexTokenManager as _CodexTokenManager
    assert CodexTokenManager is _CodexTokenManager


def test_copilot_lm_is_same_object_as_module_export():
    from vendor import CopilotLM
    from vendor.copilot_lm import CopilotLM as _CopilotLM
    assert CopilotLM is _CopilotLM


def test_copilot_token_manager_is_same_object_as_module_export():
    from vendor import CopilotTokenManager
    from vendor.copilot_lm import CopilotTokenManager as _CopilotTokenManager
    assert CopilotTokenManager is _CopilotTokenManager


def test_importing_vendor_does_not_trigger_network():
    """A FRESH interpreter import of vendor must not open any network socket.

    The previous implementation was vacuous: ``vendor`` is already loaded at
    collection time, so any import-time network call would have fired before
    this test ever ran.

    This version spawns a clean subprocess so that ``import vendor`` is
    genuinely the first import.  Before importing, the snippet replaces
    ``socket.create_connection`` and ``socket.getaddrinfo`` with callables
    that raise ``RuntimeError`` — any real network initiation at import time
    therefore explodes with a non-zero exit code.  (``socket.socket`` itself
    is intentionally NOT patched because the stdlib ``ssl`` module subclasses
    it at class-definition time.)  The parent asserts ``returncode == 0`` and
    ``"OK"`` in stdout, proving that a clean first import performs no network
    I/O.
    """
    import subprocess
    import sys
    import textwrap
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parent.parent)

    snippet = textwrap.dedent("""
        import socket as _socket

        _orig_create_connection = _socket.create_connection
        _orig_getaddrinfo = _socket.getaddrinfo


        def _no_network(*args, **kwargs):
            raise RuntimeError("import vendor must not make a network call")


        # Patch the call-time connection APIs (not socket.socket itself, which
        # ssl subclasses at class-definition time and must not be disrupted).
        _socket.create_connection = _no_network
        _socket.getaddrinfo = _no_network
        try:
            import vendor  # noqa: F401
        finally:
            _socket.create_connection = _orig_create_connection
            _socket.getaddrinfo = _orig_getaddrinfo

        print("OK")
    """)

    result = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"vendor import triggered a network call or crashed.\n"
        f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    )
    assert "OK" in result.stdout, (
        f"Expected 'OK' in subprocess stdout but got: {result.stdout!r}"
    )
