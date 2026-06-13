"""Pure-offline tests for CopilotTokenManager enterprise OAuth support.

All tests construct managers with config_dir=tmp_path so nothing touches
real ~/.config or the network.  No auth flow is triggered.
"""
import pytest

from vendor.copilot_lm import CopilotTokenManager


# ---------------------------------------------------------------------------
# _normalize_domain
# ---------------------------------------------------------------------------


def test_normalize_domain_bare_host():
    assert CopilotTokenManager._normalize_domain("Parexel.GHE.com") == "parexel.ghe.com"


def test_normalize_domain_full_url():
    assert CopilotTokenManager._normalize_domain("https://parexel.ghe.com/foo") == "parexel.ghe.com"


def test_normalize_domain_trailing_slash():
    assert CopilotTokenManager._normalize_domain("parexel.ghe.com/") == "parexel.ghe.com"


def test_normalize_domain_port_stripped():
    assert CopilotTokenManager._normalize_domain("host:443") == "host"


def test_normalize_domain_empty():
    assert CopilotTokenManager._normalize_domain("") == ""


# ---------------------------------------------------------------------------
# Endpoint construction — github.com (default)
# ---------------------------------------------------------------------------


def test_github_com_device_code_url(tmp_path, monkeypatch):
    monkeypatch.delenv("COPILOT_ENTERPRISE_DOMAIN", raising=False)
    mgr = CopilotTokenManager(config_dir=str(tmp_path))
    assert mgr.device_code_url == "https://github.com/login/device/code"


def test_github_com_copilot_token_url(tmp_path, monkeypatch):
    monkeypatch.delenv("COPILOT_ENTERPRISE_DOMAIN", raising=False)
    mgr = CopilotTokenManager(config_dir=str(tmp_path))
    assert mgr.copilot_token_url == "https://api.github.com/copilot_internal/v2/token"


def test_github_com_device_auth_url(tmp_path, monkeypatch):
    monkeypatch.delenv("COPILOT_ENTERPRISE_DOMAIN", raising=False)
    mgr = CopilotTokenManager(config_dir=str(tmp_path))
    assert mgr.device_auth_url == "https://github.com/login/oauth/access_token"


# ---------------------------------------------------------------------------
# Endpoint construction — enterprise domain
# ---------------------------------------------------------------------------


def test_enterprise_copilot_token_url(tmp_path):
    mgr = CopilotTokenManager(config_dir=str(tmp_path), enterprise_domain="parexel.ghe.com")
    assert mgr.copilot_token_url == "https://api.parexel.ghe.com/copilot_internal/v2/token"


def test_enterprise_device_code_url(tmp_path):
    mgr = CopilotTokenManager(config_dir=str(tmp_path), enterprise_domain="parexel.ghe.com")
    assert mgr.device_code_url == "https://parexel.ghe.com/login/device/code"


def test_enterprise_device_auth_url(tmp_path):
    mgr = CopilotTokenManager(config_dir=str(tmp_path), enterprise_domain="parexel.ghe.com")
    assert mgr.device_auth_url == "https://parexel.ghe.com/login/oauth/access_token"


# ---------------------------------------------------------------------------
# _parse_proxy_ep
# ---------------------------------------------------------------------------


def test_parse_proxy_ep_present():
    token = "tid=abc;proxy-ep=proxy.parexel.ghe.com;exp=123"
    assert CopilotTokenManager._parse_proxy_ep(token) == "proxy.parexel.ghe.com"


def test_parse_proxy_ep_absent():
    token = "tid=abc;exp=123"
    assert CopilotTokenManager._parse_proxy_ep(token) is None


def test_parse_proxy_ep_empty_token():
    assert CopilotTokenManager._parse_proxy_ep("") is None


# ---------------------------------------------------------------------------
# _is_trusted_api_host
# ---------------------------------------------------------------------------


def test_trusted_githubcopilot_com(tmp_path, monkeypatch):
    monkeypatch.delenv("COPILOT_ENTERPRISE_DOMAIN", raising=False)
    mgr = CopilotTokenManager(config_dir=str(tmp_path))
    assert mgr._is_trusted_api_host("api.githubcopilot.com") is True


def test_trusted_enterprise_subdomain(tmp_path):
    mgr = CopilotTokenManager(config_dir=str(tmp_path), enterprise_domain="parexel.ghe.com")
    assert mgr._is_trusted_api_host("api.githubcopilot.com") is True
    assert mgr._is_trusted_api_host("api.parexel.ghe.com") is True


def test_untrusted_evil_com(tmp_path):
    mgr = CopilotTokenManager(config_dir=str(tmp_path), enterprise_domain="parexel.ghe.com")
    assert mgr._is_trusted_api_host("evil.com") is False


def test_untrusted_empty_host(tmp_path):
    mgr = CopilotTokenManager(config_dir=str(tmp_path), enterprise_domain="parexel.ghe.com")
    assert mgr._is_trusted_api_host("") is False


def test_enterprise_domain_not_trusted_on_github_com(tmp_path, monkeypatch):
    """Enterprise domain must not be treated as trusted when domain is github.com."""
    monkeypatch.delenv("COPILOT_ENTERPRISE_DOMAIN", raising=False)
    mgr = CopilotTokenManager(config_dir=str(tmp_path))
    # The enterprise branch (domain != "github.com") must not apply here.
    assert mgr._is_trusted_api_host("api.parexel.ghe.com") is False


# ---------------------------------------------------------------------------
# get_api_base — github.com short-circuits before any token fetch
# ---------------------------------------------------------------------------


def test_get_api_base_github_com_no_token_fetch(tmp_path, monkeypatch):
    """github.com get_api_base must return the public URL without calling get_token."""
    monkeypatch.delenv("COPILOT_ENTERPRISE_DOMAIN", raising=False)
    mgr = CopilotTokenManager(config_dir=str(tmp_path))

    def _should_not_be_called(*args, **kwargs):
        raise AssertionError("get_token must NOT be called for github.com get_api_base()")

    mgr.get_token = _should_not_be_called  # type: ignore[assignment]

    result = mgr.get_api_base()
    assert result == "https://api.githubcopilot.com"


# ---------------------------------------------------------------------------
# get_api_base — enterprise with trusted proxy-ep
# ---------------------------------------------------------------------------


def test_get_api_base_enterprise_trusted_proxy(tmp_path):
    mgr = CopilotTokenManager(config_dir=str(tmp_path), enterprise_domain="parexel.ghe.com")

    # Monkeypatch get_token to a no-op so no network call is made.
    mgr.get_token = lambda **kwargs: "dummy"  # type: ignore[assignment]
    mgr._session_token = "tid=x;proxy-ep=proxy.parexel.ghe.com;exp=1"

    result = mgr.get_api_base()
    assert result == "https://api.parexel.ghe.com"


# ---------------------------------------------------------------------------
# get_api_base — enterprise with untrusted proxy-ep falls back
# ---------------------------------------------------------------------------


def test_get_api_base_enterprise_untrusted_proxy(tmp_path):
    mgr = CopilotTokenManager(config_dir=str(tmp_path), enterprise_domain="parexel.ghe.com")

    mgr.get_token = lambda **kwargs: "dummy"  # type: ignore[assignment]
    mgr._session_token = "proxy-ep=proxy.evil.com"

    result = mgr.get_api_base()
    assert result == "https://copilot-api.parexel.ghe.com"


# ---------------------------------------------------------------------------
# Per-domain cache isolation
# ---------------------------------------------------------------------------


def test_per_domain_cache_isolation(tmp_path, monkeypatch):
    """Two managers with different enterprise domains must have different token_file paths."""
    monkeypatch.delenv("COPILOT_ENTERPRISE_DOMAIN", raising=False)

    mgr_github = CopilotTokenManager(config_dir=str(tmp_path))
    mgr_enterprise = CopilotTokenManager(
        config_dir=str(tmp_path), enterprise_domain="parexel.ghe.com"
    )

    assert mgr_github.token_file != mgr_enterprise.token_file, (
        f"Expected different token files but both are {mgr_github.token_file}"
    )


def test_per_domain_cache_filenames_contain_domain(tmp_path, monkeypatch):
    """The token filename must encode the domain so it is human-readable."""
    monkeypatch.delenv("COPILOT_ENTERPRISE_DOMAIN", raising=False)

    mgr = CopilotTokenManager(config_dir=str(tmp_path), enterprise_domain="parexel.ghe.com")
    assert "parexel.ghe.com" in mgr.token_file.name


def test_github_com_token_file_contains_domain(tmp_path, monkeypatch):
    monkeypatch.delenv("COPILOT_ENTERPRISE_DOMAIN", raising=False)
    mgr = CopilotTokenManager(config_dir=str(tmp_path))
    assert "github.com" in mgr.token_file.name
