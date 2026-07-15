"""W5 preflight-gate tests.

The guard must REFUSE to call itself "protected" unless the side channels that
route around the proxy are shut off (meta-plan §2.4):

  - nonessential traffic / feedback disabled: CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
  - telemetry not force-enabled: CLAUDE_CODE_ENABLE_TELEMETRY must NOT be "1"
  - ANTHROPIC_BASE_URL points at the loopback proxy
  - no managed-settings file overriding the base URL

`check()` is a PURE function of an injected env dict + an injected list of
managed-settings paths (no real network, no real /etc reads in tests).
"""

from __future__ import annotations

from pii_guard.config import Config
from pii_guard.preflight import PreflightResult, check


def _good_env(cfg: Config) -> dict[str, str]:
    return {
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        # telemetry left unset == disabled (default)
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{cfg.port}",
    }


def test_all_locked_passes():
    cfg = Config()
    res = check(env=_good_env(cfg), config=cfg, managed_settings_paths=[])
    assert isinstance(res, PreflightResult)
    assert res.ok is True
    assert res.reasons == []


def test_missing_nonessential_flag_fails():
    cfg = Config()
    env = _good_env(cfg)
    del env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"]
    res = check(env=env, config=cfg, managed_settings_paths=[])
    assert res.ok is False
    assert any("nonessential" in r.lower() for r in res.reasons)


def test_nonessential_flag_wrong_value_fails():
    cfg = Config()
    env = _good_env(cfg)
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "0"
    res = check(env=env, config=cfg, managed_settings_paths=[])
    assert res.ok is False
    assert any("nonessential" in r.lower() for r in res.reasons)


def test_telemetry_force_enabled_fails():
    cfg = Config()
    env = _good_env(cfg)
    env["CLAUDE_CODE_ENABLE_TELEMETRY"] = "1"
    res = check(env=env, config=cfg, managed_settings_paths=[])
    assert res.ok is False
    assert any("telemetry" in r.lower() for r in res.reasons)


def test_telemetry_explicitly_disabled_passes():
    cfg = Config()
    env = _good_env(cfg)
    env["CLAUDE_CODE_ENABLE_TELEMETRY"] = "0"
    res = check(env=env, config=cfg, managed_settings_paths=[])
    assert res.ok is True


def test_base_url_not_proxy_fails():
    cfg = Config()
    env = _good_env(cfg)
    env["ANTHROPIC_BASE_URL"] = "https://api.anthropic.com"
    res = check(env=env, config=cfg, managed_settings_paths=[])
    assert res.ok is False
    assert any("base_url" in r.lower() or "base url" in r.lower() for r in res.reasons)


def test_base_url_unset_fails():
    cfg = Config()
    env = _good_env(cfg)
    del env["ANTHROPIC_BASE_URL"]
    res = check(env=env, config=cfg, managed_settings_paths=[])
    assert res.ok is False


def test_base_url_wrong_port_fails():
    cfg = Config(port=8787)
    env = _good_env(cfg)
    env["ANTHROPIC_BASE_URL"] = "http://127.0.0.1:9999"
    res = check(env=env, config=cfg, managed_settings_paths=[])
    assert res.ok is False


def test_base_url_localhost_alias_ok():
    """localhost and 127.0.0.1 both count as the loopback proxy."""
    cfg = Config(port=8787)
    env = _good_env(cfg)
    env["ANTHROPIC_BASE_URL"] = "http://localhost:8787"
    res = check(env=env, config=cfg, managed_settings_paths=[])
    assert res.ok is True


def test_managed_settings_override_fails(tmp_path):
    """A present managed-settings file that pins a non-proxy base URL fails."""
    import json

    managed = tmp_path / "managed-settings.json"
    managed.write_text(
        json.dumps({"env": {"ANTHROPIC_BASE_URL": "https://api.anthropic.com"}})
    )
    cfg = Config()
    res = check(
        env=_good_env(cfg), config=cfg, managed_settings_paths=[str(managed)]
    )
    assert res.ok is False
    assert any("managed" in r.lower() for r in res.reasons)


def test_managed_settings_pointing_at_proxy_ok(tmp_path):
    """A managed-settings file that also points at the proxy is fine."""
    import json

    cfg = Config(port=8787)
    managed = tmp_path / "managed-settings.json"
    managed.write_text(
        json.dumps({"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787"}})
    )
    res = check(
        env=_good_env(cfg), config=cfg, managed_settings_paths=[str(managed)]
    )
    assert res.ok is True


def test_missing_managed_settings_path_is_ignored(tmp_path):
    """A nonexistent managed-settings path is not an error (no override present)."""
    cfg = Config()
    res = check(
        env=_good_env(cfg),
        config=cfg,
        managed_settings_paths=[str(tmp_path / "nope.json")],
    )
    assert res.ok is True


def test_multiple_failures_all_reported():
    cfg = Config()
    env = {}  # nothing locked
    res = check(env=env, config=cfg, managed_settings_paths=[])
    assert res.ok is False
    assert len(res.reasons) >= 2  # nonessential + base url at minimum
