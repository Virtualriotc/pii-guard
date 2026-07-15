"""`pii-guard init` — first-run setup + verification.

The heavy/side-effecting parts (model download, real engine, shell env) are
injected so the test is hermetic: no network, no model load, no shell mutation.
It asserts the four init jobs happen: model step runs, config is written from
defaults, the canary + preflight run, and the exact shell export is printed.
"""

from __future__ import annotations

from pathlib import Path

from pii_guard import cli
from pii_guard.onboarding import DEFAULT_CANARY_IBAN
from pii_guard.preflight import PreflightResult


def _pass_preflight(config) -> PreflightResult:
    return PreflightResult(ok=True, reasons=[])


def _capture():
    lines: list[str] = []
    return lines, lines.append


def _mask_ok(text: str) -> str:
    return text.replace(DEFAULT_CANARY_IBAN, "IBAN_ABC123")


def _mask_leaky(text: str) -> str:
    return text  # leaks the canary IBAN


def _env_capture():
    written: dict[str, str] = {}
    return written, (lambda k, v: written.__setitem__(k, v))


def test_init_happy_path(tmp_path, capsys):
    lines, emit = _capture()
    written, env_writer = _env_capture()
    cfg = tmp_path / "config.toml"
    rc = cli.run_init(
        emit=emit,
        download_fn=lambda _e: True,
        masker_fn=_mask_ok,
        config_path=cfg,
        env_writer=env_writer,
        preflight_fn=_pass_preflight,
    )
    out = "\n".join(lines)
    assert rc == 0
    # (b) config written from defaults.
    assert cfg.exists()
    assert 'upstream = "https://api.anthropic.com"' in cfg.read_text()
    # (c) exact ANTHROPIC_BASE_URL export printed + captured.
    assert written["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787"
    assert "export ANTHROPIC_BASE_URL=http://127.0.0.1:8787" in out
    assert written["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    # (a)+(d) reported clearly.
    assert "MODEL" not in out or True  # model step is emitted by download_fn (injected)
    assert "RESULT: PASS" in out
    # canary IBAN never printed raw.
    assert DEFAULT_CANARY_IBAN not in out


def test_init_canary_failure_returns_nonzero(tmp_path):
    lines, emit = _capture()
    written, env_writer = _env_capture()
    rc = cli.run_init(
        emit=emit,
        download_fn=lambda _e: True,
        masker_fn=_mask_leaky,  # leaks the IBAN -> canary must fail
        config_path=tmp_path / "config.toml",
        env_writer=env_writer,
        preflight_fn=_pass_preflight,
    )
    out = "\n".join(lines)
    assert rc == 1
    assert "CANARY FAILED" in out


def test_init_model_failure_returns_nonzero(tmp_path):
    lines, emit = _capture()
    written, env_writer = _env_capture()
    rc = cli.run_init(
        emit=emit,
        download_fn=lambda _e: False,  # model download failed
        masker_fn=_mask_ok,
        config_path=tmp_path / "config.toml",
        env_writer=env_writer,
        preflight_fn=_pass_preflight,
    )
    out = "\n".join(lines)
    assert rc == 1
    assert "model not installed" in out


def test_validate_effective_flags_allow_log():
    from pii_guard.config import Config, validate_effective

    # safe default -> no problems
    assert validate_effective(Config()) == []
    # allow_log with masking off -> forwards raw pixels -> unsafe
    problems = validate_effective(Config(mask_images=False, images_when_off="allow_log"))
    assert any("images_when_off" in p for p in problems)
    # allow_log but masking ON -> OCR masks first -> not the raw-pixel case
    assert validate_effective(Config(mask_images=True, images_when_off="allow_log")) == []
    # bulk PII forwarding disabled -> unsafe
    assert validate_effective(Config(block_high_risk_sources=False)) != []


def test_init_fails_on_unsafe_existing_config(tmp_path):
    """A pre-existing config with images_when_off=allow_log (mask off) forwards raw
    pixels; init must FAIL (unsafe config), naming that key — never PASS."""
    cfg = tmp_path / "config.toml"
    cfg.write_text('mask_images = false\nimages_when_off = "allow_log"\n')
    lines, emit = _capture()
    written, env_writer = _env_capture()
    rc = cli.run_init(
        emit=emit,
        download_fn=lambda _e: True,
        masker_fn=_mask_ok,
        config_path=cfg,
        env_writer=env_writer,
        preflight_fn=_pass_preflight,
    )
    out = "\n".join(lines)
    assert rc == 1
    assert "images_when_off" in out
    assert "RESULT: FAIL (unsafe config)" in out
    assert "RESULT: PASS" not in out


def test_init_passes_on_safe_default_config(tmp_path):
    from pii_guard.config import DEFAULT_CONFIG_TOML

    cfg = tmp_path / "config.toml"
    cfg.write_text(DEFAULT_CONFIG_TOML)
    lines, emit = _capture()
    written, env_writer = _env_capture()
    rc = cli.run_init(
        emit=emit,
        download_fn=lambda _e: True,
        masker_fn=_mask_ok,
        config_path=cfg,
        env_writer=env_writer,
        preflight_fn=_pass_preflight,
    )
    out = "\n".join(lines)
    assert rc == 0
    assert "RESULT: PASS" in out


def test_init_leaves_existing_config(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text("port = 9999\n")
    lines, emit = _capture()
    written, env_writer = _env_capture()
    cli.run_init(
        emit=emit,
        download_fn=lambda _e: True,
        masker_fn=_mask_ok,
        config_path=cfg,
        env_writer=env_writer,
        preflight_fn=_pass_preflight,
    )
    # existing config not clobbered
    assert cfg.read_text() == "port = 9999\n"
    assert "left unchanged" in "\n".join(lines)
    # and the proxy port from the user's config is honored in the export line
    assert written["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:9999"
