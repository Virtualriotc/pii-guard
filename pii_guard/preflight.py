"""W5 preflight gate — refuse "protected" unless side channels are shut off.

The proxy only governs inference. Telemetry (OTEL body events), feedback uploads,
and other nonessential traffic reach Anthropic *around* the proxy and would route
PII past the guard (meta-plan §2.4). Onboarding must not declare the session
protected until every side channel is locked and the base URL points at us.

`check()` is a PURE function: it takes an explicit `env` mapping, the `Config`,
and a list of managed-settings file paths. No hidden reads of the real process
env or the real filesystem in the hot path — `check_live()` is the thin wrapper
that snapshots `os.environ` + the OS-default managed-settings paths and delegates.

Checks:
  1. CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC == "1"   (feedback/nonessential off)
  2. CLAUDE_CODE_ENABLE_TELEMETRY is NOT "1"           (telemetry not force-on)
  3. ANTHROPIC_BASE_URL resolves to the loopback proxy on config.port
  4. No managed-settings file overrides ANTHROPIC_BASE_URL to a non-proxy URL
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from .config import Config

# Documented Claude Code side-channel killswitch (meta-plan §2.4).
NONESSENTIAL_TRAFFIC_ENV = "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"
TELEMETRY_ENV = "CLAUDE_CODE_ENABLE_TELEMETRY"
BASE_URL_ENV = "ANTHROPIC_BASE_URL"

# OS-default managed-settings (system policy) locations.
DEFAULT_MANAGED_SETTINGS_PATHS = (
    "/Library/Application Support/ClaudeCode/managed-settings.json",  # macOS
    "/etc/claude-code/managed-settings.json",  # Linux / WSL
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class PreflightResult:
    """Outcome of the side-channel gate. `ok=False` blocks "protected" status."""

    ok: bool
    reasons: list[str] = field(default_factory=list)  # empty when ok


def _base_url_is_proxy(url: str | None, config: Config) -> bool:
    """True iff `url` is a loopback URL on the configured proxy port."""
    if not url:
        return False
    parsed = urlparse(url)
    if parsed.hostname not in _LOOPBACK_HOSTS:
        return False
    # Port must match the proxy (default http port would be None -> not our proxy).
    return parsed.port == config.port


def _managed_override_reasons(
    managed_settings_paths: list[str], config: Config
) -> list[str]:
    """Flag any managed-settings file that pins the base URL away from the proxy.

    A managed-settings file is a system-level policy override the user cannot
    change from their own settings; if it forces a non-proxy base URL, traffic
    leaves un-masked. A file that also points at the proxy is fine.
    """
    reasons: list[str] = []
    for raw_path in managed_settings_paths:
        path = Path(raw_path)
        if not path.exists():
            continue  # absent policy file = no override
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            # Unreadable/invalid policy file -> fail closed (can't prove it safe).
            reasons.append(f"managed-settings unreadable: {path.name}")
            continue
        env = data.get("env") if isinstance(data, dict) else None
        if isinstance(env, dict) and BASE_URL_ENV in env:
            if not _base_url_is_proxy(env.get(BASE_URL_ENV), config):
                reasons.append(
                    f"managed-settings override forces {BASE_URL_ENV} off the proxy"
                )
    return reasons


def check(
    env: dict[str, str],
    config: Config,
    managed_settings_paths: list[str] | None = None,
) -> PreflightResult:
    """Pure gate: PASS only when every side channel is locked. No I/O beyond
    reading the explicitly-passed managed-settings paths."""
    reasons: list[str] = []

    if env.get(NONESSENTIAL_TRAFFIC_ENV) != "1":
        reasons.append(
            f"nonessential traffic not disabled ({NONESSENTIAL_TRAFFIC_ENV}=1 required)"
        )

    if env.get(TELEMETRY_ENV) == "1":
        reasons.append(f"telemetry force-enabled ({TELEMETRY_ENV}=1); disable it")

    if not _base_url_is_proxy(env.get(BASE_URL_ENV), config):
        reasons.append(
            f"{BASE_URL_ENV} does not point at the loopback proxy on port {config.port}"
        )

    reasons.extend(_managed_override_reasons(managed_settings_paths or [], config))

    return PreflightResult(ok=not reasons, reasons=reasons)


def check_live(config: Config) -> PreflightResult:
    """Thin wrapper: snapshot the real env + OS-default managed-settings paths."""
    return check(
        env=dict(os.environ),
        config=config,
        managed_settings_paths=list(DEFAULT_MANAGED_SETTINGS_PATHS),
    )
