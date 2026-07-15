"""W5 onboarding — interactive first-run that must earn the word "protected".

Flow:
  1. Point Claude Code at the proxy (write ANTHROPIC_BASE_URL).
  2. Lock the side channels (write CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 and
     force telemetry off) so PII can't route around the proxy (meta-plan §2.4).
  3. Ask the image question WITH a latency warning; write `mask_images`
     accordingly. Declining OCR keeps `images_when_off="block"` — declining must
     never mean leaking pixels.
  4. Run a CANARY: push a synthetic IBAN through the real masker and assert it
     comes back masked. A masker that leaks it means the guard is broken.
  5. Run preflight. REFUSE to declare "protected" unless the canary passed AND
     preflight passed.

All interactive I/O and side effects are INJECTED (`ask`, `emit`, `masker_fn`,
`preflight_fn`, `env_writer`) so this is unit-testable and, in tests, touches no
real shell/env/filesystem. The default `env_writer`/`preflight_fn` wire the real
ones for live use.

This module NEVER prints a raw PII value: the canary reports pass/fail only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .config import Config
from .preflight import PreflightResult, check_live

AskFn = Callable[[str], str]
EmitFn = Callable[[str], None]
MaskerFn = Callable[[str], str]  # the real masker (text -> masked text)
PreflightFn = Callable[[Config], PreflightResult]
EnvWriter = Callable[[str, str], None]  # (key, value) -> persist to shell/settings

# A synthetic (invented) IBAN used only to prove masking works end-to-end.
DEFAULT_CANARY_IBAN = "DE09100100101234567890"

_NONESSENTIAL_ENV = "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"
_TELEMETRY_ENV = "CLAUDE_CODE_ENABLE_TELEMETRY"
_BASE_URL_ENV = "ANTHROPIC_BASE_URL"


@dataclass(frozen=True)
class OnboardingResult:
    """Outcome of onboarding. `protected` is the gate: True only when safe."""

    protected: bool
    mask_images: bool
    images_when_off: str
    canary_passed: bool
    preflight_reasons: list[str] = field(default_factory=list)


def _default_env_writer(key: str, value: str) -> None:
    """Live env writer stub.

    Real persistence (shell rc / Claude settings.json) is wired at integration;
    kept trivial here so the module has no import-time side effects and tests
    always inject their own recorder. Live onboarding overrides this.
    """
    raise NotImplementedError(
        "inject an env_writer that persists to the shell / Claude settings"
    )


def _default_preflight(config: Config) -> PreflightResult:
    return check_live(config)


def _is_yes(answer: str) -> bool:
    return answer.strip().lower() in ("y", "yes", "j", "ja")


def run_onboarding(
    config: Config,
    ask: AskFn,
    emit: EmitFn,
    masker_fn: MaskerFn,
    preflight_fn: PreflightFn = _default_preflight,
    env_writer: EnvWriter = _default_env_writer,
    canary_value: str = DEFAULT_CANARY_IBAN,
) -> OnboardingResult:
    """Run first-run onboarding. Returns an `OnboardingResult`.

    Never prints a raw PII value. Returns `protected=False` on any failure.
    """
    emit("PII Guard onboarding — locking Claude Code behind the local proxy.")

    # 1. Point Claude Code at the proxy.
    proxy_url = f"http://127.0.0.1:{config.port}"
    env_writer(_BASE_URL_ENV, proxy_url)
    emit(f"Set {_BASE_URL_ENV} -> {proxy_url}")

    # 2. Lock side channels (telemetry + nonessential/feedback traffic).
    env_writer(_NONESSENTIAL_ENV, "1")
    env_writer(_TELEMETRY_ENV, "0")
    emit("Disabled nonessential traffic and telemetry (side channels locked).")

    # 3. Image question — WITH the latency warning.
    emit(
        "Image OCR masking is OFF by default. When OFF, requests containing "
        "images are BLOCKED (pixels are never forwarded un-scanned)."
    )
    answer = ask(
        "Enable local OCR masking for images? This runs OCR locally and adds "
        "noticeable latency to any turn with an image (it can be slow). [y/N]: "
    )
    mask_images = _is_yes(answer)
    # Declining OCR must never mean leaking -> keep the block default.
    images_when_off = "block"
    env_writer("PII_GUARD_MASK_IMAGES", "1" if mask_images else "0")
    emit(
        f"Image OCR masking: {'ENABLED' if mask_images else 'disabled'} "
        f"(images_when_off={images_when_off})."
    )

    # 4. Canary — prove the masker actually masks before claiming protection.
    canary_input = f"Testwert IBAN {canary_value} pruefen"
    try:
        canary_output = masker_fn(canary_input)
        canary_passed = canary_value not in canary_output
    except Exception:
        canary_passed = False
    emit(f"Canary masking check: {'PASSED' if canary_passed else 'FAILED'}.")

    # 5. Preflight — side channels must be verifiably locked.
    pf = preflight_fn(config)
    if not pf.ok:
        emit("Preflight FAILED — side channels are not fully locked:")
        for reason in pf.reasons:
            emit(f"  - {reason}")

    protected = bool(canary_passed and pf.ok)
    if protected:
        emit("PROTECTED: proxy active, side channels locked, canary masked.")
    else:
        emit(
            "NOT PROTECTED: refusing to declare protection until the canary "
            "masks and preflight passes. Do not enter PII."
        )

    return OnboardingResult(
        protected=protected,
        mask_images=mask_images,
        images_when_off=images_when_off,
        canary_passed=canary_passed,
        preflight_reasons=list(pf.reasons),
    )
