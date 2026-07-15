"""W5 onboarding tests.

Interactive first-run, but with all I/O and side effects INJECTED so it is fully
testable and never touches the real shell/filesystem/env in tests:

  - `ask` / `emit`  : injected input / output callables
  - `masker_fn`     : the canary masker (feeds a synthetic IBAN, must be masked)
  - `preflight_fn`  : returns a PreflightResult (we fake pass/fail)
  - `env_writer`    : records the side-channel env writes (no real shell edits)

Onboarding MUST:
  1. set ANTHROPIC_BASE_URL to the proxy
  2. ask the image question WITH a latency warning
  3. write mask_images per the answer
  4. write the side-channel env (nonessential traffic off)
  5. run a canary: mask a synthetic IBAN and assert it's masked
  6. REFUSE to declare "protected" unless preflight passes
"""

from __future__ import annotations

from pii_guard.config import Config
from pii_guard.onboarding import OnboardingResult, run_onboarding
from pii_guard.preflight import PreflightResult
from tests.fixtures import synthetic_de as s


def _mask_ok(text: str) -> str:
    """A masker that correctly masks the canary IBAN."""
    return text.replace(s.IBAN_VALID, "IBAN_ABC123")


def _mask_broken(text: str) -> str:
    """A broken masker that leaks the IBAN (canary must catch this)."""
    return text


class _IO:
    """Scripted input + captured output."""

    def __init__(self, answers: list[str]) -> None:
        self._answers = list(answers)
        self.out: list[str] = []

    def ask(self, prompt: str) -> str:
        self.out.append(prompt)
        return self._answers.pop(0) if self._answers else ""

    def emit(self, line: str) -> None:
        self.out.append(line)

    @property
    def transcript(self) -> str:
        return "\n".join(self.out)


class _EnvWriter:
    def __init__(self) -> None:
        self.written: dict[str, str] = {}

    def __call__(self, key: str, value: str) -> None:
        self.written[key] = value


def _pass_preflight(config: Config) -> PreflightResult:
    return PreflightResult(ok=True, reasons=[])


def _fail_preflight(config: Config) -> PreflightResult:
    return PreflightResult(ok=False, reasons=["telemetry force-enabled"])


def test_happy_path_declares_protected():
    cfg = Config(port=8787)
    io = _IO(answers=["y"])  # yes to image OCR
    env = _EnvWriter()
    res = run_onboarding(
        config=cfg,
        ask=io.ask,
        emit=io.emit,
        masker_fn=_mask_ok,
        preflight_fn=_pass_preflight,
        env_writer=env,
    )
    assert isinstance(res, OnboardingResult)
    assert res.protected is True
    assert res.mask_images is True
    assert res.canary_passed is True
    # base URL was set to the proxy
    assert env.written["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787"
    # side-channel env was written
    assert env.written["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"


def test_image_latency_warning_shown():
    cfg = Config()
    io = _IO(answers=["y"])
    run_onboarding(
        config=cfg,
        ask=io.ask,
        emit=io.emit,
        masker_fn=_mask_ok,
        preflight_fn=_pass_preflight,
        env_writer=_EnvWriter(),
    )
    t = io.transcript.lower()
    assert "latency" in t or "slow" in t  # the required latency warning


def test_image_declined_sets_mask_images_false():
    cfg = Config()
    io = _IO(answers=["n"])  # decline image OCR
    res = run_onboarding(
        config=cfg,
        ask=io.ask,
        emit=io.emit,
        masker_fn=_mask_ok,
        preflight_fn=_pass_preflight,
        env_writer=_EnvWriter(),
    )
    assert res.mask_images is False
    # declining OCR must NOT mean leaking -> images_when_off stays "block"
    assert res.images_when_off == "block"


def test_canary_failure_refuses_protected():
    cfg = Config()
    io = _IO(answers=["y"])
    res = run_onboarding(
        config=cfg,
        ask=io.ask,
        emit=io.emit,
        masker_fn=_mask_broken,  # leaks the IBAN
        preflight_fn=_pass_preflight,
        env_writer=_EnvWriter(),
    )
    assert res.canary_passed is False
    assert res.protected is False  # canary leak -> never "protected"


def test_preflight_failure_refuses_protected():
    cfg = Config()
    io = _IO(answers=["y"])
    res = run_onboarding(
        config=cfg,
        ask=io.ask,
        emit=io.emit,
        masker_fn=_mask_ok,
        preflight_fn=_fail_preflight,  # side channel still open
        env_writer=_EnvWriter(),
    )
    assert res.protected is False
    # the preflight reasons surface to the user
    assert any("telemetry" in r.lower() for r in res.preflight_reasons)


def test_canary_never_exposes_raw_iban_in_output():
    cfg = Config()
    io = _IO(answers=["y"])
    run_onboarding(
        config=cfg,
        ask=io.ask,
        emit=io.emit,
        masker_fn=_mask_ok,
        preflight_fn=_pass_preflight,
        env_writer=_EnvWriter(),
    )
    # The onboarding transcript must not print the raw canary IBAN anywhere.
    assert s.IBAN_VALID not in io.transcript
