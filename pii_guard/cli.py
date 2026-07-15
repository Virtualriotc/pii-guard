"""`pii-guard` CLI — first-run setup + status.

Commands:
  pii-guard init      first-run setup (download model, write config, print exports,
                      verify end-to-end)
  pii-guard status    effective posture: config path, mode, audit-log location

There is deliberately NO review/allow/deny command: a block is TERMINAL. A
same-user model could forge any on-disk approval state, so the guard keeps none —
the whole self-approval bug class is closed by construction.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Callable, Sequence

EmitFn = Callable[[str], None]


# --------------------------------------------------------------------------- #
# `pii-guard init` — first-run setup so ANYONE can install and use the guard.  #
# Downloads the NER model ONCE (network allowed), writes a default config,     #
# prints the exact shell exports, then verifies end-to-end (canary + preflight)#
# reusing onboarding.py / preflight.py / config.py.                            #
# --------------------------------------------------------------------------- #

def _download_model(emit: EmitFn) -> bool:
    """One-time model download (network ALLOWED here). Verify it loads, then the
    runtime stays offline. Returns True iff the model downloaded and inferred.

    Heavy deps (gliner/torch/transformers) are imported locally so `status` works
    without the engine extra installed.
    """
    # Allow network for this one download; runtime is forced offline afterwards.
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        from gliner import GLiNER  # noqa: F401 (engine extra)
        from .engine.presidio_engine import GLINER_MODEL
    except Exception as exc:  # engine extra not installed
        emit(f"  MODEL: FAILED — engine deps missing ({type(exc).__name__}: {exc}).")
        emit("         install them with:  pip install 'pii-guard[engine]'")
        return False
    emit(f"  MODEL: downloading {GLINER_MODEL} (~1.1 GB on first run; cached after).")
    emit("         progress bars below are from huggingface_hub; then it goes offline.")
    try:
        model = GLiNER.from_pretrained(GLINER_MODEL)
        model.eval()
        # Verify inference actually runs (not just that files downloaded).
        model.predict_entities("Herr Mustermann wohnt in Berlin.", ["person"])
    except Exception as exc:
        emit(f"  MODEL: FAILED to download/load ({type(exc).__name__}: {exc}).")
        return False
    size = _hf_cache_size_hint()
    emit(f"  MODEL: OK — {GLINER_MODEL} loaded and inferred{size}.")
    return True


def _hf_cache_size_hint() -> str:
    """Best-effort ' (cache NNN MB)' hint; empty string if unavailable."""
    try:
        from huggingface_hub import scan_cache_dir

        total = scan_cache_dir().size_on_disk
        return f" (HF cache {total / 1e6:.0f} MB on disk)"
    except Exception:
        return ""


def _write_config_if_absent(emit: EmitFn, config_path: Path) -> None:
    """Write the documented default config.toml if none exists (reuse config.py)."""
    from .config import DEFAULT_CONFIG_TOML

    if config_path.exists():
        emit(f"  CONFIG: exists at {config_path} — left unchanged.")
        return
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")
    emit(f"  CONFIG: wrote defaults to {config_path}.")


def _build_canary_masker(config) -> Callable[[str], str]:
    """A text->masked-text function over the REAL engine + masker (for the canary)."""
    from .engine import PresidioEngine
    from .masker import StatelessMasker
    from .session import session_key_for

    engine = PresidioEngine(config.language, entropy_secret=config.entropy_secret)
    masker = StatelessMasker()
    key = session_key_for("pii-guard-init-canary")

    def _mask(text: str) -> str:
        det = engine.detect(text, language=config.language)
        res = masker.mask(text, det, key)
        return "" if res.blocked else res.text

    return _mask


def run_init(
    *,
    enable_image_ocr: bool = False,
    emit: EmitFn = print,
    download_fn: Callable[[EmitFn], bool] = _download_model,
    masker_fn: Callable[[str], str] | None = None,
    config_path: Path | None = None,
    env_writer: Callable[[str, str], None] | None = None,
    preflight_fn=None,
) -> int:
    """First-run setup + verification. Returns 0 iff safe to start using.

    Seams (`download_fn`, `masker_fn`, `config_path`, `env_writer`, `preflight_fn`)
    default to the real implementations and are injected in tests so no network,
    model, or shell state is touched.
    """
    from .config import DEFAULT_CONFIG_PATH, load_config, validate_effective
    from .onboarding import run_onboarding

    cfg_path = config_path or DEFAULT_CONFIG_PATH

    emit("PII Guard — first-run setup")
    emit("=" * 60)

    # (a) download the model ONCE (network on), verify it loads.
    emit("[1/4] model")
    model_ok = download_fn(emit)

    # (b) write ~/.config/pii-guard/config.toml from defaults if absent.
    emit("[2/4] config")
    _write_config_if_absent(emit, cfg_path)
    config = load_config(cfg_path)
    # A pre-existing config.toml is left unchanged — but it must not be UNSAFE.
    # Validate the EFFECTIVE config and refuse to PASS if any setting reduces
    # protection (e.g. allow_log forwards raw pixels).
    config_problems = validate_effective(config)

    # Runtime is offline from here — prove the guard never needs the network.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # (d) canary + preflight, reusing onboarding.py. env_writer both sets this
    #     process's env (so the same-process preflight is meaningful) AND records
    #     the exact lines the user must persist in their shell.
    exports: dict[str, str] = {}

    def writer(key: str, value: str) -> None:
        # Set this process's env (so the same-process preflight is meaningful),
        # or defer to an injected writer in tests; always record for (c) below.
        if env_writer is not None:
            env_writer(key, value)
        else:
            os.environ[key] = value
        exports[key] = value

    if masker_fn is None:
        try:
            masker_fn = _build_canary_masker(config)
        except Exception as exc:
            emit(f"  ENGINE: could not build the masker ({type(exc).__name__}: {exc}).")
            masker_fn = lambda text: text  # noqa: E731 — canary will FAIL (safe)

    def _ask(_prompt: str) -> str:
        return "y" if enable_image_ocr else "n"

    emit("[3/4] verify (canary + side-channel preflight)")
    kwargs = {} if preflight_fn is None else {"preflight_fn": preflight_fn}
    result = run_onboarding(
        config=config,
        ask=_ask,
        emit=lambda line: emit(f"  {line}"),
        masker_fn=masker_fn,
        env_writer=writer,
        **kwargs,
    )

    # (c) print the EXACT shell exports the user must add.
    emit("[4/4] shell setup")
    emit("  Add these to your shell profile (~/.zshrc or ~/.bashrc), then open a")
    emit("  new terminal so Claude Code routes through the guard:")
    emit("")
    for key, value in exports.items():
        emit(f"    export {key}={value}")
    emit("")
    emit("  Then start the proxy in its own terminal:")
    emit("    python -m pii_guard")

    emit("=" * 60)
    config_ok = not config_problems
    ok = model_ok and result.canary_passed and result.protected and config_ok
    if ok:
        emit("RESULT: PASS — model ready, canary masked, side channels lockable.")
    else:
        if not config_ok:
            emit("WARNING — unsafe config (these settings reduce protection):")
            for problem in config_problems:
                emit(f"  - {problem}")
            emit("RESULT: FAIL (unsafe config)")
        else:
            emit("RESULT: NOT READY:")
        if not model_ok:
            emit("  - model not installed (open-class name detection will be degraded).")
        if not result.canary_passed:
            emit("  - CANARY FAILED — the masker did not mask a synthetic IBAN. Do NOT use.")
        if not result.protected and result.preflight_reasons:
            for reason in result.preflight_reasons:
                emit(f"  - preflight: {reason}")
    return 0 if ok else 1


def _cmd_init(args: argparse.Namespace) -> int:
    return run_init(enable_image_ocr=bool(getattr(args, "enable_image_ocr", False)))


def _cmd_status(args: argparse.Namespace) -> int:
    """Show the effective posture (config path, mode, audit-log location).

    Stateless: there is no pending/allow store to summarize (blocks are terminal).
    """
    from . import audit
    from .config import DEFAULT_CONFIG_PATH, load_config

    cfg_path = DEFAULT_CONFIG_PATH
    cfg = load_config(cfg_path)
    audit_path = audit._DEFAULT_AUDIT_PATH
    print(
        f"config: {cfg_path} ({'present' if cfg_path.exists() else 'defaults (no file)'})"
    )
    print(f"mode:   {cfg.resolved_mode()}")
    print(
        f"audit:  {audit_path} ({'present' if Path(audit_path).exists() else 'none yet'})"
    )
    print("blocks are terminal — no approve/allow/review mechanism by design.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pii-guard", description="PII Guard CLI")
    sub = p.add_subparsers(dest="command", required=True)

    i = sub.add_parser(
        "init",
        help="first-run setup: download the model, write config, print shell exports, verify",
    )
    i.add_argument(
        "--enable-image-ocr",
        action="store_true",
        help="enable local OCR masking for images (adds latency); default off = block image requests",
    )
    i.set_defaults(func=_cmd_init)

    s = sub.add_parser("status", help="show effective posture (config, mode, audit log)")
    s.set_defaults(func=_cmd_status)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
