"""Runnable entrypoint — wires the real guard and starts the proxy.

`python -m pii_guard` (or `pii_guard.main:main`):

  1. force offline model loading (HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE) BEFORE
     any transformers/gliner import can fire — the guard is local-only and must
     never reach out to download a model at runtime;
  2. load config (TOML at ~/.config/pii-guard/config.toml, else safe defaults);
  3. construct `PresidioEngine(config.language)` — this WARMS the model at build
     time (a dummy inference in __init__), so the first real request is fast;
  4. install the composed request transformer (`pipeline.build_transformer`),
     REPLACING the proxy's fail-closed default that blocks all inference;
  5. run the loopback proxy (blocking).

Until step 4 runs, the proxy blocks every inference request (the safety
baseline). If engine construction raises, we do NOT start the proxy with the
default transformer silently forwarding — the default transformer already blocks,
but we surface the error and exit rather than run half-wired.
"""

from __future__ import annotations

import os

# Enforce offline model loading before ANY heavy import chain (transformers/gliner)
# is triggered by importing the engine below. Local-only is a hard constraint.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def main() -> None:
    from .config import load_config
    from .engine import CachedEngine, PresidioEngine
    from .pipeline import build_transformer
    from .proxy import run_proxy, set_request_transformer

    config = load_config()

    # Warm engine construction (loads + primes the NER model once). Entropy-only
    # SECRET hard-blocking is off by default (config.entropy_secret).
    # Wrap in the bounded-LRU detect() cache (FIX 3): Claude Code re-sends the full
    # history every turn, so most node text on turn N was already scanned on turn
    # N-1. Only the key-independent detection spans are cached; masking + policy
    # always re-run fresh with the current session key.
    engine = CachedEngine(
        PresidioEngine(config.language, entropy_secret=config.entropy_secret)
    )

    # Replace the fail-closed default transformer with the real composed guard.
    set_request_transformer(build_transformer(engine, config))

    # Blocking. Loopback-only bind is a hard invariant enforced inside run_proxy.
    run_proxy(config)


if __name__ == "__main__":
    main()
