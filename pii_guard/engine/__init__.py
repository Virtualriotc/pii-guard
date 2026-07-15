"""Detection engine (W2) — warm, in-process PII/secrets detection.

Public API:
    PresidioEngine()  — implements contract.Engine.detect(text, language="de").
    CachedEngine(e)   — bounded-LRU decorator over detect() (FIX 3 latency cache).
"""

from __future__ import annotations

from pii_guard.engine.cache import CachedEngine
from pii_guard.engine.presidio_engine import GLINER_MODEL, PresidioEngine

__all__ = ["PresidioEngine", "GLINER_MODEL", "CachedEngine"]
