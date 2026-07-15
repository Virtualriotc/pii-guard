"""FIX 3 — a bounded LRU cache over the expensive, deterministic detect() call.

Claude Code re-sends the ENTIRE conversation history every turn, so on turn N the
proxy re-scans N-1 turns of already-seen node text. Detection (Presidio regex +
GLiNER NER) is the dominant per-turn cost; the SAME node text always yields the
SAME spans, so `detect(text, language)` is a pure, key-independent function that
can be memoised.

SAFETY (why this can't cause a leak):
  - The cache maps `sha256(text)+language -> Detection` — the KEY-INDEPENDENT,
    deterministic detection spans ONLY. It NEVER caches masked output, a session
    key, a policy decision, or anything session-scoped.
  - Masking and policy always re-run DOWNSTREAM from the (cached) spans with the
    CURRENT session key. A cache hit returns the identical span set a fresh scan
    would produce, so it can never skip a detection or change a decision.
  - A DEGRADED detection (incomplete scan — a recognizer threw / NER was down) is
    NEVER cached, so a transient failure is retried next turn (fail-closed intact).
  - sha256 keys (not raw text) bound key memory and never expose raw PII as a dict
    key; the Detection value holds spans in-process only (never logged/forwarded).

Bounded LRU (`maxsize`, default 4096 entries): least-recently-used eviction keeps
memory flat across a long session while covering the growing re-sent history.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

from pii_guard.contract import Detection, Engine


class CachedEngine:
    """Engine decorator: memoise detect() results in a bounded LRU. Engine-compatible."""

    def __init__(self, engine: Engine, maxsize: int = 4096) -> None:
        self._engine = engine
        self._maxsize = max(1, maxsize)
        self._cache: "OrderedDict[tuple[str, str], Detection]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def _key(self, text: str, language: str) -> tuple[str, str]:
        return (hashlib.sha256(text.encode("utf-8")).hexdigest(), language)

    def detect(self, text: str, language: str = "de") -> Detection:
        if not text:
            # trivial + not worth a cache slot; defer to the engine (returns empty)
            return self._engine.detect(text, language)
        key = self._key(text, language)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self.hits += 1
                return cached
        # Miss: run the real (expensive) detection OUTSIDE the lock.
        det = self._engine.detect(text, language)
        # Never cache an incomplete (degraded) scan — retry it next turn.
        if det.degraded:
            with self._lock:
                self.misses += 1
            return det
        with self._lock:
            self._cache[key] = det
            self._cache.move_to_end(key)
            while len(self._cache) > self._maxsize:
                self._cache.popitem(last=False)  # evict least-recently-used
            self.misses += 1
        return det

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self.hits = 0
            self.misses = 0

    def __getattr__(self, name: str):
        # Transparently expose the wrapped engine's other attrs (e.g. ner_backend).
        return getattr(self._engine, name)
