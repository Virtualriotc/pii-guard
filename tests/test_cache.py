"""FIX 3 — the bounded-LRU detect() cache (correctness + no-leak invariants).

The cache memoises ONLY the key-independent detection spans. These tests prove:
  - a repeat scan of identical text hits the cache (the latency win);
  - the cache never SKIPS a scan for different text (no missed detection);
  - a DEGRADED (incomplete) detection is never cached (fail-closed retry intact);
  - the LRU stays bounded and evicts least-recently-used;
  - masking/policy re-run FRESH downstream: the same cached spans produce DIFFERENT
    masked labels under different session keys (nothing key-dependent is cached).
No model is loaded — a counting fake Engine drives the cache.
"""

from __future__ import annotations

import json

from pii_guard.contract import Detection, EntityKind, Span
from pii_guard.engine.cache import CachedEngine
from pii_guard.masker import StatelessMasker
from pii_guard.walk import redact_json
from pii_guard.config import Config
from dataclasses import replace
from tests.fake_engine import FakeEngine
from tests.fixtures import synthetic_de as s


class _CountingEngine:
    """Engine that records every detect() call (to prove cache hits)."""

    def __init__(self, det_factory=None, degraded=False):
        self.calls: list[str] = []
        self._degraded = degraded
        self._factory = det_factory

    def detect(self, text: str, language: str = "de") -> Detection:
        self.calls.append(text)
        if self._factory is not None:
            return self._factory(text)
        spans = ()
        if "IBAN" in text:
            spans = (Span(EntityKind.IBAN, 0, 4, 0.99, "IBAN"),)
        return Detection(spans=spans, degraded=self._degraded)


def test_repeat_text_hits_cache():
    inner = _CountingEngine()
    eng = CachedEngine(inner)
    d1 = eng.detect("Kunde with IBAN here")
    d2 = eng.detect("Kunde with IBAN here")
    assert inner.calls == ["Kunde with IBAN here"]  # engine ran ONCE
    assert d1 is d2  # identical cached Detection
    assert eng.hits == 1 and eng.misses == 1


def test_different_text_is_rescanned():
    inner = _CountingEngine()
    eng = CachedEngine(inner)
    eng.detect("alpha")
    eng.detect("beta")
    assert inner.calls == ["alpha", "beta"]  # never skips a distinct scan
    assert eng.misses == 2 and eng.hits == 0


def test_language_is_part_of_key():
    inner = _CountingEngine()
    eng = CachedEngine(inner)
    eng.detect("same text", "de")
    eng.detect("same text", "en")
    assert inner.calls == ["same text", "same text"]  # different lang -> re-scan


def test_degraded_detection_not_cached():
    inner = _CountingEngine(degraded=True)
    eng = CachedEngine(inner)
    eng.detect("scan me")
    eng.detect("scan me")  # degraded -> not cached -> engine runs again
    assert inner.calls == ["scan me", "scan me"]
    assert eng.hits == 0


def test_lru_bounded_and_evicts_lru():
    inner = _CountingEngine()
    eng = CachedEngine(inner, maxsize=2)
    eng.detect("a")
    eng.detect("b")
    eng.detect("a")  # touch 'a' -> most recently used
    eng.detect("c")  # exceeds size 2 -> evict LRU which is 'b'
    assert len(eng._cache) == 2
    inner.calls.clear()
    eng.detect("a")  # still cached (hit)
    eng.detect("b")  # evicted -> re-scan (miss)
    assert inner.calls == ["b"]


def test_getattr_passthrough():
    class _E(_CountingEngine):
        ner_backend = "gliner"

    eng = CachedEngine(_E())
    assert eng.ner_backend == "gliner"


def test_masking_reapplied_fresh_per_session_key():
    """SAFETY: detection is cached but masking is NOT — the same node under two
    different session keys yields DIFFERENT labels, and the engine ran once."""
    inner = FakeEngine()
    # count how many times the real detect is invoked for the repeated node
    seen: list[str] = []
    orig = inner.detect

    def counting_detect(text, language="de"):
        seen.append(text)
        return orig(text, language)

    inner.detect = counting_detect  # type: ignore[method-assign]
    eng = CachedEngine(inner)

    body = json.dumps(
        {"messages": [{"role": "user", "content": [
            {"type": "text", "text": f"Mail {s.EMAIL}"}]}]},
        ensure_ascii=False,
    ).encode("utf-8")
    cfg = replace(Config(), mode="standard")

    d_a = redact_json(body, eng, StatelessMasker(), b"\x01" * 32, cfg)
    d_b = redact_json(body, eng, StatelessMasker(), b"\x02" * 32, cfg)

    assert d_a.action == "forward" and d_b.action == "forward"
    # the email node text was detected ONCE (cached across the two requests)...
    assert seen.count(f"Mail {s.EMAIL}") == 1
    # ...yet the two session keys produced DIFFERENT masked labels (fresh masking).
    assert d_a.masked_body != d_b.masked_body
    assert s.EMAIL.encode() not in d_a.masked_body
    assert s.EMAIL.encode() not in d_b.masked_body
