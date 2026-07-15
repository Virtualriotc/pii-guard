"""W8 Step 6 — bounded warm/health-check + one retry on transient NER failure.

The fail-closed detector (HIGH #5) blocks ALL traffic when the NER backend throws.
A MOMENTARY glitch (a transient GLiNER/torch hiccup) should not block a whole
session. This adds: on an NER exception, run a bounded health-check + ONE retry;
if the retry succeeds, do NOT declare `degraded` (do not block). If it still
fails (persistent outage), stay `degraded` (fail closed — still block).

Tests use a fake GLiNER whose `predict_entities` fails a configurable number of
times before succeeding, driving the real `_run_gliner_with_retry` path.
"""

from __future__ import annotations

from pii_guard.contract import EntityKind
from pii_guard.engine.presidio_engine import PresidioEngine


class _FlakyGliner:
    """A stand-in GLiNER: raises on the first `fail_times` calls, then succeeds.

    On success it returns a canned PERSON entity so we can assert recall recovers.
    """

    def __init__(self, fail_times: int) -> None:
        self.fail_times = fail_times
        self.calls = 0

    def _maybe_fail(self) -> None:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("transient NER glitch")

    def predict_entities(self, text, labels, threshold=0.0):
        self._maybe_fail()
        # canned: pretend the whole text is a PERSON (offsets 0..len)
        return [{"label": "person", "score": 0.99, "start": 0, "end": len(text)}]

    def batch_predict_entities(self, texts, labels, threshold=0.0):
        self._maybe_fail()
        return [
            [{"label": "person", "score": 0.99, "start": 0, "end": len(t)}]
            for t in texts
        ]

    def eval(self):  # health-check may call .eval(); no-op
        return self


def _engine_with(gliner: _FlakyGliner) -> PresidioEngine:
    eng = PresidioEngine.__new__(PresidioEngine)
    eng.language = "de"
    from pii_guard.engine.presidio_engine import _build_pattern_recognizers

    eng._pattern_recognizers = _build_pattern_recognizers("de")
    eng._ner_backend = "gliner"
    eng._gliner = gliner
    eng._spacy = None
    eng._torch = None
    return eng


def test_transient_one_shot_failure_recovers_no_degrade():
    # Fails once (the initial inference), succeeds on the retry -> NOT degraded.
    eng = _engine_with(_FlakyGliner(fail_times=1))
    det = eng.detect("Der Kunde heisst Klara.", language="de")
    assert det.degraded is False, "a transient one-shot NER failure must recover"
    assert EntityKind.PERSON in {sp.kind for sp in det.spans}, "recall lost on recovery"


def test_persistent_failure_stays_degraded_and_blocks():
    # Fails on every call (initial + health-check + retry) -> degraded (fail closed).
    eng = _engine_with(_FlakyGliner(fail_times=99))
    det = eng.detect("Der Kunde heisst Klara.", language="de")
    assert det.degraded is True, "a persistent NER outage must stay degraded (block)"


def test_healthy_backend_no_retry_needed():
    flaky = _FlakyGliner(fail_times=0)
    eng = _engine_with(flaky)
    det = eng.detect("Der Kunde heisst Klara.", language="de")
    assert det.degraded is False
    # exactly one inference call (no retry when the first succeeds)
    assert flaky.calls == 1


def test_transient_then_policy_forwards():
    # End-to-end: a recovered transient failure must let the walk FORWARD, not block.
    import json

    from dataclasses import replace

    from pii_guard.config import Config
    from pii_guard.masker import StatelessMasker
    from pii_guard.walk import redact_json

    eng = _engine_with(_FlakyGliner(fail_times=1))
    # harmless text: canned PERSON fires, but with a benign body the point is that
    # `degraded` is False so policy does not fail-closed-block on a broken detector.
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hallo welt"}]}]}
    d = redact_json(
        json.dumps(body).encode(), eng, StatelessMasker(), b"\x07" * 32,
        replace(Config(), mode="standard"),  # standard: PERSON masked, not blocked
    )
    # In standard mode a recovered detector should not degrade-block; the request
    # forwards (the canned PERSON is masked). The KEY assertion: not a degrade block.
    assert "degraded" not in (d.reason or "").lower()
