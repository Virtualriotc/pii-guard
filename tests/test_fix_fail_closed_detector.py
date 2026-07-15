"""Regression: HIGH #5 — detector failures used to fail OPEN.

A recognizer exception was logged+skipped, a GLiNER exception returned [], and a
missing NER backend returned no open-class spans — so in strict mode a broken
detector forwarded names. The fix: `detect()` signals a degraded state
(`Detection.degraded`) when a required recognizer throws or the NER backend is
unavailable, and the policy BLOCKS when degraded (fail closed).
"""

from __future__ import annotations

import json
from dataclasses import replace

from pii_guard.config import Config
from pii_guard.contract import Detection, EntityKind, Span
from pii_guard.masker import StatelessMasker
from pii_guard.policy import PolicySignals, decide
from pii_guard.walk import redact_json

KEY = b"\x07" * 32


def _strict() -> Config:
    return replace(Config(), mode="strict")


def _standard() -> Config:
    return replace(Config(), mode="standard")


# --- policy blocks on a degraded detection ---------------------------------

def test_policy_blocks_when_degraded_strict():
    sig = PolicySignals(
        kinds=frozenset(), bulk=False, high_risk_bytes=False,
        base64_pii=False, degraded=True,
    )
    d = decide(sig, _strict())
    assert d.action == "block"
    assert "degraded" in d.reason.lower()


def test_policy_blocks_when_degraded_standard():
    sig = PolicySignals(
        kinds=frozenset(), bulk=False, high_risk_bytes=False,
        base64_pii=False, degraded=True,
    )
    d = decide(sig, _standard())
    assert d.action == "block"


# --- a degraded engine drives the walk to block ----------------------------

class _DegradedEngine:
    """Simulates a broken NER backend: returns degraded=True with no spans."""

    def detect(self, text: str, language: str = "de") -> Detection:
        return Detection(spans=(), degraded=True)


def test_walk_blocks_on_degraded_engine():
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Der Kunde heisst irgendwie."}]}]}
    d = redact_json(json.dumps(body).encode(), _DegradedEngine(), StatelessMasker(), KEY, _strict())
    assert d.action == "block"
    assert d.masked_body is None


class _HealthyEngine:
    def detect(self, text: str, language: str = "de") -> Detection:
        return Detection(spans=())


def test_walk_forwards_on_healthy_engine():
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "harmloser text"}]}]}
    d = redact_json(json.dumps(body).encode(), _HealthyEngine(), StatelessMasker(), KEY, _strict())
    assert d.action == "forward"


# --- the real PresidioEngine signals degraded when NER backend is none ------

def test_presidio_engine_degraded_when_no_ner_backend():
    from pii_guard.engine import PresidioEngine

    eng = PresidioEngine.__new__(PresidioEngine)
    eng.language = "de"
    from pii_guard.engine.presidio_engine import _build_pattern_recognizers
    eng._pattern_recognizers = _build_pattern_recognizers("de")
    eng._ner_backend = "none"  # simulate missing/broken NER
    eng._gliner = None
    eng._spacy = None
    eng._torch = None

    det = eng.detect("Der Kunde heisst Klara.", language="de")
    assert det.degraded is True  # no NER backend -> degraded, not silently empty


def test_presidio_engine_degraded_when_recognizer_raises():
    from pii_guard.engine import PresidioEngine

    class _Boom:
        supported_entities = ["IBAN_CODE"]

        def analyze(self, text, entities, nlp_artifacts=None):
            raise RuntimeError("recognizer crashed")

    eng = PresidioEngine.__new__(PresidioEngine)
    eng.language = "de"
    eng._pattern_recognizers = [_Boom()]
    eng._ner_backend = "none"
    eng._gliner = None
    eng._spacy = None
    eng._torch = None

    det = eng.detect("irgendein text", language="de")
    assert det.degraded is True  # a recognizer exception marks degraded, not skip
