"""Regression: MEDIUM F — _is_protocol_noise over-broad `claude-*` / `gpt-*`.

`^claude[-.][\\w.-]+$` matched `Claude-Michel` (a REAL person name), so a person
whose name contains a hyphen after "Claude"/"Gpt" was suppressed as protocol noise
and forwarded raw.

The fix: only suppress a `claude-`/`gpt-` token that has MODEL-ID shape — i.e. a
version/digit component (`claude-opus-4-8`, `claude-sonnet-4-5`, `gpt-4o`). A
human name like `Claude-Michel` (no digit component) must survive and block.
"""

from __future__ import annotations

import json
from dataclasses import replace

from pii_guard.config import Config
from pii_guard.contract import Detection, EntityKind, Span
from pii_guard.masker import StatelessMasker
from pii_guard.walk import _is_protocol_noise, redact_json

KEY = b"\x07" * 32


def _strict() -> Config:
    return replace(Config(), mode="strict")


class _NameEngine:
    """Flags the given values as PERSON (covers the whole matched value)."""

    def __init__(self, values):
        self._values = tuple(values)

    def detect(self, text: str, language: str = "de") -> Detection:
        spans = []
        for v in self._values:
            i = text.find(v)
            if i != -1:
                spans.append(Span(EntityKind.PERSON, i, i + len(v), 0.9, v))
        return Detection(tuple(spans))


def _run(text: str, engine):
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": text}]}]}
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    return redact_json(raw, engine, StatelessMasker(), KEY, _strict())


# --- unit: the matcher must not treat a human name as protocol noise ---------

def test_claude_michel_is_not_protocol_noise():
    assert not _is_protocol_noise("Claude-Michel")
    assert not _is_protocol_noise("Gpt-Rene")  # hyphenated human name, no digit


def test_model_ids_still_protocol_noise():
    for tok in ("claude-opus-4-8", "claude-sonnet-4-5", "gpt-4o", "claude-3-5-haiku"):
        assert _is_protocol_noise(tok), tok


# --- end-to-end: a hyphenated human name must BLOCK -------------------------

def test_claude_michel_person_blocks_end_to_end():
    d = _run("Kunde Claude-Michel ruft an.", _NameEngine(["Claude-Michel"]))
    assert d.action == "block", "Claude-Michel (a person) was forwarded — recall leak"
    assert d.masked_body is None


def test_claude_michel_spaced_person_blocks():
    d = _run("Kunde Claude Michel ruft an.", _NameEngine(["Claude Michel"]))
    assert d.action == "block"


def test_model_id_under_model_key_still_forwards():
    # A real model id must still be treated as noise (no block on scaffolding).
    body = {"model": "claude-opus-4-8",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    d = redact_json(raw, _NameEngine(["claude-opus-4-8"]), StatelessMasker(), KEY, _strict())
    assert d.action == "forward"
