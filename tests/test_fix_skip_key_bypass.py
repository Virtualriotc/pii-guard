"""Regression: CRITICAL #1 — the global skip-key bypass.

`_SKIP_SCAN_KEYS` used to include `id` / `model` / `name` / `tool_use_id` etc.,
so a real email/IBAN/name sitting under one of those keys was forwarded RAW.

The fix: default-scan EVERY string/scalar value; skip ONLY pure protocol enums
(`role`, `type`, `media_type`). Real PII under `id`/`model`/`name` must still be
caught. A `protocol_noise` matcher suppresses detections whose span EXACTLY
equals an opaque protocol token (msg_/toolu_/tool_/req_ ids, `claude-*`/`gpt-*`
model ids, RFC-4122 UUIDs, role enums) so the default-scan doesn't block every
request on protocol scaffolding.
"""

from __future__ import annotations

import json
from dataclasses import replace

from pii_guard.config import Config
from pii_guard.contract import Detection, EntityKind, Span
from pii_guard.masker import StatelessMasker
from pii_guard.walk import redact_json
from tests.fake_engine import FakeEngine

KEY = b"\x07" * 32


def _strict() -> Config:
    return replace(Config(), mode="strict")


def _standard() -> Config:
    return replace(Config(), mode="standard")


def _run(body: dict, config: Config, engine=None):
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    return redact_json(raw, engine or FakeEngine(), StatelessMasker(), KEY, config)


# --- the leak: PII under `id` / `model` / `name` must be caught -------------

def test_email_under_id_key_is_masked_not_forwarded_raw():
    body = {"metadata": {"id": "john.doe@example.com"}}
    d = _run(body, _standard())
    assert d.action == "forward"
    assert b"john.doe@example.com" not in d.masked_body
    assert b"EMAIL_" in d.masked_body


def test_email_under_id_key_blocks_when_open_class_too():
    # An email under `id` in strict mode still forwards (EMAIL is mask-class),
    # but the raw value must be gone.
    body = {"metadata": {"id": "john.doe@example.com"}}
    d = _run(body, _strict())
    assert d.action == "forward"
    assert b"john.doe@example.com" not in d.masked_body


class _NameUnderModelEngine:
    """Fake engine that flags a PERSON span covering the whole value."""

    def detect(self, text: str, language: str = "de") -> Detection:
        if text == "Klara Vogelsang":
            return Detection((Span(EntityKind.PERSON, 0, len(text), 0.9, text),))
        return Detection(())


def test_person_name_under_name_key_blocks_in_strict():
    body = {"messages": [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t", "content": [
            {"type": "text", "text": "row"},
        ], "name": "Klara Vogelsang"}]}]}
    d = _run(body, _strict(), engine=_NameUnderModelEngine())
    assert d.action == "block"  # a real name under `name` is open-class -> block


# --- protocol noise must NOT block: real protocol ids/model ids ------------

def test_model_id_not_blocked():
    body = {"model": "claude-opus-4-8",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    d = _run(body, _strict())
    assert d.action == "forward"


def test_message_id_not_blocked():
    body = {"id": "msg_01ABCdef", "type": "message",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    d = _run(body, _strict())
    assert d.action == "forward"


class _NoiseAsPersonEngine:
    """Adversarial engine: flags protocol tokens as PERSON (GLiNER's real FP).

    Proves the protocol_noise matcher suppresses these EXACT-span detections so
    the default-scan doesn't block every request on scaffolding — while a real
    name (a non-noise span) still blocks.
    """

    def detect(self, text: str, language: str = "de") -> Detection:
        return Detection((Span(EntityKind.PERSON, 0, len(text), 0.9, text),))


def test_protocol_tokens_flagged_as_person_are_suppressed():
    for tok in ("claude-opus-4-8", "gpt-4o", "msg_01ABCdef", "toolu_01XYZ",
                "tool_abc123", "req_9f8e7d",
                "550e8400-e29b-41d4-a716-446655440000", "user", "assistant"):
        # tok sits under `id` and `model` (the keys that used to be blanket-
        # skipped); the noise engine flags each as PERSON, but the matcher drops
        # the exact-span protocol tokens so the request still forwards.
        body = {"model": tok, "messages": [{"role": "user", "content": [
            {"type": "tool_use", "id": tok, "input": {"nested_id": tok}}]}]}
        d = _run(body, _strict(), engine=_NoiseAsPersonEngine())
        assert d.action == "forward", f"protocol noise wrongly blocked: {tok}"


def test_real_name_still_blocks_even_when_noise_engine_used():
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Klara Vogelsang"}]}]}
    d = _run(body, _strict(), engine=_NoiseAsPersonEngine())
    assert d.action == "block"  # a real content span is NOT protocol noise
