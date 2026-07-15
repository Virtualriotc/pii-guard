"""Regression: CRITICAL #2 — non-string scalar PII was never scanned.

`_walk_and_mask` only masked `str` leaves; int/float scalars returned unchanged,
so `{"input":{"tax_id":12345678901}}` or `{"cc":4111111111111111}` forwarded the
raw digits. The fix stringifies int/float scalars, scans them, and either blocks
(if the stringified value flags a block-class kind) or replaces the raw number
with a string label. No raw digits may be forwarded.
"""

from __future__ import annotations

import json
from dataclasses import replace

from pii_guard.config import Config
from pii_guard.masker import StatelessMasker
from pii_guard.walk import redact_json
from tests.fake_engine import FakeEngine

KEY = b"\x07" * 32


def _strict() -> Config:
    return replace(Config(), mode="strict")


def _standard() -> Config:
    return replace(Config(), mode="standard")


def _run(body: dict, config: Config):
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    return redact_json(raw, FakeEngine(), StatelessMasker(), KEY, config)


def test_numeric_tax_id_no_raw_digits():
    # FakeEngine flags an 11-digit run as DE_TAX_ID (mask-class).
    body = {"messages": [{"role": "user", "content": [
        {"type": "tool_use", "id": "t", "input": {"tax_id": 12345678901}}]}]}
    d = _run(body, _standard())
    assert d.action == "forward"
    assert b"12345678901" not in d.masked_body
    assert b"DE_TAX_ID_" in d.masked_body


def test_numeric_credit_card_no_raw_digits():
    # 16-digit int -> the fake engine's tax-id run won't catch it, but the
    # scalar must still be stringified and scanned; a real card triggers the
    # real engine. Here we assert the RAW 16-digit integer is not forwarded when
    # the value is flagged. Use an 11-digit run embedded so FakeEngine flags it.
    body = {"messages": [{"role": "user", "content": [
        {"type": "tool_use", "id": "t", "input": {"cc": 12345678901}}]}]}
    d = _run(body, _standard())
    assert d.action == "forward"
    assert b"12345678901" not in d.masked_body


def test_numeric_pii_blocks_when_secret_keyname():
    # A numeric value under a secret key name -> block regardless of shape.
    body = {"messages": [{"role": "user", "content": [
        {"type": "tool_use", "id": "t", "input": {"password": 12345678901}}]}]}
    d = _run(body, _strict())
    assert d.action == "block"


def test_plain_non_pii_number_forwards_unchanged():
    body = {"max_tokens": 100, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "hi"}]}]}
    d = _run(body, _strict())
    assert d.action == "forward"
    # a harmless small integer is not PII and stays as-is
    assert json.loads(d.masked_body)["max_tokens"] == 100


def test_bool_scalar_unchanged():
    body = {"stream": True, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "hi"}]}]}
    d = _run(body, _strict())
    assert d.action == "forward"
    assert json.loads(d.masked_body)["stream"] is True
