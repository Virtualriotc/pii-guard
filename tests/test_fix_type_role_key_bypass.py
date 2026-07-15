"""Regression: CRITICAL D — role/type/media_type skipped by key name GLOBALLY.

`_SKIP_SCAN_KEYS = {role, type, media_type}` was checked in the walk by key name
regardless of JSON position, so tool/MCP data with an arbitrary field named `type`
(or `role`/`media_type`) forwarded its value RAW:

    {"content": {"customer": {"type": "john.doe@example.com"}}}  -> raw email out

The fix: never skip these keys by name anywhere. Their value is SCANNED; a
detection is suppressed ONLY when the value is EXACTLY a known protocol enum
(role: user/assistant/system/tool; type: text/image/tool_use/tool_result/...;
media_type: image/png, ...). Any non-enum value under those keys is scanned and
blocks/masks like anything else. A legit `{"type":"tool_result"}` still forwards.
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


def _run(body: dict, config: Config, engine=None):
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    return redact_json(raw, engine or FakeEngine(), StatelessMasker(), KEY, config)


# --- the leak: non-enum value under type/role/media_type MUST be scanned ------

def test_nested_type_key_email_is_masked_not_forwarded_raw():
    body = {"content": {"customer": {"type": "john.doe@example.com"}}}
    d = _run(body, _standard())
    assert d.action == "forward"
    assert b"john.doe@example.com" not in d.masked_body
    assert b"EMAIL_" in d.masked_body


def test_nested_type_key_deep_in_messages_email_masked():
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "content": {"customer": {"type": "john.doe@example.com"}},
                    }
                ],
            }
        ]
    }
    d = _run(body, _standard())
    assert b"john.doe@example.com" not in (d.masked_body or b"")


def test_role_key_with_iban_value_masked():
    body = {"data": {"role": "DE09100100101234567890"}}
    d = _run(body, _standard())
    assert d.action == "forward"
    assert b"DE09100100101234567890" not in d.masked_body
    assert b"IBAN_" in d.masked_body


def test_media_type_key_with_email_value_masked():
    body = {"blob": {"media_type": "john.doe@example.com"}}
    d = _run(body, _standard())
    assert b"john.doe@example.com" not in (d.masked_body or b"")


def test_type_key_with_secret_value_blocks():
    # A secret hidden under `type` must BLOCK (never allow-skippable, fail closed).
    body = {"x": {"type": "AKIAIOSFODNN7EXAMPLE"}}
    d = _run(body, _strict())
    assert d.action == "block"
    assert d.masked_body is None


# --- legit protocol enums under these keys still forward correctly ------------

def test_legit_type_enum_forwards():
    body = {"messages": [{"role": "user", "content": [
        {"type": "tool_result", "content": [{"type": "text", "text": "hi"}]}]}]}
    d = _run(body, _strict())
    assert d.action == "forward"


def test_legit_role_and_media_type_enums_forward():
    body = {
        "messages": [
            {"role": "assistant", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}},
            ]}
        ]
    }
    d = _run(body, _strict())
    assert d.action == "forward"
