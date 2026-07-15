"""W3 Step 3/4 — recursive JSON structure walk (the leak-regression core).

`redact_json(body, engine, masker, session_key, config) -> ProxyDecision`.

MANDATORY leak regression (the redaction-leak lesson): PII/secrets hiding inside
serialized-in-a-string shapes MUST be masked or blocked, and the RAW value must
be ABSENT from the forwarded body:
  - a tool_result.content that is a JSON STRING containing "client_secret":"..."
  - an IBAN in a dotenv line inside a tool_result
  - a base64 blob wrapping an IBAN
  - the explicit "key":"value" JSON-quote form

Uses the FAKE engine (no real W2 dependency). Balanced mode is used where we want
open-class kinds masked (not blocked) so we can assert masking end-to-end.
"""

from __future__ import annotations

import base64
import json
from dataclasses import replace

from pii_guard.config import Config
from pii_guard.contract import ProxyDecision
from pii_guard.masker import StatelessMasker
from pii_guard.walk import redact_json
from tests.fake_engine import FakeEngine
from tests.fixtures import synthetic_de as s

KEY = b"\x07" * 32


def _strict() -> Config:
    return replace(Config(), mode="strict")


def _standard() -> Config:
    return replace(Config(), mode="standard")


def _run(body: dict, config: Config) -> ProxyDecision:
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    return redact_json(raw, FakeEngine(), StatelessMasker(), KEY, config)


# ---------------------------------------------------------------------------
# Leak regression: client_secret inside a JSON *string* -> blocked, raw absent
# ---------------------------------------------------------------------------

def test_client_secret_in_json_string_blocked_and_absent():
    secret_val = "abc123-super-secret-value"
    inner = json.dumps({"client_secret": secret_val, "note": "ok"})
    body = {
        "system": [{"type": "text", "text": "sys"}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": inner}
                ],
            }
        ],
    }
    d = _run(body, _strict())
    assert d.action == "block"
    # even on block, nothing raw is forwarded
    assert d.masked_body is None
    assert secret_val not in (d.reason or "")


def test_key_value_json_quote_form_client_secret():
    """The explicit `"key":"value"` JSON-quote trap, verbatim."""
    inner = '{"client_secret":"topsecretXYZ"}'
    body = {
        "messages": [
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": inner}]}
        ]
    }
    d = _run(body, _strict())
    assert d.action == "block"


def test_password_token_api_key_names_block():
    for keyname in ("password", "token", "api_key"):
        inner = json.dumps({keyname: "SOMEVALUE12345"})
        body = {
            "messages": [
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x", "content": inner}]}
            ]
        }
        d = _run(body, _strict())
        assert d.action == "block", keyname


# ---------------------------------------------------------------------------
# IBAN in a dotenv line -> masked (standard), raw absent from forwarded body
# ---------------------------------------------------------------------------

def test_iban_in_dotenv_line_masked_raw_absent():
    dotenv = f"CUSTOMER_IBAN={s.IBAN_VALID}\nOTHER=plain\n"
    body = {
        "messages": [
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "b", "content": dotenv}]}
        ]
    }
    d = _run(body, _standard())
    assert d.action == "forward"
    assert d.masked_body is not None
    assert s.IBAN_VALID.encode() not in d.masked_body
    assert b"IBAN_" in d.masked_body


# ---------------------------------------------------------------------------
# base64 blob wrapping an IBAN -> blocked (base64->PII), raw absent
# ---------------------------------------------------------------------------

def test_base64_wrapping_iban_blocked_raw_absent():
    hidden = json.dumps({"iban": s.IBAN_VALID}).encode("utf-8")
    blob = base64.b64encode(hidden).decode("ascii")
    body = {
        "messages": [
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "z", "content": f"data: {blob}"}]}
        ]
    }
    d = _run(body, _strict())
    assert d.action == "block"
    # blocked -> nothing forwarded; the raw IBAN cannot leak
    assert d.masked_body is None


def test_base64_wrapping_iban_absent_even_if_forwarded_path():
    """Sanity: the base64 blob itself decodes to an IBAN -> must never forward."""
    hidden = json.dumps({"iban": s.IBAN_VALID}).encode("utf-8")
    blob = base64.b64encode(hidden).decode("ascii")
    body = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": f"blob {blob}"}]}
        ]
    }
    d = _run(body, _strict())
    assert d.action == "block"


# ---------------------------------------------------------------------------
# tool_use.input is walked too
# ---------------------------------------------------------------------------

def test_tool_use_input_scanned():
    body = {
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t",
                        "name": "q",
                        "input": {"note": f"send to {s.EMAIL}"},
                    }
                ],
            }
        ]
    }
    d = _run(body, _standard())
    assert d.action == "forward"
    assert s.EMAIL.encode() not in d.masked_body
    assert b"EMAIL_" in d.masked_body


# ---------------------------------------------------------------------------
# FIX 1 scan scope: top-level `system` / `tools` are STATIC scaffolding and are
# SKIPPED by default (they nuked ~100% of real traffic on false positives). They
# are re-enabled per-branch via config. The skip is TOP-LEVEL POSITION only.
# ---------------------------------------------------------------------------

def test_system_prompt_skipped_by_default():
    # An EMAIL in the top-level system prompt is passed through VERBATIM by default
    # (static, user-controlled; not PII ingress). It is NOT masked and NOT blocked.
    body = {
        "system": [{"type": "text", "text": f"Kontakt: {s.EMAIL}"}],
        "messages": [],
    }
    d = _run(body, _standard())
    assert d.action == "forward"
    assert s.EMAIL.encode() in d.masked_body  # system passed through unscanned


def test_system_prompt_scanned_when_enabled():
    # scan_system=True re-enables the deep scan of the system branch.
    body = {
        "system": [{"type": "text", "text": f"Kontakt: {s.EMAIL}"}],
        "messages": [],
    }
    d = _run(body, replace(_standard(), scan_system=True))
    assert d.action == "forward"
    assert s.EMAIL.encode() not in d.masked_body  # now masked
    assert b"EMAIL_" in d.masked_body


def test_tools_branch_skipped_by_default():
    # A secret-shaped value inside the top-level `tools` schema is NOT scanned by
    # default: tool SCHEMAS are static definitions, not tool RESULTS (those live in
    # messages and ARE scanned). Without the skip this AWS key would hard-block.
    body = {
        "tools": [{"name": "t", "description": f"example key {s.SECRET_AWS}"}],
        "messages": [],
    }
    d = _run(body, _strict())
    assert d.action == "forward"


def test_tools_branch_scanned_when_enabled():
    body = {
        "tools": [{"name": "t", "description": f"example key {s.SECRET_AWS}"}],
        "messages": [],
    }
    d = _run(body, replace(_strict(), scan_tools=True))
    assert d.action == "block"  # the AWS key is now caught -> hard block


def test_nested_system_key_still_scanned():
    # The skip is position-only: a field literally named `system` INSIDE messages
    # (tool data) is still scanned, so PII cannot hide behind the name.
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "x",
                     "content": json.dumps({"system": f"Kontakt: {s.EMAIL}"})}
                ],
            }
        ],
    }
    d = _run(body, _standard())
    assert d.action == "forward"
    assert s.EMAIL.encode() not in d.masked_body  # nested `system` value masked


# ---------------------------------------------------------------------------
# fail-closed: non-JSON body -> block
# ---------------------------------------------------------------------------

def test_non_json_body_blocks():
    d = redact_json(b"not json at all", FakeEngine(), StatelessMasker(), KEY, _strict())
    assert d.action == "block"
    assert d.masked_body is None


def test_clean_body_forwards_unchanged_shape():
    body = {"system": [{"type": "text", "text": "hello world"}], "messages": []}
    d = _run(body, _strict())
    assert d.action == "forward"
    assert json.loads(d.masked_body) == body


# ---------------------------------------------------------------------------
# strict: a lone name in normal text -> blocked (open-class never masked)
# ---------------------------------------------------------------------------

def test_strict_name_blocks_standard_masks():
    body = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": f"Kunde {s.PERSON_NAME}"}]}
        ]
    }
    ds = _run(body, _strict())
    assert ds.action == "block"

    db = _run(body, _standard())
    assert db.action == "forward"
    assert s.PERSON_NAME.encode() not in db.masked_body
    assert b"PERSON_" in db.masked_body
