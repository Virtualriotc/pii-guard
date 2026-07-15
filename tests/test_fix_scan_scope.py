"""FIX 1 — scan scope: skip the STATIC top-level `system` / `tools` branches.

Live dogfood proved the guard blocked ~100% of real Claude Code traffic (even
"Reply OK") because it scanned the entire outbound payload, including the ~150KB
`system` block (system prompt + CLAUDE.md, full of example names/orgs) and the
`tools` schema array (high-entropy discriminator strings + example values). Those
are static, user/developer-authored scaffolding re-sent verbatim every turn — not
PII ingress. Real PII ingress lands in `messages` (tool_result blocks) and
`metadata`, which we STILL scan in full.

This drives the REAL engine end-to-end through `redact_json` and asserts:
  - a boilerplate turn (heavy `system`+`tools`, benign "Reply OK") FORWARDS;
  - the SAME heavy `system`+`tools` with a customer name + IBAN + AWS key in a
    `messages` tool_result STILL BLOCKS (recall preserved);
  - the skip is LOAD-BEARING: scanning `system`/`tools` (scan_system/scan_tools
    on) blocks the boilerplate turn — so forwarding is the skip's doing, not a
    coincidentally clean payload;
  - a nested field literally named `system`/`tools` INSIDE tool data is still
    scanned (position-only skip, not key-name-anywhere).

No PII value is printed; assertions compare actions/kinds.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from pii_guard.config import Config
from pii_guard.contract import EntityKind
from pii_guard.masker import StatelessMasker
from pii_guard.walk import redact_json
from tests.fixtures import synthetic_de as fx

_KEY = b"\x11" * 32


@pytest.fixture(scope="module")
def engine():
    from pii_guard.engine import PresidioEngine

    return PresidioEngine()


# A realistic, heavy `system` block: instruction prose with example names/orgs and
# a high-entropy config-looking token — exactly the scaffolding that false-flagged.
_SYSTEM = [
    {
        "type": "text",
        "text": (
            "You are Claude Code, a helpful CLI assistant. For example, when Alice "
            "from Acme Corporation asks you to refactor a module, explain the plan "
            "first. Bob Miller at Globex Industries prefers terse answers. Always "
            "cite files. Session build id: 7f3aQ9zLmK2pR8vX4nB1cW6yD0hE5jG."
        ),
    },
    {"type": "text", "text": "Follow the user's coding conventions. Prefer clarity."},
]

# A full `tools` schema array with example values in descriptions/enums.
_TOOLS = [
    {
        "name": "send_email",
        "description": "Send an email. Example: to='John Doe <john@example.com>'.",
        "input_schema": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient, e.g. Alice Smith"},
                "trace_id": {"type": "string", "enum": ["aZ9kQ2mL7pR4vX8nB1cW6yD3"]},
            },
        },
    },
    {
        "name": "lookup_customer",
        "description": "Look up a customer by name, e.g. Maria Schmidt.",
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
]


def _body(messages: list) -> bytes:
    payload = {
        "model": "claude-opus-4-8",
        "max_tokens": 1024,
        "system": _SYSTEM,
        "tools": _TOOLS,
        "messages": messages,
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def test_boilerplate_turn_forwards(engine):
    """Heavy system+tools + benign 'Reply OK' -> FORWARD (was blocked before)."""
    body = _body([{"role": "user", "content": [{"type": "text", "text": "Reply OK"}]}])
    d = redact_json(body, engine, StatelessMasker(), _KEY, Config())
    assert d.action == "forward", (
        "boilerplate turn blocked — the static system/tools scan is nuking real "
        "traffic (the whole FIX 1 regression)"
    )


def test_pii_in_tool_result_still_blocks(engine):
    """Same heavy system+tools, but a customer name + IBAN + AWS key in a
    messages tool_result -> BLOCK (name + secret), IBAN would be masked."""
    tool_result = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_01ABC",
                "content": (
                    f"Kunde {fx.PERSON_NAME}, IBAN {fx.IBAN_VALID}, "
                    f"key {fx.SECRET_AWS}"
                ),
            }
        ],
    }
    body = _body([tool_result])
    decision = redact_json(body, engine, StatelessMasker(), _KEY, Config())
    assert decision.action == "block", (
        "PII in a tool_result was FORWARDED — recall leak (the deep messages scan "
        "must be unweakened by FIX 1)"
    )
    kinds = set(decision.counts)
    assert EntityKind.PERSON in kinds or EntityKind.SECRET in kinds
    # the raw customer name / secret must not appear in any block reason
    assert fx.PERSON_NAME not in (decision.reason or "")
    assert fx.SECRET_AWS not in (decision.reason or "")


def test_iban_only_tool_result_masks_and_forwards(engine):
    """A tool_result carrying ONLY an IBAN (mask-class) forwards masked — proves
    the deep scan still runs on messages and structured PII is masked, not lost."""
    tool_result = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_02",
                "content": f"Die IBAN lautet {fx.IBAN_VALID}.",
            }
        ],
    }
    body = _body([tool_result])
    d = redact_json(body, engine, StatelessMasker(), _KEY, Config())
    assert d.action == "forward"
    assert d.masked_body is not None
    assert fx.IBAN_VALID.encode() not in d.masked_body  # masked
    assert b"IBAN_" in d.masked_body


def test_skip_is_load_bearing(engine):
    """Turning scan_system + scan_tools ON blocks the SAME boilerplate turn.

    Proves the forward in test_boilerplate_turn_forwards is due to the skip, not a
    coincidentally clean payload: the system/tools scaffolding really does carry
    block-worthy PERSON/ORG content.
    """
    body = _body([{"role": "user", "content": [{"type": "text", "text": "Reply OK"}]}])
    # strict so the scaffolding's example PERSON/ORG force a BLOCK (a crisp signal
    # the branch was scanned); the default `standard` preset would MASK those names,
    # which would also corrupt the static system prompt — the skip is load-bearing
    # for correctness there too, but block is the sharper proof.
    cfg = replace(Config(), mode="strict", scan_system=True, scan_tools=True)
    d = redact_json(body, engine, StatelessMasker(), _KEY, cfg)
    assert d.action == "block", (
        "scanning system+tools did NOT block — the fixture scaffolding lacks the "
        "example names/orgs the skip is meant to bypass; test is not proving the skip"
    )


def test_metadata_branch_is_scanned(engine):
    """`metadata` is a real PII-ingress position (e.g. metadata.user_id) and is
    ALWAYS scanned — only top-level `system`/`tools` are skipped."""
    body = {
        "metadata": {"user_id": f"Kunde {fx.PERSON_NAME}"},
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
    }
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    # strict preset so an open-class name in metadata BLOCKS (a crisp scanned signal);
    # in the default `standard` preset it would be masked — either way it was scanned.
    d = redact_json(raw, engine, StatelessMasker(), _KEY, replace(Config(), mode="strict"))
    assert d.action == "block", "PII in metadata was forwarded — metadata must be scanned"


def test_nested_system_tools_keys_still_scanned(engine):
    """A field literally named `system`/`tools` INSIDE a messages tool_result is
    still scanned (skip is TOP-LEVEL position-only, never key-name-anywhere)."""
    tool_result = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_03",
                "content": json.dumps(
                    {"system": f"Kunde {fx.PERSON_NAME}", "tools": fx.SECRET_AWS},
                    ensure_ascii=False,
                ),
            }
        ],
    }
    body = _body([tool_result])
    d = redact_json(body, engine, StatelessMasker(), _KEY, Config())
    assert d.action == "block", (
        "PII hidden under nested `system`/`tools` keys was forwarded — the skip "
        "leaked to key-name-anywhere (must be top-level position only)"
    )
