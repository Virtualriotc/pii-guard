"""blockmsg.build: model-readable, INFORMATIVE, and VALUE-FREE.

The block body the model sees must name TYPES + counts and say the content was
NOT sent — but must contain NO raw PII value, or the block "reason" would leak the
very content we blocked on the next turn. A block is TERMINAL: there is no
approve/allow affordance (no review URL, no hashes, no nonce).
"""

from __future__ import annotations

import json

from pii_guard import blockmsg
from pii_guard.contract import EntityKind, ProxyDecision
from tests.fixtures import synthetic_de as s


def _decision(counts, reason="blocked: PERSON present (request-level)"):
    return ProxyDecision(action="block", masked_body=None, reason=reason, counts=counts)


def test_build_names_types_counts_and_says_not_sent():
    d = _decision({EntityKind.PERSON: 1, EntityKind.IBAN: 2})
    body = blockmsg.build(d)
    g = body["error"]["pii_guard"]
    assert g["blocked"] is True
    assert g["sent_to_api"] is False
    assert g["types"] == ["IBAN", "PERSON"]
    assert g["counts"] == {"PERSON": 1, "IBAN": 2}
    # The human-readable message says it was NOT sent and names the types.
    msg = body["error"]["message"]
    assert "NOT sent" in msg
    assert "PERSON" in msg and "IBAN" in msg


def test_build_has_no_approval_affordance():
    """A block is terminal: no review URL, no hashes, no nonce, no approve verb."""
    d = _decision({EntityKind.PERSON: 1})
    body = blockmsg.build(d)
    g = body["error"]["pii_guard"]
    assert "review_url" not in g
    assert "hashes" not in g
    blob = json.dumps(body, ensure_ascii=False).lower()
    for banned in ("review_url", "nonce", "/review", "pii-guard allow"):
        assert banned not in blob, banned
    # The message states the block is final and points at the real remedy.
    msg = body["error"]["message"]
    assert "final" in msg.lower()
    assert "PII_GUARD_MODE" in msg


def test_build_contains_no_raw_pii_substring():
    """Every fixture PII value must be ABSENT from the serialized block body."""
    d = _decision({EntityKind.PERSON: 1, EntityKind.SECRET: 1})
    body = blockmsg.build(d)
    blob = json.dumps(body, ensure_ascii=False)
    for case in s.ALL_CASES:
        assert case.value not in blob, case.name
    for val in (s.PERSON_NAME, s.PERSON_NAME_2, s.STREET_ADDRESS, s.EMAIL, s.PHONE_DE):
        assert val not in blob


def test_build_empty_counts_still_valid():
    d = _decision({}, reason="blocked: bulk/tabular PII source")
    body = blockmsg.build(d)
    g = body["error"]["pii_guard"]
    assert g["types"] == []
    assert g["reason"] == "blocked: bulk/tabular PII source"
