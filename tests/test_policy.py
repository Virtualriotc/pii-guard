"""W3 Step 4b — STRICT / standard policy (the certainty core).

`decide(signals, config)` turns aggregated detection signals into a
forward/block decision:

  STRICT (default):
    - PERSON / LOCATION / ORG / ADDRESS present  -> BLOCK (never masked)
    - SECRET present                             -> BLOCK
    - bulk source (CSV/TSV or JSON-array >= bulk_min_records PII rows,
      OR >= high_risk_min_bytes with ANY PII, OR base64 decoding to PII) -> BLOCK
    - only mask-class (IBAN/EMAIL/PHONE/DE_TAX_ID/...) in short normal text -> FORWARD (mask)

  STANDARD (PII_GUARD_MODE=standard):
    - open-class kinds -> FORWARD (masked, not blocked)
    - SECRET + bulk    -> still BLOCK

Block reasons name the TYPE + location, never the raw value.
"""

from __future__ import annotations

from dataclasses import replace

from pii_guard.config import Config
from pii_guard.contract import EntityKind
from pii_guard.policy import PolicySignals, decide


def _sig(**kw) -> PolicySignals:
    base = dict(
        kinds=frozenset(),
        bulk=False,
        high_risk_bytes=False,
        base64_pii=False,
    )
    base.update(kw)
    return PolicySignals(**base)  # type: ignore[arg-type]


def _strict() -> Config:
    return replace(Config(), mode="strict")


def _standard() -> Config:
    return replace(Config(), mode="standard")


# --- STRICT: open-class -> block ------------------------------------------

def test_strict_person_blocks():
    d = decide(_sig(kinds=frozenset({EntityKind.PERSON})), _strict())
    assert d.action == "block"
    assert "PERSON" in d.reason


def test_strict_location_org_address_block():
    for kind in (EntityKind.LOCATION, EntityKind.ORG, EntityKind.ADDRESS):
        d = decide(_sig(kinds=frozenset({kind})), _strict())
        assert d.action == "block", kind
        assert kind.value in d.reason


def test_strict_secret_blocks():
    d = decide(_sig(kinds=frozenset({EntityKind.SECRET})), _strict())
    assert d.action == "block"
    assert "SECRET" in d.reason


# --- STRICT: bulk / high-risk / base64 -> block ---------------------------

def test_strict_bulk_records_block():
    d = decide(_sig(kinds=frozenset({EntityKind.IBAN}), bulk=True), _strict())
    assert d.action == "block"
    assert "bulk" in d.reason.lower()


def test_strict_high_risk_bytes_block():
    d = decide(_sig(kinds=frozenset({EntityKind.EMAIL}), high_risk_bytes=True), _strict())
    assert d.action == "block"


def test_strict_base64_pii_block():
    d = decide(_sig(kinds=frozenset({EntityKind.IBAN}), base64_pii=True), _strict())
    assert d.action == "block"


# --- STRICT: lone mask-class -> forward -----------------------------------

def test_strict_lone_iban_masks():
    d = decide(_sig(kinds=frozenset({EntityKind.IBAN})), _strict())
    assert d.action == "forward"


def test_strict_lone_email_phone_taxid_mask():
    for kind in (EntityKind.EMAIL, EntityKind.PHONE, EntityKind.DE_TAX_ID):
        d = decide(_sig(kinds=frozenset({kind})), _strict())
        assert d.action == "forward", kind


def test_strict_no_pii_forwards():
    d = decide(_sig(), _strict())
    assert d.action == "forward"


# --- STANDARD: open-class masked, secrets+bulk still block ----------------

def test_standard_person_forwards():
    d = decide(_sig(kinds=frozenset({EntityKind.PERSON})), _standard())
    assert d.action == "forward"


def test_standard_secret_still_blocks():
    d = decide(_sig(kinds=frozenset({EntityKind.SECRET})), _standard())
    assert d.action == "block"


def test_standard_bulk_still_blocks():
    d = decide(_sig(kinds=frozenset({EntityKind.PERSON}), bulk=True), _standard())
    assert d.action == "block"


def test_standard_high_risk_bytes_still_blocks():
    d = decide(_sig(kinds=frozenset({EntityKind.EMAIL}), high_risk_bytes=True), _standard())
    assert d.action == "block"


# --- DEFAULT preset is STANDARD (owner decision) --------------------------

def test_default_config_mode_is_standard():
    # A bare Config (no PII_GUARD_MODE, no override) resolves to `standard`.
    assert Config().resolved_mode() == "standard"


def test_default_config_masks_open_class():
    # The crux of the owner decision: with the DEFAULT config an open-class name
    # is FORWARDED (masked downstream), not blocked. Only SECRET/bulk force a block.
    d = decide(_sig(kinds=frozenset({EntityKind.PERSON})), Config())
    assert d.action == "forward"


def test_default_config_secret_and_bulk_still_block():
    assert decide(_sig(kinds=frozenset({EntityKind.SECRET})), Config()).action == "block"
    assert decide(
        _sig(kinds=frozenset({EntityKind.PERSON}), bulk=True), Config()
    ).action == "block"


# --- reason never carries a raw value -------------------------------------

def test_block_reason_has_no_raw_value():
    d = decide(_sig(kinds=frozenset({EntityKind.PERSON})), _strict())
    # reason names the type only; there is no value to leak in signals anyway
    assert d.reason and "PERSON" in d.reason
