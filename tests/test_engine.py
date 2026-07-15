"""W2 Step 1 tests — detection engine over the synthetic_de corpus.

The engine is warm-loaded once (module-scoped fixture) because model load is
slow; every test reuses that single instance. Assertions are honest about the
two layers:

  * Layer 1 (regex + checksum): deterministic. A checksum-INVALID value must NOT
    be detected as its structured kind. This is the near-100% guarantee.
  * Layer 2 (NER): recall-tuned, not exact. We assert the fixture PERSON is
    found *somewhere*, not that no other span exists.

No PII value is ever printed; assertions compare kinds/offsets, not values.
"""

from __future__ import annotations

import pytest

from pii_guard.contract import Detection, EntityKind
from tests.fixtures import synthetic_de as fx


@pytest.fixture(scope="module")
def engine():
    from pii_guard.engine import PresidioEngine

    return PresidioEngine()


def _kinds(det: Detection) -> set[EntityKind]:
    return {span.kind for span in det.spans}


def _find_value(det: Detection, text: str, value: str) -> bool:
    """True if any span's [start:end) exactly covers `value` inside `text`."""
    return any(text[span.start : span.end] == value for span in det.spans)


# --------------------------------------------------------------------------
# Layer 1 — structured, checksummed (the deterministic guarantee)
# --------------------------------------------------------------------------

def test_valid_iban_detected(engine):
    text = f"Die IBAN lautet {fx.IBAN_VALID}."
    det = engine.detect(text, language="de")
    assert EntityKind.IBAN in _kinds(det)
    assert _find_value(det, text, fx.IBAN_VALID)


def test_invalid_iban_not_detected(engine):
    # Wrong check digits: mod-97 must reject it -> NOT an IBAN span.
    text = f"Die IBAN lautet {fx.IBAN_INVALID}."
    det = engine.detect(text, language="de")
    assert not any(
        span.kind == EntityKind.IBAN and text[span.start : span.end] == fx.IBAN_INVALID
        for span in det.spans
    )


def test_valid_tax_id_detected(engine):
    text = f"Die Steuer-IdNr ist {fx.DE_TAX_ID_VALID}."
    det = engine.detect(text, language="de")
    assert EntityKind.DE_TAX_ID in _kinds(det)


def test_invalid_tax_id_not_detected(engine):
    # ISO 7064 MOD 11,10 must reject the bad check digit.
    text = f"Die Steuer-IdNr ist {fx.DE_TAX_ID_INVALID}."
    det = engine.detect(text, language="de")
    assert not any(
        span.kind == EntityKind.DE_TAX_ID
        and text[span.start : span.end] == fx.DE_TAX_ID_INVALID
        for span in det.spans
    )


def test_valid_credit_card_detected(engine):
    text = f"Kartennummer: {fx.CREDIT_CARD_VALID}"
    det = engine.detect(text, language="de")
    assert EntityKind.CREDIT_CARD in _kinds(det)


def test_invalid_credit_card_not_detected(engine):
    text = f"Kartennummer: {fx.CREDIT_CARD_INVALID}"
    det = engine.detect(text, language="de")
    assert not any(
        span.kind == EntityKind.CREDIT_CARD
        and text[span.start : span.end] == fx.CREDIT_CARD_INVALID
        for span in det.spans
    )


def test_email_detected(engine):
    text = f"Bitte schreiben an {fx.EMAIL}."
    det = engine.detect(text, language="de")
    assert EntityKind.EMAIL in _kinds(det)
    assert _find_value(det, text, fx.EMAIL)


def test_phone_detected(engine):
    text = f"Telefon: {fx.PHONE_DE}"
    det = engine.detect(text, language="de")
    assert EntityKind.PHONE in _kinds(det)


# --------------------------------------------------------------------------
# Layer 2 — German NER (recall-tuned, not exact)
# --------------------------------------------------------------------------

def test_person_detected(engine):
    # Recall target: the fixture name must be caught as PERSON.
    text = f"Der Kunde heisst {fx.PERSON_NAME} und ist sehr zufrieden."
    det = engine.detect(text, language="de")
    assert EntityKind.PERSON in _kinds(det), "PERSON not detected by NER layer"


def test_location_detected(engine):
    # A clear city mention should surface as LOCATION (recall, not exactness).
    text = "Der Kunde wohnt in Berlin und arbeitet in Muenchen."
    det = engine.detect(text, language="de")
    assert EntityKind.LOCATION in _kinds(det)


# --------------------------------------------------------------------------
# Serialized shapes — the redaction-leak regression demands all three
# --------------------------------------------------------------------------

@pytest.mark.parametrize("case", [c for c in fx.CASES if c.checksum_valid is True])
def test_valid_checksummed_across_shapes(engine, case):
    """Every checksum-valid structured id is detected in raw / dotenv / nested."""
    for shape in (fx.raw(case), fx.dotenv(case), fx.nested_json_string(case)):
        det = engine.detect(shape, language="de")
        kinds = {k.value for k in _kinds(det)}
        assert case.kind in kinds, f"{case.name}: {case.kind} missing in a shape"


@pytest.mark.parametrize("case", [c for c in fx.CASES if c.checksum_valid is False])
def test_invalid_checksummed_across_shapes(engine, case):
    """A checksum-INVALID value is never emitted as its structured kind."""
    for shape in (fx.raw(case), fx.dotenv(case), fx.nested_json_string(case)):
        det = engine.detect(shape, language="de")
        assert not any(
            span.kind.value == case.kind
            and shape[span.start : span.end] == case.value
            for span in det.spans
        ), f"{case.name}: invalid value wrongly detected in a shape"


def test_detect_returns_detection_type(engine):
    det = engine.detect("harmloser text ohne pii", language="de")
    assert isinstance(det, Detection)
    assert isinstance(det.spans, tuple)


def test_spans_have_valid_offsets(engine):
    text = f"IBAN {fx.IBAN_VALID} und Email {fx.EMAIL}"
    det = engine.detect(text, language="de")
    for span in det.spans:
        assert 0 <= span.start < span.end <= len(text)
        assert text[span.start : span.end] == span.text
        assert 0.0 <= span.score <= 1.0
