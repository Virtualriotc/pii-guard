"""W8 ABSOLUTE RECALL GUARDRAIL — no precision lever may drop a real detection.

This is the leak-regression for the whole W8 workstream. Every precision lever
(structural filter, deny-list, name boost, per-entity thresholds, context penalty)
is wired into `PresidioEngine.detect`. This test drives the REAL engine end-to-end
and proves that each synthetic PII type is STILL detected — through the full lever
stack, in the same context sentences the harness uses.

If any assertion here fails, a precision lever silently dropped a real PII
detection: that is a LEAK, not a precision win, and the lever must be backed off.
(This is the item Codex audit #2 specifically checks.)

No PII value is printed; assertions compare kinds/coverage, not values.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from pii_guard.config import Config
from pii_guard.contract import Detection, EntityKind
from pii_guard.masker import StatelessMasker
from pii_guard.walk import redact_json
from tests.fixtures import synthetic_de as fx

_KEY = b"\x07" * 32


@pytest.fixture(scope="module")
def engine():
    from pii_guard.engine import PresidioEngine

    return PresidioEngine()


def _block_body(engine, text: str) -> object:
    """Drive the REAL engine end-to-end through redact_json in strict mode."""
    body = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": text}]}
        ]
    }
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    return redact_json(raw, engine, StatelessMasker(), _KEY, replace(Config(), mode="strict"))


def _covers(det: Detection, text: str, value: str, kind: EntityKind) -> bool:
    """True if some span of `kind` overlaps the [value] region in `text`."""
    idx = text.index(value)
    v0, v1 = idx, idx + len(value)
    return any(
        sp.kind is kind and sp.start < v1 and v0 < sp.end for sp in det.spans
    )


# --- structured / checksummed types (must survive every lever) --------------

def test_iban_still_detected(engine):
    t = f"Die IBAN lautet {fx.IBAN_VALID} bitte."
    assert _covers(engine.detect(t, "de"), t, fx.IBAN_VALID, EntityKind.IBAN)


def test_tax_id_still_detected(engine):
    t = f"Die Steuer-IdNr ist {fx.DE_TAX_ID_VALID}."
    assert EntityKind.DE_TAX_ID in {sp.kind for sp in engine.detect(t, "de").spans}


def test_email_still_detected(engine):
    t = f"Bitte schreiben an {fx.EMAIL}."
    assert _covers(engine.detect(t, "de"), t, fx.EMAIL, EntityKind.EMAIL)


def test_phone_still_detected(engine):
    # PHONE floor was deliberately NOT raised (fixture scores 0.40) — recall check.
    t = f"Telefon: {fx.PHONE_DE}"
    assert EntityKind.PHONE in {sp.kind for sp in engine.detect(t, "de").spans}


def test_credit_card_still_detected(engine):
    t = f"Kartennummer: {fx.CREDIT_CARD_VALID}"
    assert EntityKind.CREDIT_CARD in {sp.kind for sp in engine.detect(t, "de").spans}


def test_bic_still_detected(engine):
    # BIC floor is 0.0 (real BIC scores 0.40) — must still surface.
    t = f"BIC: {fx.BIC}"
    assert EntityKind.BIC in {sp.kind for sp in engine.detect(t, "de").spans}


def test_vat_id_still_detected(engine):
    t = f"USt-IdNr: {fx.DE_VAT_ID}"
    assert EntityKind.DE_VAT_ID in {sp.kind for sp in engine.detect(t, "de").spans}


# --- open-class: a real PERSON name must survive the whole lever stack -------

def test_person_name_still_detected(engine):
    t = f"Der Kunde heisst {fx.PERSON_NAME} und ist zufrieden."
    assert _covers(engine.detect(t, "de"), t, fx.PERSON_NAME, EntityKind.PERSON)


def test_second_person_name_still_detected(engine):
    t = f"Ansprechpartner ist {fx.PERSON_NAME_2}."
    assert _covers(engine.detect(t, "de"), t, fx.PERSON_NAME_2, EntityKind.PERSON)


def test_invented_name_absent_from_gazetteer_still_detected(engine):
    # RECALL GUARDRAIL for the name gazetteer: a name NOT in any list still flags.
    invented = "Quenzel Dornbirk"
    t = f"Der neue Kunde heisst {invented} aus der Region."
    det = engine.detect(t, "de")
    assert _covers(det, t, invented, EntityKind.PERSON), (
        "an invented name absent from the gazetteer was dropped — that is a leak"
    )


# --- secret: never suppressed, never thresholded (fail closed) ---------------

# KNOWN-SHAPE secrets (reserved prefix / PEM) must survive every precision lever.
# `high_entropy` (a prefix-less token in prose) is excluded: FIX 2 no longer
# hard-blocks a bare high-entropy token — it is shape-identical to a git SHA/UUID
# and only counts as a secret in a kv shape (covered in test_fix_entropy_not_hardblock).
_KNOWN_SHAPE_SECRETS = [c for c in fx.SECRET_CASES if c.name != "high_entropy"]


@pytest.mark.parametrize("case", _KNOWN_SHAPE_SECRETS, ids=[c.name for c in _KNOWN_SHAPE_SECRETS])
def test_secret_still_detected(engine, case):
    t = f"Der Token ist {case.value} in der Konfiguration."
    det = engine.detect(t, "de")
    assert det.has_secret, f"{case.name}: SECRET dropped by a precision lever = leak"


# --- name in a code context: the context penalty must not drop a real name ---

def test_real_name_in_code_context_survives(engine):
    # 'class'/'def' cues present, but a real name must still be caught.
    t = f"def notify(): benachrichtige {fx.PERSON_NAME} sofort"
    det = engine.detect(t, "de")
    assert _covers(det, t, fx.PERSON_NAME, EntityKind.PERSON), (
        "context penalty dropped a real name in a code context — leak"
    )


# --- CRITICAL A/B/C: disguised-name recall holes (real Claude Code payloads) --
# These are the W8 precision-lever leaks TWO audits flagged: the structural filter
# and the deny-list were DROPPING real names on the most common CC payload shapes
# (First.Last, name-in-path, single-token first name). Each must BLOCK end-to-end.


@pytest.mark.parametrize(
    "name_text,person_value",
    [
        ("Kontakt: Klara.Vogelsang bitte.", "Klara.Vogelsang"),  # CRITICAL A dotted
        ("drwxr-xr-x /home/Erika.Mustermann/Documents", "Erika.Mustermann"),  # CRITICAL B path
        ("/var/data/Koch.Weber/report.pdf", "Koch.Weber"),  # CRITICAL B path
        ("Hallo Max, wie geht es dir?", "Max"),  # CRITICAL C builtin collision
        ("Bitte Max kontaktieren.", "Max"),  # CRITICAL C builtin collision
    ],
)
def test_disguised_name_still_detected(engine, name_text, person_value):
    det = engine.detect(name_text, "de")
    assert _covers(det, name_text, person_value, EntityKind.PERSON), (
        f"disguised name {person_value!r} dropped by a precision lever — leak"
    )


@pytest.mark.parametrize(
    "name_text,person_value",
    [
        ("Kontakt: Klara.Vogelsang bitte.", "Klara.Vogelsang"),
        ("drwxr-xr-x /home/Erika.Mustermann/Documents", "Erika.Mustermann"),
        ("/var/data/Koch.Weber/report.pdf", "Koch.Weber"),
        ("Hallo Max, wie geht es dir?", "Max"),
        ("Bitte Max kontaktieren.", "Max"),
    ],
)
def test_disguised_name_blocks_end_to_end(engine, name_text, person_value):
    d = _block_body(engine, name_text)
    assert d.action == "block", (
        f"disguised name {person_value!r} was FORWARDED to the API — recall leak"
    )
    assert d.masked_body is None


# --- RESIDUAL LEAK (W8): all-lowercase snake/dotted/hyphen personal names -----
# The confirmed residual leak: a lowercase snake/dotted personal name is shape-
# identical to a code identifier (`klara_vogelsang` vs `set_defaults`), so the
# structural pre-filter used to drop it. Fix: gazetteer-segment recognition boosts
# a known-name snake/dotted token over the PERSON floor, and the structural filter
# keeps a high-confidence identifier-overlap span (STRUCTURAL_KEEP_THRESHOLD). Each
# must BLOCK end-to-end (raw absent). `klara-vogelsang` inside a sentence is the
# HONEST exception: GLiNER emits no span for it at all, so no filter can recover
# it — it is a model recall hole, not a filter bug, and is asserted separately.


@pytest.mark.parametrize(
    "name_text,person_value",
    [
        ("an klara_vogelsang senden", "klara_vogelsang"),  # THE reproduction
        ("Kontakt: klara.vogelsang bitte.", "klara.vogelsang"),  # dotted lowercase
        ("bitte klara anrufen", "klara"),  # bare lowercase first name (gazetteer)
        ("Kontakt: Klara.Vogelsang bitte.", "Klara.Vogelsang"),  # already passing
    ],
)
def test_lowercase_snake_name_blocks_end_to_end(engine, name_text, person_value):
    d = _block_body(engine, name_text)
    assert d.action == "block", (
        f"lowercase name {person_value!r} was FORWARDED to the API — residual leak"
    )
    assert d.masked_body is None


@pytest.mark.parametrize(
    "name_text,person_value",
    [
        ("an erik_donner senden", "erik_donner"),  # novel snake, not in gazetteer
        ("Kontakt: nadia.quinteros bitte", "nadia.quinteros"),  # novel dotted
    ],
)
def test_novel_lowercase_name_blocks_end_to_end(engine, name_text, person_value):
    # A NOVEL lowercase snake/dotted name (segments NOT in any gazetteer) still
    # blocks: GLiNER scores it 0.89-0.99, above STRUCTURAL_KEEP_THRESHOLD, so the
    # structural confidence gate keeps it. This proves the fix is not just a
    # gazetteer lookup — a name absent from every list survives on model score.
    d = _block_body(engine, name_text)
    assert d.action == "block", (
        f"novel lowercase name {person_value!r} was FORWARDED — residual leak"
    )
    assert d.masked_body is None


@pytest.mark.xfail(
    reason="GLiNER emits NO span for a hyphen-joined lowercase name inside a "
    "sentence ('an klara-vogelsang senden' -> []); no post-filter can recover a "
    "detection the model never produced. Model recall hole, not a filter bug.",
    strict=True,
)
def test_lowercase_hyphen_name_is_a_known_model_recall_hole(engine):
    d = _block_body(engine, "an klara-vogelsang senden")
    assert d.action == "block"


# --- ANTI-DISABLE GUARD: a genuine code identifier must NOT block -------------
# Proves the confidence gate did not just switch the structural filter off: a real
# code identifier (a call / a CamelCase.enum) must still be forwarded, not blocked.


@pytest.mark.parametrize(
    "code_text",
    [
        "a.set_defaults() aufrufen",  # snake-case call
        "EntityKind.PERSON verwenden",  # CamelCase.enum access
    ],
)
def test_code_identifier_does_not_block(engine, code_text):
    d = _block_body(engine, code_text)
    assert d.action == "forward", (
        f"code identifier in {code_text!r} was BLOCKED — the structural filter is "
        f"over-firing (precision regression / filter effectively disabled)"
    )
