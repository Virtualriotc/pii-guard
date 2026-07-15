"""W8 Step 4 — per-entity score thresholds (post-filter, config-driven).

Presidio has one global threshold; we want per-kind floors: raise PERSON (real
German names score ~0.998, so a 0.5 floor kills the low-confidence FP tail while
keeping every real name), keep the checksummed + EMAIL kinds LOW (they are
near-100% precision already and some real fixtures score as low as 0.05, e.g.
DE_PLZ — a high floor there would DROP a real detection = a leak).

Recall guardrails (each an explicit test):
  * SECRET is NEVER thresholded away (fail closed — a secret always survives).
  * The threshold for each kind sits at or below the LOWEST real-fixture score
    for that kind (so no real detection is dropped).
  * A PERSON at the real-name confidence (~0.99) always passes the PERSON floor.
"""

from __future__ import annotations

from pii_guard.contract import Detection, EntityKind, Span
from pii_guard.thresholds import DEFAULT_THRESHOLDS, apply_thresholds, threshold_for


def _span(kind: EntityKind, score: float, text: str = "x") -> Span:
    return Span(kind=kind, start=0, end=len(text), score=score, text=text)


# --- config / floors -------------------------------------------------------

def test_person_threshold_raised_but_below_real_name_score():
    th = threshold_for(EntityKind.PERSON)
    assert th > 0.35  # raised above the GLiNER default
    assert th <= 0.99  # but a real German name (~0.998) still passes


def test_checksummed_and_email_kept_low():
    for kind in (
        EntityKind.IBAN,
        EntityKind.EMAIL,
        EntityKind.DE_TAX_ID,
        EntityKind.CREDIT_CARD,
    ):
        assert threshold_for(kind) <= 0.4


def test_phone_not_raised_above_engine_recall_floor():
    # Our engine scores the fixture phone at 0.40; the PHONE floor must be <= 0.40
    # or a real phone is dropped (a leak). Documented back-off vs the SOTA 0.8.
    assert threshold_for(EntityKind.PHONE) <= 0.40


def test_low_score_structured_floors_protect_recall():
    # DE_PLZ real fixture scores ~0.05; the floor must not exceed it.
    assert threshold_for(EntityKind.DE_PLZ) <= 0.05


# --- applying thresholds ---------------------------------------------------

def test_drops_person_below_threshold():
    det = Detection(spans=(_span(EntityKind.PERSON, 0.40, "Kunde"),))
    out = apply_thresholds(det)
    assert not out.spans  # 0.40 < PERSON floor -> dropped


def test_keeps_person_at_real_name_score():
    det = Detection(spans=(_span(EntityKind.PERSON, 0.99, "Klara Vogelsang"),))
    out = apply_thresholds(det)
    assert out.spans and out.spans[0].text == "Klara Vogelsang"


def test_never_drops_secret_below_threshold():
    # A SECRET with any score must survive (fail closed).
    det = Detection(spans=(_span(EntityKind.SECRET, 0.10, "ghp_xxx"),))
    out = apply_thresholds(det)
    assert out.spans and out.spans[0].kind is EntityKind.SECRET


def test_keeps_low_score_plz():
    det = Detection(spans=(_span(EntityKind.DE_PLZ, 0.05, "10115"),))
    out = apply_thresholds(det)
    assert out.spans  # low floor keeps the real PLZ


def test_preserves_degraded_flag():
    det = Detection(spans=(_span(EntityKind.PERSON, 0.40),), degraded=True)
    out = apply_thresholds(det)
    assert out.degraded is True  # fail-closed state must survive the filter


def test_config_override_thresholds():
    # A caller can pass custom thresholds (calibrated on real logs later).
    det = Detection(spans=(_span(EntityKind.PERSON, 0.60, "Kunde"),))
    strict = {EntityKind.PERSON: 0.75}
    assert not apply_thresholds(det, strict).spans
    loose = {EntityKind.PERSON: 0.50}
    assert apply_thresholds(det, loose).spans


def test_default_thresholds_cover_all_kinds():
    # Every EntityKind must have a floor (unknown kind -> 0.0 = never dropped).
    for kind in EntityKind:
        assert threshold_for(kind) >= 0.0
        # SECRET floor is 0.0 (never thresholded).
    assert DEFAULT_THRESHOLDS[EntityKind.SECRET] == 0.0
