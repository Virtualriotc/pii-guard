"""Per-entity confidence thresholds — a precision post-filter (W8 Step 4).

Presidio exposes one global threshold; a gate wants a floor PER KIND. We drop a
span whose `score` is below its kind's floor. The floors are CALIBRATED on the
validation corpus (`tools/precision_eval.py` + the fixture scores in
`docs/precision-report.md`) to the lowest value that meets the precision goal
WITHOUT dropping any real detection.

Calibration (measured on this engine — NOT the SOTA doc's guesses):
  * PERSON — real German names score ~0.998; the FP tail after the deny-list sits
    at 0.31–0.41. Floor **0.5** kills the low-confidence tail and keeps every real
    name. This is the only meaningful raise.
  * PHONE — the fixture phone scores exactly **0.40** on this engine. The SOTA doc
    suggested PHONE≥0.8, but raising the floor above 0.40 would DROP a real phone
    = a leak. So PHONE stays at 0.35 (BACKED OFF vs SOTA to protect recall).
  * Checksummed + EMAIL (IBAN/EMAIL/DE_TAX_ID/CREDIT_CARD) score ~1.0 and are
    near-100% precision already → kept LOW (0.3); no reason to risk their recall.
  * DE_PLZ real fixture scores ~0.05, DE_VAT_ID/DE_ID_CARD ~0.5, BIC ~0.40 — each
    floor is set at/below the real score so no real structured id is dropped.
  * SECRET — floor **0.0**: a credential is NEVER thresholded away (fail closed).

Recall guardrail: every floor is <= the lowest observed real-fixture score for
that kind, so no lever here can drop a true positive.
"""

from __future__ import annotations

from pii_guard.contract import Detection, EntityKind, Span

# Per-kind score floors. A span with score < floor[kind] is dropped.
DEFAULT_THRESHOLDS: dict[EntityKind, float] = {
    # open-class NER — PERSON is the only meaningful raise (names score ~0.998).
    EntityKind.PERSON: 0.5,
    # LOCATION/ORG left at the GLiNER working threshold: the spec says raise
    # PERSON/PHONE only, and LOCATION recall (cities score 0.96–0.97) would still
    # survive a raise, but we hold to the instruction and let the structural +
    # deny + context levers carry LOCATION precision.
    EntityKind.LOCATION: 0.35,
    EntityKind.ORG: 0.35,
    # structured — kept LOW. Each floor <= the lowest real-fixture score so no
    # real id is dropped (DE_PLZ ~0.05 is the binding constraint).
    EntityKind.IBAN: 0.3,
    EntityKind.EMAIL: 0.3,
    EntityKind.DE_TAX_ID: 0.3,
    EntityKind.CREDIT_CARD: 0.3,
    # PHONE fixture = 0.40 on this engine -> floor must be <= 0.40 (BACKED OFF vs
    # the SOTA 0.8 suggestion, which would drop a real phone).
    EntityKind.PHONE: 0.35,
    EntityKind.DE_VAT_ID: 0.3,
    EntityKind.DE_ID_CARD: 0.3,
    EntityKind.DE_PLZ: 0.0,  # real PLZ scores ~0.05; do not threshold it away
    EntityKind.BIC: 0.0,     # real BIC scores 0.40 = its FP score; can't gate it
    EntityKind.ADDRESS: 0.3,
    # SECRET is NEVER thresholded (fail closed).
    EntityKind.SECRET: 0.0,
}


# Structural filter score gate (W8 residual leak fix). An OPEN-CLASS span that
# overlaps ONLY a dotted/snake/hyphen IDENTIFIER pattern (NOT a UUID/long-hex/
# base64/URL/path — those are provably non-name and drop regardless of score) is
# dropped ONLY when its GLiNER score is below this floor; at/above it, the span
# SURVIVES (blocks in strict). A real name and a code identifier are char-identical
# (`klara_vogelsang` vs `set_defaults`); only the model's score separates them.
#
# Calibrated on the REAL GLiNER engine (docs/precision-report.md). Observed:
#   * novel lowercase snake/dotted NAMES score 0.89-0.99 (min `erik_donner` 0.891)
#   * code-identifier FPs overlapping the identifier pattern range 0.32-0.95 —
#     there is NO clean separation (e.g. `EntityKind.PERSON` 0.93, `presidio_
#     analyzer` 0.87 sit inside the name band).
# Per the task's "no clean separation -> default to RECALL" directive we pick the
# LOWEST floor that keeps EVERY observed name shape: 0.85 (keeps `erik_donner`
# 0.891). Cost: +3 FP spans across 336 clean docs vs the old always-drop filter
# (the code FPs already-in-band). Lower FP than raising the floor and losing names.
STRUCTURAL_KEEP_THRESHOLD: float = 0.85


def threshold_for(
    kind: EntityKind, thresholds: dict[EntityKind, float] | None = None
) -> float:
    """The score floor for `kind` (0.0 if unknown → never dropped)."""
    table = thresholds or DEFAULT_THRESHOLDS
    return table.get(kind, 0.0)


def apply_thresholds(
    det: Detection, thresholds: dict[EntityKind, float] | None = None
) -> Detection:
    """Drop spans below their kind's floor. SECRET always survives (floor 0.0).

    Preserves `degraded` (fail-closed state must not be lost by this filter).
    """
    if not det.spans:
        return det
    table = thresholds or DEFAULT_THRESHOLDS
    kept = tuple(
        sp
        for sp in det.spans
        if sp.kind is EntityKind.SECRET or sp.score >= table.get(sp.kind, 0.0)
    )
    if len(kept) == len(det.spans):
        return det
    return Detection(spans=kept, degraded=det.degraded)
