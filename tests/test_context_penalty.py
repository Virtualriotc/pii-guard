"""W8 Step 5 — negative-context penalty for open-class NER.

When a PERSON/ORG span sits near code cues (`import`, `class`, `def`, `function`,
`model`, `gpt`, `llama`, ...), it is far more likely a code identifier than a real
name. We SUBTRACT a fixed penalty from its score; combined with the Step 4
threshold, a low-confidence span in a code context is then dropped. High-
confidence real names (~0.998) survive the penalty because 0.998 - penalty is
still above the PERSON floor.

Recall guardrails (each an explicit test):
  * A real name in NORMAL prose (no code cue) is never penalized.
  * A high-confidence real name in a code context still clears the floor.
  * SECRET / structured kinds are never penalized.
"""

from __future__ import annotations

from pii_guard.contract import Detection, EntityKind, Span
from pii_guard.context_penalty import CODE_CUES, apply_context_penalty


def _span(kind: EntityKind, text: str, start: int, score: float) -> Span:
    return Span(kind=kind, start=start, end=start + len(text), score=score, text=text)


def _score_of(det: Detection, text: str) -> float | None:
    for sp in det.spans:
        if sp.text == text:
            return sp.score
    return None


# --- penalty applied in a code context -------------------------------------

def test_person_penalized_near_code_cue():
    t = "class Handler:  # the Handler model"
    det = Detection(spans=(_span(EntityKind.PERSON, "Handler", 6, 0.55),))
    out = apply_context_penalty(det, t)
    assert _score_of(out, "Handler") < 0.55


def test_org_penalized_near_code_cue():
    t = "import Foo as function"
    det = Detection(spans=(_span(EntityKind.ORG, "Foo", 7, 0.5),))
    out = apply_context_penalty(det, t)
    assert _score_of(out, "Foo") < 0.5


def test_penalty_pushes_low_conf_below_person_floor():
    # A 0.55 PERSON near a code cue, penalized, then thresholded, is dropped.
    from pii_guard.thresholds import apply_thresholds

    t = "def build_model(): return Model()"
    det = Detection(spans=(_span(EntityKind.PERSON, "Model", 26, 0.55),))
    penalized = apply_context_penalty(det, t)
    final = apply_thresholds(penalized)
    assert not any(sp.text == "Model" for sp in final.spans)


# --- recall guardrails -----------------------------------------------------

def test_real_name_in_prose_not_penalized():
    # No code cue anywhere -> score unchanged.
    t = "Der Kunde heisst Klara Vogelsang und ist zufrieden."
    det = Detection(spans=(_span(EntityKind.PERSON, "Klara Vogelsang", 17, 0.99),))
    out = apply_context_penalty(det, t)
    assert _score_of(out, "Klara Vogelsang") == 0.99


def test_high_conf_name_survives_penalty_and_floor():
    # Even in a code-ish context, a ~0.998 real name stays above the 0.5 floor.
    from pii_guard.thresholds import apply_thresholds

    t = "def notify(): send_to Klara Vogelsang now"  # 'def' is a cue
    det = Detection(spans=(_span(EntityKind.PERSON, "Klara Vogelsang", 21, 0.998),))
    penalized = apply_context_penalty(det, t)
    final = apply_thresholds(penalized)
    assert any(sp.text == "Klara Vogelsang" for sp in final.spans), "real name dropped = leak"


def test_secret_never_penalized():
    t = "import os; class Foo"
    det = Detection(spans=(_span(EntityKind.SECRET, "ghp_x", 0, 0.2),))
    out = apply_context_penalty(det, t)
    assert _score_of(out, "ghp_x") == 0.2


def test_structured_never_penalized():
    t = "class Config: iban = DE09100100101234567890"
    det = Detection(spans=(_span(EntityKind.IBAN, "DE09100100101234567890", 21, 0.4),))
    out = apply_context_penalty(det, t)
    assert _score_of(out, "DE09100100101234567890") == 0.4


def test_score_never_goes_negative():
    t = "class def import function model gpt"
    det = Detection(spans=(_span(EntityKind.PERSON, "def", 6, 0.1),))
    out = apply_context_penalty(det, t)
    assert out.spans[0].score >= 0.0


def test_preserves_degraded_flag():
    t = "class Foo"
    det = Detection(spans=(_span(EntityKind.PERSON, "Foo", 6, 0.5),), degraded=True)
    out = apply_context_penalty(det, t)
    assert out.degraded is True


def test_cues_include_expected_tokens():
    for c in ("import", "class", "def", "function", "model", "gpt", "llama"):
        assert c in CODE_CUES
