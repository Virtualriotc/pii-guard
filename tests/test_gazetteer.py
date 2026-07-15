"""W8 Step 3 — gazetteers: deny-list SUPPRESS + name-list BOOST (never gate).

Two independent mechanisms:

  (a) DENY-list suppress: an OPEN-CLASS span whose text EXACTLY matches a known
      non-PII token (Python keyword/builtin, product/model/library name, or a
      harness-ranked top FP token) is dropped. Exact-match only, so a real name
      that merely CONTAINS a deny word is not affected.

  (b) NAME gazetteer BOOST ONLY: a PERSON span whose text is a known German name
      gets its confidence RAISED. Membership is NEVER required — a name absent
      from the gazetteer must still flag (that is the recall guardrail; a leak
      otherwise).

Recall guardrails (each an explicit test):
  * SECRET / structured spans are NEVER deny-suppressed.
  * An invented name absent from the name gazetteer is STILL detected + boostable
    to no worse than its original score.
  * The deny-list is exact-match, case-insensitive on the whole span only.
"""

from __future__ import annotations

from pii_guard.contract import Detection, EntityKind, Span
from pii_guard.engine.gazetteer import (
    boost_names,
    is_denied,
    is_known_name,
    strip_denylist_noise,
)


def _span(kind: EntityKind, text: str, start: int = 0, score: float = 0.5) -> Span:
    return Span(kind=kind, start=start, end=start + len(text), score=score, text=text)


def _texts(det: Detection) -> set[str]:
    return {sp.text for sp in det.spans}


# --- deny-list membership --------------------------------------------------

def test_python_keywords_and_builtins_denied():
    # Builtins/keywords that do NOT collide with a real name are still denied.
    # (`list`/`max` were REMOVED here — they are real surnames/first names: List,
    # Max. See test_name_colliding_builtins_not_denied below — CRITICAL C recall.)
    for tok in ("class", "def", "import", "self", "None", "print", "len", "dict"):
        assert is_denied(tok), tok


def test_name_colliding_builtins_not_denied():
    # CRITICAL C: a builtin/keyword that is ALSO a real name must NEVER be denied
    # (it would drop the name -> forward it to the API). `Max` -> max(), `List` ->
    # list(). The gazetteer guard + build-time subtraction keep them detectable.
    for tok in ("Max", "max", "List", "list"):
        assert not is_denied(tok), tok


def test_product_and_model_names_denied():
    for tok in ("Claude", "GPT", "GLiNER", "Presidio", "Python", "Code"):
        assert is_denied(tok), tok


def test_harness_top_fp_tokens_denied():
    for tok in ("human", "user", "caller", "model", "guard", "nonce", "name"):
        assert is_denied(tok), tok


def test_deny_is_case_insensitive_full_string():
    assert is_denied("CLAUDE")
    assert is_denied("claude")
    # A real name that merely CONTAINS a deny word is NOT denied (exact-match).
    assert not is_denied("Claudia")
    assert not is_denied("Selfridge")


def test_invented_name_not_denied():
    assert not is_denied("Vogelsang")
    assert not is_denied("Bertram Hufnagel")


# --- deny-list suppression on detections -----------------------------------

def test_drops_person_span_matching_deny_word():
    t = "the human said hello"
    det = Detection(spans=(_span(EntityKind.PERSON, "human", 4, 0.9),))
    out = strip_denylist_noise(det, t)
    assert "human" not in _texts(out)


def test_keeps_real_person_span():
    t = "Klara Vogelsang said hello"
    det = Detection(spans=(_span(EntityKind.PERSON, "Klara Vogelsang", 0, 0.6),))
    out = strip_denylist_noise(det, t)
    assert "Klara Vogelsang" in _texts(out)


def test_never_deny_suppresses_secret():
    # A SECRET whose text happened to equal a deny word must still block.
    t = "class"
    det = Detection(spans=(_span(EntityKind.SECRET, "class", 0, 0.99),))
    out = strip_denylist_noise(det, t)
    assert "class" in _texts(out)


def test_never_deny_suppresses_structured():
    # An EMAIL that (absurdly) equals a deny word is structured -> keep.
    t = "model"
    det = Detection(spans=(_span(EntityKind.EMAIL, "model", 0, 0.9),))
    out = strip_denylist_noise(det, t)
    assert "model" in _texts(out)


# --- name gazetteer: BOOST only, never gate --------------------------------

def test_known_german_name_recognized():
    assert is_known_name("Michael")
    assert is_known_name("Klara")  # bundled/known German first name


def test_boost_raises_known_name_score_never_lowers():
    t = "Klara meldet sich"
    det = Detection(spans=(_span(EntityKind.PERSON, "Klara", 0, 0.40),))
    out = boost_names(det)
    boosted = next(sp for sp in out.spans if sp.text == "Klara")
    assert boosted.score >= 0.40  # never lowered


def test_boost_does_not_drop_unknown_name():
    # RECALL GUARDRAIL: an invented name absent from the gazetteer is STILL there
    # after boosting (boost never gates / never removes).
    t = "Zzyxxqwerty meldet sich"
    det = Detection(spans=(_span(EntityKind.PERSON, "Zzyxxqwerty", 0, 0.42),))
    out = boost_names(det)
    kept = next((sp for sp in out.spans if sp.text == "Zzyxxqwerty"), None)
    assert kept is not None, "unknown name dropped — that is a leak"
    assert kept.score >= 0.42  # score not lowered for an unknown name


def test_unknown_invented_name_is_not_known():
    assert not is_known_name("Zzyxxqwerty")


def test_boost_ignores_non_person_kinds():
    # Only PERSON is boosted; a LOCATION named "Berlin" is untouched.
    det = Detection(spans=(_span(EntityKind.LOCATION, "Berlin", 0, 0.5),))
    out = boost_names(det)
    assert next(sp for sp in out.spans if sp.text == "Berlin").score == 0.5
