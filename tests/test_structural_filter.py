"""W8 Step 2 — structural pre-filter (drop NER spans over code-shaped tokens).

The filter deterministically removes OPEN-CLASS (PERSON/LOCATION/ORG/ADDRESS) NER
spans that overlap a structural token — UUID / long-hex / base64 / URL /
filesystem-path / dotted-or-snake identifier. This is the highest-impact,
lowest-risk precision lever: those tokens are code, not names.

Recall guardrails (each an explicit test):
  * A SECRET span is NEVER dropped (a credential shaped like a token must block).
  * A structured/checksummed span (IBAN/EMAIL/PHONE/DE_TAX_ID/...) is NEVER
    dropped (it earned its place by regex+checksum; an email contains dots/@ and
    would otherwise look "identifier-shaped").
  * A real name ADJACENT to (not overlapping) a path/identifier still survives.
"""

from __future__ import annotations

from pii_guard.contract import Detection, EntityKind, Span
from pii_guard.engine.structural_filter import (
    strip_structural_noise,
    structural_spans,
)
from pii_guard.thresholds import STRUCTURAL_KEEP_THRESHOLD

_BELOW = STRUCTURAL_KEEP_THRESHOLD - 0.1  # a low-confidence identifier misfire
_ABOVE = min(1.0, STRUCTURAL_KEEP_THRESHOLD + 0.1)  # a confident detection


def _span(kind: EntityKind, text: str, start: int, score: float = 0.9) -> Span:
    return Span(kind=kind, start=start, end=start + len(text), score=score, text=text)


def _kinds_texts(det: Detection) -> set[tuple[EntityKind, str]]:
    return {(sp.kind, sp.text) for sp in det.spans}


# --- structural token detection -------------------------------------------

def test_detects_uuid():
    t = "run id 550e8400-e29b-41d4-a716-446655440000 done"
    spans = structural_spans(t)
    assert any(t[s:e] == "550e8400-e29b-41d4-a716-446655440000" for s, e in spans)


def test_detects_dotted_and_snake_identifiers():
    t = "call a.set_defaults and name.lower and my_var_name here"
    spans = structural_spans(t)
    got = {t[s:e] for s, e in spans}
    assert "a.set_defaults" in got
    assert "name.lower" in got
    assert "my_var_name" in got


def test_detects_path_url_hex_base64():
    t = (
        "see /Users/x/pii_guard/walk.py and https://api.example.com/v1 and "
        "0123456789abcdef0123456789abcdef and QUJDREVGR0hJSktMTU5PUFFSU1RVVldY"
    )
    spans = structural_spans(t)
    got = " ".join(t[s:e] for s, e in spans)
    assert "walk.py" in got or "/Users/x/pii_guard/walk.py" in got
    assert "https://api.example.com/v1" in got
    assert "0123456789abcdef0123456789abcdef" in got


# --- dropping open-class NER spans over structural tokens -------------------

def test_drops_low_confidence_person_over_code_dotted_identifier():
    # RESIDUAL-LEAK FIX: a dotted identifier is shape-identical to a snake name, so
    # the drop is now CONFIDENCE-GATED. A LOW-confidence PERSON misfire over
    # `a.set_defaults` (below the keep threshold) is still DROPPED.
    t = "a.set_defaults(func=_cmd_allow)"
    det = Detection(spans=(_span(EntityKind.PERSON, "a.set_defaults", 0, score=_BELOW),))
    out = strip_structural_noise(det, t)
    assert not out.spans


def test_keeps_high_confidence_span_over_dotted_identifier():
    # RESIDUAL-LEAK FIX: a HIGH-confidence PERSON over a dotted/snake identifier
    # SURVIVES — a novel lowercase name (`erik_donner`) is shape-identical to code
    # and only the model's score separates them. Recall bias: keep -> block.
    t = "an erik_donner senden"
    det = Detection(spans=(_span(EntityKind.PERSON, "erik_donner", 3, score=_ABOVE),))
    out = strip_structural_noise(det, t)
    assert (EntityKind.PERSON, "erik_donner") in _kinds_texts(out)


def test_keeps_name_shaped_dotted_span():
    # RECALL FIX (CRITICAL A): `Klara.Vogelsang` matches the dotted-identifier
    # regex but every segment is a Title-case alphabetic word with no digits —
    # it is a disguised NAME, not code. It MUST survive (block), not be dropped.
    t = "Kontakt: Klara.Vogelsang bitte."
    det = Detection(spans=(_span(EntityKind.PERSON, "Klara.Vogelsang", 9),))
    out = strip_structural_noise(det, t)
    assert (EntityKind.PERSON, "Klara.Vogelsang") in _kinds_texts(out)


def test_keeps_name_shaped_snake_span():
    # RECALL FIX (CRITICAL A): `klara_vogelsang` under a name-ish context. A snake
    # identifier whose segments are alphabetic words with no digits and no trailing
    # `(`/`=` code marker is treated as a disguised name -> survive.
    t = "an klara_vogelsang senden"
    det = Detection(spans=(_span(EntityKind.PERSON, "klara_vogelsang", 3),))
    out = strip_structural_noise(det, t)
    assert (EntityKind.PERSON, "klara_vogelsang") in _kinds_texts(out)


def test_drops_low_confidence_code_enum_dotted_identifier():
    # `EntityKind.PERSON` is a dotted code reference. When NER is NOT confident
    # (below the keep threshold), it is DROPPED. (A high-confidence dotted span is
    # kept by design — see test_keeps_high_confidence_span_over_dotted_identifier;
    # no clean score separation exists for this shape, so we bias to recall.)
    t = "the kind EntityKind.PERSON here"
    det = Detection(spans=(_span(EntityKind.PERSON, "EntityKind.PERSON", 9, score=_BELOW),))
    out = strip_structural_noise(det, t)
    assert not out.spans


def test_keeps_name_shaped_span_in_path():
    # RECALL FIX (CRITICAL B): a capitalized name segment inside a filesystem path
    # must SURVIVE. `/home/Erika.Mustermann/` — the name segment is Title-case.
    t = "drwxr-xr-x /home/Erika.Mustermann/Documents"
    idx = t.index("Erika.Mustermann")
    det = Detection(spans=(_span(EntityKind.PERSON, "Erika.Mustermann", idx),))
    out = strip_structural_noise(det, t)
    assert (EntityKind.PERSON, "Erika.Mustermann") in _kinds_texts(out)


def test_keeps_two_title_segments_name_in_path():
    # `/var/data/Koch.Weber/report.pdf` — `Koch.Weber` is two Title-case surnames.
    t = "/var/data/Koch.Weber/report.pdf"
    idx = t.index("Koch.Weber")
    det = Detection(spans=(_span(EntityKind.PERSON, "Koch.Weber", idx),))
    out = strip_structural_noise(det, t)
    assert (EntityKind.PERSON, "Koch.Weber") in _kinds_texts(out)


def test_pure_code_path_has_no_name_segment():
    # A pure code path (`/usr/lib/python3.11/site-packages`) has no Title-case
    # alphabetic-only segment, so even if NER hallucinated a PERSON over part of
    # it, the drop still applies (segments are lowercase / contain digits).
    t = "/usr/lib/python3.11/site-packages"
    det = Detection(spans=(_span(EntityKind.PERSON, "site-packages", t.index("site-packages")),))
    out = strip_structural_noise(det, t)
    assert not out.spans


def test_drops_org_over_model_id_regardless_of_score():
    # A model id (`claude-opus-4-8`) is provably NOT a human name -> UNAMBIGUOUS
    # class, dropped regardless of score (NOT confidence-gated). Even at max score.
    t = "the model claude-opus-4-8 is used"
    det = Detection(spans=(_span(EntityKind.ORG, "claude-opus-4-8", 10, score=1.0),))
    out = strip_structural_noise(det, t)
    assert not out.spans


def test_drops_person_over_uuid_regardless_of_score():
    # A UUID is provably non-name -> dropped regardless of score.
    t = "session 550e8400-e29b-41d4-a716-446655440000 started"
    uuid = "550e8400-e29b-41d4-a716-446655440000"
    det = Detection(spans=(_span(EntityKind.PERSON, uuid, t.index(uuid), score=1.0),))
    out = strip_structural_noise(det, t)
    assert not out.spans


def test_subsumes_protocol_noise_msg_id_regardless_of_score():
    # The old _is_protocol_noise coverage (msg_/toolu_) is an UNAMBIGUOUS structural
    # class (opaque ids are never names) -> dropped regardless of score.
    for tok in ("msg_01ABCdef", "toolu_9xYz"):
        t = f"id {tok} here"
        det = Detection(spans=(_span(EntityKind.PERSON, tok, t.index(tok), score=1.0),))
        assert not strip_structural_noise(det, t).spans


# --- recall guardrails: what must SURVIVE ---------------------------------

def test_keeps_real_name_adjacent_to_path():
    # "Klara Vogelsang" sits NEXT TO a path but does not overlap it -> keep.
    t = "Klara Vogelsang edited /Users/x/walk.py"
    det = Detection(spans=(_span(EntityKind.PERSON, "Klara Vogelsang", 0),))
    out = strip_structural_noise(det, t)
    assert (EntityKind.PERSON, "Klara Vogelsang") in _kinds_texts(out)


def test_never_drops_secret_even_if_token_shaped():
    # A secret is token-shaped by nature; it must NEVER be structurally dropped.
    t = "ghp_0123456789abcdefABCDEF0123456789abcd"
    det = Detection(spans=(_span(EntityKind.SECRET, t, 0, score=0.99),))
    out = strip_structural_noise(det, t)
    assert (EntityKind.SECRET, t) in _kinds_texts(out)


def test_never_drops_structured_email_with_dots():
    # An email is dotted/@-shaped; the structural filter must not touch it.
    t = "klara.vogelsang@example.de"
    det = Detection(spans=(_span(EntityKind.EMAIL, t, 0, score=0.85),))
    out = strip_structural_noise(det, t)
    assert (EntityKind.EMAIL, t) in _kinds_texts(out)


def test_never_drops_structured_iban():
    t = "DE09100100101234567890"
    det = Detection(spans=(_span(EntityKind.IBAN, t, 0, score=0.9),))
    out = strip_structural_noise(det, t)
    assert (EntityKind.IBAN, t) in _kinds_texts(out)


def test_plain_name_no_structural_token_survives():
    # No code token anywhere -> nothing dropped.
    t = "Der Kunde heisst Bertram Hufnagel."
    det = Detection(spans=(_span(EntityKind.PERSON, "Bertram Hufnagel", 17),))
    out = strip_structural_noise(det, t)
    assert (EntityKind.PERSON, "Bertram Hufnagel") in _kinds_texts(out)


def test_single_plain_word_is_not_structural():
    # A lone capitalized word is NOT a structural token (no dot/underscore/hex).
    assert not structural_spans("Berlin")
    assert not structural_spans("Klara Vogelsang wohnt hier")
