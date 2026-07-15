"""W2 Step 3 tests — secrets layer (EntityKind.SECRET).

Secrets are false-negative-weighted: a real credential slipping through is far
worse than a spurious hit, so recall is the priority. But precision still has a
floor: a normal sentence (English or German) must NOT be flagged as a secret,
or the guard would block everything.

Every secret is tested in all three serialized shapes (raw / dotenv / nested
JSON string). No secret value is ever printed.
"""

from __future__ import annotations

import json

import pytest

from pii_guard.contract import EntityKind
from tests.fixtures import synthetic_de as fx


@pytest.fixture(scope="module")
def engine():
    from pii_guard.engine import PresidioEngine

    return PresidioEngine()


def _has_secret_covering(det, text: str, value: str) -> bool:
    """True if a SECRET span overlaps the region where `value` sits in `text`.

    Handles the nested-JSON shape: a value with real newlines is stored in the
    JSON string with escaped newlines, so we also try the JSON-serialized form
    (json.dumps drops the surrounding quotes to get the inner bytes).
    """
    idx = text.find(value)
    if idx < 0:
        serialized = json.dumps(value)[1:-1]  # escaped form, quotes stripped
        idx = text.find(serialized)
        if idx < 0:
            return False
        v_start, v_end = idx, idx + len(serialized)
        for span in det.spans:
            if span.kind == EntityKind.SECRET and span.start < v_end and v_start < span.end:
                return True
        return False
    v_start, v_end = idx, idx + len(value)
    for span in det.spans:
        if span.kind != EntityKind.SECRET:
            continue
        # overlap between [span.start,span.end) and [v_start,v_end)
        if span.start < v_end and v_start < span.end:
            return True
    return False


# A raw (context-free) sentence carries no credential SHAPE for `high_entropy`
# (a prefix-less token in prose) — under FIX 2 that no longer hard-blocks (it is
# indistinguishable from a git SHA / UUID). The KNOWN-SHAPE cases (reserved
# prefix / PEM) still surface raw; high_entropy is only caught in a kv shape
# (dotenv / JSON) below.
_KNOWN_SHAPE_CASES = tuple(c for c in fx.SECRET_CASES if c.name != "high_entropy")


@pytest.mark.parametrize("case", _KNOWN_SHAPE_CASES, ids=[c.name for c in _KNOWN_SHAPE_CASES])
def test_secret_detected_raw(engine, case):
    text = fx.raw(case)
    det = engine.detect(text, language="de")
    assert det.has_secret, f"{case.name}: no SECRET at all (raw shape)"
    assert _has_secret_covering(det, text, case.value), f"{case.name}: raw miss"


@pytest.mark.parametrize("case", fx.SECRET_CASES, ids=[c.name for c in fx.SECRET_CASES])
def test_secret_detected_dotenv(engine, case):
    text = fx.dotenv(case)
    det = engine.detect(text, language="de")
    assert _has_secret_covering(det, text, case.value), f"{case.name}: dotenv miss"


@pytest.mark.parametrize("case", fx.SECRET_CASES, ids=[c.name for c in fx.SECRET_CASES])
def test_secret_detected_nested_json_string(engine, case):
    # The JSON-quote trap: value inside a "key":"value" pair in a JSON *string*.
    text = fx.nested_json_string(case)
    det = engine.detect(text, language="de")
    assert _has_secret_covering(det, text, case.value), f"{case.name}: nested miss"


def test_high_entropy_token_flagged(engine):
    # 40-char random token, no known prefix -> entropy layer must catch it.
    text = f"token={fx.SECRET_HIGH_ENTROPY}"
    det = engine.detect(text, language="de")
    assert _has_secret_covering(det, text, fx.SECRET_HIGH_ENTROPY)


# --------------------------------------------------------------------------
# Precision floor — ordinary prose must NOT be flagged as a secret
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sentence",
    [
        "The quick brown fox jumps over the lazy dog near the river.",
        "Bitte senden Sie mir die Unterlagen bis Freitag zu, vielen Dank.",
        "We deployed the new feature to staging and monitored the logs.",
        "Der Termin fuer die Installation der Solaranlage ist naechste Woche.",
        "Please review the pull request and leave your comments by tomorrow.",
    ],
)
def test_normal_sentence_not_flagged_as_secret(engine, sentence):
    det = engine.detect(sentence, language="de")
    assert not det.has_secret, f"false positive SECRET in: {sentence!r}"


def test_common_words_not_secret(engine):
    # Long-ish but low-entropy natural words must not trip the entropy detector.
    det = engine.detect("configuration deployment infrastructure documentation", language="de")
    assert not det.has_secret


def test_hex_hash_not_secret_by_default(engine):
    # FIX 2: a 64-char hex string (sha256/git-object-shaped) is high entropy but
    # NOT a credential shape -> must NOT hard-block as SECRET by default. Blocking
    # a request over a hash/digest is exactly what nuked real traffic in dogfood.
    blob = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
    det = engine.detect(f"digest: {blob}", language="de")
    assert not det.has_secret, "a bare hex digest was hard-blocked as SECRET"
