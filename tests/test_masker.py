"""W3 Step 2 — StatelessMasker.

`label_for(value, kind, key)` is a PURE function:
  - same value + same key -> same label (even from a fresh instance -> restart-proof);
  - different key -> different label;
  - shape is `TYPE_<base32-6>`.
`mask()` replaces detected spans with labels; a SECRET span forces a blocked
MaskResult whose reason names TYPE + offset and carries NO raw value.
No in-memory / on-disk value->label map exists.
"""

from __future__ import annotations

import re

from pii_guard.contract import Detection, EntityKind, Span
from pii_guard.masker import StatelessMasker

KEY_A = b"\x01" * 32
KEY_B = b"\x02" * 32

_LABEL_RE = re.compile(r"^[A-Z_]+_[A-Z2-7]{6}$")


def _span(kind: EntityKind, start: int, end: int, text: str) -> Span:
    return Span(kind=kind, start=start, end=end, score=0.99, text=text)


def test_label_is_pure_same_value_same_key():
    m1 = StatelessMasker()
    m2 = StatelessMasker()  # fresh instance == a restart
    a = m1.label_for("Klara Vogelsang", EntityKind.PERSON, KEY_A)
    b = m2.label_for("Klara Vogelsang", EntityKind.PERSON, KEY_A)
    assert a == b


def test_label_differs_by_key():
    m = StatelessMasker()
    a = m.label_for("Klara Vogelsang", EntityKind.PERSON, KEY_A)
    b = m.label_for("Klara Vogelsang", EntityKind.PERSON, KEY_B)
    assert a != b


def test_label_differs_by_value():
    m = StatelessMasker()
    a = m.label_for("Klara Vogelsang", EntityKind.PERSON, KEY_A)
    b = m.label_for("Bertram Hufnagel", EntityKind.PERSON, KEY_A)
    assert a != b


def test_label_shape():
    m = StatelessMasker()
    label = m.label_for("klara.vogelsang@example.de", EntityKind.EMAIL, KEY_A)
    assert label.startswith("EMAIL_")
    assert _LABEL_RE.match(label), label
    # 6 base32 chars after the type prefix
    assert len(label.split("_")[-1]) == 6


def test_mask_replaces_spans_with_labels():
    text = "Kunde Klara Vogelsang, IBAN DE09100100101234567890."
    iban = "DE09100100101234567890"
    det = Detection(
        spans=(
            _span(EntityKind.PERSON, 6, 21, "Klara Vogelsang"),
            _span(EntityKind.IBAN, text.index(iban), text.index(iban) + len(iban), iban),
        )
    )
    res = m = StatelessMasker().mask(text, det, KEY_A)
    assert res.blocked is False
    # raw values gone
    assert "Klara Vogelsang" not in res.text
    assert iban not in res.text
    # labels present
    assert "PERSON_" in res.text
    assert "IBAN_" in res.text
    assert res.counts.get(EntityKind.PERSON) == 1
    assert res.counts.get(EntityKind.IBAN) == 1


def test_mask_coreference_same_label_within_text():
    """Same value twice in one string -> identical label (coreference)."""
    text = "Klara Vogelsang und nochmal Klara Vogelsang"
    name = "Klara Vogelsang"
    i1 = 0
    i2 = text.index(name, 1)
    det = Detection(
        spans=(
            _span(EntityKind.PERSON, i1, i1 + len(name), name),
            _span(EntityKind.PERSON, i2, i2 + len(name), name),
        )
    )
    res = StatelessMasker().mask(text, det, KEY_A)
    labels = re.findall(r"PERSON_[A-Z2-7]{6}", res.text)
    assert len(labels) == 2
    assert labels[0] == labels[1]


def test_secret_span_blocks_with_reason_no_raw_value():
    secret = "AKIAIOSFODNN7EXAMPLE"
    text = f"export AWS_ACCESS_KEY_ID={secret}"
    start = text.index(secret)
    det = Detection(spans=(_span(EntityKind.SECRET, start, start + len(secret), secret),))
    res = StatelessMasker().mask(text, det, KEY_A)
    assert res.blocked is True
    assert res.block_reason is not None
    assert "SECRET" in res.block_reason
    assert str(start) in res.block_reason  # offset named
    # NO raw secret anywhere in the result
    assert secret not in res.block_reason
    assert secret not in (res.text or "")
    assert res.counts.get(EntityKind.SECRET) == 1


def test_overlapping_spans_right_to_left_no_corruption():
    """Replacement must not shift later offsets — apply right-to-left."""
    text = "A klara.vogelsang@example.de B DE09100100101234567890 C"
    email = "klara.vogelsang@example.de"
    iban = "DE09100100101234567890"
    det = Detection(
        spans=(
            _span(EntityKind.EMAIL, text.index(email), text.index(email) + len(email), email),
            _span(EntityKind.IBAN, text.index(iban), text.index(iban) + len(iban), iban),
        )
    )
    res = StatelessMasker().mask(text, det, KEY_A)
    assert email not in res.text and iban not in res.text
    assert res.text.startswith("A ") and res.text.endswith(" C")
