"""A FAKE detection engine for W3 tests (no dependency on the real W2 engine).

Implements the `Engine` protocol: `detect(text, language="de") -> Detection`.
It finds PII by simple deterministic patterns / known synthetic values, enough
to exercise the masker + structure walk + policy WITHOUT the Presidio/NER stack.
Detection *quality* is W2's concern; here we only need canned, stable spans.
"""

from __future__ import annotations

import re

from pii_guard.contract import Detection, EntityKind, Span

# Deterministic regexes for the synthetic corpus shapes.
_IBAN_RE = re.compile(r"\bDE\d{20}\b")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE_RE = re.compile(r"\+49[\d ]{6,}\d")
_TAX_ID_RE = re.compile(r"(?<!\d)\d{11}(?!\d)")  # 11-digit Steuer-IdNr shape

# Secret prefixes (subset of W2's secrets layer, enough for the leak tests).
_SECRET_RES = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS
    re.compile(r"\bghp_[0-9A-Za-z]{36}\b"),  # GitHub
    re.compile(r"\bsk-[0-9A-Za-z]{40,}\b"),  # OpenAI
    re.compile(r"\bsk_live_[0-9A-Za-z]+\b"),  # Stripe
    re.compile(r"\bxoxb-[0-9A-Za-z-]+\b"),  # Slack
    re.compile(r"eyJ[0-9A-Za-z_-]+\.[0-9A-Za-z_-]+\.[0-9A-Za-z_-]+"),  # JWT
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),  # PEM
)

# Invented synthetic person names from the corpus (NER is faked by a fixed list).
_KNOWN_NAMES = ("Klara Vogelsang", "Bertram Hufnagel")
_KNOWN_ADDRESSES = ("Ahornweg 42, 10115 Berlin",)


def _add(spans: list[Span], kind: EntityKind, m: re.Match[str]) -> None:
    spans.append(
        Span(kind=kind, start=m.start(), end=m.end(), score=0.99, text=m.group(0))
    )


class FakeEngine:
    """Canned `Engine`. Deterministic, offline, value-driven for tests."""

    def detect(self, text: str, language: str = "de") -> Detection:
        spans: list[Span] = []

        for m in _IBAN_RE.finditer(text):
            _add(spans, EntityKind.IBAN, m)
        for m in _EMAIL_RE.finditer(text):
            _add(spans, EntityKind.EMAIL, m)
        for m in _PHONE_RE.finditer(text):
            _add(spans, EntityKind.PHONE, m)
        for sr in _SECRET_RES:
            for m in sr.finditer(text):
                _add(spans, EntityKind.SECRET, m)

        # DE_TAX_ID: an 11-digit run that is NOT already part of an IBAN span.
        occupied = [(s.start, s.end) for s in spans]
        for m in _TAX_ID_RE.finditer(text):
            if any(m.start() >= a and m.end() <= b for a, b in occupied):
                continue
            _add(spans, EntityKind.DE_TAX_ID, m)

        # Faked NER: known synthetic names / addresses.
        for name in _KNOWN_NAMES:
            start = 0
            while (idx := text.find(name, start)) != -1:
                spans.append(
                    Span(EntityKind.PERSON, idx, idx + len(name), 0.9, name)
                )
                start = idx + len(name)
        for addr in _KNOWN_ADDRESSES:
            start = 0
            while (idx := text.find(addr, start)) != -1:
                spans.append(
                    Span(EntityKind.ADDRESS, idx, idx + len(addr), 0.85, addr)
                )
                start = idx + len(addr)

        return Detection(spans=tuple(spans))
