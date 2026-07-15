"""German-specific custom recognizers not shipped by Presidio.

Presidio already ships DE_TAX_ID (ISO 7064 checksum), DE_VAT_ID, DE_ID_CARD,
DE_PLZ. This module adds what it lacks:

  * BIC  — ISO 9362 bank identifier (pattern only; no shipped checksum). The
           length + structure are strict enough to be near-precise.
  * ADDRESS — a German street-suffix booster (pattern/context only; the plan is
           explicit that ADDRESS has no checksum and leans on context).

Both are PATTERN/CONTEXT ONLY. We do NOT claim checksum validation for them.
"""

from __future__ import annotations

from presidio_analyzer import Pattern, PatternRecognizer


class BicRecognizer(PatternRecognizer):
    """ISO 9362 BIC / SWIFT code.

    Structure: 4 letters (bank) + 2 letters (ISO-3166 country) + 2 alnum
    (location) + optional 3 alnum (branch) => 8 or 11 chars. No shipped
    checksum; the rigid shape + context words carry precision.
    """

    PATTERNS = [
        Pattern(
            "BIC (8 or 11)",
            r"\b[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b",
            0.4,
        ),
    ]
    CONTEXT = ["bic", "swift", "swift-code", "swift code", "bankleitzahl", "iban", "bank"]

    def __init__(
        self,
        supported_language: str = "de",
        supported_entity: str = "BIC",
    ) -> None:
        super().__init__(
            supported_entity=supported_entity,
            patterns=self.PATTERNS,
            context=self.CONTEXT,
            supported_language=supported_language,
        )

    def validate_result(self, pattern_text: str) -> bool | None:
        # Structural guard only: reject anything that is not a plausible BIC.
        # Presidio forces re.IGNORECASE on all patterns, so `[A-Z]` in the regex
        # also matches lowercase — a plain German word like "Brackwasser" would
        # otherwise register as a BIC and, via overlap precedence, SUPPRESS a real
        # PERSON detection (a name would then be forwarded, not blocked). A real
        # BIC is uppercase; reject any candidate that is not, and the mixed-case
        # word false-positive disappears. Keep it pattern-only: no checksum exists.
        if len(pattern_text) not in (8, 11):
            return False
        if pattern_text != pattern_text.upper():
            return False  # not an uppercase BIC (Presidio IGNORECASE artifact)
        return None  # pattern/context only — never a hard positive on shape alone


# Common German street-name suffixes. ADDRESS is pattern/context only.
_STREET_SUFFIXES = (
    "strasse", "straße", "str", "weg", "allee", "platz", "gasse", "ring",
    "damm", "ufer", "steig", "hof", "chaussee",
)
# A capitalised word ending in a street suffix, optionally followed by a house
# number, optionally followed by a 5-digit PLZ + city. Recall-oriented.
_STREET_ALT = "|".join(_STREET_SUFFIXES)
_ADDRESS_REGEX = (
    r"\b[A-ZÄÖÜ][a-zäöüß]+(?:" + _STREET_ALT + r")\s*\d{1,4}[a-zA-Z]?"
    r"(?:\s*,?\s*\d{5}\s+[A-ZÄÖÜ][a-zäöüß]+)?"
)


class DeAddressRecognizer(PatternRecognizer):
    """German street-address booster (pattern/context only, no checksum).

    Catches 'Ahornweg 42', 'Musterstrasse 5, 10115 Berlin', etc. NER LOCATION
    is the primary signal; this raises recall on the classic street form.
    """

    PATTERNS = [Pattern("DE street address", _ADDRESS_REGEX, 0.4)]
    CONTEXT = ["adresse", "anschrift", "wohnhaft", "strasse", "straße", "wohnort", "plz"]

    def __init__(
        self,
        supported_language: str = "de",
        supported_entity: str = "ADDRESS",
    ) -> None:
        super().__init__(
            supported_entity=supported_entity,
            patterns=self.PATTERNS,
            context=self.CONTEXT,
            supported_language=supported_language,
        )
