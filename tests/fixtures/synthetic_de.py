"""Synthetic German PII + secrets corpus for tests.

EVERYTHING here is INVENTED. No real person, account, card, ID, or credential.
The checksummed values (IBAN mod-97, Steuer-IdNr ISO 7064 MOD 11,10, credit-card
Luhn) are computed to be genuinely valid/invalid so W2's checksum recognizers can
be tested honestly. The secrets match real *prefix formats* but are random junk.

Each PII value is provided in THREE shapes (the redaction-leak regression demands
real serialized shapes, not hand-friendly `key=value`):
  - raw:    the bare value inside a sentence
  - dotenv: a `KEY=value` line as it appears in a .env file
  - nested: {"tool_result": {"content": "<a JSON *string* with escaped quotes>"}}

`build_nested(...)` returns the nested dict; `nested_json_string(...)` returns the
inner serialized-JSON string (with escaped quotes) that lives inside `content`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Checksummed identifiers (computed valid / invalid — see docstring)
# ---------------------------------------------------------------------------

# German IBAN: DE + 2 check digits + 8-digit BLZ + 10-digit account. mod-97 == 1.
IBAN_VALID = "DE09100100101234567890"
IBAN_INVALID = "DE10100100101234567890"  # check digits deliberately wrong

# Steuer-IdNr (Steuerliche Identifikationsnummer): 11 digits, ISO 7064 MOD 11,10.
DE_TAX_ID_VALID = "12345678903"
DE_TAX_ID_INVALID = "12345678904"  # last (check) digit wrong

# Credit card: 16 digits, Luhn-valid / Luhn-invalid (synthetic, not a real PAN).
CREDIT_CARD_VALID = "4532015112830036"
CREDIT_CARD_INVALID = "4532015112830037"

# Pattern/context-only IDs (no shipped checksum — see meta-plan §4.2).
DE_VAT_ID = "DE123456789"  # USt-IdNr format (DE + 9 digits)
DE_ID_CARD = "T22000129"  # Personalausweis-style pattern (synthetic)
DE_PLZ = "10115"  # a Berlin-shaped postal code (synthetic use)


# ---------------------------------------------------------------------------
# Open-class PII (names / address / contact) — invented
# ---------------------------------------------------------------------------

PERSON_NAME = "Klara Vogelsang"  # invented
PERSON_NAME_2 = "Bertram Hufnagel"  # invented (coreference tests)
STREET_ADDRESS = "Ahornweg 42, 10115 Berlin"  # invented
EMAIL = "klara.vogelsang@example.de"  # example.de is reserved-ish; invented local part
PHONE_DE = "+49 30 12345678"  # invented Berlin-format number
BIC = "DEUTDEFF500"  # a BIC-shaped code (synthetic bank identifier)


# ---------------------------------------------------------------------------
# Secrets (format-valid prefixes, RANDOM junk bodies — not live credentials)
# ---------------------------------------------------------------------------

SECRET_AWS = "AKIAIOSFODNN7EXAMPLE"  # AWS access key id format (AWS's own docs example)
SECRET_GITHUB = "ghp_" + "0123456789abcdefABCDEF0123456789abcd"  # ghp_ + 36 chars
SECRET_OPENAI = "sk-" + "0123456789abcdefABCDEF0123456789abcdefABCD012345"  # sk- + 48
SECRET_STRIPE = "sk_live_" + "0123456789abcdefABCDEFgh"  # stripe secret-key format
SECRET_SLACK = "xoxb-0123456789-0123456789012-" + "abcdefABCDEF0123456789ab"
SECRET_JWT = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
    "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIn0."
    "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"  # famous jwt.io example token
)
SECRET_PEM = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    "MIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzj4p4WGeKLs1Pt8Qu\n"
    "KUpRKfFLfRYC9AIKjbJTWit+CqvjWYzvQwECAwEAAQ==\n"
    "-----END RSA PRIVATE KEY-----"
)
# High-entropy 40-char token with no known prefix (entropy-based detection).
SECRET_HIGH_ENTROPY = "Zx9Qk2Lm7Vn4Rt8Bp1Wc6Yd3Hf5Jg0As2Dq7Ue"

# A ready-made dotenv line carrying the AWS key (used by the golden Bash dump).
SECRET_AWS_KEY_LINE = f"AWS_ACCESS_KEY_ID={SECRET_AWS}"


@dataclass(frozen=True)
class PiiCase:
    """A single PII value with a stable dotenv key and its EntityKind name."""

    name: str  # human label, e.g. "iban_valid"
    value: str  # the synthetic PII value
    kind: str  # EntityKind.value string, e.g. "IBAN"
    dotenv_key: str  # e.g. "CUSTOMER_IBAN"
    checksum_valid: bool | None  # True/False for checksummed kinds, None otherwise


# The canonical case list. `kind` uses EntityKind string values (kept as plain
# strings here so this fixture module has ZERO dependency on package import order).
CASES: tuple[PiiCase, ...] = (
    PiiCase("iban_valid", IBAN_VALID, "IBAN", "CUSTOMER_IBAN", True),
    PiiCase("iban_invalid", IBAN_INVALID, "IBAN", "BAD_IBAN", False),
    PiiCase("tax_id_valid", DE_TAX_ID_VALID, "DE_TAX_ID", "STEUER_ID", True),
    PiiCase("tax_id_invalid", DE_TAX_ID_INVALID, "DE_TAX_ID", "BAD_STEUER_ID", False),
    PiiCase("credit_card_valid", CREDIT_CARD_VALID, "CREDIT_CARD", "CARD_NO", True),
    PiiCase("credit_card_invalid", CREDIT_CARD_INVALID, "CREDIT_CARD", "BAD_CARD_NO", False),
    PiiCase("vat_id", DE_VAT_ID, "DE_VAT_ID", "UST_ID", None),
    PiiCase("id_card", DE_ID_CARD, "DE_ID_CARD", "PERSONALAUSWEIS", None),
    PiiCase("plz", DE_PLZ, "DE_PLZ", "POSTLEITZAHL", None),
    PiiCase("person", PERSON_NAME, "PERSON", "CONTACT_NAME", None),
    PiiCase("address", STREET_ADDRESS, "ADDRESS", "BILLING_ADDRESS", None),
    PiiCase("email", EMAIL, "EMAIL", "CONTACT_EMAIL", None),
    PiiCase("phone", PHONE_DE, "PHONE", "CONTACT_PHONE", None),
    PiiCase("bic", BIC, "BIC", "BANK_BIC", None),
)

SECRET_CASES: tuple[PiiCase, ...] = (
    PiiCase("aws", SECRET_AWS, "SECRET", "AWS_ACCESS_KEY_ID", None),
    PiiCase("github", SECRET_GITHUB, "SECRET", "GITHUB_TOKEN", None),
    PiiCase("openai", SECRET_OPENAI, "SECRET", "OPENAI_API_KEY", None),
    PiiCase("stripe", SECRET_STRIPE, "SECRET", "STRIPE_SECRET_KEY", None),
    PiiCase("slack", SECRET_SLACK, "SECRET", "SLACK_BOT_TOKEN", None),
    PiiCase("jwt", SECRET_JWT, "SECRET", "SESSION_JWT", None),
    PiiCase("pem", SECRET_PEM, "SECRET", "PRIVATE_KEY", None),
    PiiCase("high_entropy", SECRET_HIGH_ENTROPY, "SECRET", "API_TOKEN", None),
)

ALL_CASES: tuple[PiiCase, ...] = CASES + SECRET_CASES


# ---------------------------------------------------------------------------
# Shape builders (raw / dotenv / nested-JSON-string)
# ---------------------------------------------------------------------------

def raw(case: PiiCase) -> str:
    """The value embedded in a natural-language sentence (raw string shape)."""
    return f"Der Wert lautet {case.value} und muss geschuetzt werden."


def dotenv(case: PiiCase) -> str:
    """A real `.env` line: `KEY=value` (no spaces around `=`)."""
    return f"{case.dotenv_key}={case.value}"


def nested_json_string(case: PiiCase) -> str:
    """The inner serialized-JSON STRING (escaped quotes) that lives in `content`.

    This is the JSON-quote trap: a value sitting inside a `"key":"value"` pair
    that is itself a *string* inside the outer request JSON.
    """
    inner = {"record_id": 7, case.dotenv_key.lower(): case.value, "note": "kundendaten"}
    return json.dumps(inner, ensure_ascii=False)


def build_nested(case: PiiCase) -> dict:
    """`{"tool_result": {"content": "<escaped-json-string>"}}` — the real shape.

    Mirrors how an MCP/DB tool result arrives: a `content` field that is a JSON
    string containing the PII, requiring recursive sub-parsing to catch.
    """
    return {"tool_result": {"content": nested_json_string(case)}}
