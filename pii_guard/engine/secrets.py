"""Secrets layer — detects credentials/API keys as EntityKind.SECRET.

A hard-block SECRET requires a KNOWN CREDENTIAL SHAPE. Three strategies emit it:

  1. Prefix recognizers (PatternRecognizer): AWS AKIA…/ASIA…, GitHub ghp_/gho_/
     ghs_…, OpenAI sk-…, Stripe sk_live_/rk_live_…, Slack xox[baprs]-…, Google
     AIza…, JWT (three base64url parts). Reserved prefixes -> high precision.

  2. PEM private-key blocks (multi-line `-----BEGIN … PRIVATE KEY-----`).

  3. Key=value recognizer: a value assigned to a SECRET-NAMED key inline in a
     string — `password=…`, `api_key=…`, `client_secret=…`, `API_TOKEN=…`, etc.
     The key name is the credential shape (the value can be any bytes).

Shannon entropy is a SECONDARY, TUNABLE signal — NOT a hard-block on its own.
A git SHA, a UUID, and a base64 chunk are all high-entropy yet are not
credentials; blocking a request over one nuked real traffic in dogfood. The
entropy scanner therefore does not run by default (`entropy=False`); when enabled
it is the false-negative-weighted backstop for prefix-less keys, at the cost of
false blocks over hashes/ids.

Design bias for the KNOWN SHAPES: FALSE-NEGATIVE > FALSE-POSITIVE. No secret
value is ever logged. Returned spans carry the matched text only for in-process
masking (the masker blocks on SECRET; it never forwards the value).
"""

from __future__ import annotations

import math
import re

from presidio_analyzer import EntityRecognizer, Pattern, PatternRecognizer, RecognizerResult

SECRET_ENTITY = "SECRET"


# ---------------------------------------------------------------------------
# 1. Prefix / structural recognizers (high precision)
# ---------------------------------------------------------------------------

# Each pattern is anchored on a reserved prefix, so a hit is almost certainly a
# credential. Scores are high (0.85+) because the prefixes are unambiguous.
_PREFIX_PATTERNS = [
    # AWS access key id: AKIA/ASIA + 16 uppercase-alnum.
    Pattern("AWS access key id", r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b", 0.95),
    # AWS secret access key context is entropy-only (no prefix); handled below.
    # GitHub tokens: ghp_/gho_/ghu_/ghs_/ghr_ + 36+ chars.
    Pattern("GitHub token", r"\bgh[pousr]_[A-Za-z0-9]{36,}\b", 0.95),
    # GitHub fine-grained PAT.
    Pattern("GitHub fine-grained PAT", r"\bgithub_pat_[A-Za-z0-9_]{22,}\b", 0.95),
    # OpenAI keys: sk- (classic) and sk-proj- ; require a long body.
    Pattern("OpenAI key", r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}\b", 0.9),
    # Stripe live/test secret + restricted keys.
    Pattern("Stripe secret key", r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b", 0.95),
    # Slack tokens: xoxb-/xoxp-/xoxa-/xoxr-/xoxs- ...
    Pattern("Slack token", r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b", 0.95),
    # Google API key.
    Pattern("Google API key", r"\bAIza[0-9A-Za-z_\-]{35}\b", 0.9),
    # Generic bearer/hex-ish private key material is caught by entropy.
    # JWT: three base64url segments separated by dots (header.payload.sig).
    Pattern(
        "JWT",
        r"\beyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\b",
        0.9,
    ),
]

# PEM private-key blocks span multiple lines; matched with DOTALL separately.
_PEM_RE = re.compile(
    r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"
    r".*?"
    r"-----END (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----",
    re.DOTALL,
)


# `key=value` / `key: value` where the KEY NAME is a credential name AND the value
# LOOKS LIKE A CREDENTIAL LITERAL. This catches prefix-less credentials in a
# labelled assignment (`password=…`, `api_key=…`, `client_secret=…`, `API_TOKEN=…`,
# `aws_secret_access_key=…`) — including inside a JSON string (`"api_token": "…"`)
# or a dotenv line — WITHOUT hard-blocking a bare high-entropy token that has no
# such label.
#
# Two gates (both required), so this fires on CREDENTIALS, not on ordinary source
# code (`secret = os.urandom(...)`, `SECRET = "SECRET"`, `token = m.group(0)`):
#   1. the KEY names a credential (`is_secret_key_name`, an explicit list so
#      `page_token`/`public_key`/`request_id` are OUT, while compound snake keys
#      like `aws_secret_access_key` are IN);
#   2. the VALUE is a plausible credential LITERAL (`_looks_secret_value`): >= 16
#      chars, a clean credential charset (base64/token/hex — NO `.`/`(`/space, so a
#      member-access or a function call is rejected), and either a digit or mixed
#      case (excludes lowercase English/snake identifiers like a function name).
# The separator is same-line only (`[ \t]*`) so `has_secret:\n <code>` never binds.
_KV_CANDIDATE_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_\-]*)[\"']?[ \t]*[=:][ \t]*[\"']?([^\s\"',;]{1,256})"
)
# A credential value literal: clean charset only (base64 / url-safe / token / hex).
_SECRET_VALUE_CHARS_RE = re.compile(r"[A-Za-z0-9_\-+/=]+")
_MIN_SECRET_VALUE_LEN = 16


def _looks_secret_value(value: str) -> bool:
    """True iff `value` looks like a credential literal (not a code expression)."""
    v = value.strip().strip("\"'")
    if len(v) < _MIN_SECRET_VALUE_LEN:
        return False
    if not _SECRET_VALUE_CHARS_RE.fullmatch(v):
        return False  # a `.`/`(`/space -> member access or call, not a literal
    has_lower = any(c.islower() for c in v)
    has_upper = any(c.isupper() for c in v)
    has_digit = any(c.isdigit() for c in v)
    # exclude a plain lowercase (or plain-caps) identifier/word: a real prefix-less
    # credential carries a digit or mixes case.
    return has_digit or (has_lower and has_upper)

# Exact credential key names (case-insensitive). `token` alone is a secret; a
# QUALIFIED `*_token` is only a secret for the auth-ish prefixes below (so
# `page_token` / `next_token` do NOT match).
_SECRET_KEY_FULL = frozenset({
    "password", "passwd", "secret", "token", "apikey", "credential", "credentials",
    "api_key", "access_key", "private_key", "secret_key", "client_secret",
    "access_token", "refresh_token", "auth_token", "session_token",
    "bearer_token", "api_token", "id_token", "oauth_token",
    "aws_secret_access_key", "aws_secret_key",
})
# A key ENDING in one of these segments is a credential (segment-aligned, so a
# plain `_token`/`_key` tail is deliberately NOT here — only qualified secrets).
_SECRET_KEY_SUFFIX = (
    "_password", "_passwd", "_secret", "_apikey", "_api_key", "_access_key",
    "_private_key", "_secret_key", "_client_secret", "_access_token",
    "_refresh_token", "_auth_token", "_session_token", "_bearer_token",
    "_api_token", "_oauth_token",
    "-password", "-secret", "-api-key", "-access-key", "-private-key",
    "-client-secret", "-access-token", "-api-token",
)


def is_secret_key_name(key: str) -> bool:
    """True iff `key` names a credential (used by the kv recognizer)."""
    k = key.strip().lower()
    return k in _SECRET_KEY_FULL or k.endswith(_SECRET_KEY_SUFFIX)


class SecretKvRecognizer(EntityRecognizer):
    """`<secret-key-name>=<value>` inline -> SECRET over the value (known shape)."""

    def __init__(self, supported_language: str = "de") -> None:
        super().__init__(supported_entities=[SECRET_ENTITY], supported_language=supported_language)

    def load(self) -> None:  # nothing to load
        return None

    def analyze(self, text, entities, nlp_artifacts=None):  # type: ignore[override]
        if SECRET_ENTITY not in entities:
            return []
        out = []
        for m in _KV_CANDIDATE_RE.finditer(text):
            if not is_secret_key_name(m.group(1)):
                continue
            if not _looks_secret_value(m.group(2)):
                continue  # a code expression / short word under a secret-ish name
            # span the VALUE (group 2), not the key — that is the credential.
            out.append(RecognizerResult(SECRET_ENTITY, m.start(2), m.end(2), 0.9))
        return out


class SecretPrefixRecognizer(PatternRecognizer):
    """Reserved-prefix credential formats -> EntityKind.SECRET."""

    def __init__(self, supported_language: str = "de") -> None:
        super().__init__(
            supported_entity=SECRET_ENTITY,
            patterns=_PREFIX_PATTERNS,
            supported_language=supported_language,
            # No general context words: prefixes are self-identifying.
        )


class PemKeyRecognizer(EntityRecognizer):
    """Multi-line PEM private-key blocks -> SECRET (regex, DOTALL)."""

    def __init__(self, supported_language: str = "de") -> None:
        super().__init__(supported_entities=[SECRET_ENTITY], supported_language=supported_language)

    def load(self) -> None:  # nothing to load
        return None

    def analyze(self, text, entities, nlp_artifacts=None):  # type: ignore[override]
        if SECRET_ENTITY not in entities:
            return []
        out = []
        for m in _PEM_RE.finditer(text):
            out.append(RecognizerResult(SECRET_ENTITY, m.start(), m.end(), 0.99))
        return out


# ---------------------------------------------------------------------------
# 2. Shannon-entropy scanner (prefix-less credential backstop)
# ---------------------------------------------------------------------------

# Candidate tokens: runs of base64/hex/token chars long enough to be a key.
_TOKEN_RE = re.compile(r"[A-Za-z0-9+/=_\-]{20,}")


def shannon_entropy(s: str) -> float:
    """Shannon entropy in bits/char of the string's character distribution."""
    if not s:
        return 0.0
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _looks_random(token: str) -> bool:
    """Heuristic: does this token look like a high-entropy credential?

    Requires (all): length >= 20, a mixed alphabet (>= 2 of {lower, upper,
    digit} OR clearly hex), and Shannon entropy above a floor. Pure hex strings
    (sha-shaped digests) get a slightly lower floor because their alphabet is
    only 16 symbols yet they are credential-shaped.
    """
    if len(token) < 20:
        return False

    has_lower = any(c.islower() for c in token)
    has_upper = any(c.isupper() for c in token)
    has_digit = any(c.isdigit() for c in token)
    classes = has_lower + has_upper + has_digit

    ent = shannon_entropy(token)

    # Pure-hex digest (all [0-9a-f] or [0-9A-F]), length >= 32: credential-shaped.
    is_hex = bool(re.fullmatch(r"[0-9a-fA-F]{32,}", token))
    if is_hex and ent >= 3.2:
        return True

    # A single-character-class token that is just a long word/number is not a
    # secret (e.g. an all-lowercase compound word or a long integer).
    if classes < 2:
        return False

    # Mixed alphabet: require entropy floor. Random base64/base62 keys sit at
    # ~4.5-5.5 bits/char; natural mixed-case words sit lower.
    if len(token) >= 40:
        return ent >= 3.5
    return ent >= 3.8


class EntropySecretRecognizer(EntityRecognizer):
    """Flags prefix-less high-entropy tokens as SECRET (recall backstop)."""

    def __init__(self, supported_language: str = "de") -> None:
        super().__init__(supported_entities=[SECRET_ENTITY], supported_language=supported_language)

    def load(self) -> None:
        return None

    def analyze(self, text, entities, nlp_artifacts=None):  # type: ignore[override]
        if SECRET_ENTITY not in entities:
            return []
        out = []
        for m in _TOKEN_RE.finditer(text):
            token = m.group(0)
            if _looks_random(token):
                # Lower score than prefix hits: this is heuristic. Still well
                # above any block threshold since SECRET always blocks.
                out.append(RecognizerResult(SECRET_ENTITY, m.start(), m.end(), 0.6))
        return out


def secret_recognizers(
    language: str = "de", entropy: bool = False
) -> list[EntityRecognizer]:
    """Secret recognizers, ready to register into the engine.

    Always includes the KNOWN-SHAPE recognizers (prefix, PEM, key=value). The
    Shannon-entropy backstop is included ONLY when `entropy=True` (default off):
    entropy alone must not hard-block a request over a git SHA / UUID / base64
    chunk. When on, it adds recall for prefix-less keys at the cost of false blocks.
    """
    recs: list[EntityRecognizer] = [
        SecretPrefixRecognizer(supported_language=language),
        PemKeyRecognizer(supported_language=language),
        SecretKvRecognizer(supported_language=language),
    ]
    if entropy:
        recs.append(EntropySecretRecognizer(supported_language=language))
    return recs
