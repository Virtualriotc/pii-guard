"""Structural pre-filter — drop open-class NER spans over code-shaped tokens.

The highest-impact, deterministic precision lever (W8 Step 2). A noisy NER scores
code identifiers, model ids, UUIDs, hex, base64, URLs, and filesystem paths as
PERSON/ORG/LOCATION with high confidence — the dominant false-positive class in
our own source (baseline: PERSON precision 0.024). None of those tokens are
names; they are scaffolding. We detect them with tight regexes and DROP any
OPEN-CLASS span that overlaps one.

This GENERALIZES and subsumes the ad-hoc `walk._is_protocol_noise` (msg_/toolu_/
claude-/gpt-/UUID/role): every one of those is now a structural token, matched
here on overlap rather than full-string, so a longer noisy span that merely
CONTAINS such a token is also caught.

RECALL GUARDRAILS (never trade a real detection):
  * SECRET spans are NEVER dropped — a credential is token-shaped by nature and a
    missed secret is the worst error (fail closed).
  * Structured / checksummed spans (IBAN/EMAIL/PHONE/DE_TAX_ID/CREDIT_CARD/
    DE_VAT_ID/DE_ID_CARD/DE_PLZ/BIC) are NEVER dropped — they earned their place
    via regex+checksum, and many are legitimately dotted/hex/@-shaped (an email
    contains dots and an `@`; an IBAN is a long alnum run). Only OPEN-CLASS
    kinds (PERSON/LOCATION/ORG/ADDRESS) are eligible for structural suppression.
  * A real name that merely sits ADJACENT to a path/identifier (no character
    overlap) is untouched — overlap is required, not proximity.
"""

from __future__ import annotations

import re

from pii_guard.contract import Detection, EntityKind, Span

# Only these kinds may be suppressed by the structural filter. Everything else
# (SECRET + all structured/checksummed kinds) is protected — see module docstring.
_SUPPRESSIBLE = frozenset(
    {
        EntityKind.PERSON,
        EntityKind.LOCATION,
        EntityKind.ORG,
        EntityKind.ADDRESS,
    }
)

# UNAMBIGUOUS structural patterns — provably NOT a human name. A span overlapping
# one of these is dropped regardless of the NER score (a UUID/hex/base64/URL/path
# is never a name). These are NOT score-gated.
_UNAMBIGUOUS_PATTERNS: tuple[re.Pattern[str], ...] = (
    # RFC-4122 UUID.
    re.compile(
        r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
    ),
    # Long hex run (>= 16 hex chars) — commit shas, digests, hex tokens.
    re.compile(r"\b[0-9a-fA-F]{16,}\b"),
    # base64-ish blob (>= 24 chars, base64 alphabet, optional padding).
    re.compile(r"\b[A-Za-z0-9+/]{24,}={0,2}"),
    # URL (http/https/ftp/file scheme).
    re.compile(r"\b(?:https?|ftp|file)://[^\s\"'<>]+", re.IGNORECASE),
    # Filesystem path: absolute (/a/b) or with an extension (walk.py, a/b.py),
    # requires at least one slash so a lone dotted word doesn't match here (that
    # is handled by the dotted-identifier rule below).
    re.compile(r"(?:/[\w.\-]+)+(?:\.\w+)?|\b[\w.\-]+/[\w./\-]+"),
    # Model/protocol ids: claude-*, gpt-*, msg_*, toolu_*, tool_*, req_* — a name
    # is NEVER `claude-opus-4-8` or `msg_01ABCdef` (opaque ids / model names), so
    # these are provably non-name and drop regardless of score.
    re.compile(r"\b(?:claude|gpt|gemini|llama|mistral)[-.][\w.\-]+\b", re.IGNORECASE),
    re.compile(r"\b(?:msg|toolu|tool|req|run)_[A-Za-z0-9]+\b"),
)

# IDENTIFIER patterns — dotted/snake/hyphen tokens that are SHAPE-IDENTICAL to a
# disguised human name (`klara_vogelsang` vs `set_defaults`). A span overlapping
# ONLY these (not an unambiguous pattern) is SCORE-GATED: dropped only when the
# NER score is below STRUCTURAL_KEEP_THRESHOLD; at/above it the span survives,
# because only the model's confidence separates a name from a code identifier.
_IDENTIFIER_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Dotted-or-snake identifier: `a.set_defaults`, `name.lower`, `my_var_name`,
    # `EntityKind.PERSON`. The SOTA identifier regex — a word joined to another by
    # a dot or underscore. Requires >= 2 segments so a plain word is NOT matched.
    re.compile(r"\b[A-Za-z_]\w*(?:[._][A-Za-z_]\w*)+\b"),
)

# Back-compat union: every structural pattern (unambiguous + identifier). Callers
# that only need "is this token structural at all" use `structural_spans`.
_PATTERNS: tuple[re.Pattern[str], ...] = _UNAMBIGUOUS_PATTERNS + _IDENTIFIER_PATTERNS


def _merged_ranges(
    text: str, patterns: tuple[re.Pattern[str], ...]
) -> list[tuple[int, int]]:
    """Merged (start, end) char ranges of every match of `patterns` in `text`."""
    raw: list[tuple[int, int]] = []
    for pat in patterns:
        for m in pat.finditer(text):
            if m.end() > m.start():
                raw.append((m.start(), m.end()))
    if not raw:
        return []
    raw.sort()
    merged: list[tuple[int, int]] = [raw[0]]
    for s, e in raw[1:]:
        ls, le = merged[-1]
        if s <= le:  # overlap or touch -> extend
            merged[-1] = (ls, max(le, e))
        else:
            merged.append((s, e))
    return merged


def structural_spans(text: str) -> list[tuple[int, int]]:
    """Return merged (start, end) char ranges of every structural token in `text`.

    Overlapping/adjacent matches from different patterns are merged into maximal
    ranges so a later overlap check is a simple interval test.
    """
    return _merged_ranges(text, _PATTERNS)


# A name segment: a simple Title-case word (`Klara`, `Vogelsang`, `Koch`) — a
# leading capital followed by lowercase only (unicode letters, German umlauts) —
# OR an ALL-CAPS word (`MUELLER`). NO digits, NO internal caps. This deliberately
# EXCLUDES CamelCase (`EntityKind`) and lowercase words (`set_defaults`, `site`),
# which are code tokens, not human names.
_NAME_SEGMENT_RE = re.compile(r"^(?:[A-ZÄÖÜ][a-zäöüß]+|[A-ZÄÖÜ]{2,})$")
# Split a span into its dotted/snake/hyphen/slash segments for name-shape testing.
_SEGMENT_SPLIT_RE = re.compile(r"[._\-/]+")


def _is_name_shaped(text: str) -> bool:
    """True iff `text` is a DISGUISED NAME (name-shaped or known-name segments).

    RECALL FIX (CRITICAL A/B): a real name can be joined by `.`/`_` or embedded in
    a path (`Klara.Vogelsang`, `klara_vogelsang`, `/home/Erika.Mustermann/`), so
    it matches the dotted-identifier or path regex. But a NAME's segments are
    Title/Upper-case words (no digits, no CamelCase), OR — for a fully-lowercase
    snake token like `klara_vogelsang` that is char-identical to a code var — words
    the NAME GAZETTEER recognizes. We exempt a span from structural suppression
    when EVERY alphabetic segment is name-shaped (Title/all-caps) OR every segment
    is a KNOWN gazetteer name. A lowercase segment that is NOT a known name (e.g.
    `set_defaults`, `site`) makes it code -> droppable. Bias: when in doubt this
    returns True (keep -> block), because a missed name is the worst error.
    """
    segs = [s for s in _SEGMENT_SPLIT_RE.split(text.strip()) if s]
    if not segs:
        return False
    # local import: gazetteer imports contract only; no cycle, but keep it lazy so
    # a name-list swap doesn't force a structural_filter reload.
    from pii_guard.engine.gazetteer import is_known_name

    for seg in segs:
        if _NAME_SEGMENT_RE.match(seg):
            continue  # Title-case / all-caps word -> name-shaped
        if is_known_name(seg):
            continue  # lowercase but a KNOWN name (klara/vogelsang) -> keep
        return False  # a non-name-shaped, non-known-name segment -> code
    return True


# A code marker immediately after a span makes it a call/assignment, not a name:
# `set_defaults(` / `foo=`. Used to force-drop even a Title-case span in code.
_CODE_MARKER_AFTER = frozenset("(=")


def strip_structural_noise(det: Detection, text: str) -> Detection:
    """Drop OPEN-CLASS spans overlapping a code-shaped structural token.

    A span (kind PERSON/LOCATION/ORG/ADDRESS) is dropped when it overlaps a
    structural range and is not otherwise protected. Two protection layers:

    RECALL FIX (CRITICAL A/B): a name-shaped span (Title/Upper-case segments, no
    digits — `Klara.Vogelsang`, `klara_vogelsang`, a capitalized segment inside a
    path like `/home/Erika.Mustermann/`) SURVIVES even when it overlaps the
    dotted-identifier or path regex; a Title-case span immediately followed by `(`
    or `=` (a call/assignment) is still code and drops.

    RESIDUAL-LEAK FIX (confidence gate): a NOVEL all-lowercase snake/dotted name
    (`erik_donner`, `nadia.quinteros`) is shape-identical to a code identifier
    (`set_defaults`) — neither Title-case nor gazetteer-known — so shape alone
    cannot tell them apart; only GLiNER's score can. A span overlapping ONLY an
    IDENTIFIER pattern (not an unambiguous UUID/hex/base64/URL/path) is therefore
    dropped ONLY when its score < STRUCTURAL_KEEP_THRESHOLD; at/above it the span
    SURVIVES (blocks in strict). A span overlapping an UNAMBIGUOUS pattern is
    provably non-name and drops regardless of score.

    SECRET and all structured kinds are always kept. Preserves `degraded`.
    """
    if not det.spans:
        return det
    unambig = _merged_ranges(text, _UNAMBIGUOUS_PATTERNS)
    ident = _merged_ranges(text, _IDENTIFIER_PATTERNS)
    if not unambig and not ident:
        return det

    # Local import: thresholds imports contract only (no cycle); lazy so a config
    # swap doesn't force a structural_filter reload.
    from pii_guard.thresholds import STRUCTURAL_KEEP_THRESHOLD

    def overlaps(sp: Span, ranges: list[tuple[int, int]]) -> bool:
        return any(sp.start < e and s < sp.end for s, e in ranges)

    def is_droppable(sp: Span) -> bool:
        if sp.kind not in _SUPPRESSIBLE:
            return False
        # A disguised name (Title/Upper-case segments, or gazetteer-known snake/
        # dotted token via _is_name_shaped) survives UNLESS immediately followed by
        # a code marker (a call/assignment).
        after = text[sp.end : sp.end + 1]
        if _is_name_shaped(sp.text) and after not in _CODE_MARKER_AFTER:
            return False
        # Provably non-name structural class -> drop regardless of score.
        if overlaps(sp, unambig):
            return True
        # Identifier-only overlap -> confidence gate: keep a confident detection.
        if overlaps(sp, ident):
            return sp.score < STRUCTURAL_KEEP_THRESHOLD
        return False

    kept = tuple(sp for sp in det.spans if not is_droppable(sp))
    if len(kept) == len(det.spans):
        return det
    return Detection(spans=kept, degraded=det.degraded)
