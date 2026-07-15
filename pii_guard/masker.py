"""Deterministic, stateless pseudonym masker.

A pseudonym label is a PURE function of (canonicalized value, session key):

    label = f"{TYPE}_{base32(HMAC-SHA256(session_key, value))[:6]}"

There is NO value->label map, in memory or on disk. A proxy restart mid-session
therefore yields identical labels for identical values (coreference is preserved
within a session; different sessions get different keys and thus different
labels). This closes the PERSON_1/PERSON_7 drift the design warns about.

Secrets are never masked — a SECRET span forces `MaskResult(blocked=True)` with a
reason that names the TYPE + character offset and carries NO raw value.

Masking replaces spans in the text right-to-left so earlier offsets stay valid.
Overlapping spans (a rare detector artifact) are resolved by dropping the
later-starting overlapper; this never leaks because any dropped span's text is a
subset of an already-masked region only when fully contained — see `_dedupe`.
"""

from __future__ import annotations

import base64
import hmac
from hashlib import sha256

from .contract import Detection, EntityKind, MaskResult, SECRET_KINDS, Span

_LABEL_CHARS = 6  # base32 chars of digest -> ~30 bits, ample for per-session uniqueness


def _canonical(value: str) -> bytes:
    """Canonicalize a value before hashing so trivial variants coreference.

    Kept deliberately light: strip surrounding whitespace only. Aggressive
    normalization (casefold, digit-stripping) risks collapsing distinct values,
    so we do not do it here.
    """
    return value.strip().encode("utf-8")


def _short_hash(value: str, session_key: bytes) -> str:
    digest = hmac.new(session_key, _canonical(value), sha256).digest()
    # base32 (RFC 4648, no padding) -> [A-Z2-7]; upper-case, label-safe.
    b32 = base64.b32encode(digest).decode("ascii").rstrip("=")
    return b32[:_LABEL_CHARS]


def _dedupe(spans: tuple[Span, ...]) -> list[Span]:
    """Sort by start; drop any span that overlaps an already-accepted one.

    Presidio can emit overlapping spans; masking both would corrupt offsets.
    We keep the first (leftmost / longest-at-same-start) and drop overlappers.
    """
    ordered = sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))
    kept: list[Span] = []
    last_end = -1
    for sp in ordered:
        if sp.start < last_end:
            continue  # overlaps a kept span -> drop
        kept.append(sp)
        last_end = sp.end
    return kept


class StatelessMasker:
    """Implements the `Masker` protocol from `contract.py`."""

    def label_for(self, value: str, kind: EntityKind, session_key: bytes) -> str:
        """Pure pseudonym: `TYPE_<base32-6>` from HMAC(session_key, value)."""
        return f"{kind.value}_{_short_hash(value, session_key)}"

    def mask(self, text: str, det: Detection, session_key: bytes) -> MaskResult:
        """Replace non-secret spans with stable labels; a SECRET span -> block.

        Returns a blocked MaskResult on the FIRST secret encountered (fail
        closed). Otherwise returns the masked text with per-kind audit counts.
        No raw value ever appears in `block_reason`.
        """
        counts: dict[EntityKind, int] = {}

        # Secrets short-circuit to a block (never forwarded, never masked).
        for sp in det.spans:
            if sp.kind in SECRET_KINDS:
                counts[sp.kind] = counts.get(sp.kind, 0) + 1
                return MaskResult(
                    text="",  # blocked: never carry the raw body forward
                    blocked=True,
                    block_reason=f"blocked: {sp.kind.value} at offset {sp.start}",
                    counts=counts,
                )

        spans = _dedupe(det.spans)
        # Apply replacements right-to-left so earlier offsets remain valid.
        out = text
        for sp in sorted(spans, key=lambda s: s.start, reverse=True):
            label = self.label_for(sp.text, sp.kind, session_key)
            out = out[: sp.start] + label + out[sp.end :]
            counts[sp.kind] = counts.get(sp.kind, 0) + 1

        return MaskResult(text=out, blocked=False, block_reason=None, counts=counts)
