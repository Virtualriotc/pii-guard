"""Shared contract — the single source of truth for cross-workstream types.

Defined ONCE here; all workstreams import these and must not redefine them.
Names and types are law: the engine, masker, proxy, hooks, and audit code all
depend on these exact shapes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class EntityKind(str, Enum):
    # open-class -> mask & continue
    PERSON = "PERSON"
    LOCATION = "LOCATION"
    ORG = "ORG"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    IBAN = "IBAN"
    CREDIT_CARD = "CREDIT_CARD"
    DE_TAX_ID = "DE_TAX_ID"
    DE_VAT_ID = "DE_VAT_ID"
    DE_ID_CARD = "DE_ID_CARD"
    DE_PLZ = "DE_PLZ"
    ADDRESS = "ADDRESS"
    BIC = "BIC"
    # credentials -> HARD BLOCK
    SECRET = "SECRET"


SECRET_KINDS = frozenset({EntityKind.SECRET})


@dataclass(frozen=True)
class Span:
    kind: EntityKind
    start: int  # char offset into the scanned text
    end: int
    score: float  # 0..1 detector confidence
    text: str  # the matched substring (used only in-process; never logged)


@dataclass(frozen=True)
class Detection:
    spans: tuple[Span, ...]
    # True iff detection could NOT run completely (a required recognizer threw,
    # the NER backend is unavailable/crashed) — the span set is INCOMPLETE and
    # must not be trusted. Policy fails closed (blocks) on a degraded detection.
    degraded: bool = False

    @property
    def has_secret(self) -> bool:
        return any(span.kind in SECRET_KINDS for span in self.spans)

    @property
    def max_kind_counts(self) -> dict[EntityKind, int]:  # for audit (counts only)
        counts: dict[EntityKind, int] = {}
        for span in self.spans:
            counts[span.kind] = counts.get(span.kind, 0) + 1
        return counts


class Engine(Protocol):
    """Warm, in-process. Pure detection. No masking, no I/O beyond model load."""

    def detect(self, text: str, language: str = "de") -> Detection: ...


@dataclass(frozen=True)
class MaskResult:
    text: str
    blocked: bool  # True if a SECRET (or high-risk policy) forces a block
    block_reason: str | None  # human-readable, names TYPE + location, no raw value
    counts: dict[EntityKind, int]  # for audit


class Masker(Protocol):
    def mask(self, text: str, det: Detection, session_key: bytes) -> MaskResult: ...

    def label_for(self, value: str, kind: EntityKind, session_key: bytes) -> str: ...


# Proxy decision contract
@dataclass(frozen=True)
class ProxyDecision:
    action: str  # "forward" | "block"
    masked_body: bytes | None
    reason: str | None  # for block; no raw value
    counts: dict[EntityKind, int]
