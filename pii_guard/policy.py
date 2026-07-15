"""STANDARD / strict posture policy — the certainty core.

The walk collects *signals* (which kinds appeared anywhere, and whether the
payload is a bulk/tabular/high-risk/base64-PII source). `decide()` turns those
signals into a single request-level action:

  STANDARD (default — mask open-class, block only the un-maskable):
    - open-class kinds (PERSON/LOCATION/ORG/ADDRESS) are MASKED, not blocked. A
      masked name reaches the API as a placeholder — exactly as safe as a blocked
      one — so masking loses no API-exposure safety and restores usability (hard-
      blocking every contextual proper noun Claude Code injects blocked ~every
      turn). Only SECRET forces a block on kind grounds.
    - any bulk / high-risk-size / base64-decoded-to-PII / undecodable-binary
      source -> BLOCK (a customer-data export is blocked, not masked — the safe
      answer; those are un-maskable, not just a lone name).
    - otherwise, only mask-class kinds remain: FORWARD and let the masker replace
      them with deterministic HMAC labels.

  STRICT (opt-in via PII_GUARD_MODE=strict):
    - the paranoid posture: open-class kinds move from mask -> BLOCK too (never
      forward a name the NER is only "somewhat sure" about), on top of everything
      STANDARD already blocks.

Block reasons name the TYPE + a location word ("bulk source", "oversized
content", "encoded blob"), never a raw value — `PolicySignals` carries no values.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Config
from .contract import EntityKind


@dataclass(frozen=True)
class PolicySignals:
    """Aggregated, value-free detection signals from the structure walk."""

    kinds: frozenset[EntityKind]  # every kind detected anywhere in the request
    bulk: bool  # CSV/TSV or JSON-array with >= bulk_min_records PII-bearing rows
    high_risk_bytes: bool  # a scanned node >= high_risk_min_bytes carrying ANY PII
    base64_pii: bool  # a base64 blob decoded to content that contained PII
    base64_binary: bool = False  # a base64 blob decoded to unscannable binary bytes
    degraded: bool = False  # a detector ran incomplete (recognizer/NER failure)


@dataclass(frozen=True)
class PolicyDecision:
    action: str  # "forward" | "block"
    reason: str | None  # for block; names TYPE + location, never a raw value


def block_kinds_for(config: Config) -> frozenset[EntityKind]:
    """The kinds that force a block in the effective preset.

    STRICT: config.block_kinds (SECRET + open-class).
    STANDARD (default): only SECRET — open-class kinds are masked instead.

    Public so the walk can decide which flagged nodes need human review (a node
    carrying only mask-class PII never forces a block, so it needn't be reviewed).
    """
    if config.resolved_mode() != "strict":
        # STANDARD (default): open-class is masked, so only SECRET hard-blocks.
        return frozenset({EntityKind.SECRET})
    resolved: set[EntityKind] = set()
    for name in config.block_kinds:
        try:
            resolved.add(EntityKind(name))
        except ValueError:
            # Unknown kind name in config -> ignore (SECRET is always covered).
            continue
    resolved.add(EntityKind.SECRET)  # secrets always block, regardless of config
    return frozenset(resolved)


# Backwards-compatible private alias (older call sites).
_block_kinds = block_kinds_for


def decide(signals: PolicySignals, config: Config) -> PolicyDecision:
    """Return the request-level forward/block decision. Fail-closed on doubt."""
    # 0. Degraded detector (HIGH #5): a required recognizer threw or the NER
    #    backend was unavailable, so the scan was INCOMPLETE — we cannot trust the
    #    span set (a name may be unseen). Block in BOTH modes (fail closed): a
    #    broken detector must never forward unmasked open-class PII.
    if signals.degraded:
        return PolicyDecision(
            "block", "blocked: detector degraded/unavailable (fail-closed)"
        )

    # 1. Bulk / oversized / base64-to-PII sources block in BOTH modes if they
    #    carry any PII at all. (block_high_risk_sources gates the size/bulk arms.)
    if config.block_high_risk_sources:
        if signals.bulk:
            return PolicyDecision("block", "blocked: bulk/tabular PII source")
        if signals.high_risk_bytes:
            return PolicyDecision(
                "block", f"blocked: oversized content (>= {config.high_risk_min_bytes} bytes) with PII"
            )
        if signals.base64_pii:
            return PolicyDecision("block", "blocked: encoded blob decoding to PII")
        if signals.base64_binary:
            return PolicyDecision(
                "block", "blocked: base64 blob decoding to unscannable binary (fail-closed)"
            )

    # 2. Kind-based block (mode-dependent set).
    blockers = _block_kinds(config)
    hit = sorted((k for k in signals.kinds if k in blockers), key=lambda k: k.value)
    if hit:
        names = ",".join(k.value for k in hit)
        return PolicyDecision("block", f"blocked: {names} present (request-level)")

    # 3. Otherwise everything remaining is deterministic mask-class -> forward.
    return PolicyDecision("forward", None)
