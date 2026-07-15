"""The model-readable body returned on a block.

When the guard blocks, Claude Code shows the model an error body. That body must
be INFORMATIVE (so the model/user understands WHY it blocked and how to proceed)
but must contain NO raw PII value — otherwise the block "reason" leaks the very
content we blocked on the next turn (the model would re-send it in its
explanation). So this body carries only:

  - a clear message: it was NOT sent to the API, which TYPES were detected, and
    the remedy (remove/edit the flagged input, or change PII_GUARD_MODE / config);
  - structured fields: detected TYPES + per-type COUNTS + the value-free reason.

A block is TERMINAL. There is deliberately NO approve/allow affordance: a
same-user model could forge any on-disk approval state, so the guard keeps none.

`build(decision)` returns a plain dict (the proxy JSON-encodes it). It is asserted
VALUE-FREE: no fixture PII substring ever appears in the output.
"""

from __future__ import annotations

from .contract import ProxyDecision


def build(decision: ProxyDecision) -> dict:
    """Build the model-readable block body (structured, VALUE-FREE, informative).

    decision: the blocking ProxyDecision (its `counts` gives types+counts, its
              `reason` gives a value-free location word).
    """
    counts = {str(getattr(k, "value", k)): int(v) for k, v in (decision.counts or {}).items()}
    types = sorted(counts.keys())

    return {
        "type": "error",
        "error": {
            "type": "pii_guard_blocked",
            # A model-legible explanation. Names TYPES, never a value. States the
            # remedy. A block is final — there is no approve/allow mechanism.
            "message": (
                "PII Guard blocked this request: it was NOT sent to the API. "
                "Detected types: "
                + (", ".join(types) if types else "(policy)")
                + ". This block is final — the guard has no approve/allow "
                "mechanism (a same-user process could forge any on-disk approval, "
                "so none exists by design). To proceed, remove or edit the flagged "
                "content, or change the mode via PII_GUARD_MODE / adjust the "
                "config. Do not attempt to bypass the guard."
            ),
            # Structured fields for tooling. All value-free.
            "pii_guard": {
                "blocked": True,
                "sent_to_api": False,
                "reason": decision.reason,  # value-free by walk/policy contract
                "types": types,
                "counts": counts,
            },
        },
    }
