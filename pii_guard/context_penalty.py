"""Negative-context penalty for open-class NER (W8 Step 5).

An open-class span (PERSON/ORG) that sits in text containing CODE CUES —
`import`, `class`, `def`, `function`, `model`, `gpt`, `llama`, ... — is far more
likely a code identifier or a model/product token than a real name. We SUBTRACT a
fixed penalty from its score. Combined with the Step 4 PERSON threshold (0.5), a
low-confidence span in a code context is then dropped; a high-confidence real name
(~0.998) survives because 0.998 − penalty is still above the floor.

The penalty is a nudge, not a gate: it only lowers a score. Whether the span
survives is decided by the threshold afterwards, so recall on strong detections is
preserved.

RECALL GUARDRAILS (never trade a real detection):
  * Penalty applies to PERSON/ORG only — SECRET + structured kinds untouched.
  * Penalty is bounded so a ~0.998 real name stays above the PERSON floor even in
    a code context (tested).
  * A real name in normal prose (no code cue) is never penalized.
  * Score never goes negative.
"""

from __future__ import annotations

import re

from pii_guard.contract import Detection, EntityKind, Span

# Code / model cues that mark a span as likely-non-person context. Whole-word,
# case-insensitive. Kept tight: these are strong code/ML signals, not prose words.
CODE_CUES: frozenset[str] = frozenset(
    {
        "import", "class", "def", "function", "return", "lambda", "async",
        "await", "yield", "model", "gpt", "llama", "mistral", "gemini",
        "tensor", "torch", "numpy", "recognizer", "handler", "parser",
    }
)

# Only these open-class kinds are penalized (parity with the other levers).
_PENALIZED = frozenset({EntityKind.PERSON, EntityKind.ORG})

# Subtracted from a penalized span's score when a code cue is present. Sized so a
# low-confidence FP (0.5–0.6) drops below the 0.5 PERSON floor, while a real name
# (~0.998) stays comfortably above it. Do NOT raise this past ~0.4 without
# re-checking that real names still clear the floor (a leak otherwise).
_PENALTY = 0.25

_CUE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(c) for c in CODE_CUES) + r")\b", re.IGNORECASE
)


def _has_code_cue(text: str) -> bool:
    return _CUE_RE.search(text) is not None


def apply_context_penalty(det: Detection, text: str) -> Detection:
    """Lower PERSON/ORG scores when `text` contains a code cue.

    Only lowers scores; never drops a span (the threshold filter decides that).
    Preserves `degraded`. Returns `det` unchanged if there is no code cue.
    """
    if not det.spans or not _has_code_cue(text):
        return det
    changed = False
    out: list[Span] = []
    for sp in det.spans:
        if sp.kind in _PENALIZED:
            new_score = max(0.0, sp.score - _PENALTY)
            if new_score != sp.score:
                out.append(
                    Span(
                        kind=sp.kind,
                        start=sp.start,
                        end=sp.end,
                        score=new_score,
                        text=sp.text,
                    )
                )
                changed = True
                continue
        out.append(sp)
    if not changed:
        return det
    return Detection(spans=tuple(out), degraded=det.degraded)
