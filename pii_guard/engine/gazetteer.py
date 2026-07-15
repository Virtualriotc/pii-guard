"""Gazetteers — deny-list SUPPRESS + name-list BOOST (never gate).

Two independent precision mechanisms (W8 Step 3):

  (a) DENY-list suppress — the highest-value word-level lever. An OPEN-CLASS span
      (PERSON/LOCATION/ORG/ADDRESS) whose text EXACTLY matches a known non-PII
      token is dropped. The list = Python `keyword.kwlist` + soft keywords +
      builtins, common product / model / library names, and the harness's ranked
      top FP tokens. Exact whole-span match (case-insensitive), so a real name
      that merely CONTAINS a deny word ("Claudia" ⊅ "Claude", "Selfridge" ⊅
      "self") is NOT suppressed.

  (b) NAME gazetteer BOOST ONLY — a PERSON span whose text is a known German name
      gets its confidence RAISED. Membership is NEVER required: a name absent from
      the gazetteer must still flag (recall guardrail; otherwise a novel name
      leaks). Boost never lowers a score and never drops a span.

RECALL GUARDRAILS (never trade a real detection):
  * SECRET + all structured/checksummed kinds are NEVER deny-suppressed.
  * `boost_names` only ever raises PERSON scores; it removes nothing.
  * The deny list is EXACT whole-span match — never a substring.

The name gazetteer prefers `names-dataset` (Germany filter, MIT) if present +
enabled, else a small bundled list. The BOOST is low-value, so we default to the
bundled list to keep the warm engine load fast; the dataset is opt-in.
"""

from __future__ import annotations

import builtins
import keyword
import re

from pii_guard.contract import Detection, EntityKind, Span

# Builtin/keyword tokens that COLLIDE with a real name and MUST NOT be denied
# (CRITICAL C). `max` -> Max, `list` -> List (surname). Any lowercased builtin or
# keyword equal to one of these is excluded from the deny-list at build time. This
# is belt-and-suspenders: `is_denied` also refuses to deny any known-gazetteer
# name, so even a name absent from this set but present in the gazetteer survives.
_NAME_COLLIDING_TOKENS = frozenset(
    {"max", "min", "list", "sum", "id", "type", "map", "set", "dir", "hash",
     "bernhard", "nils", "tim", "ida", "sommer", "winter", "berg", "stein",
     "maximilian"}
)

# Only these kinds may be deny-suppressed (parity with the structural filter):
# SECRET + structured/checksummed kinds are protected.
_SUPPRESSIBLE = frozenset(
    {
        EntityKind.PERSON,
        EntityKind.LOCATION,
        EntityKind.ORG,
        EntityKind.ADDRESS,
    }
)

# Boost applies only to PERSON (LOCATION/ORG are handled by thresholds, not names).
_BOOST_KIND = EntityKind.PERSON

# Confidence floor a known-name PERSON span is raised to (never lowered below the
# original). Low enough to sit under any PERSON threshold Step 4 sets, so the
# boost only ever HELPS recall, never re-introduces an FP.
_NAME_BOOST_FLOOR = 0.85


def _build_denylist() -> frozenset[str]:
    """Assemble the lowercase deny-list of known non-PII tokens.

    CRITICAL C recall fix: keywords + CURATED builtins (the blanket `dir(builtins)`
    used to deny `max`/`list`/`min`/... which are real first names/surnames). We
    subtract `_NAME_COLLIDING_TOKENS` from every source so a name never enters the
    deny-list; `is_denied` layers a second guard (never deny a gazetteer name).
    """
    deny: set[str] = set()
    deny.update(k.lower() for k in keyword.kwlist)
    deny.update(k.lower() for k in keyword.softkwlist)
    deny.update(name.lower() for name in dir(builtins))
    # Never deny a builtin/keyword token that collides with a real name.
    deny -= _NAME_COLLIDING_TOKENS

    # Product / model / library / role names a noisy NER scores as PERSON/ORG.
    products = {
        "claude", "gpt", "gemini", "llama", "mistral", "openai", "anthropic",
        "gliner", "presidio", "spacy", "python", "pytest", "torch", "pytorch",
        "transformers", "huggingface", "aiohttp", "json", "toml", "regex",
        "code", "user", "assistant", "system", "human", "model", "agent",
        "proxy", "engine", "masker", "walk", "policy", "config", "session",
        "guard", "nonce", "caller", "allowlist", "gazetteer",
    }
    deny.update(products)

    # Harness-ranked top FP PERSON tokens (from docs/precision-report.md). These
    # are the empirically-observed hallucinated "names" in our own source. Add new
    # ones here as the harness surfaces them on real logs.
    top_fp = {
        "name", "person", "self", "point", "local", "property",
        "kind", "entitykind", "type", "text", "value", "start", "end",
        "hash", "source", "token", "secret", "key",
        "reviewer", "recognizer", "handler", "required", "role",
    }
    deny.update(top_fp)

    # Multi-word product phrases GLiNER scores as ONE PERSON span (exact whole-
    # span match, so a real two-word name is unaffected). Whack-a-mole is bounded:
    # only obvious non-person product names go here; the rest is Step 4/5's job.
    multiword = {
        "claude code", "claude opus", "claude sonnet", "claude haiku",
        "claude code's", "chat gpt", "github copilot",
    }
    deny.update(multiword)
    return frozenset(deny)


_DENYLIST = _build_denylist()


def is_denied(text: str) -> bool:
    """True iff the WHOLE trimmed span (case-insensitive) is a known non-PII word.

    Exact match only: 'Claude' -> True, 'Claudia' -> False, 'self' -> True,
    'Selfridge' -> False. A multi-word span is denied only if the full string
    matches (so 'Bertram Hufnagel' is never denied).

    RECALL GUARD (CRITICAL C): a token the NAME gazetteer recognizes is NEVER
    denied, even if it also happens to be a builtin/keyword ('Max' -> a name, not
    `max()`). This layers on top of the build-time `_NAME_COLLIDING_TOKENS`
    subtraction so a name absent from that set but present in the gazetteer still
    survives. Bias: keep the detection (block) whenever the span looks like a name.
    """
    tok = text.strip()
    if not tok:
        return False
    if is_known_name(tok):
        return False
    return tok.lower() in _DENYLIST


def strip_denylist_noise(det: Detection, text: str | None = None) -> Detection:
    """Drop OPEN-CLASS spans whose text exactly matches a deny word.

    SECRET + structured kinds are never touched. Preserves `degraded`.
    """
    if not det.spans:
        return det
    kept = tuple(
        sp
        for sp in det.spans
        if sp.kind not in _SUPPRESSIBLE or not is_denied(sp.text)
    )
    if len(kept) == len(det.spans):
        return det
    return Detection(spans=kept, degraded=det.degraded)


# ---------------------------------------------------------------------------
# Name gazetteer (BOOST only)
# ---------------------------------------------------------------------------

# A small bundled German first/last name list — enough to exercise the boost with
# no heavy dependency. `names-dataset` (Germany filter) supersedes this when
# enabled. Deliberately small: the boost is a nudge, not a gate.
_BUNDLED_NAMES = frozenset(
    n.lower()
    for n in (
        # common German first names
        "Michael", "Thomas", "Andreas", "Christian", "Stefan", "Peter", "Klaus",
        "Wolfgang", "Jürgen", "Günter", "Nicole", "Sandra", "Sabine", "Petra",
        "Claudia", "Klara", "Anna", "Maria", "Julia", "Katharina", "Bertram",
        "Lukas", "Felix", "Hans", "Karl", "Frank", "Markus", "Martin",
        # single-token first names that COLLIDE with a Python builtin/keyword and
        # were being deny-suppressed (CRITICAL C): Max -> max(), etc. Listing them
        # here (a) boosts them and (b) forces `is_denied` to never suppress them.
        "Max", "Maximilian", "Bernhard", "Nils", "Tim", "Ida",
        # common German surnames
        "Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Wagner",
        "Becker", "Hoffmann", "Vogelsang", "Hufnagel", "Bauer", "Wolf", "Koch",
        # surnames that collide with an English word / builtin (e.g. `List`).
        "List", "Sommer", "Winter", "Berg", "Stein",
    )
)


class _NameGazetteer:
    """Membership test over German names. Lazily loads names-dataset if enabled."""

    def __init__(self, use_dataset: bool = False) -> None:
        self._use_dataset = use_dataset
        self._nd = None

    def _dataset(self):
        if self._nd is None and self._use_dataset:
            try:  # optional heavy dep; fall back to bundled on any failure
                from names_dataset import NameDataset

                self._nd = NameDataset()
            except Exception:
                self._use_dataset = False
        return self._nd

    def contains(self, token: str) -> bool:
        tok = token.strip()
        if not tok:
            return False
        if tok.lower() in _BUNDLED_NAMES:
            return True
        nd = self._dataset()
        if nd is not None:
            try:
                r = nd.search(tok)
                return bool(r.get("first_name") or r.get("last_name"))
            except Exception:
                return False
        return False


_GAZ = _NameGazetteer(use_dataset=False)


# Split a token on the dotted/snake/hyphen joiners a real name gets disguised by
# in Claude Code payloads (`klara_vogelsang`, `klara.vogelsang`, `klara-vogelsang`).
_NAME_JOINER_RE = re.compile(r"[._\-]+")


def is_known_name(text: str) -> bool:
    """True iff `text` resolves to a known German name.

    A whitespace token is a known name if the gazetteer contains it directly, OR
    — RECALL FIX for the confirmed lowercase-snake leak — if it is a dotted/snake/
    hyphen-joined token (`klara_vogelsang`, `klara.vogelsang`, `klara-vogelsang`)
    whose EVERY alphabetic segment is a known name. GLiNER scores such a disguised
    name low (`klara_vogelsang` ~0.45) and the boost never fired because the whole
    token was not in the list; splitting on the joiner recovers it, boosts it over
    the PERSON floor, and blocks. A joined token with ANY non-name segment (a code
    identifier like `set_defaults`) is NOT a known name -> unaffected.

    Used only to BOOST (and to exempt from structural suppression) — never to gate.
    A False result must never drop a span.
    """
    for tok in text.split():
        if _GAZ.contains(tok):
            return True
        segs = [s for s in _NAME_JOINER_RE.split(tok) if s]
        if len(segs) >= 2 and all(_GAZ.contains(s) for s in segs):
            return True
    return False


def boost_names(det: Detection) -> Detection:
    """Raise the score of PERSON spans that are known German names.

    Never lowers a score, never drops a span. A PERSON not in the gazetteer is
    returned UNCHANGED (recall guardrail — the boost is additive only).
    """
    if not det.spans:
        return det
    changed = False
    out: list[Span] = []
    for sp in det.spans:
        if sp.kind is _BOOST_KIND and is_known_name(sp.text) and sp.score < _NAME_BOOST_FLOOR:
            out.append(
                Span(
                    kind=sp.kind,
                    start=sp.start,
                    end=sp.end,
                    score=_NAME_BOOST_FLOOR,
                    text=sp.text,
                )
            )
            changed = True
        else:
            out.append(sp)
    if not changed:
        return det
    return Detection(spans=tuple(out), degraded=det.degraded)
