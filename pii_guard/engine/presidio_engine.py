"""PresidioEngine — the warm, in-process detection engine (W2).

Three layers, run per `detect(text)` call, results merged into one `Detection`:

  Layer 1  Structured + checksummed regex (Presidio PatternRecognizers, run
           directly with nlp_artifacts=None — no spaCy pipeline needed):
             IBAN (mod-97), CREDIT_CARD (Luhn), DE_TAX_ID (ISO 7064 MOD 11,10),
             EMAIL, PHONE, plus pattern/context-only DE_VAT_ID / DE_ID_CARD /
             DE_PLZ / BIC / ADDRESS.
           Checksum-INVALID values are rejected by the recognizer's
           validate_result(), so they never surface as their structured kind.

  Layer 2  German NER for PERSON / LOCATION / ORG via GLiNER
           (urchade/gliner_multi_pii-v1, mDeBERTa backbone, Apache-2.0). Runs
           fully offline (HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE). Recall-tuned
           for PERSON via a low threshold. If GLiNER is unavailable, falls back
           to spaCy de_core_news_lg with a logged TODO (never blocks).

  Layer 3  Secrets -> EntityKind.SECRET (secrets.py: prefix recognizers +
           Shannon entropy). False-negative-weighted.

Warm-loaded at construction: the NER model is loaded once in __init__ and warmed
with a dummy inference so the first real call is fast.

Never loads Presidio LMRecognizer / RemoteRecognizer (would call an external
LLM). No I/O beyond the one-time model load. No PII value is logged.
"""

from __future__ import annotations

import contextlib
import logging
import os

# Enforce offline model loading before any HF import happens downstream.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from presidio_analyzer import EntityRecognizer  # noqa: E402
from presidio_analyzer.predefined_recognizers.country_specific.germany.de_id_card_recognizer import (  # noqa: E402
    DeIdCardRecognizer,
)
from presidio_analyzer.predefined_recognizers.country_specific.germany.de_plz_recognizer import (  # noqa: E402
    DePlzRecognizer,
)
from presidio_analyzer.predefined_recognizers.country_specific.germany.de_tax_id_recognizer import (  # noqa: E402
    DeTaxIdRecognizer,
)
from presidio_analyzer.predefined_recognizers.country_specific.germany.de_vat_id_recognizer import (  # noqa: E402
    DeVatIdRecognizer,
)
from presidio_analyzer.predefined_recognizers.generic.credit_card_recognizer import (  # noqa: E402
    CreditCardRecognizer,
)
from presidio_analyzer.predefined_recognizers.generic.email_recognizer import (  # noqa: E402
    EmailRecognizer,
)
from presidio_analyzer.predefined_recognizers.generic.iban_recognizer import (  # noqa: E402
    IbanRecognizer,
)
from presidio_analyzer.predefined_recognizers.generic.phone_recognizer import (  # noqa: E402
    PhoneRecognizer,
)

from pii_guard.contract import Detection, EntityKind, Span  # noqa: E402
from pii_guard.context_penalty import apply_context_penalty  # noqa: E402
from pii_guard.thresholds import apply_thresholds  # noqa: E402
from pii_guard.engine.de_recognizers import BicRecognizer, DeAddressRecognizer  # noqa: E402
from pii_guard.engine.gazetteer import boost_names, strip_denylist_noise  # noqa: E402
from pii_guard.engine.secrets import secret_recognizers  # noqa: E402
from pii_guard.engine.structural_filter import strip_structural_noise  # noqa: E402

log = logging.getLogger("pii_guard.engine")

# GLiNER model id + the labels we ask it for, mapped to our EntityKind.
GLINER_MODEL = "urchade/gliner_multi_pii-v1"
_GLINER_LABELS = ["person", "location", "organization"]
_GLINER_LABEL_MAP = {
    "person": EntityKind.PERSON,
    "location": EntityKind.LOCATION,
    "organization": EntityKind.ORG,
}
# Recall-tuned: PERSON threshold is deliberately low (missing a name is the
# costly error). LOCATION/ORG a touch higher to hold down noise.
_GLINER_THRESHOLD = 0.35
_PERSON_THRESHOLD = 0.30

# GLiNER's window is 384 tokens; text longer than that is SILENTLY TRUNCATED by
# the model (recall loss on long tool-result payloads). We chunk on whitespace
# well under the window and run all chunks in ONE batched forward pass, then map
# each chunk's spans back to absolute offsets. Overlap catches names straddling
# a chunk boundary; duplicates are collapsed by the overlap resolver.
_GLINER_CHUNK_CHARS = 1300  # ~300-360 mDeBERTa tokens for German prose (< 384 window)
_GLINER_CHUNK_OVERLAP = 80  # chars of overlap between adjacent chunks

# Map Presidio predefined-recognizer entity names -> our EntityKind.
_PRESIDIO_ENTITY_MAP = {
    "IBAN_CODE": EntityKind.IBAN,
    "CREDIT_CARD": EntityKind.CREDIT_CARD,
    "DE_TAX_ID": EntityKind.DE_TAX_ID,
    "EMAIL_ADDRESS": EntityKind.EMAIL,
    "PHONE_NUMBER": EntityKind.PHONE,
    "DE_VAT_ID": EntityKind.DE_VAT_ID,
    "DE_ID_CARD": EntityKind.DE_ID_CARD,
    "DE_PLZ": EntityKind.DE_PLZ,
    "BIC": EntityKind.BIC,
    "ADDRESS": EntityKind.ADDRESS,
    "SECRET": EntityKind.SECRET,
}

# Precedence when spans overlap: lower rank wins. Secrets first (block), then
# checksummed structured ids, then other structured, then open-class NER.
_KIND_RANK = {
    EntityKind.SECRET: 0,
    EntityKind.IBAN: 1,
    EntityKind.CREDIT_CARD: 1,
    EntityKind.DE_TAX_ID: 1,
    EntityKind.EMAIL: 2,
    EntityKind.PHONE: 2,
    EntityKind.DE_VAT_ID: 3,
    EntityKind.DE_ID_CARD: 3,
    EntityKind.DE_PLZ: 3,
    EntityKind.BIC: 3,
    EntityKind.ADDRESS: 4,
    EntityKind.PERSON: 5,
    EntityKind.LOCATION: 5,
    EntityKind.ORG: 5,
}


def _build_pattern_recognizers(
    language: str, entropy_secret: bool = False
) -> list[EntityRecognizer]:
    """Layer 1 + pattern/context DE recognizers + secrets, run directly.

    We call each recognizer's .analyze(text, entities, nlp_artifacts=None)
    ourselves rather than going through AnalyzerEngine, so no spaCy NLP pipeline
    (and its model download) is required just for tokenization.

    `entropy_secret` (default off) enables the Shannon-entropy backstop; by
    default only KNOWN credential shapes (prefix/PEM/kv) hard-block as SECRET.
    """
    recs: list[EntityRecognizer] = [
        IbanRecognizer(supported_language=language),
        CreditCardRecognizer(supported_language=language),
        DeTaxIdRecognizer(supported_language=language),
        EmailRecognizer(supported_language=language),
        PhoneRecognizer(supported_language=language),
        DeVatIdRecognizer(supported_language=language),
        DeIdCardRecognizer(supported_language=language),
        DePlzRecognizer(supported_language=language),
        BicRecognizer(supported_language=language),
        DeAddressRecognizer(supported_language=language),
    ]
    recs.extend(secret_recognizers(language, entropy=entropy_secret))
    return recs


class PresidioEngine:
    """Warm, in-process PII/secrets detector. Implements the Engine protocol."""

    def __init__(self, language: str = "de", entropy_secret: bool = False) -> None:
        self.language = language
        self._pattern_recognizers = _build_pattern_recognizers(language, entropy_secret)
        self._ner_backend = "none"
        self._gliner = None
        self._spacy = None
        self._torch = None
        self._load_ner()
        self._warm()

    # -- model loading ------------------------------------------------------

    def _load_ner(self) -> None:
        """Load GLiNER (primary); fall back to spaCy de_core_news_lg."""
        try:
            import torch
            from gliner import GLiNER  # local import: heavy dependency

            # Deterministic inference (no sampling): eval mode + no_grad at call.
            self._gliner = GLiNER.from_pretrained(GLINER_MODEL)
            self._gliner.eval()
            # Use all cores for CPU inference (bounded by the box).
            try:
                torch.set_num_threads(max(1, os.cpu_count() or 1))
            except Exception:  # pragma: no cover
                pass
            self._torch = torch
            self._ner_backend = "gliner"
            log.info("engine: NER backend = GLiNER (%s)", GLINER_MODEL)
            return
        except Exception as exc:  # pragma: no cover - exercised only on failure
            log.warning(
                "engine: GLiNER unavailable (%s); falling back to spaCy. "
                "TODO: install/download %s for full recall.",
                type(exc).__name__,
                GLINER_MODEL,
            )
        try:
            import spacy

            self._spacy = spacy.load("de_core_news_lg")
            self._ner_backend = "spacy"
            log.info("engine: NER backend = spaCy de_core_news_lg (fallback)")
        except Exception as exc:  # pragma: no cover
            log.error(
                "engine: no NER backend available (%s). Open-class PII "
                "(PERSON/LOCATION/ORG) will NOT be detected. TODO: install a "
                "German NER model.",
                type(exc).__name__,
            )
            self._ner_backend = "none"

    def _warm(self) -> None:
        """Prime every code path with a dummy inference (no real PII)."""
        try:
            self.detect("Warmlauf Test 123", language=self.language)
        except Exception:  # pragma: no cover
            log.exception("engine: warm-up inference failed")

    # -- detection ----------------------------------------------------------

    def detect(self, text: str, language: str = "de") -> Detection:
        if not text:
            return Detection(spans=())

        spans: list[Span] = []
        patt_spans, patt_degraded = self._run_patterns(text, language)
        ner_spans, ner_degraded = self._run_ner(text)
        spans.extend(patt_spans)
        spans.extend(ner_spans)

        merged = _resolve_overlaps(spans)
        # Fail closed (HIGH #5): if a required recognizer threw or the NER backend
        # is unavailable/crashed, the span set is INCOMPLETE — mark degraded so
        # policy blocks rather than trusting a partial scan.
        det = Detection(spans=tuple(merged), degraded=patt_degraded or ner_degraded)
        # W8 precision post-filters (order matters; each protects SECRET +
        # structured kinds, so recall on those is never touched):
        #   1. structural — drop OPEN-CLASS spans over code-shaped tokens
        #      (UUID/hex/base64/URL/path/dotted-snake identifier).
        #   2. deny-list  — drop OPEN-CLASS spans whose text is exactly a known
        #      non-PII word (keyword/builtin/product name/top FP token).
        #   3. name boost — RAISE (never lower/drop) PERSON scores that are known
        #      German names. Additive only: a novel name still flags (recall).
        #   4. context penalty — lower PERSON/ORG scores when code cues
        #      (import/class/def/model/gpt/llama/...) are present. Only lowers;
        #      the threshold then decides. A ~0.998 real name survives the penalty.
        #   5. per-entity thresholds — drop spans below their calibrated floor
        #      (PERSON raised to 0.5; checksummed + PHONE kept low so no real id is
        #      dropped). SECRET never thresholded. Runs LAST (after boost + penalty)
        #      so a boosted known name clears the floor and a penalized FP drops.
        det = strip_structural_noise(det, text)
        det = strip_denylist_noise(det, text)
        det = boost_names(det)
        det = apply_context_penalty(det, text)
        det = apply_thresholds(det)
        return det

    def _run_patterns(self, text: str, language: str) -> tuple[list[Span], bool]:
        """Run the pattern recognizers. Returns (spans, degraded).

        `degraded` is True if ANY recognizer raised — a skipped recognizer means
        we may have missed a structured id/secret, so we cannot forward safely.
        """
        out: list[Span] = []
        degraded = False
        for rec in self._pattern_recognizers:
            try:
                results = rec.analyze(text, rec.supported_entities, nlp_artifacts=None)
            except Exception:  # a bad recognizer must not silently drop detection
                log.exception("engine: recognizer %s failed", type(rec).__name__)
                degraded = True
                continue
            for r in results or []:
                kind = _PRESIDIO_ENTITY_MAP.get(r.entity_type)
                if kind is None:
                    continue
                out.append(
                    Span(
                        kind=kind,
                        start=r.start,
                        end=r.end,
                        score=float(r.score),
                        text=text[r.start : r.end],
                    )
                )
        return out, degraded

    def _run_ner(self, text: str) -> tuple[list[Span], bool]:
        """Run open-class NER. Returns (spans, degraded).

        `degraded` is True when the NER backend is unavailable ("none") for
        non-empty text (we could not run open-class detection at all) or when the
        NER inference raised — either way we CANNOT clear open-class PII, so the
        request must fail closed (HIGH #5).
        """
        if self._ner_backend == "gliner":
            return self._run_gliner(text)
        if self._ner_backend == "spacy":
            return self._run_spacy(text)
        # No NER backend: open-class detection did not run. Non-empty text can
        # carry a name we cannot see -> degraded (fail closed).
        return [], bool(text.strip())

    def _gliner_infer(self, texts: list[str]) -> list[list[dict]]:
        """Raw GLiNER inference over `texts`. May raise (caller handles retry)."""
        assert self._gliner is not None
        import warnings

        ctx = self._torch.no_grad() if self._torch is not None else _nullctx()
        with ctx, warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            if len(texts) == 1:
                return [
                    self._gliner.predict_entities(
                        texts[0], _GLINER_LABELS, threshold=_PERSON_THRESHOLD
                    )
                ]
            return self._gliner.batch_predict_entities(
                texts, _GLINER_LABELS, threshold=_PERSON_THRESHOLD
            )

    def _gliner_healthy(self) -> bool:
        """Bounded health-check: a tiny dummy inference to see if NER recovered.

        Used ONLY after a transient inference failure, before the single retry.
        Returns True iff the dummy inference runs without raising. Cheap (one very
        short input). A False here means the backend is really down -> stay
        degraded (fail closed)."""
        try:
            self._gliner_infer(["ok"])
            return True
        except Exception:
            return False

    def _run_gliner(self, text: str) -> tuple[list[Span], bool]:
        """Run GLiNER with a bounded health-check + ONE retry on transient failure.

        W8 #6: a MOMENTARY NER glitch should not fail-closed-block a whole session.
        On the first exception we run a bounded health-check; if it passes, we retry
        the real inference ONCE. Only if the health-check fails OR the retry also
        raises do we return `degraded=True` (persistent outage -> block, fail
        closed). A recovered transient failure returns spans with degraded=False.
        """
        assert self._gliner is not None
        chunks = _chunk(text, _GLINER_CHUNK_CHARS, _GLINER_CHUNK_OVERLAP)
        offsets = [off for off, _ in chunks]
        texts = [t for _, t in chunks]
        try:
            batched = self._gliner_infer(texts)
        except Exception:
            # Transient? Health-check the backend, then retry once.
            log.warning("engine: GLiNER inference failed; health-check + 1 retry")
            if not self._gliner_healthy():
                log.exception("engine: GLiNER health-check failed -> degraded")
                return [], True  # persistent outage: fail closed (block)
            try:
                batched = self._gliner_infer(texts)  # single retry
            except Exception:
                log.exception("engine: GLiNER retry failed -> degraded")
                return [], True  # still failing: fail closed (block)

        out: list[Span] = []
        for base, ents in zip(offsets, batched):
            for e in ents:
                kind = _GLINER_LABEL_MAP.get(e["label"])
                if kind is None:
                    continue
                score = float(e["score"])
                # PERSON keeps the low threshold; LOCATION/ORG need a bit more.
                if kind is not EntityKind.PERSON and score < _GLINER_THRESHOLD:
                    continue
                start, end = base + int(e["start"]), base + int(e["end"])
                out.append(
                    Span(kind=kind, start=start, end=end, score=score, text=text[start:end])
                )
        return out, False

    def _run_spacy(self, text: str) -> tuple[list[Span], bool]:  # pragma: no cover - fallback
        assert self._spacy is not None
        label_map = {
            "PER": EntityKind.PERSON,
            "PERSON": EntityKind.PERSON,
            "LOC": EntityKind.LOCATION,
            "GPE": EntityKind.LOCATION,
            "ORG": EntityKind.ORG,
        }
        out: list[Span] = []
        try:
            ents = self._spacy(text).ents
        except Exception:  # spaCy crashed -> degraded (fail closed)
            log.exception("engine: spaCy inference failed")
            return [], True
        for ent in ents:
            kind = label_map.get(ent.label_)
            if kind is None:
                continue
            out.append(
                Span(
                    kind=kind,
                    start=ent.start_char,
                    end=ent.end_char,
                    score=0.85,  # spaCy gives no confidence; fixed nominal
                    text=ent.text,
                )
            )
        return out, False

    @property
    def ner_backend(self) -> str:
        """'gliner' | 'spacy' | 'none' — for diagnostics / benchmarking."""
        return self._ner_backend


# Above this score a SECRET came from a reserved-prefix/PEM recognizer (a real
# credential); below it, from the heuristic entropy scanner. A structured id
# (IBAN/CC/DE_TAX_ID/...) that shares bytes with a *heuristic* SECRET is the
# structured id — an IBAN is not a credential just because it is high-entropy.
_ENTROPY_SECRET_MAX_SCORE = 0.85


def _rank(s: Span) -> int:
    """Precedence rank (lower wins). A low-score (entropy) SECRET is demoted
    below structured kinds so it cannot mask a real IBAN/card/tax-id."""
    if s.kind is EntityKind.SECRET and s.score < _ENTROPY_SECRET_MAX_SCORE:
        return 4  # heuristic secret: below structured, above open-class NER
    return _KIND_RANK.get(s.kind, 9)


@contextlib.contextmanager
def _nullctx():  # pragma: no cover - only used when torch is absent
    yield


def _chunk(text: str, size: int, overlap: int) -> list[tuple[int, str]]:
    """Split `text` into (offset, chunk) windows <= `size` chars with `overlap`.

    Splits are nudged to the nearest whitespace before the hard boundary so a
    token/name is not cut mid-word. Adjacent chunks overlap by `overlap` chars so
    an entity straddling a boundary is still seen whole in one of them (the
    overlap resolver then collapses the duplicate). Short text -> one chunk.
    """
    if len(text) <= size:
        return [(0, text)]
    out: list[tuple[int, str]] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            # back up to the last whitespace within the window (keep words whole)
            ws = text.rfind(" ", start + size - overlap, end)
            if ws > start:
                end = ws
        out.append((start, text[start:end]))
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return out


def _resolve_overlaps(spans: list[Span]) -> list[Span]:
    """Drop lower-precedence spans that overlap a higher-precedence one.

    Precedence = (_rank, then higher score, then longer span). Two spans of the
    same kind that overlap are collapsed to the better one, so we never emit
    duplicate/nested detections of the same value.
    """
    if not spans:
        return []

    def sort_key(s: Span) -> tuple[int, float, int]:
        return (_rank(s), -s.score, -(s.end - s.start))

    ordered = sorted(spans, key=sort_key)
    kept: list[Span] = []
    for s in ordered:
        overlaps = any(s.start < k.end and k.start < s.end for k in kept)
        if not overlaps:
            kept.append(s)
    kept.sort(key=lambda s: s.start)
    return kept
