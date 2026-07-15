"""Precision / recall / Fβ harness for the detection engine (W8 Step 1).

This is "how we detect false positives". It scores the real `PresidioEngine`
(or any `Engine`) against two corpora we CONTROL:

  POSITIVES  — every `synthetic_de` PII value embedded in a context sentence,
               with a KNOWN gold span. Recall on these is the leak guardrail:
               a dropped detection here is a false negative = a leak.
  NEGATIVES  — clean docs mined from our own source (`tests/fixtures/negatives/`),
               guaranteed PII-free. ANY detector fire here is a false positive.

Metrics use **presidio-research** (`presidio_evaluator`) as the primary engine:
`SpanEvaluator` (char/IoU-based — what a gate cares about) gives precision /
recall / n per entity type; `ModelError.most_common_fp_tokens("PERSON")` ranks
the hallucinated names (feeds the deny-list). Fβ uses **β=0.5**
(precision-weighted — we are tuning FOR precision while holding recall).

Because the library converts spans to IO token tags (adjacent same-type spans can
merge and distort IoU), we ALSO compute a direct char-overlap precision/recall as
a cross-check, and report both. If they diverge materially, trust neither blindly.

Offline: needs no model download. We seed the presidio-evaluator tokenizer cache
with a `spacy.blank("de")` tokenizer (no German model required).

Run:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
        .venv/bin/python -m tools.precision_eval

    # options
    --engine  presidio (default) | fake   (fake = deterministic, for smoke tests)
    --md PATH  write a markdown table block to PATH (used by docs/precision-report.md)
"""

from __future__ import annotations

import argparse
import importlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from pii_guard.contract import Detection, Engine, EntityKind
from tests.fixtures import synthetic_de as fx

_REPO = Path(__file__).resolve().parent.parent
_NEG_DIR = _REPO / "tests" / "fixtures" / "negatives"

# Blank-German tokenizer key we seed into presidio_evaluator's cache.
_TOK = "blank_de"

# Entity types we evaluate. Open-class (the FP-prone ones) + the structured kinds
# whose recall we must never drop. SECRET is scored separately (block, never span-
# masked) — we report it via the recall guardrail test, not the span evaluator.
_EVAL_ENTITIES = [
    "PERSON",
    "LOCATION",
    "ORG",
    "IBAN",
    "EMAIL",
    "PHONE",
    "DE_TAX_ID",
    "CREDIT_CARD",
    "DE_VAT_ID",
    "DE_ID_CARD",
    "DE_PLZ",
    "BIC",
    "ADDRESS",
]


@dataclass(frozen=True)
class GoldDoc:
    """A scored document: text + gold spans (empty tuple => a hard negative)."""

    text: str
    spans: tuple[tuple[str, int, int], ...]  # (kind, start, end)


# ---------------------------------------------------------------------------
# Corpus construction
# ---------------------------------------------------------------------------

def _positive_docs() -> list[GoldDoc]:
    """One doc per checksum-VALID / pattern PII case, value in a context sentence.

    Gold span = the exact [start:end) of the value inside the sentence. We include
    only cases that SHOULD be detected (checksum-valid + open-class + pattern
    kinds); the checksum-invalid cases are covered by the recall guardrail test,
    not here (they must NOT be detected, so they are not positives).
    """
    docs: list[GoldDoc] = []
    detectable = [c for c in fx.CASES if c.checksum_valid is not False]
    for case in detectable:
        sentence = fx.raw(case)  # "Der Wert lautet <value> und muss ..."
        idx = sentence.index(case.value)
        docs.append(
            GoldDoc(
                text=sentence,
                spans=((case.kind, idx, idx + len(case.value)),),
            )
        )
    # A couple of natural multi-entity sentences (PERSON + LOCATION together).
    p = fx.PERSON_NAME
    loc_text = f"Der Kunde {p} wohnt in Berlin und arbeitet in Muenchen."
    pi = loc_text.index(p)
    docs.append(
        GoldDoc(
            text=loc_text,
            spans=(
                ("PERSON", pi, pi + len(p)),
                ("LOCATION", loc_text.index("Berlin"), loc_text.index("Berlin") + 6),
                ("LOCATION", loc_text.index("Muenchen"), loc_text.index("Muenchen") + 8),
            ),
        )
    )
    return docs


def _negative_docs() -> list[GoldDoc]:
    """Every mined clean doc, with NO gold spans (any fire => a false positive)."""
    if not _NEG_DIR.exists():
        raise SystemExit(
            f"no negatives at {_NEG_DIR} — run: .venv/bin/python -m tools.mine_negatives"
        )
    docs: list[GoldDoc] = []
    for p in sorted(_NEG_DIR.glob("mined_*.txt")):
        docs.append(GoldDoc(text=p.read_text(encoding="utf-8"), spans=()))
    return docs


# ---------------------------------------------------------------------------
# presidio-evaluator adapter
# ---------------------------------------------------------------------------

def _seed_blank_tokenizer() -> None:
    """Seed presidio_evaluator's tokenizer cache with a blank German tokenizer.

    Avoids requiring a downloaded spaCy German model just for tokenization.
    """
    import spacy

    st = importlib.import_module("presidio_evaluator.span_to_tag")
    if _TOK not in st.loaded_spacy:
        st.loaded_spacy[_TOK] = spacy.blank("de")


def _to_input_sample(doc: GoldDoc):
    from presidio_evaluator import InputSample, Span

    spans = [
        Span(entity_type=k, entity_value=doc.text[s:e], start_position=s, end_position=e)
        for (k, s, e) in doc.spans
    ]
    return InputSample(
        full_text=doc.text,
        spans=spans,
        create_tags_from_span=True,
        token_model_version=_TOK,
        scheme="IO",
    )


def _engine_spans(engine: Engine, text: str) -> list[tuple[str, int, int]]:
    """Run the engine; return (kind, start, end) for evaluatable spans.

    SECRET spans are excluded from the span metric (they block, they are not span-
    masked, and there are no SECRET golds in the positive/negative corpora); they
    are covered by the recall guardrail test instead.
    """
    det: Detection = engine.detect(text, "de")
    out: list[tuple[str, int, int]] = []
    for sp in det.spans:
        if sp.kind is EntityKind.SECRET:
            continue
        out.append((sp.kind.value, sp.start, sp.end))
    return out


def _build_model(engine: Engine):
    from presidio_evaluator import InputSample, Span
    from presidio_evaluator.models import BaseModel

    class _EngineModel(BaseModel):
        def predict(self, sample, **kwargs):
            spans = _engine_spans(engine, sample.full_text)
            pred_spans = [
                Span(
                    entity_type=k,
                    entity_value=sample.full_text[s:e],
                    start_position=s,
                    end_position=e,
                )
                for (k, s, e) in spans
            ]
            tmp = InputSample(
                full_text=sample.full_text,
                spans=pred_spans,
                create_tags_from_span=True,
                token_model_version=_TOK,
                scheme="IO",
            )
            return tmp.tags

        def batch_predict(self, dataset, **kwargs):
            return [self.predict(s) for s in dataset]

    return _EngineModel()


# ---------------------------------------------------------------------------
# Direct char-span cross-check (independent of the IO-tag machinery)
# ---------------------------------------------------------------------------

@dataclass
class DirectMetrics:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else float("nan")

    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else float("nan")


def _iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    inter = max(0, hi - lo)
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union else 0.0


def _direct_score(
    engine: Engine, docs: Iterable[GoldDoc], iou_threshold: float = 0.5
) -> tuple[dict[str, DirectMetrics], int, int, Counter]:
    """Char-overlap P/R per type + FP-on-clean count + top FP PERSON tokens.

    A predicted span matches a gold span of the SAME type with IoU >=
    `iou_threshold`. FP-on-clean = predictions on the zero-gold (negative) docs.
    """
    per: dict[str, DirectMetrics] = {k: DirectMetrics() for k in _EVAL_ENTITIES}
    clean_docs = 0
    clean_docs_with_fp = 0
    fp_person_tokens: Counter = Counter()

    for doc in docs:
        preds = _engine_spans(engine, doc.text)
        golds = list(doc.spans)
        is_clean = not golds
        if is_clean:
            clean_docs += 1

        used_gold = [False] * len(golds)
        doc_has_fp = False
        for (pk, ps, pe) in preds:
            if pk not in per:
                continue
            matched = False
            for gi, (gk, gs, ge) in enumerate(golds):
                if used_gold[gi] or gk != pk:
                    continue
                if _iou((ps, pe), (gs, ge)) >= iou_threshold:
                    used_gold[gi] = True
                    matched = True
                    break
            if matched:
                per[pk].tp += 1
            else:
                per[pk].fp += 1
                doc_has_fp = True
                if pk == "PERSON":
                    fp_person_tokens[doc.text[ps:pe]] += 1
        for gi, (gk, gs, ge) in enumerate(golds):
            if not used_gold[gi] and gk in per:
                per[gk].fn += 1
        if is_clean and doc_has_fp:
            clean_docs_with_fp += 1

    return per, clean_docs, clean_docs_with_fp, fp_person_tokens


# ---------------------------------------------------------------------------
# Orchestration + reporting
# ---------------------------------------------------------------------------

@dataclass
class Report:
    lib_precision: dict[str, float]
    lib_recall: dict[str, float]
    lib_n: dict[str, int]
    lib_fbeta: dict[str, float]
    direct: dict[str, DirectMetrics]
    fp_on_clean_docs: int
    clean_docs: int
    top_fp_person: list[tuple[str, int]]

    def fp_on_clean_rate(self) -> float:
        return self.fp_on_clean_docs / self.clean_docs if self.clean_docs else 0.0


def evaluate(engine: Engine, beta: float = 0.5) -> Report:
    _seed_blank_tokenizer()
    from presidio_evaluator.evaluation import ModelError, SpanEvaluator

    docs = _positive_docs() + _negative_docs()
    samples = [_to_input_sample(d) for d in docs]

    model = _build_model(engine)
    ev = SpanEvaluator(
        model=model,
        entities_to_keep=_EVAL_ENTITIES,
        skip_words=[],  # do NOT skip stopwords: a name that is a stopword still counts
        char_based=True,
        iou_threshold=0.5,  # a gate cares about substantial overlap, not exactness
    )
    results = ev.evaluate_all(samples)
    agg = ev.calculate_score(results, beta=beta)

    lib_p = {k: agg.entity_precision_dict.get(k, float("nan")) for k in _EVAL_ENTITIES}
    lib_r = {k: agg.entity_recall_dict.get(k, float("nan")) for k in _EVAL_ENTITIES}
    lib_n = {k: agg.n_dict.get(k, 0) for k in _EVAL_ENTITIES}
    lib_fb = {
        k: SpanEvaluator.f_beta(lib_p[k], lib_r[k], beta)
        for k in _EVAL_ENTITIES
    }

    errors = [e for r in results for e in r.model_errors]
    top_fp = ModelError.most_common_fp_tokens(errors, n=20, entity="PERSON")

    direct, clean_docs, clean_fp, fp_person = _direct_score(engine, docs)

    return Report(
        lib_precision=lib_p,
        lib_recall=lib_r,
        lib_n=lib_n,
        lib_fbeta=lib_fb,
        direct=direct,
        fp_on_clean_docs=clean_fp,
        clean_docs=clean_docs,
        top_fp_person=list(top_fp) if top_fp else list(fp_person.most_common(20)),
    )


def _fmt(x: float) -> str:
    if x != x:  # nan
        return "  -  "
    return f"{x:.3f}"


def render(report: Report, beta: float = 0.5) -> str:
    lines: list[str] = []
    lines.append("| entity | n | precision | recall | Fβ(0.5) | direct P | direct R |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for k in _EVAL_ENTITIES:
        dm = report.direct[k]
        # skip rows the corpus never exercises AND never fires on
        if report.lib_n[k] == 0 and (dm.tp + dm.fp + dm.fn) == 0:
            continue
        lines.append(
            f"| {k} | {report.lib_n[k]} | {_fmt(report.lib_precision[k])} | "
            f"{_fmt(report.lib_recall[k])} | {_fmt(report.lib_fbeta[k])} | "
            f"{_fmt(dm.precision())} | {_fmt(dm.recall())} |"
        )
    lines.append("")
    lines.append(
        f"**FP-on-clean rate:** {report.fp_on_clean_docs}/{report.clean_docs} clean docs "
        f"fired a false positive = **{report.fp_on_clean_rate():.3f}**"
    )
    lines.append("")
    if report.top_fp_person:
        toks = ", ".join(f"`{t}`×{n}" for t, n in report.top_fp_person)
        lines.append(f"**Top FP PERSON tokens:** {toks}")
    else:
        lines.append("**Top FP PERSON tokens:** (none)")
    return "\n".join(lines)


def _load_engine(name: str) -> Engine:
    if name == "fake":
        from tests.fake_engine import FakeEngine  # type: ignore

        return FakeEngine()
    from pii_guard.engine import PresidioEngine

    return PresidioEngine()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="presidio", choices=["presidio", "fake"])
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--md", type=str, default=None, help="write the table to this path")
    args = ap.parse_args()

    engine = _load_engine(args.engine)
    report = evaluate(engine, beta=args.beta)
    table = render(report, beta=args.beta)
    print(table)
    if args.md:
        Path(args.md).write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
