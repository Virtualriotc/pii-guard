"""Mine hard-negative (guaranteed-PII-free) text from our own source tree.

The precision harness needs a "clean" corpus: text that contains ZERO real PII,
so every detector fire on it is, by construction, a false positive. Our own
Python source is the ideal source for the FP class we care about — it is dense
with the exact bait a noisy NER trips on: class/function names (`PresidioEngine`,
`StatelessMasker`), model ids (`gliner_multi_pii-v1`, `claude-opus`), dotted /
snake identifiers, UUID-shaped tokens in comments, hex, base64 — but no person,
account, card, or credential.

Why ONLY `.py` under `pii_guard/`: the docs/ markdown mentions the synthetic
fixture name ("Klara Vogelsang") and workspace strings, so it is NOT guaranteed
clean. The engine source is. We split each file into paragraph/line-group
"documents" so the harness scores realistic short spans, not one 400-line blob
(GLiNER truncates > ~384 tokens anyway).

Run:  .venv/bin/python -m tools.mine_negatives
Writes: tests/fixtures/negatives/<name>.txt  (one clean doc per file chunk)
"""

from __future__ import annotations

import re
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO / "pii_guard"
_OUT_DIR = _REPO / "tests" / "fixtures" / "negatives"

# Chunk target: a few hundred chars per doc (well under GLiNER's window) so the
# evaluator scores realistic prose/code snippets rather than one giant blob.
_CHUNK_CHARS = 600


def _chunk_text(text: str, size: int) -> list[str]:
    """Split on blank lines, then pack paragraphs into <= `size`-char chunks."""
    paras = re.split(r"\n\s*\n", text)
    chunks: list[str] = []
    buf = ""
    for p in paras:
        p = p.strip("\n")
        if not p.strip():
            continue
        if len(buf) + len(p) + 2 > size and buf:
            chunks.append(buf)
            buf = p
        else:
            buf = f"{buf}\n\n{p}" if buf else p
    if buf.strip():
        chunks.append(buf)
    return chunks


def mine() -> list[Path]:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Clear any stale mined files (keep __init__.py / hand-written fixtures).
    for old in _OUT_DIR.glob("mined_*.txt"):
        old.unlink()

    written: list[Path] = []
    py_files = sorted(_SRC_DIR.rglob("*.py"))
    for src in py_files:
        rel = src.relative_to(_SRC_DIR).as_posix().replace("/", "__")[:-3]
        text = src.read_text(encoding="utf-8")
        for i, chunk in enumerate(_chunk_text(text, _CHUNK_CHARS)):
            out = _OUT_DIR / f"mined_{rel}_{i:02d}.txt"
            out.write_text(chunk, encoding="utf-8")
            written.append(out)
    return written


if __name__ == "__main__":
    files = mine()
    total_chars = sum(f.stat().st_size for f in files)
    print(f"mined {len(files)} clean docs ({total_chars} chars) -> {_OUT_DIR}")
