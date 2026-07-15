"""FIX 3 latency benchmark — a realistic 10-turn growing-history conversation.

Claude Code re-sends the ENTIRE message history every turn, so per-turn cost grows
with the conversation. This measures wall-clock time to run the full guard path
(walk -> engine.detect -> masker -> policy) over a growing history, WITH the
bounded-LRU detect() cache vs WITHOUT it, on the warm real engine.

Run:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \\
        .venv/bin/python -m tools.bench_latency

Reports per-turn latency (cache on/off), total, speedup, and cache hit rate. No
network, no PII leaves the process (all synthetic).
"""

from __future__ import annotations

import json
import time
from dataclasses import replace

from pii_guard.config import Config
from pii_guard.engine import CachedEngine, PresidioEngine
from pii_guard.masker import StatelessMasker
from pii_guard.walk import redact_json
from tests.fixtures import synthetic_de as s

_KEY = b"\x33" * 32
_SESSION = "bench-session"


def _turn_pair(i: int) -> list:
    """One user turn + one assistant tool_result (~2-3 KB of realistic content)."""
    # benign prose + code + a mask-class PII (email/IBAN) so masking actually runs
    prose = (
        f"Turn {i}: Bitte analysiere das Modul und erklaere den Plan. "
        "Der Code nutzt einen Cache und eine Queue. "
    ) * 6
    tool_out = (
        f"def handler_{i}(req):\n    return process(req)\n"
        f"# contact ops at team{i}@example.de for the build log\n"
        f"IBAN on file: {s.IBAN_VALID}\n"
        + ("log line: request processed ok; latency 12ms; status 200\n" * 12)
    )
    return [
        {"role": "user", "content": [{"type": "text", "text": prose}]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": f"toolu_{i}", "content": tool_out}
            ],
        },
    ]


def _run_conversation(engine, turns: int = 10) -> list[float]:
    """Send a GROWING history (turn N re-sends turns 1..N) and time each turn."""
    masker = StatelessMasker()
    cfg = replace(Config(), mode="standard")  # standard: names masked, so we forward
    history: list = []
    per_turn: list[float] = []
    for i in range(1, turns + 1):
        history.extend(_turn_pair(i))
        body = json.dumps({"messages": history}, ensure_ascii=False).encode("utf-8")
        t0 = time.monotonic()
        redact_json(body, engine, masker, _KEY, cfg, session_id=_SESSION)
        per_turn.append((time.monotonic() - t0) * 1000.0)
    return per_turn


def _kb(turns: int) -> float:
    history: list = []
    for i in range(1, turns + 1):
        history.extend(_turn_pair(i))
    return len(json.dumps({"messages": history}).encode("utf-8")) / 1024.0


def main() -> None:
    print("warming engine (GLiNER load + dummy inference)...")
    base = PresidioEngine()
    print(f"NER backend: {base.ner_backend}\n")

    turns = 10
    print(f"payload size at turn {turns}: {_kb(turns):.1f} KB (full re-sent history)\n")

    # WITHOUT cache
    off = _run_conversation(base, turns)
    # WITH cache (fresh wrapper; warm underlying engine)
    cached = CachedEngine(base)
    on = _run_conversation(cached, turns)

    print(f"{'turn':>4}  {'no-cache ms':>12}  {'cache ms':>10}  {'speedup':>8}")
    for i, (a, b) in enumerate(zip(off, on), start=1):
        print(f"{i:>4}  {a:>12.1f}  {b:>10.1f}  {a / b if b else 0:>7.1f}x")

    print(
        f"\nno-cache: total {sum(off):.0f} ms, mean {sum(off) / turns:.1f} ms/turn, "
        f"max {max(off):.1f} ms"
    )
    print(
        f"cache:    total {sum(on):.0f} ms, mean {sum(on) / turns:.1f} ms/turn, "
        f"max {max(on):.1f} ms"
    )
    print(f"cache hit rate: {cached.hits}/{cached.hits + cached.misses} "
          f"({100 * cached.hits / max(1, cached.hits + cached.misses):.0f}%)")
    print(f"target: < 2000 ms/turn for few-KB/turn -> "
          f"{'MET' if max(on) < 2000 else 'MISSED'} (cache max {max(on):.0f} ms)")


if __name__ == "__main__":
    main()
