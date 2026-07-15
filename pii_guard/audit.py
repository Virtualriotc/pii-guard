"""W6 audit log — append-only, provably leak-free (meta-plan §4.6).

Every proxy decision writes EXACTLY ONE JSONL line carrying ONLY:

    {ts, endpoint, action, counts_by_kind, latency_ms, mode}

and NOTHING else. Never a body, never a header, never a PII value. Counts are
per-entity-type integers — useful for compliance (what types, how many, blocks,
latency, posture) while impossible to reverse into the original data.

Append-only with an advisory file lock (fcntl.flock) so concurrent proxy
workers can't interleave partial lines. Parent directories are created on first
write. Default location: `~/.local/state/pii-guard/audit.jsonl` (XDG state dir).

The schema is FIXED: `record()` accepts only the six fields. There is no
parameter through which a body/header/value could be passed. `counts_by_kind`
keys are coerced to their string names (accepting `EntityKind` or `str`) and
values to `int`; anything non-conforming is dropped rather than serialized raw.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

# XDG state dir default (respects $XDG_STATE_HOME if set).
_STATE_HOME = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
_DEFAULT_AUDIT_PATH = _STATE_HOME / "pii-guard" / "audit.jsonl"

# The ONLY keys that may ever appear in an audit line. Enforced on write.
ALLOWED_FIELDS = frozenset({"ts", "endpoint", "action", "counts_by_kind", "latency_ms", "mode"})

# The ONLY keys that may appear in a human-override (allow/deny) audit line.
# hash/types/source/session are all VALUE-FREE (a content hash, kind names, a
# source label, an opaque session id) — never a raw PII value or body.

try:  # POSIX advisory lock (macOS/Linux). Absent on Windows -> best-effort no-op.
    import fcntl

    def _lock(fh) -> None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)

    def _unlock(fh) -> None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

except ImportError:  # pragma: no cover - non-POSIX fallback

    def _lock(fh) -> None:
        pass

    def _unlock(fh) -> None:
        pass


def _clean_counts(counts_by_kind: dict) -> dict[str, int]:
    """Coerce counts to {str_kind: int}. Non-conforming entries are dropped.

    Keys may be `EntityKind` (an Enum) or plain strings; we take the string
    NAME/value only — never the object repr. Values must be ints (counts).
    """
    cleaned: dict[str, int] = {}
    for key, value in (counts_by_kind or {}).items():
        # EntityKind is a str-Enum -> str(key) yields "EntityKind.IBAN"; use .value.
        name = getattr(key, "value", None)
        if name is None:
            name = key if isinstance(key, str) else str(key)
        if not isinstance(value, int) or isinstance(value, bool):
            continue  # counts are ints only; skip anything else (fail safe)
        cleaned[str(name)] = value
    return cleaned


def record(
    endpoint: str,
    action: str,
    counts_by_kind: dict,
    latency_ms: float,
    mode: str,
    path: str | os.PathLike[str] | None = None,
) -> None:
    """Append one audit line. Writes ONLY the six allowed fields.

    endpoint : the request path (e.g. "/v1/messages"); structural, no PII.
    action   : "forward" | "block" | "replaced".
    counts_by_kind : per-EntityKind counts (values only, never the data).
    latency_ms : processing latency for the decision.
    mode     : posture used ("standard" | "strict").
    path     : override the audit file location (tests); default = state dir.
    """
    audit_path = Path(path) if path is not None else _DEFAULT_AUDIT_PATH
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "endpoint": str(endpoint),
        "action": str(action),
        "counts_by_kind": _clean_counts(counts_by_kind),
        "latency_ms": float(latency_ms),
        "mode": str(mode),
    }
    # Belt-and-braces: never serialize a key outside the allowed set.
    entry = {k: v for k, v in entry.items() if k in ALLOWED_FIELDS}

    _append(audit_path, entry)


def _append(audit_path: Path, entry: dict) -> None:
    """Append one JSONL line under an advisory lock, fsync'd."""
    line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
    with audit_path.open("a", encoding="utf-8") as fh:
        _lock(fh)
        try:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            _unlock(fh)
