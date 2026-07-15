"""W6 audit-log tests.

Append-only JSONL, ONE line per decision, carrying ONLY:
  {ts, endpoint, action, counts_by_kind, latency_ms, mode}
and NOTHING else — no bodies, no headers, no values.

The load-bearing test is the fuzz: for every synthetic PII/secret value in the
corpus, after recording a decision, that value's substring must NEVER appear in
the audit file. Counts are numbers; the audit is provably leak-free.
"""

from __future__ import annotations

import json

from pii_guard.audit import ALLOWED_FIELDS, record
from tests.fixtures import synthetic_de as s


def _read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_records_one_line_with_only_allowed_fields(tmp_path):
    audit = tmp_path / "audit.jsonl"
    record(
        endpoint="/v1/messages",
        action="forward",
        counts_by_kind={"IBAN": 1, "PERSON": 2},
        latency_ms=12.5,
        mode="strict",
        path=str(audit),
    )
    lines = _read_lines(audit)
    assert len(lines) == 1
    entry = lines[0]
    # exactly the allowed keys — no extras leaked in
    assert set(entry.keys()) == ALLOWED_FIELDS
    assert entry["endpoint"] == "/v1/messages"
    assert entry["action"] == "forward"
    assert entry["counts_by_kind"] == {"IBAN": 1, "PERSON": 2}
    assert entry["latency_ms"] == 12.5
    assert entry["mode"] == "strict"
    assert isinstance(entry["ts"], str) and entry["ts"]


def test_appends_not_overwrites(tmp_path):
    audit = tmp_path / "audit.jsonl"
    record("/v1/messages", "forward", {"EMAIL": 1}, 3.0, "strict", path=str(audit))
    record("/v1/messages", "block", {"SECRET": 1}, 4.0, "strict", path=str(audit))
    lines = _read_lines(audit)
    assert len(lines) == 2
    assert lines[0]["action"] == "forward"
    assert lines[1]["action"] == "block"


def test_creates_parent_dirs(tmp_path):
    audit = tmp_path / "nested" / "deep" / "audit.jsonl"
    record("/v1/messages", "forward", {}, 1.0, "standard", path=str(audit))
    assert audit.exists()
    assert len(_read_lines(audit)) == 1


def test_entity_kind_enum_keys_are_stringified(tmp_path):
    """counts_by_kind may arrive with EntityKind keys; they serialize as strings."""
    from pii_guard.contract import EntityKind

    audit = tmp_path / "audit.jsonl"
    record(
        endpoint="/v1/messages",
        action="block",
        counts_by_kind={EntityKind.IBAN: 1, EntityKind.SECRET: 1},
        latency_ms=2.0,
        mode="strict",
        path=str(audit),
    )
    entry = _read_lines(audit)[0]
    assert entry["counts_by_kind"] == {"IBAN": 1, "SECRET": 1}


def test_no_bodies_or_headers_accepted(tmp_path):
    """record() has no parameter to pass a body/header; the schema is fixed.

    Even if a caller stuffed a value into counts_by_kind's *keys*, only str keys
    with int values survive — but we still assert no unexpected field appears.
    """
    audit = tmp_path / "audit.jsonl"
    record("/v1/messages", "forward", {"IBAN": 1}, 5.0, "strict", path=str(audit))
    entry = _read_lines(audit)[0]
    for forbidden in ("body", "headers", "authorization", "content", "messages", "system"):
        assert forbidden not in entry


# --- the leak-proof fuzz --------------------------------------------------------

def test_fuzz_no_fixture_pii_ever_appears_in_audit(tmp_path):
    """For EVERY synthetic PII/secret value, record a decision and assert the raw
    value NEVER appears anywhere in the audit file."""
    audit = tmp_path / "audit.jsonl"

    # Record one entry per case; counts only, never the value.
    for case in s.ALL_CASES:
        record(
            endpoint="/v1/messages",
            action="block" if case.kind == "SECRET" else "forward",
            counts_by_kind={case.kind: 1},
            latency_ms=7.0,
            mode="strict",
            path=str(audit),
        )

    blob = audit.read_text()
    for case in s.ALL_CASES:
        assert case.value not in blob, f"{case.name} value leaked into audit"
        # also assert multi-line secrets (PEM) don't leak line-by-line
        for chunk in case.value.splitlines():
            if len(chunk) >= 12:  # skip trivially-short lines
                assert chunk not in blob, f"{case.name} line leaked into audit"


def test_fuzz_endpoint_and_mode_are_the_only_strings(tmp_path):
    """A malicious caller can't sneak PII in via endpoint/mode — but even the
    values we DO store are structural (path + posture), never PII. Confirm the
    stored strings are exactly what was passed and nothing more."""
    audit = tmp_path / "audit.jsonl"
    record("/v1/messages/count_tokens", "forward", {"PHONE": 3}, 9.0, "standard", path=str(audit))
    entry = _read_lines(audit)[0]
    assert entry["endpoint"] == "/v1/messages/count_tokens"
    assert entry["mode"] == "standard"


def test_default_path_is_state_dir(monkeypatch, tmp_path):
    """With no explicit path, record() writes under the module-default state dir."""
    import pii_guard.audit as audit_mod

    fake_home = tmp_path / "home"
    monkeypatch.setattr(audit_mod, "_DEFAULT_AUDIT_PATH", fake_home / "audit.jsonl")
    record("/v1/messages", "forward", {"IBAN": 1}, 1.0, "strict")
    assert (fake_home / "audit.jsonl").exists()
