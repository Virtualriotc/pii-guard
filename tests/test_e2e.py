"""End-to-end: the REAL detection engine driven through `build_transformer`.

This is the integration proof that the wired path (pipeline -> images -> walk ->
policy -> masker -> audit) actually blocks/masks with the production PresidioEngine
(GLiNER NER + Presidio structured + secrets), not the FakeEngine the unit tests
use. The engine is slow to load (~50s warm), so it is constructed ONCE via a
module-scoped fixture.

All PII here is SYNTHETIC/invented. No real person, account, or credential. No
raw PII value is ever printed or asserted into test output.

Cases (from the integration spec):
  (a) a /v1/messages body with a synthetic German customer NAME in a tool_result
      -> STRICT blocks; the name is absent from any forwarded bytes.
  (b) a lone synthetic IBAN in a short prompt -> masked & forwarded (raw IBAN
      absent, an IBAN_ placeholder present).
  (c) a 12-row synthetic customer CSV -> blocked.
  (d) a body with an image block + mask_images=false -> blocked.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace

import pytest

from pii_guard.config import Config
from pii_guard.pipeline import build_transformer

# --- synthetic, invented PII (never real) ----------------------------------
CUSTOMER_NAME = "Friedhelm Brackwasser"  # invented German name
# Synthetic valid German IBAN (mod-97 == 1); not a real account.
IBAN = "DE09100100101234567890"
SESSION_ID = "e2e-session-1"
CTX = {"path": "/v1/messages", "method": "POST", "session_key": SESSION_ID.encode()}


@pytest.fixture(scope="module")
def engine():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from pii_guard.engine import PresidioEngine

    return PresidioEngine("de")


@pytest.fixture()
def audit_to_tmp(tmp_path, monkeypatch):
    """Redirect the audit log to a temp file (assert no PII lands in it)."""
    from pii_guard import audit

    path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(audit, "_DEFAULT_AUDIT_PATH", path)
    return path


def _transform(engine, cfg=None):
    return build_transformer(engine, cfg or Config())


# --- (a) customer NAME in a tool_result -> STRICT block --------------------
def test_customer_name_in_tool_result_blocks(engine, audit_to_tmp):
    """A DB/MCP tool_result carrying a customer name must block in STRICT mode
    (opt-in), and the raw name must never appear in anything we would forward.
    (In the default STANDARD preset this same name is masked + forwarded instead —
    see the real-engine standard check; strict is the paranoid opt-in.)"""
    tool_result_content = json.dumps(
        {"rows": [{"id": 1, "name": CUSTOMER_NAME, "status": "active"}]},
        ensure_ascii=False,
    )
    body = json.dumps(
        {
            "model": "claude-x",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": tool_result_content,
                        }
                    ],
                }
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")

    decision = _transform(engine, replace(Config(), mode="strict"))(body, CTX)

    assert decision.action == "block"
    # Nothing forwarded on a block; and the name must not appear in any bytes.
    forwarded = decision.masked_body or b""
    assert CUSTOMER_NAME.encode("utf-8") not in forwarded
    # The block reason names a TYPE, never the raw value.
    assert CUSTOMER_NAME not in (decision.reason or "")
    # Audit line written with counts only, no raw name.
    audit_bytes = audit_to_tmp.read_bytes() if audit_to_tmp.exists() else b""
    assert CUSTOMER_NAME.encode("utf-8") not in audit_bytes


# --- (b) lone IBAN in a short prompt -> masked & forwarded ------------------
def test_lone_iban_is_masked_and_forwarded(engine, audit_to_tmp):
    """A single structured, high-precision IBAN in short normal text is masked
    (deterministic) and forwarded — not blocked."""
    body = json.dumps(
        {
            "model": "claude-x",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Bitte ueberweise auf {IBAN} den Betrag."}
                    ],
                }
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")

    decision = _transform(engine)(body, CTX)

    assert decision.action == "forward"
    assert decision.masked_body is not None
    forwarded = decision.masked_body
    # Raw IBAN gone; an IBAN_ placeholder present in its place.
    assert IBAN.encode("utf-8") not in forwarded
    assert b"IBAN_" in forwarded
    # Audit never carries the raw IBAN.
    audit_bytes = audit_to_tmp.read_bytes() if audit_to_tmp.exists() else b""
    assert IBAN.encode("utf-8") not in audit_bytes


# --- (c) 12-row customer CSV -> blocked (bulk source) ----------------------
def test_bulk_customer_csv_blocks(engine, audit_to_tmp):
    """A 12-row CSV of customers (name,iban,email per row) is a bulk PII source
    and must block, not mask."""
    rows = ["name,iban,email"]
    for i in range(12):
        rows.append(
            f"Kunde{i} Testname{i},DE09100100101234567890,kunde{i}@example.de"
        )
    csv_text = "\n".join(rows)
    body = json.dumps(
        {
            "model": "claude-x",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t2",
                            "content": csv_text,
                        }
                    ],
                }
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")

    decision = _transform(engine)(body, CTX)

    assert decision.action == "block"
    forwarded = decision.masked_body or b""
    # No raw customer email/iban should survive on a block.
    assert b"kunde0@example.de" not in forwarded
    assert b"DE09100100101234567890" not in forwarded


# --- (d) image block + mask_images=false -> blocked ------------------------
def test_image_block_with_masking_off_blocks(engine, audit_to_tmp):
    """An image block while image masking is off must block (declining OCR must
    never mean leaking pixels)."""
    png_1x1 = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
        "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )
    body = json.dumps(
        {
            "model": "claude-x",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Was steht auf diesem Bild?"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": png_1x1,
                            },
                        },
                    ],
                }
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")

    cfg = replace(Config(), mask_images=False, images_when_off="block")
    decision = build_transformer(engine, cfg)(body, CTX)

    assert decision.action == "block"
    forwarded = decision.masked_body or b""
    # Raw base64 pixels must not survive.
    assert png_1x1.encode("utf-8") not in forwarded


# --- (e) block yields the informative, value-free block body (terminal) -----
def test_real_engine_block_enriches_ctx_value_free_and_terminal(engine, audit_to_tmp):
    """With the production engine, a blocked customer name yields the informative,
    VALUE-FREE block body in ctx: it says NOT sent, names types, carries no raw
    value, and carries NO approval affordance (no hashes / review_url / nonce)."""
    cfg = replace(Config(), mode="strict")  # strict blocks the open-class name
    tf = build_transformer(engine, cfg)

    tool_result_content = json.dumps(
        {"rows": [{"id": 1, "name": CUSTOMER_NAME}]}, ensure_ascii=False
    )
    body = json.dumps(
        {
            "model": "claude-x",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": tool_result_content}
                    ],
                }
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")

    ctx = {"path": "/v1/messages", "method": "POST", "session_key": SESSION_ID.encode()}
    decision = tf(body, ctx)
    assert decision.action == "block"

    # Informative, value-free block body attached to ctx.
    block_body = ctx["block_body"]
    g = block_body["error"]["pii_guard"]
    assert g["sent_to_api"] is False
    assert g["types"]
    blob = json.dumps(block_body, ensure_ascii=False)
    assert CUSTOMER_NAME not in blob
    # No approval affordance — a block is terminal.
    assert "hashes" not in g and "review_url" not in g
    assert "nonce" not in blob.lower() and "/review" not in blob
