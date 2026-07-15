"""Regression: MEDIUM #7 — gzip-inside-base64 was not decoded.

`_scan_base64` only scanned UTF-8-decodable base64 payloads; compressed bytes hit
UnicodeDecodeError and were skipped, so `base64(gzip("...IBAN..."))` could carry
PII through (or, post-#3, would blanket-block as "binary" without inspecting). The
fix: after base64 decode, detect gzip/zlib magic and bounded-decompress (reusing
the bodyio caps), then scan the inflated text; if it decodes to PII -> block
(base64_pii); if it can't be safely decompressed -> block (base64_binary).
"""

from __future__ import annotations

import base64
import gzip
import json
import zlib
from dataclasses import replace

from pii_guard.config import Config
from pii_guard.masker import StatelessMasker
from pii_guard.walk import _try_decompress, redact_json
from tests.fake_engine import FakeEngine
from tests.fixtures import synthetic_de as s

KEY = b"\x07" * 32
_IBAN = "DE89370400440532013000"  # synthetic, valid-shape


def _strict() -> Config:
    return replace(Config(), mode="strict")


def _run(body: dict, config: Config):
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    return redact_json(raw, FakeEngine(), StatelessMasker(), KEY, config)


def test_try_decompress_gzip_roundtrip():
    data = gzip.compress(b"hallo DE89370400440532013000 welt")
    out = _try_decompress(data, Config())
    assert out is not None
    assert "DE89370400440532013000" in out


def test_try_decompress_zlib_roundtrip():
    data = zlib.compress(b"payload with pii")
    out = _try_decompress(data, Config())
    assert out is not None
    assert "payload with pii" in out


def test_try_decompress_non_compressed_returns_none():
    assert _try_decompress(b"\xff\xfe\x00\x01 not compressed", Config()) is None


def test_gzip_base64_iban_blocks():
    # FakeEngine flags DE\d{20}. The IBAN below (DE89...) is 22 chars -> matches.
    payload = f"Kunde IBAN {s.IBAN_VALID}".encode("utf-8")
    blob = base64.b64encode(gzip.compress(payload)).decode("ascii")
    body = {"messages": [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "z", "content": f"data: {blob}"}]}]}
    d = _run(body, _strict())
    assert d.action == "block"  # decoded gzip -> IBAN detected -> block
    assert d.masked_body is None


def test_gzip_base64_no_pii_forwards():
    blob = base64.b64encode(gzip.compress(b"kein geheimnis, nur text")).decode("ascii")
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": f"note {blob}"}]}]}
    d = _run(body, _strict())
    assert d.action == "forward"  # gzip decoded to clean text -> not blocked
