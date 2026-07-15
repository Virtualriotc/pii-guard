"""FIX (CHANGE 2) — stop false-blocking short hex/hashes as "binary base64".

Phase 1 hardened the walk so a base64 blob decoding to non-UTF-8 bytes fails
closed (block) — this closed a real hole (base64-wrapped binary/compressed PII
forwarded unscanned). But it over-triggered: a bare 40-char hex git SHA in tool
output matches the base64 candidate regex ([A-Za-z0-9+/]{24,}), decodes to ~30
non-UTF-8 bytes, is not gzip/zlib, and so tripped the binary block — nuking
git-heavy workflows (git log/show output is full of SHAs).

The refinement (WITHOUT re-opening the wrapped-PII hole): after a candidate
decodes to non-UTF-8 bytes and is not safely decompressible, only hard-block if
there is REAL evidence of concealed data —
  (a) a known compression/image magic (gzip/zlib/xz/bzip2/zstd/zip or an image
      signature: those pixels/streams could carry PII we cannot scan), or
  (b) a decoded length above `max_binary_decode_bytes` (default 64) — enough to
      plausibly hide content.
A SHORT magic-less decode (git SHA -> 30 bytes, MD5 -> 24, unhyphenated UUID ->
24, base64 nonce) carries no scannable PII and is forwarded, not blocked.

Residual (flagged for re-audit): a deliberately raw-deflated (headerless, no
magic) PII string under 64 decoded bytes would slip. That is an adversarial,
non-accidental case; the guard's stated frame targets accidental/indirect leak.
"""

from __future__ import annotations

import base64
import gzip
import json
import zlib
from dataclasses import replace

from pii_guard.config import Config
from pii_guard.masker import StatelessMasker
from pii_guard.walk import redact_json
from tests.fake_engine import FakeEngine
from tests.fixtures import synthetic_de as s

KEY = b"\x07" * 32
_GIT_SHA = "9c1f2a3b4c5d6e7f8091a2b3c4d5e6f708192a3b"  # 40 hex -> 30 decoded bytes
_MD5 = "d41d8cd98f00b204e9800998ecf8427e"  # 32 hex -> 24 decoded bytes
_UUID_NO_HYPHEN = "550e8400e29b41d4a716446655440000"  # 32 hex -> 24 bytes
_UUID = "550e8400-e29b-41d4-a716-446655440000"  # hyphens: never one base64 run


def _tool_result(text: str) -> bytes:
    body = {
        "messages": [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t", "content": text}]}
        ]
    }
    return json.dumps(body).encode("utf-8")


def _run(text: str, mode: str = "standard"):
    return redact_json(
        _tool_result(text), FakeEngine(), StatelessMasker(), KEY,
        replace(Config(), mode=mode),
    )


# --- short hex / hashes / uuids must NOT block (both presets) ---------------

def test_git_sha_forwards():
    for mode in ("standard", "strict"):
        d = _run(f"commit {_GIT_SHA} done", mode)
        assert d.action == "forward", mode
        # a SHA is not PII -> forwarded verbatim (not a masked placeholder, not gone)
        assert _GIT_SHA.encode() in d.masked_body, mode


def test_short_hex_md5_forwards():
    d = _run(f"blob {_MD5}")
    assert d.action == "forward"
    assert _MD5.encode() in d.masked_body


def test_unhyphenated_uuid_forwards():
    d = _run(f"id {_UUID_NO_HYPHEN}")
    assert d.action == "forward"


def test_hyphenated_uuid_forwards():
    # hyphens are not in the base64 alphabet -> never a single >=24 run -> untouched.
    d = _run(f"request {_UUID}")
    assert d.action == "forward"
    assert _UUID.encode() in d.masked_body


def test_git_log_many_shas_forwards():
    shas = " ".join(
        [
            _GIT_SHA,
            "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
            "0f1e2d3c4b5a69788796a5b4c3d2e1f0abcdef12",
        ]
    )
    d = _run(f"git log:\n{shas}\n")
    assert d.action == "forward"


# --- real concealed-data cases must STILL block/handle ----------------------

def test_large_binary_base64_still_blocks():
    # > max_binary_decode_bytes (64) of magic-less binary -> still fail-closed block.
    blob = base64.b64encode(bytes(range(200, 250)) * 4).decode("ascii")  # 200 bytes
    d = _run(f"raw {blob}")
    assert d.action == "block"
    assert d.masked_body is None


def test_gzip_iban_base64_still_blocks():
    # base64(gzip(IBAN)) -> gzip magic -> decompress+scan finds IBAN -> block.
    payload = f"Kunde IBAN {s.IBAN_VALID}".encode("utf-8")
    blob = base64.b64encode(gzip.compress(payload)).decode("ascii")
    d = _run(f"data {blob}")
    assert d.action == "block"


def test_zlib_iban_base64_still_blocks():
    payload = f"IBAN {s.IBAN_VALID}".encode("utf-8")
    blob = base64.b64encode(zlib.compress(payload)).decode("ascii")
    d = _run(f"z {blob}")
    assert d.action == "block"


def test_png_bytes_in_text_still_blocks():
    # A raw PNG blob sitting in TEXT content (not an image block): PNG magic ->
    # block (pixels could carry PII we cannot scan without OCR).
    png = b"\x89PNG\r\n\x1a\n" + bytes(range(50))  # PNG signature + filler
    blob = base64.b64encode(png).decode("ascii")
    d = _run(f"file {blob}")
    assert d.action == "block"


def test_short_gzip_magic_still_blocks_when_undecompressible():
    # gzip magic but corrupt/undecompressible AND short: magic is real evidence of
    # concealed data -> block even though it is under the length threshold.
    corrupt = b"\x1f\x8b\x08" + bytes(range(20))  # gzip magic, not a valid stream
    blob = base64.b64encode(corrupt).decode("ascii")
    d = _run(f"c {blob}")
    assert d.action == "block"
