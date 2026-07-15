"""W1 tests for bodyio: safe buffering + decompression with DoS caps.

Fail-closed: a decompression bomb, an unknown Content-Encoding, or nesting beyond
`max_decode_depth` must RAISE (BodyTooLarge / BadEncoding), never OOM or forward.
"""

from __future__ import annotations

import asyncio
import gzip
import zlib
from dataclasses import replace

import pytest

from pii_guard.bodyio import BadEncoding, BodyTooLarge, read_body_safe
from pii_guard.config import Config


class FakeRequest:
    """Minimal stand-in for aiohttp.web.Request: async read() + headers dict."""

    def __init__(self, body: bytes, headers: dict[str, str] | None = None):
        self._body = body
        self.headers = headers or {}

    async def read(self) -> bytes:
        return self._body


def run(coro):
    return asyncio.run(coro)


CFG = Config(
    max_compressed_bytes=5_000_000,
    max_expanded_bytes=1_000_000,
    max_expansion_ratio=50,
    max_decode_depth=2,
    decompress_timeout_ms=2000,
)


def test_identity_body_passthrough():
    raw = b'{"hello":"world"}'
    req = FakeRequest(raw)
    assert run(read_body_safe(req, CFG)) == raw


def test_gzip_under_caps_decompresses():
    raw = b'{"k":"' + b"a" * 1000 + b'"}'
    body = gzip.compress(raw)
    req = FakeRequest(body, {"Content-Encoding": "gzip"})
    assert run(read_body_safe(req, CFG)) == raw


def test_deflate_under_caps_decompresses():
    raw = b'{"k":"' + b"b" * 1000 + b'"}'
    body = zlib.compress(raw)
    req = FakeRequest(body, {"Content-Encoding": "deflate"})
    assert run(read_body_safe(req, CFG)) == raw


def test_decompression_bomb_raises_body_too_large():
    # ~10 MB of zeros -> tiny gzip; expands far beyond max_expanded_bytes (1 MB).
    bomb = gzip.compress(b"\x00" * (10 * 1024 * 1024))
    assert len(bomb) < 100_000  # genuinely small compressed
    req = FakeRequest(bomb, {"Content-Encoding": "gzip"})
    with pytest.raises(BodyTooLarge):
        run(read_body_safe(req, CFG))


def test_expansion_ratio_cap_raises():
    cfg = replace(CFG, max_expanded_bytes=100_000_000, max_expansion_ratio=10)
    # highly compressible -> ratio well over 10x
    bomb = gzip.compress(b"\x00" * 5_000_000)
    req = FakeRequest(bomb, {"Content-Encoding": "gzip"})
    with pytest.raises(BodyTooLarge):
        run(read_body_safe(req, cfg))


def test_compressed_over_cap_raises():
    cfg = replace(CFG, max_compressed_bytes=1000)
    # Incompressible bytes so the COMPRESSED size genuinely exceeds the cap
    # (a repetitive payload would shrink below 1000 and never trip this check).
    import random

    rng = random.Random(1234)
    body = gzip.compress(bytes(rng.randrange(256) for _ in range(4000)))
    assert len(body) > 1000  # the compressed-size cap is what must fire here
    req = FakeRequest(body, {"Content-Encoding": "gzip"})
    with pytest.raises(BodyTooLarge):
        run(read_body_safe(req, cfg))


def test_unknown_encoding_raises_bad_encoding():
    req = FakeRequest(b"whatever", {"Content-Encoding": "br-unsupported-xyz"})
    with pytest.raises(BadEncoding):
        run(read_body_safe(req, CFG))


def test_nested_double_encoding_beyond_depth_raises():
    # gzip(gzip(...)) with a comma-listed Content-Encoding exceeds max_decode_depth=1.
    cfg = replace(CFG, max_decode_depth=1)
    inner = gzip.compress(b'{"a":1}')
    outer = gzip.compress(inner)
    req = FakeRequest(outer, {"Content-Encoding": "gzip, gzip"})
    with pytest.raises((BadEncoding, BodyTooLarge)):
        run(read_body_safe(req, cfg))


def test_bad_gzip_bytes_raise_bad_encoding():
    req = FakeRequest(b"not-actually-gzip", {"Content-Encoding": "gzip"})
    with pytest.raises(BadEncoding):
        run(read_body_safe(req, CFG))


def test_empty_body_ok():
    req = FakeRequest(b"", {})
    assert run(read_body_safe(req, CFG)) == b""


# ---------------------------------------------------------------------------
# L2 — the expansion-RATIO cap must not false-block small legit bodies.
# ---------------------------------------------------------------------------

def test_small_high_ratio_body_not_blocked():
    """A tiny legit body with a high expansion ratio but small absolute size.

    Repetitive JSON compresses ~100x; the ratio exceeds max_expansion_ratio (50)
    but the expanded body is only ~5 KB, far below the ratio-gate threshold, so
    it must decompress fine (the ratio cap is for BOMBS, not small payloads).
    """
    raw = b'{"k":"' + b"a" * 5000 + b'"}'
    body = gzip.compress(raw)
    # Precondition: ratio really is over the cap, absolute size really is tiny.
    assert len(raw) > len(body) * CFG.max_expansion_ratio  # >50x
    assert len(raw) < 1_000_000  # well under the ratio-gate threshold
    req = FakeRequest(body, {"Content-Encoding": "gzip"})
    assert run(read_body_safe(req, CFG)) == raw


def test_true_bomb_still_blocked_by_ratio_gate():
    """A real bomb (huge absolute expansion) is still blocked.

    Uses a cap config where the ABSOLUTE cap is generous but the ratio gate must
    still fire once the expanded size is non-trivial (> 1 MB).
    """
    cfg = replace(CFG, max_expanded_bytes=100_000_000, max_expansion_ratio=10)
    bomb = gzip.compress(b"\x00" * 5_000_000)  # ~5 MB expanded, ratio >> 10
    assert 5_000_000 > 1_000_000  # expanded size is non-trivial -> gate applies
    req = FakeRequest(bomb, {"Content-Encoding": "gzip"})
    with pytest.raises(BodyTooLarge):
        run(read_body_safe(req, cfg))
