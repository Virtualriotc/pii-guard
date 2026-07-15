"""Safe request-body buffering + bounded decompression.

This is the ONLY place a request body is decompressed: the proxy disables
aiohttp's built-in request auto-decompression (`auto_decompress=False`) so the
raw wire bytes reach here and these caps actually execute (before the C1 fix,
aiohttp inflated the body first and these caps were dead code).

Fail-closed by construction: a decompression bomb, an unsupported/unknown
`Content-Encoding`, or nesting beyond `max_decode_depth` RAISES instead of
allocating unbounded memory. Decompression is INCREMENTAL — we feed the
compressed stream in chunks and abort the moment the running expanded size (or,
once non-trivial, the expansion ratio) crosses a cap, so a tiny gzip that would
expand to gigabytes never materializes.

Public API (imported by the proxy):
    read_body_safe(request, config) -> bytes
    BodyTooLarge, BadEncoding  (raised on cap/format violations)

`request` only needs: `async read() -> bytes` and a mapping `headers`. aiohttp's
`web.Request` satisfies this; tests use a minimal fake.
"""

from __future__ import annotations

import time
import zlib
from typing import Protocol

from .config import Config

# gzip streams: zlib with this wbits value handles the gzip header/trailer.
_GZIP_WBITS = 16 + zlib.MAX_WBITS
# raw deflate (no zlib header) fallback.
_RAW_DEFLATE_WBITS = -zlib.MAX_WBITS

_CHUNK = 64 * 1024

# The expansion-RATIO cap is a bomb heuristic, not a size cap: small legit
# payloads (repetitive JSON) routinely compress >50x while staying tiny. Only
# apply the ratio cap once the expanded body is itself non-trivial, so we never
# false-block a small request. The absolute `max_expanded_bytes` and the
# depth/timeout caps ALWAYS apply regardless of size.
_RATIO_GATE_BYTES = 1_000_000

SUPPORTED_ENCODINGS = frozenset({"gzip", "x-gzip", "deflate", "identity"})


class BodyTooLarge(Exception):
    """Compressed or expanded size (or expansion ratio) exceeded a safety cap."""


class BadEncoding(Exception):
    """Unsupported Content-Encoding, or corrupt/undecodable compressed bytes."""


class _RequestLike(Protocol):
    headers: object

    async def read(self) -> bytes: ...


def _parse_encodings(header_value: str | None) -> list[str]:
    """Split a possibly comma-listed Content-Encoding into ordered tokens.

    Content-Encoding lists encodings in the order they were applied, so to decode
    we reverse it (last applied is outermost = decoded first).
    """
    if not header_value:
        return []
    tokens = [t.strip().lower() for t in header_value.split(",") if t.strip()]
    # 'identity' is a no-op; drop it.
    tokens = [t for t in tokens if t != "identity"]
    tokens.reverse()  # decode outermost first
    return tokens


def _decompress_one(data: bytes, encoding: str, cfg: Config, deadline: float) -> bytes:
    """Incrementally decompress `data` for a single encoding, enforcing caps.

    Raises BodyTooLarge if the expanded size exceeds `max_expanded_bytes` (always),
    or if the expansion ratio exceeds `max_expansion_ratio` once the expanded body
    is non-trivial (> `_RATIO_GATE_BYTES`); BadEncoding if the bytes are not valid
    for the encoding.
    """
    if encoding in ("gzip", "x-gzip"):
        wbits = _GZIP_WBITS
    elif encoding == "deflate":
        wbits = zlib.MAX_WBITS  # try zlib-wrapped first; fall back to raw below
    else:
        raise BadEncoding(f"unsupported Content-Encoding: {encoding}")

    def _run(_wbits: int) -> bytes:
        dobj = zlib.decompressobj(_wbits)
        out = bytearray()
        compressed_len = len(data)
        for i in range(0, compressed_len, _CHUNK):
            if time.monotonic() > deadline:
                raise BodyTooLarge("decompression timeout exceeded")
            chunk = data[i : i + _CHUNK]
            try:
                out += dobj.decompress(chunk, cfg.max_expanded_bytes + 1 - len(out))
            except zlib.error as exc:
                raise BadEncoding(f"corrupt {encoding} stream") from exc
            # Drain any buffered-but-capped output.
            while dobj.unconsumed_tail:
                if time.monotonic() > deadline:
                    raise BodyTooLarge("decompression timeout exceeded")
                try:
                    out += dobj.decompress(
                        dobj.unconsumed_tail, cfg.max_expanded_bytes + 1 - len(out)
                    )
                except zlib.error as exc:
                    raise BadEncoding(f"corrupt {encoding} stream") from exc
                if len(out) > cfg.max_expanded_bytes:
                    raise BodyTooLarge("expanded body exceeds max_expanded_bytes")
            if len(out) > cfg.max_expanded_bytes:
                raise BodyTooLarge("expanded body exceeds max_expanded_bytes")
            if (
                len(out) > _RATIO_GATE_BYTES
                and compressed_len > 0
                and len(out) > compressed_len * cfg.max_expansion_ratio
            ):
                raise BodyTooLarge("expansion ratio exceeds max_expansion_ratio")
        try:
            out += dobj.flush()
        except zlib.error as exc:
            raise BadEncoding(f"corrupt {encoding} stream") from exc
        if len(out) > cfg.max_expanded_bytes:
            raise BodyTooLarge("expanded body exceeds max_expanded_bytes")
        if (
            len(out) > _RATIO_GATE_BYTES
            and compressed_len > 0
            and len(out) > compressed_len * cfg.max_expansion_ratio
        ):
            raise BodyTooLarge("expansion ratio exceeds max_expansion_ratio")
        if not dobj.eof:
            raise BadEncoding(f"incomplete {encoding} stream")
        return bytes(out)

    try:
        return _run(wbits)
    except BadEncoding:
        # deflate: some servers send raw (headerless) deflate. Retry once.
        if encoding == "deflate":
            return _run(_RAW_DEFLATE_WBITS)
        raise


async def read_body_safe(request: _RequestLike, cfg: Config) -> bytes:
    """Read + decode a request body within all configured safety caps.

    - Enforces `max_compressed_bytes` on the raw wire body.
    - Enforces `max_decode_depth` on layered Content-Encoding.
    - Decompresses gzip/deflate incrementally, aborting on
      `max_expanded_bytes` / `max_expansion_ratio` / `decompress_timeout_ms`.
    - Unknown encoding -> BadEncoding. Corrupt stream -> BadEncoding.
    - No compression -> returns the raw body unchanged (still size-capped).
    """
    raw = await request.read()

    if len(raw) > cfg.max_compressed_bytes:
        raise BodyTooLarge("request body exceeds max_compressed_bytes")

    headers = request.headers
    getter = getattr(headers, "get", None)
    ce = getter("Content-Encoding") if callable(getter) else None
    encodings = _parse_encodings(ce)

    if not encodings:
        return raw

    if len(encodings) > cfg.max_decode_depth:
        raise BadEncoding(
            f"Content-Encoding depth {len(encodings)} exceeds max_decode_depth"
        )

    # Validate every listed encoding up front (fail closed on any unknown).
    for enc in encodings:
        if enc not in SUPPORTED_ENCODINGS:
            raise BadEncoding(f"unsupported Content-Encoding: {enc}")

    deadline = time.monotonic() + (cfg.decompress_timeout_ms / 1000.0)
    data = raw
    for enc in encodings:
        data = _decompress_one(data, enc, cfg, deadline)
    return data
