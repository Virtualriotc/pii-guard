"""W1 tests for the fail-closed transport proxy.

Uses a FAKE upstream (a second aiohttp app) so we can assert that on any BLOCK
path the upstream receives ZERO bytes. The proxy's `config.upstream` is pointed
at the fake upstream's URL for these tests.

Covers the plan's W1 test list:
  - POST /v1/messages -> transformer called, forwarded
  - POST /v1/messages/count_tokens -> transformer called
  - unknown POST with body -> BLOCKED, upstream NOT hit
  - GET /v1/models -> passthrough
  - GET /v1/unknown?x=... -> blocked
  - default transformer (no masker) blocks ALL inference
  - upstream NEVER receives bytes on any block path
"""

from __future__ import annotations

import asyncio
import gzip
from dataclasses import replace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from pii_guard.config import Config
from pii_guard.contract import EntityKind, ProxyDecision
from pii_guard import proxy as proxy_mod


# ---------------------------------------------------------------------------
# Fake upstream: records every request it receives so blocks can be asserted.
# ---------------------------------------------------------------------------

class UpstreamSpy:
    def __init__(self):
        self.hits: list[tuple[str, str, bytes]] = []  # (method, path, body)
        # Richer capture for query/header assertions (populated per hit).
        self.queries: list[str] = []  # request.query_string as received
        self.raw_urls: list[str] = []  # full path?query as received
        self.headers_seen: list[dict[str, str]] = []  # per-hit request headers

    async def handler(self, request: web.Request) -> web.StreamResponse:
        body = await request.read()
        self.hits.append((request.method, request.path, body))
        self.queries.append(request.query_string)
        self.raw_urls.append(request.path_qs)
        self.headers_seen.append({k.lower(): v for k, v in request.headers.items()})
        if request.path == "/v1/messages":
            # stream a tiny SSE so passthrough can be exercised
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(b"event: message_stop\ndata: {}\n\n")
            await resp.write_eof()
            return resp
        return web.json_response({"ok": True, "path": request.path})


async def _make_upstream() -> tuple[TestServer, UpstreamSpy]:
    spy = UpstreamSpy()
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", spy.handler)
    server = TestServer(app)
    await server.start_server()
    return server, spy


async def _make_proxy_client(cfg: Config) -> TestClient:
    app = proxy_mod.build_app(cfg)
    server = TestServer(app)
    client = TestClient(server)
    await client.start_server()
    return client


def _cfg_for(upstream_url: str) -> Config:
    # Point upstream at the fake server AND allowlist its host for tests.
    return replace(Config(), upstream=upstream_url)


# ---------------------------------------------------------------------------
# Helpers to run an end-to-end scenario with a chosen transformer.
# ---------------------------------------------------------------------------

async def _scenario(transformer):
    up_server, spy = await _make_upstream()
    up_url = str(up_server._root).rstrip("/")
    cfg = _cfg_for(up_url)
    # Allow the test upstream host through the allowlist.
    proxy_mod._set_test_upstream_host(cfg.upstream_host)
    if transformer is not None:
        proxy_mod.set_request_transformer(transformer)
    else:
        proxy_mod.reset_request_transformer()
    client = await _make_proxy_client(cfg)
    return client, spy, up_server


async def _teardown(client, up_server):
    proxy_mod.reset_request_transformer()
    proxy_mod._set_test_upstream_host(None)
    await client.close()
    await up_server.close()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_default_transformer_blocks_all_inference():
    async def go():
        client, spy, up = await _scenario(transformer=None)
        try:
            resp = await client.post("/v1/messages", data=b'{"messages":[]}')
            assert resp.status >= 400
            # upstream NEVER hit
            assert spy.hits == []
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_messages_calls_transformer_and_forwards():
    calls: list[str] = []

    def xf(body: bytes, ctx: dict) -> ProxyDecision:
        calls.append(ctx["path"])
        return ProxyDecision("forward", b'{"masked":true}', None, {EntityKind.IBAN: 1})

    async def go():
        client, spy, up = await _scenario(transformer=xf)
        try:
            resp = await client.post("/v1/messages", data=b'{"messages":[]}')
            assert resp.status == 200
            assert calls == ["/v1/messages"]
            # upstream got the MASKED body, not the original
            assert len(spy.hits) == 1
            assert spy.hits[0][2] == b'{"masked":true}'
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_count_tokens_calls_transformer():
    calls: list[str] = []

    def xf(body: bytes, ctx: dict) -> ProxyDecision:
        calls.append(ctx["path"])
        return ProxyDecision("forward", b'{"masked":true}', None, {})

    async def go():
        client, spy, up = await _scenario(transformer=xf)
        try:
            resp = await client.post(
                "/v1/messages/count_tokens", data=b'{"messages":[]}'
            )
            assert resp.status == 200
            assert calls == ["/v1/messages/count_tokens"]
            assert spy.hits[0][1] == "/v1/messages/count_tokens"
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_unknown_post_with_body_blocked_upstream_not_hit():
    def xf(body: bytes, ctx: dict) -> ProxyDecision:
        raise AssertionError("transformer must not be called for unknown POST")

    async def go():
        client, spy, up = await _scenario(transformer=xf)
        try:
            resp = await client.post("/v1/unknown", data=b'{"secret":"x"}')
            assert resp.status >= 400
            assert spy.hits == []  # upstream never touched
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_get_models_passthrough():
    async def go():
        client, spy, up = await _scenario(transformer=None)
        try:
            resp = await client.get("/v1/models")
            assert resp.status == 200
            assert len(spy.hits) == 1
            assert spy.hits[0][0] == "GET" and spy.hits[0][1] == "/v1/models"
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_get_unknown_with_query_blocked():
    async def go():
        client, spy, up = await _scenario(transformer=None)
        try:
            resp = await client.get("/v1/unknown", params={"x": "secret"})
            assert resp.status >= 400
            assert spy.hits == []
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_transformer_block_stops_upstream():
    def xf(body: bytes, ctx: dict) -> ProxyDecision:
        return ProxyDecision("block", None, "SECRET at messages[0]", {EntityKind.SECRET: 1})

    async def go():
        client, spy, up = await _scenario(transformer=xf)
        try:
            resp = await client.post("/v1/messages", data=b'{"messages":[]}')
            assert resp.status >= 400
            assert spy.hits == []  # blocked -> upstream never hit
            text = await resp.text()
            assert "SECRET" in text  # reason surfaced (type+location, no raw value)
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_head_root_passthrough():
    async def go():
        client, spy, up = await _scenario(transformer=None)
        try:
            resp = await client.head("/")
            # HEAD / is the health probe; must reach upstream (passthrough)
            assert resp.status == 200
            assert len(spy.hits) == 1 and spy.hits[0][0] == "HEAD"
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_unknown_upstream_host_blocked():
    """Even if config.upstream is somehow off-allowlist, no bytes leave."""
    async def go():
        up_server, spy = await _make_upstream()
        up_url = str(up_server._root).rstrip("/")
        cfg = _cfg_for(up_url)
        # Do NOT allow the test host -> allowlist has only api.anthropic.com.
        proxy_mod._set_test_upstream_host(None)
        proxy_mod.reset_request_transformer()
        client = await _make_proxy_client(cfg)
        try:
            resp = await client.get("/v1/models")
            assert resp.status >= 400
            assert spy.hits == []
        finally:
            await client.close()
            await up_server.close()

    asyncio.run(go())


# ---------------------------------------------------------------------------
# C1 — raw wire body must reach read_body_safe (aiohttp auto-decompress OFF).
# ---------------------------------------------------------------------------

def _identity_transformer():
    """A transformer that forwards the (already-decompressed) body verbatim."""

    def xf(body: bytes, ctx: dict) -> ProxyDecision:
        return ProxyDecision("forward", body, None, {})

    return xf


def test_gzip_bomb_through_proxy_blocked_zero_bytes():
    """A tiny gzip that expands past caps must be blocked BEFORE upstream sees it.

    Proves the DoS caps in read_body_safe actually execute (they only do if
    aiohttp did NOT auto-decompress the body first — the C1 fix).
    """
    # ~10 MB of zeros -> tiny compressed; default max_expanded_bytes is 50 MB, so
    # shrink the cap for this test via config to force the bomb past it.
    bomb = gzip.compress(b"\x00" * (10 * 1024 * 1024))
    assert len(bomb) < 100_000  # genuinely small on the wire

    async def go():
        up_server, spy = await _make_upstream()
        up_url = str(up_server._root).rstrip("/")
        cfg = replace(_cfg_for(up_url), max_expanded_bytes=1_000_000)
        proxy_mod._set_test_upstream_host(cfg.upstream_host)
        proxy_mod.set_request_transformer(_identity_transformer())
        client = await _make_proxy_client(cfg)
        try:
            resp = await client.post(
                "/v1/messages", data=bomb, headers={"Content-Encoding": "gzip"}
            )
            assert resp.status >= 400
            # Blocked by OUR expansion cap (not aiohttp's client_max_size): the
            # compressed bytes are tiny, so read_body_safe's cap is what fired.
            assert len(bomb) < cfg.max_compressed_bytes
            body = await resp.json()
            assert "BodyTooLarge" in body["error"]["message"]
            assert spy.hits == []  # upstream received ZERO bytes
        finally:
            await _teardown(client, up_server)

    asyncio.run(go())


def test_legit_gzip_through_proxy_decompressed_and_forwarded():
    """A small legit gzip body is decompressed, masked, and forwarded as plaintext.

    Upstream must receive the DECOMPRESSED body and NO content-encoding header.
    """
    raw = b'{"messages":[{"role":"user","content":"' + b"hallo " * 50 + b'"}]}'
    body = gzip.compress(raw)
    assert body[:2] == b"\x1f\x8b"

    captured: list[bytes] = []

    def xf(b: bytes, ctx: dict) -> ProxyDecision:
        # The transformer must see decompressed plaintext, not gzip magic.
        captured.append(b)
        return ProxyDecision("forward", b, None, {})

    async def go():
        up_server, spy = await _make_upstream()
        up_url = str(up_server._root).rstrip("/")
        cfg = _cfg_for(up_url)
        proxy_mod._set_test_upstream_host(cfg.upstream_host)
        proxy_mod.set_request_transformer(xf)
        client = await _make_proxy_client(cfg)
        try:
            resp = await client.post(
                "/v1/messages", data=body, headers={"Content-Encoding": "gzip"}
            )
            assert resp.status == 200
            # transformer saw decompressed plaintext
            assert captured == [raw]
            # upstream got the decompressed/plaintext body, once
            assert len(spy.hits) == 1
            assert spy.hits[0][2] == raw
            assert spy.hits[0][2][:2] != b"\x1f\x8b"  # not gzip on the wire
            # no content-encoding header forwarded upstream
            assert "content-encoding" not in spy.headers_seen[0]
        finally:
            await _teardown(client, up_server)

    asyncio.run(go())


# ---------------------------------------------------------------------------
# M1 — query string on MASK paths is stripped to the {"beta"} allowlist.
# ---------------------------------------------------------------------------

def test_mask_path_query_stripped_to_allowlist():
    """`?beta=true&evil=SECRETVALUE` -> upstream sees only `beta=true`.

    Any non-allowlisted query key (and its value) must never reach upstream: the
    query string is otherwise an unmasked byte channel.
    """

    def xf(body: bytes, ctx: dict) -> ProxyDecision:
        return ProxyDecision("forward", b'{"masked":true}', None, {})

    async def go():
        client, spy, up = await _scenario(transformer=xf)
        try:
            resp = await client.post(
                "/v1/messages?beta=true&evil=SECRETVALUE", data=b'{"messages":[]}'
            )
            assert resp.status == 200
            assert len(spy.hits) == 1
            # Forwarded query is EXACTLY beta=true (evil/SECRETVALUE dropped).
            assert spy.queries[0] == "beta=true"
            # The secret never appears anywhere the spy captured.
            assert "SECRETVALUE" not in spy.raw_urls[0]
            assert "evil" not in spy.raw_urls[0]
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_mask_path_query_all_dropped_when_no_beta():
    """Non-allowlisted keys only -> forwarded query is empty."""

    def xf(body: bytes, ctx: dict) -> ProxyDecision:
        return ProxyDecision("forward", b'{"masked":true}', None, {})

    async def go():
        client, spy, up = await _scenario(transformer=xf)
        try:
            resp = await client.post(
                "/v1/messages?leak=SECRETVALUE&x=y", data=b'{"messages":[]}'
            )
            assert resp.status == 200
            assert spy.queries[0] == ""
            assert "SECRETVALUE" not in spy.raw_urls[0]
        finally:
            await _teardown(client, up)

    asyncio.run(go())


# ---------------------------------------------------------------------------
# H1 + M2 — every block / fail-open branch: block status AND upstream ZERO bytes,
# asserted THROUGH the real proxy app + fake upstream spy.
# ---------------------------------------------------------------------------

def test_transformer_raises_blocks_zero_bytes():
    def xf(body: bytes, ctx: dict) -> ProxyDecision:
        raise RuntimeError("boom in masker")

    async def go():
        client, spy, up = await _scenario(transformer=xf)
        try:
            resp = await client.post("/v1/messages", data=b'{"messages":[]}')
            assert resp.status >= 400
            assert spy.hits == []
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_transformer_forward_but_none_body_blocks_zero_bytes():
    def xf(body: bytes, ctx: dict) -> ProxyDecision:
        # action says forward but there is no masked body -> must fail closed.
        return ProxyDecision("forward", None, None, {})

    async def go():
        client, spy, up = await _scenario(transformer=xf)
        try:
            resp = await client.post("/v1/messages", data=b'{"messages":[]}')
            assert resp.status >= 400
            assert spy.hits == []
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_body_too_large_at_proxy_blocks_zero_bytes():
    """read_body_safe raises BodyTooLarge -> block, upstream never hit."""

    def xf(body: bytes, ctx: dict) -> ProxyDecision:
        raise AssertionError("transformer must not run when body read fails")

    bomb = gzip.compress(b"\x00" * (10 * 1024 * 1024))

    async def go():
        up_server, spy = await _make_upstream()
        up_url = str(up_server._root).rstrip("/")
        cfg = replace(_cfg_for(up_url), max_expanded_bytes=1_000_000)
        proxy_mod._set_test_upstream_host(cfg.upstream_host)
        proxy_mod.set_request_transformer(xf)
        client = await _make_proxy_client(cfg)
        try:
            resp = await client.post(
                "/v1/messages", data=bomb, headers={"Content-Encoding": "gzip"}
            )
            assert resp.status >= 400
            assert "BodyTooLarge" in (await resp.json())["error"]["message"]
            assert spy.hits == []
        finally:
            await _teardown(client, up_server)

    asyncio.run(go())


def test_bad_encoding_at_proxy_blocks_zero_bytes():
    """read_body_safe raises BadEncoding (unknown encoding) -> block, zero bytes."""

    def xf(body: bytes, ctx: dict) -> ProxyDecision:
        raise AssertionError("transformer must not run when body read fails")

    async def go():
        client, spy, up = await _scenario(transformer=xf)
        try:
            resp = await client.post(
                "/v1/messages",
                data=b"whatever",
                headers={"Content-Encoding": "br-unsupported-xyz"},
            )
            assert resp.status >= 400
            assert "BadEncoding" in (await resp.json())["error"]["message"]
            assert spy.hits == []
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_oversized_compressed_at_proxy_blocks_zero_bytes():
    """Compressed wire body over max_compressed_bytes -> block, zero bytes."""

    def xf(body: bytes, ctx: dict) -> ProxyDecision:
        raise AssertionError("transformer must not run when body read fails")

    async def go():
        up_server, spy = await _make_upstream()
        up_url = str(up_server._root).rstrip("/")
        # Small compressed cap; send an incompressible body above it.
        cfg = replace(_cfg_for(up_url), max_compressed_bytes=2000)
        proxy_mod._set_test_upstream_host(cfg.upstream_host)
        proxy_mod.set_request_transformer(xf)
        client = await _make_proxy_client(cfg)
        try:
            import random

            rng = random.Random(99)
            payload = gzip.compress(bytes(rng.randrange(256) for _ in range(8000)))
            assert len(payload) > 2000
            resp = await client.post(
                "/v1/messages", data=payload, headers={"Content-Encoding": "gzip"}
            )
            assert resp.status >= 400
            assert spy.hits == []
        finally:
            await _teardown(client, up_server)

    asyncio.run(go())


def test_unknown_encoding_at_proxy_blocks_zero_bytes():
    """Unknown Content-Encoding on a MASK path -> block, zero bytes."""

    def xf(body: bytes, ctx: dict) -> ProxyDecision:
        raise AssertionError("transformer must not run when body read fails")

    async def go():
        client, spy, up = await _scenario(transformer=xf)
        try:
            resp = await client.post(
                "/v1/messages",
                data=b"\x00\x01\x02",
                headers={"Content-Encoding": "snappy"},
            )
            assert resp.status >= 400
            assert spy.hits == []
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_outer_backstop_blocks_zero_bytes(monkeypatch):
    """An unexpected error before/around routing hits the outer except -> block.

    We force `classify` (called inside the handler's try) to raise; the absolute
    backstop must convert it to a block with ZERO upstream bytes.
    """

    def boom(*a, **k):
        raise RuntimeError("unexpected classify failure")

    async def go():
        client, spy, up = await _scenario(transformer=None)
        monkeypatch.setattr(proxy_mod, "classify", boom)
        try:
            resp = await client.post("/v1/messages", data=b'{"messages":[]}')
            assert resp.status >= 400
            assert "unexpected proxy error" in (await resp.json())["error"]["message"]
            assert spy.hits == []
        finally:
            await _teardown(client, up)

    asyncio.run(go())
