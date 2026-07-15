"""Regression: the RESPONSE path must decode a compressed upstream body.

BUG 1. The proxy strips `content-encoding`/`content-length` as hop-by-hop
headers (RFC 7230 §6.1) before re-streaming the response to the client. That is
only correct if the body it re-streams is IDENTITY (decoded). The client
`ClientSession` therefore runs with `auto_decompress=True`: aiohttp decodes the
upstream gzip body, and the proxy forwards decoded bytes with no encoding header.

If the session used `auto_decompress=False`, the proxy would forward still-gzip
bytes while dropping `content-encoding` — the client (`claude`) then sees gzip
magic as if it were plaintext and renders binary garbage. This asserts the
decoded round-trip and that no stale encoding/length header survives.

br (brotli) is intentionally NOT covered: aiohttp can only decode brotli when the
optional `brotli`/`brotlicffi` package is installed, and it is not a dependency
here. gzip fully exercises the decode-and-strip contract.
"""

from __future__ import annotations

import asyncio
import gzip
import json
from dataclasses import replace

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from pii_guard.config import Config
from pii_guard import proxy as proxy_mod


_PAYLOAD = {"data": [{"id": "claude-x", "note": "grüße " * 20}], "ok": True}


async def _make_gzip_upstream() -> tuple[TestServer, list[dict]]:
    """Upstream that answers GET /v1/models with a gzip-compressed JSON body."""
    seen: list[dict] = []

    async def handler(request: web.Request) -> web.StreamResponse:
        seen.append({k.lower(): v for k, v in request.headers.items()})
        compressed = gzip.compress(json.dumps(_PAYLOAD).encode())
        # StreamResponse (not web.Response) so we set the wire headers verbatim:
        # send genuine gzip bytes tagged `Content-Encoding: gzip` + a real length.
        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "application/json",
                "Content-Encoding": "gzip",
                "Content-Length": str(len(compressed)),
            },
        )
        await resp.prepare(request)
        await resp.write(compressed)
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    server = TestServer(app)
    await server.start_server()
    return server, seen


def _cfg_for(upstream_url: str) -> Config:
    return replace(Config(), upstream=upstream_url)


def test_gzip_response_decoded_and_stale_headers_stripped():
    """Client receives DECODED JSON; no stale content-encoding/content-length."""

    async def go():
        up_server, _seen = await _make_gzip_upstream()
        up_url = str(up_server._root).rstrip("/")
        cfg = _cfg_for(up_url)
        proxy_mod._set_test_upstream_host(cfg.upstream_host)
        proxy_mod.reset_request_transformer()  # GET /v1/models is passthrough

        app = proxy_mod.build_app(cfg)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            resp = await client.get("/v1/models")
            assert resp.status == 200

            raw = await resp.read()
            # Body reaches the client DECODED, not as gzip magic (\x1f\x8b).
            assert raw[:2] != b"\x1f\x8b"
            assert json.loads(raw) == _PAYLOAD

            # No stale hop-by-hop encoding/length headers survive the forward.
            assert "Content-Encoding" not in resp.headers
            assert "content-encoding" not in {k.lower() for k in resp.headers}
            assert "Content-Length" not in resp.headers
            assert "content-length" not in {k.lower() for k in resp.headers}
        finally:
            proxy_mod.reset_request_transformer()
            proxy_mod._set_test_upstream_host(None)
            await client.close()
            await up_server.close()

    asyncio.run(go())
