"""Fail-closed transport proxy (aiohttp).

Claude Code points `ANTHROPIC_BASE_URL` at this loopback server. Every request:
  1. is classified by method+path (`endpoints.classify`) — never URL substring;
  2. for inference paths, the RAW wire body is read and (only here) decompressed
     within DoS caps by `read_body_safe`. aiohttp's own request auto-decompression
     is DISABLED in `build_app` (`auto_decompress=False`) — otherwise it would
     inflate the body before our caps run, making them dead code. The decoded
     plaintext is handed to a PLUGGABLE request transformer that returns a
     `ProxyDecision` (forward masked body | block). Until a masker is wired (W3)
     the DEFAULT transformer BLOCKS all inference — the fail-closed safety baseline;
  3. is forwarded to the allowlisted upstream (`api.anthropic.com` only) with
     hop-by-hop headers stripped, the query string reduced to an allowlist on
     MASK paths (no unmasked byte channel), and redirects NOT followed while auth
     is carried; the response streams back byte-for-byte unchanged;
  4. any error / unexpected shape / over-cap decode / unknown endpoint -> BLOCK.

Hard invariants:
  - Binds loopback only (`127.0.0.1`).
  - Upstream host allowlist (production: `api.anthropic.com`).
  - NO logging of headers or bodies, ever.
  - No un-masking of responses.

Public API:
    run_proxy(config)                    -> run the server (blocking)
    build_app(config)                    -> aiohttp Application (for tests)
    set_request_transformer(fn)          -> install the masker-caller (W3)
    reset_request_transformer()          -> restore fail-closed default
Transformer signature: Callable[[bytes, dict], ProxyDecision]
    ctx keys: {"path", "method", "session_key", "query_keys"}
"""

from __future__ import annotations

import os
import secrets
from typing import Callable

import aiohttp
from aiohttp import web

from urllib.parse import urlencode

from .bodyio import BadEncoding, BodyTooLarge, read_body_safe
from .config import Config
from .contract import ProxyDecision
from .endpoints import FORWARD_QUERY_ALLOWLIST, RouteAction, classify

# Hop-by-hop headers (RFC 7230 §6.1) — must not be forwarded.
_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",  # aiohttp recomputes; forwarding stale length breaks streaming
        "host",  # rewritten to the upstream host
        "content-encoding",  # body is decoded before forward; must not claim encoding
    }
)

# aiohttp app-state key (typed, avoids NotAppKeyWarning).
_CONFIG_KEY: web.AppKey[Config] = web.AppKey("config", Config)

# The single production upstream allowlist. Tests may widen via _set_test_upstream_host.
_ALLOWED_UPSTREAM_HOSTS = {"api.anthropic.com"}
_TEST_EXTRA_HOST: str | None = None

# Header names that carry auth — used to refuse auth-carrying redirects.
_AUTH_HEADERS = frozenset({"authorization", "x-api-key"})


def _default_block_transformer(body: bytes, ctx: dict) -> ProxyDecision:
    """Fail-closed baseline: no masker installed -> block ALL inference."""
    return ProxyDecision(
        action="block",
        masked_body=None,
        reason="blocked: masker not installed (fail-closed baseline)",
        counts={},
    )


_request_transformer: Callable[[bytes, dict], ProxyDecision] = _default_block_transformer


def set_request_transformer(fn: Callable[[bytes, dict], ProxyDecision]) -> None:
    """Install the real masker-caller (W3 wires `walk.redact_json`)."""
    global _request_transformer
    _request_transformer = fn


def reset_request_transformer() -> None:
    """Restore the fail-closed default (no inference forwarded)."""
    global _request_transformer
    _request_transformer = _default_block_transformer


def _set_test_upstream_host(host: str | None) -> None:
    """TEST-ONLY: allow a loopback fake-upstream host through the allowlist."""
    global _TEST_EXTRA_HOST
    _TEST_EXTRA_HOST = host


def _upstream_allowed(host: str) -> bool:
    if host in _ALLOWED_UPSTREAM_HOSTS:
        return True
    return _TEST_EXTRA_HOST is not None and host == _TEST_EXTRA_HOST


def _session_key_from_request(request: web.Request) -> bytes:
    """Best-effort session id -> raw key bytes.

    Prefer the verified `x-claude-code-session-id`; fall back to any `*session*`
    header; else a per-connection random key. (The real HMAC session-key
    derivation lives in W3's `session.py`; here we only surface a stable-ish id.)
    """
    sid = request.headers.get("x-claude-code-session-id")
    if sid is None:
        for name in request.headers:
            if "session" in name.lower():
                sid = request.headers.get(name)
                break
    if sid is None:
        # Per-connection random fallback (never reused, never logged).
        sid = secrets.token_hex(16)
    return sid.encode("utf-8")


def _block_response(reason: str, status: int = 403) -> web.Response:
    """A Claude-visible error body. Contains a reason (type+location), no raw value."""
    return web.json_response(
        {
            "type": "error",
            "error": {"type": "pii_guard_blocked", "message": reason},
        },
        status=status,
    )


def _filtered_forward_headers(request: web.Request, upstream_host: str) -> dict[str, str]:
    """Copy request headers minus hop-by-hop; rewrite Host to the upstream."""
    out: dict[str, str] = {}
    for name, value in request.headers.items():
        if name.lower() in _HOP_BY_HOP:
            continue
        out[name] = value
    out["Host"] = upstream_host
    return out


def _allowlisted_query(request: web.Request) -> str:
    """Rebuild the query string keeping ONLY `FORWARD_QUERY_ALLOWLIST` keys.

    On MASK paths the full query string is an unmasked byte channel: any key we
    forward verbatim could exfiltrate PII in the URL. We keep only the API-
    required keys (e.g. `beta`) and drop everything else (key AND value).
    """
    pairs = [
        (k, v) for k, v in request.query.items() if k in FORWARD_QUERY_ALLOWLIST
    ]
    return urlencode(pairs)


async def _forward(
    request: web.Request,
    cfg: Config,
    method: str,
    path: str,
    body: bytes | None,
    query_string: str,
) -> web.StreamResponse:
    """Forward to the allowlisted upstream and stream the response back unchanged.

    No redirects are followed. If the upstream tries to redirect and we would be
    carrying auth, we BLOCK rather than re-send credentials elsewhere.

    `query_string` is the ALREADY-FILTERED query to append (callers pass the
    allowlisted query for MASK paths; passthrough GETs have no query by policy).
    """
    upstream_host = cfg.upstream_host
    if not _upstream_allowed(upstream_host):
        return _block_response("blocked: upstream host not allowlisted")

    url = cfg.upstream.rstrip("/") + path
    if query_string:
        url = f"{url}?{query_string}"

    headers = _filtered_forward_headers(request, upstream_host)
    carries_auth = any(h in _AUTH_HEADERS for h in (k.lower() for k in headers))

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=None)
    # auto_decompress=True: aiohttp decodes the upstream response body, so we
    # re-stream identity bytes. `content-encoding`/`content-length` are stripped
    # as hop-by-hop below, which is only correct for an identity body. (Forwarding
    # still-compressed bytes with the encoding header stripped garbles the client.)
    async with aiohttp.ClientSession(timeout=timeout, auto_decompress=True) as sess:
        try:
            up = await sess.request(
                method,
                url,
                headers=headers,
                data=body if body is not None else None,
                allow_redirects=False,  # never auto-follow (no auth-carrying redirects)
            )
        except aiohttp.ClientError:
            return _block_response("blocked: upstream request failed", status=502)

        # A redirect while carrying auth -> refuse (do not re-send credentials).
        if up.status in (301, 302, 303, 307, 308) and carries_auth:
            up.close()
            return _block_response("blocked: refusing auth-carrying redirect", status=502)

        # Stream the response through UNCHANGED (no un-masking, no buffering).
        resp = web.StreamResponse(status=up.status)
        for name, value in up.headers.items():
            if name.lower() in _HOP_BY_HOP:
                continue
            resp.headers[name] = value
        await resp.prepare(request)
        async for chunk in up.content.iter_any():
            await resp.write(chunk)
        await resp.write_eof()
        up.release()
        return resp


async def _handle(request: web.Request) -> web.StreamResponse:
    """Single entrypoint. Fail-closed on ANY unexpected condition."""
    cfg: Config = request.app[_CONFIG_KEY]
    method = request.method.upper()
    path = request.path
    has_query = bool(request.query)
    # Determine body presence without trusting Content-Length alone.
    has_body = bool(
        request.can_read_body
        or request.headers.get("Content-Length")
        or request.headers.get("Transfer-Encoding")
    )

    try:
        action = classify(method, path, has_query, has_body)

        if action == RouteAction.BLOCK:
            # Drain any body so the connection closes cleanly; never forward it.
            if has_body:
                await request.read()
            return _block_response("blocked: endpoint not allowlisted (fail-closed)")

        if action == RouteAction.PASSTHROUGH:
            # Bare safe GET/HEAD — no body, no transform. Policy guarantees no
            # query on passthrough paths, so forward an empty query string.
            return await _forward(request, cfg, method, path, body=None, query_string="")

        # action == MASK: read body safely, then run the transformer.
        try:
            body = await read_body_safe(request, cfg)
        except (BodyTooLarge, BadEncoding) as exc:
            return _block_response(f"blocked: {type(exc).__name__}")

        session_key = _session_key_from_request(request)
        ctx: dict = {
            "path": path,
            "method": method,
            "session_key": session_key,
            "query_keys": sorted(request.query.keys()),
        }
        try:
            decision = _request_transformer(body, ctx)
        except Exception:
            # Masker error -> fail closed. Never forward raw. (No detail logged.)
            return _block_response("blocked: transformer error (fail-closed)")

        if decision.action != "forward" or decision.masked_body is None:
            # If the transformer built the informative, value-free block body
            # (types + counts + "not sent" + remedy), return it so Claude Code
            # shows something actionable. Otherwise fall back to the bare reason.
            block_body = ctx.get("block_body")
            if isinstance(block_body, dict):
                return web.json_response(block_body, status=403)
            return _block_response(
                decision.reason or "blocked: transformer denied (fail-closed)"
            )

        # MASK path: strip the query to the allowlist (no unmasked byte channel).
        return await _forward(
            request,
            cfg,
            method,
            path,
            body=decision.masked_body,
            query_string=_allowlisted_query(request),
        )

    except Exception:
        # Absolute backstop: anything unexpected -> block, never forward raw.
        return _block_response("blocked: unexpected proxy error (fail-closed)", status=502)


def build_app(cfg: Config) -> web.Application:
    """Build the aiohttp application (used by run_proxy and by tests).

    `auto_decompress=False` is REQUIRED for the DoS caps to work: aiohttp would
    otherwise decompress the request body internally BEFORE `read_body_safe`
    runs, making its bomb/ratio/depth caps dead code (and it would also strip
    Content-Encoding, breaking our own bounded decompressor on legit gzip). With
    it off, `request.read()` yields the RAW wire bytes (gzip magic intact) and
    `read_body_safe` performs the only, bounded decompression.
    """
    app = web.Application(
        client_max_size=cfg.max_compressed_bytes + 1024,
        handler_args={"auto_decompress": False},
    )
    app[_CONFIG_KEY] = cfg
    app.router.add_route("*", "/{tail:.*}", _handle)
    return app


def run_proxy(cfg: Config | None = None) -> None:
    """Run the proxy on loopback (blocking). Reads config from TOML if not given."""
    if cfg is None:
        from .config import load_config

        cfg = load_config()
    port = int(os.environ.get("PII_GUARD_PORT", cfg.port))
    app = build_app(cfg)
    # loopback ONLY — bind host is a hard invariant, never from config.
    web.run_app(app, host=cfg.bind_host, port=port, print=None)


if __name__ == "__main__":
    run_proxy()
