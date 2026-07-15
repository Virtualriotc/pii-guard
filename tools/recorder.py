"""W-1 protocol spike recorder.

A DUMB local server that Claude Code can be pointed at via
`ANTHROPIC_BASE_URL=http://127.0.0.1:8787`. For every incoming request it
records the *structure only* of what Claude Code sends — never any header
value, never any body value — to `docs/protocol-capture.jsonl`, then returns a
minimal canned Anthropic-style response so the client does not hang.

What we record per request (all non-sensitive metadata):
  - method, path, query_keys (names only)
  - header_names (names only, lowercased, sorted)
  - content_encoding (the value of Content-Encoding is a structural fact, safe)
  - content_type (structural)
  - body_top_level_keys (JSON top-level key NAMES only; never values)
  - body_len (int byte count), body_is_json (bool), is_gzip_magic (bool)
  - stream_requested (bool, from parsed `stream` key presence/truthiness ONLY
    inferred from top-level key name — value read as bool only, not stored raw)

We deliberately do NOT log:
  - any header value (auth tokens, api keys, session ids, cookies)
  - any body value (prompt text, message content, tool results)

Run:
    ANTHROPIC_BASE_URL unset here; start this, then in another shell:
    .venv/bin/python tools/recorder.py
    # then:
    ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude -p "say hi"
"""

from __future__ import annotations

import gzip
import json
import zlib
from datetime import datetime, timezone
from pathlib import Path

from aiohttp import web

CAPTURE_PATH = Path(__file__).resolve().parent.parent / "docs" / "protocol-capture.jsonl"
HOST = "127.0.0.1"
PORT = 8787

# Header names that are structural facts safe to record (we only ever record
# NAMES, never values — this set is unused for filtering, kept for reference).


def _decode_body(raw: bytes, content_encoding: str | None) -> bytes | None:
    """Best-effort decode for STRUCTURE inspection only. Never logged raw."""
    if not raw:
        return raw
    enc = (content_encoding or "").lower()
    try:
        if "gzip" in enc:
            return gzip.decompress(raw)
        if "deflate" in enc:
            try:
                return zlib.decompress(raw)
            except zlib.error:
                return zlib.decompress(raw, -zlib.MAX_WBITS)
        return raw
    except Exception:
        return None


def _top_level_keys(decoded: bytes | None) -> tuple[list[str] | None, bool, bool]:
    """Return (top_level_key_names, body_is_json, stream_flag). Values never stored."""
    if decoded is None:
        return None, False, False
    try:
        obj = json.loads(decoded.decode("utf-8"))
    except Exception:
        return None, False, False
    if not isinstance(obj, dict):
        return None, True, False
    keys = sorted(obj.keys())
    # Read stream flag as a bool ONLY (never the value of anything sensitive).
    stream_flag = bool(obj.get("stream", False))
    return keys, True, stream_flag


async def _record(request: web.Request) -> None:
    raw = await request.read()
    content_encoding = request.headers.get("Content-Encoding")
    decoded = _decode_body(raw, content_encoding)
    top_keys, is_json, stream_flag = _top_level_keys(decoded)
    is_gzip_magic = len(raw) >= 2 and raw[0] == 0x1F and raw[1] == 0x8B

    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "method": request.method,
        "path": request.path,
        "query_keys": sorted(request.query.keys()),
        "header_names": sorted(k.lower() for k in request.headers.keys()),
        "content_encoding": content_encoding,
        "content_type": request.headers.get("Content-Type"),
        "body_len": len(raw),
        "body_is_json": is_json,
        "body_top_level_keys": top_keys,
        "is_gzip_magic": is_gzip_magic,
        "stream_requested": stream_flag,
    }
    with CAPTURE_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _canned_messages_response(stream: bool) -> web.StreamResponse:
    """Minimal Anthropic-style /v1/messages response so the client completes."""
    if not stream:
        body = {
            "id": "msg_recorder",
            "type": "message",
            "role": "assistant",
            "model": "claude-recorder",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        return web.json_response(body)
    # SSE stream is built by the caller (needs to write chunks).
    raise RuntimeError("stream handled inline")


async def handle(request: web.Request) -> web.StreamResponse:
    await _record(request)

    path = request.path
    if path == "/v1/messages/count_tokens":
        return web.json_response({"input_tokens": 1})

    if path == "/v1/messages":
        # Was streaming requested? Re-read is cheap enough; we already recorded.
        raw = await request.read()
        content_encoding = request.headers.get("Content-Encoding")
        decoded = _decode_body(raw, content_encoding)
        _, _, stream_flag = _top_level_keys(decoded)
        if not stream_flag:
            return _canned_messages_response(stream=False)
        # Minimal SSE stream mimicking Anthropic's event sequence.
        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
        )
        await resp.prepare(request)

        async def send(event: str, data: dict) -> None:
            await resp.write(
                f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
            )

        await send(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_recorder",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-recorder",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 0},
                },
            },
        )
        await send(
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        )
        await send(
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        )
        await send("content_block_stop", {"type": "content_block_stop", "index": 0})
        await send(
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 1}},
        )
        await send("message_stop", {"type": "message_stop"})
        await resp.write_eof()
        return resp

    if request.method == "GET":
        # model list / status style GETs
        if path == "/v1/models":
            return web.json_response({"data": [{"id": "claude-recorder", "type": "model"}]})
        return web.json_response({"ok": True})

    # Any other POST/endpoint: canned generic response.
    return web.json_response({"ok": True})


def main() -> None:
    CAPTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    app = web.Application(client_max_size=1024 * 1024 * 64)
    app.router.add_route("*", "/{tail:.*}", handle)
    print(f"[recorder] listening on http://{HOST}:{PORT}")
    print(f"[recorder] structure-only capture -> {CAPTURE_PATH}")
    print("[recorder] run: ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude -p 'say hi'")
    web.run_app(app, host=HOST, port=PORT, print=None)


if __name__ == "__main__":
    main()
