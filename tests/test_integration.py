"""W3 Step 5 — end-to-end: masker wired into the proxy via install_masker.

Runs the REAL proxy against a FAKE upstream (records bytes it receives) with the
FAKE engine. Asserts:
  - golden /v1/messages AND /v1/messages/count_tokens: no raw PII forwarded;
  - stable labels across a simulated 3-turn conversation (same session id);
  - STRICT: a customer name -> whole request blocked, upstream NOT hit;
  - STRICT: a 12-row customer CSV -> blocked;
  - STRICT: a single IBAN in a short prompt -> masked + forwarded;
  - STANDARD (PII_GUARD_MODE=standard): same name -> masked, not blocked.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import replace

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from pii_guard import proxy as proxy_mod
from pii_guard.config import Config
from pii_guard.install import install_masker
from tests.fake_engine import FakeEngine
from tests.fixtures import messages as gold
from tests.fixtures import synthetic_de as s

SID = "integration-session-1"


class UpstreamSpy:
    def __init__(self):
        self.hits: list[tuple[str, str, bytes]] = []

    async def handler(self, request: web.Request) -> web.StreamResponse:
        body = await request.read()
        self.hits.append((request.method, request.path, body))
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b"event: message_stop\ndata: {}\n\n")
        await resp.write_eof()
        return resp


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


async def _scenario(cfg: Config):
    up_server, spy = await _make_upstream()
    up_url = str(up_server._root).rstrip("/")
    cfg = replace(cfg, upstream=up_url)
    proxy_mod._set_test_upstream_host(cfg.upstream_host)
    install_masker(FakeEngine(), cfg)
    client = await _make_proxy_client(cfg)
    return client, spy, up_server


async def _teardown(client, up_server):
    proxy_mod.reset_request_transformer()
    proxy_mod._set_test_upstream_host(None)
    await client.close()
    await up_server.close()


def _post(client, path, body: bytes):
    return client.post(path, data=body, headers={"x-claude-code-session-id": SID})


# ---------------------------------------------------------------------------

def test_golden_messages_no_raw_pii_forwarded():
    """STRICT golden body has a name/address -> blocked (open-class). Balanced
    forwards it fully masked. Here we assert STANDARD forwards with no raw PII."""
    async def go():
        cfg = replace(Config(), mode="standard")
        client, spy, up = await _scenario(cfg)
        try:
            resp = await _post(client, "/v1/messages", gold.messages_body_bytes())
            # The golden body contains a SECRET (AWS key in bash dump) -> block.
            assert resp.status >= 400
            assert spy.hits == []
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_golden_messages_without_secret_forwarded_masked():
    """A golden-shaped body WITHOUT secrets, standard -> forwarded, no raw PII."""
    async def go():
        cfg = replace(Config(), mode="standard")
        client, spy, up = await _scenario(cfg)
        try:
            body = gold.messages_body()
            # drop the message carrying the bash secret dump + image
            body["messages"] = body["messages"][:3]
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            resp = await _post(client, "/v1/messages", raw)
            assert resp.status == 200
            assert len(spy.hits) == 1
            fwd = spy.hits[0][2]
            for pii in (s.PERSON_NAME, s.PERSON_NAME_2, s.IBAN_VALID, s.EMAIL, s.STREET_ADDRESS, s.DE_TAX_ID_VALID):
                assert pii.encode() not in fwd, pii
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_count_tokens_masked_identically():
    async def go():
        cfg = replace(Config(), mode="standard")
        client, spy, up = await _scenario(cfg)
        try:
            body = gold.count_tokens_body()
            body["messages"] = body["messages"][:3]  # drop secret dump
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            resp = await _post(client, "/v1/messages/count_tokens", raw)
            assert resp.status == 200
            fwd = spy.hits[0][2]
            assert s.IBAN_VALID.encode() not in fwd
            assert s.EMAIL.encode() not in fwd
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_stable_labels_across_three_turns():
    """Same value + same session id -> identical label across 3 requests."""
    async def go():
        cfg = replace(Config(), mode="standard")
        client, spy, up = await _scenario(cfg)
        try:
            body = {
                "system": [{"type": "text", "text": "sys"}],
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": f"Mail: {s.EMAIL}"}]}
                ],
            }
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            labels = []
            for _ in range(3):
                resp = await _post(client, "/v1/messages", raw)
                assert resp.status == 200
            for _m, _p, fwd in spy.hits:
                doc = json.loads(fwd)
                txt = doc["messages"][0]["content"][0]["text"]
                labels.append(txt)
            assert len(set(labels)) == 1  # identical every turn (stateless, stable)
            assert "EMAIL_" in labels[0]
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_strict_customer_name_blocks_upstream_not_hit():
    async def go():
        cfg = replace(Config(), mode="strict")
        client, spy, up = await _scenario(cfg)
        try:
            body = {
                "system": [{"type": "text", "text": "sys"}],
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": f"Kunde {s.PERSON_NAME}"}]}
                ],
            }
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            resp = await _post(client, "/v1/messages", raw)
            assert resp.status >= 400
            assert spy.hits == []  # upstream NEVER hit
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_strict_customer_csv_12_rows_blocked():
    async def go():
        cfg = replace(Config(), mode="strict")
        client, spy, up = await _scenario(cfg)
        try:
            rows = ["name,iban,email"]
            for i in range(12):
                rows.append(f"Klara Vogelsang,{s.IBAN_VALID},klara{i}@example.de")
            csv_text = "\n".join(rows)
            body = {
                "messages": [
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c", "content": csv_text}]}
                ]
            }
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            resp = await _post(client, "/v1/messages", raw)
            assert resp.status >= 400
            assert spy.hits == []
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_strict_single_iban_masked_and_forwarded():
    async def go():
        cfg = replace(Config(), mode="strict")
        client, spy, up = await _scenario(cfg)
        try:
            body = {
                "system": [{"type": "text", "text": "sys"}],
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": f"IBAN {s.IBAN_VALID} bitte"}]}
                ],
            }
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            resp = await _post(client, "/v1/messages", raw)
            assert resp.status == 200
            fwd = spy.hits[0][2]
            assert s.IBAN_VALID.encode() not in fwd
            assert b"IBAN_" in fwd
        finally:
            await _teardown(client, up)

    asyncio.run(go())


def test_standard_name_masked_not_blocked():
    async def go():
        os.environ["PII_GUARD_MODE"] = "standard"
        try:
            cfg = Config()  # mode resolved via env
            client, spy, up = await _scenario(cfg)
            try:
                body = {
                    "system": [{"type": "text", "text": "sys"}],
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": f"Kunde {s.PERSON_NAME}"}]}
                    ],
                }
                raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                resp = await _post(client, "/v1/messages", raw)
                assert resp.status == 200  # masked, not blocked
                fwd = spy.hits[0][2]
                assert s.PERSON_NAME.encode() not in fwd
                assert b"PERSON_" in fwd
            finally:
                await _teardown(client, up)
        finally:
            os.environ.pop("PII_GUARD_MODE", None)

    asyncio.run(go())
