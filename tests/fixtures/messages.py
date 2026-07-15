"""Golden `/v1/messages` + `/v1/messages/count_tokens` request bodies.

Shaped after the REAL Claude Code payload captured in the W-1 spike (top-level
keys: system, messages, model, max_tokens, stream, tools, metadata, ...). PII is
embedded in the places it actually flows:
  - the system prompt text (auto-loaded context),
  - a user message text block,
  - a `tool_result` block whose `content` is a JSON *string* (the MCP/DB shape),
  - a dotenv-looking Bash tool_result,
  - one image block (base64) for the image-policy tests.

Also provides:
  - `messages_body_bytes()`  -> the golden request as UTF-8 JSON bytes
  - `count_tokens_body_bytes()` -> same prompt/history minus stream/max_tokens
  - `gzip_body(...)` -> gzipped variant (for bodyio/proxy decompression tests)
  - `base64_embedded_iban_body_bytes()` -> a body with an IBAN hidden in base64

Everything is synthetic (imports from `synthetic_de`).
"""

from __future__ import annotations

import base64
import gzip
import json

from . import synthetic_de as s


# A tiny 1x1 transparent PNG (base64) — stands in for a real screenshot/image.
_PNG_1x1 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _messages_list() -> list:
    """Multi-turn messages with text + tool_use + tool_result (incl. nested JSON)."""
    # tool_result.content as a JSON STRING (the MCP/DB result shape).
    db_result_content = json.dumps(
        {
            "rows": [
                {
                    "id": 1,
                    "name": s.PERSON_NAME,
                    "iban": s.IBAN_VALID,
                    "email": s.EMAIL,
                    "steuer_id": s.DE_TAX_ID_VALID,
                }
            ],
            "count": 1,
        },
        ensure_ascii=False,
    )
    # A Bash tool_result that looks like a dumped .env file.
    bash_env_dump = (
        f"{s.SECRET_AWS_KEY_LINE}\n"
        f"CUSTOMER_IBAN={s.IBAN_VALID}\n"
        f"CONTACT_PHONE={s.PHONE_DE}\n"
    )
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"Bitte pruefe den Kunden {s.PERSON_NAME} "
                        f"(Adresse {s.STREET_ADDRESS})."
                    ),
                }
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_01",
                    "name": "supabase_query",
                    "input": {"sql": "select * from customers where id = 1"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01",
                    "content": db_result_content,  # <- JSON string with PII inside
                }
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_02",
                    "name": "Bash",
                    "input": {"command": "cat .env"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_02",
                    "content": bash_env_dump,  # <- dotenv shape w/ secret + IBAN
                },
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": _PNG_1x1,
                    },
                },
            ],
        },
    ]


def messages_body() -> dict:
    """The golden `/v1/messages` request body (dict form)."""
    return {
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "stream": True,
        # System prompt = STATIC scaffolding (skipped by default, FIX 1). Real PII
        # lives in `messages` (tool results), not here — so the golden `system`
        # carries no PII, mirroring the real scan-scope model.
        "system": [
            {
                "type": "text",
                "text": (
                    "Du bist ein Assistent fuer Muster GmbH. Antworte praezise und "
                    "zitiere immer die Quelldateien."
                ),
            }
        ],
        "messages": _messages_list(),
        "tools": [
            {
                "name": "supabase_query",
                "description": "Query the customer DB",
                "input_schema": {"type": "object", "properties": {"sql": {"type": "string"}}},
            }
        ],
        "metadata": {"user_id": "synthetic-user"},
    }


def count_tokens_body() -> dict:
    """The golden `/v1/messages/count_tokens` body — same prompt+history.

    count_tokens carries the SAME system + messages (full history) and must be
    masked identically; it omits inference-only fields (max_tokens, stream).
    """
    body = messages_body()
    body.pop("max_tokens", None)
    body.pop("stream", None)
    return body


def messages_body_bytes() -> bytes:
    return json.dumps(messages_body(), ensure_ascii=False).encode("utf-8")


def count_tokens_body_bytes() -> bytes:
    return json.dumps(count_tokens_body(), ensure_ascii=False).encode("utf-8")


def gzip_body(raw: bytes) -> bytes:
    """Gzip a body (for Content-Encoding: gzip decompression tests)."""
    return gzip.compress(raw)


def base64_embedded_iban_body_bytes() -> bytes:
    """A `/v1/messages` body where an IBAN is hidden inside a base64 blob.

    Simulates a tool result that base64-encodes a payload; the masker must
    decode-and-scan (within caps) or block, not forward the encoded IBAN raw.
    """
    hidden = json.dumps({"iban": s.IBAN_VALID, "owner": s.PERSON_NAME}).encode("utf-8")
    blob = base64.b64encode(hidden).decode("ascii")
    body = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 256,
        "stream": True,
        "system": [{"type": "text", "text": "System."}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_b64",
                        "content": f"Encoded export follows: {blob}",
                    }
                ],
            }
        ],
    }
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


# The raw PII strings that MUST NOT survive masking (for leak assertions in W3).
RAW_PII_MUST_NOT_LEAK: tuple[str, ...] = (
    s.PERSON_NAME,
    s.PERSON_NAME_2,
    s.IBAN_VALID,
    s.EMAIL,
    s.DE_TAX_ID_VALID,
    s.PHONE_DE,
    s.STREET_ADDRESS,
    s.SECRET_AWS,
)
