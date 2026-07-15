"""Regression: CRITICAL #3 — nested image blocks + binary base64 bypass.

Two leaks:
  (a) `images._find_image_blocks` only inspected direct messages[].content[]
      blocks, so an image block nested inside a tool_result content ARRAY was
      never policed -> raw pixels forwarded.
  (b) `walk._scan_base64` silently skipped a base64 blob that decoded to
      non-UTF-8 (binary/compressed) bytes -> a binary blob (which could be an
      image or compressed PII) forwarded unscanned.
"""

from __future__ import annotations

import base64
import json
from dataclasses import replace

from pii_guard.config import Config
from pii_guard.images import handle_image_blocks
from pii_guard.masker import StatelessMasker
from pii_guard.walk import redact_json
from tests.fake_engine import FakeEngine

KEY = b"\x07" * 32
_PNG_1x1 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _strict() -> Config:
    return replace(Config(), mode="strict")


# --- (a) image nested inside a tool_result content array must be policed -----

def test_nested_image_in_tool_result_is_detected():
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {"type": "text", "text": "screenshot:"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": _PNG_1x1,
                                },
                            },
                        ],
                    }
                ],
            }
        ]
    }
    cfg = Config(mask_images=False, images_when_off="block")
    dec = handle_image_blocks(body, cfg)
    assert dec.action == "block"  # the nested image is now found + blocked
    assert dec.image_count == 1
    assert _PNG_1x1 not in (dec.reason or "")


def test_nested_image_replaced_drops_pixels():
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": _PNG_1x1,
                                },
                            }
                        ],
                    }
                ],
            }
        ]
    }
    cfg = Config(mask_images=True)
    dec = handle_image_blocks(
        body, cfg,
        ocr_fn=lambda d, m: __import__("pii_guard.images", fromlist=["OcrResult"]).OcrResult("clean", 0.99),
        mask_fn=lambda t: t,
    )
    assert dec.action == "replaced"
    assert _PNG_1x1 not in json.dumps(dec.new_body_json, ensure_ascii=False)


# --- (b) binary (non-UTF-8) base64 blob in text content must block ----------

def test_binary_base64_blob_blocks():
    # Random binary bytes -> base64. Decodes to non-UTF-8 -> must block, not skip.
    blob = base64.b64encode(bytes(range(200, 250)) * 4).decode("ascii")
    body = {
        "messages": [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "b",
                 "content": f"raw blob: {blob}"}]}
        ]
    }
    d = redact_json(json.dumps(body).encode(), FakeEngine(), StatelessMasker(), KEY, _strict())
    assert d.action == "block"
    assert d.masked_body is None


def test_utf8_base64_without_pii_still_forwards():
    # A base64 blob that decodes to clean UTF-8 text (no PII) must NOT block.
    blob = base64.b64encode(b"hallo welt, kein geheimnis hier").decode("ascii")
    body = {
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": f"note {blob}"}]}
        ]
    }
    d = redact_json(json.dumps(body).encode(), FakeEngine(), StatelessMasker(), KEY, _strict())
    assert d.action == "forward"
