"""W5 image-policy tests.

Four paths through `handle_image_blocks`:
  1. mask_images=false, images_when_off="block"  -> block (default)
  2. mask_images=false, images_when_off="allow_log" -> forward + flag
  3. mask_images=true                              -> OCR runs; RAW BASE64 NEVER
                                                      forwarded (replaced by masked
                                                      OCR text); pixels dropped
  4. mask_images=true, low OCR confidence          -> block (fail closed)

The single hard invariant across every non-block path: the original base64
image data MUST be ABSENT from the resulting body.
"""

from __future__ import annotations

import copy
import json

from pii_guard.config import Config
from pii_guard.images import ImageDecision, OcrResult, handle_image_blocks
from tests.fixtures import messages as m


# The base64 pixel payload that must never survive a forward/replace.
_RAW_B64 = m._PNG_1x1


def _body_with_image() -> dict:
    return copy.deepcopy(m.messages_body())


def _body_no_image() -> dict:
    """A messages body with the image block stripped (a no-op case)."""
    body = copy.deepcopy(m.messages_body())
    for msg in body["messages"]:
        content = msg.get("content")
        if isinstance(content, list):
            msg["content"] = [b for b in content if b.get("type") != "image"]
    return body


def _all_data_strings(obj) -> list[str]:
    """Collect every base64 `data` string still present in the body tree."""
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "data" and isinstance(v, str):
                found.append(v)
            else:
                found.extend(_all_data_strings(v))
    elif isinstance(obj, list):
        for v in obj:
            found.extend(_all_data_strings(v))
    return found


def _has_image_block(obj) -> bool:
    if isinstance(obj, dict):
        if obj.get("type") == "image":
            return True
        return any(_has_image_block(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_image_block(v) for v in obj)
    return False


# --- Path 1: default off -> block --------------------------------------------

def test_off_block_default_blocks():
    cfg = Config(mask_images=False, images_when_off="block")
    dec = handle_image_blocks(_body_with_image(), cfg)
    assert isinstance(dec, ImageDecision)
    assert dec.action == "block"
    assert dec.new_body_json is None
    assert dec.reason  # names a reason, no raw value
    assert _RAW_B64 not in (dec.reason or "")


def test_no_image_forwards_untouched_even_when_off():
    cfg = Config(mask_images=False, images_when_off="block")
    body = _body_no_image()
    dec = handle_image_blocks(body, cfg)
    assert dec.action == "forward"
    # Body is returned unchanged (no image to police).
    assert dec.new_body_json == body


# --- Path 2: off + allow_log -> forward + flag -------------------------------

def test_off_allow_log_forwards_with_flag():
    cfg = Config(mask_images=False, images_when_off="allow_log")
    dec = handle_image_blocks(_body_with_image(), cfg)
    assert dec.action == "forward"
    assert dec.flagged is True  # audit note: an image was let through un-OCR'd
    assert dec.image_count == 1
    # allow_log means the pixels DO go through (user accepted the risk) — the
    # image block is still present and unchanged.
    assert _has_image_block(dec.new_body_json)
    assert _RAW_B64 in _all_data_strings(dec.new_body_json)


# --- Path 3: mask_images=true -> OCR, raw pixels dropped ----------------------

def _fake_ocr_clean(_data: str, _media_type: str) -> OcrResult:
    """OCR returns clean text (no PII) with high confidence."""
    return OcrResult(text="Rechnung Nr 4 Betrag faellig", confidence=0.97)


# A DISTINCT IBAN that appears ONLY in the image OCR text, so leak assertions
# scoped to the OCR transcript can't collide with IBANs elsewhere in the body.
_OCR_ONLY_IBAN = "DE89370400440532013000"  # synthetic, valid-format


def _fake_ocr_with_pii(_data: str, _media_type: str) -> OcrResult:
    """OCR reads an IBAN off the image (high confidence)."""
    return OcrResult(text=f"Konto {_OCR_ONLY_IBAN} von Kunde", confidence=0.95)


def _fake_ocr_low_conf(_data: str, _media_type: str) -> OcrResult:
    return OcrResult(text="???", confidence=0.20)


def _mask_iban(text: str) -> str:
    """Stand-in masker: replaces the OCR-only synthetic IBAN with a label."""
    return text.replace(_OCR_ONLY_IBAN, "IBAN_XXXX")


def test_mask_true_replaces_image_and_drops_base64():
    cfg = Config(mask_images=True)
    dec = handle_image_blocks(
        _body_with_image(), cfg, ocr_fn=_fake_ocr_with_pii, mask_fn=_mask_iban
    )
    assert dec.action == "replaced"
    # THE hard invariant: no base64 pixels survive anywhere in the new body.
    assert _RAW_B64 not in json.dumps(dec.new_body_json, ensure_ascii=False)
    assert _all_data_strings(dec.new_body_json) == []
    assert not _has_image_block(dec.new_body_json)
    # The masked OCR text made it in; the raw OCR-only IBAN did NOT.
    # (Other IBANs elsewhere in the body are W3's job, not images.py's.)
    flat = json.dumps(dec.new_body_json, ensure_ascii=False)
    assert "IBAN_XXXX" in flat
    assert _OCR_ONLY_IBAN not in flat


def test_mask_true_clean_image_still_drops_pixels():
    cfg = Config(mask_images=True)
    dec = handle_image_blocks(
        _body_with_image(), cfg, ocr_fn=_fake_ocr_clean, mask_fn=_mask_iban
    )
    assert dec.action == "replaced"
    assert _RAW_B64 not in json.dumps(dec.new_body_json, ensure_ascii=False)
    assert _all_data_strings(dec.new_body_json) == []


# --- Path 4: mask_images=true + low confidence -> block (fail closed) ---------

def test_mask_true_low_confidence_blocks():
    cfg = Config(mask_images=True)
    dec = handle_image_blocks(
        _body_with_image(), cfg, ocr_fn=_fake_ocr_low_conf, mask_fn=_mask_iban
    )
    assert dec.action == "block"
    assert dec.new_body_json is None
    assert dec.reason


def test_mask_true_without_ocr_fn_fails_closed():
    """mask_images=true but no OCR pluggable supplied -> block, never forward raw."""
    cfg = Config(mask_images=True)
    dec = handle_image_blocks(_body_with_image(), cfg, ocr_fn=None)
    assert dec.action == "block"
    assert dec.new_body_json is None


def test_ocr_raising_fails_closed():
    cfg = Config(mask_images=True)

    def _boom(_d, _m):  # noqa: ANN001
        raise RuntimeError("tesseract crashed")

    dec = handle_image_blocks(_body_with_image(), cfg, ocr_fn=_boom, mask_fn=_mask_iban)
    assert dec.action == "block"
    assert dec.new_body_json is None
