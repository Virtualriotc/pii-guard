"""W5 image policy — the raw image is NEVER forwarded once we mask (§4.4).

Claude Code sends images as base64 blocks inside a message's `content` list:

    {"type": "image",
     "source": {"type": "base64", "media_type": "image/png", "data": "<b64>"}}

Regex cannot read a picture, so an image is an opaque PII channel. Policy:

  - `mask_images=false, images_when_off="block"`  -> BLOCK (the safe default;
    declining OCR must never mean leaking pixels).
  - `mask_images=false, images_when_off="allow_log"` -> FORWARD unchanged but
    FLAG it for audit (the user explicitly accepted the risk).
  - `mask_images=true` -> run `ocr_fn` on each image, mask the extracted text
    with `mask_fn`, and REPLACE the image block with a text block carrying the
    masked transcript. The base64 pixels are DROPPED — never forwarded. Forwarding
    the original base64 while masking only a side transcript would still leak the
    picture (Codex new #1).
  - `mask_images=true` + any OCR confidence below `min_ocr_confidence`, or a
    missing `ocr_fn`, or an OCR/mask exception -> BLOCK (fail closed).

OCR is pluggable: pass any `ocr_fn(data_b64, media_type) -> OcrResult`. Tests fake
it; production wires Tesseract/Ollama-vision behind the same signature. No OCR
dependency is hard-required here.

This module is STANDALONE (no proxy import). It operates on the parsed request
JSON (a dict) and returns an `ImageDecision`; integration wires it into the walk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

# ocr_fn(base64_data, media_type) -> OcrResult
OcrFn = Callable[[str, str], "OcrResult"]
# mask_fn(text) -> masked_text  (the real masker; a stand-in in tests)
MaskFn = Callable[[str], str]

# Below this OCR confidence we cannot trust the transcript -> fail closed.
MIN_OCR_CONFIDENCE = 0.6


@dataclass(frozen=True)
class OcrResult:
    """The output of a pluggable OCR backend for a single image."""

    text: str
    confidence: float  # 0..1


@dataclass(frozen=True)
class ImageDecision:
    """What to do with a request that (may) contain image blocks.

    action:
      "forward"  -> use `new_body_json` as-is (no image, or allow_log pass-through)
      "replaced" -> image blocks swapped for masked OCR text; pixels dropped
      "block"    -> fail closed; `new_body_json` is None; `reason` names why
    """

    action: str  # "forward" | "block" | "replaced"
    new_body_json: dict | None
    reason: str | None = None
    flagged: bool = False  # audit: an un-OCR'd image was let through (allow_log)
    image_count: int = 0  # how many image blocks were seen
    counts: dict = field(default_factory=dict)  # reserved for audit parity


def _is_image_block(node: object) -> bool:
    """True iff `node` is an image block ({"type":"image", "source":{"data":...}}).

    We treat any dict with type=="image" OR a nested source.data pair as an image
    block, so a screenshot hiding in a tool_result content array (or anywhere
    else) is still policed (CRITICAL #3).
    """
    if not isinstance(node, dict):
        return False
    if node.get("type") == "image":
        return True
    src = node.get("source")
    return isinstance(src, dict) and isinstance(src.get("data"), str)


def _find_image_blocks(body_json: dict) -> list[dict]:
    """Return references to EVERY image block dict ANYWHERE in the tree.

    Recurses the whole request (messages, tool_result content arrays, nested
    structures) — not just direct messages[].content[]. This closes the bypass
    where an image block nested inside a tool_result forwarded raw pixels.
    """
    images: list[dict] = []

    def _walk(node: object) -> None:
        if _is_image_block(node):
            images.append(node)  # type: ignore[arg-type]
            return  # don't descend into an image block's own source
        if isinstance(node, dict):
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)

    _walk(body_json)
    return images


def _image_data(block: dict) -> tuple[str, str]:
    """Extract (base64_data, media_type) from an image block, tolerantly."""
    source = block.get("source") or {}
    data = source.get("data", "") if isinstance(source, dict) else ""
    media_type = source.get("media_type", "") if isinstance(source, dict) else ""
    return (data if isinstance(data, str) else ""), (
        media_type if isinstance(media_type, str) else ""
    )


def _block_decision(reason: str, image_count: int) -> ImageDecision:
    return ImageDecision(
        action="block", new_body_json=None, reason=reason, image_count=image_count
    )


def handle_image_blocks(
    body_json: dict,
    config,
    ocr_fn: OcrFn | None = None,
    mask_fn: MaskFn | None = None,
) -> ImageDecision:
    """Apply the image policy to a parsed request body.

    Pure function: does not mutate `body_json` on the replace path (works on a
    shallow-then-targeted copy). Returns an `ImageDecision`.
    """
    images = _find_image_blocks(body_json)
    n = len(images)

    if n == 0:
        # Nothing to police — forward the body untouched.
        return ImageDecision(action="forward", new_body_json=body_json, image_count=0)

    if not config.mask_images:
        if config.images_when_off == "allow_log":
            # User accepted the risk: forward pixels unchanged, flag for audit.
            return ImageDecision(
                action="forward",
                new_body_json=body_json,
                flagged=True,
                image_count=n,
            )
        # Default / any other value -> fail closed, block the request.
        return _block_decision(
            f"blocked: {n} image block(s) present and image masking is off", n
        )

    # mask_images == True -> OCR path. No OCR backend supplied -> fail closed.
    if ocr_fn is None:
        return _block_decision(
            "blocked: image masking enabled but no OCR backend available", n
        )
    if mask_fn is None:
        # No masker to sanitize the transcript -> we cannot safely forward text.
        return _block_decision(
            "blocked: image masking enabled but no masker available", n
        )

    # OCR each image and build the masked-text replacement. Any low-confidence
    # OCR or exception short-circuits to a hard block (fail closed) — we NEVER
    # forward raw pixels. The image block is dropped entirely.
    def _ocr_to_text_block(block: dict) -> dict:
        data, media_type = _image_data(block)
        result = ocr_fn(data, media_type)
        if result is None or result.confidence < MIN_OCR_CONFIDENCE:
            raise _LowConfidence
        masked_text = mask_fn(result.text)
        return {"type": "text", "text": f"[image OCR, pixels removed]\n{masked_text}"}

    try:
        new_body = _rebuild(body_json, _ocr_to_text_block)
    except _LowConfidence:
        return _block_decision(
            "blocked: OCR confidence too low on an image (fail-closed)", n
        )
    except Exception:
        return _block_decision("blocked: OCR/masking failed on an image (fail-closed)", n)

    return ImageDecision(action="replaced", new_body_json=new_body, image_count=n)


class _LowConfidence(Exception):
    """Internal signal: OCR confidence under threshold -> fail closed."""


def _rebuild(body_json: dict, image_to_block: Callable[[dict], dict]) -> dict:
    """Return a copy of body with EVERY image block (anywhere) swapped.

    Recurses the whole tree so an image nested in a tool_result content array is
    replaced too. Guarantees no image block (and thus no base64 `data`) survives
    in the returned tree — closing the nested-image bypass (CRITICAL #3).
    """

    def _transform(node: object) -> object:
        if _is_image_block(node):
            return image_to_block(node)  # type: ignore[arg-type]
        if isinstance(node, dict):
            return {k: _transform(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_transform(v) for v in node]
        return node

    return _transform(body_json)  # type: ignore[return-value]
