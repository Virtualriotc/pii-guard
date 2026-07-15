"""Request pipeline — the security-critical glue that composes the guard.

`build_transformer(engine, config)` returns the `Callable[[bytes, dict], ProxyDecision]`
the proxy installs via `set_request_transformer`. For EVERY inference request it
runs, IN ORDER:

  (a) parse the JSON body                    -> parse error => BLOCK (fail closed)
  (b) images.handle_image_blocks(body, cfg)  -> "block" => BLOCK; "replaced"/
      "forward" => continue with the (possibly image-stripped) body
  (c) walk.redact_json(body, engine, masker, session_key, cfg)
                                             -> the masked/blocked ProxyDecision
  (d) audit.record(endpoint, action, counts_by_kind, latency_ms, mode)
                                             -> TYPES + COUNTS only, never values

Return the ProxyDecision from (c). ANY exception anywhere -> a BLOCK decision:
this transformer NEVER returns a `forward` on an error path, so a bug here cannot
turn into a leak. The proxy itself also fail-closes on a raised exception, but we
catch here too so the audit line is still written and the block reason is stable.

Fail-closed specifics:
  - JSON parse error / non-object top level -> block.
  - Image policy says block (unscanned image, low-OCR, no backend) -> block.
  - `mask_images=true` with no OCR backend wired yet -> `handle_image_blocks`
    itself fail-closes to block (we pass no `ocr_fn`); correct until OCR lands.
  - walk/masker error -> `redact_json` returns a block ProxyDecision.
  - anything unexpected -> the outer `except` returns a block.

No PII value ever reaches the audit log or a block reason (walk/policy/masker
guarantee value-free reasons; we only forward those + counts).
"""

from __future__ import annotations

import json
import time
from typing import Callable

from . import audit, blockmsg, images
from .config import Config
from .contract import Engine, ProxyDecision
from .masker import StatelessMasker
from .session import session_key_for
from .walk import redact_json


def _block(reason: str) -> ProxyDecision:
    """A fail-closed block decision. Reason names TYPE/location, never a value."""
    return ProxyDecision(action="block", masked_body=None, reason=reason, counts={})


def build_transformer(
    engine: Engine, config: Config, masker: StatelessMasker | None = None
) -> Callable[[bytes, dict], ProxyDecision]:
    """Compose images -> walk -> audit into the proxy request transformer.

    Bound to a warm `engine` + `config`. The returned callable is what the proxy
    calls per request; it owns the fail-closed contract end to end.
    """
    _masker = masker or StatelessMasker()

    def _transform(body: bytes, ctx: dict) -> ProxyDecision:
        started = time.monotonic()
        endpoint = ctx.get("path", "") if isinstance(ctx, dict) else ""
        mode = config.resolved_mode()
        decision: ProxyDecision

        try:
            # -- session key: ctx carries raw session-id bytes; derive HMAC key.
            raw_sid = ctx.get("session_key") if isinstance(ctx, dict) else None
            if raw_sid is None:
                decision = _block("blocked: no session id (fail-closed)")
                return decision
            session_id = (
                raw_sid.decode("utf-8") if isinstance(raw_sid, bytes) else str(raw_sid)
            )
            session_key = session_key_for(session_id)

            # -- (a) parse the JSON body. Parse error / non-object -> block.
            try:
                parsed = json.loads(body.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
                decision = _block("blocked: request body is not valid JSON (fail-closed)")
                return decision
            if not isinstance(parsed, dict):
                # Anthropic request bodies are objects; anything else is unexpected.
                decision = _block("blocked: unexpected top-level JSON shape (fail-closed)")
                return decision

            # -- (b) image policy. No OCR backend is wired yet, so mask_images=true
            #    fail-closes to block inside handle_image_blocks (ocr_fn=None).
            img = images.handle_image_blocks(parsed, config)
            if img.action == "block":
                decision = _block(img.reason or "blocked: image policy (fail-closed)")
                return decision

            # -- choose the bytes the walk will scan. On "replaced" the image
            #    blocks were swapped for masked OCR text (raw pixels dropped): scan
            #    the rebuilt body. On "forward" (no image, or allow_log) scan the
            #    ORIGINAL wire bytes so the walk sees exactly what would be sent.
            if img.action == "replaced" and img.new_body_json is not None:
                walk_body = json.dumps(img.new_body_json, ensure_ascii=False).encode("utf-8")
            else:
                walk_body = body

            # -- (c) recursive walk + policy -> the masked/blocked decision. A
            #    detected block-class span or secret ALWAYS blocks; there is no
            #    approval path (no on-disk trust state a same-user model could forge).
            decision = redact_json(walk_body, engine, _masker, session_key, config)

            # -- on a BLOCK: build the VALUE-FREE, informative block body for
            #    Claude Code (types + counts + "not sent to API" + remedy). The
            #    block is TERMINAL — there is no approve/review affordance.
            if decision.action != "forward" and isinstance(ctx, dict):
                ctx["block_body"] = blockmsg.build(decision)
            return decision

        except Exception:
            # Absolute fail-closed backstop: never forward raw on any error.
            decision = _block("blocked: pipeline error (fail-closed)")
            return decision

        finally:
            # -- (d) audit the outcome: types + counts + latency + mode only.
            #    Wrapped so an audit failure can never flip a block into a forward
            #    or leak; on audit error we simply skip the line (best effort).
            try:
                latency_ms = (time.monotonic() - started) * 1000.0
                audit.record(
                    endpoint=endpoint,
                    action=decision.action,
                    counts_by_kind=decision.counts,
                    latency_ms=latency_ms,
                    mode=mode,
                )
            except Exception:
                pass

    return _transform


# TODO(perf): safe per-node scan cache. A per-node detection cache would cut warm
# latency on Claude Code's full-history re-sends, but a caching bug could skip a
# scan (= a leak). Correctness first; add only as a later, separately-audited step
# keyed on a canonicalized node hash with a proven no-skip invariant.
