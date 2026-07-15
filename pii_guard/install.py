"""Wire the masker into the proxy without touching proxy.py.

`install_masker(engine, config)` builds a request transformer that:
  - derives the per-session key from the ctx session id (`session.session_key_for`);
  - runs `walk.redact_json(body, engine, masker, session_key, config)`;
  - returns the resulting `ProxyDecision` (forward masked | block).

It then registers that transformer via `proxy.set_request_transformer(...)`.
Fail-closed: if the ctx is missing a session key or anything raises, the
transformer returns a BLOCK decision (never forwards raw).

The transformer signature matches the proxy contract exactly:
    fn(body: bytes, ctx: dict) -> ProxyDecision
    ctx keys: {"path", "method", "session_key", "query_keys"}

Note: the proxy already surfaces a best-effort `session_key` in ctx as the raw
session-id bytes. We RE-DERIVE the HMAC session key here from those bytes so that
labels are stable and stateless (session.py owns the derivation).
"""

from __future__ import annotations

from typing import Callable

from .config import Config
from .contract import Engine, ProxyDecision
from .masker import StatelessMasker
from .session import session_key_for
from .walk import redact_json


def make_transformer(
    engine: Engine, config: Config, masker: StatelessMasker | None = None
) -> Callable[[bytes, dict], ProxyDecision]:
    """Build the proxy request transformer bound to a warm engine + config."""
    _masker = masker or StatelessMasker()

    def _transform(body: bytes, ctx: dict) -> ProxyDecision:
        try:
            raw_sid = ctx.get("session_key")
            if raw_sid is None:
                return ProxyDecision(
                    action="block",
                    masked_body=None,
                    reason="blocked: no session id (fail-closed)",
                    counts={},
                )
            # ctx carries the raw session-id bytes; derive the real HMAC key here.
            session_id = raw_sid.decode("utf-8") if isinstance(raw_sid, bytes) else str(raw_sid)
            session_key = session_key_for(session_id)
            return redact_json(body, engine, _masker, session_key, config)
        except Exception:
            return ProxyDecision(
                action="block",
                masked_body=None,
                reason="blocked: transformer error (fail-closed)",
                counts={},
            )

    return _transform


def install_masker(engine: Engine, config: Config) -> Callable[[bytes, dict], ProxyDecision]:
    """Register the masker transformer with the proxy; return it (for tests)."""
    from . import proxy

    transformer = make_transformer(engine, config)
    proxy.set_request_transformer(transformer)
    return transformer
