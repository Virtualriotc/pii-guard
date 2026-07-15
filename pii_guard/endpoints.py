"""Endpoint policy — single source of truth for method+path allowlisting.

Match on **method + path**, never a substring of the full URL. The `?beta=true`
query on `/v1/messages` is allowed (verified in the W-1 spike); path stays the
key. Everything not explicitly allowed is fail-closed:
  - POST with a body to an unknown path -> BLOCK
  - GET carrying query params to an unknown path -> BLOCK
  - a bare safe GET / HEAD to an allowed path -> passthrough
"""

from __future__ import annotations

from enum import Enum

# POST bodies here carry the prompt+history and MUST be masked.
MASK_POST_PATHS = {"/v1/messages", "/v1/messages/count_tokens"}  # + optional ?beta=true

# GETs allowed as passthrough (no PII). Extended only after W-1 proves safe.
ALLOW_GET_PATHS = {"/status", "/v1/models"}
# everything else: POST-with-body -> BLOCK; GET-with-query -> BLOCK; bare safe GET -> passthrough

# Query keys allowed to be forwarded upstream on MASK paths. Everything else in
# the query string is dropped, so it can never become an unmasked byte channel
# (only the API-required `?beta=true` survives). Verified in the W-1 spike.
FORWARD_QUERY_ALLOWLIST = frozenset({"beta"})


class RouteAction(str, Enum):
    MASK = "mask"  # POST body must go through the transformer
    PASSTHROUGH = "passthrough"  # forward as-is (no body, no PII)
    BLOCK = "block"  # fail closed


def classify(method: str, path: str, has_query: bool, has_body: bool) -> RouteAction:
    """Decide what to do with a request based ONLY on method + path (+ shape).

    Query values are never inspected; only whether any query key exists.
    Body values are never inspected here; only whether a body exists.
    """
    method = method.upper()

    if method in ("GET", "HEAD"):
        # Bare HEAD / (Claude Code's health probe) and allowlisted GETs pass.
        if method == "HEAD" and path == "/" and not has_query:
            return RouteAction.PASSTHROUGH
        if path in ALLOW_GET_PATHS and not has_query:
            return RouteAction.PASSTHROUGH
        # Allowlisted GET path that carries a query -> block (unknown query surface).
        # Unknown GET path with or without query -> block.
        return RouteAction.BLOCK

    if method == "POST":
        if path in MASK_POST_PATHS:
            return RouteAction.MASK
        # Any other POST that carries a body -> fail closed.
        if has_body:
            return RouteAction.BLOCK
        # A bodiless POST to an unknown path is still not allowlisted -> block.
        return RouteAction.BLOCK

    # PUT/DELETE/PATCH/etc. -> not allowlisted -> block.
    return RouteAction.BLOCK
