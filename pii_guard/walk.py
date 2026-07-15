"""Recursive JSON structure walk + sub-parsers -> a single ProxyDecision.

This is the leak-regression core. A Claude Code request body is JSON, but PII and
secrets routinely hide inside *strings that are themselves serialized* — a
tool_result whose `content` is a JSON string, a dotenv dump, a CSV, a URL query,
or a base64 blob. Scanning only the outer JSON string nodes is insufficient; we
must:

  1. walk EVERY string node (system text, messages[].content text,
     tool_use.input values, tool_result.content, nested arbitrarily);
  2. run the engine + masker on each string's literal text (this alone catches an
     IBAN/email/secret that appears verbatim inside a JSON-in-a-string, because
     `json.loads` already unescaped it into a plain Python string we scan);
  3. ADDITIONALLY sub-parse strings that look like JSON / dotenv / CSV /
     URL-query and recurse, so we can (a) apply key-name rules to keys that only
     exist inside the sub-document, and (b) count bulk records;
  4. apply KEY-NAME rules: a value under `client_secret` / `password` / `token` /
     `api_key` is treated as a secret regardless of its shape -> BLOCK;
  5. decode+scan base64 blobs within caps; a blob decoding to PII -> mark
     `base64_pii` (policy blocks it). Non-UTF-8 bytes are bounded-decompressed
     (gzip/zlib, #7) and scanned; if still unscannable -> `base64_binary` block.
     Never forward the encoded PII raw;
  6. hand the aggregated, value-free signals to `policy.decide`. If FORWARD,
     rebuild the JSON with masked strings and re-serialize.

Fail-closed: a non-JSON body, an unexpected shape, a masker error, or any
exception -> BLOCK, never forward raw.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from typing import Any

from .config import Config
from .contract import Detection, Engine, EntityKind, MaskResult, ProxyDecision
from .masker import StatelessMasker
from .policy import PolicySignals, decide

# Key names whose VALUE is a credential regardless of value shape.
_SECRET_KEY_NAMES = frozenset({"client_secret", "password", "token", "api_key", "secret", "apikey", "access_token", "refresh_token", "private_key"})

# TOP-LEVEL keys of a Claude Code request body that carry STATIC, user/developer-
# authored scaffolding (never live PII ingress) and are re-sent verbatim every
# turn: the `system` prompt (incl. auto-loaded CLAUDE.md/memory) and the `tools`
# schema array. Scanning them blocked ~100% of real traffic on false PERSON/ORG/
# SECRET hits (example names/orgs + high-entropy discriminator strings). They are
# skipped by TOP-LEVEL POSITION ONLY (never by key-name anywhere in the tree — a
# nested field called `system`/`tools` inside tool data is still scanned). Real
# PII ingress (file reads, Bash output, MCP/DB tool RESULTS) lands in `messages`
# (tool_result blocks) and `metadata`, which are ALWAYS scanned in full. Each
# branch can be re-enabled via config (`scan_system` / `scan_tools`).
_TOP_LEVEL_SCAN_FLAG = {"system": "scan_system", "tools": "scan_tools"}

# Known TOP-LEVEL Anthropic Messages API numeric params. These are protocol
# scalars (sampling/limits), never PII, and must round-trip as JSON numbers — a
# low-precision numeric match (e.g. `max_tokens`=32000 matching DE_PLZ) would
# stringify them into a placeholder and Anthropic 400s ("max_tokens: Input should
# be a valid integer"). Skipped by POSITION (top level only) so a same-named field
# buried in tool/message DATA is still scanned. Non-numeric values under these keys
# are NOT skipped (they'd be unexpected and are scanned normally).
_TOP_LEVEL_NUMERIC_PARAMS = frozenset(
    {"max_tokens", "temperature", "top_p", "top_k", "top_logprobs", "seed", "n"}
)

# PROTOCOL-ENUM keys + their EXACT allowed enum values. CRITICAL D: we no longer
# skip these keys by NAME (that leaked any PII sitting under an arbitrary nested
# field called `type`/`role`/`media_type` — tool/MCP data has such fields). Instead
# we SCAN the value and pass it through unscanned ONLY when it is EXACTLY one of
# the Anthropic-validated discriminator enums below. Any non-enum value under these
# keys is scanned like anything else (fail-safe default). A value under a
# DIFFERENTLY-named key is always scanned.
_ROLE_ENUM_VALUES = frozenset({"user", "assistant", "system", "tool"})
_TYPE_ENUM_VALUES = frozenset(
    {
        "text", "image", "tool_use", "tool_result", "thinking",
        "redacted_thinking", "document", "message", "base64", "url",
        "server_tool_use", "web_search_tool_result", "content", "message_start",
        "message_delta", "message_stop", "content_block_start",
        "content_block_delta", "content_block_stop", "input_json_delta",
        "text_delta", "thinking_delta", "signature_delta", "ping", "error",
    }
)
# Common MIME types Anthropic accepts for image/document source.media_type.
_MEDIA_TYPE_ENUM_VALUES = frozenset(
    {
        "image/png", "image/jpeg", "image/gif", "image/webp",
        "application/pdf", "text/plain",
    }
)
_PROTOCOL_ENUM_BY_KEY: dict[str, frozenset[str]] = {
    "role": _ROLE_ENUM_VALUES,
    "type": _TYPE_ENUM_VALUES,
    "media_type": _MEDIA_TYPE_ENUM_VALUES,
}


def _is_protocol_enum_value(key: str | None, value: object) -> bool:
    """True iff `value` under `key` is EXACTLY a known protocol discriminator enum.

    Only such an exact match is skipped from scanning (a fast, FP-free pass for the
    real protocol discriminators). Anything else under role/type/media_type — an
    email, an IBAN, a name, a secret — is scanned. Case-insensitive on the enum
    lookup; leading/trailing whitespace is ignored.
    """
    if key is None or not isinstance(value, str):
        return False
    allowed = _PROTOCOL_ENUM_BY_KEY.get(key.strip().lower())
    if allowed is None:
        return False
    return value.strip().lower() in allowed

# Protocol-noise patterns: a detection span whose text EXACTLY matches one of
# these is opaque scaffolding, not PII, and is DROPPED before it can force a
# block. Kept deliberately tight (full-string match, no substrings) so a real
# email/IBAN/name that merely sits under `id`/`model` is NOT suppressed.
#
# MEDIUM F: the model-id patterns REQUIRE a version DIGIT in the suffix, so a real
# hyphenated human name (`Claude-Michel`, `Gpt-Rene` — no digit) is NOT suppressed
# while every actual model id (`claude-opus-4-8`, `claude-sonnet-4-5`, `gpt-4o`)
# still matches (a model id always carries a version number).
_PROTOCOL_NOISE_RES = (
    re.compile(r"^(?:msg|toolu|tool|req)_[A-Za-z0-9]+$"),  # opaque Anthropic ids
    re.compile(r"^claude[-.][\w.-]*\d[\w.-]*$", re.IGNORECASE),  # claude model ids (versioned)
    re.compile(r"^gpt[-.][\w.-]*\d[\w.-]*$", re.IGNORECASE),  # gpt model ids (versioned)
    re.compile(
        r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
    ),  # RFC-4122 UUID
)
_ROLE_ENUMS = frozenset({"user", "assistant", "system", "tool"})


def _is_protocol_noise(text: str) -> bool:
    """True iff `text` is EXACTLY an opaque protocol token (not real content).

    Used to suppress false-positive detections (e.g. GLiNER scoring the model id
    `claude-opus-4-8` or the role `user` as PERSON ~0.9) that would otherwise
    block every request. Match is full-string; a real PII value under the same
    key does not match and is still caught.
    """
    t = text.strip()
    if t in _ROLE_ENUMS:
        return True
    return any(rx.match(t) for rx in _PROTOCOL_NOISE_RES)


def _strip_protocol_noise(det: Detection) -> Detection:
    """Drop detection spans whose text is exactly a protocol token.

    A SECRET span is NEVER dropped (a credential shaped like a token must still
    block — fail closed). Only benign open-class/structured misreads of pure
    scaffolding are removed.
    """
    kept = tuple(
        sp
        for sp in det.spans
        if sp.kind is EntityKind.SECRET or not _is_protocol_noise(sp.text)
    )
    if len(kept) == len(det.spans):
        return det
    return Detection(spans=kept)

# A base64 blob candidate: a long run of base64 chars (>= 24 -> >= 18 raw bytes).
_B64_RE = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")

# Recognize serialized-string shapes for sub-parsing.
_DOTENV_LINE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")


# gzip / zlib magic bytes: identify a compressed base64 payload before inflating.
_GZIP_MAGIC = b"\x1f\x8b"
_ZLIB_MAGIC = frozenset({b"\x78\x01", b"\x78\x9c", b"\x78\xda", b"\x78\x5e"})


# Known compression + image/container magic signatures. Presence in a decoded
# base64 blob is REAL evidence of concealed data (a compressed stream or image
# pixels we cannot scan for PII without inflating/OCR) — so it is hard-blocked
# regardless of size. Absence + a short decode (a hex SHA / UUID / nonce) is not.
_BINARY_MAGIC_PREFIXES: tuple[bytes, ...] = (
    b"\x1f\x8b",  # gzip
    b"\x78\x01", b"\x78\x9c", b"\x78\xda", b"\x78\x5e",  # zlib
    b"BZh",  # bzip2
    b"\xfd7zXZ\x00",  # xz
    b"\x28\xb5\x2f\xfd",  # zstd
    b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08",  # zip / office / jar
    b"Rar!\x1a\x07",  # rar
    b"7z\xbc\xaf\x27\x1c",  # 7z
    b"\x89PNG\r\n\x1a\n",  # png
    b"\xff\xd8\xff",  # jpeg
    b"GIF87a", b"GIF89a",  # gif
    b"BM",  # bmp
    b"%PDF",  # pdf
    b"II*\x00", b"MM\x00*",  # tiff
    b"RIFF",  # riff container (webp/wav/avi)
    b"OggS",  # ogg
    b"\x00\x00\x01\x00",  # ico
)


def _has_binary_magic(data: bytes) -> bool:
    """True if `data` opens with a known compression/image/container signature."""
    return any(data.startswith(sig) for sig in _BINARY_MAGIC_PREFIXES)


def _try_decompress(data: bytes, config: Config) -> str | None:
    """Bounded gzip/zlib decompress of `data`, returning UTF-8 text or None (#7).

    Detects gzip/zlib magic and inflates within the SAME DoS caps as the proxy
    body path (max_expanded_bytes / ratio / timeout via `bodyio._decompress_one`).
    Returns the decompressed UTF-8 text on success, or None if `data` is not
    (safely) gzip/zlib — in which case the caller fails closed (blocks). This lets
    `base64(gzip("...PII..."))` be inflated and scanned instead of silently passed.
    """
    import time

    from . import bodyio

    if data[:2] == _GZIP_MAGIC:
        encoding = "gzip"
    elif data[:2] in _ZLIB_MAGIC:
        encoding = "deflate"  # zlib-wrapped; bodyio tries zlib then raw deflate
    else:
        return None
    deadline = time.monotonic() + (config.decompress_timeout_ms / 1000.0)
    try:
        inflated = bodyio._decompress_one(data, encoding, config, deadline)
    except Exception:
        # Cap violation / corrupt stream / any error -> not safely decompressible;
        # return None so the caller fails closed (blocks the blob).
        return None
    try:
        return inflated.decode("utf-8")
    except UnicodeDecodeError:
        return None  # decompressed to non-text (nested/binary) -> caller blocks


class _Aggregator:
    """Collects value-free signals while the walk mutates string nodes in place."""

    def __init__(
        self,
        engine: Engine,
        masker: StatelessMasker,
        session_key: bytes,
        config: Config,
    ):
        self.engine = engine
        self.masker = masker
        self.session_key = session_key
        self.config = config
        self.kinds: set[EntityKind] = set()
        self.counts: dict[EntityKind, int] = {}
        self.bulk = False
        self.high_risk_bytes = False
        self.base64_pii = False
        self.base64_binary = False  # base64 decoding to non-UTF-8 binary -> block
        self.degraded = False  # a detection ran degraded (HIGH #5) -> policy blocks
        self.key_name_secret = False

    def _detect(self, text: str) -> Detection:
        """Run the engine and record any degraded state (HIGH #5, fail closed).

        A degraded detection means the scan was INCOMPLETE (a recognizer threw or
        the NER backend was unavailable) — policy blocks so we never forward on a
        half-run detector.
        """
        det = self.engine.detect(text, self.config.language)
        if det.degraded:
            self.degraded = True
        return det

    def _note(self, det: Detection) -> None:
        for kind, n in det.max_kind_counts.items():
            self.kinds.add(kind)
            self.counts[kind] = self.counts.get(kind, 0) + n

    def signals(self) -> PolicySignals:
        kinds = set(self.kinds)
        if self.key_name_secret:
            kinds.add(EntityKind.SECRET)
        return PolicySignals(
            kinds=frozenset(kinds),
            bulk=self.bulk,
            high_risk_bytes=self.high_risk_bytes,
            base64_pii=self.base64_pii,
            base64_binary=self.base64_binary,
            degraded=self.degraded,
        )

    # -- string handling --------------------------------------------------

    def mask_string(self, text: str, source: str | None = None) -> str:
        """Scan a string; record signals; return the masked string.

        Also runs the sub-parsers (JSON / dotenv / CSV / URL-query) and base64
        scan for their SIDE EFFECTS (signals), while the primary literal-text
        scan is what actually removes verbatim PII from the returned string.

        `source` is the dict key this string sits under (used only to route image
        `data` payloads to the image policy in `_scan_base64`).

        A detected block-class span or secret ALWAYS counts: there is no per-node
        approval path. Blocks are terminal by construction — the guard keeps no
        approvable trust state, so a same-user model cannot forge a self-approval.
        """
        det = self._detect(text)
        det = _strip_protocol_noise(det)  # drop opaque-scaffolding false positives

        self._note(det)

        # An oversized single node carrying ANY PII -> high-risk (strict blocks).
        oversized = (
            bool(det.spans)
            and len(text.encode("utf-8")) >= self.config.high_risk_min_bytes
        )
        if oversized:
            self.high_risk_bytes = True

        # Sub-parse for extra signals (key-name rules inside nested docs, bulk,
        # base64) so a nested SECRET / bulk / base64-PII still blocks.
        self._subscan(text)
        # Image `data` payloads are governed by the image policy (images.py runs
        # first: block / allow_log-forward / OCR-replace). Don't re-block them as
        # "binary" here or an opted-in allow_log image would block.
        self._scan_base64(text, is_image_data=(source == "data"))

        res: MaskResult = self.masker.mask(text, det, self.session_key)
        # A masker-forced block (secret span) is surfaced via signals; the string
        # itself is irrelevant because policy will block the whole request.
        if res.blocked:
            self.kinds.add(EntityKind.SECRET)
            return text  # not forwarded; whole request will be blocked
        return res.text

    def mask_scalar(self, value: object, source: str | None = None) -> object:
        """Scan a NON-string scalar (int/float) by stringifying it (CRITICAL #2).

        A numeric tax id / credit-card / phone can arrive as a JSON number, which
        the string-only walk skipped entirely — forwarding raw digits. We
        stringify, scan, and:
          - if the value flags a block-class kind or a secret, signals are
            recorded and policy blocks the request (raw digits never forwarded);
          - if it flags a mask-class kind, we return the STRING label (the JSON
            number becomes a string placeholder — safe, never the raw number);
          - if nothing is detected, we return the ORIGINAL scalar unchanged, so
            harmless numbers (max_tokens, temperature) keep their JSON type.
        `bool` is handled by the caller (never PII; passed through as-is).
        """
        text = str(value)
        masked = self.mask_string(text, source=source)
        # If the scan removed/relabelled anything, the string differs from the
        # original stringified value -> forward the (string) label, never the raw
        # number. Otherwise keep the original scalar type.
        if masked != text:
            return masked
        return value

    def _subscan(self, text: str) -> None:
        """Detect key-name secrets and bulk records inside serialized strings."""
        stripped = text.strip()

        # JSON-in-a-string.
        if stripped[:1] in "{[":
            try:
                sub = json.loads(stripped)
            except (json.JSONDecodeError, ValueError):
                sub = None
            if sub is not None:
                self._scan_parsed(sub)
                self._count_bulk_json(sub)
                return

        # dotenv (KEY=value lines) -> key-name rule on each key.
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if lines and all(_DOTENV_LINE_RE.match(ln.strip()) for ln in lines):
            for ln in lines:
                key = ln.split("=", 1)[0].strip().lower()
                if key in _SECRET_KEY_NAMES:
                    self.key_name_secret = True
            return

        # CSV / TSV -> bulk record count if it carries PII across rows.
        self._count_bulk_delimited(text)

        # URL query string -> key-name rule on params.
        if "=" in text and ("&" in text or "?" in text):
            self._scan_query(text)

    def _scan_parsed(self, node: Any) -> None:
        """Recurse a parsed sub-document applying key-name rules + PII scan."""
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(k, str) and k.strip().lower() in _SECRET_KEY_NAMES:
                    self.key_name_secret = True
                self._scan_parsed(v)
        elif isinstance(node, list):
            for v in node:
                self._scan_parsed(v)
        elif isinstance(node, str):
            det = self._detect(node)
            self._note(det)
            if det.has_secret:
                self.kinds.add(EntityKind.SECRET)

    def _count_bulk_json(self, node: Any) -> None:
        """A JSON array (or a dict wrapping one) with >= bulk_min_records PII rows."""
        arrays: list[list] = []
        if isinstance(node, list):
            arrays.append(node)
        elif isinstance(node, dict):
            for v in node.values():
                if isinstance(v, list):
                    arrays.append(v)
        for arr in arrays:
            pii_rows = 0
            for row in arr:
                if not isinstance(row, (dict, list, str)):
                    continue
                blob = json.dumps(row, ensure_ascii=False) if not isinstance(row, str) else row
                if self._detect(blob).spans:
                    pii_rows += 1
            if pii_rows >= self.config.bulk_min_records:
                self.bulk = True

    def _count_bulk_delimited(self, text: str) -> None:
        """CSV/TSV: >= bulk_min_records rows each carrying PII -> bulk."""
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) < self.config.bulk_min_records:
            return
        for delim in (",", "\t", ";"):
            # require a consistent multi-column shape to call it tabular
            if all(delim in ln for ln in lines[:3]):
                pii_rows = sum(
                    1 for ln in lines if self._detect(ln).spans
                )
                if pii_rows >= self.config.bulk_min_records:
                    self.bulk = True
                return

    def _scan_query(self, text: str) -> None:
        from urllib.parse import parse_qsl

        qs = text.split("?", 1)[-1]
        try:
            pairs = parse_qsl(qs, keep_blank_values=True)
        except ValueError:
            return
        for k, v in pairs:
            if k.strip().lower() in _SECRET_KEY_NAMES:
                self.key_name_secret = True
            det = self._detect(v)
            self._note(det)
            if det.has_secret:
                self.kinds.add(EntityKind.SECRET)

    def _scan_base64(self, text: str, is_image_data: bool = False) -> None:
        """Decode base64 blobs (within caps) and scan; PII inside -> base64_pii.

        `is_image_data` marks an image block's `data` payload, already governed by
        the image policy (images.py). For those we still scan any decoded text for
        PII, but do NOT fail-closed-block on binary bytes (that is the image
        policy's call, not ours) — otherwise an opted-in allow_log image blocks.
        """
        for m in _B64_RE.finditer(text):
            blob = m.group(0)
            if len(blob) > self.config.max_expanded_bytes:
                self.base64_pii = True  # oversized encoded blob -> fail closed
                return
            try:
                decoded = base64.b64decode(blob, validate=True)
            except (binascii.Error, ValueError):
                continue
            try:
                decoded_text = decoded.decode("utf-8")
            except UnicodeDecodeError:
                # Non-UTF-8 bytes: could be compressed (try gzip/zlib, MEDIUM #7)
                # or genuinely binary. We must NOT silently skip (CRITICAL #3) —
                # an unscannable blob is fail-closed to a block.
                inflated = _try_decompress(decoded, self.config)
                if inflated is not None:
                    det = self._detect(inflated)
                    if det.spans:
                        self.base64_pii = True
                        return
                    self._subscan(inflated)
                    continue
                # Binary / not-safely-decompressible. Fail-closed-block ONLY on real
                # evidence of concealed data (CHANGE 2): a known compression/image
                # magic (a stream/pixels we cannot scan), OR a decode large enough to
                # plausibly hide content. A SHORT magic-less decode (a 40-char hex git
                # SHA -> 30 bytes, an MD5/UUID/nonce) carries no scannable PII and must
                # NOT block (git log/show output is full of SHAs). Image `data`
                # payloads are owned by the image policy, never blocked here.
                if is_image_data:
                    continue
                if (
                    _has_binary_magic(decoded)
                    or len(decoded) > self.config.max_binary_decode_bytes
                ):
                    self.base64_binary = True
                    return
                continue
            det = self._detect(decoded_text)
            if det.spans:
                self.base64_pii = True
                return
            # recurse one level: base64 could wrap JSON/dotenv with key-name secrets
            self._subscan(decoded_text)


def _walk_and_mask(
    node: Any, agg: _Aggregator, key: str | None = None, top_level: bool = False
) -> Any:
    """Recursively rebuild `node`, masking string leaves.

    `key` is the dict key the current node sits under (used for key-name rules
    on non-string values, e.g. `"password": 12345`). `top_level` is True only for
    the request body's outermost object, where the STATIC `system`/`tools`
    branches are skipped (by position) unless config re-enables them.
    """
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            # Skip the top-level `system` / `tools` branches (position-only): they
            # are static scaffolding, not PII ingress, and scanning them nukes real
            # traffic on false positives. Pass them through VERBATIM. A nested field
            # named `system`/`tools` deeper in the tree is NOT skipped (top_level is
            # False there) — so tool/MCP data cannot hide PII behind those names.
            if top_level and isinstance(k, str) and k in _TOP_LEVEL_SCAN_FLAG:
                if not getattr(agg.config, _TOP_LEVEL_SCAN_FLAG[k], False):
                    out[k] = v
                    continue
            # Top-level numeric API params (max_tokens/temperature/…) are protocol
            # scalars, never PII. Pass a numeric value through verbatim so a
            # low-precision numeric recognizer can't stringify it and 400 the API.
            # Position-scoped: a same-named key inside message/tool DATA is NOT here
            # (top_level is False) and is still scanned.
            if (
                top_level
                and isinstance(k, str)
                and k in _TOP_LEVEL_NUMERIC_PARAMS
                and isinstance(v, (int, float))
                and not isinstance(v, bool)
            ):
                out[k] = v
                continue
            if isinstance(k, str) and k.strip().lower() in _SECRET_KEY_NAMES:
                agg.key_name_secret = True
            out[k] = _walk_and_mask(v, agg, key=k if isinstance(k, str) else None)
        return out
    if isinstance(node, list):
        return [_walk_and_mask(v, agg, key=key) for v in node]
    if isinstance(node, str):
        # A value under role/type/media_type passes through unscanned ONLY when it
        # is EXACTLY a known protocol enum (CRITICAL D — no longer a blanket
        # skip-by-key that leaked PII under nested fields named `type`). EVERYTHING
        # else — id/model/name/content/text/input, a NON-enum value under a
        # protocol key, and any unknown key — is scanned (fail-safe default). NER
        # false positives on opaque tokens are suppressed by `_strip_protocol_noise`.
        if _is_protocol_enum_value(key, node):
            return node
        return agg.mask_string(node, source=key)
    # Non-string scalars: bool is never PII (a JSON boolean) -> pass through.
    # int/float are stringified + scanned (CRITICAL #2) so numeric tax ids /
    # cards / phones can't slip through as JSON numbers. Protocol-enum keys are
    # skipped for parity with strings.
    if isinstance(node, bool):
        return node
    if isinstance(node, (int, float)):
        # Numeric values are never protocol enums (which are strings) -> always
        # scanned (CRITICAL D: no blanket skip-by-key for numeric role/type either).
        return agg.mask_scalar(node, source=key)
    return node


def redact_json(
    body: bytes,
    engine: Engine,
    masker: StatelessMasker,
    session_key: bytes,
    config: Config,
) -> ProxyDecision:
    """Walk, mask/collect, apply policy, and return a ProxyDecision.

    There is NO per-node approval path: a detected block-class span or secret
    ALWAYS forces a block. The guard keeps no approvable trust state on disk, so a
    same-user model cannot forge a self-approval — a block is terminal by
    construction. `session_key` is used only as the masker's HMAC key.

    Fail-closed: any parse error / unexpected shape / exception -> block.
    """
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return ProxyDecision(
            action="block",
            masked_body=None,
            reason="blocked: request body is not valid JSON (fail-closed)",
            counts={},
        )

    if not isinstance(parsed, (dict, list)):
        return ProxyDecision(
            action="block",
            masked_body=None,
            reason="blocked: unexpected top-level JSON shape (fail-closed)",
            counts={},
        )

    try:
        agg = _Aggregator(engine, masker, session_key, config)
        masked = _walk_and_mask(parsed, agg, top_level=True)
        decision = decide(agg.signals(), config)

        if decision.action != "forward":
            return ProxyDecision(
                action="block",
                masked_body=None,
                reason=decision.reason or "blocked: policy denied (fail-closed)",
                counts=dict(agg.counts),
            )

        masked_bytes = json.dumps(masked, ensure_ascii=False).encode("utf-8")
        return ProxyDecision(
            action="forward",
            masked_body=masked_bytes,
            reason=None,
            counts=dict(agg.counts),
        )
    except Exception:
        # Any masker/walk error -> fail closed. No detail (could carry a value).
        return ProxyDecision(
            action="block",
            masked_body=None,
            reason="blocked: masker error (fail-closed)",
            counts={},
        )
