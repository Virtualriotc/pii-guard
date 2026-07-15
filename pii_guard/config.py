"""Configuration schema + loader.

Single dataclass mirroring the TOML at `~/.config/pii-guard/config.toml`.
All fields have safe defaults so the proxy runs fail-closed out of the box.
TOML is read with the stdlib `tomllib` (Python 3.11+); unknown keys are ignored,
missing keys fall back to defaults.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "pii-guard" / "config.toml"

# Canonical documented defaults. `pii-guard init` writes this verbatim when no
# config exists; `config.example.toml` in the repo root is a copy of it. Every
# key equals its dataclass default below — safe, fail-closed out of the box.
DEFAULT_CONFIG_TOML = """\
# PII Guard config — ~/.config/pii-guard/config.toml
# Every value here equals the built-in default; delete any line to fall back to
# it. Missing keys use defaults; unknown keys are ignored. The proxy is
# fail-closed out of the box, so an empty/absent file is already safe.

# --- server / upstream ---
port = 8787                              # loopback port Claude Code points at (ANTHROPIC_BASE_URL)
upstream = "https://api.anthropic.com"   # the only allowed upstream (fixed allowlist)

# --- posture ---
# "standard" (default): MASK open-class PII (PERSON/LOCATION/ORG/ADDRESS) + all
#   structured IDs; HARD-BLOCK only the un-maskable (secrets, bulk/tabular PII,
#   images with OCR off, undecodable binary). Env PII_GUARD_MODE overrides per run.
# "strict": additionally HARD-BLOCK open-class PII (never forward a name the NER
#   is only "somewhat sure" about) — safer, but blocks far more real traffic.
mode = "standard"

# --- language ---
language = "de"                          # detection language for the NER model

# --- images / OCR (onboarding sets these) ---
mask_images = false                      # true = OCR images locally and mask; false = block image requests
images_when_off = "block"                # when mask_images is false: "block" | "allow_log" (allow_log leaks pixels — avoid)

# --- secrets ---
# A hard-block SECRET requires a KNOWN CREDENTIAL SHAPE (reserved prefix / PEM
# header / secret-named key=value). Shannon entropy alone must NOT hard-block: a
# git SHA / UUID / base64 chunk is high-entropy but not a credential.
entropy_secret = false                   # true = also hard-block prefix-less high-entropy tokens (more false blocks)

# --- scan scope (real PII-ingress positions only) ---
# The top-level `system` block and `tools` schema are static, user/developer-
# authored, and re-sent every turn; scanning them tripped false blocks on ~100%
# of real traffic. Tool RESULTS (the real leak vector) live under `messages`,
# which is ALWAYS scanned. PII typed into CLAUDE.md / system prompt is not
# scanned by default (static + user-controlled). Set true to scan those too.
scan_system = false
scan_tools = false

# --- decompression safety caps (DoS guards) ---
max_compressed_bytes = 5000000           # reject request bodies larger than this before decompressing
max_expanded_bytes = 50000000            # reject if decompression would exceed this many bytes
max_expansion_ratio = 50                 # reject if expanded/compressed ratio exceeds this (bomb guard)
max_decode_depth = 2                     # max nested decode/decompress levels before blocking
decompress_timeout_ms = 2000             # CPU-time budget for a single decompression

# --- base64 -> binary fail-closed threshold ---
# A magic-less base64/hex blob that decodes to non-UTF-8 bytes is blocked only
# when it is large enough to plausibly hide content. Short decodes (git SHAs,
# UUIDs, MD5s, base64 nonces) are forwarded, not blocked. Lower to tighten.
max_binary_decode_bytes = 64

# --- high-risk fail-closed ---
block_high_risk_sources = true           # block bulk/large sources carrying ANY PII (never mask a customer export)
high_risk_min_bytes = 50000              # content >= this many bytes with ANY PII -> block
bulk_min_records = 10                    # tabular / JSON-array with >= this many PII rows -> block
"""

# Two clean PRESETS:
#   standard (DEFAULT) — mask open-class (PERSON/LOCATION/ORG/ADDRESS) and all
#     structured PII; HARD-BLOCK only the un-maskable: SECRET, bulk/tabular PII,
#     images with OCR off, and un-decodable/binary encoded blobs. A masked name is
#     equally safe as a blocked one (the API sees a placeholder either way), so
#     masking loses no API-exposure safety and restores usability on real Claude
#     Code traffic (hard-blocking every contextual proper noun blocked ~every turn).
#   strict (OPT-IN) — the paranoid posture: additionally HARD-BLOCK open-class
#     (never forward a name the NER is only "somewhat sure" about).
# Secrets + bulk/high-risk/encoded sources block in BOTH presets.
# `PII_GUARD_MODE` (env) selects the preset per session. The individual
# thresholds/flags below stay as advanced overrides on top of the preset.
_VALID_MODES = frozenset({"strict", "standard"})

# Credentials always hard-block. Open-class (low-precision NER) hard-blocks ONLY
# in `strict`; in the default `standard` preset they are masked, not blocked.
_DEFAULT_BLOCK_KINDS = ("SECRET", "PERSON", "LOCATION", "ORG", "ADDRESS")


@dataclass(frozen=True)
class Config:
    # --- server / upstream ---
    port: int = 8787
    upstream: str = "https://api.anthropic.com"

    # --- images (onboarding sets these) ---
    mask_images: bool = False
    images_when_off: str = "block"  # "block" | "allow_log"

    # --- language ---
    language: str = "de"

    # --- secrets ---
    # A hard-block SECRET requires a KNOWN CREDENTIAL SHAPE (reserved prefix /
    # PEM header / `key=value` for a secret-named key). Shannon-entropy alone must
    # NOT create a hard-block SECRET: a git SHA, a UUID, or a base64 chunk is
    # high-entropy but not a credential, and blocking a request over one nuked real
    # traffic in dogfood. Entropy stays available as a secondary, tunable signal —
    # set True to let a prefix-less high-entropy token hard-block (max recall, at
    # the cost of false blocks over hashes/ids). Default off.
    entropy_secret: bool = False

    # --- scan scope (real PII-ingress positions only) ---
    # Claude Code POSTs a single payload per turn: a ~150KB `system` block (system
    # prompt + auto-loaded CLAUDE.md/memory) and a `tools` schema array (tool
    # definitions full of example names/orgs + high-entropy discriminator strings),
    # plus `messages` (the actual conversation + tool RESULTS) and `metadata`.
    # `system` and `tools` are STATIC, developer/user-authored, and re-sent verbatim
    # every turn; scanning them blocked ~100% of real traffic on false PERSON/ORG/
    # SECRET hits. Real PII ingress (file reads, Bash output, MCP/DB tool results)
    # lands in `messages` (tool_result blocks) and `metadata` — which we ALWAYS scan
    # deeply. So by default we SKIP the top-level `system` and `tools` branches only.
    # Tradeoff: PII a user types into CLAUDE.md / a system prompt is not scanned by
    # default (it is static + user-controlled). Set these True to scan those too.
    scan_system: bool = False
    scan_tools: bool = False

    # --- decompression safety caps ---
    max_compressed_bytes: int = 5_000_000
    max_expanded_bytes: int = 50_000_000
    max_expansion_ratio: int = 50
    max_decode_depth: int = 2
    decompress_timeout_ms: int = 2000

    # --- base64 -> binary fail-closed threshold ---
    # A base64/hex candidate that decodes to non-UTF-8 bytes and is not safely
    # decompressible is hard-blocked ONLY when there is real evidence of concealed
    # data: a known compression/image magic, OR a decoded length above this many
    # bytes (enough to plausibly hide content). A SHORT magic-less decode — a
    # 40-char hex git SHA (~30 bytes), an MD5 (24), an unhyphenated UUID (24), a
    # base64 nonce — is not a concealment vector and is forwarded, not blocked
    # (git log/show output is full of SHAs and was false-blocking every turn).
    # Residual, flagged for re-audit: a deliberately raw-deflated (headerless, no
    # magic) PII string under this size would slip — an adversarial, non-accidental
    # case outside the guard's accidental/indirect-leak frame. Lower to tighten.
    max_binary_decode_bytes: int = 64

    # --- high-risk fail-closed ---
    block_high_risk_sources: bool = True
    high_risk_min_bytes: int = 50_000  # content >= this w/ ANY PII -> block (strict)
    bulk_min_records: int = 10  # tabular / JSON-array w/ >= this many PII rows -> block

    # --- posture (STANDARD default; per-session env override PII_GUARD_MODE) ---
    mode: str = "standard"  # "standard" | "strict"
    # `block_kinds` are the kinds that hard-block in `strict`; the default
    # `standard` preset masks the open-class ones (only SECRET stays a hard block).
    block_kinds: tuple[str, ...] = field(default_factory=lambda: _DEFAULT_BLOCK_KINDS)

    def resolved_mode(self) -> str:
        """Effective preset, honoring the per-session `PII_GUARD_MODE` env override.

        An unset or unrecognized env value leaves `self.mode` (which itself defaults
        to `standard`). `standard` is safe on API exposure — open-class PII is masked
        to a placeholder, so no raw name reaches the API; `strict` only trades
        usability for extra certainty by blocking those masked-anyway names.
        """
        env = os.environ.get("PII_GUARD_MODE", "").strip().lower()
        if env in _VALID_MODES:
            return env
        return self.mode if self.mode in _VALID_MODES else "standard"

    @property
    def upstream_host(self) -> str:
        """Hostname of the upstream (for the loopback-only allowlist check)."""
        from urllib.parse import urlparse

        return urlparse(self.upstream).hostname or ""

    @property
    def bind_host(self) -> str:
        """Always loopback. Not configurable — a hard safety invariant."""
        return "127.0.0.1"


def validate_effective(cfg: Config) -> list[str]:
    """Return human-readable problems for settings that REDUCE protection below the
    safe default (empty list => safe). Each string names the setting, its risk, and
    the safe value. Additive settings (`scan_system`/`scan_tools` only ADD scanning;
    `entropy_secret` off is the safe default) are NOT problems — we only flag
    permissive settings that could forward RAW PII to the API.
    """
    problems: list[str] = []
    if not cfg.mask_images and cfg.images_when_off == "allow_log":
        problems.append(
            'images_when_off = "allow_log" with mask_images = false forwards RAW '
            "image pixels to the API un-scanned (a name/ID on a screenshot leaks). "
            'Fix: set images_when_off = "block" (or enable mask_images = true).'
        )
    if not cfg.block_high_risk_sources:
        problems.append(
            "block_high_risk_sources = false forwards bulk / large PII-bearing "
            "sources (e.g. a customer export) instead of blocking them. "
            "Fix: set block_high_risk_sources = true."
        )
    _binary_default = Config.__dataclass_fields__["max_binary_decode_bytes"].default
    if cfg.max_binary_decode_bytes > _binary_default:
        problems.append(
            f"max_binary_decode_bytes = {cfg.max_binary_decode_bytes} is above the "
            f"default {_binary_default}: a larger undecodable-binary blob (compressed "
            "/ raw bytes we cannot scan for PII) would be FORWARDED instead of "
            f"blocked. Fix: set max_binary_decode_bytes <= {_binary_default}."
        )
    return problems


def _coerce(field_type: type, value: object) -> object:
    """Coerce a TOML-parsed value to the dataclass field type (best effort)."""
    if field_type is bool:
        return bool(value)
    if field_type is int:
        return int(value)  # type: ignore[arg-type]
    if field_type is str:
        return str(value)
    return value


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Load config from TOML, falling back to defaults.

    Missing file -> all defaults. Unknown keys -> ignored. Missing keys -> default.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        return Config()

    with cfg_path.open("rb") as f:
        data = tomllib.load(f)

    known = {f.name: f.type for f in fields(Config)}
    # Fields that are tuple[str, ...] in the schema; TOML gives us a list.
    _tuple_fields = {"block_kinds"}
    kwargs: dict[str, object] = {}
    for key, value in data.items():
        if key not in known:
            continue
        if key in _tuple_fields:
            kwargs[key] = tuple(str(v) for v in value)  # type: ignore[union-attr]
            continue
        # dataclass field .type is a string under `from __future__ annotations`;
        # resolve the few primitive types we actually use.
        ftype = {
            "int": int,
            "bool": bool,
            "str": str,
        }.get(known[key], str)
        kwargs[key] = _coerce(ftype, value)
    return Config(**kwargs)  # type: ignore[arg-type]
