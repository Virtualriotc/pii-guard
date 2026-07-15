# Architecture

PII Guard is a **fail-closed masking proxy** for the Claude Code CLI. It intercepts every outbound request, masks or blocks PII/secrets, and forwards only masked bytes to Anthropic. Everything runs locally and in-process.

## The proxy chokepoint

Claude Code POSTs the fully-assembled payload (system prompt, entire message history, every prior tool result, image blocks) to `$ANTHROPIC_BASE_URL` each turn. Setting that to the guard makes it a mandatory checkpoint:

```
Claude Code ──POST──▶ [PII Guard proxy @ 127.0.0.1] ──masked──▶ api.anthropic.com
                              │ (loopback, offline)
                        detect → mask / block
```

- **Loopback bind only** (`127.0.0.1`); **fixed upstream allowlist** (`api.anthropic.com`); no auth-carrying redirects; hop-by-hop headers stripped; **no request/response body or header logging**.
- **Method + path allowlist.** `POST /v1/messages` and `/v1/messages/count_tokens` are masked identically (both carry the full history). Any other POST-with-body, or an unknown GET carrying query params, is **blocked**.
- **Response is pure passthrough** — placeholders are never un-masked, so no raw value round-trips back.

## Scan scope

Scanning the *whole* payload false-blocked ~100% of real traffic (the huge static `system` block and `tools` schema are full of example names/orgs and high-entropy strings). So by **top-level position** the walk:

- **scans** everything under `messages` (the conversation + every `tool_result` — where file reads, Bash output, and MCP/DB results land) and `metadata`;
- **skips** the top-level `system` and `tools` branches (static, user/developer-authored, re-sent verbatim every turn).

The skip is **position-only**, never key-name-anywhere: a nested field named `system`/`tools` *inside* tool data is still scanned. `scan_system` / `scan_tools` (default off) re-enable each branch. Tradeoff: PII typed into `CLAUDE.md` or a system prompt isn't scanned by default; tool results — the real leak vector — always are.

## Detect → mask / block pipeline

For each scanned node (with sub-parsing for serialized content: JSON-in-string, dotenv, CSV, URL/query):

1. **Detect** (local engine): structured recognizers (regex + checksum), German NER (GLiNER), and a secrets layer produce typed spans.
2. **Policy** maps each span to an action for the active preset:
   - structured IDs → **mask**; open-class (PERSON/LOCATION/ORG/ADDRESS) → **mask** (`standard`) or **block** (`strict`);
   - SECRET, bulk/tabular, high-risk-size, images-with-OCR-off, undecodable binary → **block** (both presets).
3. **Mask** (deterministic, stateless): each non-secret span becomes `TYPE_<base32(HMAC(session_key, value))>` — same value → same label within a session, restart-stable, no stored map.
4. On a **block**: return a value-free, informative block body to Claude Code (types + counts + "not sent to the API" + the remedy). The block is **terminal** — there is no approve/allow path (see *Why blocks are terminal*).

## Fail-closed invariants

The guard forwards raw bytes **only** when it has fully scanned and safely masked the request. Anything else blocks:

- masker error, unexpected request shape, or transformer exception → block;
- missing session id → block;
- over-cap decompression (size / expansion-ratio / depth / CPU-timeout) or unsupported `Content-Encoding` → block;
- a magic-bearing or large un-decodable binary/base64 blob → block; images with OCR off → block;
- a **degraded** (incomplete) detection scan is never cached and never forwarded raw;
- a SECRET span is **never masked** — it forces a block.

## Why blocks are terminal (no approval loop)

There is deliberately **no approve/allow/review mechanism** and **no on-disk approval, pending, or nonce state**. The guard runs as the *same OS user* as the model, so the model could write any file the proxy could — forging an allow entry, a pending record, or a nonce digest to self-approve its own PII send. Any on-disk trust state is therefore forgeable by construction. The resolution is to keep none: a detected block-class span or secret always blocks, and the only way past a false positive is to remove/adjust the flagged input or change the mode (`PII_GUARD_MODE` / config). This closes the whole self-approval bug class by construction. The irreducible floor is co-residency itself — a same-user process could read proxy memory via `ptrace` — but there is no *easier* self-approval path than that.

## Module map

Grouped by role:

**Transport** — the network boundary and shared contracts.
`proxy.py` (loopback proxy, allowlist, forward/block), `endpoints.py` (route classification), `bodyio.py` (safe body read + decompression caps), `contract.py` (shared types: `EntityKind`, `Span`, `Detection`, `MaskResult`, `ProxyDecision`, `Engine`/`Masker` protocols), `config.py` (schema + loader), `main.py` / `__main__.py` (runnable entrypoint that wires the engine + pipeline into the proxy).

**Detection** — local, offline PII/secret detection.
`engine/presidio_engine.py` (pattern recognizers + GLiNER NER, warm at boot), `engine/de_recognizers.py` (German recognizers), `engine/secrets.py` (credential-shape secret detection), `engine/gazetteer.py` (name/location lexicon), `engine/structural_filter.py` (false-positive reduction), `engine/cache.py` (`CachedEngine` LRU over `detect()` for latency), `context_penalty.py` + `thresholds.py` (confidence tuning), `session.py` (per-session HMAC key derivation).

**Policy & masking** — decide and rewrite.
`walk.py` (recursive structure walk + sub-parsers, the core `redact_json`), `policy.py` (mask-vs-block per preset), `masker.py` (deterministic stateless pseudonym masker), `pipeline.py` (composes detect→mask/block into the proxy transformer), `images.py` (image/OCR policy), `install.py` (registers the transformer with the proxy).

**Block reporting & audit** — value-free feedback (no approval path).
`blockmsg.py` (value-free, informative model-readable block body: types + counts + "not sent" + remedy), `audit.py` (append-only local log: types + counts + latency, never values), `cli.py` (`pii-guard init` / `status`). There is no allowlist/pending/nonce/review module — blocks are terminal by construction (see *Why blocks are terminal*).

**Setup** — first-run onboarding and the side-channel gate.
`onboarding.py` (env writes, synthetic-IBAN canary, image question, "protected" gate), `preflight.py` (refuses "protected" unless telemetry/nonessential traffic are off, base URL points at the proxy, and no managed-settings override exists). `cli.py init` drives setup: download the model once, write config, print the shell exports, then run the canary + preflight.
