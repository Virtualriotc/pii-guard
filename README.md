# PII Guard for Claude Code

**A local, fail-closed masking proxy for the Claude Code CLI: it detects PII and secrets in every outbound request and *masks* or *blocks* them before the call reaches Anthropic — fully offline, no cloud, no telemetry.**

You keep using Claude Code exactly as before. The guard sits at `ANTHROPIC_BASE_URL` on `127.0.0.1`, so the monitored API only ever sees masked bytes: a customer name goes out as `PERSON_a1b2c3`, an IBAN as `IBAN_x7y8z9`, and un-maskable material (API keys, bulk customer exports, un-scanned images) is hard-blocked and never sent.

> **Honest framing (read this first).** This is **high-assurance masking that dramatically reduces *accidental* and *indirect* PII leakage** — it is **not** a 100% guarantee and **not** a compliance certification. Structured IDs, secrets, and bulk sources are near-100% (checksums / prefixes / size). Names and other open-class PII depend on a local NER model with a real recall ceiling: an unusual name mid-sentence that the model doesn't emit can slip through. See [Threat model & limitations](#threat-model--limitations).

---

## Why

Some organizations run Claude Code but their Claude Enterprise tenancy **isn't approved for PII** — often because it **lacks EU data residency** or hasn't cleared a data-protection review. Policy then says: don't put names, contact details, IDs, or contract/financial data into Claude.

The problem is that **PII rarely enters through the prompt you type**. It enters *indirectly*, through paths you don't track:

- `Read`ing a file that happens to contain a customer's name or address
- `Bash`/`grep`/`cat` output (a `.csv`, an `.env`, an Excel-via-`bash` dump)
- **MCP tool results** — a database query, a ticketing/CRM lookup, a wiki page

Every one of those becomes a `tool_result` that Claude Code sends to the API, and **re-sends every turn**. PII Guard puts a chokepoint in front of that call.

## How it works

Claude Code assembles the full request (system prompt, the entire message history, every prior tool result, images) and POSTs it to `$ANTHROPIC_BASE_URL`. Point that at the guard and it becomes a mandatory checkpoint:

```
                 ANTHROPIC_BASE_URL=http://127.0.0.1:8787
                                  │
  ┌────────────┐   full request   ▼   ┌──────────────────────────────┐   masked request   ┌───────────────────┐
  │ Claude Code │ ───────────────────▶ │        PII Guard proxy        │ ─────────────────▶ │  api.anthropic.com │
  │    (CLI)    │   (system, all       │      (loopback, offline)      │   (masked bytes    │   (monitored)      │
  └────────────┘    messages, every    │                              │    only, or the    └───────────────────┘
        ▲            tool_result, imgs) │  1. scan messages+metadata    │    call is blocked)
        │                              │  2. detect PII / secrets       │
        │   passthrough response        │  3. MASK open-class + IDs      │
        └───────────────────────────────┤     BLOCK the un-maskable      │
                                        └──────────────┬───────────────┘
                                                       │ local, in-process
                                          ┌────────────▼─────────────┐
                                          │  detection engine + masker │
                                          │  Presidio + GLiNER (DE NER)│
                                          │  + secrets layer  (no net) │
                                          └───────────────────────────┘
```

- **Masked** → forwarded to Anthropic with deterministic placeholders (`PERSON_…`, `IBAN_…`). The same value maps to the same placeholder within a session (so the model can still reason about "the customer"), and it's restart-stable (a pure `HMAC(session_key, value)`, no stored map).
- **Blocked** → the request never leaves your machine, and the block is **final**. Claude Code shows the model a value-free error naming the *types* and *counts* (never the raw value) and the remedy: remove/adjust the flagged input, or change `PII_GUARD_MODE`. There is deliberately **no approve/allow mechanism** (see below).
- The streaming **response is pure passthrough** — placeholders are never un-masked, so nothing round-trips a raw value back.

By default the guard scans everything under `messages` (the conversation + every tool result — the real leak vector) and `metadata`. It skips the static, user-authored `system` prompt and `tools` schema by default (scanning them false-blocked ~100% of real traffic); both are re-enableable in config.

## Install

Python **3.11+**. The detection engine downloads one ~1.1 GB NER model on first run, then runs fully offline.

```sh
git clone <your-fork-url> pii-guard && cd pii-guard

# create a virtualenv and install with the detection engine
python3.11 -m venv .venv
.venv/bin/pip install -e '.[engine]'
#   (uv users:  uv venv --python 3.11 .venv && uv pip install -e '.[engine]')
```

The base package needs only `aiohttp`; the `[engine]` extra pulls Presidio, GLiNER, and torch/transformers for detection.

## Quickstart

**1. Run the one-time setup.** This downloads + verifies the model, writes a default config, prints the exact shell exports, and proves the masker works end-to-end with a synthetic-IBAN canary:

```sh
.venv/bin/pii-guard init
```

```
[1/4] model
  MODEL: OK — urchade/gliner_multi_pii-v1 loaded and inferred.
[2/4] config
  CONFIG: wrote defaults to ~/.config/pii-guard/config.toml.
[3/4] verify (canary + side-channel preflight)
  Canary masking check: PASSED.
[4/4] shell setup
    export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
    export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
    export CLAUDE_CODE_ENABLE_TELEMETRY=0
RESULT: PASS — model ready, canary masked, side channels lockable.
```

**2. Add the printed exports** to your shell profile (`~/.zshrc` / `~/.bashrc`) and open a new terminal. `ANTHROPIC_BASE_URL` points Claude Code at the guard; the other two shut off side channels (telemetry, feedback uploads) that would otherwise reach Anthropic *around* the proxy.

**3. Start the proxy** in its own terminal (keep it running):

```sh
.venv/bin/python -m pii_guard
```

**4. Use Claude Code normally.** `claude -p "…"` and interactive sessions now route through the guard. A benign prompt returns a normal reply; a customer name is sent as `PERSON_…`; an IBAN/email as `IBAN_…`/`EMAIL_…`.

## Policy: mask vs. block

| Category | Examples | Standard (default) | Strict |
|---|---|---|---|
| **Structured IDs** (checksum/pattern) | IBAN, email, phone, credit card, DE tax/VAT ID, DE ID card, BIC, PLZ | **mask** | **mask** |
| **Open-class PII** (NER) | person, location, organization, address | **mask** | **block** |
| **Secrets** | API keys (AKIA/`ghp_`/`sk-`…), PEM private keys, `password=`/`api_key=` values | **block** | **block** |
| **Bulk / high-risk** | CSV/TSV, Excel dumps, JSON arrays of records, large blobs with any PII | **block** | **block** |
| **Un-scannable** | images/PDFs (OCR off), undecodable binary/encoded blobs | **block** | **block** |

Two presets, selectable per-session with `PII_GUARD_MODE=standard|strict`:

- **`standard`** (default) — mask open-class PII, hard-block only the un-maskable. A detected name is equally safe masked or blocked (the API sees a placeholder either way), so masking loses no API-exposure safety while keeping Claude Code usable. Hard-blocking every contextual proper noun blocked nearly every turn in real use.
- **`strict`** — additionally hard-blocks open-class PII. Use it when you'd rather refuse a request than forward a name the NER is only "somewhat sure" about. Higher assurance, much higher block rate.

Secrets and bulk/high-risk sources block in **both** presets. **Fail-closed everywhere:** any masker error, unexpected request shape, over-cap decompression, or uncertainty results in a **block**, never a raw forward.

## Threat model & limitations

**What this stops well (near-100%):**
- **Structured IDs** — validated by checksum (IBAN mod-97, credit-card Luhn, DE tax-ID ISO 7064) or strong pattern + context.
- **Secrets** — matched on known credential shapes (reserved prefixes, PEM headers, secret-named `key=value`), so a leaked key is blocked before it's sent.
- **Bulk customer data** — a CSV/Excel/JSON export with PII is *blocked*, not masked (the safe answer for a customer database dump).
- **Encoded/compressed evasion** — gzip/deflate/br is decompressed and scanned (with decompression-bomb caps); un-decodable binary and images with OCR off are blocked.

**What it does NOT guarantee — be honest with yourself and your reviewers:**
- **Open-class names have a real recall ceiling.** PERSON/LOCATION/ORG/ADDRESS come from a local NER model (GLiNER). A hyphenated or unusual name mid-sentence that the model doesn't emit **can pass through un-masked** in `standard` mode. `strict` mode reduces this by blocking instead of masking, at a large usability cost. This residual is inherent to statistical NER and is **not closeable by design**.
- **Local transcripts still hold raw PII on disk.** Claude Code writes session transcripts locally that contain the *original* (un-masked) content. That never reaches the API — the guard only governs the outbound network call — but it is out of scope here and matters for local disk hygiene.
- **Scope is the Claude Code CLI only.** Web / desktop / editor-extension surfaces don't use `ANTHROPIC_BASE_URL` and are not protected. `init` also shuts off telemetry and nonessential traffic, but a managed-settings policy that pins the base URL elsewhere would bypass the proxy — the preflight check flags that.
- **`standard` masks, it does not refuse.** It is not a license to deliberately paste customer data into Claude. Treat it as a strong backstop against *accidental/indirect* leakage, not a compliance control.

Bottom line: **high-assurance masking that dramatically reduces accidental and indirect PII exposure to the monitored API.** Represent it that way — not as a 100% guarantee.

## Fully local — no cloud, no telemetry

- All detection runs **in-process on your machine**. No PII (masked or raw) is sent to any third-party service. The only outbound connection is the (now-masked) call to `api.anthropic.com` that Claude Code was already making.
- The NER model is downloaded **once** by `pii-guard init`; after that the runtime sets `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` and never reaches the network for models.
- The proxy binds **loopback only** (`127.0.0.1`), forwards to a **fixed upstream allowlist** (`api.anthropic.com`), refuses to follow auth-carrying redirects, and **never logs request/response bodies or headers** (the audit log records entity *types + counts* only, never values).

**Latency:** roughly **~150–400 ms per turn once warm**. Claude Code re-sends the full history every turn, so a cross-turn detection cache keeps most of a growing conversation warm (mean well under a second even on long sessions). The first turn after startup is slower (model warm-up).

## Optional layers

These are off the critical path — a new user can ignore them.

- **Blocks are terminal (no approval loop).** A block is final. To get past a false positive, **remove or edit the flagged input**, or change the mode (`PII_GUARD_MODE` / config). There is no review page and no `allow`/`deny` command. Rationale: the guard runs as the *same OS user* as the model, so the model could forge any on-disk approval state (an allow file, a pending record, a nonce digest) to self-approve its own send. Rather than defend a boundary that a same-user process can always cross, the approvable trust state is deleted entirely — closing that whole bug class by construction. (The irreducible floor remains co-residency: a same-user process could read proxy memory via `ptrace`; there is simply no *easier* self-approval path than that.)
- **Precision tuning.** Confidence thresholds, entropy-based secret detection, scan scope (`scan_system`/`scan_tools`), and decompression caps are all in `config.toml`. Defaults are tuned to favor recall on names and to avoid false-blocking ordinary source code. See `config.example.toml`.
- **Image OCR.** Off by default (image requests are blocked). Enable local OCR masking with `pii-guard init --enable-image-ocr` if you accept the added latency; the raw pixels are never forwarded — the image is replaced with masked OCR text, or blocked if OCR confidence is low.

## Configuration

`pii-guard init` writes `~/.config/pii-guard/config.toml`. Every key, its default, and a one-line explanation are documented in [`config.example.toml`](config.example.toml). All keys have safe fail-closed defaults, so an empty or missing file is already usable.

## Architecture

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the chokepoint, the scan-scope decision, the detect→mask/block pipeline, the fail-closed invariants, and the module map.

## License

[MIT](LICENSE). All dependencies are permissive and MIT-compatible: **Presidio** (MIT), the **GLiNER** library (Apache-2.0), the NER model **`urchade/gliner_multi_pii-v1`** (Apache-2.0), **aiohttp** (Apache-2.0), **transformers** (Apache-2.0), and **torch** (BSD-3-Clause).
