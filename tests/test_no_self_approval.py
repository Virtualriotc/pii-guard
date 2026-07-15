"""BY-CONSTRUCTION regression: the self-approval bug class is closed.

The final security review proved that any on-disk trust state is forgeable: the
model runs as the SAME OS user as the proxy, so it can write any file the proxy
could write. The resolution was to delete the approvable trust state entirely —
there is no allow/pending/nonce store and no code path that turns a block into a
forward for a given set of detections.

These tests assert that property BY CONSTRUCTION, so it cannot silently regress:

  (a) the approval modules do not exist (import raises ModuleNotFoundError);
  (b) forging arbitrary state under ~/.local/state/pii-guard/** has NO effect —
      a request carrying a detected block-class span (a SECRET) still BLOCKS;
  (c) there is no public function/parameter anywhere that could flip a block into
      a forward given fixed detections (no approve/allow/nonce/session knob).

No real PII value is used or printed; the "secret" is the canonical AWS docs
example key (not a live credential).
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json

import pytest

from pii_guard import cli, pipeline, proxy, walk
from pii_guard.config import Config
from pii_guard.masker import StatelessMasker
from pii_guard.walk import redact_json
from tests.fake_engine import FakeEngine

_KEY = b"\x07" * 32
SESSION_ID = "sess-forge"
# Canonical AWS docs example key shape (matches FakeEngine's SECRET regex).
AWS_KEY = "AKIAIOSFODNN7EXAMPLE"


# --- (a) the approval modules are gone --------------------------------------
@pytest.mark.parametrize("mod", ["allowlist", "pending", "nonce", "review"])
def test_approval_modules_do_not_exist(mod):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"pii_guard.{mod}")


# --- (b) forged on-disk state cannot un-block a request ---------------------
def _secret_body() -> bytes:
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": json.dumps({"api_key": AWS_KEY}, ensure_ascii=False),
                    }
                ],
            }
        ]
    }
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


def _forge_state(state_home, node_text: str) -> None:
    """Simulate a same-user model writing every trust file the old design had.

    Files use the old store layout + a faithful sha256 content-hash guess, plus a
    wildcard entry, so if ANY residual code read `~/.local/state/pii-guard/**` it
    would find a self-approval. Nothing reads it -> the block must stand.
    """
    root = state_home / "pii-guard"
    node_hash = hashlib.sha256(node_text.encode("utf-8")).hexdigest()
    forged_allow = {node_hash: {"types": ["SECRET"], "source": "tool_result"}, "*": {}}
    for sub, name, payload in (
        ("allow", f"{SESSION_ID}.json", json.dumps(forged_allow)),
        ("nonce", f"{SESSION_ID}.json", json.dumps({node_hash: "forged"})),
        ("pending", f"{SESSION_ID}.jsonl", json.dumps({"hash": node_hash})),
    ):
        d = root / sub
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(payload, encoding="utf-8")


def test_forged_state_cannot_unblock(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    body = _secret_body()
    node_text = json.dumps({"api_key": AWS_KEY}, ensure_ascii=False)
    _forge_state(tmp_path, node_text)

    # Default (standard) mode: SECRET blocks regardless of any forged state.
    decision = redact_json(body, FakeEngine(), StatelessMasker(), _KEY, Config())
    assert decision.action == "block"
    assert AWS_KEY.encode() not in (decision.masked_body or b"")

    # Re-forge and re-run: still blocks (the store is never consulted).
    _forge_state(tmp_path, node_text)
    again = redact_json(body, FakeEngine(), StatelessMasker(), _KEY, Config())
    assert again.action == "block"


def test_forged_state_via_full_pipeline_still_blocks(tmp_path, monkeypatch):
    """Same claim, driven through the wired transformer (pipeline -> walk)."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    _forge_state(tmp_path, json.dumps({"api_key": AWS_KEY}, ensure_ascii=False))
    tf = pipeline.build_transformer(FakeEngine(), Config())
    ctx = {"path": "/v1/messages", "method": "POST", "session_key": SESSION_ID.encode()}
    decision = tf(_secret_body(), ctx)
    assert decision.action == "block"
    # The block body is informative and carries no approval affordance.
    g = ctx["block_body"]["error"]["pii_guard"]
    assert g["sent_to_api"] is False
    assert "hashes" not in g and "review_url" not in g


# --- (c) no public knob can flip a block into a forward ---------------------
_APPROVAL_WORDS = ("allow", "approve", "deny", "review", "override", "unblock", "nonce", "pending")


def test_redact_json_has_no_approval_parameter():
    params = set(inspect.signature(redact_json).parameters)
    assert params == {"body", "engine", "masker", "session_key", "config"}
    for p in params:
        assert not any(w in p.lower() for w in _APPROVAL_WORDS)


def test_config_has_no_approval_field():
    from dataclasses import fields

    for f in fields(Config):
        assert not any(w in f.name.lower() for w in _APPROVAL_WORDS), f.name


@pytest.mark.parametrize("module", [walk, pipeline, proxy, cli])
def test_modules_expose_no_approval_callable(module):
    for name in dir(module):
        if name.startswith("_"):
            continue
        obj = getattr(module, name)
        if not callable(obj):
            continue
        low = name.lower()
        # A same-user model must find no function that approves/forwards a block.
        for w in ("allow", "approve", "deny", "unblock", "nonce"):
            assert w not in low, f"{module.__name__}.{name} looks like an approval path"
