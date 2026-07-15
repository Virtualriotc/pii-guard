"""Test isolation: never write real state under ~/.config or ~/.local/state.

The integration tests exercise `install_masker` -> `session.session_key_for`,
which by default auto-creates `~/.config/pii-guard/.master_secret`. The pipeline
also writes the audit log under `~/.local/state/pii-guard/`. Redirect these to
per-run temp paths so tests are hermetic and leave no home-dir state. (There is
no pending/allow/nonce store anymore — blocks are terminal by construction.)
"""

from __future__ import annotations

import pytest

from pii_guard import audit as au
from pii_guard import session as sess


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("state")
    monkeypatch.setattr(sess, "DEFAULT_SECRET_PATH", root / ".master_secret")
    monkeypatch.setattr(au, "_DEFAULT_AUDIT_PATH", root / "audit.jsonl")
    yield
