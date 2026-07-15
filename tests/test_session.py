"""W3 Step 1 — session key derivation.

`session_key_for(id)` derives a per-session key = HMAC(local_master_secret, id).
Properties under test:
  - deterministic per id (same id -> same key, across fresh calls);
  - different id -> different key;
  - master secret is auto-created in a root-only (0600) local file;
  - the key is HMAC(master_secret, id) (verifiable given the secret bytes).
"""

from __future__ import annotations

import hmac
import os
import stat
from hashlib import sha256

from pii_guard import session as sess


def _fresh_secret_path(tmp_path):
    return tmp_path / "sub" / ".master_secret"


def test_deterministic_per_id(tmp_path):
    p = _fresh_secret_path(tmp_path)
    k1 = sess.session_key_for("sid-abc", secret_path=p)
    k2 = sess.session_key_for("sid-abc", secret_path=p)
    assert k1 == k2
    assert isinstance(k1, bytes) and len(k1) == 32


def test_different_id_different_key(tmp_path):
    p = _fresh_secret_path(tmp_path)
    a = sess.session_key_for("sid-a", secret_path=p)
    b = sess.session_key_for("sid-b", secret_path=p)
    assert a != b


def test_master_secret_file_created_0600(tmp_path):
    p = _fresh_secret_path(tmp_path)
    assert not p.exists()
    sess.session_key_for("sid", secret_path=p)
    assert p.exists()
    mode = stat.S_IMODE(os.stat(p).st_mode)
    assert mode == 0o600, f"expected 0600, got {oct(mode)}"
    # secret is non-trivial random material
    assert len(p.read_bytes()) >= 32


def test_key_is_hmac_of_master_secret(tmp_path):
    p = _fresh_secret_path(tmp_path)
    key = sess.session_key_for("sid-xyz", secret_path=p)
    secret = p.read_bytes()
    expected = hmac.new(secret, b"sid-xyz", sha256).digest()
    assert key == expected


def test_secret_persists_across_calls(tmp_path):
    """A second call must reuse the existing secret file, not regenerate it."""
    p = _fresh_secret_path(tmp_path)
    sess.session_key_for("sid", secret_path=p)
    first = p.read_bytes()
    sess.session_key_for("other", secret_path=p)
    assert p.read_bytes() == first
