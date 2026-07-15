"""Per-session key derivation for stateless pseudonym labels.

`session_key = HMAC(local_master_secret, session_id)`. The master secret is a
random 32-byte value auto-created once in a root-only (0600) local file; the
per-session key is a pure function of that secret plus the Claude Code
`x-claude-code-session-id`. Because the label in `masker.py` is itself a pure
function of (value, session_key), pseudonyms are fully stateless and
restart-proof: no value->label map is ever stored.

Security notes:
  - The master secret never leaves the process except as the on-disk file, which
    is created with 0600 and an exclusive open (no clobber of an existing one).
  - Session ids and derived keys are never logged.
"""

from __future__ import annotations

import hmac
import os
from hashlib import sha256
from pathlib import Path

DEFAULT_SECRET_PATH = Path.home() / ".config" / "pii-guard" / ".master_secret"

_SECRET_BYTES = 32


def _load_or_create_master_secret(path: Path) -> bytes:
    """Return the master secret, creating a fresh 0600 file on first use.

    Fail-closed: if the file exists but is unreadable or empty, we raise rather
    than silently minting a new secret (which would break label stability).
    """
    if path.exists():
        data = path.read_bytes()
        if not data:
            raise ValueError("master secret file is empty (refusing to proceed)")
        return data

    path.parent.mkdir(parents=True, exist_ok=True)
    secret = os.urandom(_SECRET_BYTES)
    # Exclusive create with 0600 so a concurrent creator can't be clobbered and
    # the secret is never briefly world-readable.
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        # A concurrent process won the race — read its secret instead.
        return path.read_bytes()
    try:
        os.write(fd, secret)
    finally:
        os.close(fd)
    # Enforce mode even if a restrictive umask or prior mask altered it.
    os.chmod(path, 0o600)
    return secret


def session_key_for(session_id: str, secret_path: str | os.PathLike[str] | None = None) -> bytes:
    """Derive the per-session key = HMAC(master_secret, session_id).

    Deterministic per id; different id -> different key. The master secret is
    auto-created (0600) if absent. `secret_path` is injectable for tests.
    """
    path = Path(secret_path) if secret_path is not None else DEFAULT_SECRET_PATH
    secret = _load_or_create_master_secret(path)
    return hmac.new(secret, session_id.encode("utf-8"), sha256).digest()
