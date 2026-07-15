"""Regression: top-level Anthropic API numeric params must round-trip as numbers.

Live dogfood hit `API Error: 400 max_tokens: Input should be a valid integer`:
`max_tokens=32000` (5 digits) matched the low-precision DE_PLZ recognizer, so the
numeric-scalar scan stringified it into a placeholder and Anthropic rejected the
body. Top-level sampling/limit params are protocol scalars, never PII — they are
skipped by POSITION (top level only), so a same-named key inside message/tool DATA
is still scanned (no key-name-anywhere bypass).
"""

import json

from pii_guard.config import Config
from pii_guard.masker import StatelessMasker
from pii_guard.session import session_key_for
from pii_guard.walk import redact_json
from tests.fake_engine import FakeEngine

KEY = session_key_for("proto-test")


def _run(body, engine=None):
    engine = engine or FakeEngine()
    d = redact_json(json.dumps(body).encode(), engine, StatelessMasker(), KEY, Config())
    out = json.loads(d.masked_body) if d.masked_body else None
    return d, out


def test_top_level_numeric_params_roundtrip_as_numbers():
    body = {
        "max_tokens": 32000,
        "temperature": 1,
        "top_p": 0.95,
        "top_k": 40,
        "seed": 12345,
        "n": 1,
        "messages": [{"role": "user", "content": "hi"}],
    }
    d, out = _run(body)
    assert d.action == "forward"
    assert out["max_tokens"] == 32000 and isinstance(out["max_tokens"], int)
    assert out["top_p"] == 0.95 and isinstance(out["top_p"], float)
    assert out["temperature"] == 1
    assert out["top_k"] == 40
    assert out["seed"] == 12345


def test_same_name_key_inside_message_data_is_still_scanned():
    """Position-scoped: a `seed`/`n`-named key in tool DATA is NOT exempt.

    The top-level exemption must not become a key-name-anywhere skip. A PII value
    under a same-named key deep in message/tool data must still be scanned.
    """
    body = {
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t",
                        # `seed` here is inside message DATA, not a top-level param.
                        "content": {"seed": "contact Bertram Hufnagel please"},
                    }
                ],
            }
        ],
    }
    d, out = _run(body)  # FakeEngine flags the known name "Bertram Hufnagel"
    # top-level max_tokens still a number …
    assert out["max_tokens"] == 1024 and isinstance(out["max_tokens"], int)
    # … but the nested `seed` string was scanned (name masked, raw absent).
    assert b"Bertram Hufnagel" not in (d.masked_body or b"")
