"""FIX 2 — entropy must not hard-block a request on its own.

A hard-block SECRET requires a KNOWN CREDENTIAL SHAPE: a reserved prefix (AWS,
GitHub, OpenAI, Stripe, Slack, Google, JWT), a PEM private-key header, or a
`secret-named-key = value` assignment. Shannon entropy alone is a SECONDARY,
tunable signal — a git SHA, a UUID, and a base64 chunk are all high-entropy yet
are NOT credentials, and blocking a request over one blocked ~all real traffic in
dogfood (91 false SECRET hard-blocks on high-entropy discriminator strings).

Recall guard: every known credential shape in the fixtures STILL hard-blocks, so
this precision win never forwards a real credential that carries a known shape.

No secret value is printed.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import replace

import pytest

from pii_guard.config import Config
from pii_guard.contract import EntityKind
from pii_guard.masker import StatelessMasker
from pii_guard.walk import redact_json
from tests.fixtures import synthetic_de as fx

_KEY = b"\x22" * 32


@pytest.fixture(scope="module")
def engine():
    from pii_guard.engine import PresidioEngine

    return PresidioEngine()  # entropy_secret defaults off


@pytest.fixture(scope="module")
def engine_entropy_on():
    from pii_guard.engine import PresidioEngine

    return PresidioEngine(entropy_secret=True)


# --- high-entropy NON-credentials must NOT be SECRET by default --------------

_GIT_SHA = "e81188b3f2a4c9d017e5b6a8c4f2d1e9a7b3c5d2"  # 40-char git object id
_SHA256 = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
_UUID = str(uuid.UUID("2f81608a-2332-4808-9c1b-4cb75331861c"))
# a base64 chunk (random-looking) with no credential prefix/label
_B64_CHUNK = "aZ9kQ2mL7pR4vX8nB1cW6yD3hF5jG0sA2dQ7uEeXbY4tZ8pR"
_BARE_TOKEN = fx.SECRET_HIGH_ENTROPY  # prefix-less 38-char high-entropy token


@pytest.mark.parametrize(
    "blob,label",
    [
        (_GIT_SHA, "git sha"),
        (_SHA256, "sha256 digest"),
        (_UUID, "uuid"),
        (_B64_CHUNK, "base64 chunk"),
        (_BARE_TOKEN, "bare high-entropy token"),
    ],
)
def test_high_entropy_non_credential_not_secret(engine, blob, label):
    det = engine.detect(f"value: {blob}", language="de")
    assert not det.has_secret, f"{label!r} was hard-blocked as SECRET (entropy-only)"


# --- known credential shapes STILL hard-block (recall guard) -----------------

@pytest.mark.parametrize("case", fx.SECRET_CASES, ids=[c.name for c in fx.SECRET_CASES])
def test_known_shape_in_kv_still_secret(engine, case):
    """Every fixture secret in a `KEY=value` dotenv shape still hard-blocks:
    prefix cases via their prefix, the prefix-less high_entropy via the kv key."""
    det = engine.detect(fx.dotenv(case), language="de")
    assert det.has_secret, f"{case.name}: known shape in kv not detected = leak"


@pytest.mark.parametrize(
    "kv",
    [
        f"password={_BARE_TOKEN}",
        f"api_key={_BARE_TOKEN}",
        f"client_secret={_BARE_TOKEN}",
        f"token={_BARE_TOKEN}",
        f'"api_token": "{_BARE_TOKEN}"',
        f"aws_secret_access_key={_BARE_TOKEN}",
    ],
)
def test_secret_named_kv_is_secret(engine, kv):
    det = engine.detect(kv, language="de")
    assert det.has_secret, f"kv secret shape not detected: {kv[:12]!r}..."


@pytest.mark.parametrize(
    "kv",
    [
        # NON-secret key names carrying a high-entropy value must NOT hard-block:
        # these are the false-positive shapes that nuked traffic.
        f"page_token={_BARE_TOKEN}",
        f"public_key={_BARE_TOKEN}",
        f"request_id={_UUID}",
        f"commit={_GIT_SHA}",
    ],
)
def test_non_secret_key_high_entropy_not_secret(engine, kv):
    det = engine.detect(kv, language="de")
    assert not det.has_secret, f"non-secret key falsely hard-blocked: {kv[:12]!r}..."


# --- prose precision floor (regression from the entropy scanner) -------------

@pytest.mark.parametrize(
    "sentence",
    [
        "Bitte senden Sie mir die Unterlagen bis Freitag zu, vielen Dank.",
        "We deployed the new feature to staging and monitored the logs.",
        "configuration deployment infrastructure documentation environment",
    ],
)
def test_normal_prose_not_secret(engine, sentence):
    assert not engine.detect(sentence, language="de").has_secret


# --- tunable: entropy_secret=True restores the prefix-less backstop ----------

def test_entropy_backstop_when_enabled(engine_entropy_on):
    det = engine_entropy_on.detect(f"value: {_BARE_TOKEN}", language="de")
    assert det.has_secret, "entropy_secret=True should flag a bare high-entropy token"
    # and a git SHA becomes SECRET too (the accepted cost of the max-recall mode)
    assert engine_entropy_on.detect(f"v {_GIT_SHA}", language="de").has_secret


# --- end-to-end: a high-entropy id in messages FORWARDS; an AWS key BLOCKS -----

def _msg_body(text: str) -> bytes:
    body = {
        "messages": [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t", "content": text}]}
        ]
    }
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


def test_uuid_in_tool_result_forwards(engine):
    # strict mode: a request/trace UUID in tool output must not block the request
    # (entropy no longer hard-blocks). NB: a bare 40-char hex git SHA still trips
    # the walk's base64-decodes-to-binary fail-closed path — a SEPARATE mechanism,
    # out of FIX 2 scope; a UUID's hyphens keep it off that path.
    d = redact_json(
        _msg_body(f"request_id={_UUID} trace complete"),
        engine, StatelessMasker(), _KEY, replace(Config(), mode="strict"),
    )
    assert d.action == "forward", "a UUID in a tool_result hard-blocked the request"


def test_aws_key_in_tool_result_still_blocks(engine):
    d = redact_json(
        _msg_body(f"export AWS_ACCESS_KEY_ID={fx.SECRET_AWS}"),
        engine, StatelessMasker(), _KEY, replace(Config(), mode="strict"),
    )
    assert d.action == "block", "a real AWS credential was forwarded = leak"
    assert EntityKind.SECRET in set(d.counts)
