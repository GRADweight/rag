from __future__ import annotations

import json

import pytest

from gradweight_rag import (
    AuthenticationError,
    Classification,
    ConfigurationError,
    Principal,
    StaticTokenVerifier,
)
from gradweight_rag.auth import bearer_token

TOKEN = "demo-token-0123456789"


def test_static_token_verifier() -> None:
    principal = Principal.create("a.keller", groups=["mitarbeitende"], clearance="intern")
    verifier = StaticTokenVerifier({TOKEN: principal})
    assert verifier.verify(f"Bearer {TOKEN}") == principal
    assert verifier.verify(f"bearer   {TOKEN}  ") == principal
    for header in (None, "", "Basic abc", "Bearer", f"Bearer {TOKEN}x", TOKEN):
        with pytest.raises(AuthenticationError):
            verifier.verify(header)


def test_tokens_are_not_stored_in_clear() -> None:
    verifier = StaticTokenVerifier({TOKEN: Principal.create("u")})
    assert TOKEN not in repr(vars(verifier))


def test_from_json() -> None:
    verifier = StaticTokenVerifier.from_json(
        json.dumps({TOKEN: {"user_id": "b.meier", "groups": ["hr"], "clearance": "vertraulich"}})
    )
    principal = verifier.verify(f"Bearer {TOKEN}")
    assert principal.clearance is Classification.CONFIDENTIAL
    assert (
        StaticTokenVerifier.from_json(json.dumps({TOKEN: {"user_id": "g"}}))
        .verify(f"Bearer {TOKEN}")
        .clearance
        is Classification.PUBLIC
    )
    for bad in ("x", "[]", json.dumps({TOKEN: {"groups": []}})):
        with pytest.raises(ConfigurationError):
            StaticTokenVerifier.from_json(bad)


def test_configuration_errors() -> None:
    with pytest.raises(ConfigurationError):
        StaticTokenVerifier({})
    with pytest.raises(ConfigurationError):
        StaticTokenVerifier({"kurz": Principal.create("u")})


def test_bearer_token() -> None:
    assert bearer_token("Bearer abc") == "abc"
