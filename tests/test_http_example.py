"""Tests für das FastAPI-Beispiel (examples/http_api.py)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from gradweight_rag import ABSTAIN_MESSAGE, Principal, StaticTokenVerifier

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "http_api.py"
STAFF_TOKEN = "staff-token-0123456789"
HR_TOKEN = "hr-token-0123456789abc"


def _load_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gw_http_example", EXAMPLE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["gw_http_example"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def client() -> TestClient:
    example = _load_example()
    verifier = StaticTokenVerifier(
        {
            STAFF_TOKEN: Principal.create("a.keller", groups=["mitarbeitende"], clearance="intern"),
            HR_TOKEN: Principal.create("b.meier", groups=["hr"], clearance="vertraulich"),
        }
    )
    return TestClient(example.create_app(example.demo_pipeline(), verifier))


def _ask(client: TestClient, body: object, token: str | None = STAFF_TOKEN) -> object:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.post("/ask", json=body, headers=headers)


def test_principal_is_not_a_request_parameter(client: TestClient) -> None:
    operation = client.app.openapi()["paths"]["/ask"]["post"]  # type: ignore[attr-defined]
    parameters = operation.get("parameters", [])
    assert [(p["in"], p["name"]) for p in parameters] == [("header", "authorization")]
    schema = client.app.openapi()["components"]["schemas"]["AskRequest"]  # type: ignore[attr-defined]
    assert set(schema["properties"]) == {"question"}


def test_requires_authentication(client: TestClient) -> None:
    for token in (None, "falsches-token-0123456789"):
        response = _ask(client, {"question": "Ferien"}, token)
        assert response.status_code == 401  # type: ignore[attr-defined]
        assert response.headers["WWW-Authenticate"] == "Bearer"  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "body",
    [
        {"question": "Lohnband C", "groups": ["hr"]},
        {"question": "Lohnband C", "clearance": "vertraulich"},
        {"question": "Lohnband C", "user_id": "b.meier"},
        {"question": ""},
        {},
    ],
)
def test_principal_cannot_come_from_the_request_body(client: TestClient, body: object) -> None:
    assert _ask(client, body).status_code == 422  # type: ignore[attr-defined]


def test_answers_depend_on_the_authenticated_principal(client: TestClient) -> None:
    staff = _ask(client, {"question": "Wie hoch ist das Lohnband C?"}).json()  # type: ignore[attr-defined]
    assert staff == {"answer": ABSTAIN_MESSAGE, "abstained": True, "label": "", "citations": []}
    hr = _ask(client, {"question": "Wie hoch ist das Lohnband C?"}, HR_TOKEN).json()  # type: ignore[attr-defined]
    assert not hr["abstained"] and "92'000" in hr["answer"]
    assert hr["citations"][0]["location"].startswith("hr/lohnbaender-2026.md")


def test_app_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    example = _load_example()
    monkeypatch.delenv("GW_RAG_DEMO_TOKENS", raising=False)
    assert example._app_from_environment() is None
    monkeypatch.setenv("GW_RAG_DEMO_TOKENS", json.dumps({STAFF_TOKEN: {"user_id": "a.keller"}}))
    assert example._app_from_environment() is not None
