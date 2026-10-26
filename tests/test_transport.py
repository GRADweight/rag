from __future__ import annotations

import random
from collections.abc import Mapping

import pytest

from gradweight_rag import ConfigurationError, TransportError
from gradweight_rag.transport import (
    UrllibTransport,
    post_json_with_retries,
    secret_from_env,
    validate_base_url,
)

from .http_util import Scripted, serve


class FakeTransport:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes
        self.calls = 0

    def post_json(
        self, url: str, payload: Mapping[str, object], *, headers: Mapping[str, str], timeout: float
    ) -> object:
        del url, payload, headers, timeout
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _retry(transport: FakeTransport, sleeps: list[float], max_retries: int = 3) -> object:
    return post_json_with_retries(
        transport,
        "http://127.0.0.1/x",
        {},
        headers={},
        timeout=1.0,
        max_retries=max_retries,
        sleep=sleeps.append,
        rng=random.Random(0),
    )


def test_retries_transient_errors_with_backoff() -> None:
    transport = FakeTransport([TransportError("x", status=503), TransportError("y"), {"ok": True}])
    sleeps: list[float] = []
    assert _retry(transport, sleeps) == {"ok": True}
    assert transport.calls == 3
    assert len(sleeps) == 2
    assert 0.25 <= sleeps[0] <= 0.5
    assert 0.5 <= sleeps[1] <= 1.0


def test_retry_after_is_respected_and_capped() -> None:
    sleeps: list[float] = []
    _retry(FakeTransport([TransportError("x", status=429, retry_after=3.0), {}]), sleeps)
    assert sleeps == [3.0]
    sleeps.clear()
    _retry(FakeTransport([TransportError("x", status=429, retry_after=99.0), {}]), sleeps)
    assert sleeps == [8.0]


def test_client_errors_are_not_retried() -> None:
    transport = FakeTransport([TransportError("bad", status=400), {}])
    with pytest.raises(TransportError):
        _retry(transport, [])
    assert transport.calls == 1


def test_gives_up_after_max_retries() -> None:
    transport = FakeTransport([TransportError("x", status=500)] * 3)
    with pytest.raises(TransportError):
        _retry(transport, [], max_retries=2)
    assert transport.calls == 3
    with pytest.raises(ConfigurationError):
        _retry(FakeTransport([]), [], max_retries=-1)


@pytest.mark.parametrize(
    "url", ["file:///etc/passwd", "ftp://host/x", "localhost:11434", "http://", ""]
)
def test_only_http_urls(url: str) -> None:
    with pytest.raises(ConfigurationError):
        validate_base_url(url)
    with pytest.raises(ConfigurationError):
        UrllibTransport().post_json(url, {}, headers={}, timeout=1)


def test_validate_strips_trailing_slash() -> None:
    assert validate_base_url("http://localhost:11434/v1/") == "http://localhost:11434/v1"


def test_secret_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GW_TEST_KEY", "geheim")
    monkeypatch.setenv("GW_EMPTY", "")
    assert secret_from_env("GW_TEST_KEY") == "geheim"
    assert secret_from_env("GW_EMPTY") is None
    assert secret_from_env(None) is None


def test_urllib_transport_against_local_server() -> None:
    responses = [
        Scripted(200, {"ok": 1}),
        Scripted(503, {"error": "busy"}, headers={"Retry-After": "2"}),
        Scripted(200, raw=b"kein json"),
        Scripted(200, raw=b"x" * 100),
        Scripted(429, {}, headers={"Retry-After": "bald"}),
    ]
    with serve(responses) as server:
        transport = UrllibTransport()
        url = f"{server.base_url}/test"
        assert transport.post_json(url, {"a": "ä"}, headers={"X-T": "1"}, timeout=5) == {"ok": 1}
        path, headers, payload = server.requests[0]
        assert path == "/v1/test" and payload == {"a": "ä"} and headers["X-T"] == "1"
        with pytest.raises(TransportError) as busy:
            transport.post_json(url, {}, headers={}, timeout=5)
        assert busy.value.status == 503 and busy.value.retry_after == 2.0
        with pytest.raises(TransportError, match="kein gültiges JSON"):
            transport.post_json(url, {}, headers={}, timeout=5)
        with pytest.raises(TransportError, match="grösser"):
            UrllibTransport(max_response_bytes=10).post_json(url, {}, headers={}, timeout=5)
        with pytest.raises(TransportError) as limited:
            transport.post_json(url, {}, headers={}, timeout=5)
        assert limited.value.retry_after is None


def test_urllib_transport_connection_error() -> None:
    with serve([]) as server:
        url = server.base_url
    with pytest.raises(TransportError, match="Verbindung") as exc:
        UrllibTransport().post_json(f"{url}/x", {}, headers={}, timeout=2)
    assert exc.value.status is None
