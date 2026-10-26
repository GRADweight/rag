"""HTTP-Transport für OpenAI-kompatible Dienste (stdlib ``urllib``).

Der Transport ist austauschbar (:class:`Transport`), damit Tests ohne Netzwerk
laufen. :func:`post_json_with_retries` wiederholt nur vorübergehende Fehler
(Verbindungsfehler, Zeitüberschreitung, HTTP 408/429/500/502/503/504) mit
exponentiellem Backoff und Jitter und beachtet ``Retry-After``.
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from typing import Protocol

from .errors import ConfigurationError, TransportError

RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
MAX_RESPONSE_BYTES = 64 * 1024 * 1024


class Transport(Protocol):
    """Sendet ein JSON-Objekt per POST und liefert die dekodierte JSON-Antwort."""

    def post_json(
        self,
        url: str,
        payload: Mapping[str, object],
        *,
        headers: Mapping[str, str],
        timeout: float,
    ) -> object: ...


def secret_from_env(name: str | None) -> str | None:
    """Liest ein Geheimnis aus der Umgebungsvariablen ``name`` (leer gilt als fehlend)."""
    if not name:
        return None
    return os.environ.get(name) or None


def validate_base_url(base_url: str) -> str:
    """Erlaubt nur ``http``/``https`` (``urllib`` würde sonst auch ``file:`` öffnen)."""
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigurationError(f"base_url muss eine http(s)-URL sein: {base_url!r}")
    return base_url.rstrip("/")


class UrllibTransport:
    """Standard-Transport auf Basis von ``urllib.request``."""

    def __init__(self, *, max_response_bytes: int = MAX_RESPONSE_BYTES) -> None:
        self.max_response_bytes = max_response_bytes

    def post_json(
        self,
        url: str,
        payload: Mapping[str, object],
        *,
        headers: Mapping[str, str],
        timeout: float,
    ) -> object:
        validate_base_url(url)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(  # noqa: S310 - Schema oben geprüft
            url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json", **headers},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                raw = response.read(self.max_response_bytes + 1)
        except urllib.error.HTTPError as exc:
            detail = exc.read(2048).decode("utf-8", "replace")
            raise TransportError(
                f"HTTP {exc.code} von {url}: {detail[:300]}",
                status=exc.code,
                retry_after=_parse_retry_after(exc.headers.get("Retry-After")),
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TransportError(f"Verbindung zu {url} fehlgeschlagen: {exc}") from exc
        if len(raw) > self.max_response_bytes:
            raise TransportError(f"Antwort von {url} ist grösser als {self.max_response_bytes} B")
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TransportError(f"Antwort von {url} ist kein gültiges JSON") from exc


def _parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def post_json_with_retries(
    transport: Transport,
    url: str,
    payload: Mapping[str, object],
    *,
    headers: Mapping[str, str],
    timeout: float,
    max_retries: int,
    backoff_base: float = 0.5,
    backoff_cap: float = 8.0,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> object:
    """Ruft ``transport.post_json`` auf und wiederholt vorübergehende Fehler."""
    if max_retries < 0:
        raise ConfigurationError("max_retries muss >= 0 sein")
    jitter = rng or random.Random()  # noqa: S311 - Jitter, keine Kryptografie
    attempt = 0
    while True:
        try:
            return transport.post_json(url, payload, headers=headers, timeout=timeout)
        except TransportError as exc:
            retryable = exc.status is None or exc.status in RETRYABLE_STATUS
            if not retryable or attempt >= max_retries:
                raise
            delay = min(backoff_cap, backoff_base * (2**attempt)) * (0.5 + jitter.random() / 2)
            if exc.retry_after is not None:
                delay = min(backoff_cap, max(delay, exc.retry_after))
            sleep(delay)
            attempt += 1
