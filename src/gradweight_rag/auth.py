"""Principal aus dem authentifizierten Kontext der Anwendung.

Die Bibliothek nimmt den :class:`~gradweight_rag.acl.Principal` nie aus
Anfrageparametern entgegen. Eine Anwendung prüft die Anmeldung (zum Beispiel
ein OIDC-Token ihres Identity Providers) und leitet daraus Benutzer-ID, Gruppen
und Freigabestufe ab. Diese Ableitung kapselt ein :class:`PrincipalVerifier`.

:class:`StaticTokenVerifier` ist nur für Demos und Tests gedacht: feste
Bearer-Tokens, die auf Principals abgebildet werden. Für den produktiven Einsatz
ist ein Verifier gegen den eigenen Identity Provider zu implementieren
(Signatur, Ablauf, Aussteller und Zielgruppe des Tokens prüfen).
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from typing import Protocol

from .acl import Principal
from .errors import AuthenticationError, ConfigurationError

MIN_TOKEN_LENGTH = 16


class PrincipalVerifier(Protocol):
    def verify(self, authorization: str | None) -> Principal:
        """Liefert den Principal zum ``Authorization``-Header oder wirft
        :class:`~gradweight_rag.errors.AuthenticationError`."""
        ...


def bearer_token(authorization: str | None) -> str:
    """Extrahiert das Token aus ``Authorization: Bearer <token>``."""
    if not authorization:
        raise AuthenticationError("Authorization-Header fehlt")
    scheme, _, token = authorization.strip().partition(" ")
    if scheme.casefold() != "bearer" or not token.strip():
        raise AuthenticationError("Erwartet 'Authorization: Bearer <token>'")
    return token.strip()


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


class StaticTokenVerifier:
    """Feste Tokens zu Principals (nur Demo/Test). Tokens werden nur gehasht gehalten."""

    def __init__(self, tokens: Mapping[str, Principal]) -> None:
        if not tokens:
            raise ConfigurationError("Mindestens ein Token erforderlich")
        for token in tokens:
            if len(token) < MIN_TOKEN_LENGTH:
                raise ConfigurationError(f"Tokens brauchen mindestens {MIN_TOKEN_LENGTH} Zeichen")
        self._entries = [(_digest(token), principal) for token, principal in tokens.items()]

    @classmethod
    def from_json(cls, data: str) -> StaticTokenVerifier:
        """Liest ``{"<token>": {"user_id": ..., "groups": [...], "clearance": ...}}``."""
        try:
            raw = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ConfigurationError("Token-Konfiguration ist kein gültiges JSON") from exc
        if not isinstance(raw, dict):
            raise ConfigurationError("Token-Konfiguration muss ein JSON-Objekt sein")
        tokens: dict[str, Principal] = {}
        for token, spec in raw.items():
            if not isinstance(spec, dict) or not isinstance(spec.get("user_id"), str):
                raise ConfigurationError("Jeder Eintrag braucht 'user_id'")
            tokens[token] = Principal.create(
                spec["user_id"],
                groups=spec.get("groups", []),
                clearance=spec.get("clearance", "öffentlich"),
            )
        return cls(tokens)

    def verify(self, authorization: str | None) -> Principal:
        presented = _digest(bearer_token(authorization))
        match: Principal | None = None
        for digest, principal in self._entries:  # alle Einträge prüfen (keine frühe Rückkehr)
            if hmac.compare_digest(digest, presented):
                match = principal
        if match is None:
            raise AuthenticationError("Unbekanntes Token")
        return match
