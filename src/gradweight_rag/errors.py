"""Fehlerhierarchie von gradweight_rag.

Alle Fehler der Bibliothek erben von :class:`RagError`, damit Anwendungen sie
gezielt abfangen können, ohne fremde Ausnahmen zu verschlucken.
"""

from __future__ import annotations


class RagError(Exception):
    """Basisklasse aller Fehler dieser Bibliothek."""


class ConfigurationError(RagError, ValueError):
    """Ungültige Konfiguration oder ungültige Parameter."""


class IngestError(RagError):
    """Ein Dokument kann nicht geladen oder keiner Zugriffsregel zugeordnet werden."""


class AccessViolationError(RagError):
    """Ein Treffer verletzt die Zugriffsregeln des anfragenden Principals.

    Dieser Fehler tritt nur auf, wenn eine nachgelagerte Kontrolle einen Treffer
    findet, den die Vorfilterung hätte entfernen müssen (zum Beispiel ein
    fehlerhafter Datenbank-Filter). Die Verarbeitung bricht dann ab, statt den
    Treffer weiterzugeben.
    """


class TransportError(RagError):
    """HTTP-Fehler beim Aufruf eines externen Dienstes."""

    def __init__(
        self, message: str, *, status: int | None = None, retry_after: float | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class EmbeddingError(RagError):
    """Der Embedding-Dienst ist nicht erreichbar oder liefert ungültige Daten."""


class LLMError(RagError):
    """Das Sprachmodell ist nicht erreichbar oder liefert eine ungültige Antwort."""


class IndexFormatError(RagError):
    """Eine Indexdatei ist beschädigt, veraltet oder passt nicht zum Embedder."""


class AuditError(RagError):
    """Ein Protokolleintrag konnte nicht geschrieben werden."""


class AuthenticationError(RagError):
    """Die Anfrage konnte keinem authentifizierten Principal zugeordnet werden."""
