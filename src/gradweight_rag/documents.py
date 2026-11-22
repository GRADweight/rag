"""Datenmodelle für Dokumente und Abschnitte (Chunks)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from .acl import AccessPolicy
from .errors import ConfigurationError

MediaType = Literal["text/markdown", "text/plain"]
"""Struktur des Dokumenttexts: Markdown-Überschriften werden ausgewertet, Klartext nicht."""


@dataclass(frozen=True, slots=True)
class PageSpan:
    """Seitenbereich im Dokumenttext (Zeichen-Offsets, Ende exklusiv)."""

    page: int
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Document:
    """Ein geladenes Dokument mit Zugriffsregel.

    ``doc_id`` ist stabil und eindeutig (Loader verwenden den relativen Pfad).
    """

    doc_id: str
    text: str
    policy: AccessPolicy
    title: str = ""
    source: str = ""
    media_type: MediaType = "text/markdown"
    pages: tuple[PageSpan, ...] = ()
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.doc_id or self.doc_id != self.doc_id.strip():
            raise ConfigurationError(f"Ungültige doc_id: {self.doc_id!r}")
        if not isinstance(self.policy, AccessPolicy):
            raise ConfigurationError(f"Dokument {self.doc_id!r} ohne gültige Zugriffsregel")


@dataclass(frozen=True, slots=True)
class Chunk:
    """Ein Abschnitt eines Dokuments; trägt die Zugriffsregel des Dokuments."""

    chunk_id: str
    doc_id: str
    text: str
    policy: AccessPolicy
    title: str = ""
    source: str = ""
    heading_path: tuple[str, ...] = ()
    ordinal: int = 0
    start: int = 0
    end: int = 0
    page: int | None = None
    page_end: int | None = None

    @property
    def index_text(self) -> str:
        """Text für Suche und Embedding: Titel und Überschriftenpfad als Kontext."""
        header = " > ".join(part for part in (self.title, *self.heading_path) if part)
        return f"{header}\n{self.text}" if header else self.text

    @property
    def location(self) -> str:
        """Lesbare Fundstelle, z. B. ``hr/lohn.md › Bonus`` oder ``bericht.pdf, S. 3``."""
        location = self.source or self.doc_id
        if self.heading_path:
            location += " › " + " › ".join(self.heading_path)
        if self.page is not None:
            if self.page_end is None or self.page_end == self.page:
                location += f", S. {self.page}"
            else:
                location += f", S. {self.page}–{self.page_end}"
        return location

    def to_dict(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "policy": self.policy.to_dict(),
            "title": self.title,
            "source": self.source,
            "heading_path": list(self.heading_path),
            "ordinal": self.ordinal,
            "start": self.start,
            "end": self.end,
            "page": self.page,
            "page_end": self.page_end,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Chunk:
        """Gegenstück zu :meth:`to_dict` mit Typprüfung."""
        policy_data = data.get("policy")
        heading = data.get("heading_path", [])
        if not isinstance(policy_data, Mapping) or not isinstance(heading, list):
            raise ConfigurationError("Ungültiger Abschnitt im Index: policy/heading_path")
        try:
            page = data.get("page")
            page_end = data.get("page_end")
            return cls(
                chunk_id=_req_str(data, "chunk_id"),
                doc_id=_req_str(data, "doc_id"),
                text=_req_str(data, "text"),
                policy=AccessPolicy.from_dict(policy_data),
                title=_req_str(data, "title"),
                source=_req_str(data, "source"),
                heading_path=tuple(str(h) for h in heading),
                ordinal=_req_int(data, "ordinal"),
                start=_req_int(data, "start"),
                end=_req_int(data, "end"),
                page=page if isinstance(page, int) else None,
                page_end=page_end if isinstance(page_end, int) else None,
            )
        except (KeyError, TypeError) as exc:
            raise ConfigurationError(f"Ungültiger Abschnitt im Index: {exc}") from exc


def _req_str(data: Mapping[str, object], key: str) -> str:
    value = data[key]
    if not isinstance(value, str):
        raise TypeError(key)
    return value


def _req_int(data: Mapping[str, object], key: str) -> int:
    value = data[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(key)
    return value
