"""Strukturbewusstes, rekursives Zerlegen von Dokumenten in Abschnitte.

1. Markdown-Dokumente werden an ATX-Überschriften (``#`` bis ``######``)
   in Sektionen geteilt; Überschriften in Code-Blöcken zählen nicht. Jede
   Sektion kennt ihren Überschriftenpfad. Abschnitte überschreiten nie eine
   Sektionsgrenze.
2. Sektionen, die länger als ``chunk_size`` Zeichen sind, werden rekursiv an
   Absätzen, Zeilen, Satzgrenzen und zuletzt Leerraum geteilt und wieder zu
   möglichst grossen Abschnitten zusammengefügt.
3. Aufeinanderfolgende Abschnitte überlappen um höchstens ``chunk_overlap``
   Zeichen; die Überlappung endet immer an einer Teilungsgrenze.

Die Abschnitts-ID ist ein Hash aus Dokument-ID, Überschriftenpfad und Text.
Sie bleibt stabil, solange sich der Abschnitt selbst nicht ändert, auch wenn
davor Text eingefügt wird.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass

from .documents import Chunk, Document
from .errors import ConfigurationError

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*(?:[ \t]#+[ \t]*)?$")
_FENCE = re.compile(r"^ {0,3}(```|~~~)")
_SEPARATORS = (
    re.compile(r"\n[ \t]*\n\s*"),
    re.compile(r"\n"),
    re.compile(r"(?<=[.!?:;])\s+"),
    re.compile(r"\s+"),
)


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Parameter der Zerlegung (Längen in Zeichen)."""

    chunk_size: int = 800
    chunk_overlap: int = 120

    def __post_init__(self) -> None:
        if not 50 <= self.chunk_size <= 100_000:
            raise ConfigurationError("chunk_size muss zwischen 50 und 100000 liegen")
        if not 0 <= self.chunk_overlap < self.chunk_size // 2:
            raise ConfigurationError("chunk_overlap muss >= 0 und < chunk_size/2 sein")


@dataclass(frozen=True, slots=True)
class Section:
    heading_path: tuple[str, ...]
    start: int
    end: int


def markdown_sections(text: str) -> list[Section]:
    """Teilt Markdown-Text an Überschriften; die Überschriftenzeilen selbst entfallen."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    body_start = 0
    offset = 0
    in_fence: str | None = None
    for line in text.splitlines(keepends=True):
        line_start, offset = offset, offset + len(line)
        content = line.rstrip("\r\n")
        fence = _FENCE.match(content)
        if fence:
            marker = fence.group(1)
            in_fence = None if in_fence == marker else (in_fence or marker)
            continue
        if in_fence:
            continue
        match = _HEADING.match(content)
        if not match:
            continue
        sections.append(Section(tuple(t for _, t in stack), body_start, line_start))
        level = len(match.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, match.group(2).strip()))
        body_start = offset
    sections.append(Section(tuple(t for _, t in stack), body_start, len(text)))
    return [s for s in sections if text[s.start : s.end].strip()]


def _split_span(text: str, start: int, end: int, size: int, level: int) -> list[tuple[int, int]]:
    if end - start <= size:
        return [(start, end)]
    if level >= len(_SEPARATORS):
        return [(s, min(s + size, end)) for s in range(start, end, size)]
    cuts = [m.end() for m in _SEPARATORS[level].finditer(text, start, end) if start < m.end() < end]
    if not cuts:
        return _split_span(text, start, end, size, level + 1)
    pieces: list[tuple[int, int]] = []
    previous = start
    for cut in [*cuts, end]:
        if cut > previous:
            if cut - previous <= size:
                pieces.append((previous, cut))
            else:
                pieces.extend(_split_span(text, previous, cut, size, level + 1))
        previous = cut
    return pieces


def _merge(pieces: list[tuple[int, int]], size: int, overlap: int) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    i, n = 0, len(pieces)
    while i < n:
        start, end = pieces[i]
        j = i + 1
        while j < n and pieces[j][1] - start <= size:
            end = pieces[j][1]
            j += 1
        merged.append((start, end))
        if j >= n:
            break
        k = j
        while (
            k - 1 > i
            and end - pieces[k - 1][0] <= overlap
            and pieces[j][1] - pieces[k - 1][0] <= size
        ):
            k -= 1
        i = k
    return merged


def _strip_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def chunk_id_for(doc_id: str, heading_path: tuple[str, ...], text: str, duplicate: int) -> str:
    """Stabile Abschnitts-ID (16 Hex-Zeichen, SHA-256)."""
    material = "\x1f".join([doc_id, "\x1e".join(heading_path), text, str(duplicate)])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


class Chunker:
    """Zerlegt :class:`~gradweight_rag.documents.Document` in :class:`Chunk`-Objekte."""

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()

    def split(self, document: Document) -> list[Chunk]:
        text = document.text
        if document.media_type == "text/markdown":
            sections = markdown_sections(text)
        else:
            sections = [Section((), 0, len(text))] if text.strip() else []
        chunks: list[Chunk] = []
        seen: dict[tuple[tuple[str, ...], str], int] = {}
        for section in sections:
            path = section.heading_path
            if path and document.title and path[0] == document.title:
                path = path[1:]
            pieces = _split_span(text, section.start, section.end, self.config.chunk_size, 0)
            for raw_start, raw_end in _merge(
                pieces, self.config.chunk_size, self.config.chunk_overlap
            ):
                start, end = _strip_span(text, raw_start, raw_end)
                if start >= end:
                    continue
                body = text[start:end]
                duplicate = seen.get((path, body), 0)
                seen[(path, body)] = duplicate + 1
                page, page_end = _pages_for(document, start, end)
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id_for(document.doc_id, path, body, duplicate),
                        doc_id=document.doc_id,
                        text=body,
                        policy=document.policy,
                        title=document.title,
                        source=document.source or document.doc_id,
                        heading_path=path,
                        ordinal=len(chunks),
                        start=start,
                        end=end,
                        page=page,
                        page_end=page_end,
                    )
                )
        return chunks

    def split_all(self, documents: Iterable[Document]) -> list[Chunk]:
        """Zerlegt mehrere Dokumente; doppelte ``doc_id`` sind ein Fehler."""
        chunks: list[Chunk] = []
        seen_ids: set[str] = set()
        for document in documents:
            if document.doc_id in seen_ids:
                raise ConfigurationError(f"doc_id doppelt: {document.doc_id!r}")
            seen_ids.add(document.doc_id)
            chunks.extend(self.split(document))
        return chunks


def _pages_for(document: Document, start: int, end: int) -> tuple[int | None, int | None]:
    pages = [p.page for p in document.pages if p.start < end and p.end > start]
    if not pages:
        return None, None
    return pages[0], pages[-1]
