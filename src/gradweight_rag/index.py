"""In-Memory-Index mit BM25, Vektoren und Zugriffssichten.

Kernidee der Zugriffskontrolle: Jede Suche beginnt mit einer
:class:`AccessView`, der Menge der Abschnitte, die der Principal lesen darf.
Alle weiteren Schritte sehen nur diese Menge:

* BM25 berechnet ``N``, Dokumentfrequenzen und mittlere Länge **nur über die
  Sicht** (Statistik-Isolation). Ein vertrauliches Dokument verändert daher
  weder Rangfolge noch Scores für Principals ohne Zugriff.
* Die Vektorsuche bewertet nur Abschnitte der Sicht.
* Gleichstände werden nach ``chunk_id`` aufgelöst, nicht nach der Position im
  Index.

Daraus folgt Nicht-Interferenz: Für einen Principal sind die Ergebnisse
identisch, egal welche nicht freigegebenen Dokumente zusätzlich im Index liegen.
Die Eigenschaft wird in ``tests/test_noninterference.py`` mit zufälligen
Korpora geprüft.
"""

from __future__ import annotations

import base64
import gzip
import json
import math
import os
import sys
import tempfile
import threading
from array import array
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .acl import Principal, is_authorized
from .documents import Chunk
from .embeddings import Embedder, dot
from .errors import ConfigurationError, IndexFormatError
from .text import Analyzer

INDEX_FORMAT = "gradweight-rag-index"
INDEX_FORMAT_VERSION = 1


@dataclass(frozen=True, slots=True)
class AccessView:
    """Für einen Principal freigegebene Abschnitte (Positionen im Index)."""

    positions: tuple[int, ...]
    members: frozenset[int]
    total_length: int

    @property
    def count(self) -> int:
        return len(self.positions)

    @property
    def average_length(self) -> float:
        return self.total_length / self.count if self.count else 0.0


@dataclass(frozen=True, slots=True)
class BM25Params:
    k1: float = 1.2
    b: float = 0.75

    def __post_init__(self) -> None:
        if self.k1 < 0 or not 0 <= self.b <= 1:
            raise ConfigurationError("BM25: k1 >= 0 und 0 <= b <= 1 erforderlich")


def _to_float32(vector: Sequence[float]) -> list[float]:
    return array("f", vector).tolist()


class InMemoryIndex:
    """Unveränderlicher Index über Abschnitte; Aufbau mit :meth:`build`."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        *,
        embedder_config: Mapping[str, object],
        embedder_id: str,
        analyzer: Analyzer | None = None,
        bm25: BM25Params | None = None,
        view_cache_size: int = 256,
    ) -> None:
        if len(chunks) != len(vectors):
            raise ConfigurationError("Anzahl Abschnitte und Vektoren unterscheidet sich")
        ids = [c.chunk_id for c in chunks]
        if len(set(ids)) != len(ids):
            raise ConfigurationError("chunk_id ist nicht eindeutig")
        dims = {len(v) for v in vectors}
        if len(dims) > 1:
            raise ConfigurationError("Vektoren haben unterschiedliche Dimensionen")
        self.chunks: tuple[Chunk, ...] = tuple(chunks)
        self.vectors: tuple[list[float], ...] = tuple(_to_float32(v) for v in vectors)
        self.embedder_config = dict(embedder_config)
        self.embedder_id = embedder_id
        self.analyzer = analyzer or Analyzer()
        self.bm25 = bm25 or BM25Params()
        self._positions = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        self.term_lists: tuple[tuple[str, ...], ...] = tuple(
            tuple(self.analyzer.terms(c.index_text)) for c in self.chunks
        )
        self.term_sets: tuple[frozenset[str], ...] = tuple(frozenset(t) for t in self.term_lists)
        self.lengths: tuple[int, ...] = tuple(len(t) for t in self.term_lists)
        postings: dict[str, list[tuple[int, int]]] = {}
        for position, terms in enumerate(self.term_lists):
            counts: dict[str, int] = {}
            for term in terms:
                counts[term] = counts.get(term, 0) + 1
            for term, tf in counts.items():
                postings.setdefault(term, []).append((position, tf))
        self._postings = {t: tuple(p) for t, p in postings.items()}
        self._view_cache: OrderedDict[Principal, AccessView] = OrderedDict()
        self._view_cache_size = view_cache_size
        self._lock = threading.Lock()

    # --- Aufbau -------------------------------------------------------------

    @classmethod
    def build(
        cls,
        chunks: Sequence[Chunk],
        embedder: Embedder,
        *,
        analyzer: Analyzer | None = None,
        bm25: BM25Params | None = None,
    ) -> InMemoryIndex:
        """Bettet alle Abschnitte ein und baut den Index."""
        vectors = embedder.embed_documents([c.index_text for c in chunks]) if chunks else []
        return cls(
            chunks,
            vectors,
            embedder_config=embedder.config(),
            embedder_id=embedder.model_id,
            analyzer=analyzer,
            bm25=bm25,
        )

    def __len__(self) -> int:
        return len(self.chunks)

    def chunk(self, chunk_id: str) -> Chunk:
        return self.chunks[self._positions[chunk_id]]

    def position(self, chunk_id: str) -> int:
        return self._positions[chunk_id]

    # --- Zugriffssicht ------------------------------------------------------

    def view(self, principal: Principal) -> AccessView:
        """Sicht des Principals (Ergebnis wird je Principal zwischengespeichert)."""
        with self._lock:
            cached = self._view_cache.get(principal)
            if cached is not None:
                self._view_cache.move_to_end(principal)
                return cached
        positions = tuple(
            i for i, chunk in enumerate(self.chunks) if is_authorized(principal, chunk.policy)
        )
        view = AccessView(
            positions=positions,
            members=frozenset(positions),
            total_length=sum(self.lengths[i] for i in positions),
        )
        with self._lock:
            self._view_cache[principal] = view
            while len(self._view_cache) > self._view_cache_size:
                self._view_cache.popitem(last=False)
        return view

    # --- BM25 ---------------------------------------------------------------

    def document_frequency(self, term: str, view: AccessView) -> int:
        return sum(1 for position, _ in self._postings.get(term, ()) if position in view.members)

    def idf(self, term: str, view: AccessView) -> float:
        """BM25-IDF in der Variante ``log(1 + (N - df + 0.5) / (df + 0.5))`` über die Sicht."""
        df = self.document_frequency(term, view)
        return math.log(1.0 + (view.count - df + 0.5) / (df + 0.5))

    def bm25_search(
        self, query_terms: Sequence[str], view: AccessView, limit: int
    ) -> list[tuple[int, float]]:
        """BM25 über die Sicht; liefert ``(position, score)`` absteigend."""
        if view.count == 0 or limit <= 0:
            return []
        k1, b = self.bm25.k1, self.bm25.b
        average = view.average_length or 1.0
        scores: dict[int, float] = {}
        for term in dict.fromkeys(query_terms):
            postings = [(p, tf) for p, tf in self._postings.get(term, ()) if p in view.members]
            if not postings:
                continue
            idf = math.log(1.0 + (view.count - len(postings) + 0.5) / (len(postings) + 0.5))
            for position, tf in postings:
                norm = k1 * (1.0 - b + b * self.lengths[position] / average)
                scores[position] = scores.get(position, 0.0) + idf * tf * (k1 + 1.0) / (tf + norm)
        return self._top(scores, limit)

    # --- Vektoren -----------------------------------------------------------

    def dense_search(
        self, query_vector: Sequence[float], view: AccessView, limit: int
    ) -> list[tuple[int, float]]:
        """Kosinus-Ähnlichkeit über die Sicht; nur positive Ähnlichkeiten."""
        if view.count == 0 or limit <= 0:
            return []
        if self.vectors and len(query_vector) != len(self.vectors[0]):
            raise ConfigurationError("Dimension des Anfragevektors passt nicht zum Index")
        scores = {p: dot(query_vector, self.vectors[p]) for p in view.positions}
        return self._top({p: s for p, s in scores.items() if s > 0.0}, limit)

    def similarity(self, a: int, b: int) -> float:
        return dot(self.vectors[a], self.vectors[b])

    def _top(self, scores: Mapping[int, float], limit: int) -> list[tuple[int, float]]:
        ranked = sorted(scores.items(), key=lambda item: (-item[1], self.chunks[item[0]].chunk_id))
        return ranked[:limit]

    # --- Persistenz ---------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Schreibt den Index als JSON (``.gz`` komprimiert), Dateirechte 0600.

        Die Datei enthält die Texte **aller** Klassifizierungen. Sie ist so zu
        schützen wie die Quelldokumente selbst.
        """
        path = Path(path)
        flat = array("f", [x for vector in self.vectors for x in vector])
        if sys.byteorder == "big":  # pragma: no cover - plattformabhängig
            flat.byteswap()
        payload = {
            "format": INDEX_FORMAT,
            "version": INDEX_FORMAT_VERSION,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "analyzer": self.analyzer.version,
            "bm25": {"k1": self.bm25.k1, "b": self.bm25.b},
            "embedder": {"id": self.embedder_id, "config": self.embedder_config},
            "dimension": len(self.vectors[0]) if self.vectors else 0,
            "chunks": [c.to_dict() for c in self.chunks],
            "vectors_f32le_b64": base64.b64encode(flat.tobytes()).decode("ascii"),
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if path.suffix == ".gz":
            data = gzip.compress(data, mtime=0)
        _atomic_write(path, data)

    @classmethod
    def load(
        cls, path: str | Path, *, embedder: Embedder | None = None, analyzer: Analyzer | None = None
    ) -> InMemoryIndex:
        """Lädt einen Index; prüft Format, Analyse-Version und Embedder-Kennung."""
        path = Path(path)
        try:
            raw = path.read_bytes()
            if path.suffix == ".gz":
                raw = gzip.decompress(raw)
            payload = json.loads(raw.decode("utf-8"))
        except (OSError, EOFError, gzip.BadGzipFile, UnicodeDecodeError, ValueError) as exc:
            raise IndexFormatError(f"Index nicht lesbar: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("format") != INDEX_FORMAT:
            raise IndexFormatError("Keine gradweight-rag-Indexdatei")
        if payload.get("version") != INDEX_FORMAT_VERSION:
            raise IndexFormatError(f"Nicht unterstützte Indexversion: {payload.get('version')}")
        analyzer = analyzer or Analyzer()
        if payload.get("analyzer") != analyzer.version:
            raise IndexFormatError(
                "Index wurde mit anderer Textanalyse erstellt; bitte neu indexieren"
            )
        embedder_info = payload.get("embedder")
        if not isinstance(embedder_info, dict) or not isinstance(embedder_info.get("config"), dict):
            raise IndexFormatError("Embedder-Angaben fehlen")
        stored_id = embedder_info.get("id")
        if embedder is not None and embedder.model_id != stored_id:
            raise IndexFormatError(
                f"Embedder passt nicht zum Index: {embedder.model_id!r} != {stored_id!r}"
            )
        chunks_raw, dimension = payload.get("chunks"), payload.get("dimension")
        if not isinstance(chunks_raw, list) or not isinstance(dimension, int):
            raise IndexFormatError("Abschnitte oder Dimension fehlen")
        try:
            chunks = [Chunk.from_dict(c) for c in chunks_raw]
            flat = array("f")
            flat.frombytes(
                base64.b64decode(str(payload.get("vectors_f32le_b64", "")), validate=True)
            )
        except (ConfigurationError, ValueError) as exc:
            raise IndexFormatError(f"Index beschädigt: {exc}") from exc
        if sys.byteorder == "big":  # pragma: no cover - plattformabhängig
            flat.byteswap()
        if len(flat) != dimension * len(chunks):
            raise IndexFormatError("Vektordaten passen nicht zur Anzahl Abschnitte")
        vectors = [flat[i * dimension : (i + 1) * dimension].tolist() for i in range(len(chunks))]
        bm25 = payload.get("bm25", {})
        return cls(
            chunks,
            vectors,
            embedder_config=embedder_info["config"],
            embedder_id=str(stored_id),
            analyzer=analyzer,
            bm25=BM25Params(float(bm25.get("k1", 1.2)), float(bm25.get("b", 0.75))),
        )


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # mkstemp legt die Datei mit Rechten 0600 an.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
