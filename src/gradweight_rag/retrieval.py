"""Hybride Suche: Vorfilter nach Zugriffsregeln, BM25, Vektorsuche, RRF.

Ablauf von :meth:`HybridRetriever.search`:

1. **Vorfilter**: Sicht des Principals bestimmen (nur freigegebene Abschnitte).
2. BM25 und Vektorsuche je über die Sicht (Kandidatenlisten).
3. Fusion mit Reciprocal Rank Fusion.
4. Optional: Reranker (sieht nur freigegebene Kandidaten) und MMR.
5. **Nachkontrolle**: Jeder Treffer wird erneut gegen die Zugriffsregel
   geprüft; eine Verletzung bricht mit
   :class:`~gradweight_rag.errors.AccessViolationError` ab.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from .acl import Principal, is_authorized
from .documents import Chunk
from .embeddings import Embedder
from .errors import AccessViolationError, ConfigurationError, RagError
from .fusion import maximal_marginal_relevance, reciprocal_rank_fusion
from .index import AccessView, InMemoryIndex
from .text import term_match_weight

SearchMode = Literal["hybrid", "bm25", "dense"]
SEARCH_MODES: tuple[SearchMode, ...] = ("hybrid", "bm25", "dense")


@dataclass(frozen=True, slots=True)
class Hit:
    """Ein Suchtreffer mit den Signalen der einzelnen Verfahren.

    ``lexical_*`` ist im In-Memory-Index BM25, im pgvector-Adapter ``ts_rank_cd``.
    """

    chunk: Chunk
    rank: int
    score: float
    lexical_score: float | None = None
    lexical_rank: int | None = None
    dense_score: float | None = None
    dense_rank: int | None = None
    term_coverage: float = 0.0
    """IDF-gewichteter Anteil der Suchbegriffe, die im Abschnitt vorkommen (0 bis 1)."""

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "location": self.chunk.location,
            "classification": self.chunk.policy.classification.label,
            "score": round(self.score, 6),
            "lexical_score": None if self.lexical_score is None else round(self.lexical_score, 6),
            "lexical_rank": self.lexical_rank,
            "dense_score": None if self.dense_score is None else round(self.dense_score, 6),
            "dense_rank": self.dense_rank,
            "term_coverage": round(self.term_coverage, 6),
            "text": self.chunk.text,
        }


class Retriever(Protocol):
    """Gemeinsame Schnittstelle (In-Memory, pgvector)."""

    def search(self, query: str, *, principal: Principal, k: int = 5) -> list[Hit]: ...


class Reranker(Protocol):
    """Ordnet freigegebene Treffer neu; darf nur Treffer aus der Eingabe zurückgeben."""

    def rerank(self, query: str, hits: Sequence[Hit]) -> Sequence[Hit]: ...


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    mode: SearchMode = "hybrid"
    candidates: int = 50
    rrf_k: int = 60
    bm25_weight: float = 1.0
    dense_weight: float = 1.0
    rerank_depth: int = 20
    mmr_lambda: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in SEARCH_MODES:
            raise ConfigurationError(f"Unbekannter Suchmodus: {self.mode!r}")
        if self.candidates < 1 or self.rerank_depth < 1:
            raise ConfigurationError("candidates und rerank_depth müssen >= 1 sein")
        if self.mmr_lambda is not None and not 0.0 <= self.mmr_lambda <= 1.0:
            raise ConfigurationError("mmr_lambda muss zwischen 0 und 1 liegen")


def enforce_authorized(hits: Iterable[Hit], principal: Principal) -> None:
    """Nachkontrolle: bricht ab, wenn ein Treffer nicht freigegeben ist."""
    for hit in hits:
        if not is_authorized(principal, hit.chunk.policy):
            raise AccessViolationError(
                f"Treffer {hit.chunk.chunk_id} ist für {principal.user_id!r} nicht freigegeben"
            )


def weighted_coverage(
    query_terms: Sequence[str], chunk_terms: frozenset[str], idf: Mapping[str, float]
) -> float:
    """IDF-gewichteter Anteil der Suchbegriffe im Abschnitt (Kompositumteile zählen halb)."""
    unique = list(dict.fromkeys(query_terms))
    total = sum(idf[t] for t in unique)
    if total <= 0.0:
        return 0.0
    return sum(idf[t] * term_match_weight(t, chunk_terms) for t in unique) / total


def renumber(hits: Sequence[Hit]) -> list[Hit]:
    return [replace(hit, rank=i) for i, hit in enumerate(hits, start=1)]


class HybridRetriever:
    """Suche über einen :class:`~gradweight_rag.index.InMemoryIndex`."""

    def __init__(
        self,
        index: InMemoryIndex,
        embedder: Embedder,
        config: RetrievalConfig | None = None,
        *,
        reranker: Reranker | None = None,
    ) -> None:
        if embedder.model_id != index.embedder_id:
            raise ConfigurationError(
                f"Embedder {embedder.model_id!r} passt nicht zum Index {index.embedder_id!r}"
            )
        self.index = index
        self.embedder = embedder
        self.config = config or RetrievalConfig()
        self.reranker = reranker

    def search(
        self, query: str, *, principal: Principal, k: int = 5, mode: SearchMode | None = None
    ) -> list[Hit]:
        if k < 1:
            raise ConfigurationError("k muss >= 1 sein")
        mode = mode or self.config.mode
        if mode not in SEARCH_MODES:
            raise ConfigurationError(f"Unbekannter Suchmodus: {mode!r}")
        view = self.index.view(principal)  # Vorfilter: nur freigegebene Abschnitte
        if view.count == 0 or not query.strip():
            return []
        terms = self.index.analyzer.terms(query)
        limit = self.config.candidates
        bm25 = self.index.bm25_search(terms, view, limit) if mode != "dense" else []
        dense: list[tuple[int, float]] = []
        if mode != "bm25":
            dense = self.index.dense_search(self.embedder.embed_query(query), view, limit)
        hits = self._fuse(bm25, dense, terms, view, mode)
        hits = self._postprocess(query, hits, k)
        enforce_authorized(hits, principal)  # Nachkontrolle (Verteidigung in der Tiefe)
        return hits

    def _fuse(
        self,
        bm25: list[tuple[int, float]],
        dense: list[tuple[int, float]],
        terms: Sequence[str],
        view: AccessView,
        mode: SearchMode,
    ) -> list[Hit]:
        index = self.index
        bm25_info = {p: (rank, score) for rank, (p, score) in enumerate(bm25, start=1)}
        dense_info = {p: (rank, score) for rank, (p, score) in enumerate(dense, start=1)}
        if mode == "bm25":
            ordered = list(bm25)
        elif mode == "dense":
            ordered = list(dense)
        else:
            ordered = reciprocal_rank_fusion(
                [[p for p, _ in bm25], [p for p, _ in dense]],
                k=self.config.rrf_k,
                weights=[self.config.bm25_weight, self.config.dense_weight],
                tie_key=lambda p: index.chunks[p].chunk_id,
            )
        idf = {t: index.idf(t, view) for t in dict.fromkeys(terms)}
        hits = []
        for rank, (position, score) in enumerate(ordered, start=1):
            b, d = bm25_info.get(position), dense_info.get(position)
            hits.append(
                Hit(
                    chunk=index.chunks[position],
                    rank=rank,
                    score=score,
                    lexical_score=b[1] if b else None,
                    lexical_rank=b[0] if b else None,
                    dense_score=d[1] if d else None,
                    dense_rank=d[0] if d else None,
                    term_coverage=weighted_coverage(terms, index.term_sets[position], idf),
                )
            )
        return hits

    def _postprocess(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        if self.reranker is not None:
            depth = hits[: max(k, self.config.rerank_depth)]
            allowed = {h.chunk.chunk_id: h for h in depth}
            reranked = list(self.reranker.rerank(query, depth))
            for hit in reranked:
                if allowed.get(hit.chunk.chunk_id) is not hit:
                    raise RagError(
                        "Reranker hat einen Treffer geliefert, der nicht übergeben wurde"
                    )
            hits = renumber(reranked)
        if self.config.mmr_lambda is not None and len(hits) > 1:
            top = max(h.score for h in hits) or 1.0
            by_id = {h.chunk.chunk_id: h for h in hits}
            positions = {h.chunk.chunk_id: self.index.position(h.chunk.chunk_id) for h in hits}
            chosen = maximal_marginal_relevance(
                [h.chunk.chunk_id for h in hits],
                {h.chunk.chunk_id: h.score / top for h in hits},
                lambda a, b: self.index.similarity(positions[a], positions[b]),
                k=k,
                lambda_=self.config.mmr_lambda,
            )
            hits = [by_id[c] for c in chosen]
        return renumber(hits[:k])
