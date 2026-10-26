from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pytest

from gradweight_rag import (
    AccessPolicy,
    AccessViolationError,
    ConfigurationError,
    HashingEmbedder,
    Hit,
    HybridRetriever,
    InMemoryIndex,
    Principal,
    RagError,
    RetrievalConfig,
)
from gradweight_rag.index import AccessView
from gradweight_rag.retrieval import enforce_authorized, weighted_coverage

STAFF = Principal.create("a.keller", groups=["mitarbeitende"], clearance="intern")


@pytest.mark.parametrize("mode", ["hybrid", "bm25", "dense"])
def test_modes_find_the_vacation_section(retriever: HybridRetriever, mode: str) -> None:
    hits = retriever.search("Wie viele Ferientage habe ich pro Jahr?", principal=STAFF, mode=mode)  # type: ignore[arg-type]
    assert hits
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert any(h.chunk.doc_id == "personalhandbuch/ferien.md" for h in hits[:3])
    if mode == "bm25":
        assert all(h.dense_score is None and h.lexical_score is not None for h in hits)
    if mode == "dense":
        assert all(h.lexical_score is None and h.dense_score is not None for h in hits)


def test_hit_to_dict(retriever: HybridRetriever) -> None:
    hit = retriever.search("Spesen Mittagessen", principal=STAFF, k=1)[0]
    data = hit.to_dict()
    assert data["rank"] == 1 and data["classification"] == "intern"
    assert set(data) >= {"chunk_id", "doc_id", "location", "score", "term_coverage", "text"}


def test_salary_band_is_invisible_without_rights(retriever: HybridRetriever) -> None:
    for principal in (STAFF, Principal.create("gast")):
        hits = retriever.search("Lohnband C Bonus Lohnbänder", principal=principal, k=50)
        assert all(h.chunk.doc_id != "hr/lohnbaender-2026.md" for h in hits)
    hr = Principal.create("b.meier", groups=["hr"], clearance="vertraulich")
    hits = retriever.search("Lohnband C", principal=hr, k=3)
    assert hits[0].chunk.doc_id == "hr/lohnbaender-2026.md"


def test_empty_inputs(retriever: HybridRetriever) -> None:
    assert retriever.search("   ", principal=STAFF) == []
    nobody = Principal.create("niemand", clearance="öffentlich")
    assert all(
        h.chunk.policy.classification == 0 for h in retriever.search("Bern", principal=nobody)
    )
    with pytest.raises(ConfigurationError):
        retriever.search("x", principal=STAFF, k=0)
    with pytest.raises(ConfigurationError):
        retriever.search("x", principal=STAFF, mode="fuzzy")  # type: ignore[arg-type]


def test_config_validation() -> None:
    for kwargs in ({"mode": "x"}, {"candidates": 0}, {"rerank_depth": 0}, {"mmr_lambda": 2.0}):
        with pytest.raises(ConfigurationError):
            RetrievalConfig(**kwargs)  # type: ignore[arg-type]


def test_embedder_must_match_index(demo_index: InMemoryIndex) -> None:
    with pytest.raises(ConfigurationError):
        HybridRetriever(demo_index, HashingEmbedder(dimension=128))


class ReverseReranker:
    def __init__(self) -> None:
        self.seen: list[Hit] = []

    def rerank(self, query: str, hits: Sequence[Hit]) -> Sequence[Hit]:
        self.seen = list(hits)
        return list(reversed(hits))


def test_reranker_sees_only_authorized_hits(
    demo_index: InMemoryIndex, embedder: HashingEmbedder
) -> None:
    reranker = ReverseReranker()
    retriever = HybridRetriever(
        demo_index, embedder, RetrievalConfig(rerank_depth=6), reranker=reranker
    )
    hits = retriever.search("Lohnband Ferien Spesen", principal=STAFF, k=3)
    assert len(reranker.seen) == 6
    assert [h.chunk.chunk_id for h in hits] == [h.chunk.chunk_id for h in reranker.seen[::-1][:3]]
    assert [h.rank for h in hits] == [1, 2, 3]
    assert all(h.chunk.policy.classification <= STAFF.clearance for h in reranker.seen)


class ForgingReranker:
    def rerank(self, query: str, hits: Sequence[Hit]) -> Sequence[Hit]:
        forged = replace(hits[0].chunk, policy=AccessPolicy.create("streng vertraulich"))
        return [replace(hits[0], chunk=forged)]


def test_reranker_cannot_inject_new_hits(
    demo_index: InMemoryIndex, embedder: HashingEmbedder
) -> None:
    retriever = HybridRetriever(demo_index, embedder, reranker=ForgingReranker())
    with pytest.raises(RagError, match="Reranker"):
        retriever.search("Ferien", principal=STAFF)


def test_mmr_reduces_duplicates(demo_index: InMemoryIndex, embedder: HashingEmbedder) -> None:
    plain = HybridRetriever(demo_index, embedder)
    diverse = HybridRetriever(demo_index, embedder, RetrievalConfig(mmr_lambda=0.3))
    query = "Kernzeiten Homeoffice Arbeitszeit"
    a = plain.search(query, principal=STAFF, k=4)
    b = diverse.search(query, principal=STAFF, k=4)
    assert {h.chunk.chunk_id for h in a} != {h.chunk.chunk_id for h in b} or a == b
    assert [h.rank for h in b] == [1, 2, 3, 4]


def test_post_check_catches_a_broken_prefilter(
    demo_index: InMemoryIndex, embedder: HashingEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    everything = tuple(range(len(demo_index)))
    broken = AccessView(everything, frozenset(everything), sum(demo_index.lengths))
    monkeypatch.setattr(demo_index, "view", lambda principal: broken)
    retriever = HybridRetriever(demo_index, embedder)
    with pytest.raises(AccessViolationError):
        retriever.search("Lohnband C", principal=STAFF, k=10)


def test_enforce_authorized_accepts_valid_hits(retriever: HybridRetriever) -> None:
    hits = retriever.search("Ferien", principal=STAFF)
    enforce_authorized(hits, STAFF)
    with pytest.raises(AccessViolationError):
        enforce_authorized(hits, Principal.create("gast"))


def test_weighted_coverage() -> None:
    idf = {"a": 2.0, "b": 1.0, "ferientag": 1.0}
    assert weighted_coverage(["a", "b", "a"], frozenset({"a"}), idf) == pytest.approx(2 / 3)
    assert weighted_coverage(["ferientag"], frozenset({"ferie"}), idf) == 0.5
    assert weighted_coverage([], frozenset(), {}) == 0.0
