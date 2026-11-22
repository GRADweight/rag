"""Eigenschaftstests der Zugriffskontrolle mit zufälligen Korpora und Principals.

1. Sicherheit: Kein Treffer verletzt die Zugriffsregel; die Sicht entspricht
   exakt der Menge der freigegebenen Abschnitte.
2. Nicht-Interferenz: Ergebnisse (Treffer, Ränge, alle Scores) und Antworten
   eines Principals bleiben identisch, wenn nicht freigegebene Dokumente
   hinzukommen oder die Reihenfolge der Dokumente wechselt.
"""

from __future__ import annotations

import random

from hypothesis import given
from hypothesis import strategies as st

from gradweight_rag import (
    EVERYONE,
    AccessPolicy,
    Chunker,
    ChunkingConfig,
    Classification,
    Document,
    ExtractiveGenerator,
    HashingEmbedder,
    HybridRetriever,
    InMemoryIndex,
    Principal,
    RagPipeline,
    RetrievalConfig,
    is_authorized,
)
from gradweight_rag.pipeline import AnswerPolicy
from gradweight_rag.retrieval import SEARCH_MODES

VOCAB = [
    "Ferien", "Ferientage", "Spesen", "Lohn", "Lohnband", "Bonus", "Homeoffice", "Passwort",
    "Kilometer", "Tage", "CHF", "25", "30", "Bern", "Strategie", "Backup", "Server", "Phishing",
    "pro", "Jahr", "und", "die",
]  # fmt: skip
EMBEDDER = HashingEmbedder(dimension=128)
CHUNKER = Chunker(ChunkingConfig(chunk_size=80, chunk_overlap=20))

policies = st.builds(
    AccessPolicy,
    classification=st.sampled_from(list(Classification)),
    groups=st.frozensets(st.sampled_from(["a", "b", "c", EVERYONE])),
    users=st.frozensets(st.sampled_from(["u1", "u2"])),
)
texts = st.lists(st.sampled_from(VOCAB), min_size=1, max_size=40).map(" ".join)
corpora = st.lists(st.tuples(texts, policies), min_size=1, max_size=10)
principals = st.builds(
    Principal,
    user_id=st.sampled_from(["u1", "u2", "u3"]),
    groups=st.frozensets(st.sampled_from(["a", "b", "c"])),
    clearance=st.sampled_from(list(Classification)),
)
queries = st.lists(st.sampled_from(VOCAB), min_size=1, max_size=4).map(" ".join)
configs = st.sampled_from(
    [RetrievalConfig(), RetrievalConfig(mmr_lambda=0.5), RetrievalConfig(candidates=3)]
)


def _documents(corpus: list[tuple[str, AccessPolicy]]) -> list[Document]:
    return [
        Document(doc_id=f"d{i}", text=text, policy=policy, media_type="text/plain")
        for i, (text, policy) in enumerate(corpus)
    ]


def _index(documents: list[Document]) -> InMemoryIndex:
    return InMemoryIndex.build(CHUNKER.split_all(documents), EMBEDDER)


@given(corpus=corpora, principal=principals, query=queries, config=configs)
def test_no_hit_ever_violates_the_acl(
    corpus: list[tuple[str, AccessPolicy]],
    principal: Principal,
    query: str,
    config: RetrievalConfig,
) -> None:
    index = _index(_documents(corpus))
    allowed = {i for i, c in enumerate(index.chunks) if is_authorized(principal, c.policy)}
    assert set(index.view(principal).positions) == allowed
    retriever = HybridRetriever(index, EMBEDDER, config)
    for mode in SEARCH_MODES:
        hits = retriever.search(query, principal=principal, k=50, mode=mode)
        assert all(is_authorized(principal, h.chunk.policy) for h in hits)
        assert {index.position(h.chunk.chunk_id) for h in hits} <= allowed


@given(
    corpus=corpora,
    hidden=corpora,
    principal=principals,
    query=queries,
    config=configs,
    seed=st.integers(0, 2**16),
)
def test_unauthorized_documents_do_not_influence_results(
    corpus: list[tuple[str, AccessPolicy]],
    hidden: list[tuple[str, AccessPolicy]],
    principal: Principal,
    query: str,
    config: RetrievalConfig,
    seed: int,
) -> None:
    documents = _documents(corpus + hidden)
    visible = [d for d in documents if is_authorized(principal, d.policy)]
    shuffled = list(documents)
    random.Random(seed).shuffle(shuffled)
    small = HybridRetriever(_index(visible), EMBEDDER, config)
    large = HybridRetriever(_index(shuffled), EMBEDDER, config)
    for mode in SEARCH_MODES:
        expected = small.search(query, principal=principal, k=10, mode=mode)
        assert large.search(query, principal=principal, k=10, mode=mode) == expected


@given(corpus=corpora, hidden=corpora, principal=principals, query=queries)
def test_unauthorized_documents_do_not_influence_answers(
    corpus: list[tuple[str, AccessPolicy]],
    hidden: list[tuple[str, AccessPolicy]],
    principal: Principal,
    query: str,
) -> None:
    documents = _documents(corpus + hidden)
    visible = [d for d in documents if is_authorized(principal, d.policy)]
    policy = AnswerPolicy(min_term_coverage=0.0)
    small = RagPipeline(
        HybridRetriever(_index(visible), EMBEDDER), ExtractiveGenerator(), policy=policy
    )
    large = RagPipeline(
        HybridRetriever(_index(documents), EMBEDDER), ExtractiveGenerator(), policy=policy
    )
    expected = small.answer(query, principal=principal).to_dict()
    assert large.answer(query, principal=principal).to_dict() == expected
