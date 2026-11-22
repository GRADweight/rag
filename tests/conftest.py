"""Gemeinsame Fixtures. Kein Test greift auf das Netzwerk zu (nur 127.0.0.1)."""

from __future__ import annotations

import os
from collections.abc import Sequence

import pytest
from hypothesis import HealthCheck, settings

from gradweight_rag import (
    Chunk,
    Chunker,
    Document,
    HashingEmbedder,
    HybridRetriever,
    InMemoryIndex,
    Principal,
    load_directory,
)
from gradweight_rag.evaluation import data_dir, load_golden

settings.register_profile(
    "ci",
    max_examples=150,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile("dev", max_examples=60, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))


@pytest.fixture(scope="session")
def demo_documents() -> list[Document]:
    return load_directory(data_dir() / "korpus")


@pytest.fixture(scope="session")
def demo_chunks(demo_documents: Sequence[Document]) -> list[Chunk]:
    return Chunker().split_all(demo_documents)


@pytest.fixture(scope="session")
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture(scope="session")
def demo_index(demo_chunks: Sequence[Chunk], embedder: HashingEmbedder) -> InMemoryIndex:
    return InMemoryIndex.build(demo_chunks, embedder)


@pytest.fixture(scope="session")
def retriever(demo_index: InMemoryIndex, embedder: HashingEmbedder) -> HybridRetriever:
    return HybridRetriever(demo_index, embedder)


@pytest.fixture(scope="session")
def principals() -> dict[str, Principal]:
    return dict(load_golden(data_dir() / "golden", "dev").principals)
