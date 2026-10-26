from __future__ import annotations

import math

import pytest

from gradweight_rag import (
    ConfigurationError,
    EmbeddingError,
    HashingEmbedder,
    OpenAICompatibleEmbedder,
)
from gradweight_rag.embeddings import (
    dot,
    embedder_from_config,
    l2_normalize,
    parse_embedding_response,
)

from .http_util import Scripted, serve


def test_hashing_embedder_is_deterministic_and_normalized() -> None:
    embedder = HashingEmbedder(dimension=256)
    a = embedder.embed_query("Ferientage pro Jahr")
    assert a == HashingEmbedder(dimension=256).embed_documents(["Ferientage pro Jahr"])[0]
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0)
    assert embedder.model_id == "hashing-chargram-v1:d=256:n=3-5"
    assert embedder.embed_query("und die der") == [0.0] * 256  # nur Stoppwörter


def test_hashing_similarity_reflects_shared_ngrams() -> None:
    embedder = HashingEmbedder()
    query = embedder.embed_query("Ferientage")
    related = embedder.embed_query("Ferien und Arbeitstage")
    unrelated = embedder.embed_query("Passwortmanager")
    assert dot(query, related) > dot(query, unrelated)


@pytest.mark.parametrize(("dim", "ngrams"), [(8, (3, 5)), (64, (0, 3)), (64, (4, 3)), (64, (3, 9))])
def test_hashing_rejects_bad_parameters(dim: int, ngrams: tuple[int, int]) -> None:
    with pytest.raises(ConfigurationError):
        HashingEmbedder(dim, ngrams)


def test_l2_normalize_zero_vector() -> None:
    assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]


def _response(vectors: list[list[float]], order: list[int] | None = None) -> dict[str, object]:
    order = order or list(range(len(vectors)))
    return {"data": [{"index": i, "embedding": vectors[i]} for i in order]}


def test_parse_embedding_response_sorts_by_index() -> None:
    parsed = parse_embedding_response(_response([[1.0, 0.0], [0.0, 2.0]], [1, 0]), expected=2)
    assert parsed == [[1.0, 0.0], [0.0, 2.0]]


@pytest.mark.parametrize(
    "response",
    [
        None,
        {"data": "x"},
        {"data": [{"index": 0, "embedding": [1.0]}]},
        {"data": ["x", "y"]},
        {"data": [{"index": "0", "embedding": [1.0]}, {"index": 1, "embedding": [1.0]}]},
        {"data": [{"index": 0, "embedding": []}, {"index": 1, "embedding": [1.0]}]},
        {"data": [{"index": 0, "embedding": [True]}, {"index": 1, "embedding": [1.0]}]},
        {"data": [{"index": 0, "embedding": [float("nan")]}, {"index": 1, "embedding": [1.0]}]},
        {"data": [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [1.0]}]},
        {"data": [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": [1.0, 2.0]}]},
    ],
)
def test_parse_embedding_response_is_strict(response: object) -> None:
    with pytest.raises(EmbeddingError):
        parse_embedding_response(response, expected=2)


def test_openai_embedder_against_local_server() -> None:
    with serve(
        [
            Scripted(200, _response([[3.0, 4.0], [0.0, 1.0]])),
            Scripted(200, _response([[1.0, 0.0]])),
            Scripted(200, _response([[1.0, 0.0]])),
        ]
    ) as server:
        embedder = OpenAICompatibleEmbedder(
            base_url=server.base_url,
            model="nomic-embed-text",
            api_key="sk-test-not-real",
            batch_size=2,
            document_prefix="search_document: ",
            query_prefix="search_query: ",
        )
        vectors = embedder.embed_documents(["a", "b", "c"])
        assert vectors[0] == [0.6, 0.8]
        assert len(vectors) == 3
        assert embedder.embed_query("frage") == [1.0, 0.0]
        path, headers, payload = server.requests[0]
        assert path == "/v1/embeddings"
        assert headers["Authorization"] == "Bearer sk-test-not-real"
        assert payload == {
            "model": "nomic-embed-text",
            "input": ["search_document: a", "search_document: b"],
            "encoding_format": "float",
        }
        assert server.requests[2][2]["input"] == ["search_query: frage"]  # type: ignore[index]
    assert "sk-test" not in repr(embedder)
    assert "sk-test" not in str(embedder.config())


def test_openai_embedder_errors() -> None:
    with serve(
        [Scripted(200, _response([[1.0, 0.0]])), Scripted(200, _response([[1.0, 0.0, 0.0]]))]
    ) as server:
        embedder = OpenAICompatibleEmbedder(base_url=server.base_url, model="m", max_retries=0)
        embedder.embed_query("a")
        with pytest.raises(EmbeddingError, match="Dimension"):
            embedder.embed_query("b")
        with pytest.raises(EmbeddingError, match="nicht verfügbar"):
            embedder.embed_query("c")  # Server liefert 500
        assert "Authorization" not in server.requests[0][1]
    with pytest.raises(ConfigurationError):
        OpenAICompatibleEmbedder(base_url="http://x", model="")
    with pytest.raises(ConfigurationError):
        OpenAICompatibleEmbedder(base_url="http://x", model="m", batch_size=0)


def test_model_id_depends_on_prefixes() -> None:
    a = OpenAICompatibleEmbedder(base_url="http://x", model="m")
    b = OpenAICompatibleEmbedder(base_url="http://x", model="m", query_prefix="q: ")
    assert a.model_id != b.model_id


def test_embedder_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    hashing = HashingEmbedder(512, (2, 4))
    restored = embedder_from_config(hashing.config())
    assert restored.model_id == hashing.model_id
    monkeypatch.setenv("GW_EMB_KEY", "k")
    remote = OpenAICompatibleEmbedder(
        base_url="http://127.0.0.1:1/v1", model="m", api_key_env="GW_EMB_KEY", query_prefix="q"
    )
    again = embedder_from_config(remote.config())
    assert again.model_id == remote.model_id
    for bad in (
        {"type": "x"},
        {"type": "hashing", "dimension": "a", "ngram_range": [3, 5]},
        {"type": "openai", "model": "m"},
    ):
        with pytest.raises(ConfigurationError):
            embedder_from_config(bad)
