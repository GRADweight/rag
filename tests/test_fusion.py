from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gradweight_rag import ConfigurationError, maximal_marginal_relevance, reciprocal_rank_fusion


def test_rrf_scores() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "a"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63)


def test_rrf_tie_break_weights_and_duplicates() -> None:
    assert [i for i, _ in reciprocal_rank_fusion([["b", "a"], ["a", "b"]])] == ["a", "b"]
    weighted = reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0, 2.0])
    assert weighted[0][0] == "b"
    dup = dict(reciprocal_rank_fusion([["a", "a", "b"]], k=1))
    assert dup == {"a": 0.5, "b": pytest.approx(1 / 3)}
    assert reciprocal_rank_fusion([]) == []


@pytest.mark.parametrize("kwargs", [{"k": 0}, {"weights": [1.0]}, {"weights": [1.0, -1.0]}])
def test_rrf_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError):
        reciprocal_rank_fusion([["a"], ["b"]], **kwargs)  # type: ignore[arg-type]


@given(st.lists(st.lists(st.sampled_from("abcdefgh"), max_size=8), max_size=4))
def test_rrf_is_independent_of_list_order(rankings: list[list[str]]) -> None:
    forward = reciprocal_rank_fusion(rankings)
    backward = reciprocal_rank_fusion(list(reversed(rankings)))
    assert [i for i, _ in forward] == [i for i, _ in backward]
    assert all(a == pytest.approx(b) for (_, a), (_, b) in zip(forward, backward, strict=True))


def test_mmr_prefers_diverse_items() -> None:
    relevance = {"a": 1.0, "a2": 0.95, "b": 0.6}
    similar = {frozenset({"a", "a2"}): 1.0}

    def similarity(x: str, y: str) -> float:
        return similar.get(frozenset({x, y}), 0.0)

    assert maximal_marginal_relevance(["a", "a2", "b"], relevance, similarity, k=2) == ["a", "b"]
    assert maximal_marginal_relevance(
        ["a", "a2", "b"], relevance, similarity, k=2, lambda_=1.0
    ) == ["a", "a2"]
    with pytest.raises(ConfigurationError):
        maximal_marginal_relevance(["a"], relevance, similarity, k=1, lambda_=1.5)
