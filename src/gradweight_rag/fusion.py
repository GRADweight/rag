"""Rangfusion (Reciprocal Rank Fusion) und Diversifizierung (MMR)."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TypeVar

from .errors import ConfigurationError

T = TypeVar("T", bound=Hashable)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[T]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
    tie_key: Callable[[T], str] = str,
) -> list[tuple[T, float]]:
    """Reciprocal Rank Fusion (Cormack, Clarke und Büttcher, SIGIR 2009).

    ``score(d) = Σ_i w_i / (k + rang_i(d))`` mit Rang ab 1. Elemente, die in
    einer Liste fehlen, erhalten dort keinen Beitrag. Wiederholungen in einer
    Liste zählen nur beim ersten Auftreten. Gleichstände werden über
    ``tie_key`` deterministisch aufgelöst.

    >>> reciprocal_rank_fusion([["a", "b"], ["b", "c"]])[0][0]
    'b'
    """
    if k < 1:
        raise ConfigurationError("RRF: k muss >= 1 sein")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings) or any(w < 0 for w in weights):
        raise ConfigurationError("RRF: ein nicht-negatives Gewicht pro Rangliste erforderlich")
    scores: dict[T, float] = {}
    for weight, ranking in zip(weights, rankings, strict=True):
        seen: set[T] = set()
        rank = 0
        for item in ranking:
            if item in seen:
                continue
            seen.add(item)
            rank += 1
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], tie_key(pair[0])))


def maximal_marginal_relevance(
    candidates: Sequence[T],
    relevance: Mapping[T, float],
    similarity: Callable[[T, T], float],
    *,
    k: int,
    lambda_: float = 0.7,
) -> list[T]:
    """Maximal Marginal Relevance (Carbonell und Goldstein, SIGIR 1998).

    Wählt schrittweise das Element mit dem höchsten Wert
    ``λ · relevanz − (1 − λ) · max ähnlichkeit zu bereits gewählten``.
    ``relevance`` sollte auf [0, 1] skaliert sein.
    """
    if not 0.0 <= lambda_ <= 1.0:
        raise ConfigurationError("MMR: lambda muss zwischen 0 und 1 liegen")
    remaining = list(candidates)
    selected: list[T] = []
    while remaining and len(selected) < k:
        best = max(
            remaining,
            key=lambda c: (
                lambda_ * relevance[c]
                - (1.0 - lambda_) * max((similarity(c, s) for s in selected), default=0.0),
                -remaining.index(c),
            ),
        )
        selected.append(best)
        remaining.remove(best)
    return selected
