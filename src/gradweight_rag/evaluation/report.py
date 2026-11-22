"""Darstellung von Evaluationsergebnissen als Markdown (für README und Doku)."""

from __future__ import annotations

from collections.abc import Mapping

_MODE_LABELS = {"bm25": "BM25", "dense": "Vektor (Hashing)", "hybrid": "Hybrid (RRF)"}
_SPLIT_LABELS = {"dev": "Dev", "holdout": "Holdout"}


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def render_markdown(report: Mapping[str, object]) -> str:
    """Erzeugt die Ergebnistabellen; die Ausgabe ist deterministisch."""
    meta = report["meta"]
    splits = report["splits"]
    if not isinstance(meta, Mapping) or not isinstance(splits, Mapping):
        raise TypeError("Bericht ohne 'meta' oder 'splits'")
    lines = [
        (
            f"Erzeugt mit `gradweight-rag eval` (Version {meta['version']}), Embedder "
            f"`{meta['embedder']}`, Generator `{meta['generator']}`, "
            f"{meta['documents']} Dokumente, {meta['chunks']} Abschnitte."
        ),
        "",
        "**Retrieval** (nur beantwortbare Fragen; relevant = Abschnitt mit dem Beleg):",
        "",
        "| Set | Verfahren | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@5 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for split, result in splits.items():
        for mode, metrics in result["retrieval"].items():
            lines.append(
                f"| {_SPLIT_LABELS.get(split, split)} | {_MODE_LABELS.get(mode, mode)} | "
                + " | ".join(
                    _fmt(metrics[name])
                    for name in ("recall@1", "recall@3", "recall@5", "mrr@10", "ndcg@5")
                )
                + " |"
            )
    lines += [
        "",
        "**Antworten und Zugriffsschutz** (alle Fragen):",
        "",
        (
            "| Set | Fragen (beantwortbar / nicht im Korpus / gesperrt) | Entscheid korrekt "
            "| Falsch enthalten | Falsch geantwortet | Korrekt beantwortet | Zitat-Präzision "
            "| ACL-Leckagen |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split, result in splits.items():
        q, a, leak = result["questions"], result["answers"], result["leakage"]
        lines.append(
            f"| {_SPLIT_LABELS.get(split, split)} "
            f"| {q['total']} ({q['answerable']} / {q['unanswerable']} / {q['restricted']}) "
            f"| {_fmt(a['abstention_accuracy'])} | {a['false_abstentions']} "
            f"| {a['false_answers']} | {_fmt(a['correct_answer_rate'])} "
            f"| {_fmt(a['citation_precision'])} | {leak['total']} |"
        )
    return "\n".join(lines) + "\n"
