"""Misst die Suchlatenz des In-Memory-Index mit synthetischen Korpora.

Methode: Die Abschnitte des Demo-Korpus werden vervielfacht (jede Kopie mit eigener
Dokument-ID und zufällig gemischten Sätzen, fester Zufallsstartwert), dann wird pro
Grösse der Median der Laufzeit von ``HybridRetriever.search`` über die Fragen des
Dev-Sets gemessen (nach einem Aufwärmdurchlauf, Sicht des Principals im Cache).
Ausgabe als JSON mit Plattformangaben. Die Werte sind nur auf derselben Maschine
vergleichbar.

    python scripts/latenz.py --sizes 500 2000 5000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import statistics
import time
from datetime import date

from gradweight_rag import (
    Chunker,
    Document,
    HashingEmbedder,
    HybridRetriever,
    InMemoryIndex,
    load_directory,
)
from gradweight_rag.evaluation import data_dir, load_golden
from gradweight_rag.generation import split_sentences


def synthetic_documents(copies: int, seed: int = 0) -> list[Document]:
    rng = random.Random(seed)  # noqa: S311 - reproduzierbare Testdaten, keine Kryptografie
    base = load_directory(data_dir() / "korpus")
    documents = list(base)
    for i in range(1, copies):
        for doc in base:
            sentences = split_sentences(doc.text)
            rng.shuffle(sentences)
            documents.append(
                Document(
                    doc_id=f"kopie-{i}/{doc.doc_id}",
                    text="\n\n".join(sentences),
                    policy=doc.policy,
                    title=doc.title,
                    media_type="text/plain",
                )
            )
    return documents


def measure(target_chunks: int) -> dict[str, object]:
    embedder = HashingEmbedder()
    chunker = Chunker()
    base = len(chunker.split_all(load_directory(data_dir() / "korpus")))
    per_copy = len(chunker.split_all(synthetic_documents(2))) - base
    copies = 1 + max(0, math.ceil((target_chunks - base) / per_copy))
    chunks = chunker.split_all(synthetic_documents(copies))
    started = time.perf_counter()
    index = InMemoryIndex.build(chunks, embedder)
    build_seconds = time.perf_counter() - started
    retriever = HybridRetriever(index, embedder)
    golden = load_golden(data_dir() / "golden", "dev")
    timings = []
    for question in golden.questions:
        principal = golden.principal(question)
        retriever.search(question.question, principal=principal, k=8)  # Aufwärmen
        started = time.perf_counter()
        retriever.search(question.question, principal=principal, k=8)
        timings.append(time.perf_counter() - started)
    return {
        "chunks": len(chunks),
        "build_seconds": round(build_seconds, 2),
        "search_ms_median": round(statistics.median(timings) * 1000, 1),
        "search_ms_max": round(max(timings) * 1000, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[500, 2000, 5000])
    args = parser.parse_args()
    result = {
        "date": date.today().isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "results": [measure(size) for size in args.sizes],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
