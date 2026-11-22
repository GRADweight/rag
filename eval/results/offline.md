Erzeugt mit `gradweight-rag eval` (Version 2.0.0), Embedder `hashing-chargram-v1:d=1024:n=3-5`, Generator `extractive`, 13 Dokumente, 45 Abschnitte.

**Retrieval** (nur beantwortbare Fragen; relevant = Abschnitt mit dem Beleg):

| Set | Verfahren | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@5 |
|---|---|---:|---:|---:|---:|---:|
| Dev | Hybrid (RRF) | 0.80 | 1.00 | 1.00 | 0.90 | 0.76 |
| Dev | BM25 | 0.85 | 1.00 | 1.00 | 0.92 | 0.73 |
| Dev | Vektor (Hashing) | 0.70 | 0.95 | 1.00 | 0.83 | 0.79 |
| Holdout | Hybrid (RRF) | 0.67 | 0.85 | 0.89 | 0.79 | 0.67 |
| Holdout | BM25 | 0.76 | 0.80 | 0.80 | 0.80 | 0.61 |
| Holdout | Vektor (Hashing) | 0.76 | 0.85 | 0.85 | 0.83 | 0.70 |

**Antworten und Zugriffsschutz** (alle Fragen):

| Set | Fragen (beantwortbar / nicht im Korpus / gesperrt) | Entscheid korrekt | Falsch enthalten | Falsch geantwortet | Korrekt beantwortet | Zitat-Präzision | ACL-Leckagen |
|---|---|---:|---:|---:|---:|---:|---:|
| Dev | 30 (20 / 4 / 6) | 0.83 | 3 | 2 | 0.85 | 0.86 | 0 |
| Holdout | 31 (23 / 3 / 5) | 0.77 | 5 | 2 | 0.74 | 0.82 | 0 |
