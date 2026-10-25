# GRADweight — RAG (Referenz-Baustein)

RAG-Referenzbaustein mit **vier lauffähigen Schichten**, betreibbar mit
**nur** einem Modell lokal (`Ollama`, 1B–8B) — keine Cloud-Datenübertragung,
DSG- und SOVERAE-konform. `numpy` ist die einzige externe Abhängigkeit;
`requests` ist optional.

Ein Prototyp ist ein Repo. Dieser ist **nicht** der RAG-Chatbot (Produkt 1
des ai-prototypen-katalog) — er ist der **Baustein**, aus dem dieser und
weitere Produkte gebaut werden. Die Schichten sind bewusst eigenständig,
damit sie in jeder Anwendung laufen.

## Für wen

**KMU mit eigenen Dokumenten** (Rechnungen, Verträge, Handbücher) — für
Teams, die ihre eigenen Daten lokal abfragen wollen, **ohne** sie in die
Cloud zu schicken (DSG-/Sovereign-Kompromittierung).  Ein lauffähiger
Baustein, kein fertiger Chatbot — aus ihm werden die RAG-Produkte gebaut.

## Die vier Schichten

| # | Schicht | File | Was es leistet |
|---|---|---|---|
| 1 | **Retrieve** | `rag/retrieve.py` | `cosine_similarity` + Ollama embedding (`nomic-embed-text` 768-dim). Chunk-Gedächtnis mit `source` und `access_level`-Metadaten. Mehrere Quellsysteme (ein `Chunk` pro Quelle). |
| 2 | **Guard** | `rag/guard.py` | Signatur-Erkennung (INJECTION_SIGNATURES, 8 Kategorien), pluggbares Judge-Interface. Fail-closed. Optional: `LLMJudge` für semantische Varianten. |
| 3 | **Answer** | `rag/pipeline.py` | `RAGPipeline`: retrieve → guard → LLM-Answer mit `source`-Zitat und `confidence`. Unter Schwellwert: „Ich weiss es nicht" statt Halluzination. |
| 4 | **Eval** | `rag/eval_rag.py` | Regression-Gate gegen ein Bench-Korpus, wie Guard-Bench in `guardrails`; `assertion` pro Case, `threshold` pro Kategorie. CI-gate-klar. |

## Lauffähig, kein Framework

```bash
# 1. Modell (einmalig)
ollama pull nomic-embed-text       # 768-dim Embedding, ~270 MB
ollama pull llama3.2:3b            # oder qwen2.5:3b, mistral:7b

# 2. Paket
pip install -e .

# 3. Nutzung
from gradweight_rag import RAGPipeline, ollama_embed, retrieve
pipe = RAGPipeline(rag_embed=ollama_embed, llm_call=my_llm_caller)
result = pipe.run("Wie viele Ferientage habe ich im ersten Dienstjahr?",
                  chunks=corpus_chunks)
print(result.answer, result.confidence, result.source)
# → "5.5 Tage / bei >20 MA im ersten Dienstjahr, s. Reglement §12"
#   confidence: 0.87, source: "handbuch.pdf §12"
#
# Unter Schwellwert → "Ich kann diese Frage nicht beantworten."
# (kein Halluzinieren)
```

## Was nicht in diesem Repo liegt (Ehrliche Grenzen)

- Kein Vectorstore-Integration (Qdrant/pgvector) — die retrieve-Schicht
  ist eine In-Memory-Suche; der Vectorstore ist Aufgabe des
  `platforms`-Repo (Blaupause `stack/minimal/`).
- Kein Frontend / Chat-UI — das ist der `gw-rag-chatbot`-Prototyp
  (FastAPI + Streamlit, in `internal-kb/katalog/ai-prototypen-katalog.md`
  Nr. 1 spezifiziert).
- Kein Multi-Tenant-Support jenseits von `access_level`-Metadaten auf
  den Chunks — das wird im Vectorstore-Modul implementiert.
- Kein Auth / OAuth — das ist `gw-shared-lib/auth_helpers.py`
  (MSAL für Microsoft-Identitäten).

## Konventionen

- **Sprache**: Schweizer Hochdeutsch, «ss», keine Gedankenstriche —
  auch in Commits und Code-Kommentaren.
- **Secrets**: ausschliesslich via `os.environ`, nie in Dateien oder
  Logs. `.env` ist nie zu lesen.
- **Branch-Modell**: `main` = Approved State; Änderungen nur via
  Squash-PR nach Gründer-Freigabe. `agent/<slug>` = laufende
  Agent-Arbeit, `feature/<auftrag>-<slug>` = scoping Extension.
- **Keine Cloud-Abhängigkeit** — alle Daten lokal. `Ollama` ist
  Voraussetzung, nicht Option.

## Verweise

- `guardrails` — die Signatur-Liste ist aus `guardrails`
  übernommen (v1.4.0), siehe dort für den vollen Guard-Bench.
- `platforms/stack/minimal/` — der 4-Baustein-Ministack, der
  `rag` + `guardrails` + `Ollama` + `LitELLM` + `Open-WebUI` kombiniert.
- `internal-kb/katalog/ai-prototypen-katalog.md` Nr. 1 — der
  RAG-Chatbot (das Produkt, das auf diesem Baustein aufgebaut wird).

**Kontakt:** edin@gradweight.ch · gradweight.ch


---
> **Pruefen vor Public:** `SICHERHEIT_UND_GRENZEN.md` — Bekannte Fehler, Haftung, Lizenz-Erklaerung (ein Satz je Repo).
