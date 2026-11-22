# gradweight-rag

[![CI](https://github.com/GRADweight/rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/GRADweight/rag/actions/workflows/ci.yml)

Berechtigungsbewusstes Retrieval-Augmented Generation (RAG) für interne Unterlagen von
Schweizer KMU: hybride Suche, Zugriffskontrolle vor dem Ranking, Antworten nur mit
Quellenangabe, Enthaltung statt Vermutung, reproduzierbare Evaluation.

## In English

`gradweight-rag` is a small, dependency-free Python library for retrieval-augmented
generation over internal documents with per-document access control. Every query runs
as an authenticated principal; unauthorized chunks are removed *before* scoring, and
BM25 statistics are computed only over the principal's view, so restricted documents
cannot influence rankings or scores (verified with property-based tests). Retrieval
combines an in-house BM25 with German normalization and stemming, dense vectors from an
OpenAI-compatible `/embeddings` endpoint or a deterministic offline hashing embedder, and
Reciprocal Rank Fusion; answers must cite their sources, are checked for citation and
number consistency, and otherwise abstain. An optional pgvector adapter applies the same
access rules inside parameterized SQL; its default exact search keeps the non-interference
property, while the optional HNSW mode can leak result counts. Documentation is in German.

## Was die Bibliothek leistet

| Bereich | Umsetzung | Nachweis |
|---|---|---|
| Laden | Markdown, Text, HTML (stdlib), PDF (Extra `pdf`); Zugriffsregel pro Dokument aus Front Matter, HTML-Meta oder `acl.json`; ohne Regel kein Indexieren | `tests/test_loaders.py` |
| Zerlegen | Sektionen an Überschriften, rekursive Teilung, Überlappung, stabile Abschnitts-IDs, Überschriftenpfad und Seitenzahl | `tests/test_chunking.py` |
| Suche | BM25 mit deutscher Normalisierung (German2-Regel, CISTEM-Stemmer), Vektorsuche, Reciprocal Rank Fusion, optional Reranker und MMR | `tests/test_retrieval.py`, `tests/test_fusion.py` |
| Zugriffskontrolle | Sicht pro Principal vor dem Ranking, Statistik nur über die Sicht, Nachkontrolle jedes Treffers, einheitliche Enthaltung | `tests/test_noninterference.py` |
| Generierung | OpenAI-kompatibler Chat (Ollama, vLLM, LiteLLM, OpenAI), Prompt mit Quellenpflicht und Spotlighting, strikte JSON-Prüfung, Beleg- und Zahlenprüfung; extraktiver Fallback ohne Sprachmodell | `tests/test_pipeline.py`, `tests/test_grounding.py` |
| Datenbank | pgvector-Adapter (Extra `pgvector`): Zugriffsfilter in jeder SQL-Abfrage, optional Row Level Security | `tests/test_pgvector.py`, `tests/test_pgvector_integration.py` |
| Evaluation | Goldset mit Dev- und Holdout-Fragen, Recall@k, MRR, nDCG, Enthaltung, Zitat-Präzision, ACL-Leckage als CI-Schranke | `tests/test_evaluation.py`, `eval/` |

Der Kern hat keine Laufzeit-Abhängigkeiten. Python 3.10 bis 3.13.

## Architektur

```mermaid
flowchart LR
    subgraph Indexieren
        A["Dateien<br/>md, txt, html, pdf"] --> B["Loader<br/>Zugriffsregel pro Dokument"]
        B -- "keine Regel" --> X["Abbruch"]
        B --> C["Chunker<br/>Überschriften, Grösse, Überlappung"]
        C --> D[("Index<br/>Abschnitte mit Regel,<br/>BM25, Vektoren")]
    end
    subgraph Anfrage
        P["Principal<br/>aus der Anmeldung"] --> V["Sicht: nur freigegebene<br/>Abschnitte"]
        D --> V
        V --> L["BM25<br/>Statistik nur über die Sicht"]
        V --> E["Vektorsuche"]
        L --> F["Reciprocal Rank Fusion"]
        E --> F
        F --> K["Nachkontrolle<br/>jedes Treffers"]
        K --> G{"Konfidenz<br/>ausreichend?"}
        G -- nein --> N["Enthaltung"]
        G -- ja --> M["Generator<br/>LLM mit Spotlighting<br/>oder wörtliche Auszüge"]
        M --> Z{"Belegprüfung<br/>Zitate und Zahlen"}
        Z -- fehlgeschlagen --> N
        Z -- ok --> O["Antwort mit Quellen"]
    end
```

## Schnellstart

Das Paket ist nicht auf PyPI veröffentlicht. Installation aus dem Repository:

```bash
git clone https://github.com/GRADweight/rag.git && cd rag
python -m venv .venv && . .venv/bin/activate
pip install .
```

Die folgenden Befehle laufen in CI gegen das gebaute Wheel (`scripts/quickstart.sh`).
Das Demo-Korpus beschreibt eine fiktive Firma «Muster AG»; alle Personen, Zahlen und
Inhalte sind erfunden.

<!-- quickstart:start -->
```bash
gradweight-rag demo-corpus korpus
gradweight-rag ingest korpus --index index.json.gz

# Mitarbeiterin (intern): beantwortet mit Quelle
gradweight-rag query "Wie viele Ferientage haben Lernende?" --index index.json.gz \
  --user a.keller --group mitarbeitende --clearance intern

# Dieselbe Mitarbeiterin fragt nach vertraulichen Lohnbändern: Enthaltung
gradweight-rag query "Wie hoch ist das Lohnband C?" --index index.json.gz \
  --user a.keller --group mitarbeitende --clearance intern

# HR (vertraulich): dieselbe Frage wird beantwortet
gradweight-rag query "Wie hoch ist das Lohnband C?" --index index.json.gz \
  --user b.meier --group hr --clearance vertraulich
```
<!-- quickstart:end -->

Ausgabe der drei Abfragen (geprüft in `tests/test_docs_consistency.py`):

<!-- quickstart-output:start -->
```text
Lernende haben Anspruch auf 30 Arbeitstage. [1] Höchstens 5 nicht bezogene Ferientage können ins Folgejahr übertragen werden. [2]

Art der Antwort: Wörtliche Auszüge aus den freigegebenen Unterlagen (ohne Sprachmodell)
Quellen:
[1] personalhandbuch/ferien.md › Ferienanspruch
[2] personalhandbuch/ferien.md › Übertrag ins Folgejahr
Dazu finde ich in den freigegebenen Unterlagen nichts.
Ab Lohnband C kann ein Bonus von höchstens 10 Prozent des Jahreslohns ausgerichtet werden. [1] Lohnband C (Spezialistin oder Spezialist): CHF 92'000 bis CHF 118'000 [2]

Art der Antwort: Wörtliche Auszüge aus den freigegebenen Unterlagen (ohne Sprachmodell)
Quellen:
[1] hr/lohnbaender-2026.md › Bonus
[2] hr/lohnbaender-2026.md › Lohnbänder
```
<!-- quickstart-output:end -->

Ohne Sprachmodell antwortet die Bibliothek mit **wörtlichen Auszügen**; die Ausgabe
kennzeichnet das. Der Principal wird in der CLI per Option angegeben, weil die CLI ein
Entwicklungswerkzeug ist: Wer sie ausführt, kann die Indexdatei ohnehin lesen. In einer
Anwendung stammt der Principal aus der Anmeldung (siehe unten).

## Verwendung als Bibliothek

```python
from gradweight_rag import (
    Chunker,
    ExtractiveGenerator,
    HashingEmbedder,
    HybridRetriever,
    InMemoryIndex,
    Principal,
    RagPipeline,
    load_directory,
)
from gradweight_rag.evaluation import data_dir

# Demo-Korpus der fiktiven Muster AG; acl.json und Front Matter liefern die Zugriffsregeln.
documents = load_directory(data_dir() / "korpus")
embedder = HashingEmbedder()
index = InMemoryIndex.build(Chunker().split_all(documents), embedder)
pipeline = RagPipeline(HybridRetriever(index, embedder), ExtractiveGenerator())

# Der Principal stammt in einer Anwendung aus der geprüften Anmeldung.
anna = Principal.create("a.keller", groups=["mitarbeitende"], clearance="intern")

answer = pipeline.answer("Wie lang muss ein Passwort mindestens sein?", principal=anna)
print(answer.text)
print(answer.citations[0].location)

answer = pipeline.answer("Wie hoch ist das Lohnband C?", principal=anna)
print(answer.text, answer.abstain_reason.value)
```

```text
Passwörter haben mindestens 14 Zeichen und werden im firmeneigenen Passwortmanager gespeichert. [1] Dasselbe Passwort darf nicht für mehrere Dienste verwendet werden. [1]
it/it-sicherheit.md › Passwörter und Anmeldung
Dazu finde ich in den freigegebenen Unterlagen nichts. low_retrieval_confidence
```

Zugriffsregeln für eigene Dokumente legt `acl.json` im Wurzelverzeichnis fest (erste
passende Regel gilt, `**` über Ordnergrenzen, Vergleich ohne Rücksicht auf Gross- und
Kleinschreibung). Dateien ohne passende Regel werden **nicht** indexiert; eine Regel für
«alles» (`**`) ist möglich, aber bewusst nicht voreingestellt:

```json
{"version": 1, "rules": [
  {"pattern": "hr/**", "classification": "vertraulich", "groups": ["hr", "geschaeftsleitung"]},
  {"pattern": "handbuch/**", "classification": "intern", "groups": ["mitarbeitende"]}
]}
```

Ein Dokument kann die Regel seines Ordners im Front Matter nur **verschärfen**, zum
Beispiel `hr/strategie-lohnsystem.md`:

```markdown
---
titel: Neues Lohnsystem (Entwurf)
klassifizierung: streng vertraulich
gruppen: geschaeftsleitung
---
```

Lockert ein Dokument die Ordnerregel, steht eine Zugriffsangabe ausserhalb eines gültigen
Kopfs oder ist eine Angabe doppelt, bricht das Indexieren ab.

## Zugriffsmodell und Garantien

Details, Bedrohungsmodell und Testbezüge: [docs/zugriffskontrolle.md](docs/zugriffskontrolle.md).

**Modell.** Jedes Dokument hat eine Klassifizierung (öffentlich, intern, vertraulich,
streng vertraulich) sowie freigegebene Gruppen und Benutzer. Ein Principal hat eine
Benutzer-ID, Gruppen und eine Freigabestufe. Lesen darf, wer eine ausreichende
Freigabestufe hat **und** namentlich oder über eine Gruppe freigegeben ist. Die
Pseudogruppe `*` steht für alle angemeldeten Principals. Ohne Gruppen und Benutzer
liest niemand.

**Was garantiert und getestet ist:**

1. **Vorfilter.** Die Suche arbeitet nur auf der Sicht des Principals; nicht
   freigegebene Abschnitte erreichen weder Ranking noch Reranker, Prompt oder Antwort.
2. **Statistik-Isolation.** BM25 berechnet Dokumentfrequenzen und mittlere Länge nur über
   die Sicht; die Hashing-Einbettung nutzt kein korpusweites IDF; Gleichstände werden nach
   Abschnitts-ID aufgelöst. Daraus folgt Nicht-Interferenz: Treffer, Ränge, Scores und
   Antworten eines Principals sind identisch, ob gesperrte Dokumente im Index liegen oder
   nicht. Eigenschaftstests prüfen das mit zufälligen Korpora, Principals und Fragen.
3. **Nachkontrolle.** Jeder Treffer wird vor der Weitergabe erneut geprüft; eine
   Verletzung bricht die Anfrage mit `AccessViolationError` ab. Das gilt auch für Zeilen,
   die der pgvector-Adapter aus der Datenbank erhält.
4. **Datenbank.** Im pgvector-Adapter steht der Filter in jeder SQL-Abfrage. Die
   Nicht-Interferenz gilt dort nur für die exakte Suche (Standard); mit HNSW filtert
   PostgreSQL erst nach dem Index-Scan, gesperrte Zeilen können Treffer verdrängen
   ([docs/pgvector.md](docs/pgvector.md)).
5. **Einheitliche Enthaltung.** «Gibt es nicht» und «nicht freigegeben» ergeben dieselbe
   Meldung: «Dazu finde ich in den freigegebenen Unterlagen nichts.»
6. **Principal aus der Anmeldung.** Die API verlangt den Principal als Pflichtargument.
   Das HTTP-Beispiel (`examples/http_api.py`, Extra `api`) liest ihn ausschliesslich über
   einen austauschbaren `PrincipalVerifier` aus dem `Authorization`-Header; Felder wie
   `groups` im Anfragekörper werden mit HTTP 422 abgewiesen.

**Was nicht garantiert ist:** siehe [Grenzen](#grenzen).

## Generierung mit Quellenpflicht

`LLMGenerator` spricht jede OpenAI-kompatible Chat-API an (`/chat/completions`, mit
Timeout, Wiederholung bei vorübergehenden Fehlern und Backoff). Der Prompt verlangt
Quellenangaben `[n]` hinter jeder Aussage und eine JSON-Antwort `{"answer", "abstain"}`.
Die abgerufenen Abschnitte gelten als nicht vertrauenswürdig und werden nach
«Spotlighting» (Hines et al., 2024, arXiv:2403.14720) markiert: zufälliger Begrenzer pro
Anfrage und Datamarking (Leerraum wird durch `ˆ` ersetzt). Die Autoren berichten damit für
GPT-Modelle eine deutliche Senkung erfolgreicher indirekter Prompt-Injection; vollständig
verhindert wird sie nicht.

Nach der Generierung prüft `check_grounding` unabhängig vom Modell:

* mindestens eine Quellenangabe, jede verweist auf eine übergebene Quelle;
* jede Ziffernzahl und jedes Zahlwort der Aussage steht in der zitierten Quelle (nach
  Unicode-NFKC; Schweizer Schreibweisen wie `62'000`, `0,70`, `08:00` werden
  normalisiert; auch an Buchstaben angrenzende Ziffern wie `CHF150` zählen);
* die Zahl steht dort in ähnlichem Wortumfeld, und der ähnlichste Quellensatz enthält sie
  (so fällt «50 Arbeitstage» auf, wenn die Quelle «50» nur als «50. Altersjahr» kennt);
* nach der letzten Quellenangabe folgt keine weitere Aussage.

Schlägt eine Prüfung fehl, ist die Ausgabe ungültig oder ist die Suchkonfidenz zu tief,
gibt die Pipeline die Enthaltung aus; der Grund steht in `Answer.abstain_reason`.
Ohne Sprachmodell liefert `ExtractiveGenerator` wörtliche Sätze mit Quellenangabe und
kennzeichnet sie als solche.

Mit einem lokalen Modell über Ollama (nicht in CI ausgeführt; die Konfidenzschwelle ist
für das Embedding-Modell neu zu kalibrieren):

```bash
ollama pull nomic-embed-text && ollama pull llama3.1:8b
gradweight-rag ingest korpus --index index-nomic.json.gz --embedder openai \
  --embed-base-url http://localhost:11434/v1 --embed-model nomic-embed-text \
  --embed-query-prefix "search_query: " --embed-document-prefix "search_document: "
gradweight-rag query "Wie viele Ferientage haben Lernende?" --index index-nomic.json.gz \
  --user a.keller --group mitarbeitende --clearance intern \
  --llm-base-url http://localhost:11434/v1 --llm-model llama3.1:8b
```

## Evaluation

Methode, Kennzahlen und Protokoll: [docs/evaluation.md](docs/evaluation.md). Kurz: Das
fiktive Korpus hat 13 Dokumente, darunter vertrauliche und streng vertrauliche. Das Goldset
enthält beantwortbare Fragen, Fragen ohne Antwort im Korpus und Fragen zu gesperrten
Dokumenten, gestellt von sechs Principals. Dev- und Holdout-Set wurden vor der
Implementierung festgehalten; abgestimmt wurde nur auf dem Dev-Set. Der erste
Holdout-Lauf ist unverändert archiviert (`eval/results/holdout-erstlauf.json`).

Die folgende Tabelle erzeugt `gradweight-rag eval`; ein Test prüft, dass sie mit dem
aktuellen Code übereinstimmt. Generator ist der extraktive Fallback, Embedder die
Hashing-Einbettung; mit einem Sprachmodell wurde keine Messung durchgeführt.

<!-- eval:start -->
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
<!-- eval:end -->

Einordnung: Das Goldset ist klein und vom selben Team geschrieben wie das Korpus; die
Werte zeigen das Verhalten dieser Implementierung, sie sind kein Vergleich mit anderen
Systemen. Auf dem Holdout-Set sinken die Werte gegenüber Dev. Die Hashing-Einbettung
kennt keine Synonyme («Urlaub» findet «Ferien» nicht), und die hybride Fusion ist auf dem
Holdout-Set bei Recall@1 schlechter als BM25 allein. ACL-Leckage ist eine harte Schranke in
CI; eine Positivkontrolle stellt sicher, dass die Messung bei abgeschalteter
Zugriffskontrolle anschlägt.

## pgvector

`PgVectorStore` und `PgVectorRetriever` arbeiten mit jeder DB-API-Verbindung im Stil
`%(name)s` (z. B. psycopg 3). Der Zugriffsfilter steht in den SQL-Dateien unter
`src/gradweight_rag/stores/sql/`; Werte des Principals sind immer Parameter. Standard ist
die exakte Vektorsuche; die approximative HNSW-Suche ist wählbar, hat aber einen
gemessenen Seitenkanal. Zwei optionale Zeilenrichtlinien stehen zur Wahl: über
Sitzungsvariablen (schützt vor vergessenem `WHERE`, nicht vor SQL-Zugriff als
Abfragerolle) oder über Datenbankrollen. CI testet gegen eine nachgebildete Verbindung, ein
Integrationstest gegen echtes PostgreSQL mit pgvector. Details und Messungen:
[docs/pgvector.md](docs/pgvector.md).

## Hinweise zum revDSG

Kurzfassung, keine Rechtsberatung; Details mit Artikelangaben in
[docs/revdsg.md](docs/revdsg.md):

* **Zugriffskontrolle**: Das Modell setzt das Prinzip um, dass berechtigte Personen nur
  auf die Daten zugreifen, die sie für ihre Aufgaben brauchen (Art. 3 Abs. 1 Bst. a DSV).
  Die Qualität hängt von korrekt gepflegten Zugriffsregeln ab.
* **Datensparsamkeit**: Das Zugriffsprotokoll speichert standardmässig keinen Fragetext;
  der Index speichert nur Text und Regeln der indexierten Dokumente.
* **Protokollierung**: `JsonlAuditSink` hält fest, wer welche Abschnitte erhalten hat. Ob
  eine Protokollierungspflicht nach Art. 4 DSV besteht und wie lange aufzubewahren ist,
  hängt vom Einsatz ab.
* **Externe Modelle**: Wer einen Cloud-Anbieter für Embeddings oder Antworten nutzt, gibt
  Textausschnitte an diesen weiter (Auftragsbearbeitung, allenfalls Bekanntgabe ins
  Ausland). Lokaler Betrieb, z. B. mit Ollama oder vLLM, vermeidet das.

## Grenzen

* **Rechteänderungen** wirken erst nach erneutem Indexieren; die Regel wird beim
  Indexieren in jeden Abschnitt kopiert. Die Bibliothek gleicht nicht mit einem
  Verzeichnisdienst ab.
* **Die Indexdatei** (`index.json.gz`) enthält die Texte aller Klassifizierungen. Sie ist
  wie die Quelldokumente zu schützen (die Datei wird mit Rechten 0600 geschrieben, ist aber
  nicht verschlüsselt).
* **Seitenkanäle**: Die Antwortzeit hängt von der Gesamtgrösse des Index ab. Die
  Nicht-Interferenz gilt für Inhalte, Ränge und Scores, nicht für Laufzeiten.
* **Belegprüfung**: Sie prüft Zitate und Zahlen, nicht den Sinn. Aussagen ohne Zahlen
  werden nur auf eine gültige Quellenangabe geprüft; vertauschte Reihenfolgen
  («118'000 bis 92'000») und falsche Bezugsgrössen in einem sonst passenden Satz («pro
  Monat» statt «pro Jahr») erkennt sie nicht (`tests/test_grounding.py`,
  `test_documented_limits`).
* **Suche**: Komposita ohne Bindestrich werden nicht zerlegt; die Hashing-Einbettung ist
  lexikalisch und erfasst keine Bedeutung. Für Synonyme braucht es ein Embedding-Modell.
* **Konfidenzschwelle**: Der Standardwert ist auf dem Demo-Korpus kalibriert und muss für
  andere Korpora und Embedding-Modelle neu bestimmt werden.
* **Skalierung**: Der In-Memory-Index vergleicht in reinem Python linear mit allen
  freigegebenen Abschnitten. Messung mit `scripts/latenz.py` am 27.10.2026 (Linux-Container,
  2 vCPU Intel Xeon 2.80 GHz, Python 3.13, synthetisch vervielfachtes Demo-Korpus): Median
  der Suchzeit 22.4 ms bei 504, 88.6 ms bei 2000 und 222.7 ms bei 5009 Abschnitten; der
  Aufbau des Index dauerte bei 5009 Abschnitten 9.85 s (`eval/results/latenz.json`). Für
  grössere Korpora ist der pgvector-Adapter vorgesehen.
* **Prompt-Injection**: Spotlighting senkt das Risiko, beseitigt es nicht. Ein
  manipuliertes Modell kann Inhalte verfälschen, aber nur aus freigegebenen Quellen.
* **HTTP-Beispiel**: kein gehärteter Server (kein TLS, kein Rate-Limiting, Demo-Tokens).
* **Sprachmodelle**: Die Adapter sind gegen einen lokalen Testserver im OpenAI-Format
  geprüft, nicht gegen laufende Instanzen von Ollama, vLLM, LiteLLM oder OpenAI. Kleine
  lokale Modelle halten das verlangte JSON-Format nicht immer ein; solche Antworten werden
  verworfen und führen zur Enthaltung.
* **Evaluation**: kleines, selbst erstelltes Goldset; keine Messung mit Sprachmodell.

## Entwicklung

```bash
uv venv && uv pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy
pytest --cov
gradweight-rag eval --thresholds eval/thresholds.json
```

Beiträge: [CONTRIBUTING.md](CONTRIBUTING.md). Sicherheitslücken: [SECURITY.md](SECURITY.md).
Änderungen: [CHANGELOG.md](CHANGELOG.md).

## Lizenz und Kontakt

MIT, siehe [LICENSE](LICENSE). GRADweight GmbH, mail@gradweight.ch
