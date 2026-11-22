# Changelog

Alle wesentlichen Änderungen an diesem Projekt. Format nach
[Keep a Changelog](https://keepachangelog.com/de/1.1.0/), Versionierung nach
[Semantic Versioning](https://semver.org/lang/de/).

## [2.0.0] – 2026-10-27

Vollständige Neuentwicklung. Die Version 1.0.0 hielt nicht, was sie versprach: Sie enthielt
keine Generierung mit einem Sprachmodell, setzte die Angabe `access_level` nirgends durch
(vertrauliche Abschnitte waren für jede Anfrage abrufbar), hing von einem nicht
installierbaren Paket ab, ihr README-Beispiel lief nicht, und CI führte keine Tests aus.
2.0.0 ist deshalb nicht rückwärtskompatibel.

### Hinzugefügt

- Zugriffsmodell mit Klassifizierung (öffentlich bis streng vertraulich), Gruppen,
  Benutzern und Pseudogruppe `*`; Principal als Pflichtargument jeder Suche.
- Vorfilter pro Principal vor dem Ranking, BM25-Statistik nur über die freigegebenen
  Abschnitte, Nachkontrolle jedes Treffers; Eigenschaftstests für Sicherheit und
  Nicht-Interferenz.
- Loader für Markdown, Text, HTML und PDF (Extra `pdf`) mit Zugriffsregeln aus Front
  Matter, HTML-Meta oder `acl.json`; ohne Regel wird nicht indexiert.
- Strukturbewusstes Zerlegen mit Überschriftenpfad, Seitenangaben und stabilen IDs.
- BM25 mit deutscher Normalisierung und CISTEM-Stemmer, Hashing-Einbettung für den
  Offline-Betrieb, OpenAI-kompatibler Embedding-Adapter, Reciprocal Rank Fusion, MMR,
  Reranker-Schnittstelle.
- OpenAI-kompatibler Chat-Adapter, Prompt mit Quellenpflicht und Spotlighting, strikte
  JSON-Prüfung, Beleg- und Zahlenprüfung, einheitliche Enthaltung, extraktiver Fallback.
- Optionaler pgvector-Adapter (Extra `pgvector`) mit Zugriffsfilter in SQL und optionaler
  Row Level Security.
- Zugriffsprotokoll als JSON-Zeilen ohne Fragetext.
- Evaluation mit Dev- und Holdout-Set, Retrieval-Metriken, Antwortverhalten und
  ACL-Leckage als CI-Schranke.
- CLI `gradweight-rag` (`ingest`, `query`, `eval`, `demo-corpus`) und FastAPI-Beispiel
  (Extra `api`).
- CI (Lint, Typprüfung, Tests mit Abdeckung unter Python 3.10 bis 3.13, Evaluation,
  Paketbau mit Installationstest, gitleaks, pip-audit), Dependabot, SECURITY.md,
  CONTRIBUTING.md.

### Entfernt

- Abhängigkeit von `gw-shared-lib`, doppelte Pipeline in `eval_rag.py`, Signaturliste
  gegen Prompt-Injection (Begründung in `docs/zugriffskontrolle.md`: Zugriffsschutz darf
  nicht vom Sprachmodell abhängen), ungenutzte Abhängigkeit `numpy`.

## [1.0.0] – 2026-10-20

Erste veröffentlichte Fassung (Referenzbaustein ohne Generierung und ohne durchgesetzte
Zugriffskontrolle).
