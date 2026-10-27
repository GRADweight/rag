# pgvector-Adapter

Der Adapter ist optional (`pip install ".[pgvector]"` installiert psycopg 3). Er hängt
nicht vom Treiber ab, sondern erwartet eine DB-API-2.0-Verbindung mit Parameterstil
`%(name)s`.

## Schema und Abfragen

Alle SQL-Texte liegen in `src/gradweight_rag/stores/sql/`:

| Datei | Zweck |
|---|---|
| `schema.sql` | Tabelle `gw_rag_chunks`, Indizes (GIN für Volltext und Gruppen, HNSW für Vektoren) |
| `rls.sql` | optionale Row Level Security |
| `set_context.sql` | Principal transaktionslokal für die Zeilenrichtlinie setzen |
| `insert_chunk.sql`, `delete_document.sql` | Dokumente ersetzen |
| `search_dense.sql` | Vektorsuche (Kosinus-Distanz `<=>`) mit Zugriffsfilter |
| `search_fulltext.sql` | Volltextsuche (Konfiguration `german`) mit Zugriffsfilter |

Der Zugriffsfilter in beiden Suchabfragen:

```sql
WHERE c.classification <= %(clearance)s
  AND (c.allowed_groups && %(groups)s::text[] OR %(user_id)s = ANY (c.allowed_users))
```

`groups` enthält die Gruppen des Principals und die Pseudogruppe `*`. Die Volltextsuche
verknüpft die Suchbegriffe mit ODER und bewertet mit `ts_rank_cd`, das nur den Text der
jeweiligen Zeile verwendet. Beide Listen werden in Python mit Reciprocal Rank Fusion
zusammengeführt und jede Zeile wird erneut mit `is_authorized` geprüft.

## Verwendung

```python
import psycopg
from gradweight_rag import Chunker, HashingEmbedder, Principal, load_directory
from gradweight_rag.stores.pgvector import PgVectorRetriever, PgVectorStore

embedder = HashingEmbedder()
with psycopg.connect("postgresql://rag_writer@127.0.0.1:5432/rag") as conn:
    store = PgVectorStore(conn, embedder)
    store.create_schema(embedder.dimension, row_level_security=True)
    store.replace_documents(Chunker().split_all(load_directory("handbuch/")))

with psycopg.connect("postgresql://rag_reader@127.0.0.1:5432/rag") as conn:
    retriever = PgVectorRetriever(conn, embedder, set_session_context=True)
    principal = Principal.create("a.keller", groups=["mitarbeitende"], clearance="intern")
    hits = retriever.search("Wie viele Ferientage?", principal=principal, k=5)
```

`PgVectorRetriever` erfüllt dieselbe Schnittstelle wie `HybridRetriever` und kann direkt
in `RagPipeline` verwendet werden.

## Row Level Security

`rls.sql` aktiviert eine Zeilenrichtlinie für `SELECT`. Sie gilt nur für Rollen, die weder
Superuser noch Eigentümer der Tabelle sind. Empfohlen sind daher zwei Rollen: eine
schreibende (Eigentümer, für das Indexieren) und eine lesende (nur `SELECT`, für Anfragen).
Mit `set_session_context=True` setzt der Retriever den Principal per `set_config(...,
true)` transaktionslokal und beendet die Transaktion nach der Suche. Ohne gesetzten
Kontext liefert die Richtlinie keine Zeilen. Die Verbindung darf dafür nicht im
`autocommit`-Modus sein.

## Grenzen

* Mit HNSW-Index filtert PostgreSQL nach dem Index-Scan. Bei restriktiven Filtern können
  weniger Zeilen als `limit` zurückkommen. pgvector ab 0.8.0 bietet dafür
  `SET hnsw.iterative_scan = relaxed_order`. Das betrifft die Trefferzahl, nicht den Schutz.
* Die Konfidenz (`term_coverage`) wird hier ohne Dokumentfrequenzen berechnet (alle
  Suchbegriffe gleich gewichtet), weil dafür eine zusätzliche gefilterte Zählabfrage nötig
  wäre. Die Schwelle ist daher für diesen Adapter separat zu kalibrieren.
* Die Spaltenreihenfolge der SQL-Abfragen ist fest; eigene Abfragen müssen sie einhalten.

## Lokal gegen PostgreSQL testen

CI prüft den Adapter gegen eine nachgebildete DB-API-Verbindung (`tests/test_pgvector.py`).
Der Integrationstest `tests/test_pgvector_integration.py` läuft gegen ein echtes
PostgreSQL mit pgvector, wenn `GW_RAG_PG_DSN` gesetzt ist. Er löscht und erstellt die
Tabelle `gw_rag_chunks`; nie gegen eine produktive Datenbank ausführen.

Variante A, eingebettetes PostgreSQL über das Paket `pgserver` (braucht Python 3.12 oder
älter, weil `pgserver` 0.1.4 keine Wheels für 3.13 anbietet):

```bash
pip install -e ".[dev,pgvector]" pgserver
GW_RAG_PG_DSN=pgserver pytest tests/test_pgvector_integration.py
```

So wurde der Test am 26.10.2026 in einem Linux-Container ausgeführt: PostgreSQL 16.2 und
pgvector 0.6.2 aus `pgserver` 0.1.4, psycopg 3.3.6, Python 3.12; alle drei Tests bestanden
(Zugriffsfilter entspricht `is_authorized` für alle Principals des Goldsets, feindliche
Werte bleiben Parameter, Row Level Security filtert auch Abfragen ohne `WHERE`).

Variante B, Container (nicht vom Autor ausgeführt, da im Container kein Docker-Daemon
verfügbar war; Image-Tag gemäss pgvector-Dokumentation):

```bash
export PGPASSWORD="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
docker run --rm -d --name gw-rag-pg -p 127.0.0.1:5432:5432 \
  -e POSTGRES_PASSWORD="$PGPASSWORD" pgvector/pgvector:0.8.1-pg17
GW_RAG_PG_DSN="postgresql://postgres:$PGPASSWORD@127.0.0.1:5432/postgres" \
  pytest tests/test_pgvector_integration.py
```
