# pgvector-Adapter

Der Adapter ist optional (`pip install ".[pgvector]"` installiert psycopg 3). Er hängt
nicht vom Treiber ab, sondern erwartet eine DB-API-2.0-Verbindung mit Parameterstil
`%(name)s`.

## Schema und Abfragen

Alle SQL-Texte liegen in `src/gradweight_rag/stores/sql/`:

| Datei | Zweck |
|---|---|
| `schema.sql` | Tabelle `gw_rag_chunks`, Indizes (GIN für Volltext und Gruppen, HNSW für Vektoren) |
| `search_dense_exact.sql` | exakte Vektorsuche mit Zugriffsfilter (Standard) |
| `search_dense.sql` | approximative Vektorsuche über HNSW mit Zugriffsfilter |
| `approximate_search.sql`, `iterative_scan.sql` | Einstellungen für die approximative Suche |
| `search_fulltext.sql` | Volltextsuche (Konfiguration `german`) mit Zugriffsfilter |
| `rls.sql`, `set_context.sql` | Zeilenrichtlinie über Sitzungsvariablen |
| `rls_roles.sql` | Zeilenrichtlinie über Datenbankrollen |
| `insert_chunk.sql`, `delete_document.sql` | Dokumente ersetzen |

Der Zugriffsfilter in allen Suchabfragen:

```sql
WHERE c.classification <= %(clearance)s
  AND (c.allowed_groups && %(groups)s::text[] OR %(user_id)s = ANY (c.allowed_users))
```

`groups` enthält die Gruppen des Principals und die Pseudogruppe `*`. Die Volltextsuche
verknüpft die Suchbegriffe mit ODER und bewertet mit `ts_rank_cd`, das nur den Text der
jeweiligen Zeile verwendet. Beide Listen werden in Python mit Reciprocal Rank Fusion
zusammengeführt, und jede Zeile wird erneut mit `is_authorized` geprüft.

## Suchstrategie: exakt (Standard) oder approximativ

**Exakt** (`search_strategy="exact"`): Die Vektorabfrage sortiert nach `score DESC,
chunk_id`. Diese Sortierung kann der HNSW-Index nicht liefern; PostgreSQL wendet daher
immer zuerst den Zugriffsfilter an und sortiert die freigegebenen Zeilen exakt, auch wenn
der Planer den Index bevorzugen würde (geprüft mit `enable_seqscan = off`). Treffer, Ränge
und Scores sind dann identisch, ob gesperrte Zeilen in der Tabelle liegen oder nicht
(`test_exact_search_is_not_influenced_by_restricted_rows`). Der Aufwand wächst linear mit
der Zahl der freigegebenen Zeilen.

**Approximativ** (`search_strategy="approximate"`): Die Abfrage nutzt den HNSW-Index, und
PostgreSQL filtert erst nach dem Index-Scan. Liegen gesperrte Zeilen näher an der Anfrage
als freigegebene, verdrängen sie diese aus der Kandidatenliste. Gemessen mit 200
gesperrten Beinahe-Duplikaten einer Frage und erzwungenem Index: 0 statt 50 freigegebene
Zeilen für eine Mitarbeiterin (`hnsw.ef_search = 50`). Die Trefferzahl hängt damit von
gesperrten Inhalten ab: ein Seitenkanal und eine Lücke in der Erreichbarkeit. Das gilt
auch für gelöschte Zeilen, solange sie nicht per `VACUUM` aus dem Index entfernt sind.
`iterative_scan=True` (Standard bei dieser Strategie, pgvector ab 0.8.0) setzt
`hnsw.iterative_scan = strict_order`: Der Scan läuft weiter, bis genügend Zeilen den Filter
passieren. Im selben Versuch lieferte das wieder alle Zeilen; die Suche bleibt aber durch
`hnsw.max_scan_tuples` begrenzt und ist daher keine Garantie. Diese Strategie nur wählen,
wenn der Seitenkanal für den Einsatz vertretbar ist.

Die Nicht-Interferenz-Aussage der Bibliothek gilt für den In-Memory-Index und für diesen
Adapter mit exakter Suche, nicht für die approximative.

## Zeilenrichtlinien (Row Level Security)

Beide Richtlinien gelten nur für Rollen, die weder Superuser noch Eigentümer der Tabelle
sind. Für das Indexieren ist eine eigene, schreibende Rolle vorgesehen.

**Sitzungsvariablen** (`create_schema(..., rls="session")`, `rls.sql`): Der Retriever setzt
mit `set_session_context=True` den Principal per `set_config(..., true)` transaktionslokal;
ohne Kontext liefert die Richtlinie keine Zeilen. Das schützt vor einem vergessenen oder
falschen `WHERE` im Anwendungscode. Es schützt **nicht** vor jemandem mit SQL-Zugriff als
Abfragerolle (etwa über gestohlene Zugangsdaten der Anwendung): Diese Rolle kann die
Variablen selbst setzen und dann zum Beispiel streng vertrauliche Zeilen lesen
(`test_session_policy_does_not_protect_against_sql_access_as_reader`).

**Datenbankrollen** (`rls="roles"`, `rls_roles.sql`): Die Richtlinie leitet Freigabestufe und
Gruppen aus Rollenmitgliedschaften ab: `gw_rag_clearance_0` bis `gw_rag_clearance_3`
(höhere Stufen sind Mitglied der tieferen), `gw_rag_group_<gruppe>` je Gruppe und eine
Anmelderolle pro Benutzer mit dem Namen der Benutzer-ID. Sitzungsvariablen haben keinen
Einfluss, und eine Rolle kann sich nicht selbst in fremde Rollen aufnehmen
(`test_role_based_policy_resists_self_set_context`). Das schützt nur, wenn sich jeder
Benutzer mit eigenen Zugangsdaten bei der Datenbank anmeldet (zum Beispiel über Kerberos
oder LDAP in `pg_hba.conf`). Meldet sich die Anwendung mit einer Rolle an, die alle
Benutzerrollen annehmen darf, ist der Schutz wieder so stark wie die Anwendung.

## Verwendung

```python
import psycopg
from gradweight_rag import Chunker, HashingEmbedder, Principal, load_directory
from gradweight_rag.stores.pgvector import PgVectorRetriever, PgVectorStore

embedder = HashingEmbedder()
with psycopg.connect("postgresql://rag_writer@127.0.0.1:5432/rag") as conn:
    store = PgVectorStore(conn, embedder)
    store.create_schema(embedder.dimension, rls="session")
    store.replace_documents(Chunker().split_all(load_directory("handbuch/")))

with psycopg.connect("postgresql://rag_reader@127.0.0.1:5432/rag") as conn:
    retriever = PgVectorRetriever(conn, embedder, set_session_context=True)
    principal = Principal.create("a.keller", groups=["mitarbeitende"], clearance="intern")
    hits = retriever.search("Wie viele Ferientage?", principal=principal, k=5)
```

`PgVectorRetriever` erfüllt dieselbe Schnittstelle wie `HybridRetriever` und kann direkt
in `RagPipeline` verwendet werden. `set_session_context` und die approximative Suche
brauchen eine Verbindung ohne `autocommit`.

## Weitere Grenzen

* Die Konfidenz (`term_coverage`) wird hier ohne Dokumentfrequenzen berechnet (alle
  Suchbegriffe gleich gewichtet). Die Schwelle ist für diesen Adapter separat zu
  kalibrieren.
* Die Spaltenreihenfolge der SQL-Abfragen ist fest; eigene Abfragen müssen sie einhalten.

## Lokal gegen PostgreSQL testen

CI prüft den Adapter gegen eine nachgebildete DB-API-Verbindung (`tests/test_pgvector.py`).
Der Integrationstest `tests/test_pgvector_integration.py` läuft gegen ein echtes PostgreSQL
mit pgvector, wenn `GW_RAG_PG_DSN` gesetzt ist. Er löscht und erstellt die Tabelle
`gw_rag_chunks` und Testrollen; nie gegen eine produktive Datenbank ausführen. Für den
Rollentest muss sich die Rolle `a.keller` ohne Passwort anmelden können (lokale
Testinstanz mit `trust`).

Ausgeführt am 27.10.2026 in einem Linux-Container gegen eine eigene, nur über einen
Unix-Socket erreichbare Instanz von PostgreSQL 16.15 mit pgvector 0.8.7 (Ubuntu-Pakete),
psycopg 3.3.6, Python 3.13: alle 16 Tests bestanden, zweimal hintereinander. Eine frühere
Fassung des Tests lief am 26.10.2026 gegen PostgreSQL 16.2 mit pgvector 0.6.2 aus dem Paket
`pgserver`; dort entfällt der Test für iterative Scans.

Mit einer eigenen Instanz (Beispiel für Debian/Ubuntu mit installiertem
`postgresql-16-pgvector`, als Benutzer `postgres`):

```bash
DIR=/var/tmp/gw-rag-test && mkdir -p "$DIR"
/usr/lib/postgresql/16/bin/initdb -D "$DIR/data" -A trust -U postgres
/usr/lib/postgresql/16/bin/pg_ctl -D "$DIR/data" -o "-p 55499 -k $DIR -c listen_addresses=''" \
  -l "$DIR/log" -w start
GW_RAG_PG_DSN="postgresql://postgres@/postgres?host=$DIR&port=55499" \
  pytest tests/test_pgvector_integration.py
```
