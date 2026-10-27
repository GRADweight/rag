"""Optionaler pgvector-Adapter: Zugriffsfilter als Teil der parametrisierten SQL-Abfrage.

Der Adapter arbeitet mit jeder DB-API-2.0-Verbindung im Parameterstil
``pyformat`` (``%(name)s``), zum Beispiel ``psycopg`` 3 (Extra ``pgvector``).
Die SQL-Texte liegen in ``stores/sql/*.sql``.

Schutzschichten:

1. **SQL-Filter**: Klassifizierung, Gruppen und Benutzer stehen in der
   ``WHERE``-Klausel jeder Suchabfrage. Werte des Principals werden nur als
   Parameter übergeben.
2. **Zeilenrichtlinie (optional)**: ``rls="session"`` (``rls.sql``) liest den Principal
   aus transaktionslokalen Sitzungsvariablen, die der Retriever mit
   ``set_session_context=True`` setzt. Das schützt vor einem vergessenen oder falschen
   ``WHERE`` in der Anwendung, **nicht** vor jemandem mit SQL-Zugriff als Abfragerolle,
   denn diese kann die Variablen selbst setzen. ``rls="roles"`` (``rls_roles.sql``)
   leitet den Principal aus Datenbankrollen ab und ist dagegen geschützt, sofern sich
   jeder Benutzer mit eigener Rolle anmeldet.
3. **Nachkontrolle**: Jede gelieferte Zeile wird in Python erneut mit
   :func:`~gradweight_rag.acl.is_authorized` geprüft; eine Verletzung bricht
   mit :class:`~gradweight_rag.errors.AccessViolationError` ab.

Suchstrategie: Mit ``search_strategy="exact"`` (Standard) sortiert die Vektorabfrage nach
einem Ausdruck, den der HNSW-Index nicht bedienen kann; PostgreSQL filtert daher zuerst und
sortiert dann exakt, unabhängig von Planer-Einstellungen. Treffer, Ränge und Scores hängen
dann nicht von gesperrten Zeilen ab (Integrationstest). Mit ``"approximate"`` nutzt die
Abfrage den HNSW-Index, und PostgreSQL filtert erst nach dem Index-Scan: Gesperrte Zeilen
nahe der Anfrage können freigegebene verdrängen, sodass die Trefferzahl von gesperrten
Zeilen abhängt (gemessen: 0 statt 50 Zeilen bei 200 gesperrten Beinahe-Duplikaten).
``iterative_scan=True`` (pgvector ab 0.8.0) mildert das, beseitigt es aber nicht.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from importlib import resources
from typing import Literal, Protocol

from ..acl import AccessPolicy, Classification, Principal, is_authorized
from ..documents import Chunk
from ..embeddings import Embedder
from ..errors import AccessViolationError, ConfigurationError
from ..fusion import reciprocal_rank_fusion
from ..retrieval import Hit, renumber
from ..text import Analyzer, term_match_weight

TABLE = "gw_rag_chunks"
SearchStrategy = Literal["exact", "approximate"]
RowLevelSecurity = Literal["none", "session", "roles"]
_COLUMNS = (
    "chunk_id", "doc_id", "content", "title", "source", "heading_path", "ordinal",
    "start_offset", "end_offset", "page", "page_end", "classification",
    "allowed_groups", "allowed_users", "score",
)  # fmt: skip


class DbCursor(Protocol):
    def execute(self, query: str, params: Mapping[str, object] | None = None, /) -> object: ...

    def fetchall(self) -> Sequence[Sequence[object]]: ...

    def close(self) -> None: ...


class DbConnection(Protocol):
    def cursor(self) -> DbCursor: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...


@cache
def load_sql(name: str) -> str:
    """Liest ``stores/sql/<name>.sql`` aus dem Paket."""
    if not name.replace("_", "").isalnum():
        raise ConfigurationError(f"Ungültiger SQL-Name: {name!r}")
    root = resources.files("gradweight_rag.stores").joinpath("sql")
    return root.joinpath(f"{name}.sql").read_text("utf-8")


def vector_literal(vector: Sequence[float]) -> str:
    """Textform eines Vektors für ``::vector`` (z. B. ``[0.1,0.2]``)."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


def acl_params(principal: Principal) -> dict[str, object]:
    """Parameter des Zugriffsfilters; ``groups`` enthält immer die Pseudogruppe ``*``."""
    return {
        "user_id": principal.user_id,
        "groups": sorted(principal.effective_groups),
        "clearance": int(principal.clearance),
    }


class PgVectorStore:
    """Schreibt Abschnitte in Postgres (Schema anlegen, Dokumente ersetzen)."""

    def __init__(self, connection: DbConnection, embedder: Embedder) -> None:
        self.connection = connection
        self.embedder = embedder

    def create_schema(self, dimension: int, *, rls: RowLevelSecurity = "none") -> None:
        """Legt Tabelle und Indizes an; ``rls`` wählt die optionale Zeilenrichtlinie."""
        if not isinstance(dimension, int) or isinstance(dimension, bool):
            raise ConfigurationError("dimension muss eine Ganzzahl zwischen 1 und 2000 sein")
        if not 1 <= dimension <= 2000:
            raise ConfigurationError("dimension muss eine Ganzzahl zwischen 1 und 2000 sein")
        if rls not in ("none", "session", "roles"):
            raise ConfigurationError(f"Unbekannte Zeilenrichtlinie: {rls!r}")
        statements = [load_sql("schema").replace("{dimension}", str(dimension))]
        if rls == "session":
            statements.append(load_sql("rls"))
        elif rls == "roles":
            statements.append(load_sql("rls_roles"))
        self._run(statements)

    def replace_documents(self, chunks: Sequence[Chunk]) -> int:
        """Ersetzt alle Abschnitte der betroffenen Dokumente in einer Transaktion."""
        vectors = self.embedder.embed_documents([c.index_text for c in chunks]) if chunks else []
        cursor = self.connection.cursor()
        try:
            for doc_id in dict.fromkeys(c.doc_id for c in chunks):
                cursor.execute(load_sql("delete_document"), {"doc_id": doc_id})
            for chunk, vector in zip(chunks, vectors, strict=True):
                cursor.execute(load_sql("insert_chunk"), self._row(chunk, vector))
            self.connection.commit()
        except BaseException:
            self.connection.rollback()
            raise
        finally:
            cursor.close()
        return len(chunks)

    def delete_document(self, doc_id: str) -> None:
        cursor = self.connection.cursor()
        try:
            cursor.execute(load_sql("delete_document"), {"doc_id": doc_id})
            self.connection.commit()
        except BaseException:
            self.connection.rollback()
            raise
        finally:
            cursor.close()

    def _row(self, chunk: Chunk, vector: Sequence[float]) -> dict[str, object]:
        return {
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "content": chunk.text,
            "index_text": chunk.index_text,
            "title": chunk.title,
            "source": chunk.source,
            "heading_path": list(chunk.heading_path),
            "ordinal": chunk.ordinal,
            "start_offset": chunk.start,
            "end_offset": chunk.end,
            "page": chunk.page,
            "page_end": chunk.page_end,
            "classification": int(chunk.policy.classification),
            "allowed_groups": sorted(chunk.policy.groups),
            "allowed_users": sorted(chunk.policy.users),
            "embedding": vector_literal(vector),
            "embedder_id": self.embedder.model_id,
        }

    def _run(self, statements: Iterable[str]) -> None:
        cursor = self.connection.cursor()
        try:
            for statement in statements:
                cursor.execute(statement)
            self.connection.commit()
        except BaseException:
            self.connection.rollback()
            raise
        finally:
            cursor.close()


def _int(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigurationError(f"Ganzzahl erwartet, nicht {type(value).__name__}")
    return value


def _chunk_from_row(row: Sequence[object]) -> tuple[Chunk, float]:
    if len(row) != len(_COLUMNS):
        raise ConfigurationError(f"Unerwartete Spaltenzahl {len(row)} statt {len(_COLUMNS)}")
    data = dict(zip(_COLUMNS, row, strict=True))
    heading = data["heading_path"] or []
    groups = data["allowed_groups"] or []
    users = data["allowed_users"] or []
    if not isinstance(heading, list) or not isinstance(groups, list) or not isinstance(users, list):
        raise ConfigurationError("Array-Spalten müssen als Listen geliefert werden")
    classification = data["classification"]
    score = data["score"]
    if not isinstance(classification, int) or not isinstance(score, (int, float)):
        raise ConfigurationError("classification/score haben einen ungültigen Typ")
    policy = AccessPolicy.create(Classification(classification), groups=groups, users=users)
    page, page_end = data["page"], data["page_end"]
    chunk = Chunk(
        chunk_id=str(data["chunk_id"]),
        doc_id=str(data["doc_id"]),
        text=str(data["content"]),
        policy=policy,
        title=str(data["title"]),
        source=str(data["source"]),
        heading_path=tuple(str(h) for h in heading),
        ordinal=_int(data["ordinal"]),
        start=_int(data["start_offset"]),
        end=_int(data["end_offset"]),
        page=page if isinstance(page, int) else None,
        page_end=page_end if isinstance(page_end, int) else None,
    )
    return chunk, float(score)


class PgVectorRetriever:
    """Hybride Suche in Postgres: Vektor- und Volltextabfrage, beide mit Zugriffsfilter, RRF."""

    def __init__(
        self,
        connection: DbConnection,
        embedder: Embedder,
        *,
        candidates: int = 50,
        rrf_k: int = 60,
        set_session_context: bool = False,
        search_strategy: SearchStrategy = "exact",
        iterative_scan: bool = True,
        analyzer: Analyzer | None = None,
    ) -> None:
        if candidates < 1:
            raise ConfigurationError("candidates muss >= 1 sein")
        if search_strategy not in ("exact", "approximate"):
            raise ConfigurationError(f"Unbekannte Suchstrategie: {search_strategy!r}")
        needs_transaction = set_session_context or search_strategy == "approximate"
        if needs_transaction and getattr(connection, "autocommit", False):
            # set_config(..., true) wirkt nur innerhalb einer Transaktion; im autocommit-Modus
            # gingen Kontext bzw. Index-Einstellungen still verloren.
            raise ConfigurationError(
                "set_session_context und approximate brauchen eine Verbindung ohne autocommit"
            )
        self.connection = connection
        self.embedder = embedder
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.set_session_context = set_session_context
        self.search_strategy = search_strategy
        self.iterative_scan = iterative_scan
        self.analyzer = analyzer or Analyzer()

    def search(self, query: str, *, principal: Principal, k: int = 5) -> list[Hit]:
        if k < 1:
            raise ConfigurationError("k muss >= 1 sein")
        if not query.strip():
            return []
        params = acl_params(principal)
        terms = self.analyzer.terms(query)
        cursor = self.connection.cursor()
        try:
            if self.set_session_context:
                cursor.execute(
                    load_sql("set_context"),
                    {
                        "user_id": principal.user_id,
                        "groups_json": json.dumps(params["groups"]),
                        "clearance_text": str(params["clearance"]),
                    },
                )
            dense_sql = "search_dense_exact"
            if self.search_strategy == "approximate":
                dense_sql = "search_dense"
                cursor.execute(
                    load_sql("approximate_search"),
                    {"ef_search": str(min(1000, max(40, self.candidates)))},
                )
                if self.iterative_scan:
                    cursor.execute(load_sql("iterative_scan"))
            cursor.execute(
                load_sql(dense_sql),
                {
                    **params,
                    "query_embedding": vector_literal(self.embedder.embed_query(query)),
                    "embedder_id": self.embedder.model_id,
                    "limit": self.candidates,
                },
            )
            dense_rows = [_chunk_from_row(r) for r in cursor.fetchall()]
            fulltext_rows: list[tuple[Chunk, float]] = []
            if terms:
                cursor.execute(
                    load_sql("search_fulltext"),
                    {**params, "query": query, "limit": self.candidates},
                )
                fulltext_rows = [_chunk_from_row(r) for r in cursor.fetchall()]
        finally:
            cursor.close()
            self.connection.rollback()  # nur lesend; beendet die Transaktion samt Kontext

        # Nachkontrolle: jede Zeile, die die Datenbank liefert, wird erneut geprüft.
        for chunk, _ in (*dense_rows, *fulltext_rows):
            if not is_authorized(principal, chunk.policy):
                raise AccessViolationError(
                    f"Datenbank lieferte {chunk.chunk_id}, nicht freigegeben für "
                    f"{principal.user_id!r}"
                )
        return self._fuse(dense_rows, fulltext_rows, terms, k)

    def _fuse(
        self,
        dense: list[tuple[Chunk, float]],
        fulltext: list[tuple[Chunk, float]],
        terms: Sequence[str],
        k: int,
    ) -> list[Hit]:
        dense = sorted(dense, key=lambda r: (-r[1], r[0].chunk_id))
        fulltext = sorted(fulltext, key=lambda r: (-r[1], r[0].chunk_id))
        chunks = {c.chunk_id: c for c, _ in (*dense, *fulltext)}
        dense_info = {c.chunk_id: (i, s) for i, (c, s) in enumerate(dense, 1)}
        text_info = {c.chunk_id: (i, s) for i, (c, s) in enumerate(fulltext, 1)}
        fused = reciprocal_rank_fusion(
            [[c.chunk_id for c, _ in fulltext], [c.chunk_id for c, _ in dense]], k=self.rrf_k
        )
        unique_terms = list(dict.fromkeys(terms))
        hits = []
        for rank, (chunk_id, score) in enumerate(fused[:k], start=1):
            chunk = chunks[chunk_id]
            chunk_terms = frozenset(self.analyzer.terms(chunk.index_text))
            coverage = (
                sum(term_match_weight(t, chunk_terms) for t in unique_terms) / len(unique_terms)
                if unique_terms
                else 0.0
            )
            t, d = text_info.get(chunk_id), dense_info.get(chunk_id)
            hits.append(
                Hit(
                    chunk=chunk,
                    rank=rank,
                    score=score,
                    lexical_score=t[1] if t else None,
                    lexical_rank=t[0] if t else None,
                    dense_score=d[1] if d else None,
                    dense_rank=d[0] if d else None,
                    term_coverage=coverage,
                )
            )
        return renumber(hits)
