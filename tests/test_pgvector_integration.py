"""Integrationstest gegen ein echtes PostgreSQL mit pgvector (nicht in CI).

Ausführen mit einer Datenbank, in der die Erweiterung ``vector`` verfügbar ist::

    export GW_RAG_PG_DSN="postgresql://user:pass@127.0.0.1:5432/db"
    pytest tests/test_pgvector_integration.py

Mit ``GW_RAG_PG_DSN=pgserver`` startet der Test ein eingebettetes PostgreSQL
(``pip install pgserver``). Der Test löscht und erstellt die Tabelle
``gw_rag_chunks``; nie gegen eine produktive Datenbank ausführen.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from typing import Any

import pytest

from gradweight_rag import (
    EVERYONE,
    AccessPolicy,
    Chunker,
    HashingEmbedder,
    Principal,
    is_authorized,
    load_directory,
)
from gradweight_rag.evaluation import data_dir, load_golden
from gradweight_rag.loaders import documents_from_texts
from gradweight_rag.stores.pgvector import PgVectorRetriever, PgVectorStore, load_sql

DSN = os.environ.get("GW_RAG_PG_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="GW_RAG_PG_DSN nicht gesetzt")


@pytest.fixture(scope="module")
def dsn() -> Iterator[str]:
    assert DSN
    if DSN != "pgserver":
        yield DSN
        return
    pgserver = pytest.importorskip("pgserver")
    with tempfile.TemporaryDirectory() as directory:
        server = pgserver.get_server(directory, cleanup_mode="stop")
        yield server.get_uri()


@pytest.fixture(scope="module")
def connection(dsn: str) -> Iterator[Any]:
    psycopg = pytest.importorskip("psycopg")
    conn = psycopg.connect(dsn)
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def loaded(connection: Any) -> Any:
    embedder = HashingEmbedder()
    documents = load_directory(data_dir() / "korpus")
    chunks = Chunker().split_all(documents)
    with connection.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS gw_rag_chunks")
        cur.execute("DROP ROLE IF EXISTS gw_rag_reader_test")
    connection.commit()
    store = PgVectorStore(connection, embedder)
    store.create_schema(embedder.dimension, rls="session")
    assert store.replace_documents(chunks) == len(chunks)
    return embedder, chunks


def _principals() -> dict[str, Principal]:
    return dict(load_golden(data_dir() / "golden", "dev").principals)


def test_every_hit_is_authorized_and_nothing_authorized_is_unreachable(
    connection: Any, loaded: Any
) -> None:
    embedder, chunks = loaded
    retriever = PgVectorRetriever(connection, embedder, candidates=100)
    golden = load_golden(data_dir() / "golden", "dev")
    for question in golden.questions:
        principal = golden.principal(question)
        hits = retriever.search(question.question, principal=principal, k=20)
        assert all(is_authorized(principal, h.chunk.policy) for h in hits)
    for principal in _principals().values():
        with connection.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM gw_rag_chunks WHERE classification <= %(c)s AND "
                "(allowed_groups && %(g)s::text[] OR %(u)s = ANY (allowed_users))",
                {"c": int(principal.clearance), "g": sorted(principal.effective_groups),
                 "u": principal.user_id},
            )  # fmt: skip
            (count,) = cur.fetchone()
        connection.rollback()
        expected = sum(1 for c in chunks if is_authorized(principal, c.policy))
        assert count == expected, principal.user_id


def test_hostile_principal_values_are_only_parameters(connection: Any, loaded: Any) -> None:
    embedder, _ = loaded
    retriever = PgVectorRetriever(connection, embedder)
    hostile = Principal.create("x' OR '1'='1", groups=["') OR TRUE --"], clearance="intern")
    hits = retriever.search("Lohnband Lohnbänder Bonus", principal=hostile, k=20)
    # Nur öffentliche Dokumente (Pseudogruppe '*'); die Werte erweitern den Zugriff nicht.
    assert hits
    assert all(EVERYONE in h.chunk.policy.groups for h in hits)


def test_row_level_security_filters_without_where_clause(connection: Any, loaded: Any) -> None:
    embedder, chunks = loaded
    with connection.cursor() as cur:
        cur.execute("CREATE ROLE gw_rag_reader_test NOLOGIN")
        cur.execute("GRANT SELECT ON gw_rag_chunks TO gw_rag_reader_test")
    connection.commit()
    principal = _principals()["mitarbeiterin"]
    try:
        with connection.cursor() as cur:
            cur.execute("SET ROLE gw_rag_reader_test")
            cur.execute("SELECT count(*) FROM gw_rag_chunks")
            assert cur.fetchone() == (0,)  # ohne Kontext: keine Zeilen
            cur.execute(
                load_sql("set_context"),
                {
                    "user_id": principal.user_id,
                    "groups_json": '["mitarbeitende", "*"]',
                    "clearance_text": str(int(principal.clearance)),
                },
            )
            cur.execute("SELECT doc_id FROM gw_rag_chunks")
            visible = {row[0] for row in cur.fetchall()}
        connection.rollback()
        expected = {c.doc_id for c in chunks if is_authorized(principal, c.policy)}
        assert visible == expected
        assert "hr/lohnbaender-2026.md" not in visible

        with connection.cursor() as cur:
            cur.execute("SET ROLE gw_rag_reader_test")
        retriever = PgVectorRetriever(connection, embedder, set_session_context=True)
        hits = retriever.search("Wie viele Ferientage habe ich?", principal=principal, k=5)
        assert hits
        assert all(is_authorized(principal, h.chunk.policy) for h in hits)
    finally:
        connection.rollback()
        with connection.cursor() as cur:
            cur.execute("RESET ROLE")
        connection.commit()


def test_session_policy_does_not_protect_against_sql_access_as_reader(
    connection: Any, loaded: Any
) -> None:
    """Dokumentierte Grenze von rls.sql: Die Leserolle kann ihren Kontext selbst setzen."""
    with connection.cursor() as cur:
        cur.execute("SET ROLE gw_rag_reader_test")
        cur.execute(
            load_sql("set_context"),
            {"user_id": "angreifer", "groups_json": '["geschaeftsleitung", "*"]',
             "clearance_text": "3"},
        )  # fmt: skip
        cur.execute("SELECT DISTINCT doc_id FROM gw_rag_chunks")
        visible = {row[0] for row in cur.fetchall()}
    connection.rollback()
    with connection.cursor() as cur:
        cur.execute("RESET ROLE")
    connection.commit()
    assert "gl/strategie-2027.md" in visible


ROLES = [
    "a.keller", "gw_rag_group_mitarbeitende", "gw_rag_group_hr",
    *(f"gw_rag_clearance_{level}" for level in range(4)),
]  # fmt: skip


def _drop_roles(cur: Any) -> None:
    from psycopg import sql

    for role in ROLES:
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,))
        if cur.fetchone():
            cur.execute(sql.SQL("DROP OWNED BY {}").format(sql.Identifier(role)))
            cur.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(role)))


def test_role_based_policy_resists_self_set_context(connection: Any, loaded: Any, dsn: str) -> None:
    import psycopg
    from psycopg import errors, sql

    _, chunks = loaded
    with connection.cursor() as cur:
        _drop_roles(cur)
        for role in ROLES:
            login = sql.SQL("LOGIN") if role == "a.keller" else sql.SQL("NOLOGIN")
            cur.execute(sql.SQL("CREATE ROLE {} {}").format(sql.Identifier(role), login))
        for level in range(1, 4):  # höhere Stufe ist Mitglied der tieferen
            cur.execute(
                sql.SQL("GRANT {} TO {}").format(
                    sql.Identifier(f"gw_rag_clearance_{level - 1}"),
                    sql.Identifier(f"gw_rag_clearance_{level}"),
                )
            )
        for granted in ("gw_rag_clearance_1", "gw_rag_group_mitarbeitende"):
            cur.execute(sql.SQL('GRANT {} TO "a.keller"').format(sql.Identifier(granted)))
        cur.execute('GRANT SELECT ON gw_rag_chunks TO "a.keller"')
        cur.execute("DROP POLICY IF EXISTS gw_rag_read ON gw_rag_chunks")
        cur.execute(load_sql("rls_roles"))
    connection.commit()
    anna = _principals()["mitarbeiterin"]
    expected = {c.doc_id for c in chunks if is_authorized(anna, c.policy)}
    try:
        # Eigene Anmeldung als Benutzerrolle (lokale Testinstanz mit trust-Authentisierung).
        with psycopg.connect(dsn, user="a.keller") as own, own.cursor() as cur:
            cur.execute(
                load_sql("set_context"),
                {"user_id": "x", "groups_json": '["geschaeftsleitung"]', "clearance_text": "3"},
            )
            cur.execute("SELECT DISTINCT doc_id FROM gw_rag_chunks")
            visible = {row[0] for row in cur.fetchall()}
            assert visible == expected  # Sitzungsvariablen wirken nicht
            assert "gl/strategie-2027.md" not in visible
            with pytest.raises(errors.InsufficientPrivilege):
                cur.execute("SET ROLE gw_rag_clearance_3")
    finally:
        connection.rollback()
        with connection.cursor() as cur:
            cur.execute("DROP POLICY IF EXISTS gw_rag_read_roles ON gw_rag_chunks")
            cur.execute(load_sql("rls"))  # Sitzungsrichtlinie für die übrigen Tests
            _drop_roles(cur)
        connection.commit()


@pytest.mark.parametrize(
    "query",
    [
        "it's Ferien", r"C:\Users\ferien", "Ferien:* | !Lohn", "a:b Ferien", "Ferien & (Lohn",
        "x'); DROP TABLE gw_rag_chunks; --", "Ferien <-> Lernende", "O'Brien\\'s Ferientage",
    ],
)  # fmt: skip
def test_fulltext_handles_special_characters(connection: Any, loaded: Any, query: str) -> None:
    embedder, _ = loaded
    anna = _principals()["mitarbeiterin"]
    hits = PgVectorRetriever(connection, embedder).search(query, principal=anna, k=3)
    assert all(is_authorized(anna, h.chunk.policy) for h in hits)


NEAR = documents_from_texts(
    [
        (f"gl/nah-{i}.md", f"# Ferien Lernende {i}\n\nWie viele Ferientage haben Lernende? {i}.",
         AccessPolicy.create("streng vertraulich", groups=["geschaeftsleitung"]))
        for i in range(200)
    ]
)  # fmt: skip
QUESTION = "Wie viele Ferientage haben Lernende?"


def _search(connection: Any, embedder: Any, **kwargs: Any) -> list[tuple[object, ...]]:
    anna = _principals()["mitarbeiterin"]
    hits = PgVectorRetriever(connection, embedder, candidates=50, **kwargs).search(
        QUESTION, principal=anna, k=8
    )
    return [(h.chunk.chunk_id, h.rank, h.dense_rank, h.lexical_rank, h.score) for h in hits]


@pytest.fixture
def with_restricted_near_duplicates(connection: Any, loaded: Any) -> Iterator[Any]:
    """200 gesperrte Beinahe-Duplikate der Frage; HNSW-Index wird erzwungen."""
    embedder, _ = loaded
    # Gelöschte Zeilen bleiben bis zum VACUUM im HNSW-Graphen und verdrängen bei
    # approximativer Suche ebenfalls Treffer; daher zuerst aufräumen.
    connection.autocommit = True
    with connection.cursor() as cur:
        cur.execute("VACUUM gw_rag_chunks")
    connection.autocommit = False
    with connection.cursor() as cur:
        cur.execute("SET enable_seqscan = off")  # Planer soll den Index nehmen, wo er kann
    connection.commit()
    before = {
        "exact": _search(connection, embedder),
        "approximate": _search(connection, embedder, search_strategy="approximate",
                               iterative_scan=False),
    }  # fmt: skip
    PgVectorStore(connection, embedder).replace_documents(Chunker().split_all(NEAR))
    yield embedder, before
    for doc in NEAR:
        PgVectorStore(connection, embedder).delete_document(doc.doc_id)
    with connection.cursor() as cur:
        cur.execute("RESET enable_seqscan")
    connection.commit()


def test_exact_search_is_not_influenced_by_restricted_rows(
    connection: Any, with_restricted_near_duplicates: Any
) -> None:
    embedder, before = with_restricted_near_duplicates
    assert _search(connection, embedder) == before["exact"]


def test_approximate_search_leaks_through_result_count(
    connection: Any, with_restricted_near_duplicates: Any
) -> None:
    """Dokumentierte Grenze: HNSW filtert nach dem Index-Scan."""
    embedder, before = with_restricted_near_duplicates
    after = _search(connection, embedder, search_strategy="approximate", iterative_scan=False)
    dense_before = sum(1 for row in before["approximate"] if row[2] is not None)
    dense_after = sum(1 for row in after if row[2] is not None)
    assert dense_after < dense_before


def test_iterative_scan_mitigates_on_pgvector_08(
    connection: Any, with_restricted_near_duplicates: Any
) -> None:
    with connection.cursor() as cur:
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        (version,) = cur.fetchone()
    connection.rollback()
    if tuple(int(x) for x in version.split(".")[:2]) < (0, 8):
        pytest.skip(f"pgvector {version}: iterative Scans erst ab 0.8.0")
    embedder, before = with_restricted_near_duplicates
    after = _search(connection, embedder, search_strategy="approximate", iterative_scan=True)
    assert sum(1 for row in after if row[2] is not None) == len(before["exact"])
