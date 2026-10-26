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
    Chunker,
    HashingEmbedder,
    Principal,
    is_authorized,
    load_directory,
)
from gradweight_rag.evaluation import data_dir, load_golden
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
    store.create_schema(embedder.dimension, row_level_security=True)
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
