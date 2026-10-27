"""pgvector-Adapter gegen eine nachgebildete DB-API-Verbindung (kein Postgres nötig)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence

import pytest

from gradweight_rag import (
    EVERYONE,
    AccessViolationError,
    Chunk,
    ConfigurationError,
    HashingEmbedder,
    Principal,
)
from gradweight_rag.stores.pgvector import (
    PgVectorRetriever,
    PgVectorStore,
    acl_params,
    load_sql,
    vector_literal,
)

HOSTILE = Principal.create("x' OR '1'='1", groups=["') OR TRUE --"], clearance="intern")
STAFF = Principal.create("a.keller", groups=["mitarbeitende"], clearance="intern")
ACL_CLAUSE = (
    "c.classification <= %(clearance)s\n"
    "  AND (c.allowed_groups && %(groups)s::text[] OR %(user_id)s = ANY (c.allowed_users))"
)


def _row(chunk_id: str, groups: list[str], classification: int, score: float) -> tuple[object, ...]:
    return (
        chunk_id, f"{chunk_id}.md", f"Text {chunk_id} Ferien", "Titel", f"{chunk_id}.md",
        ["Kopf"], 0, 0, 10, None, None, classification, groups, [], score,
    )  # fmt: skip


class FakeCursor:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection
        self.rows: Sequence[Sequence[object]] = []

    def execute(self, query: str, params: Mapping[str, object] | None = None, /) -> object:
        self.connection.executed.append((query, dict(params or {})))
        match = re.search(r"-- name: (\w+)", query)
        name = match.group(1) if match else ""
        if name == self.connection.fail_on:
            raise RuntimeError("DB-Fehler")
        self.rows = self.connection.rows.get(name, [])
        return self

    def fetchall(self) -> Sequence[Sequence[object]]:
        return self.rows

    def close(self) -> None:
        self.connection.closed += 1


class FakeConnection:
    def __init__(
        self,
        rows: dict[str, list[tuple[object, ...]]] | None = None,
        *,
        fail_on: str | None = None,
        autocommit: bool = False,
    ) -> None:
        self.rows = rows or {}
        self.fail_on = fail_on
        self.autocommit = autocommit
        self.executed: list[tuple[str, dict[str, object]]] = []
        self.commits = self.rollbacks = self.closed = 0

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1

    def names(self) -> list[str]:
        return [re.search(r"-- name: (\w+)", q).group(1) for q, _ in self.executed]  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "name",
    ["schema", "rls", "rls_roles", "set_context", "delete_document", "insert_chunk",
     "search_dense", "search_dense_exact", "search_fulltext", "approximate_search",
     "iterative_scan"],
)  # fmt: skip
def test_sql_files_exist_and_are_named(name: str) -> None:
    assert load_sql(name).startswith(f"-- name: {name}\n")
    assert "%%" not in load_sql(name)


def test_both_searches_contain_the_acl_filter() -> None:
    for name in ("search_dense", "search_dense_exact", "search_fulltext"):
        assert ACL_CLAUSE in load_sql(name)
    # Exakte Suche: Sortierung, die der HNSW-Index nicht bedienen kann.
    assert "ORDER BY score DESC, c.chunk_id" in load_sql("search_dense_exact")
    with pytest.raises(ConfigurationError):
        load_sql("../schema")


def test_principal_values_are_only_parameters() -> None:
    connection = FakeConnection()
    retriever = PgVectorRetriever(connection, HashingEmbedder(16), candidates=7)
    retriever.search("Ferien Lohnband", principal=HOSTILE, k=3)
    assert connection.names() == ["search_dense_exact", "search_fulltext"]
    for query, params in connection.executed:
        assert HOSTILE.user_id not in query and "OR TRUE" not in query
        assert params["user_id"] == HOSTILE.user_id
        assert params["groups"] == sorted({"') OR TRUE --", EVERYONE})
        assert params["clearance"] == 1
        assert params["limit"] == 7
    dense_params = connection.executed[0][1]
    assert dense_params["embedder_id"] == "hashing-chargram-v1:d=16:n=3-5"
    assert str(dense_params["query_embedding"]).startswith("[")
    assert connection.executed[1][1]["query"] == "Ferien Lohnband"
    assert connection.rollbacks == 1 and connection.closed == 1


def test_rows_are_fused_and_mapped() -> None:
    connection = FakeConnection(
        {
            "search_dense_exact": [
                _row("b", ["*"], 0, 0.8),
                _row("a", ["mitarbeitende"], 1, 0.9),
            ],
            "search_fulltext": [_row("a", ["mitarbeitende"], 1, 0.5)],
        }
    )
    hits = PgVectorRetriever(connection, HashingEmbedder(16)).search("Ferien", principal=STAFF, k=5)
    assert [h.chunk.chunk_id for h in hits] == ["a", "b"]
    first = hits[0]
    assert (first.dense_rank, first.lexical_rank, first.rank) == (1, 1, 1)
    assert first.chunk.heading_path == ("Kopf",) and first.term_coverage == 1.0
    assert hits[1].lexical_score is None and hits[1].dense_score == 0.8


def test_unauthorized_row_from_database_fails_closed() -> None:
    connection = FakeConnection({"search_dense_exact": [_row("lohn", ["hr"], 2, 0.9)]})
    with pytest.raises(AccessViolationError):
        PgVectorRetriever(connection, HashingEmbedder(16)).search("Lohn", principal=STAFF)
    assert connection.rollbacks == 1


def test_session_context_for_row_level_security() -> None:
    connection = FakeConnection()
    PgVectorRetriever(connection, HashingEmbedder(16), set_session_context=True).search(
        "Ferien", principal=STAFF
    )
    assert connection.names()[0] == "set_context"
    params = connection.executed[0][1]
    assert json.loads(str(params["groups_json"])) == ["*", "mitarbeitende"]
    assert params["clearance_text"] == "1" and params["user_id"] == "a.keller"
    with pytest.raises(ConfigurationError, match="autocommit"):
        PgVectorRetriever(FakeConnection(autocommit=True), HashingEmbedder(16),
                          set_session_context=True)  # fmt: skip
    with pytest.raises(ConfigurationError, match="autocommit"):
        PgVectorRetriever(FakeConnection(autocommit=True), HashingEmbedder(16),
                          search_strategy="approximate")  # fmt: skip
    PgVectorRetriever(FakeConnection(autocommit=True), HashingEmbedder(16))  # exakt: erlaubt


@pytest.mark.parametrize(
    ("kwargs", "names"),
    [
        ({}, ["search_dense_exact", "search_fulltext"]),
        ({"search_strategy": "approximate"},
         ["approximate_search", "iterative_scan", "search_dense", "search_fulltext"]),
        ({"search_strategy": "approximate", "iterative_scan": False},
         ["approximate_search", "search_dense", "search_fulltext"]),
    ],
)  # fmt: skip
def test_search_strategies(kwargs: dict[str, object], names: list[str]) -> None:
    connection = FakeConnection()
    PgVectorRetriever(connection, HashingEmbedder(16), candidates=5000, **kwargs).search(  # type: ignore[arg-type]
        "Ferien", principal=STAFF
    )
    assert connection.names() == names
    if "approximate_search" in names:
        assert connection.executed[0][1] == {"ef_search": "1000"}
    with pytest.raises(ConfigurationError):
        PgVectorRetriever(connection, HashingEmbedder(16), search_strategy="schnell")  # type: ignore[arg-type]


def test_search_edge_cases() -> None:
    connection = FakeConnection()
    retriever = PgVectorRetriever(connection, HashingEmbedder(16))
    assert retriever.search("  ", principal=STAFF) == []
    assert connection.executed == []
    retriever.search("und die der", principal=STAFF)  # nur Stoppwörter: keine Volltextsuche
    assert connection.names() == ["search_dense_exact"]
    with pytest.raises(ConfigurationError):
        retriever.search("x", principal=STAFF, k=0)
    with pytest.raises(ConfigurationError):
        PgVectorRetriever(connection, HashingEmbedder(16), candidates=0)
    failing = FakeConnection(fail_on="search_dense_exact")
    with pytest.raises(RuntimeError):
        PgVectorRetriever(failing, HashingEmbedder(16)).search("Ferien", principal=STAFF)
    assert failing.rollbacks == 1 and failing.closed == 1


def _with(index: int, value: object) -> tuple[object, ...]:
    row = list(_row("a", ["*"], 0, 0.5))
    row[index] = value
    return tuple(row)


@pytest.mark.parametrize(
    "row",
    [("a",), _with(5, "kein array"), _with(11, "1"), _with(6, True)],
)
def test_malformed_rows_are_rejected(row: tuple[object, ...]) -> None:
    connection = FakeConnection({"search_dense_exact": [row]})
    with pytest.raises(ConfigurationError):
        PgVectorRetriever(connection, HashingEmbedder(16)).search("Ferien", principal=STAFF)


def test_store_schema_and_documents(demo_chunks: list[Chunk]) -> None:
    connection = FakeConnection()
    store = PgVectorStore(connection, HashingEmbedder(16))
    store.create_schema(16, rls="session")
    schema_sql = connection.executed[0][0]
    assert "vector(16)" in schema_sql and "{dimension}" not in schema_sql
    assert connection.names() == ["schema", "rls"] and connection.commits == 1
    store.create_schema(16, rls="roles")
    assert connection.names()[-2:] == ["schema", "rls_roles"]
    for bad in (0, 2001, "16", True):
        with pytest.raises(ConfigurationError):
            store.create_schema(bad)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        store.create_schema(16, rls="alles")  # type: ignore[arg-type]

    connection.executed.clear()
    chunks = [c for c in demo_chunks if c.doc_id.startswith("hr/")]
    assert store.replace_documents(chunks) == len(chunks)
    names = connection.names()
    assert names.count("delete_document") == 2 and names.count("insert_chunk") == len(chunks)
    insert = next(p for q, p in connection.executed if "insert_chunk" in q)
    assert insert["classification"] in (1, 2) and isinstance(insert["allowed_groups"], list)
    assert str(insert["embedding"]).startswith("[") and insert["embedder_id"]

    store.delete_document("hr/lohnbaender-2026.md")
    assert connection.executed[-1][1] == {"doc_id": "hr/lohnbaender-2026.md"}
    assert store.replace_documents([]) == 0


@pytest.mark.parametrize(
    ("fail_on", "action"),
    [
        ("schema", lambda store, chunks: store.create_schema(16)),
        ("delete_document", lambda store, chunks: store.delete_document("x")),
        ("insert_chunk", lambda store, chunks: store.replace_documents(chunks[:2])),
    ],
)
def test_store_rolls_back_on_errors(
    demo_chunks: list[Chunk], fail_on: str, action: Callable[[PgVectorStore, list[Chunk]], object]
) -> None:
    connection = FakeConnection(fail_on=fail_on)
    store = PgVectorStore(connection, HashingEmbedder(16))
    with pytest.raises(RuntimeError):
        action(store, demo_chunks)
    assert connection.rollbacks == 1 and connection.commits == 0


def test_helpers() -> None:
    assert vector_literal([0.5, 1, -0.25]) == "[0.5,1.0,-0.25]"
    assert acl_params(STAFF) == {"user_id": "a.keller", "groups": ["*", "mitarbeitende"],
                                 "clearance": 1}  # fmt: skip
