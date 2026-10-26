-- name: schema
-- Tabelle für gradweight-rag mit pgvector (>= 0.5.0 für HNSW).
-- {dimension} wird von PgVectorStore.create_schema() durch eine geprüfte Ganzzahl ersetzt.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS gw_rag_chunks (
    chunk_id        text PRIMARY KEY,
    doc_id          text NOT NULL,
    content         text NOT NULL,
    index_text      text NOT NULL,
    title           text NOT NULL DEFAULT '',
    source          text NOT NULL DEFAULT '',
    heading_path    text[] NOT NULL DEFAULT '{}',
    ordinal         integer NOT NULL DEFAULT 0,
    start_offset    integer NOT NULL DEFAULT 0,
    end_offset      integer NOT NULL DEFAULT 0,
    page            integer,
    page_end        integer,
    classification  smallint NOT NULL CHECK (classification BETWEEN 0 AND 3),
    allowed_groups  text[] NOT NULL DEFAULT '{}',
    allowed_users   text[] NOT NULL DEFAULT '{}',
    embedding       vector({dimension}) NOT NULL,
    embedder_id     text NOT NULL,
    content_tsv     tsvector GENERATED ALWAYS AS (to_tsvector('german', index_text)) STORED
);

CREATE INDEX IF NOT EXISTS gw_rag_chunks_doc_idx ON gw_rag_chunks (doc_id);
CREATE INDEX IF NOT EXISTS gw_rag_chunks_tsv_idx ON gw_rag_chunks USING gin (content_tsv);
CREATE INDEX IF NOT EXISTS gw_rag_chunks_groups_idx ON gw_rag_chunks USING gin (allowed_groups);
CREATE INDEX IF NOT EXISTS gw_rag_chunks_embedding_idx
    ON gw_rag_chunks USING hnsw (embedding vector_cosine_ops);
