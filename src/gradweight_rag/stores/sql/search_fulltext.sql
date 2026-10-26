-- name: search_fulltext
-- Volltextsuche (deutsche Snowball-Konfiguration). Die Suchbegriffe werden mit
-- ODER verknüpft; ts_rank_cd bewertet jede Zeile nur anhand ihres eigenen Texts.
WITH q AS (
    SELECT to_tsquery('simple', array_to_string(ARRAY(
        SELECT quote_literal(lexeme)
        FROM unnest(tsvector_to_array(to_tsvector('german', %(query)s))) AS lexeme
    ), ' | ')) AS query
)
SELECT
    c.chunk_id, c.doc_id, c.content, c.title, c.source, c.heading_path, c.ordinal,
    c.start_offset, c.end_offset, c.page, c.page_end,
    c.classification, c.allowed_groups, c.allowed_users,
    ts_rank_cd(c.content_tsv, q.query) AS score
FROM gw_rag_chunks AS c, q
WHERE c.classification <= %(clearance)s
  AND (c.allowed_groups && %(groups)s::text[] OR %(user_id)s = ANY (c.allowed_users))
  AND c.content_tsv @@ q.query
ORDER BY score DESC, c.chunk_id
LIMIT %(limit)s
