-- name: search_dense_exact
-- Exakte Vektorsuche mit Zugriffsfilter. Die Sortierung nach dem Ausdruck «score» kann
-- der HNSW-Index nicht bedienen; PostgreSQL filtert daher immer zuerst und sortiert dann
-- exakt, unabhängig von Planer-Einstellungen. Rangfolge und Trefferzahl hängen so nicht
-- von gesperrten Zeilen ab. Gleichstände werden nach chunk_id aufgelöst.
SELECT
    c.chunk_id, c.doc_id, c.content, c.title, c.source, c.heading_path, c.ordinal,
    c.start_offset, c.end_offset, c.page, c.page_end,
    c.classification, c.allowed_groups, c.allowed_users,
    1 - (c.embedding <=> %(query_embedding)s::vector) AS score
FROM gw_rag_chunks AS c
WHERE c.embedder_id = %(embedder_id)s
  AND c.classification <= %(clearance)s
  AND (c.allowed_groups && %(groups)s::text[] OR %(user_id)s = ANY (c.allowed_users))
ORDER BY score DESC, c.chunk_id
LIMIT %(limit)s
