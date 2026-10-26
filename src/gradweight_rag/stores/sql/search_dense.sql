-- name: search_dense
-- Der Zugriffsfilter ist Teil der Abfrage: Nicht freigegebene Zeilen verlassen
-- die Datenbank nie. Alle Werte des Principals sind Parameter, nie Teil des SQL-Texts.
SELECT
    c.chunk_id, c.doc_id, c.content, c.title, c.source, c.heading_path, c.ordinal,
    c.start_offset, c.end_offset, c.page, c.page_end,
    c.classification, c.allowed_groups, c.allowed_users,
    1 - (c.embedding <=> %(query_embedding)s::vector) AS score
FROM gw_rag_chunks AS c
WHERE c.embedder_id = %(embedder_id)s
  AND c.classification <= %(clearance)s
  AND (c.allowed_groups && %(groups)s::text[] OR %(user_id)s = ANY (c.allowed_users))
ORDER BY c.embedding <=> %(query_embedding)s::vector
LIMIT %(limit)s
