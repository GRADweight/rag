-- name: insert_chunk
INSERT INTO gw_rag_chunks (
    chunk_id, doc_id, content, index_text, title, source, heading_path, ordinal,
    start_offset, end_offset, page, page_end, classification, allowed_groups,
    allowed_users, embedding, embedder_id
) VALUES (
    %(chunk_id)s, %(doc_id)s, %(content)s, %(index_text)s, %(title)s, %(source)s,
    %(heading_path)s, %(ordinal)s, %(start_offset)s, %(end_offset)s, %(page)s,
    %(page_end)s, %(classification)s, %(allowed_groups)s, %(allowed_users)s,
    %(embedding)s::vector, %(embedder_id)s
)
