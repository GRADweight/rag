-- name: delete_document
DELETE FROM gw_rag_chunks WHERE doc_id = %(doc_id)s
