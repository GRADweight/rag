-- name: iterative_scan
-- pgvector ab 0.8.0: Der Index-Scan läuft weiter, bis genügend Zeilen den Filter
-- passieren (begrenzt durch hnsw.max_scan_tuples). Das mildert den Seitenkanal der
-- approximativen Suche, beseitigt ihn aber nicht.
SELECT set_config('hnsw.iterative_scan', 'strict_order', true)
