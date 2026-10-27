-- name: approximate_search
-- Approximative Suche über den HNSW-Index (search_dense.sql). Der Zugriffsfilter wirkt
-- erst nach dem Index-Scan: Gesperrte Zeilen nahe der Anfrage können freigegebene aus
-- der Kandidatenliste verdrängen. Die Trefferzahl kann daher von gesperrten Zeilen
-- abhängen (Seitenkanal, unerreichbare Treffer).
SELECT set_config('hnsw.ef_search', %(ef_search)s, true)
