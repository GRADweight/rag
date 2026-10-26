-- name: rls
-- Optionale zweite Schutzschicht: Zeilenrichtlinie (Row Level Security).
-- Wirkt nur für Rollen, die weder Superuser noch Eigentümer der Tabelle sind.
-- Die Abfragerolle setzt den Kontext pro Transaktion (siehe set_context.sql);
-- fehlt er oder ist er leer, liefert die Richtlinie keine Zeilen.
ALTER TABLE gw_rag_chunks ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS gw_rag_read ON gw_rag_chunks;
CREATE POLICY gw_rag_read ON gw_rag_chunks FOR SELECT USING (
    classification <= NULLIF(current_setting('gw_rag.clearance', true), '')::smallint
    AND (
        allowed_groups && ARRAY(
            SELECT jsonb_array_elements_text(
                NULLIF(current_setting('gw_rag.groups', true), '')::jsonb
            )
        )
        OR NULLIF(current_setting('gw_rag.user_id', true), '') = ANY (allowed_users)
    )
);
