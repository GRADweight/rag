-- name: rls_roles
-- Zeilenrichtlinie, die den Principal aus der Datenbankrolle ableitet statt aus einer
-- Sitzungsvariablen. Vorausgesetzt sind Rollen
--   gw_rag_clearance_0 .. gw_rag_clearance_3 (höhere Stufen sind Mitglied der tieferen),
--   gw_rag_group_<gruppe> je Gruppe,
-- und eine Datenbankrolle pro Benutzer mit dem Namen der Benutzer-ID, die Mitglied der
-- passenden Stufen- und Gruppenrollen ist. Eine Rolle kann sich nicht selbst in fremde
-- Rollen aufnehmen; Sitzungsvariablen haben keinen Einfluss.
CREATE OR REPLACE FUNCTION gw_rag_has_role(role_name text) RETURNS boolean
LANGUAGE sql STABLE AS $$
    SELECT EXISTS (
        SELECT 1 FROM pg_roles AS r
        WHERE r.rolname = role_name AND pg_has_role(current_user, r.oid, 'MEMBER')
    )
$$;

ALTER TABLE gw_rag_chunks ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS gw_rag_read ON gw_rag_chunks;
DROP POLICY IF EXISTS gw_rag_read_roles ON gw_rag_chunks;
CREATE POLICY gw_rag_read_roles ON gw_rag_chunks FOR SELECT USING (
    gw_rag_has_role('gw_rag_clearance_' || classification::text)
    AND (
        current_user::text = ANY (allowed_users)
        OR EXISTS (
            SELECT 1 FROM unnest(allowed_groups) AS g
            WHERE g = '*' OR gw_rag_has_role('gw_rag_group_' || g)
        )
    )
);
