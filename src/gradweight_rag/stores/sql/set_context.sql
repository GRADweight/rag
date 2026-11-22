-- name: set_context
-- Setzt den Principal transaktionslokal (is_local = true) für die Zeilenrichtlinie.
SELECT
    set_config('gw_rag.user_id', %(user_id)s, true),
    set_config('gw_rag.groups', %(groups_json)s, true),
    set_config('gw_rag.clearance', %(clearance_text)s, true)
