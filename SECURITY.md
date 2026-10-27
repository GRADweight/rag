# Sicherheitsrichtlinie

## Unterstützte Versionen

| Version | Sicherheitskorrekturen |
|---|---|
| 2.x | ja |
| 1.x | nein |

## Schwachstellen melden

Bitte melden Sie Schwachstellen vertraulich und nicht über öffentliche Issues:

- über GitHub Private Vulnerability Reporting («Security» → «Report a vulnerability») in
  diesem Repository, oder
- per E-Mail an mail@gradweight.ch.

Hilfreich sind eine Beschreibung, betroffene Version, Schritte zur Reproduktion und, falls
bekannt, ein Vorschlag zur Behebung. Wir bestätigen den Eingang in der Regel innert fünf
Arbeitstagen und stimmen den Zeitpunkt einer Veröffentlichung mit Ihnen ab.

## Besonders relevante Bereiche

- Umgehung der Zugriffskontrolle (Treffer, Scores, Enthaltungsgründe oder Antworten, die
  von nicht freigegebenen Dokumenten abhängen)
- SQL-Injection im pgvector-Adapter
- Ausgaben, die die Belegprüfung trotz ungültiger Zitate oder erfundener Zahlen passieren

Bekannte, dokumentierte Grenzen (zum Beispiel Laufzeit-Seitenkanäle) stehen im README im
Abschnitt «Grenzen».
