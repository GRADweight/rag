# Hinweise zum revidierten Datenschutzgesetz (revDSG)

Diese Hinweise ordnen technische Eigenschaften der Bibliothek ein. Sie sind keine
Rechtsberatung und ersetzen keine Prüfung des konkreten Einsatzes. Das revidierte
Datenschutzgesetz (DSG, SR 235.1) und die Datenschutzverordnung (DSV, SR 235.11) sind seit
dem 1. September 2023 in Kraft.

## Zugriffskontrolle

Art. 8 DSG verlangt eine dem Risiko angemessene Datensicherheit durch technische und
organisatorische Massnahmen. Art. 3 Abs. 1 Bst. a DSV nennt als Ziel unter anderem, dass
berechtigte Personen nur auf diejenigen Personendaten Zugriff haben, die sie für die
Erfüllung ihrer Aufgaben benötigen (Zugriffskontrolle).

Beitrag der Bibliothek: Jede Suche läuft für einen Principal; nicht freigegebene Abschnitte
werden vor dem Ranking entfernt und erreichen weder das Sprachmodell noch die Antwort
(siehe [zugriffskontrolle.md](zugriffskontrolle.md)). Voraussetzungen, die die Bibliothek
nicht erfüllen kann: korrekte Zugriffsregeln in den Quellen, korrekte Authentifizierung in
der Anwendung und erneutes Indexieren nach Rechteänderungen.

## Datensparsamkeit und Voreinstellungen

Art. 6 Abs. 2 DSG (Verhältnismässigkeit) und Art. 7 Abs. 3 DSG (datenschutzfreundliche
Voreinstellungen) verlangen, die Bearbeitung auf das Nötige zu beschränken.

Voreinstellungen der Bibliothek:

* Das Zugriffsprotokoll speichert den Fragetext nicht (`query_logging="none"`). Die
  Option `"sha256"` speichert einen Hashwert; das ist eine Pseudonymisierung, keine
  Anonymisierung, weil kurze Fragen durch Ausprobieren rekonstruierbar sind.
* Die Antwort zeigt nur die zitierten Abschnitte, keine Scores.
* Der Index enthält nur, was indexiert wurde. Was nicht für Fragen gebraucht wird, sollte
  nicht indexiert werden; Löschungen in den Quellen erfordern erneutes Indexieren
  (In-Memory-Index) bzw. `delete_document` (pgvector).

## Protokollierung

Art. 4 DSV verlangt unter bestimmten Voraussetzungen eine Protokollierung, insbesondere
wenn besonders schützenswerte Personendaten in grossem Umfang automatisiert bearbeitet
werden oder ein Profiling mit hohem Risiko erfolgt und präventive Massnahmen den
Datenschutz nicht gewährleisten. Zu protokollieren sind dann mindestens Speichern,
Verändern, Lesen, Bekanntgeben, Löschen und Vernichten; die Protokolle sind mindestens ein
Jahr getrennt vom System aufzubewahren, das die Personendaten bearbeitet.

Beitrag der Bibliothek: `JsonlAuditSink` schreibt pro Anfrage Zeitpunkt, Benutzer,
Freigabestufe, Gruppen, die dem Generator übergebenen und die zitierten Abschnitte sowie
das Ergebnis (Antwort oder Enthaltung). Schlägt das Schreiben fehl, gibt die Pipeline keine
Antwort aus. Ob eine Pflicht besteht, wie lange aufzubewahren ist und wie die getrennte
Aufbewahrung umgesetzt wird, entscheidet der Verantwortliche. Das Indexieren selbst
protokolliert die Bibliothek nicht.

## Externe Dienste

Wer für Embeddings oder Antworten einen externen Anbieter nutzt, übermittelt ihm Fragen und
Textausschnitte. Das ist in der Regel eine Auftragsbearbeitung (Art. 9 DSG) und kann eine
Bekanntgabe ins Ausland sein (Art. 16 DSG). Die Bibliothek spricht OpenAI-kompatible APIs
an und funktioniert ebenso mit lokal betriebenen Modellen (Ollama, vLLM), bei denen keine
Daten das eigene System verlassen. Der extraktive Generator und die Hashing-Einbettung
arbeiten vollständig lokal.

## Quellen

* DSG, SR 235.1: <https://www.fedlex.admin.ch/eli/cc/2022/491/de>
* DSV, SR 235.11: <https://www.fedlex.admin.ch/eli/cc/2022/568/de>
* EDÖB, Empfehlung zur Protokollierung nach DSV (private Verantwortliche)
