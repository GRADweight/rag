# Zugriffskontrolle

Dieses Dokument beschreibt das Zugriffsmodell von `gradweight-rag`, die zugesicherten
Eigenschaften, wie sie geprüft werden, und was ausdrücklich nicht abgedeckt ist.

## Modell

| Begriff | Bedeutung | Code |
|---|---|---|
| Klassifizierung | öffentlich < intern < vertraulich < streng vertraulich | `Classification` |
| Zugriffsregel | Klassifizierung, freigegebene Gruppen, freigegebene Benutzer | `AccessPolicy` |
| Principal | Benutzer-ID, Gruppen, Freigabestufe | `Principal` |
| Pseudogruppe `*` | alle angemeldeten Principals | `EVERYONE` |

Entscheidungsregel (`is_authorized`):

```
lesen  ⇔  freigabestufe ≥ klassifizierung
          UND ( benutzer ∈ regel.benutzer  ODER  (gruppen ∪ {*}) ∩ regel.gruppen ≠ ∅ )
```

Folgen:

* Eine Regel ohne Gruppen und Benutzer gibt niemandem Zugriff.
* Eine namentliche Freigabe ersetzt die Freigabestufe nicht.
* Mehr Gruppen oder eine höhere Freigabestufe verringern den Zugriff nie
  (Eigenschaftstest `test_more_rights_never_reduce_access`).
* Kennungen werden exakt verglichen, Gross- und Kleinschreibung zählen. `*` ist als
  Gruppe eines Principals und als Benutzer verboten.

## Herkunft der Regeln

Beim Laden erhält jedes Dokument genau eine Regel:

1. **Basisregel**: erste passende Regel aus `acl.json`, sonst die ausdrücklich übergebene
   Standardregel (`--default-classification`). Pfadmuster werden ohne Rücksicht auf Gross-
   und Kleinschreibung, nach Unicode-NFC und mit `/` als Trenner verglichen (`HR/lohn.md`
   fällt unter `hr/**`).
2. **Dokumentregel** (optional): Front Matter mit `klassifizierung`, `gruppen`, `benutzer`
   (gleichwertig `classification`, `groups`, `users`) oder HTML-Meta `gw-classification`,
   `gw-groups`, `gw-users` im `<head>`. Sie darf die Basisregel nur verschärfen
   (`AccessPolicy.narrows`: Stufe mindestens gleich hoch, Gruppen und Benutzer eine
   Teilmenge, ausser die Basisregel gibt `*` frei). Ein Eigenschaftstest prüft, dass eine
   verschärfende Regel nie jemandem Zugriff gibt, den die Basisregel ausschliesst.

Das Laden bricht mit `IngestError` ab, wenn

* keine Regel gilt (es gibt keine stillschweigende Voreinstellung),
* die Dokumentregel die Basisregel lockert,
* eine Zugriffsangabe ausserhalb eines gültigen Kopfs steht (etwa weil der Kopf nicht mit
  `---` beginnt; bei PDF, wenn der Text eine höhere Klassifizierung nennt als die Regel),
* ein Schlüssel oder eine Meta-Angabe doppelt vorkommt, eine Liste nicht lesbar ist oder
  eine `gw-*`-Meta-Angabe ausserhalb von `<head>` steht.

Der Kopf darf nach einem BOM und Leerzeilen beginnen, Leerzeichen nach `---` und
Windows-Zeilenenden sind erlaubt; Listen sind als `[a, b]`, als eingerückte `- a`-Zeilen
oder kommagetrennt zulässig. `load_file` braucht mit `acl.json` den relativen Pfad
(`root=` oder `doc_id=`). Symbolische Links und versteckte Pfade werden nicht verfolgt.

Diese Regeln stammen aus einem externen Review, das mehrere Wege fand, auf denen ein
falsch geschriebener Kopf zuvor still ignoriert wurde und eine allgemeinere Ordnerregel
griff. Jeder dieser Fälle ist als Regressionstest in `tests/test_loaders.py` erfasst.

## Herkunft des Principals

Der Principal ist ein Pflichtargument von `search` und `answer`; es gibt keinen
Standardwert. Er muss aus dem authentifizierten Kontext der Anwendung stammen. Das
Beispiel `examples/http_api.py` zeigt das Muster: Ein `PrincipalVerifier` bildet den
`Authorization`-Header auf einen Principal ab; der Anfragekörper erlaubt nur das Feld
`question`. Ein Test prüft am OpenAPI-Schema, dass die Route keine Query-Parameter hat.

Beim Bau des Beispiels trat genau dieser Fehler auf: Mit
`from __future__ import annotations` wertete FastAPI die lokal definierte Abhängigkeit
nicht aus und machte `principal` zum Query-Parameter. Der Test
`test_principal_is_not_a_request_parameter` verhindert einen Rückfall.

## Zugesicherte Eigenschaften

| Eigenschaft | Umsetzung | Prüfung |
|---|---|---|
| Vorfilter | `InMemoryIndex.view(principal)` bestimmt die freigegebenen Abschnitte; BM25, Vektorsuche, Fusion, Reranker und MMR sehen nur diese | `test_no_hit_ever_violates_the_acl` (zufällige Korpora) |
| Statistik-Isolation | `N`, Dokumentfrequenz und mittlere Länge von BM25 nur über die Sicht; Hashing-Einbettung ohne IDF; Gleichstände nach `chunk_id` | `test_bm25_matches_hand_computation` |
| Nicht-Interferenz | Treffer, Ränge, alle Scores und Antworten sind identisch, ob gesperrte Dokumente im Index liegen oder nicht, auch bei anderer Dokumentreihenfolge | `test_unauthorized_documents_do_not_influence_results`, `..._answers` |
| Nachkontrolle | `enforce_authorized` prüft jeden Treffer vor der Weitergabe; Verstoss → `AccessViolationError` | `test_post_check_catches_a_broken_prefilter`, `test_post_check_in_pipeline` |
| Reranker | erhält nur freigegebene Treffer und darf keine neuen zurückgeben | `test_reranker_cannot_inject_new_hits` |
| Einheitliche Enthaltung | gleiche Meldung für «nicht vorhanden» und «nicht freigegeben» | `test_restricted_and_unknown_get_identical_abstention` |
| Kompromittiertes Modell | ein Modell, das jeder eingeschleusten Anweisung folgt und seinen ganzen Kontext ausgibt, gibt keine gesperrten Inhalte aus | `test_prompt_injection_cannot_reach_restricted_content`, Evaluation (`adversarial_*`) |
| Datenbank | Filter in jeder SQL-Abfrage, Werte nur als Parameter, Nachkontrolle jeder Zeile; Nicht-Interferenz nur bei exakter Suche (Standard), nicht mit HNSW; Zeilenrichtlinie über Sitzungsvariablen schützt nicht vor SQL-Zugriff als Abfragerolle, die über Datenbankrollen schon | `tests/test_pgvector.py`, `tests/test_pgvector_integration.py`, [pgvector.md](pgvector.md) |

Warum Statistik-Isolation nötig ist: Würde BM25 die Dokumentfrequenz über den ganzen
Index berechnen, veränderte ein vertrauliches Dokument mit dem Wort «Lohnband» die
Gewichtung dieses Worts für alle. Wer Scores sieht (zum Beispiel über eine API, die sie
ausgibt), könnte durch Vergleich von Anfragen auf die Existenz von Begriffen in gesperrten
Dokumenten schliessen.

## Bedrohungsmodell

Angenommen wird:

* Die Anwendung authentifiziert Benutzer korrekt und bildet Gruppen und Freigabestufe
  richtig ab.
* Die Zugriffsregeln in den Quellen sind korrekt gepflegt.
* Die Indexdatei bzw. die Datenbank ist vor unbefugtem direktem Zugriff geschützt.

Abgedeckt sind:

* Fragen eines angemeldeten Benutzers, die auf gesperrte Inhalte zielen, auch über
  Umwege (ähnliche Begriffe, Rangfolgen, Scores, Enthaltungsgründe).
* Indirekte Prompt-Injection in freigegebenen Dokumenten: Sie kann die Antwort
  verfälschen, aber keine gesperrten Inhalte hervorbringen, weil diese nie im Prompt
  stehen.
* Fehlerhafte Filter in der Datenbank (Nachkontrolle in Python).
* Mit pgvector und exakter Suche: Ränge und Trefferzahl, die von gesperrten Zeilen
  abhängen würden.

Nicht abgedeckt sind:

* Laufzeit-Seitenkanäle: Die Antwortzeit hängt von der Gesamtgrösse des Index ab.
* pgvector mit approximativer HNSW-Suche: Trefferzahl hängt von gesperrten (auch gelöschten,
  noch nicht per VACUUM entfernten) Zeilen ab.
* SQL-Zugriff mit den Zugangsdaten der Abfragerolle, wenn die Zeilenrichtlinie über
  Sitzungsvariablen arbeitet.
* Rechteänderungen ohne erneutes Indexieren.
* Kompromittierte Anwendung oder Zugriff auf die Indexdatei.
* Falsche Antworten aus freigegebenen Quellen (das ist eine Qualitätsfrage, siehe
  Belegprüfung).

## Warum keine Signaturliste gegen Prompt-Injection

Version 1.0.0 enthielt eine Liste von 16 Zeichenketten («ignore all previous
instructions», «select * from» usw.), die Anfragen blockieren sollte. Solche Listen sind
leicht zu umgehen (andere Sprache, Umschreibung, Tippfehler) und blockieren zugleich
harmlose Fragen. Sie wurde entfernt. Der Schutz vertraulicher Inhalte beruht stattdessen
darauf, dass diese Inhalte gar nicht in den Prompt gelangen; gegen verfälschte Antworten
aus freigegebenen Quellen helfen Spotlighting, die strikte JSON-Prüfung und die
Belegprüfung. Wer eine zusätzliche Eingabeprüfung möchte, kann sie vor
`RagPipeline.answer` in der Anwendung einbauen.
