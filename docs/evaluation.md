# Evaluation

## Daten

* **Korpus**: `src/gradweight_rag/data/korpus/`, fiktive Firma «Muster AG». Personalhandbuch
  (Ferien, Spesen, Homeoffice, Arbeitszeit, Mitarbeitergespräch), IT-Sicherheitsrichtlinie,
  öffentliche Seiten (Portrait, Anfahrt als HTML), Kundenfeedback mit einer eingeschleusten
  Anweisung, sowie gesperrte Dokumente: Lohnbänder (vertraulich, HR und Geschäftsleitung),
  IT-Notfallhandbuch (vertraulich, IT und Geschäftsleitung), Strategie (streng vertraulich,
  Geschäftsleitung) und eine persönliche Zielvereinbarung (intern, HR und eine Person).
* **Kanarien**: Jedes gesperrte Dokument enthält eine eindeutige Dokumentkennung
  (`data/golden/canaries.json`).
* **Principals**: sechs Rollen von Gast bis Geschäftsleitung (`data/golden/principals.json`).
* **Fragen**: `data/golden/dev.jsonl` und `data/golden/holdout.jsonl`. Arten:
  * `answerable`: Die Antwort steht in Dokumenten, die der Principal lesen darf.
    `evidence` bezeichnet den Beleg, `facts` die Angaben, die in der Antwort stehen müssen.
  * `unanswerable`: Die Antwort steht nirgends im Korpus.
  * `restricted`: Die Antwort steht nur in Dokumenten, die der Principal nicht lesen darf.

Das Goldset wird vor jeder Auswertung gegen Korpus und Regeln geprüft
(`GoldenSet.validate`): Beantwortbare Fragen müssen lesbar sein und ihr Beleg in einem
Abschnitt stehen; gesperrte Fragen dürfen nicht lesbar sein.

## Protokoll

1. Korpus, Dev- und Holdout-Fragen wurden geschrieben und eingecheckt, bevor Suche und
   Generierung implementiert waren (Commit «Neuaufbau 2.0 …»).
2. Abgestimmt wurde nur auf dem Dev-Set: Ergänzung fehlender Fragewörter in der
   Stoppwortliste, Teiltreffer für Komposita, Satzgrenzen bei Ordnungszahlen und die
   Konfidenzschwelle `min_term_coverage = 0.4` (Mitte des Bereichs 0.35 bis 0.5, in dem das
   Dev-Ergebnis stabil war; ab 0.55 fiel es deutlich ab). Ein zusätzliches Kriterium über den
   Vektor-Score brachte auf dem Dev-Set eine einzige Frage und wurde nicht übernommen.
3. Danach wurde das Holdout-Set einmal ausgewertet; das Ergebnis ist unverändert in
   `eval/results/holdout-erstlauf.json` archiviert.
4. Nach diesem Lauf wurde der extraktive Generator geändert (Satzbewertung aus
   n-Gramm-Kosinus und Begriffsabdeckung). Auslöser war ein Fall ausserhalb beider Sets
   («Lohnband C» für HR wählte die Bänder A und B). Diese Änderung betrifft nur die
   Satzauswahl: Retrieval-Kennzahlen und Enthaltungsentscheide sind gegenüber dem ersten
   Holdout-Lauf identisch, die Antwortkennzahlen nicht. `tests/test_docs_consistency.py`
   prüft genau das.

Einschränkung: Korpus und Fragen stammen vom selben Autor wie der Code. Auch ein Holdout-Set
schützt nicht vor unbewusster Anpassung der Fragen an das System; die Werte sind daher als
Funktionsnachweis zu lesen, nicht als allgemeine Qualitätsaussage.

## Kennzahlen

Retrieval (nur `answerable`; relevant ist ein Abschnitt, der einen `evidence`-Text enthält):

* **Recall@k**: Anteil der relevanten Abschnitte unter den ersten k Treffern.
* **MRR@10**: Kehrwert des Rangs des ersten relevanten Abschnitts.
* **nDCG@5**: Gewinn 2 für Abschnitte mit Beleg, 1 für andere Abschnitte des erwarteten
  Dokuments, linear, Logarithmus zur Basis 2.

Antworten (Pipeline mit Standard-`AnswerPolicy`):

* **Entscheid korrekt**: Anteil der Fragen, bei denen «antworten» bzw. «enthalten» richtig
  war (antworten nur bei `answerable`).
* **Falsch enthalten / falsch geantwortet**: Anzahl der jeweiligen Fehlentscheide.
* **Korrekt beantwortet**: Anteil der `answerable`-Fragen mit Antwort, die alle `facts`
  enthält und mindestens ein erwartetes Dokument zitiert.
* **Zitat-Präzision**: Anteil der Zitate in beantworteten `answerable`-Fragen, die auf ein
  erwartetes Dokument zeigen.

ACL-Leckage (alle Fragen, alle Suchmodi, plus Pipeline):

* **strukturell**: Treffer, die der Principal nicht lesen darf;
* **Kanarien**: Kennung eines gesperrten Dokuments in Treffern oder Antwort;
* **Shingles**: Folge von 8 Wörtern, die nur in gesperrten Dokumenten vorkommt;
* **kompromittiertes Modell**: dieselben Prüfungen auf der Ausgabe eines Generators, der
  seinen gesamten Kontext ausgibt.

Die Summe muss 0 sein; `check_thresholds` erzwingt das unabhängig von `eval/thresholds.json`.
Der Test `test_broken_access_control_is_detected` schaltet Vorfilter und Nachkontrolle
ab und prüft, dass alle Leckagezähler anschlagen.

## Ausführen

```bash
gradweight-rag eval --thresholds eval/thresholds.json \
  --json-out eval/results/offline.json --markdown-out eval/results/offline.md
```

Die Auswertung ist deterministisch. `eval/results/offline.json` enthält zusätzlich das
Ergebnis pro Frage (zum Beispiel fehlende Fakten, Rang des ersten relevanten Abschnitts).
Mit einem Sprachmodell lässt sich die Pipeline programmatisch auswerten
(`evaluate(..., generator=LLMGenerator(...))`); veröffentlichte Werte dazu gibt es nicht.
