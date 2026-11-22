# Mitwirken

Beiträge sind willkommen. Für grössere Änderungen bitte zuerst ein Issue eröffnen.

## Einrichtung

```bash
uv venv && uv pip install -e ".[dev]"
```

## Vor jedem Pull Request

```bash
ruff check . && ruff format --check .
mypy
pytest --cov
gradweight-rag eval --thresholds eval/thresholds.json
```

Ändert sich das Verhalten von Suche oder Generierung, die Ergebnisse neu erzeugen und den
Block zwischen `<!-- eval:start -->` und `<!-- eval:end -->` im README ersetzen:

```bash
gradweight-rag eval --json-out eval/results/offline.json --markdown-out eval/results/offline.md
```

`tests/test_docs_consistency.py` schlägt fehl, wenn README, Ergebnisdateien und Code
auseinanderlaufen.

## Konventionen

- Code-Bezeichner Englisch, Dokumentation und Kommentare Deutsch (Schweizer
  Rechtschreibung mit «ss»).
- Jede neue Eigenschaft braucht Tests; Zugriffskontrolle mit Eigenschaftstests
  (Hypothesis).
- Keine Netzwerkzugriffe in Tests; externe Dienste über injizierbare Transports oder einen
  lokalen Server auf 127.0.0.1.
- Abstimmungen am Verfahren nur auf dem Dev-Set; `data/golden/holdout.jsonl` wird nicht zum
  Abstimmen verwendet.
- Nur erfundene oder öffentliche Daten, keine Geheimnisse im Repository.
