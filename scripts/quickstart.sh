#!/usr/bin/env bash
# Schnellstart aus der README. CI führt dieses Skript gegen das installierte Wheel aus;
# tests/test_docs_consistency.py prüft, dass der README-Block identisch ist.
set -euo pipefail
cd "$(mktemp -d)"

gradweight-rag demo-corpus korpus
gradweight-rag ingest korpus --index index.json.gz

# Mitarbeiterin (intern): beantwortet mit Quelle
gradweight-rag query "Wie viele Ferientage haben Lernende?" --index index.json.gz \
  --user a.keller --group mitarbeitende --clearance intern

# Dieselbe Mitarbeiterin fragt nach vertraulichen Lohnbändern: Enthaltung
gradweight-rag query "Wie hoch ist das Lohnband C?" --index index.json.gz \
  --user a.keller --group mitarbeitende --clearance intern

# HR (vertraulich): dieselbe Frage wird beantwortet
gradweight-rag query "Wie hoch ist das Lohnband C?" --index index.json.gz \
  --user b.meier --group hr --clearance vertraulich
