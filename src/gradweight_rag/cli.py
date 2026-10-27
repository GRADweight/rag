"""Kommandozeile: ``gradweight-rag ingest | query | eval | demo-corpus``.

Die CLI ist ein Entwicklungs- und Prüfwerkzeug. Bei ``query`` wird der
Principal per Option angegeben; wer die CLI ausführen kann, hat ohnehin
Lesezugriff auf die Indexdatei. In Anwendungen stammt der Principal aus der
Authentifizierung (siehe :mod:`gradweight_rag.auth`), nie aus Anfrageparametern.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from . import __version__
from .acl import AccessPolicy, Principal
from .audit import JsonlAuditSink
from .chunking import Chunker, ChunkingConfig
from .embeddings import Embedder, HashingEmbedder, OpenAICompatibleEmbedder, embedder_from_config
from .errors import RagError
from .evaluation import check_thresholds, data_dir, render_markdown, run_demo_evaluation
from .generation import ExtractiveGenerator, Generator, LLMGenerator
from .index import InMemoryIndex
from .llm import OpenAICompatibleChat
from .loaders import load_directory
from .pipeline import AnswerPolicy, RagPipeline
from .retrieval import SEARCH_MODES, HybridRetriever, RetrievalConfig


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gradweight-rag",
        description="Berechtigungsbewusstes RAG: indexieren, abfragen, evaluieren.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Verzeichnis indexieren")
    ingest.add_argument("directory", type=Path)
    ingest.add_argument("--index", type=Path, required=True, help="Zieldatei (.json oder .json.gz)")
    ingest.add_argument("--acl-manifest", type=Path, help="acl.json (Standard: im Verzeichnis)")
    ingest.add_argument("--default-classification", help="Regel für Dateien ohne eigene Regel")
    ingest.add_argument("--default-group", action="append", default=[], dest="default_groups")
    ingest.add_argument("--chunk-size", type=int, default=800)
    ingest.add_argument("--chunk-overlap", type=int, default=120)
    ingest.add_argument("--embedder", choices=["hashing", "openai"], default="hashing")
    ingest.add_argument("--embed-base-url", default="http://localhost:11434/v1")
    ingest.add_argument("--embed-model", default="nomic-embed-text")
    ingest.add_argument("--embed-api-key-env", help="Name der Umgebungsvariablen mit API-Schlüssel")
    ingest.add_argument("--embed-query-prefix", default="")
    ingest.add_argument("--embed-document-prefix", default="")

    query = sub.add_parser("query", help="Frage als Principal stellen")
    query.add_argument("question")
    query.add_argument("--index", type=Path, required=True)
    query.add_argument("--user", required=True, help="Benutzer-ID des Principals")
    query.add_argument("--group", action="append", default=[], dest="groups")
    query.add_argument(
        "--clearance", default="öffentlich", help="Freigabestufe (Standard: öffentlich)"
    )
    query.add_argument("--k", type=int, default=5, help="Anzahl Treffer (nur --retrieval-only)")
    query.add_argument("--mode", choices=SEARCH_MODES, default="hybrid")
    query.add_argument("--retrieval-only", action="store_true", help="nur Treffer ausgeben")
    query.add_argument("--min-coverage", type=float, default=AnswerPolicy().min_term_coverage)
    query.add_argument("--llm-base-url", help="OpenAI-kompatible API; ohne: extraktive Antwort")
    query.add_argument("--llm-model", default="llama3.1:8b")
    query.add_argument("--llm-api-key-env")
    query.add_argument("--audit-log", type=Path, help="Zugriffe als JSON-Zeilen protokollieren")
    query.add_argument("--json", action="store_true", help="Ausgabe als JSON")

    evaluate = sub.add_parser("eval", help="Demo-Korpus evaluieren")
    evaluate.add_argument("--split", choices=["dev", "holdout", "all"], default="all")
    evaluate.add_argument("--json-out", type=Path)
    evaluate.add_argument("--markdown-out", type=Path)
    evaluate.add_argument("--thresholds", type=Path, help="Mindestwerte; Verletzung = Exit 1")

    demo = sub.add_parser("demo-corpus", help="Demo-Korpus (Muster AG, fiktiv) kopieren")
    demo.add_argument("destination", type=Path)
    return parser


def _ingest(args: argparse.Namespace, out: TextIO) -> int:
    default_policy = None
    if args.default_classification:
        default_policy = AccessPolicy.create(
            args.default_classification, groups=args.default_groups
        )
    documents = load_directory(
        args.directory, manifest=args.acl_manifest, default_policy=default_policy
    )
    chunks = Chunker(ChunkingConfig(args.chunk_size, args.chunk_overlap)).split_all(documents)
    embedder: Embedder
    if args.embedder == "openai":
        embedder = OpenAICompatibleEmbedder(
            base_url=args.embed_base_url,
            model=args.embed_model,
            api_key_env=args.embed_api_key_env,
            query_prefix=args.embed_query_prefix,
            document_prefix=args.embed_document_prefix,
        )
    else:
        embedder = HashingEmbedder()
    index = InMemoryIndex.build(chunks, embedder)
    index.save(args.index)
    print(
        f"{len(documents)} Dokumente, {len(chunks)} Abschnitte indexiert: {args.index} "
        f"(Embedder {embedder.model_id})",
        file=out,
    )
    return 0


def _query(args: argparse.Namespace, out: TextIO) -> int:
    principal = Principal.create(args.user, groups=args.groups, clearance=args.clearance)
    stored = InMemoryIndex.load(args.index)
    embedder = embedder_from_config(stored.embedder_config)
    retriever = HybridRetriever(stored, embedder, RetrievalConfig(mode=args.mode))
    if args.retrieval_only:
        hits = retriever.search(args.question, principal=principal, k=args.k)
        if args.json:
            print(json.dumps([h.to_dict() for h in hits], ensure_ascii=False, indent=2), file=out)
        else:
            for hit in hits:
                print(f"[{hit.rank}] {hit.chunk.location} (Score {hit.score:.4f})", file=out)
                print(f"    {hit.chunk.text[:200]}", file=out)
            if not hits:
                print("Keine freigegebenen Treffer.", file=out)
        return 0
    generator: Generator
    if args.llm_base_url:
        generator = LLMGenerator(
            OpenAICompatibleChat(
                base_url=args.llm_base_url, model=args.llm_model, api_key_env=args.llm_api_key_env
            )
        )
    else:
        generator = ExtractiveGenerator()
    pipeline = RagPipeline(
        retriever,
        generator,
        policy=AnswerPolicy(min_term_coverage=args.min_coverage),
        audit=JsonlAuditSink(args.audit_log) if args.audit_log else None,
    )
    answer = pipeline.answer(args.question, principal=principal)
    if args.json:
        print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2), file=out)
        return 0
    print(answer.text, file=out)
    if not answer.abstained:
        print(f"\nArt der Antwort: {answer.label}", file=out)
        print("Quellen:", file=out)
        for citation in answer.citations:
            print(f"[{citation.number}] {citation.location}", file=out)
    return 0


def _eval(args: argparse.Namespace, out: TextIO) -> int:
    splits = ("dev", "holdout") if args.split == "all" else (args.split,)
    report = run_demo_evaluation(splits)
    markdown = render_markdown(report)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")
    print(markdown, file=out)
    if args.thresholds:
        thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
        failures = check_thresholds(report, thresholds)
        for failure in failures:
            print(f"SCHWELLE VERLETZT: {failure}", file=out)
        if failures:
            return 1
        print("Alle Schwellen eingehalten, ACL-Leckage 0.", file=out)
    return 0


def _demo_corpus(args: argparse.Namespace, out: TextIO) -> int:
    destination: Path = args.destination
    if destination.exists() and any(destination.iterdir()):
        print(f"Ziel ist nicht leer: {destination}", file=sys.stderr)
        return 2
    shutil.copytree(data_dir() / "korpus", destination, dirs_exist_ok=True)
    print(f"Demo-Korpus (fiktiv) nach {destination} kopiert.", file=out)
    return 0


def main(argv: Sequence[str] | None = None, out: TextIO | None = None) -> int:
    args = _build_parser().parse_args(argv)
    stream = out or sys.stdout
    handlers = {"ingest": _ingest, "query": _query, "eval": _eval, "demo-corpus": _demo_corpus}
    try:
        return handlers[args.command](args, stream)
    except RagError as exc:
        print(f"Fehler: {exc}", file=sys.stderr)
        return 1
