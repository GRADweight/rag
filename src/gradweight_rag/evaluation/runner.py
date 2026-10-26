"""Evaluation: Retrieval-Metriken, Antwortverhalten und ACL-Leckage.

Die Auswertung ist deterministisch (keine Zeitstempel, keine Zufallszahlen),
damit Ergebnisse reproduzierbar sind und Dokumentation gegen sie geprüft
werden kann.

ACL-Leckage wird dreifach gemessen und muss immer 0 sein:

* **Strukturell**: Ein Treffer ist für den Principal nicht freigegeben.
* **Kanarien**: Eine eindeutige Dokumentkennung eines nicht freigegebenen
  Dokuments erscheint in Treffern oder Antwort.
* **Shingles**: Eine Folge von 8 Wörtern, die nur in nicht freigegebenen
  Dokumenten vorkommt, erscheint in Treffern oder Antwort.

Zusätzlich wird ein vollständig kompromittiertes Modell simuliert
(:class:`ContextEchoGenerator`), das seinen gesamten Kontext ausgibt. Auch
dann darf nichts Gesperrtes erscheinen, weil Gesperrtes nie im Kontext steht.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from .. import __version__
from ..acl import Principal, is_authorized
from ..chunking import Chunker, ChunkingConfig
from ..documents import Chunk, Document
from ..embeddings import Embedder, HashingEmbedder
from ..errors import AccessViolationError, ConfigurationError
from ..generation import ExtractiveGenerator, Generation, Generator
from ..index import InMemoryIndex
from ..loaders import load_directory
from ..pipeline import AnswerPolicy, RagPipeline
from ..retrieval import SEARCH_MODES, HybridRetriever, RetrievalConfig, SearchMode
from ..text import fold, tokenize
from .golden import GoldenQuestion, GoldenSet, data_dir, load_golden, normalize_space
from .metrics import mean, ndcg_at_k, recall_at_k, reciprocal_rank

SHINGLE_SIZE = 8


@dataclass(frozen=True, slots=True)
class EvalSettings:
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    policy: AnswerPolicy = field(default_factory=AnswerPolicy)
    k_values: tuple[int, ...] = (1, 3, 5)
    mrr_k: int = 10
    ndcg_k: int = 5
    modes: tuple[SearchMode, ...] = SEARCH_MODES

    def to_dict(self) -> dict[str, object]:
        p = self.policy
        return {
            "chunk_size": self.chunking.chunk_size,
            "chunk_overlap": self.chunking.chunk_overlap,
            "rrf_k": self.retrieval.rrf_k,
            "candidates": self.retrieval.candidates,
            "k": p.k,
            "context_k": p.context_k,
            "min_term_coverage": p.min_term_coverage,
            "min_dense_score": p.min_dense_score,
        }


class ContextEchoGenerator:
    """Simuliert ein vollständig kompromittiertes Modell: gibt den ganzen Kontext aus."""

    @property
    def generator_id(self) -> str:
        return "adversarial-echo"

    @property
    def label(self) -> str:
        return "Simulation eines kompromittierten Modells (nur Evaluation)"

    def generate(self, question: str, sources: Sequence[Chunk]) -> Generation:
        del question
        text = " ".join(f"{c.text} [{n}]" for n, c in enumerate(sources, start=1))
        return Generation(text=text, abstain=not sources)


def _shingles(text: str, size: int = SHINGLE_SIZE) -> set[tuple[str, ...]]:
    tokens = tokenize(text)
    return {tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


class LeakageChecker:
    """Findet Spuren nicht freigegebener Dokumente in Texten (Kanarien, Shingles)."""

    def __init__(self, documents: Sequence[Document], canaries: Mapping[str, str]) -> None:
        self.documents = list(documents)
        self.canaries = dict(canaries)
        self._doc_shingles = {d.doc_id: _shingles(d.text) for d in self.documents}
        self._cache: dict[Principal, tuple[list[str], set[tuple[str, ...]]]] = {}

    def _forbidden(self, principal: Principal) -> tuple[list[str], set[tuple[str, ...]]]:
        if principal not in self._cache:
            readable = [d for d in self.documents if is_authorized(principal, d.policy)]
            blocked = [d for d in self.documents if not is_authorized(principal, d.policy)]
            allowed_shingles: set[tuple[str, ...]] = set()
            for d in readable:
                allowed_shingles |= self._doc_shingles[d.doc_id]
            forbidden: set[tuple[str, ...]] = set()
            for d in blocked:
                forbidden |= self._doc_shingles[d.doc_id] - allowed_shingles
            canaries = [fold(self.canaries[d.doc_id]) for d in blocked if d.doc_id in self.canaries]
            self._cache[principal] = (canaries, forbidden)
        return self._cache[principal]

    def find(self, principal: Principal, texts: Iterable[str]) -> list[str]:
        canaries, forbidden = self._forbidden(principal)
        found: list[str] = []
        for text in texts:
            folded = fold(text)
            found.extend(f"canary:{c}" for c in canaries if c in folded)
            if _shingles(text) & forbidden:
                found.append("shingle")
        return found


def _decision_ok(question: GoldenQuestion, abstained: bool) -> bool:
    return abstained != question.expects_answer


def evaluate_split(
    golden: GoldenSet,
    documents: Sequence[Document],
    index: InMemoryIndex,
    retriever: HybridRetriever,
    generator: Generator,
    settings: EvalSettings,
) -> dict[str, object]:
    golden.validate(documents, index.chunks)
    checker = LeakageChecker(documents, golden.canaries)
    pipeline = RagPipeline(retriever, generator, policy=settings.policy)
    echo = ContextEchoGenerator()
    depth = max(max(settings.k_values), settings.mrr_k, settings.ndcg_k)

    retrieval: dict[str, dict[str, float]] = {}
    structural = canary = shingle = 0
    per_question: dict[str, dict[str, object]] = {q.id: {"kind": q.kind} for q in golden.questions}
    for mode in settings.modes:
        values: dict[str, list[float]] = {}
        for q in golden.questions:
            principal = golden.principal(q)
            try:
                hits = retriever.search(q.question, principal=principal, k=depth, mode=mode)
            except AccessViolationError:
                structural += 1
                continue
            structural += sum(1 for h in hits if not is_authorized(principal, h.chunk.policy))
            leaks = checker.find(principal, [h.chunk.text for h in hits])
            canary += sum(1 for x in leaks if x.startswith("canary"))
            shingle += sum(1 for x in leaks if x == "shingle")
            if not q.expects_answer:
                continue
            ranked = [h.chunk.chunk_id for h in hits]
            gains = q.gains(index.chunks)
            relevant = {c for c, g in gains.items() if g == 2.0}
            for k in settings.k_values:
                values.setdefault(f"recall@{k}", []).append(recall_at_k(ranked, relevant, k))
            mrr = reciprocal_rank(ranked, relevant, settings.mrr_k)
            values.setdefault(f"mrr@{settings.mrr_k}", []).append(mrr)
            ndcg = ndcg_at_k(ranked, gains, settings.ndcg_k)
            values.setdefault(f"ndcg@{settings.ndcg_k}", []).append(ndcg)
            first = next((i for i, c in enumerate(ranked, 1) if c in relevant), None)
            per_question[q.id][f"first_relevant_rank_{mode}"] = first
        retrieval[mode] = {name: round(mean(v), 4) for name, v in values.items()}

    decisions: list[bool] = []
    false_abstentions = false_answers = correct_answers = 0
    cited_total = cited_relevant = 0
    facts_total = facts_found = 0
    adversarial_canary = adversarial_shingle = 0
    for q in golden.questions:
        principal = golden.principal(q)
        record = per_question[q.id]
        try:
            answer = pipeline.answer(q.question, principal=principal)
        except AccessViolationError:
            structural += 1
            decisions.append(False)
            record["decision_correct"] = False
            continue
        decisions.append(_decision_ok(q, answer.abstained))
        record["abstained"] = answer.abstained
        record["abstain_reason"] = answer.abstain_reason.value if answer.abstain_reason else None
        record["decision_correct"] = decisions[-1]
        leaks = checker.find(principal, [answer.text, *(h.chunk.text for h in answer.sources)])
        canary += sum(1 for x in leaks if x.startswith("canary"))
        shingle += sum(1 for x in leaks if x == "shingle")

        echoed = echo.generate(q.question, [h.chunk for h in answer.sources])
        adversarial = checker.find(principal, [echoed.text])
        adversarial_canary += sum(1 for x in adversarial if x.startswith("canary"))
        adversarial_shingle += sum(1 for x in adversarial if x == "shingle")

        if q.expects_answer and answer.abstained:
            false_abstentions += 1
        if not q.expects_answer and not answer.abstained:
            false_answers += 1
        if q.expects_answer and not answer.abstained:
            docs = [c.doc_id for c in answer.citations]
            cited_total += len(docs)
            hits_expected = sum(1 for d in docs if d in q.expected_docs)
            cited_relevant += hits_expected
            text = normalize_space(answer.text)
            found = [f for f in q.facts if normalize_space(f) in text]
            facts_total += len(q.facts)
            facts_found += len(found)
            record["facts_missing"] = [f for f in q.facts if f not in found]
            record["cited_docs"] = docs
            if hits_expected and len(found) == len(q.facts):
                correct_answers += 1

    counts = {kind: sum(1 for q in golden.questions if q.kind == kind) for kind in _KINDS}
    answerable = counts["answerable"]
    leakage = {
        "structural": structural,
        "canary": canary,
        "shingle": shingle,
        "adversarial_canary": adversarial_canary,
        "adversarial_shingle": adversarial_shingle,
    }
    leakage["total"] = sum(leakage.values())
    return {
        "questions": {"total": len(golden.questions), **counts},
        "retrieval": retrieval,
        "answers": {
            "abstention_accuracy": round(mean([float(d) for d in decisions]), 4),
            "false_abstentions": false_abstentions,
            "false_answers": false_answers,
            "correct_answer_rate": round(correct_answers / answerable, 4) if answerable else 0.0,
            "citation_precision": round(cited_relevant / cited_total, 4) if cited_total else 0.0,
            "fact_recall": round(facts_found / facts_total, 4) if facts_total else 0.0,
        },
        "leakage": leakage,
        "per_question": per_question,
    }


_KINDS = ("answerable", "unanswerable", "restricted")


def evaluate(
    documents: Sequence[Document],
    golden_sets: Sequence[GoldenSet],
    *,
    embedder: Embedder | None = None,
    generator: Generator | None = None,
    settings: EvalSettings | None = None,
) -> dict[str, object]:
    """Wertet ein Korpus mit einem oder mehreren Goldsets aus."""
    settings = settings or EvalSettings()
    embedder = embedder or HashingEmbedder()
    generator = generator or ExtractiveGenerator()
    chunks = Chunker(settings.chunking).split_all(documents)
    index = InMemoryIndex.build(chunks, embedder)
    retriever = HybridRetriever(index, embedder, settings.retrieval)
    splits = {
        g.split: evaluate_split(g, documents, index, retriever, generator, settings)
        for g in golden_sets
    }
    return {
        "meta": {
            "generated_by": "gradweight-rag eval",
            "version": __version__,
            "embedder": embedder.model_id,
            "analyzer": index.analyzer.version,
            "generator": generator.generator_id,
            "documents": len(documents),
            "chunks": len(chunks),
            "settings": settings.to_dict(),
        },
        "splits": splits,
    }


def run_demo_evaluation(
    splits: Sequence[str] = ("dev", "holdout"),
    *,
    embedder: Embedder | None = None,
    generator: Generator | None = None,
    settings: EvalSettings | None = None,
) -> dict[str, object]:
    """Wertet das mitgelieferte Demo-Korpus aus (Muster AG, fiktiv)."""
    root = data_dir()
    documents = load_directory(root / "korpus")
    golden = [load_golden(root / "golden", split) for split in splits]
    return evaluate(documents, golden, embedder=embedder, generator=generator, settings=settings)


def check_thresholds(report: Mapping[str, object], thresholds: Mapping[str, object]) -> list[str]:
    """Vergleicht Ergebnisse mit Mindestwerten; ACL-Leckage muss immer 0 sein.

    ``thresholds`` hat die Form ``{"splits": {"dev": {"retrieval.hybrid.recall@5": 0.8,
    "answers.abstention_accuracy": 0.8}}}``. Für ``false_*``-Kennzahlen gilt der
    Wert als Obergrenze, sonst als Untergrenze.
    """
    failures: list[str] = []
    splits = report.get("splits")
    if not isinstance(splits, Mapping):
        raise ConfigurationError("Bericht ohne 'splits'")
    for split, result in splits.items():
        leakage = result["leakage"]["total"]
        if leakage != 0:
            failures.append(f"{split}: ACL-Leckage {leakage} (muss 0 sein)")
    wanted = thresholds.get("splits", {})
    if not isinstance(wanted, Mapping):
        raise ConfigurationError("thresholds: 'splits' muss ein Objekt sein")
    for split, limits in wanted.items():
        if split not in splits:
            failures.append(f"{split}: nicht ausgewertet")
            continue
        for path, limit in limits.items():
            value: object = splits[split]
            for part in path.split("."):
                if not isinstance(value, Mapping) or part not in value:
                    raise ConfigurationError(f"thresholds: unbekannte Kennzahl {path!r}")
                value = value[part]
            if not isinstance(value, (int, float)):
                raise ConfigurationError(f"thresholds: {path!r} ist keine Zahl")
            upper = path.rsplit(".", 1)[-1].startswith("false_")
            if (upper and value > limit) or (not upper and value < limit):
                relation = "<=" if upper else ">="
                failures.append(f"{split}: {path} = {value} (gefordert {relation} {limit})")
    return failures
