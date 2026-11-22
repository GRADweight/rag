"""RAG-Pipeline: Suche mit Principal, Generierung, Belegprüfung, Enthaltung.

Die Pipeline gibt entweder eine belegte Antwort oder die feste Enthaltung
:data:`ABSTAIN_MESSAGE` aus. Die Enthaltung lautet immer gleich, egal ob es
zur Frage nichts gibt oder ob es nur nicht freigegeben ist. So verrät die
Antwort nicht, ob ein gesperrtes Dokument existiert.
"""

from __future__ import annotations

import enum
import logging
from collections.abc import Sequence
from dataclasses import dataclass

from .acl import Principal
from .audit import AuditSink, QueryLogging, make_event
from .errors import ConfigurationError
from .generation import Generator
from .grounding import GroundingReport, check_grounding
from .retrieval import Hit, Retriever, enforce_authorized

logger = logging.getLogger(__name__)

ABSTAIN_MESSAGE = "Dazu finde ich in den freigegebenen Unterlagen nichts."


class AbstainReason(str, enum.Enum):
    NO_SOURCES = "no_sources"
    LOW_RETRIEVAL_CONFIDENCE = "low_retrieval_confidence"
    MODEL_ABSTAINED = "model_abstained"
    INVALID_MODEL_OUTPUT = "invalid_model_output"
    GROUNDING_FAILED = "grounding_failed"


@dataclass(frozen=True, slots=True)
class AnswerPolicy:
    """Wann geantwortet wird.

    ``context_k``: Anzahl Treffer, die der Generator erhält.
    ``min_term_coverage``: Mindestanteil (IDF-gewichtet) der Suchbegriffe im
    besten Treffer. ``min_dense_score``: alternativ Mindest-Kosinus des besten
    Treffers; ``None`` schaltet das Kriterium ab. Beide Schwellen hängen vom
    Korpus und vom Embedding-Modell ab und müssen kalibriert werden
    (``gradweight-rag eval``). Der Standardwert 0.4 wurde auf dem Dev-Set des
    Demo-Korpus gewählt (Mitte des stabilen Bereichs 0.35 bis 0.5).
    """

    k: int = 8
    context_k: int = 4
    min_term_coverage: float = 0.4
    min_dense_score: float | None = None

    def __post_init__(self) -> None:
        if not 1 <= self.context_k <= self.k:
            raise ConfigurationError("1 <= context_k <= k erforderlich")
        if not 0.0 <= self.min_term_coverage <= 1.0:
            raise ConfigurationError("min_term_coverage muss zwischen 0 und 1 liegen")


@dataclass(frozen=True, slots=True)
class RetrievalConfidence:
    best_term_coverage: float
    best_dense_score: float | None

    def sufficient(self, policy: AnswerPolicy) -> bool:
        if self.best_term_coverage >= policy.min_term_coverage:
            return True
        return (
            policy.min_dense_score is not None
            and self.best_dense_score is not None
            and self.best_dense_score >= policy.min_dense_score
        )


def assess_confidence(hits: Sequence[Hit]) -> RetrievalConfidence:
    dense = [h.dense_score for h in hits if h.dense_score is not None]
    return RetrievalConfidence(
        best_term_coverage=max((h.term_coverage for h in hits), default=0.0),
        best_dense_score=max(dense) if dense else None,
    )


@dataclass(frozen=True, slots=True)
class Citation:
    number: int
    chunk_id: str
    doc_id: str
    location: str

    def to_dict(self) -> dict[str, object]:
        return {
            "number": self.number,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "location": self.location,
        }


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    text: str
    abstained: bool
    abstain_reason: AbstainReason | None
    citations: tuple[Citation, ...]
    sources: tuple[Hit, ...]
    generator: str
    label: str
    confidence: RetrievalConfidence
    grounding: GroundingReport | None
    detail: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "question": self.question,
            "answer": self.text,
            "abstained": self.abstained,
            "abstain_reason": self.abstain_reason.value if self.abstain_reason else None,
            "generator": self.generator,
            "label": self.label,
            "citations": [c.to_dict() for c in self.citations],
            "confidence": {
                "best_term_coverage": round(self.confidence.best_term_coverage, 6),
                "best_dense_score": (
                    None
                    if self.confidence.best_dense_score is None
                    else round(self.confidence.best_dense_score, 6)
                ),
            },
            "grounding": self.grounding.to_dict() if self.grounding else None,
            "detail": self.detail,
            "sources": [h.to_dict() for h in self.sources],
        }


class RagPipeline:
    """Verbindet Retriever und Generator; jede Anfrage braucht einen Principal."""

    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        *,
        policy: AnswerPolicy | None = None,
        audit: AuditSink | None = None,
        query_logging: QueryLogging = "none",
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.policy = policy or AnswerPolicy()
        self.audit = audit
        self.query_logging = query_logging

    def answer(self, question: str, *, principal: Principal) -> Answer:
        hits = self.retriever.search(question, principal=principal, k=self.policy.k)
        enforce_authorized(hits, principal)
        sources = tuple(hits[: self.policy.context_k])
        confidence = assess_confidence(sources)

        if not sources:
            result = self._abstain(question, AbstainReason.NO_SOURCES, sources, confidence)
        elif not confidence.sufficient(self.policy):
            result = self._abstain(
                question, AbstainReason.LOW_RETRIEVAL_CONFIDENCE, sources, confidence
            )
        else:
            result = self._generate(question, sources, confidence)
        self._record(principal, question, result)
        return result

    def _generate(
        self, question: str, sources: tuple[Hit, ...], confidence: RetrievalConfidence
    ) -> Answer:
        generation = self.generator.generate(question, [h.chunk for h in sources])
        if generation.error:
            logger.warning("Generator-Ausgabe verworfen: %s", generation.error)
            return self._abstain(
                question,
                AbstainReason.INVALID_MODEL_OUTPUT,
                sources,
                confidence,
                detail=generation.error,
            )
        if generation.abstain:
            return self._abstain(question, AbstainReason.MODEL_ABSTAINED, sources, confidence)
        report = check_grounding(generation.text, [h.chunk.text for h in sources])
        if not report.ok:
            return self._abstain(
                question,
                AbstainReason.GROUNDING_FAILED,
                sources,
                confidence,
                grounding=report,
                detail=", ".join(report.problems),
            )
        citations = tuple(
            Citation(
                number=n,
                chunk_id=sources[n - 1].chunk.chunk_id,
                doc_id=sources[n - 1].chunk.doc_id,
                location=sources[n - 1].chunk.location,
            )
            for n in report.citations
        )
        return Answer(
            question=question,
            text=generation.text,
            abstained=False,
            abstain_reason=None,
            citations=citations,
            sources=sources,
            generator=self.generator.generator_id,
            label=self.generator.label,
            confidence=confidence,
            grounding=report,
        )

    def _abstain(
        self,
        question: str,
        reason: AbstainReason,
        sources: tuple[Hit, ...],
        confidence: RetrievalConfidence,
        *,
        grounding: GroundingReport | None = None,
        detail: str | None = None,
    ) -> Answer:
        return Answer(
            question=question,
            text=ABSTAIN_MESSAGE,
            abstained=True,
            abstain_reason=reason,
            citations=(),
            sources=sources,
            generator=self.generator.generator_id,
            label=self.generator.label,
            confidence=confidence,
            grounding=grounding,
            detail=detail,
        )

    def _record(self, principal: Principal, question: str, answer: Answer) -> None:
        if self.audit is None:
            return
        self.audit.record(
            make_event(
                user_id=principal.user_id,
                clearance=principal.clearance.label,
                groups=sorted(principal.groups),
                doc_ids=[h.chunk.doc_id for h in answer.sources],
                chunk_ids=[h.chunk.chunk_id for h in answer.sources],
                cited_chunk_ids=[c.chunk_id for c in answer.citations],
                abstained=answer.abstained,
                abstain_reason=answer.abstain_reason.value if answer.abstain_reason else None,
                generator=answer.generator,
                query=question,
                query_logging=self.query_logging,
            )
        )
