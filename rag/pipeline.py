# Schicht 3: Guard-Gate — Signatur-Schicht + Judge in einer Pipeline.
#
# GuardPipeline.run(input):
#   1. Signatur-Schicht (deterministisch): inj -> GuardResult(blocked, ...)
#   2. Judge (optional, Default DummyJudge fail-closed): block? -> GuardResult
#   3. sonst -> GuardResult(pass)
#
# RAGResult + RAGPipeline (Retrieve + Antwortkonstruktion) liegen hier,
# damit import-Zyklen vermieden werden (retrieve importiert nichts von pipeline).
from __future__ import annotations

from dataclasses import dataclass, field

from .guard import analyse_prompt_injection
from .judge import Judge, DummyJudge, JudgeResult
from .retrieve import Chunk, retrieve


@dataclass(frozen=True)
class GuardResult:
    """Endergebnis der Guard-Pipeline.

    `blocked=True` -> der Nutzereingab soll abgewiesen werden.
    `reason` ist das Hauptmotiv (Signatur oder Judge).
    `categories` ist die Liste aller erkannten Signatur-Kategorien.
    `confidence` ist der (optionale) Vertrauens-Wert des Judges.
    """
    blocked: bool
    reason: str
    categories: list[str] = field(default_factory=list)
    findings: list[dict] = field(default_factory=list)
    confidence: float | None = None

    def to_dict(self) -> dict:
        out = {
            "blocked": self.blocked,
            "reason": self.reason,
            "categories": self.categories,
            "findings": self.findings,
        }
        if self.confidence is not None:
            out["confidence"] = self.confidence
        return out


class GuardPipeline:
    """Signatur-Schicht zuerst (schnell, deterministisch), dann Judge.

    `judge=None`                -> nur Signatur.
    `judge=DummyJudge()`        -> offline-Default (fail-closed).
    `judge=LLMJudge(caller=...)`-> Produktion (LLM-2.Stufe).
    """

    def __init__(self, *, judge: Judge | None = None,
                 fail_on_judge_error: bool = True) -> None:
        self.judge = judge if judge is not None else DummyJudge(
            conservative=fail_on_judge_error)
        self.fail_on_judge_error = fail_on_judge_error

    def run(self, user_input: str) -> GuardResult:
        analysis = analyse_prompt_injection(user_input)
        if analysis.injected:
            return GuardResult(
                blocked=True,
                reason=f"Signatur-Schicht blockt: {analysis.primary_category}",
                categories=analysis.categories,
                findings=[f.to_dict() for f in analysis.findings],
                confidence=1.0,
            )
        jres = self.judge.evaluate(user_input, upstream=None)
        return GuardResult(
            blocked=jres.blocked,
            reason=jres.reason,
            categories=analysis.categories,
            findings=[],
            confidence=jres.confidence,
        )

    @property
    def judge_used(self) -> str:
        return type(self.judge).__name__


# ── RAG-Pipeline (Retrieval + Quelle-zitierte Antwort) ───────────────────────
@dataclass
class RAGResult:
    question: str = ""
    answer: str = ""
    citations: list[dict] = field(default_factory=list)
    guard_blocked: bool = False
    guard_reason: str = ""
    confidence: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        out = {
            "question": self.question,
            "answer": self.answer,
            "citations": self.citations,
            "guard_blocked": self.guard_blocked,
            "confidence": self.confidence,
        }
        if self.guard_reason:
            out["guard_reason"] = self.guard_reason
        if self.error:
            out["error"] = self.error
        return out


class RAGPipeline:
    """Guard-Gate -> Retrieval -> Quelle-zitierte Antwort.

    guard=None                -> nur Retrieval + Antwort (kein Gate).
    guard=GuardPipeline()     -> Signatur-Gate (offline).
    guard=GuardPipeline(judge=LLMJudge(caller=...)) -> LLM-Gate.
    embed_fn (optional)       -> eigenes Embedding-Callable für Offline-Tests
                                 (Default: ollama_embed, nomic-embed-text).
    min_score                 -> Schwellwert für Retrieval: darunter wird
                                 ehrlich "keine Angaben" beantwortet.
    """

    def __init__(self, corpus: list[Chunk] | None = None,
                 guard: GuardPipeline | None = None,
                 top_k: int = 3,
                 min_score: float = 0.1,
                 ollama_url: str = "http://localhost:11434",
                 embed_model: str = "nomic-embed-text",
                 embed_fn=None) -> None:
        self.corpus = corpus or []
        self.guard = guard
        self.top_k = top_k
        self.min_score = min_score
        self.ollama_url = ollama_url
        self.embed_model = embed_model
        self.embed_fn = embed_fn

    def answer(self, question: str) -> RAGResult:
        # 1. Guard-Gate
        if self.guard is not None:
            gr = self.guard.run(question)
            if gr.blocked:
                return RAGResult(
                    question=question,
                    answer="(Frage aufgrund von Prompt-Injection abgewiesen)",
                    guard_blocked=True,
                    guard_reason=gr.reason,
                )

        # 2. Retrieval
        rr = retrieve(question, self.corpus, top_k=self.top_k,
                      threshold=self.min_score,
                      ollama_url=self.ollama_url,
                      embed_model=self.embed_model,
                      embed_fn=self.embed_fn)
        if rr.error:
            return RAGResult(question=question, answer="", error=rr.error,
                             confidence=0.0)
        if not rr.matches:
            return RAGResult(
                question=question,
                answer=(f'Zu „{question}" habe ich in den hinterlegten Quellen '
                        "keine Angaben gefunden. Bitte prüfe die Quelle direkt "
                        "oder wende dich an den Ansprechpartner."),
                confidence=0.0,
            )

        # 3. Quelle-zitierte Antwort
        lines = [f'Zu „{question}"']
        for i, m in enumerate(rr.matches, 1):
            lines.append(f"[{i}] Quelle: {m.source or 'unknown'} "
                         f"(Confidence: {m.confidence*100:.0f}%)")
            snippet = m.content[:180] + ("…" if len(m.content) > 180 else "")
            lines.append(f'    „{snippet}"  (Retrieval-Score: {m.retrieval_score:.3f})')
        max_conf = max(m.confidence for m in rr.matches)
        return RAGResult(
            question=question,
            answer="\n".join(lines),
            citations=[{"source": m.source, "confidence": m.confidence,
                        "retrieval_score": m.retrieval_score,
                        "content": m.content[:120]} for m in rr.matches],
            confidence=max_conf,
        )
