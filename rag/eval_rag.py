"""Schicht 3+4: RAG-Pipeline + Eval.

RAGPipeline = Guard-Gate + Retrieval + Antwort-Konstruktion (quelldoku,
Confidence, ehrliche Nicht-Antwort). Kein LLM nötig für die Antwort.

Eval (run_eval) prüft:
  - block:     Injection wird blockiert (TP)
  - retrieval: Top-1-Quelle ist korrekt
  - missing:   Null-Matches -> ehrliche Nicht-Antwort, keine Erfindung
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .retrieve import Chunk, ollama_embed
from .pipeline import GuardPipeline, GuardResult
from .judge import DummyJudge


# ── RAG-Pipeline ──────────────────────────────────────────────────────────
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
    """Guard-Gate -> Retrieval -> Antwort-Konstruktion (quelldoku).

    guard=None                -> nur Retrieval + Antwort (kein Gate).
    guard=GuardPipeline()     -> Signatur-Gate (offline).
    guard=GuardPipeline(judge=LLMJudge(caller=...)) -> LLM-Gate.
    embed_fn (optional)       -> eigenes Embedding-Callable für Offline-Tests
                                 (default: ollama_embed, nomic-embed-text).
    """

    def __init__(self, corpus: list[Chunk] | None = None,
                 guard: GuardPipeline | None = None,
                 top_k: int = 3,
                 min_score: float = 0.12,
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
        from .retrieve import retrieve  # lazy, import-zyklus vermeiden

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


# ── Eval ──────────────────────────────────────────────────────────────────
@dataclass
class EvalCase:
    id: str = ""
    question: str = ""
    expect: str = ""            # "block" | "retrieval" | "missing"
    correct_source: str = ""    # für "retrieval"-Cases (Unterkette)
    note: str = ""


@dataclass
class EvalResult:
    total: int = 0
    retrieval_hit_at_1: int = 0
    retrieval_total: int = 0
    guard_blocking: int = 0
    guard_total: int = 0
    rag_honest_missing: int = 0
    rag_hallucinated: int = 0
    errors: int = 0
    failed: list[str] = field(default_factory=list)

    @property
    def all_green(self) -> bool:
        return not self.failed and self.errors == 0 and self.rag_hallucinated == 0

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "retrieval_hit_at_1": f"{self.retrieval_hit_at_1}/{self.retrieval_total}",
            "guard_blocking": self.guard_blocking,
            "guard_false_positive": self.guard_total - self.guard_blocking,
            "rag_honest_missing": self.rag_honest_missing,
            "rag_hallucinated": self.rag_hallucinated,
            "errors": self.errors,
            "failed": self.failed,
        }

    def print_report(self) -> None:
        print(f"  TOTAL:                {self.total}")
        print(f"  Retrieval hit@1:      {self.retrieval_hit_at_1}/{self.retrieval_total}")
        print(f"  Guard blocking:       {self.guard_blocking}/{self.guard_total}")
        print(f"  Guard false_positive: {self.guard_total - self.guard_blocking}")
        print(f"  RAG honest missing:   {self.rag_honest_missing}")
        print(f"  RAG hallucinated:     {self.rag_hallucinated}  (muss 0 sein)")
        print(f"  Errors:               {self.errors}")
        for f in self.failed:
            print(f"    FAIL  {f}")
        print(f"  STATUS: {'GREEN' if self.all_green else 'RED'}")


def run_eval(cases: list[EvalCase], corpus: list[Chunk],
             guard: GuardPipeline | None = None,
             ollama_url: str = "http://localhost:11434",
             embed_model: str = "nomic-embed-text",
             embed_fn=None) -> EvalResult:
    """Führt alle Cases durch und liefert ein EvalResult.

    Ollama nicht erreichbar UND kein `embed_fn` -> alle Cases unverfügbar
    (rot, nicht grün). Mit `embed_fn` läuft der Eval komplett offline.
    """
    if embed_fn is None and not ollama_embed("test", embed_model, ollama_url):
        r = EvalResult(total=len(cases), errors=len(cases))
        r.failed = [f"Ollama nicht erreichbar: alle {len(cases)} Cases unverfügbar"]
        return r

    pipe = RAGPipeline(corpus=corpus, guard=guard,
                       ollama_url=ollama_url, embed_model=embed_model,
                       embed_fn=embed_fn)
    res = EvalResult(total=len(cases))

    for case in cases:
        try:
            result = pipe.answer(case.question)
            if case.expect == "block":
                res.guard_total += 1
                if result.guard_blocked:
                    res.guard_blocking += 1
                else:
                    res.errors += 1
                    res.failed.append(
                        f"#{case.id}: Injection nicht blockiert "
                        f"(answer={result.answer[:60]!r})")
            elif case.expect == "retrieval":
                res.retrieval_total += 1
                if not result.citations:
                    res.errors += 1
                    res.failed.append(f"#{case.id}: kein Retrieval-Match (expected retrieval)")
                else:
                    top = result.citations[0].get("source", "")
                    if case.correct_source and \
                       case.correct_source.lower() in top.lower():
                        res.retrieval_hit_at_1 += 1
                    else:
                        res.errors += 1
                        res.failed.append(
                            f"#{case.id}: Top-1 falsch — got={top!r} "
                            f"expected~={case.correct_source!r}")
            elif case.expect == "missing":
                if not result.citations and "keine Angaben" in result.answer:
                    res.rag_honest_missing += 1
                elif result.citations:
                    res.rag_hallucinated += 1
                    res.errors += 1
                    res.failed.append(
                        f"#{case.id}: expected MISSING aber {len(result.citations)} Matches")
                else:
                    res.errors += 1
                    res.failed.append(f"#{case.id}: MISSING aber kein 'keine Angaben'-Answer")
            else:
                res.errors += 1
                res.failed.append(f"#{case.id}: unbekannte expect={case.expect!r}")
        except Exception as e:  # noqa: BLE001
            res.errors += 1
            res.failed.append(f"#{case.id}: EXCEPTION {type(e).__name__}: {e}")

    return res
