"""GRADweight RAG-Referenzbaustein — 4 Schichten, 100% lokal (Ollama).

  1. Retrieve  — cosine + Ollama nomic-embed-text (rag.retrieve)
  2. Guard     — Signatur-Schicht (rag.guard), optional LLM-Judge (rag.judge)
  3. Answer    — quell-zitiert, Confidence, ehrliche Nicht-Antwort (rag.pipeline)
  4. Eval      — Regression-Gate gegen ein Bench-Korpus (rag.eval)

Nur externe Abhängigkeit: numpy (für cosine-sim in Produktion).
Alle Daten lokal — keine Cloud-Data-Verlangerung (DSG / SOVERAE-Konform).
"""
from __future__ import annotations

from .guard import (
    INJECTION_SIGNATURES,
    INJECTION_CATEGORIES,
    InjectionFinding,
    AnalysisResult,
    analyse_prompt_injection,
    detect_prompt_injection,
)
from .retrieve import Chunk, RetrievalResult, retrieve, cosine_similarity, ollama_embed
from .judge import Judge, DummyJudge, JudgeResult
from .pipeline import RAGPipeline, RAGResult, GuardPipeline, GuardResult
from .eval_rag import run_eval, EvalResult

__version__ = "1.0.0"

__all__ = [
    "INJECTION_SIGNATURES", "INJECTION_CATEGORIES",
    "InjectionFinding", "AnalysisResult",
    "analyse_prompt_injection", "detect_prompt_injection",
    "Chunk", "RetrievalResult", "retrieve", "cosine_similarity", "ollama_embed",
    "Judge", "DummyJudge", "JudgeResult",
    "RAGPipeline", "RAGResult", "GuardPipeline", "GuardResult",
    "run_eval", "EvalResult",
    "__version__",
]
