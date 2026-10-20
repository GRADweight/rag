"""Schicht 1: Retrieve — cosine-Similarity + Ollama-Embedding (lokal)."""
from __future__ import annotations

import json
import math
import os
import urllib.request
from dataclasses import dataclass, field

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")


@dataclass
class Chunk:
    content: str
    source: str = ""               # z.B. "faq.md#L15"
    confidence: float = 0.0        # 0.0–1.0 (Quelle-Confidence, nicht Retrieval-Score)
    access_level: str = "public"   # public | internal | confidential
    embedding: list[float] = field(default_factory=list)
    retrieval_score: float = 0.0   # cosine-ähnlichkeit zum Query (pro Anruf)


@dataclass
class RetrievalResult:
    matches: list[Chunk] = field(default_factory=list)
    query: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "matches": [
                {
                    "source": m.source,
                    "content": m.content[:120] + ("…" if len(m.content) > 120 else ""),
                    "confidence": m.confidence,
                    "access_level": m.access_level,
                    "retrieval_score": round(m.retrieval_score, 4),
                }
                for m in self.matches
            ],
            "error": self.error,
        }


def ollama_embed(text: str, model: str = DEFAULT_EMBED_MODEL,
                 ollama_url: str = OLLAMA_URL, timeout: float = 30.0) -> list[float]:
    """Ollama /api/embed (bzw. Fallback /api/embeddings). Liefert Embedding
    oder leere Liste bei Fehler (kein Crash, fail-soft)."""
    payload = {"model": model, "input": text}
    data = json.dumps(payload).encode("utf-8")
    for ep in ("embed", "embeddings"):
        url = f"{ollama_url}/api/{ep}"
        try:
            req = urllib.request.Request(url, data=data,
                                        headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            if ep == "embed":
                vecs = body.get("embeddings", [])
                return vecs[0] if vecs else []
            else:
                return body.get("embedding", [])
        except Exception:
            continue
    return []


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Deterministische cosine-Similarität (reines Python, kein numpy nötig)."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def retrieve(query: str, corpus: list[Chunk], top_k: int = 3,
             threshold: float = 0.0, ollama_url: str = OLLAMA_URL,
             embed_model: str = DEFAULT_EMBED_MODEL,
             embed_fn=None) -> RetrievalResult:
    """Retriert die top_k Chunks oberhalb von threshold.

    `embed_fn` (optional): eigenes Embedding-Callable `text -> list[float]`.
    Falls gesetzt, wird es für Query UND noch-ungeembeddede Chunks verwendet —
    z.B. ein deterministischer Stub für Offline-Tests statt `ollama_embed`.
    Ist Ollama nicht erreichbar (und kein embed_fn), gibt er eine leere
    Liste mit `error` zurück (fail-soft, kein Crash).
    """
    def _emb(text: str) -> list[float]:
        if embed_fn is not None:
            return embed_fn(text)
        return ollama_embed(text, embed_model, ollama_url)

    res = RetrievalResult(query=query)
    query_emb = _emb(query)
    if not query_emb:
        res.error = "Embedding nicht verfügbar (Ollama offline, kein embed_fn)?"
        return res

    scored: list[Chunk] = []
    for chunk in corpus:
        if not chunk.embedding:
            chunk.embedding = _emb(chunk.content)
        if not chunk.embedding:
            continue
        sim = cosine_similarity(query_emb, chunk.embedding)
        if sim >= threshold:
            scored.append(Chunk(
                content=chunk.content,
                source=chunk.source,
                confidence=chunk.confidence,
                access_level=chunk.access_level,
                embedding=chunk.embedding,
                retrieval_score=sim,
            ))

    scored.sort(key=lambda c: c.retrieval_score, reverse=True)
    res.matches = scored[:top_k]
    return res
