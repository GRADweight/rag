"""Deterministischer Stub-Embedding für Tests (keim Ollama-Netz).

Erzeugt aus Text einen fest-dimensionalen Vektor per Token-Hashing
(deterministisch, reproduzierbar). Gut genug, um die Pipeline-Logik
(Retrieval, Guard, ehrliche Nicht-Antwort) offline zu testen —
ohne ein Embedding-Modell. In Produktion läuft `ollama_embed`
(nomic-embed-text)."""
from __future__ import annotations

DIM = 128  # fester Vektorraum


def _tokenize(text: str) -> list[str]:
    import re
    return [t for t in re.split(r"[\s,.;:!?\"'/()]+", text.lower()) if t]


def stub_embed(text: str, dim: int = DIM) -> list[float]:
    """Deterministischer Token-Hash-Embedding (keim Netz, kein Modell)."""
    vec = [0.0] * dim
    for tok in _tokenize(text):
        # stabiler 32-bit Hash (Kein Python hash() — prozess-abhängig)
        h = 0
        for ch in tok:
            h = (h * 31 + ord(ch)) & 0xFFFFFFFF
        vec[h % dim] += 1.0
    # L2-normalisieren
    s = sum(v * v for v in vec)
    if s == 0:
        return [0.0] * dim
    scale = 1.0 / (s ** 0.5)
    return [v * scale for v in vec]
