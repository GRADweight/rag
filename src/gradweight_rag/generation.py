"""Antwortgeneratoren: Sprachmodell oder deterministische Auszüge."""

from __future__ import annotations

import re
import secrets
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from .documents import Chunk
from .embeddings import HashingEmbedder, dot
from .errors import ConfigurationError
from .llm import ChatModel
from .prompting import PromptConfig, build_messages, parse_model_output
from .text import Analyzer, term_match_weight

EXTRACTIVE_LABEL = "Wörtliche Auszüge aus den freigegebenen Unterlagen (ohne Sprachmodell)"


@dataclass(frozen=True, slots=True)
class Generation:
    """Rohergebnis eines Generators, vor der Belegprüfung."""

    text: str
    abstain: bool
    error: str | None = None


class Generator(Protocol):
    @property
    def generator_id(self) -> str: ...

    @property
    def label(self) -> str:
        """Kennzeichnung für Nutzerinnen und Nutzer."""
        ...

    def generate(self, question: str, sources: Sequence[Chunk]) -> Generation: ...


class LLMGenerator:
    """Generiert mit einem Sprachmodell; Ausgabe als JSON, strikt validiert.

    Ungültige Ausgaben führen zu einer Enthaltung mit ``error``, nicht zu
    ungeprüftem Text. Transportfehler (:class:`~gradweight_rag.errors.LLMError`)
    werden an den Aufrufer weitergegeben.
    """

    def __init__(
        self,
        chat: ChatModel,
        *,
        prompt: PromptConfig | None = None,
        json_mode: bool = True,
        nonce_factory: Callable[[], str] = lambda: secrets.token_hex(4),
    ) -> None:
        self.chat = chat
        self.prompt = prompt or PromptConfig()
        self.json_mode = json_mode
        self.nonce_factory = nonce_factory

    @property
    def generator_id(self) -> str:
        return f"llm:{self.chat.model_id}"

    @property
    def label(self) -> str:
        return f"Antwort des Sprachmodells {self.chat.model_id}, geprüft auf Quellenangaben"

    def generate(self, question: str, sources: Sequence[Chunk]) -> Generation:
        messages = build_messages(question, sources, config=self.prompt, nonce=self.nonce_factory())
        raw = self.chat.complete(messages, json_mode=self.json_mode)
        try:
            output = parse_model_output(raw)
        except ValueError as exc:
            return Generation(text="", abstain=True, error=f"invalid_model_output: {exc}")
        text = output.answer.replace(self.prompt.marker, " ")
        return Generation(text=" ".join(text.split()), abstain=output.abstain)


_BOUNDARY = re.compile(r"[.!?]\s+(?=[A-ZÄÖÜ0-9«\"(])")
_BULLET = re.compile(r"^\s*[-*•]\s+")
# Abkürzungen, nach denen oft ein Grossbuchstabe oder eine Ziffer folgt («z. B.», «S. 3»).
_ABBREVIATIONS = frozenset(
    {
        "nr", "ca", "bzw", "inkl", "exkl", "evtl", "usw", "vgl", "z", "abs", "art", "bst",
        "ziff", "lit", "s", "fr", "hr", "dr", "prof", "st",
    }
)  # fmt: skip


def _is_sentence_end(line: str, punct: int) -> bool:
    if line[punct] != ".":
        return True
    word = re.search(r"(\w+)$", line[:punct])
    if word is None:
        return True
    token = word.group(1)
    # Ordnungszahlen («2. Klasse») und Abkürzungen («Nr. 12») beenden keinen Satz.
    return not (token.isdigit() or token.casefold() in _ABBREVIATIONS)


def split_sentences(text: str) -> list[str]:
    """Teilt Text in Sätze, ohne an Ordnungszahlen oder Abkürzungen zu trennen.

    >>> split_sentences("Ab dem 50. Altersjahr gilt das. Bus Nr. 12 nehmen. Fertig.")
    ['Ab dem 50. Altersjahr gilt das.', 'Bus Nr. 12 nehmen.', 'Fertig.']
    """
    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = _BULLET.sub("", raw_line).strip()
        start = 0
        for match in _BOUNDARY.finditer(line):
            if _is_sentence_end(line, match.start()):
                sentences.append(line[start : match.start() + 1].strip())
                start = match.end()
        if line[start:].strip():
            sentences.append(line[start:].strip())
    return [s for s in sentences if s]


class ExtractiveGenerator:
    """Deterministischer Fallback ohne Sprachmodell.

    Gibt die Sätze aus den Quellen, die der Frage am ähnlichsten sind, **wörtlich**
    mit Quellenangabe aus. Bewertung: Mittel aus dem Kosinus der Zeichen-n-Gramm-
    Vektoren (:class:`~gradweight_rag.embeddings.HashingEmbedder`) und dem Anteil
    der Suchbegriffe im Satz (Kompositumteile zählen halb). Ein Satz kommt nur in
    Frage, wenn er mindestens einen Suchbegriff enthält.
    Das Ergebnis ist keine formulierte Antwort, sondern eine Fundstellenliste;
    :attr:`label` kennzeichnet das.
    """

    def __init__(
        self,
        *,
        analyzer: Analyzer | None = None,
        embedder: HashingEmbedder | None = None,
        max_sentences: int = 2,
    ) -> None:
        if max_sentences < 1:
            raise ConfigurationError("max_sentences muss >= 1 sein")
        self.analyzer = analyzer or Analyzer()
        self.embedder = embedder or HashingEmbedder()
        self.max_sentences = max_sentences

    @property
    def generator_id(self) -> str:
        return "extractive"

    @property
    def label(self) -> str:
        return EXTRACTIVE_LABEL

    def generate(self, question: str, sources: Sequence[Chunk]) -> Generation:
        query_terms = list(dict.fromkeys(self.analyzer.terms(question)))
        query_vector = self.embedder.embed_query(question)
        scored: list[tuple[float, int, int, str]] = []
        for number, chunk in enumerate(sources, start=1):
            context = " ".join(chunk.heading_path)
            for position, sentence in enumerate(split_sentences(chunk.text)):
                # Der Überschriftenpfad gehört zum Kontext des Satzes.
                scored_text = f"{context} {sentence}"
                terms = frozenset(self.analyzer.terms(scored_text))
                weights = [term_match_weight(t, terms) for t in query_terms]
                if not any(weights):
                    continue
                # Mittel aus n-Gramm-Kosinus und Begriffsabdeckung: Der Kosinus
                # bevorzugt sonst kurze Sätze und übersieht kurze Unterscheider
                # wie «Lohnband C».
                coverage = sum(weights) / len(weights)
                similarity = dot(query_vector, self.embedder.embed_query(scored_text))
                scored.append(((similarity + coverage) / 2, number, position, sentence))
        if not scored:
            return Generation(text="", abstain=True)
        best = sorted(scored, key=lambda s: (-s[0], s[1], s[2]))[: self.max_sentences]
        best.sort(key=lambda s: (s[1], s[2]))
        return Generation(text=" ".join(f"{s[3]} [{s[1]}]" for s in best), abstain=False)
