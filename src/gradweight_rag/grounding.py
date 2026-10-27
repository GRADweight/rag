"""Belegprüfung einer Antwort gegen die übergebenen Quellen.

Geprüft wird nach der Generierung, unabhängig vom Sprachmodell. Die Antwort wird an
den Quellenangaben ``[n]`` in Segmente geteilt; jedes Segment gilt als durch die
Quellen belegt, die es abschliessen.

1. Die Antwort ist nicht leer und enthält mindestens eine Quellenangabe.
2. Jede Quellenangabe verweist auf eine übergebene Quelle (1 bis Anzahl Quellen).
3. Jede Zahl eines Segments (Ziffern, nach Unicode-NFKC, auch an Buchstaben
   angrenzend wie in «CHF150») steht in einer der zitierten Quellen.
4. Sie steht dort in ähnlichem Wortumfeld: Mindestens einer der bis zu zwei
   Inhaltsbegriffe links und rechts der Zahl (im selben Satz) kommt auch neben dieser
   Zahl in der Quelle vor. So fällt «50 Arbeitstage» auf, wenn die Quelle «50» nur in
   «50. Altersjahr» enthält.
5. Der Satz der zitierten Quelle, der dem Teilsatz der Antwort (getrennt an «;» und
   «, ») am ähnlichsten ist (mindestens zwei gemeinsame Inhaltsbegriffe), enthält die
   Zahl. So fällt «Lernende haben 25
   Arbeitstage» auf, wenn die Quelle für Lernende 30 nennt und 25 für andere.
6. Ausgeschriebene Zahlwörter («zwei», «hundertfünfzigtausend») stehen in der
   zitierten Quelle.
7. Nach der letzten Quellenangabe folgt kein unbelegter Inhalt (keine Zahl, kein
   Zahlwort, keine Aussage mit mindestens drei Inhaltsbegriffen).

Grenzen: Aussagen ohne Zahlen werden nur auf eine gültige Quellenangabe geprüft, nicht
inhaltlich. Die Zuordnung einer Zahl zur richtigen Sache ist nur heuristisch geprüft
(Wortumfeld, ähnlichster Satz). Vertauschte Reihenfolgen («118'000 bis 92'000») und
falsche Bezugsgrössen in einem sonst passenden Satz («pro Monat» statt «pro Jahr»)
erkennt sie nicht.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .text import (
    Analyzer,
    extract_number_words,
    nfkc,
    number_atoms,
    number_matches,
    split_sentences,
    strip_citations,
    term_match_weight,
    tokenize,
)

_CITATION_GROUP = re.compile(r"\[\s*([0-9]+(?:\s*,\s*[0-9]+)*)\s*\]")
_CLAUSE = re.compile(r";\s*|,\s+")
_ANALYZER = Analyzer()
CONTEXT_WINDOW = 2
MIN_TERMS_UNCITED_STATEMENT = 3
MIN_SENTENCE_OVERLAP = 2.0


@dataclass(frozen=True, slots=True)
class GroundingReport:
    """Ergebnis der Prüfung; ``problems`` enthält maschinenlesbare Codes."""

    citations: tuple[int, ...]
    problems: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, object]:
        return {"ok": self.ok, "citations": list(self.citations), "problems": list(self.problems)}


def cited_numbers(answer: str) -> list[int]:
    """Quellennummern in Reihenfolge des ersten Auftretens."""
    seen: dict[int, None] = {}
    for match in _CITATION_GROUP.finditer(answer):
        for part in match.group(1).split(","):
            seen.setdefault(int(part), None)
    return list(seen)


def _content_terms(text: str) -> list[str]:
    return [t for t in _ANALYZER.terms(text) if not t[0].isdigit()]


def number_contexts(text: str) -> list[tuple[str, frozenset[str]]]:
    """``(zahl, nachbarbegriffe)`` für jede Zahl; Nachbarn stammen aus demselben Satz.

    >>> [(n, sorted(c)) for n, c in number_contexts("Ab dem 50. Altersjahr gilt mehr.")]
    [('50', ['ab', 'altersjahr', 'gil'])]
    """
    contexts: list[tuple[str, frozenset[str]]] = []
    for sentence in split_sentences(strip_citations(nfkc(text))):
        for number, start, end in number_matches(sentence):
            left = _content_terms(sentence[:start])[-CONTEXT_WINDOW:]
            right = _content_terms(sentence[end:])[:CONTEXT_WINDOW]
            contexts.append((number, frozenset(left + right)))
    return contexts


def _neighbour_match(term: str, terms: frozenset[str]) -> bool:
    """Wie :func:`term_match_weight`; zusätzlich Kompositum-Kopf ab 3 Zeichen.

    >>> _neighbour_match("tag", frozenset({"arbeitstag"}))
    True
    """
    if term_match_weight(term, terms) > 0:
        return True
    return len(term) >= 3 and any(
        len(other) >= 3 and (other.endswith(term) or term.endswith(other)) for other in terms
    )


def _source_contexts(sources: Sequence[str]) -> dict[str, list[frozenset[str]]]:
    by_number: dict[str, list[frozenset[str]]] = {}
    for source in sources:
        for number, neighbours in number_contexts(source):
            by_number.setdefault(number, []).append(neighbours)
        for atom in number_atoms([source]):
            by_number.setdefault(atom, [])
    return by_number


def _best_sentences(sentence: str, sources: Sequence[str]) -> list[str]:
    """Quellensätze mit der grössten Überdeckung des Antwortsatzes (ab Mindestwert)."""
    terms = list(dict.fromkeys(_content_terms(sentence)))
    scored = []
    for source in sources:
        for candidate in split_sentences(nfkc(source)):
            candidate_terms = frozenset(_content_terms(candidate))
            scored.append((sum(term_match_weight(t, candidate_terms) for t in terms), candidate))
    best = max((score for score, _ in scored), default=0.0)
    if best < MIN_SENTENCE_OVERLAP:
        return []
    return [candidate for score, candidate in scored if score == best]


def _check_segment(segment: str, sources: Sequence[str]) -> list[str]:
    problems: list[str] = []
    atoms = number_atoms(sources)
    contexts = _source_contexts(sources)
    clauses = [
        clause
        for sentence in split_sentences(strip_citations(nfkc(segment)))
        for clause in _CLAUSE.split(sentence)
    ]
    for clause in clauses:
        best = _best_sentences(clause, sources)
        for number, neighbours in number_contexts(clause):
            if number not in atoms:
                problems.append(f"number_not_in_cited_source:{number}")
                continue
            occurrences = contexts.get(number, [])
            if (
                neighbours
                and occurrences
                and not any(
                    _neighbour_match(term, occurrence)
                    for occurrence in occurrences
                    for term in neighbours
                )
            ):
                problems.append(f"number_context_mismatch:{number}")
            elif best and number not in number_atoms(best):
                problems.append(f"number_conflicts_with_source:{number}")
    source_tokens = {token for source in sources for token in tokenize(nfkc(source))}
    problems.extend(
        f"number_word_not_in_cited_source:{word}"
        for word in extract_number_words(segment)
        if word not in source_tokens
    )
    return problems


def check_grounding(answer: str, sources: Sequence[str]) -> GroundingReport:
    """Prüft ``answer`` gegen die Quelltexte ``sources`` (Nummer n = ``sources[n-1]``)."""
    if not answer.strip():
        return GroundingReport((), ("empty_answer",))
    problems: list[str] = []
    citations = cited_numbers(answer)
    if not citations:
        problems.append("no_citation")
    problems.extend(f"citation_out_of_range:{n}" for n in citations if not 1 <= n <= len(sources))

    position = 0
    for match in _CITATION_GROUP.finditer(answer):
        segment = answer[position : match.start()]
        position = match.end()
        refs = [int(p) for p in match.group(1).split(",")]
        cited = [sources[n - 1] for n in refs if 1 <= n <= len(sources)]
        problems.extend(_check_segment(segment, cited))

    tail = answer[position:]
    problems.extend(f"uncited_number:{number}" for number, _ in number_contexts(tail))
    problems.extend(f"uncited_number:{word}" for word in extract_number_words(tail))
    if len(_content_terms(tail)) >= MIN_TERMS_UNCITED_STATEMENT:
        problems.append("uncited_statement")
    return GroundingReport(tuple(citations), tuple(dict.fromkeys(problems)))
