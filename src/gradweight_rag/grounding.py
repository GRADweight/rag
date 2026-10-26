"""Belegprüfung einer Antwort gegen die übergebenen Quellen.

Geprüft wird nach der Generierung, unabhängig vom Sprachmodell:

1. Die Antwort ist nicht leer und enthält mindestens eine Quellenangabe ``[n]``.
2. Jede Quellenangabe verweist auf eine übergebene Quelle (1 bis Anzahl Quellen).
3. Jede Zahl ist durch die Quellen belegt, die sie zitiert: Die Antwort wird
   an den Quellenangaben in Segmente geteilt; jede Zahl eines Segments muss in
   den Quellen vorkommen, die das Segment abschliessen. Zahlen nach der
   letzten Quellenangabe gelten als unbelegt.

Grenzen: Aussagen ohne Zahlen werden nur auf eine gültige Quellenangabe
geprüft, nicht inhaltlich. Ausgeschriebene Zahlwörter («fünf») erkennt die
Prüfung nicht.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .text import extract_numbers, number_atoms

_CITATION_GROUP = re.compile(r"\[\s*([0-9]+(?:\s*,\s*[0-9]+)*)\s*\]")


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


def check_grounding(answer: str, sources: Sequence[str]) -> GroundingReport:
    """Prüft ``answer`` gegen die Quelltexte ``sources`` (Nummer n = ``sources[n-1]``)."""
    problems: list[str] = []
    if not answer.strip():
        return GroundingReport((), ("empty_answer",))
    citations = cited_numbers(answer)
    if not citations:
        problems.append("no_citation")
    invalid = [n for n in citations if not 1 <= n <= len(sources)]
    problems.extend(f"citation_out_of_range:{n}" for n in invalid)

    position = 0
    for match in _CITATION_GROUP.finditer(answer):
        segment = answer[position : match.start()]
        position = match.end()
        refs = [int(p) for p in match.group(1).split(",")]
        valid = [sources[n - 1] for n in refs if 1 <= n <= len(sources)]
        atoms = number_atoms(valid)
        problems.extend(
            f"number_not_in_cited_source:{number}"
            for number in extract_numbers(segment)
            if number not in atoms
        )
    problems.extend(f"uncited_number:{number}" for number in extract_numbers(answer[position:]))
    return GroundingReport(tuple(citations), tuple(dict.fromkeys(problems)))
