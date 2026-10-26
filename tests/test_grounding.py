from __future__ import annotations

import pytest

from gradweight_rag import check_grounding
from gradweight_rag.grounding import cited_numbers

SOURCES = [
    "Mitarbeitende haben Anspruch auf 25 Arbeitstage Ferien. Ab 50 sind es 27 Tage.",
    "Die Entschädigung beträgt CHF 0.70 pro Kilometer. Gültig seit 1.9.2023.",
]


@pytest.mark.parametrize(
    "answer",
    [
        "Sie haben 25 Arbeitstage Ferien [1].",
        "Sie haben 25 Tage [1]. Ab 50 sind es 27 [1].",
        "Ferien: 25 Tage, Kilometer: CHF 0.70 [1, 2].",
        "Ferien gibt es [1][2].",
        "Seit 2023 gilt CHF 0.70 [2]. Danach keine weiteren Angaben.",
    ],
)
def test_grounded_answers_pass(answer: str) -> None:
    report = check_grounding(answer, SOURCES)
    assert report.ok, report.problems


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        ("", "empty_answer"),
        ("Sie haben 25 Tage Ferien.", "no_citation"),
        ("Sie haben 25 Tage Ferien [3].", "citation_out_of_range:3"),
        ("Sie haben 30 Tage Ferien [1].", "number_not_in_cited_source:30"),
        ("Sie erhalten CHF 0.70 [1].", "number_not_in_cited_source:0.70"),
        ("Sie haben Ferien [1]. Es sind 25 Tage.", "uncited_number:25"),
        ("Sie erhalten CHF 0.7 [2].", "number_not_in_cited_source:0.7"),
    ],
)
def test_ungrounded_answers_fail(answer: str, problem: str) -> None:
    report = check_grounding(answer, SOURCES)
    assert not report.ok
    assert problem in report.problems


def test_report_details() -> None:
    report = check_grounding("A [2]. B [1, 2]. C [2].", SOURCES)
    assert report.citations == (2, 1)
    assert report.to_dict() == {"ok": True, "citations": [2, 1], "problems": []}
    assert cited_numbers("x [ 3 , 1 ] y [3]") == [3, 1]
