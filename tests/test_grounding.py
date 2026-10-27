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
        "Seit 2023 gilt CHF 0.70 [2].",
        "Ab 50 sind es 27 Tage [1], die Entschädigung beträgt CHF 0.70 [2].",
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
        ("Seit 2023 gilt CHF 0.70 [2]. Danach keine weiteren Angaben.", "uncited_statement"),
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


# --- Regressionstests aus dem externen Review (Prüfskript p3) -------------------

LOHN = [
    "Ab Lohnband C kann ein Bonus von höchstens 10 Prozent des Jahreslohns ausgerichtet werden.",
    (
        "- Lohnband A (Einstieg): CHF 62'000 bis CHF 74'000\n"
        "- Lohnband C (Spezialistin oder Spezialist): CHF 92'000 bis CHF 118'000"
    ),
]
FERIEN = [
    (
        "Mitarbeitende mit einem Vollzeitpensum haben Anspruch auf 25 Arbeitstage Ferien pro "
        "Kalenderjahr. Ab dem Kalenderjahr, in dem das 50. Altersjahr vollendet wird, erhöht sich "
        "der Anspruch auf 27 Arbeitstage. Lernende haben Anspruch auf 30 Arbeitstage."
    )
]


@pytest.mark.parametrize(
    ("answer", "sources", "problem"),
    [
        ("Lohnband C: CHF 92'000 bis CHF 150'000 [2]", LOHN, "number_not_in_cited_source:150000"),
        ("Lohnband C: CHF92'000 bis CHF150000 [2]", LOHN, "number_not_in_cited_source:150000"),
        (
            "Lohnband C: CHF 92'000 bis CHF \uff11\uff15\uff10'\uff10\uff10\uff10 [2]",
            LOHN,
            "number_not_in_cited_source:150000",
        ),
        (
            "Lohnband C: CHF 92'000 bis hundertfünfzigtausend Franken [2]",
            LOHN,
            "number_word_not_in_cited_source:hundertfunfzigtausend",
        ),
        ("Lohnband C: CHF 92'000 bis max_150000 [2]", LOHN, "number_not_in_cited_source:150000"),
        ("Bonus x25 für Stufe C2 [1]", LOHN, "number_not_in_cited_source:25"),
        (
            (
                "Lohnband C: CHF 92'000 bis CHF 118'000 [2]. Die Geschäftsleitung erhält "
                "zusätzlich einen Bonus von zwei Monatslöhnen."
            ),
            LOHN,
            "uncited_number:zwei",
        ),
        ("Lernende haben Anspruch auf 50 Arbeitstage [1]", FERIEN, "number_context_mismatch:50"),
        (
            "Lernende haben Anspruch auf 25 Arbeitstage [1]",
            FERIEN,
            "number_conflicts_with_source:25",
        ),
    ],
)
def test_review_cases_are_rejected(answer: str, sources: list[str], problem: str) -> None:
    report = check_grounding(answer, sources)
    assert problem in report.problems


@pytest.mark.parametrize(
    ("answer", "sources"),
    [
        ("Lernende haben Anspruch auf 30 Arbeitstage [1].", FERIEN),
        ("Sie haben 25 Tage Ferien [1].", FERIEN),
        (("Lohnband C reicht von CHF 92'000 bis CHF 118'000, der Bonus beträgt höchstens "
         "10 Prozent [1, 2]"), LOHN),
        ("Ab dem 50. Altersjahr sind es 27 Arbeitstage [1].", FERIEN),
    ],
)  # fmt: skip
def test_legitimate_paraphrases_pass(answer: str, sources: list[str]) -> None:
    report = check_grounding(answer, sources)
    assert report.ok, report.problems


@pytest.mark.parametrize(
    "answer",
    [
        "Lernende haben keinen Ferienanspruch [1]",  # keine Zahl: nur Zitat geprüft
        "Lohnband C liegt bei CHF 118'000 bis CHF 92'000 [2]",  # vertauschte Reihenfolge
    ],
)
def test_documented_limits(answer: str) -> None:
    """Diese Fälle erkennt die Prüfung nicht; sie stehen als Grenze in der Doku."""
    sources = FERIEN if "Lernende" in answer else LOHN
    assert check_grounding(answer, sources).ok
