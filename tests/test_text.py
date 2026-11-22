from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gradweight_rag.text import (
    STOPWORDS,
    Analyzer,
    cistem,
    extract_numbers,
    fold,
    number_atoms,
    strip_citations,
    term_match_weight,
    tokenize,
)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Grösse", "Groesse"),
        ("Grösse", "Größe"),
        ("Übertrag", "Uebertrag"),
        ("Café", "cafe"),
        ("ﬁnanz", "finanz"),
    ],
)
def test_fold_equivalences(a: str, b: str) -> None:
    assert fold(a) == fold(b)


@pytest.mark.parametrize("word", ["Quelle", "Feuer", "Steuer", "Bauer"])
def test_fold_keeps_ue_after_vowel_or_q(word: str) -> None:
    assert "ue" in fold(word)


@given(st.text())
def test_fold_is_idempotent(text: str) -> None:
    assert fold(fold(text)) == fold(text)


def test_tokenize_numbers_and_compounds() -> None:
    assert tokenize("Home-Office, CHF 1'200.50 und 0,70") == [
        "home",
        "office",
        "homeoffice",
        "chf",
        "1200.50",
        "und",
        "0.70",
    ]
    assert tokenize("Buchhaltungs- und Lohnsoftware") == ["buchhaltungs", "und", "lohnsoftware"]
    assert tokenize("") == []


@pytest.mark.parametrize(
    ("word", "stem"),
    [
        ("Ferientage", "ferientag"),
        ("Arbeitstage", "arbeitstag"),
        ("Mitarbeitende", "mitarbei"),
        ("Mitarbeiter", "mitarbei"),
        ("", ""),
    ],
)
def test_cistem_examples(word: str, stem: str) -> None:
    assert cistem(word) == stem


def test_cistem_restores_protected_sequences() -> None:
    assert cistem("Schiff") == "schiff"
    assert cistem("Beispiele").startswith("beispiel")


def test_analyzer_drops_stopwords_and_keeps_letters() -> None:
    analyzer = Analyzer()
    assert analyzer.terms("Wann ist das Lohnband C?") == ["lohnba", "c"]
    assert "wann" in STOPWORDS
    plain = Analyzer(stem=False, remove_stopwords=False)
    assert plain.terms("Die Ferientage") == ["die", "ferientage"]
    assert analyzer.version != plain.version


def test_term_match_weight() -> None:
    terms = frozenset({"ferie", "kilometer", "25", "pro"})
    assert term_match_weight("ferie", terms) == 1.0
    assert term_match_weight("ferientag", terms) == 0.5
    assert term_match_weight("kilometerentschadigung", terms) == 0.5
    assert term_match_weight("pr", terms) == 0.0
    assert term_match_weight("250", terms) == 0.0
    assert term_match_weight("hund", terms) == 0.0


def test_extract_numbers_swiss_formats() -> None:
    assert extract_numbers("CHF 62'000 bis 62’000.– und 1 200") == ["62000", "62000", "1", "200"]
    assert extract_numbers("Ab dem 50. Altersjahr, 0,70 pro km") == ["50", "0.70"]
    assert extract_numbers("um 08:00 und 8.00 Uhr") == ["8.00", "8.00"]
    assert extract_numbers("Quelle [1] und [2, 3]") == []
    assert extract_numbers("NFH-2026-QX71") == ["2026", "71"]  # auch an Buchstaben
    assert extract_numbers("CHF150000 und \uff11\uff15\uff10") == ["150000", "150"]


def test_number_atoms_cover_date_parts() -> None:
    atoms = number_atoms(["In Kraft seit 1.9.2023, Kernzeit 9:00."])
    assert {"1.9.2023", "1", "9", "2023", "9.00"} <= atoms
    assert "0.7" not in number_atoms(["CHF 0.70"])


def test_strip_citations() -> None:
    assert strip_citations("A [1] B [2, 3]").split() == ["A", "B"]
