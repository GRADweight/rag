from __future__ import annotations

import itertools
import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gradweight_rag import (
    AccessPolicy,
    Chunker,
    ChunkingConfig,
    ConfigurationError,
    Document,
    PageSpan,
)
from gradweight_rag.chunking import markdown_sections

POLICY = AccessPolicy.create("intern", groups=["a"])


def _doc(text: str, **kwargs: object) -> Document:
    return Document(doc_id="d.md", text=text, policy=POLICY, **kwargs)  # type: ignore[arg-type]


def test_sections_follow_headings_and_ignore_code_fences() -> None:
    text = (
        "Vorspann\n\n# Titel\n\nEinleitung\n\n## A\n\nText A\n\n```\n# kein Titel\n```\n\n"
        "### A1\n\nText A1\n\n## B ##\n\nText B\n"
    )
    paths = [s.heading_path for s in markdown_sections(text)]
    assert paths == [(), ("Titel",), ("Titel", "A"), ("Titel", "A", "A1"), ("Titel", "B")]
    chunks = Chunker().split(_doc(text, title="Titel"))
    assert chunks[2].heading_path == ("A",)  # Dokumenttitel wird nicht wiederholt
    assert "# kein Titel" in chunks[2].text
    assert all(not c.text.startswith("#") for c in chunks)


def test_chunks_respect_size_and_overlap() -> None:
    sentences = [f"Satz Nummer {i} handelt von Ferien und Spesen." for i in range(60)]
    text = " ".join(sentences)
    config = ChunkingConfig(chunk_size=200, chunk_overlap=60)
    chunks = Chunker(config).split(_doc(text, media_type="text/plain"))
    assert len(chunks) > 5
    assert all(len(c.text) <= 200 for c in chunks)
    for left, right in itertools.pairwise(chunks):
        assert right.start <= left.end  # Überlappung oder direkter Anschluss
        assert left.end - right.start <= 60
        assert text[right.start : right.end] == right.text


def test_long_tokens_are_hard_split() -> None:
    chunks = Chunker(ChunkingConfig(chunk_size=50, chunk_overlap=0)).split(
        _doc("x" * 130, media_type="text/plain")
    )
    assert [len(c.text) for c in chunks] == [50, 50, 30]


def test_ids_are_stable_when_text_is_inserted_before() -> None:
    base = "# T\n\n## A\n\nAbschnitt A.\n\n## B\n\nAbschnitt B.\n"
    edited = "# T\n\nNeue Einleitung.\n\n## A\n\nAbschnitt A.\n\n## B\n\nAbschnitt B geändert.\n"
    before = {c.text: c.chunk_id for c in Chunker().split(_doc(base, title="T"))}
    after = {c.text: c.chunk_id for c in Chunker().split(_doc(edited, title="T"))}
    assert after["Abschnitt A."] == before["Abschnitt A."]
    assert "Abschnitt B." not in after


def test_duplicate_paragraphs_get_distinct_ids() -> None:
    text = "Gleich.\n\n" * 3
    chunks = Chunker(ChunkingConfig(chunk_size=50, chunk_overlap=0)).split(
        _doc(text, media_type="text/plain")
    )
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_pages_are_assigned() -> None:
    text = "Seite eins.\n\nSeite zwei."
    doc = _doc(text, media_type="text/plain", pages=(PageSpan(1, 0, 11), PageSpan(2, 13, 24)))
    small = Chunker(ChunkingConfig(chunk_size=50, chunk_overlap=0)).split(doc)
    assert (small[0].page, small[0].page_end) == (1, 2)
    assert small[0].location == "d.md, S. 1–2"
    tiny = Chunker(ChunkingConfig(chunk_size=50, chunk_overlap=0)).split(
        _doc("A" * 40 + "\n\n" + "B" * 40, media_type="text/plain",
             pages=(PageSpan(1, 0, 40), PageSpan(2, 42, 82)))
    )  # fmt: skip
    assert [(c.page, c.location) for c in tiny] == [(1, "d.md, S. 1"), (2, "d.md, S. 2")]


@pytest.mark.parametrize(("size", "overlap"), [(10, 0), (200, 100), (200, -1), (10**6, 0)])
def test_invalid_config(size: int, overlap: int) -> None:
    with pytest.raises(ConfigurationError):
        ChunkingConfig(size, overlap)


def test_duplicate_doc_ids_rejected() -> None:
    with pytest.raises(ConfigurationError):
        Chunker().split_all([_doc("a"), _doc("b")])


def test_empty_documents_give_no_chunks() -> None:
    assert Chunker().split(_doc("   \n\n", media_type="text/plain")) == []
    assert Chunker().split(_doc("# Nur Titel\n")) == []


WORDS = st.sampled_from(["Ferien", "Spesen", "CHF", "25", "Tage.", "\n\n", "# Kopf\n", "x" * 30])


@given(
    words=st.lists(WORDS, min_size=1, max_size=200),
    size=st.integers(min_value=60, max_value=400),
    overlap_ratio=st.floats(min_value=0, max_value=0.49),
    markdown=st.booleans(),
)
def test_chunking_properties(
    words: list[str], size: int, overlap_ratio: float, markdown: bool
) -> None:
    text = " ".join(words)
    overlap = min(int(size * overlap_ratio), size // 2 - 1)
    doc = _doc(text, media_type="text/markdown" if markdown else "text/plain")
    chunks = Chunker(ChunkingConfig(size, overlap)).split(doc)
    assert chunks == Chunker(ChunkingConfig(size, overlap)).split(doc)  # deterministisch
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for chunk in chunks:
        assert len(chunk.text) <= size
        assert chunk.text == text[chunk.start : chunk.end]
        assert chunk.text == chunk.text.strip()
    # Jedes Nicht-Leerzeichen ausserhalb von Überschriftenzeilen liegt in einem Abschnitt.
    covered = set()
    for chunk in chunks:
        covered.update(range(chunk.start, chunk.end))
    heading_chars = set()
    if markdown:
        for match in re.finditer(r"(?m)^ {0,3}#{1,6}[ \t]+.*$", text):
            heading_chars.update(range(match.start(), match.end()))
    for i, ch in enumerate(text):
        if not ch.isspace() and i not in heading_chars:
            assert i in covered
