from __future__ import annotations

import gzip
import json
import math
import stat
from pathlib import Path

import pytest

from gradweight_rag import (
    AccessPolicy,
    Analyzer,
    BM25Params,
    Chunk,
    ConfigurationError,
    HashingEmbedder,
    IndexFormatError,
    InMemoryIndex,
    OpenAICompatibleEmbedder,
    Principal,
)

PLAIN = Analyzer(stem=False, remove_stopwords=False)
ALL = AccessPolicy.create("öffentlich", groups=["*"])
SECRET = AccessPolicy.create("vertraulich", groups=["hr"])


def _chunk(cid: str, text: str, policy: AccessPolicy = ALL) -> Chunk:
    return Chunk(chunk_id=cid, doc_id=cid, text=text, policy=policy)


def _index(chunks: list[Chunk]) -> InMemoryIndex:
    return InMemoryIndex.build(chunks, HashingEmbedder(64), analyzer=PLAIN)


def test_bm25_matches_hand_computation() -> None:
    index = _index(
        [
            _chunk("d1", "apfel birne"),
            _chunk("d2", "apfel apfel kiwi", SECRET),
            _chunk("d3", "kiwi"),
        ]
    )
    hr = Principal.create("hr-user", groups=["hr"], clearance="vertraulich")
    full = index.view(hr)
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    expected = {1: idf * 4.4 / 3.65, 0: idf * 2.2 / 2.2}
    got = sorted(index.bm25_search(["apfel"], full, 10), key=lambda kv: -kv[1])
    expected_sorted = sorted(expected.items(), key=lambda kv: -kv[1])
    # Positionen exakt, Scores per pytest.approx (flach: pytest.approx unterstützt
    # keine verschachtelten Datenstrukturen wie Listen von Tupeln).
    assert [p for p, _ in got] == [p for p, _ in expected_sorted]
    assert [s for _, s in got] == pytest.approx([s for _, s in expected_sorted])
    assert index.idf("apfel", full) == pytest.approx(idf)

    # Ohne Zugriff auf d2: Statistik nur über d1 und d3 (N=2, df=1, avgdl=1.5).
    restricted = index.view(Principal.create("gast"))
    assert restricted.positions == (0, 2)
    idf_r = math.log(1 + (2 - 1 + 0.5) / 1.5)
    got_r = index.bm25_search(["apfel"], restricted, 10)
    assert [p for p, _ in got_r] == [0]
    assert [s for _, s in got_r] == pytest.approx([idf_r * 2.2 / 2.5])


def test_ties_are_broken_by_chunk_id_not_position() -> None:
    index = _index([_chunk("z", "wort"), _chunk("a", "wort")])
    view = index.view(Principal.create("u"))
    assert [p for p, _ in index.bm25_search(["wort"], view, 10)] == [1, 0]


def test_empty_view_and_limits() -> None:
    index = _index([_chunk("d1", "apfel", SECRET)])
    empty = index.view(Principal.create("gast"))
    assert empty.count == 0 and empty.average_length == 0.0
    assert index.bm25_search(["apfel"], empty, 5) == []
    assert index.dense_search([0.0] * 64, empty, 5) == []
    full = index.view(Principal.create("h", groups=["hr"], clearance="vertraulich"))
    assert index.bm25_search(["apfel"], full, 0) == []
    with pytest.raises(ConfigurationError):
        index.dense_search([1.0], full, 5)


def test_view_cache_is_bounded() -> None:
    index = InMemoryIndex(
        [_chunk("d1", "x")],
        [[1.0]],
        embedder_config={},
        embedder_id="e",
        view_cache_size=2,
    )
    views = [index.view(Principal.create(f"u{i}")) for i in range(3)]
    assert index.view(Principal.create("u2")) is views[2]
    assert len(index._view_cache) == 2


@pytest.mark.parametrize(
    ("chunks", "vectors"),
    [
        ([_chunk("a", "x")], []),
        ([_chunk("a", "x"), _chunk("a", "y")], [[1.0], [1.0]]),
        ([_chunk("a", "x"), _chunk("b", "y")], [[1.0], [1.0, 2.0]]),
    ],
)
def test_constructor_validation(chunks: list[Chunk], vectors: list[list[float]]) -> None:
    with pytest.raises(ConfigurationError):
        InMemoryIndex(chunks, vectors, embedder_config={}, embedder_id="e")


def test_bm25_params_validation() -> None:
    with pytest.raises(ConfigurationError):
        BM25Params(k1=-1)
    with pytest.raises(ConfigurationError):
        BM25Params(b=2)


@pytest.mark.parametrize("name", ["index.json", "index.json.gz"])
def test_save_and_load_roundtrip(tmp_path: Path, demo_index: InMemoryIndex, name: str) -> None:
    path = tmp_path / "sub" / name
    demo_index.save(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    loaded = InMemoryIndex.load(path, embedder=HashingEmbedder())
    assert loaded.chunks == demo_index.chunks
    assert loaded.vectors == demo_index.vectors  # float32 auch im Speicher: verlustfrei
    principal = Principal.create("a.keller", groups=["mitarbeitende"], clearance="intern")
    view_a, view_b = demo_index.view(principal), loaded.view(principal)
    terms = demo_index.analyzer.terms("Ferientage pro Jahr")
    assert demo_index.bm25_search(terms, view_a, 5) == loaded.bm25_search(terms, view_b, 5)
    assert list(tmp_path.joinpath("sub").glob("*.tmp")) == []


def test_empty_index_roundtrip(tmp_path: Path) -> None:
    empty = InMemoryIndex.build([], HashingEmbedder())
    empty.save(tmp_path / "leer.json")
    assert len(InMemoryIndex.load(tmp_path / "leer.json")) == 0


def _payload(tmp_path: Path, demo_index: InMemoryIndex) -> dict[str, object]:
    demo_index.save(tmp_path / "i.json")
    return json.loads((tmp_path / "i.json").read_text())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"format": "x"}, "Keine gradweight-rag"),
        ({"version": 99}, "Indexversion"),
        ({"analyzer": "alt"}, "anderer Textanalyse"),
        ({"embedder": None}, "Embedder-Angaben"),
        ({"chunks": None}, "Abschnitte oder Dimension"),
        ({"dimension": 3}, "Vektordaten"),
        ({"vectors_f32le_b64": "%%%"}, "beschädigt"),
        ({"chunks": [{"chunk_id": 1}]}, "beschädigt"),
    ],
)
def test_load_rejects_broken_files(
    tmp_path: Path, demo_index: InMemoryIndex, change: dict[str, object], message: str
) -> None:
    payload = _payload(tmp_path, demo_index)
    payload.update(change)
    (tmp_path / "kaputt.json").write_text(json.dumps(payload))
    with pytest.raises(IndexFormatError, match=message):
        InMemoryIndex.load(tmp_path / "kaputt.json")


def test_load_rejects_unreadable_and_mismatched(tmp_path: Path, demo_index: InMemoryIndex) -> None:
    (tmp_path / "x.json.gz").write_bytes(b"kein gzip")
    with pytest.raises(IndexFormatError, match="nicht lesbar"):
        InMemoryIndex.load(tmp_path / "x.json.gz")
    (tmp_path / "y.json").write_text("[1]")
    with pytest.raises(IndexFormatError):
        InMemoryIndex.load(tmp_path / "y.json")
    demo_index.save(tmp_path / "ok.json.gz")
    assert gzip.decompress((tmp_path / "ok.json.gz").read_bytes()).startswith(b"{")
    other = OpenAICompatibleEmbedder(base_url="http://127.0.0.1:1/v1", model="m")
    with pytest.raises(IndexFormatError, match="Embedder passt nicht"):
        InMemoryIndex.load(tmp_path / "ok.json.gz", embedder=other)


def test_failed_write_leaves_no_temp_file(
    tmp_path: Path, demo_index: InMemoryIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_replace(self: Path, target: Path) -> Path:
        raise OSError("Platte voll")

    monkeypatch.setattr(Path, "replace", broken_replace)
    with pytest.raises(OSError, match="Platte voll"):
        demo_index.save(tmp_path / "i.json")
    assert list(tmp_path.iterdir()) == []
