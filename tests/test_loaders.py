from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from gradweight_rag import (
    AccessPolicy,
    AclManifest,
    Classification,
    ConfigurationError,
    IngestError,
    load_directory,
    load_file,
)
from gradweight_rag.loaders import (
    documents_from_texts,
    glob_to_regex,
    html_to_markdown,
    iter_source_files,
    policy_from_fields,
    split_front_matter,
)

from .pdf_util import make_pdf

INTERN = AccessPolicy.create("intern", groups=["mitarbeitende"])


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_demo_corpus_policies(demo_documents: list) -> None:  # type: ignore[type-arg]
    by_id = {d.doc_id: d for d in demo_documents}
    assert by_id["hr/lohnbaender-2026.md"].policy == AccessPolicy.create(
        "vertraulich", groups=["hr", "geschaeftsleitung"]
    )
    # Front Matter hat Vorrang vor acl.json («hr/**» wäre vertraulich).
    assert by_id["hr/zielvereinbarung-a-keller.md"].policy == AccessPolicy.create(
        "intern", groups=["hr"], users=["a.keller"]
    )
    assert by_id["allgemein/kundenfeedback.txt"].policy.classification is Classification.INTERNAL
    assert by_id["allgemein/anfahrt.html"].policy == AccessPolicy.public()
    assert by_id["allgemein/ueber-uns.md"].title == "Über die Muster AG"
    assert "acl.json" not in by_id


def test_front_matter_parsing() -> None:
    fields, rest, offset = split_front_matter(
        '---\ntitel: "Lohn"\n# Kommentar\n\ngruppen: hr, gl\n---\n# Text\n'
    )
    assert fields == {"titel": "Lohn", "gruppen": "hr, gl"}
    assert rest == "# Text\n"
    assert offset == len('---\ntitel: "Lohn"\n# Kommentar\n\ngruppen: hr, gl\n---\n')
    assert split_front_matter("kein Kopf") == ({}, "kein Kopf", 0)
    with pytest.raises(IngestError):
        split_front_matter("---\ntitel: x\n")
    with pytest.raises(IngestError):
        split_front_matter("---\nohne doppelpunkt\n---\n")


def test_policy_from_fields_rules() -> None:
    assert policy_from_fields({"titel": "x"}) is None
    assert policy_from_fields({"classification": "intern", "groups": "a, b"}) == (
        AccessPolicy.create("intern", groups=["a", "b"])
    )
    with pytest.raises(IngestError):
        policy_from_fields({"gruppen": "hr"})
    with pytest.raises(IngestError):
        policy_from_fields({"klassifizierung": "intern", "classification": "intern"})
    with pytest.raises(IngestError):
        policy_from_fields({"klassifizierung": "geheim"})


def test_missing_policy_is_rejected(tmp_path: Path) -> None:
    _write(tmp_path / "a.md", "# Ohne Regel\n\nText")
    with pytest.raises(IngestError, match="Keine Zugriffsregel"):
        load_directory(tmp_path)
    docs = load_directory(tmp_path, default_policy=INTERN)
    assert docs[0].policy == INTERN


def test_manifest_first_match_wins(tmp_path: Path) -> None:
    manifest = {
        "version": 1,
        "rules": [
            {"pattern": "hr/geheim/*.md", "classification": "streng vertraulich", "groups": ["gl"]},
            {"pattern": "hr/**", "classification": "vertraulich", "groups": ["hr"]},
            {"pattern": "**", "classification": "intern", "groups": ["*"]},
        ],
    }
    _write(tmp_path / "acl.json", json.dumps(manifest))
    _write(tmp_path / "hr" / "geheim" / "x.md", "x")
    _write(tmp_path / "hr" / "a" / "y.md", "y")
    _write(tmp_path / "z.txt", "z")
    docs = {d.doc_id: d.policy for d in load_directory(tmp_path)}
    assert docs["hr/geheim/x.md"].groups == frozenset({"gl"})
    assert docs["hr/a/y.md"].classification is Classification.CONFIDENTIAL
    assert docs["z.txt"].groups == frozenset({"*"})


@pytest.mark.parametrize(
    "manifest",
    [
        {"version": 2, "rules": []},
        {"version": 1, "rules": {}},
        {"version": 1, "rules": [{"classification": "intern"}]},
        {"version": 1, "rules": [{"pattern": "**", "classification": "x"}]},
    ],
)
def test_invalid_manifests(manifest: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError):
        AclManifest.from_dict(manifest)


def test_manifest_load_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        AclManifest.load(tmp_path / "fehlt.json")
    with pytest.raises(ConfigurationError):
        AclManifest.load(_write(tmp_path / "liste.json", "[]"))


@pytest.mark.parametrize(
    ("pattern", "path", "matches"),
    [
        ("**", "a/b/c.md", True),
        ("hr/**", "hr/x.md", True),
        ("hr/**", "hrx/x.md", False),
        ("**/*.md", "x.md", True),
        ("**/*.md", "a/b/x.md", True),
        ("*.md", "a/x.md", False),
        ("a?.md", "ab.md", True),
        ("a.md", "a_md", False),
    ],
)
def test_glob(pattern: str, path: str, matches: bool) -> None:
    assert (glob_to_regex(pattern).fullmatch(path) is not None) is matches


def test_html_extraction() -> None:
    html = """<html><head><title>T</title><meta name="gw-classification" content="intern">
    <meta name="gw-groups" content="a, b"><meta name="other" content="x"></head>
    <body><nav>Menü</nav><h1>Titel</h1><p>Erster&nbsp;Absatz &amp; mehr</p>
    <h2>  Unter  titel </h2><ul><li>Punkt</li></ul><script>geheim()</script></body></html>"""
    text, title, meta = html_to_markdown(html)
    assert title == "T"
    assert meta == {"classification": "intern", "groups": "a, b"}
    assert "# Titel" in text and "## Unter titel" in text
    assert "Erster Absatz & mehr" in text
    assert "geheim" not in text and "Menü" not in text


def test_load_file_variants(tmp_path: Path) -> None:
    md = load_file(_write(tmp_path / "a.md", "# Titel A\n\nText"), default_policy=INTERN)
    assert (md.title, md.media_type, md.doc_id) == ("Titel A", "text/markdown", "a.md")
    txt = load_file(_write(tmp_path / "b.txt", "\nErste Zeile\nZweite"), default_policy=INTERN)
    assert (txt.title, txt.media_type) == ("Erste Zeile", "text/plain")
    meta = load_file(
        _write(tmp_path / "c.md", "---\nklassifizierung: intern\nbenutzer: u1\nautor: x\n---\nT"),
    )
    assert meta.policy.users == frozenset({"u1"})
    assert meta.metadata == {"autor": "x"}
    html = load_file(
        _write(tmp_path / "d.html", "<h1>Nur Überschrift</h1><p>x</p>"), default_policy=INTERN
    )
    assert html.title == "Nur Überschrift"


def test_load_file_errors(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="nicht unterstützt"):
        load_file(_write(tmp_path / "a.docx", "x"), default_policy=INTERN)
    bad = tmp_path / "latin1.txt"
    bad.write_bytes("Grösse".encode("latin-1"))
    with pytest.raises(IngestError, match="UTF-8"):
        load_file(bad, default_policy=INTERN)
    with pytest.raises(IngestError, match="grösser"):
        load_file(_write(tmp_path / "gross.md", "x" * 100), default_policy=INTERN, max_bytes=10)
    with pytest.raises(IngestError, match="nicht lesbar"):
        load_file(tmp_path / "fehlt.md", default_policy=INTERN)
    with pytest.raises(IngestError, match="Verzeichnis"):
        load_directory(tmp_path / "fehlt")


def test_empty_policy_warns(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _write(tmp_path / "a.md", "---\nklassifizierung: intern\n---\nText")
    with caplog.at_level(logging.WARNING):
        load_file(tmp_path / "a.md")
    assert "niemandem Zugriff" in caplog.text


def test_hidden_files_and_symlinks_are_skipped(tmp_path: Path) -> None:
    outside = _write(tmp_path / "aussen" / "geheim.md", "geheim")
    root = tmp_path / "root"
    _write(root / "ok.md", "ok")
    _write(root / ".git" / "x.md", "x")
    _write(root / ".versteckt.md", "x")
    (root / "link.md").symlink_to(outside)
    files = [p.relative_to(root).as_posix() for p in iter_source_files(root)]
    assert files == ["ok.md"]
    seen: list[Path] = []
    docs = load_directory(root, default_policy=INTERN, on_file=seen.append)
    assert [d.doc_id for d in docs] == ["ok.md"]
    assert seen == [root / "ok.md"]


def test_pdf_pages(tmp_path: Path) -> None:
    pytest.importorskip("pypdf")
    path = tmp_path / "bericht.pdf"
    path.write_bytes(make_pdf(["Seite eins Ferien", "", "Seite drei Spesen"], title="Bericht"))
    doc = load_file(path, default_policy=INTERN)
    assert doc.title == "Bericht"
    assert doc.media_type == "text/plain"
    assert [p.page for p in doc.pages] == [1, 3]
    first, second = doc.pages
    assert doc.text[first.start : first.end] == "Seite eins Ferien"
    assert doc.text[second.start : second.end] == "Seite drei Spesen"


def test_pdf_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pypdf")
    broken = tmp_path / "kaputt.pdf"
    broken.write_bytes(b"%PDF-1.4 kaputt")
    with pytest.raises(IngestError, match="PDF nicht lesbar"):
        load_file(broken, default_policy=INTERN)
    import builtins

    real_import = builtins.__import__

    def no_pypdf(name: str, *args: object, **kwargs: object) -> object:
        if name.startswith("pypdf"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", no_pypdf)
    with pytest.raises(IngestError, match=r"gradweight-rag\[pdf\]"):
        load_file(broken, default_policy=INTERN)


def test_documents_from_texts() -> None:
    docs = documents_from_texts(
        [("a", "---\ntitel: A\n---\nText", INTERN), ("b", "# B\nText", INTERN)]
    )
    assert [(d.doc_id, d.title, d.text) for d in docs] == [
        ("a", "A", "Text"),
        ("b", "B", "# B\nText"),
    ]
