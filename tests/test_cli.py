from __future__ import annotations

import io
import json
import runpy
import sys
from pathlib import Path

import pytest

from gradweight_rag import __version__
from gradweight_rag.cli import main

from .http_util import Scripted, serve

STAFF = ["--user", "a.keller", "--group", "mitarbeitende", "--clearance", "intern"]


def run(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    code = main(list(argv), out=out)
    return code, out.getvalue()


@pytest.fixture(scope="module")
def index_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("cli")
    assert run("demo-corpus", str(root / "korpus"))[0] == 0
    code, output = run("ingest", str(root / "korpus"), "--index", str(root / "index.json.gz"))
    assert code == 0 and "13 Dokumente" in output
    return root / "index.json.gz"


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"gradweight-rag {__version__}"


def test_module_entry_point(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["gradweight_rag", "--version"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("gradweight_rag", run_name="__main__")
    assert exc.value.code == 0


def test_query_answer_and_abstention(index_path: Path) -> None:
    code, output = run("query", "Wie lang muss ein Passwort mindestens sein?",
                       "--index", str(index_path), *STAFF)  # fmt: skip
    assert code == 0 and "14 Zeichen" in output and "ohne Sprachmodell" in output
    assert "[1] it/it-sicherheit.md" in output
    code, output = run("query", "Wie hoch ist das Lohnband C?", "--index", str(index_path), *STAFF)
    assert output.strip() == "Dazu finde ich in den freigegebenen Unterlagen nichts."


def test_query_json_and_retrieval_only(index_path: Path, tmp_path: Path) -> None:
    code, output = run("query", "Lohnband C", "--index", str(index_path), "--json",
                       "--user", "b.meier", "--group", "hr", "--clearance", "vertraulich",
                       "--audit-log", str(tmp_path / "audit.jsonl"))  # fmt: skip
    data = json.loads(output)
    assert code == 0 and not data["abstained"] and "92'000" in data["answer"]
    assert json.loads((tmp_path / "audit.jsonl").read_text())["user_id"] == "b.meier"
    code, output = run("query", "Lohnband", "--index", str(index_path), "--retrieval-only",
                       "--json", "--k", "3", *STAFF)  # fmt: skip
    hits = json.loads(output)
    assert len(hits) <= 3 and all(h["doc_id"] != "hr/lohnbaender-2026.md" for h in hits)
    code, output = run("query", "Ferien", "--index", str(index_path), "--retrieval-only",
                       "--mode", "bm25", *STAFF)  # fmt: skip
    assert output.startswith("[1] personalhandbuch/ferien.md")
    code, output = run("query", "und oder", "--index", str(index_path), "--retrieval-only", *STAFF)
    assert "Keine freigegebenen Treffer" in output


def test_query_with_llm(index_path: Path) -> None:
    reply = {"answer": "Mindestens 14 Zeichen [1].", "abstain": False}
    body = {"choices": [{"message": {"content": json.dumps(reply)}, "finish_reason": "stop"}]}
    with serve([Scripted(200, body)]) as server:
        code, output = run("query", "Wie lang muss ein Passwort mindestens sein?",
                           "--index", str(index_path), "--llm-base-url", server.base_url,
                           "--llm-model", "test-modell", *STAFF)  # fmt: skip
    assert code == 0
    assert output.startswith("Mindestens 14 Zeichen [1].")
    assert "Sprachmodells test-modell" in output


def test_ingest_requires_acl(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("# A\n\nText", encoding="utf-8")
    code, _ = run("ingest", str(tmp_path / "docs"), "--index", str(tmp_path / "i.json"))
    assert code == 1 and "Keine Zugriffsregel" in capsys.readouterr().err
    code, output = run("ingest", str(tmp_path / "docs"), "--index", str(tmp_path / "i.json"),
                       "--default-classification", "intern", "--default-group", "team",
                       "--chunk-size", "200", "--chunk-overlap", "20")  # fmt: skip
    assert code == 0 and "1 Dokumente" in output


def test_ingest_with_remote_embedder(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("# A\n\nText", encoding="utf-8")
    response = {"data": [{"index": 0, "embedding": [0.6, 0.8]}]}
    with serve([Scripted(200, response)]) as server:
        code, output = run("ingest", str(tmp_path / "docs"), "--index", str(tmp_path / "i.json"),
                           "--default-classification", "intern", "--default-group", "t",
                           "--embedder", "openai", "--embed-base-url", server.base_url,
                           "--embed-model", "nomic-embed-text")  # fmt: skip
    assert code == 0 and "openai-compatible:nomic-embed-text" in output


def test_demo_corpus_refuses_non_empty_target(tmp_path: Path) -> None:
    (tmp_path / "x").write_text("x")
    assert run("demo-corpus", str(tmp_path))[0] == 2


def test_eval_with_thresholds(tmp_path: Path) -> None:
    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps({"splits": {"dev": {"answers.false_answers": 99}}}))
    code, output = run("eval", "--split", "dev", "--thresholds", str(ok),
                       "--json-out", str(tmp_path / "r" / "r.json"),
                       "--markdown-out", str(tmp_path / "r" / "r.md"))  # fmt: skip
    assert code == 0 and "Alle Schwellen eingehalten" in output
    assert json.loads((tmp_path / "r" / "r.json").read_text())["splits"]["dev"]
    assert (tmp_path / "r" / "r.md").read_text().startswith("Erzeugt mit")
    strict = tmp_path / "strict.json"
    strict.write_text(json.dumps({"splits": {"dev": {"answers.abstention_accuracy": 1.01}}}))
    code, output = run("eval", "--split", "dev", "--thresholds", str(strict))
    assert code == 1 and "SCHWELLE VERLETZT" in output
