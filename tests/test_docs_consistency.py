"""Dokumentation und Ergebnisdateien müssen zum Code passen.

Jede Zahl im README stammt aus `gradweight-rag eval`; Beispiele im README werden
ausgeführt und ihre Ausgabe verglichen; qualitative Aussagen zur Evaluation werden gegen
die erzeugten Ergebnisse geprüft.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import shlex
from pathlib import Path

import pytest

import gradweight_rag
from gradweight_rag import AclManifest
from gradweight_rag.cli import main
from gradweight_rag.evaluation import data_dir, render_markdown, run_demo_evaluation
from gradweight_rag.loaders import policy_from_fields, split_front_matter

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _between(text: str, marker: str) -> str:
    match = re.search(rf"<!-- {marker}:start -->\n(.*?)<!-- {marker}:end -->", text, re.DOTALL)
    assert match, marker
    return match.group(1)


def _fenced(block: str, language: str) -> str:
    match = re.search(rf"```{language}\n(.*?)```", block, re.DOTALL)
    assert match, language
    return match.group(1)


@pytest.fixture(scope="module")
def report() -> dict[str, object]:
    return run_demo_evaluation()


def _split(report: dict[str, object], name: str) -> dict[str, object]:
    splits = report["splits"]
    assert isinstance(splits, dict)
    result = splits[name]
    assert isinstance(result, dict)
    return result


def test_readme_results_are_generated(report: dict[str, object]) -> None:
    assert _between(README, "eval") == render_markdown(report)


def test_result_files_are_current(report: dict[str, object]) -> None:
    stored = json.loads((ROOT / "eval" / "results" / "offline.json").read_text(encoding="utf-8"))
    assert stored == json.loads(json.dumps(report))
    markdown = (ROOT / "eval" / "results" / "offline.md").read_text(encoding="utf-8")
    assert markdown == render_markdown(report)


def test_first_holdout_run_differs_only_in_answer_metrics(report: dict[str, object]) -> None:
    first = json.loads(
        (ROOT / "eval" / "results" / "holdout-erstlauf.json").read_text(encoding="utf-8")
    )
    for name in ("dev", "holdout"):
        now, then = _split(report, name), first["splits"][name]
        assert now["retrieval"] == then["retrieval"]
        assert now["questions"] == then["questions"]
        assert now["leakage"] == then["leakage"]
        decisions_now = {q: r["decision_correct"] for q, r in now["per_question"].items()}  # type: ignore[attr-defined]
        decisions_then = {q: r["decision_correct"] for q, r in then["per_question"].items()}
        assert decisions_now == decisions_then


def test_qualitative_claims_in_readme(report: dict[str, object]) -> None:
    dev, holdout = _split(report, "dev"), _split(report, "holdout")
    retrieval_dev, retrieval_hold = dev["retrieval"], holdout["retrieval"]
    answers_dev, answers_hold = dev["answers"], holdout["answers"]
    assert isinstance(retrieval_dev, dict) and isinstance(retrieval_hold, dict)
    assert isinstance(answers_dev, dict) and isinstance(answers_hold, dict)
    # «Auf dem Holdout-Set sinken die Werte gegenüber Dev.»
    assert retrieval_hold["hybrid"]["recall@5"] < retrieval_dev["hybrid"]["recall@5"]
    assert answers_hold["abstention_accuracy"] < answers_dev["abstention_accuracy"]
    # «… die hybride Fusion ist auf dem Holdout-Set bei Recall@1 schlechter als BM25 allein.»
    assert "bei Recall@1 schlechter als BM25 allein" in README
    assert retrieval_hold["hybrid"]["recall@1"] < retrieval_hold["bm25"]["recall@1"]
    # «Urlaub» findet «Ferien» nicht.
    urlaub = holdout["per_question"]["hold-04"]  # type: ignore[index]
    assert urlaub["abstained"] or urlaub["facts_missing"]
    # Korpus und Principals.
    assert "Das\nfiktive Korpus hat 13 Dokumente" in README
    assert report["meta"]["documents"] == 13  # type: ignore[index]
    assert "von sechs Principals" in README
    principals = json.loads((data_dir() / "golden" / "principals.json").read_text("utf-8"))
    assert len(principals) == 6


def test_quickstart_matches_script() -> None:
    script = (ROOT / "scripts" / "quickstart.sh").read_text(encoding="utf-8")
    body = script.split('cd "$(mktemp -d)"\n', 1)[1].lstrip("\n")
    assert _fenced(_between(README, "quickstart"), "bash") == body


def test_quickstart_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    script = _fenced(_between(README, "quickstart"), "bash").replace("\\\n", " ")
    outputs = []
    for line in script.splitlines():
        if not line.startswith("gradweight-rag "):
            continue
        argv = shlex.split(line)[1:]
        buffer = io.StringIO()
        assert main(argv, out=buffer) == 0
        if argv[0] == "query":
            outputs.append(buffer.getvalue())
    expected = _fenced(_between(README, "quickstart-output"), "text")
    assert "".join(outputs) == expected


def _python_examples(text: str) -> list[tuple[str, str | None]]:
    pattern = re.compile(r"```python\n(.*?)```\n(?:\n```text\n(.*?)```)?", re.DOTALL)
    return [(m.group(1), m.group(2)) for m in pattern.finditer(text)]


@pytest.mark.parametrize("path", ["README.md"])
def test_python_examples_run(path: str) -> None:
    examples = _python_examples((ROOT / path).read_text(encoding="utf-8"))
    assert examples
    for code, expected in examples:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(code, path, "exec"), {"__name__": "readme"})  # noqa: S102
        if expected is not None:
            assert buffer.getvalue() == expected


def test_access_rule_examples_are_valid() -> None:
    manifest = AclManifest.from_dict(json.loads(_fenced(README, "json")))
    assert len(manifest.rules) == 2
    assert all(rule.pattern != "**" for rule in manifest.rules)  # kein Catch-all im Beispiel
    assert manifest.policy_for("anderes/datei.md") is None
    fields, _, _ = split_front_matter(_fenced(README, "markdown"))
    policy = policy_from_fields(fields)
    folder = manifest.policy_for("hr/strategie-lohnsystem.md")
    assert policy is not None and folder is not None
    assert policy.narrows(folder)  # das Beispiel verschärft die Ordnerregel


def test_version_is_consistent() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    top = re.search(r"^## \[(\d+\.\d+\.\d+)\]", changelog, re.MULTILINE)
    assert top and top.group(1) == gradweight_rag.__version__


def test_relative_links_exist() -> None:
    for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md"), ROOT / "CONTRIBUTING.md"]:
        text = path.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)#:]+)(?:#[^)]*)?\)", text):
            assert (path.parent / target).exists(), (path.name, target)


def test_license_is_plain_mit() -> None:
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License\n\nCopyright (c) 2026 GRADweight GmbH\n\n")
    assert text.rstrip().endswith("OTHER DEALINGS IN THE\nSOFTWARE.")


def test_no_internal_references() -> None:
    forbidden = [
        "noch " + "NICHT public", "Pruefen " + "vor Public", "Talent" + "-Signal",
        "Ed" + "in", "/Us" + "ers/", "edin" + "@", "Lach" + "nummer", "EVALU" + "ATION",
        "SOVER" + "AE", "internal" + "-kb",
    ]  # fmt: skip
    suffixes = {".md", ".py", ".toml", ".yml", ".json", ".jsonl", ".sql", ".sh", ".txt", ".html"}
    for path in ROOT.rglob("*"):
        parts = path.relative_to(ROOT).parts
        if any(p.startswith(".") and p != ".github" for p in parts) or parts[0] in {"dist"}:
            continue
        if path.is_file() and path.suffix in suffixes:
            text = path.read_text(encoding="utf-8")
            for needle in forbidden:
                assert needle not in text, (path, needle)


def test_python_snippets_in_docs_compile() -> None:
    """Beispiele in docs/ brauchen teils eine Datenbank; sie werden nur kompiliert."""
    for path in (ROOT / "docs").glob("*.md"):
        for code, _ in _python_examples(path.read_text(encoding="utf-8")):
            compile(code, str(path), "exec")


def test_latency_figures_match_measurement() -> None:
    data = json.loads((ROOT / "eval" / "results" / "latenz.json").read_text(encoding="utf-8"))
    for row in data["results"]:
        assert f"{row['search_ms_median']} ms bei {row['chunks']}" in README.replace("\n  ", " ")
    largest = data["results"][-1]
    assert f"bei {largest['chunks']} Abschnitten {largest['build_seconds']} s" in README.replace(
        "\n  ", " "
    )
    assert data["date"] == "2026-10-27" and "27.10.2026" in README
