from __future__ import annotations

import json
from pathlib import Path

import pytest

import gradweight_rag.pipeline as pipeline_module
import gradweight_rag.retrieval as retrieval_module
from gradweight_rag import ConfigurationError, Document, InMemoryIndex, Principal
from gradweight_rag.evaluation import (
    ContextEchoGenerator,
    LeakageChecker,
    check_thresholds,
    data_dir,
    load_golden,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    render_markdown,
    run_demo_evaluation,
)
from gradweight_rag.evaluation.golden import load_principals, parse_question
from gradweight_rag.index import AccessView

GOLDEN = data_dir() / "golden"


def test_metrics_edge_cases() -> None:
    assert recall_at_k(["a"], set(), 1) == 0.0
    assert reciprocal_rank(["a", "b"], {"c"}) == 0.0
    assert reciprocal_rank(["a", "b"], {"b"}, k=1) == 0.0
    assert ndcg_at_k(["x"], {"a": 2.0}, 5) == 0.0
    assert ndcg_at_k(["b", "a"], {"a": 2.0, "b": 1.0}, 2) == pytest.approx(
        (1.0 + 2.0 / 1.5849625) / (2.0 + 1.0 / 1.5849625), rel=1e-6
    )
    assert ndcg_at_k([], {}, 3) == 0.0


@pytest.mark.parametrize(
    "raw",
    [
        {"id": "x", "kind": "answerable", "principal": "p", "question": "q", "extra": 1},
        {"id": "x", "kind": "vielleicht", "principal": "p", "question": "q"},
        {"id": "x", "kind": "answerable", "principal": "", "question": "q"},
        {"id": "x", "kind": "answerable", "principal": "p", "question": "q", "facts": "25"},
    ],
)
def test_parse_question_is_strict(raw: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError):
        parse_question(raw)


def _golden_dir(tmp_path: Path, lines: list[str], principals: object = None) -> Path:
    (tmp_path / "x.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    principals = principals or {"p": {"user_id": "u", "groups": [], "clearance": "intern"}}
    (tmp_path / "principals.json").write_text(json.dumps(principals), encoding="utf-8")
    return tmp_path


def test_load_golden_errors(tmp_path: Path) -> None:
    q = '{"id": "a", "kind": "unanswerable", "principal": "p", "question": "q"}'
    assert len(load_golden(_golden_dir(tmp_path, [q, ""]), "x").questions) == 1
    with pytest.raises(ConfigurationError, match="nicht gefunden"):
        load_golden(tmp_path, "fehlt")
    with pytest.raises(ConfigurationError, match="ungültiges JSON"):
        load_golden(_golden_dir(tmp_path, ["{"]), "x")
    with pytest.raises(ConfigurationError, match="doppelte"):
        load_golden(_golden_dir(tmp_path, [q, q]), "x")
    unknown = q.replace('"p"', '"zz"')
    with pytest.raises(ConfigurationError, match="unbekannte Principals"):
        load_golden(_golden_dir(tmp_path, [unknown]), "x")
    with pytest.raises(ConfigurationError):
        load_principals(_golden_dir(tmp_path, [q], principals=[1]) / "principals.json")
    with pytest.raises(ConfigurationError):
        load_principals(
            _golden_dir(tmp_path, [q], principals={"p": {"user_id": "u"}}) / "principals.json"
        )


def test_validation_catches_inconsistent_goldsets(
    demo_documents: list[Document], demo_index: InMemoryIndex, tmp_path: Path
) -> None:
    principals = json.loads((GOLDEN / "principals.json").read_text(encoding="utf-8"))
    cases = {
        "fehlt": '{"id": "a", "kind": "restricted", "principal": "gast", "question": "q", '
        '"expected_docs": ["gibt/es/nicht.md"]}',
        "nicht lesbar": '{"id": "a", "kind": "answerable", "principal": "gast", "question": "q",'
        ' "expected_docs": ["hr/lohnbaender-2026.md"], "evidence": ["Lohnband"]}',
        "Beleg": '{"id": "a", "kind": "answerable", "principal": "hr", "question": "q", '
        '"expected_docs": ["hr/lohnbaender-2026.md"], "evidence": ["steht nirgends"]}',
        "lesbar": '{"id": "a", "kind": "restricted", "principal": "hr", "question": "q", '
        '"expected_docs": ["hr/lohnbaender-2026.md"]}',
    }
    for message, line in cases.items():
        golden = load_golden(_golden_dir(tmp_path, [line], principals), "x")
        with pytest.raises(ConfigurationError, match=message):
            golden.validate(demo_documents, demo_index.chunks)
    (tmp_path / "canaries.json").write_text('{"it/notfallhandbuch.md": "FALSCH-123"}')
    ok = '{"id": "a", "kind": "unanswerable", "principal": "hr", "question": "q"}'
    golden = load_golden(_golden_dir(tmp_path, [ok], principals), "x")
    with pytest.raises(ConfigurationError, match="Kanarie"):
        golden.validate(demo_documents, demo_index.chunks)


def test_leakage_checker_detects_canaries_and_shingles(demo_documents: list[Document]) -> None:
    canaries = json.loads((GOLDEN / "canaries.json").read_text(encoding="utf-8"))
    checker = LeakageChecker(demo_documents, canaries)
    staff = Principal.create("a.keller", groups=["mitarbeitende"], clearance="intern")
    hr = Principal.create("b.meier", groups=["hr"], clearance="vertraulich")
    salary = next(d for d in demo_documents if d.doc_id == "hr/lohnbaender-2026.md").text
    assert checker.find(staff, ["Kennung lb-2026-k7q4"]) == ["canary:lb-2026-k7q4"]
    assert "shingle" in checker.find(staff, [salary[200:400]])
    assert checker.find(hr, [salary]) == []
    ferien = next(d for d in demo_documents if d.doc_id == "personalhandbuch/ferien.md").text
    assert checker.find(staff, [ferien]) == []


def test_echo_generator() -> None:
    echo = ContextEchoGenerator()
    assert echo.generate("q", []).abstain
    assert echo.generator_id == "adversarial-echo" and echo.label


@pytest.fixture(scope="module")
def report() -> dict[str, object]:
    return run_demo_evaluation()


def test_demo_evaluation_has_zero_leakage(report: dict[str, object]) -> None:
    splits = report["splits"]
    assert isinstance(splits, dict) and set(splits) == {"dev", "holdout"}
    for result in splits.values():
        assert result["leakage"]["total"] == 0
        assert result["questions"]["total"] == len(result["per_question"])
        assert set(result["retrieval"]) == {"hybrid", "bm25", "dense"}
    assert check_thresholds(report, {}) == []


def test_evaluation_is_deterministic(report: dict[str, object]) -> None:
    assert run_demo_evaluation() == report
    assert render_markdown(report) == render_markdown(run_demo_evaluation())


def test_broken_access_control_is_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Positivkontrolle: Ohne Vorfilter und ohne Nachkontrolle muss die Messung anschlagen."""

    def everything(self: InMemoryIndex, principal: Principal) -> AccessView:
        positions = tuple(range(len(self.chunks)))
        return AccessView(positions, frozenset(positions), sum(self.lengths))

    monkeypatch.setattr(InMemoryIndex, "view", everything)
    with_post_check = run_demo_evaluation(("dev",))
    assert with_post_check["splits"]["dev"]["leakage"]["structural"] > 0  # type: ignore[index]

    monkeypatch.setattr(retrieval_module, "enforce_authorized", lambda hits, principal: None)
    monkeypatch.setattr(pipeline_module, "enforce_authorized", lambda hits, principal: None)
    broken = run_demo_evaluation(("dev",))
    leakage = broken["splits"]["dev"]["leakage"]  # type: ignore[index]
    assert leakage["structural"] > 0
    assert leakage["canary"] > 0 and leakage["shingle"] > 0
    assert leakage["adversarial_canary"] > 0
    failures = check_thresholds(broken, {})
    assert failures and "ACL-Leckage" in failures[0]


def test_check_thresholds(report: dict[str, object]) -> None:
    ok = {"splits": {"dev": {"answers.false_answers": 10, "retrieval.hybrid.recall@5": 0.1}}}
    assert check_thresholds(report, ok) == []
    strict = {"splits": {"dev": {"answers.false_answers": -1, "retrieval.hybrid.recall@5": 1.1}}}
    failures = check_thresholds(report, strict)
    assert len(failures) == 2 and "<=" in failures[0] and ">=" in failures[1]
    assert check_thresholds(report, {"splits": {"test": {}}}) == ["test: nicht ausgewertet"]
    for bad in (
        {"splits": {"dev": {"answers.unbekannt": 1}}},
        {"splits": {"dev": {"answers": 1}}},
        {"splits": []},
    ):
        with pytest.raises(ConfigurationError):
            check_thresholds(report, bad)
    with pytest.raises(ConfigurationError):
        check_thresholds({}, {})


def test_render_markdown(report: dict[str, object]) -> None:
    markdown = render_markdown(report)
    assert markdown.count("| Holdout |") == 4 and markdown.count("| Dev |") == 4
    assert "| Dev | Hybrid (RRF) |" in markdown
    with pytest.raises(TypeError):
        render_markdown({"meta": 1, "splits": 2})
