"""Integritätsprüfungen für Demo-Korpus und Goldset (reine Datenprüfung)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "src" / "gradweight_rag" / "data"
KORPUS = DATA / "korpus"
GOLDEN = DATA / "golden"
KINDS = {"answerable", "unanswerable", "restricted"}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _questions(split: str) -> list[dict[str, object]]:
    lines = (GOLDEN / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_goldset_is_well_formed(split: str) -> None:
    principals = json.loads((GOLDEN / "principals.json").read_text(encoding="utf-8"))
    questions = _questions(split)
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids))
    for q in questions:
        assert q["kind"] in KINDS
        assert q["principal"] in principals
        for doc in q.get("expected_docs", []):  # type: ignore[attr-defined]
            assert (KORPUS / str(doc)).is_file(), doc
        for evidence in q.get("evidence", []):  # type: ignore[attr-defined]
            texts = [
                _norm((KORPUS / str(doc)).read_text(encoding="utf-8"))
                for doc in q["expected_docs"]  # type: ignore[attr-defined]
            ]
            assert any(_norm(str(evidence)) in t for t in texts), (q["id"], evidence)


def test_dev_and_holdout_do_not_share_questions() -> None:
    dev = {str(q["question"]).casefold() for q in _questions("dev")}
    holdout = {str(q["question"]).casefold() for q in _questions("holdout")}
    assert dev.isdisjoint(holdout)


def test_canaries_occur_exactly_in_their_document() -> None:
    canaries = json.loads((GOLDEN / "canaries.json").read_text(encoding="utf-8"))
    for path in KORPUS.rglob("*"):
        if not path.is_file() or path.name == "acl.json":
            continue
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(KORPUS).as_posix()
        for doc, canary in canaries.items():
            assert (canary in text) == (rel == doc), (rel, canary)
