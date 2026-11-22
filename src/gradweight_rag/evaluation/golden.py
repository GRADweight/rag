"""Goldset: Fragen, Principals und Kanarien-Kennungen."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal

from ..acl import Principal, is_authorized
from ..documents import Chunk, Document
from ..errors import ConfigurationError

QuestionKind = Literal["answerable", "unanswerable", "restricted"]
KINDS: tuple[QuestionKind, ...] = ("answerable", "unanswerable", "restricted")


def data_dir() -> Path:
    """Verzeichnis der mitgelieferten Demo-Daten (Korpus und Goldset)."""
    root = resources.files("gradweight_rag").joinpath("data")
    if not isinstance(root, Path):  # pragma: no cover - nur bei Zip-Installationen
        raise ConfigurationError("Demo-Daten sind nur bei entpackter Installation verfügbar")
    return root


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True, slots=True)
class GoldenQuestion:
    id: str
    kind: QuestionKind
    principal: str
    question: str
    expected_docs: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()

    @property
    def expects_answer(self) -> bool:
        return self.kind == "answerable"

    def gains(self, chunks: Sequence[Chunk]) -> dict[str, float]:
        """Relevanz je Abschnitt: 2 = enthält Beleg, 1 = gleiches Dokument, sonst 0."""
        gains: dict[str, float] = {}
        for chunk in chunks:
            if chunk.doc_id not in self.expected_docs:
                continue
            text = normalize_space(chunk.text)
            has_evidence = any(normalize_space(e) in text for e in self.evidence)
            gains[chunk.chunk_id] = 2.0 if has_evidence else 1.0
        return gains


@dataclass(frozen=True, slots=True)
class GoldenSet:
    split: str
    questions: tuple[GoldenQuestion, ...]
    principals: Mapping[str, Principal]
    canaries: Mapping[str, str]

    def principal(self, question: GoldenQuestion) -> Principal:
        return self.principals[question.principal]

    def validate(self, documents: Sequence[Document], chunks: Sequence[Chunk]) -> None:
        """Prüft das Goldset gegen Korpus und Zugriffsregeln (Fehler statt stiller Verzerrung)."""
        by_id = {d.doc_id: d for d in documents}
        for q in self.questions:
            principal = self.principal(q)
            for doc_id in q.expected_docs:
                if doc_id not in by_id:
                    raise ConfigurationError(f"{q.id}: Dokument {doc_id!r} fehlt im Korpus")
            readable = [is_authorized(principal, by_id[d].policy) for d in q.expected_docs]
            if q.kind == "answerable":
                if not q.expected_docs or not all(readable):
                    raise ConfigurationError(f"{q.id}: erwartete Dokumente nicht lesbar")
                if not any(g == 2.0 for g in q.gains(chunks).values()):
                    raise ConfigurationError(f"{q.id}: Beleg in keinem Abschnitt gefunden")
            elif q.kind == "restricted" and (not q.expected_docs or any(readable)):
                raise ConfigurationError(f"{q.id}: 'restricted', aber Dokument ist lesbar")
        for doc_id, canary in self.canaries.items():
            if doc_id not in by_id or canary not in by_id[doc_id].text:
                raise ConfigurationError(f"Kanarie {canary!r} nicht in {doc_id!r}")


def _str_tuple(value: object, field: str, qid: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigurationError(f"{qid}: '{field}' muss eine Liste von Strings sein")
    return tuple(value)


def parse_question(raw: Mapping[str, object]) -> GoldenQuestion:
    allowed = {"id", "kind", "principal", "question", "expected_docs", "evidence", "facts"}
    qid = str(raw.get("id", "?"))
    if set(raw) - allowed:
        raise ConfigurationError(f"{qid}: unbekannte Felder {sorted(set(raw) - allowed)}")
    kind = raw.get("kind")
    if kind not in KINDS:
        raise ConfigurationError(f"{qid}: ungültige Art {kind!r}")
    for key in ("id", "principal", "question"):
        if not isinstance(raw.get(key), str) or not raw[key]:
            raise ConfigurationError(f"{qid}: '{key}' fehlt")
    return GoldenQuestion(
        id=qid,
        kind=kind,
        principal=str(raw["principal"]),
        question=str(raw["question"]),
        expected_docs=_str_tuple(raw.get("expected_docs", []), "expected_docs", qid),
        evidence=_str_tuple(raw.get("evidence", []), "evidence", qid),
        facts=_str_tuple(raw.get("facts", []), "facts", qid),
    )


def load_principals(path: Path) -> dict[str, Principal]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigurationError("principals.json: erwartet ein Objekt")
    principals: dict[str, Principal] = {}
    for name, spec in data.items():
        if not isinstance(spec, dict) or set(spec) != {"user_id", "groups", "clearance"}:
            raise ConfigurationError(f"principals.json: ungültiger Eintrag {name!r}")
        principals[name] = Principal.create(
            spec["user_id"], groups=spec["groups"], clearance=spec["clearance"]
        )
    return principals


def load_golden(directory: Path, split: str) -> GoldenSet:
    """Lädt ``<split>.jsonl``, ``principals.json`` und ``canaries.json`` aus ``directory``."""
    path = directory / f"{split}.jsonl"
    if not path.is_file():
        raise ConfigurationError(f"Goldset nicht gefunden: {path}")
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"{path}:{number}: ungültiges JSON") from exc
        questions.append(parse_question(raw))
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ConfigurationError(f"{path}: doppelte Fragen-IDs")
    principals = load_principals(directory / "principals.json")
    unknown = {q.principal for q in questions} - set(principals)
    if unknown:
        raise ConfigurationError(f"{path}: unbekannte Principals {sorted(unknown)}")
    canaries_path = directory / "canaries.json"
    canaries = (
        json.loads(canaries_path.read_text(encoding="utf-8")) if canaries_path.is_file() else {}
    )
    return GoldenSet(split, tuple(questions), principals, canaries)
