"""Protokollierung von Zugriffen (wer hat welche Abschnitte erhalten).

Standardmässig wird der Fragetext **nicht** gespeichert (Datensparsamkeit);
``query_logging="sha256"`` speichert einen Hashwert. Das ist eine
Pseudonymisierung, keine Anonymisierung: Kurze Fragen lassen sich durch
Ausprobieren zurückrechnen.

Ob und wie lange protokolliert werden muss, hängt vom Einsatz ab (siehe
``docs/revdsg.md``). Schlägt das Schreiben fehl, wird standardmässig keine
Antwort ausgegeben (:class:`~gradweight_rag.errors.AuditError`).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol

from .errors import AuditError, ConfigurationError

QueryLogging = Literal["none", "sha256", "plain"]


@dataclass(frozen=True, slots=True)
class AuditEvent:
    timestamp: str
    user_id: str
    clearance: str
    groups: tuple[str, ...]
    doc_ids: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    cited_chunk_ids: tuple[str, ...]
    abstained: bool
    abstain_reason: str | None
    generator: str
    query: str | None = None
    query_sha256: str | None = None


class AuditSink(Protocol):
    def record(self, event: AuditEvent) -> None: ...


def make_event(
    *,
    user_id: str,
    clearance: str,
    groups: Sequence[str],
    doc_ids: Sequence[str],
    chunk_ids: Sequence[str],
    cited_chunk_ids: Sequence[str],
    abstained: bool,
    abstain_reason: str | None,
    generator: str,
    query: str,
    query_logging: QueryLogging,
) -> AuditEvent:
    if query_logging not in ("none", "sha256", "plain"):
        raise ConfigurationError(f"Unbekannter query_logging-Modus: {query_logging!r}")
    return AuditEvent(
        timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        user_id=user_id,
        clearance=clearance,
        groups=tuple(sorted(groups)),
        doc_ids=tuple(dict.fromkeys(doc_ids)),
        chunk_ids=tuple(chunk_ids),
        cited_chunk_ids=tuple(cited_chunk_ids),
        abstained=abstained,
        abstain_reason=abstain_reason,
        generator=generator,
        query=query if query_logging == "plain" else None,
        query_sha256=(
            hashlib.sha256(query.encode("utf-8")).hexdigest() if query_logging == "sha256" else None
        ),
    )


class JsonlAuditSink:
    """Hängt Ereignisse als JSON-Zeilen an eine Datei an (Rechte 0600 bei Neuanlage)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(self, event: AuditEvent) -> None:
        line = json.dumps(asdict(event), ensure_ascii=False, sort_keys=True) + "\n"
        try:
            with self._lock:
                fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.flush()
                    os.fsync(handle.fileno())
        except OSError as exc:
            raise AuditError(f"Protokoll {self.path} nicht schreibbar: {exc}") from exc


class MemoryAuditSink:
    """Hält Ereignisse im Speicher (für Tests und Auswertungen)."""

    def __init__(self) -> None:
        self.events: list[AuditEvent] = []

    def record(self, event: AuditEvent) -> None:
        self.events.append(event)
