"""Loader für Text, Markdown, HTML und PDF mit Zugriffsregeln.

Jedes Dokument braucht eine Zugriffsregel. Sie wird in dieser Reihenfolge
bestimmt:

1. Angaben im Dokument selbst: Front Matter (Markdown/Text) oder
   ``<meta name="gw-classification">`` und ``gw-groups``/``gw-users`` (HTML).
2. Die erste passende Regel eines :class:`AclManifest` (``acl.json``).
3. Die explizit übergebene Standardregel ``default_policy``.

Trifft nichts zu, bricht das Laden mit :class:`~gradweight_rag.errors.IngestError`
ab: Ein Dokument ohne Regel wird nie stillschweigend indexiert.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from .acl import AccessPolicy
from .documents import Document, MediaType, PageSpan
from .errors import ConfigurationError, IngestError

logger = logging.getLogger(__name__)

DEFAULT_MAX_BYTES = 20_000_000
SUPPORTED_SUFFIXES = (".md", ".markdown", ".txt", ".html", ".htm", ".pdf")
MANIFEST_NAME = "acl.json"

_ACL_KEYS = {
    "klassifizierung": "classification",
    "classification": "classification",
    "gruppen": "groups",
    "groups": "groups",
    "benutzer": "users",
    "users": "users",
}
_TITLE_KEYS = {"titel", "title"}


# --- Manifest ----------------------------------------------------------------


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Übersetzt ein Glob-Muster mit ``**`` in einen regulären Ausdruck.

    ``*`` passt innerhalb eines Pfadsegments, ``**`` über Segmentgrenzen.

    >>> bool(glob_to_regex("hr/**").fullmatch("hr/a/b.md"))
    True
    >>> bool(glob_to_regex("*.md").fullmatch("hr/a.md"))
    False
    """
    i, out = 0, []
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out))


@dataclass(frozen=True, slots=True)
class AclRule:
    pattern: str
    policy: AccessPolicy

    def matches(self, relative_path: str) -> bool:
        return glob_to_regex(self.pattern).fullmatch(relative_path) is not None


@dataclass(frozen=True, slots=True)
class AclManifest:
    """Geordnete Liste von Pfadmustern mit Zugriffsregeln; die erste passende gilt."""

    rules: tuple[AclRule, ...]

    def policy_for(self, relative_path: str) -> AccessPolicy | None:
        for rule in self.rules:
            if rule.matches(relative_path):
                return rule.policy
        return None

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> AclManifest:
        if data.get("version") != 1:
            raise ConfigurationError("acl.json: 'version' muss 1 sein")
        rules_raw = data.get("rules")
        if not isinstance(rules_raw, list):
            raise ConfigurationError("acl.json: 'rules' muss eine Liste sein")
        rules: list[AclRule] = []
        for i, raw in enumerate(rules_raw):
            if not isinstance(raw, dict) or not isinstance(raw.get("pattern"), str):
                raise ConfigurationError(f"acl.json: Regel {i} ohne gültiges 'pattern'")
            body = {k: v for k, v in raw.items() if k != "pattern"}
            rules.append(AclRule(str(raw["pattern"]), AccessPolicy.from_dict(body)))
        return cls(tuple(rules))

    @classmethod
    def load(cls, path: str | Path) -> AclManifest:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(f"acl.json nicht lesbar: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigurationError("acl.json: erwartet ein JSON-Objekt")
        return cls.from_dict(data)


# --- Front Matter ------------------------------------------------------------


def split_front_matter(text: str) -> tuple[dict[str, str], str, int]:
    """Trennt einen ``---``-Kopf mit ``schlüssel: wert``-Zeilen vom Text.

    Gibt ``(felder, rest, offset)`` zurück; ``offset`` ist die Position des
    Rests im Originaltext. Es wird bewusst nur diese einfache Teilmenge von YAML
    unterstützt (keine Verschachtelung, keine Listen-Syntax).
    """
    if not text.startswith("---\n") and not text.startswith("---\r\n"):
        return {}, text, 0
    lines = text.splitlines(keepends=True)
    fields: dict[str, str] = {}
    offset = len(lines[0])
    for line in lines[1:]:
        offset += len(line)
        stripped = line.strip()
        if stripped in {"---", "..."}:
            return fields, text[offset:], offset
        if not stripped or stripped.startswith("#"):
            continue
        key, sep, value = stripped.partition(":")
        if not sep or not key.strip():
            raise IngestError(f"Ungültige Front-Matter-Zeile: {stripped!r}")
        fields[key.strip().casefold()] = value.strip().strip("\"'")
    raise IngestError("Front Matter ohne abschliessendes '---'")


def _split_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def policy_from_fields(fields: Mapping[str, str]) -> AccessPolicy | None:
    """Zugriffsregel aus Front-Matter- oder Meta-Feldern; ``None`` ohne ACL-Angaben."""
    acl: dict[str, str] = {}
    for key, value in fields.items():
        target = _ACL_KEYS.get(key)
        if target is not None:
            if target in acl:
                raise IngestError(f"Zugriffsfeld doppelt angegeben: {key!r}")
            acl[target] = value
    if not acl:
        return None
    if "classification" not in acl:
        raise IngestError("Zugriffsangaben ohne 'klassifizierung'")
    try:
        return AccessPolicy.create(
            acl["classification"],
            groups=_split_list(acl.get("groups", "")),
            users=_split_list(acl.get("users", "")),
        )
    except ConfigurationError as exc:
        raise IngestError(str(exc)) from exc


# --- HTML --------------------------------------------------------------------

_SKIP_TAGS = {"script", "style", "noscript", "template", "head", "nav", "svg"}
_BLOCK_TAGS = {
    "p", "div", "section", "article", "main", "header", "footer", "ul", "ol", "li",
    "table", "tr", "br", "hr", "blockquote", "pre", "dl", "dt", "dd", "figure",
}  # fmt: skip


class _HtmlExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.meta: dict[str, str] = {}
        self.title = ""
        self._skip_depth = 0
        self._in_title = False
        self._heading: int | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "meta":
            values = {k: v or "" for k, v in attrs}
            name = values.get("name", "").casefold()
            if name.startswith("gw-"):
                self.meta[name[3:]] = values.get("content", "")
            return
        if tag == "title":
            self._in_title = True
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if re.fullmatch(r"h[1-6]", tag):
            self._heading = int(tag[1])
            self.parts.append("\n\n" + "#" * self._heading + " ")
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if re.fullmatch(r"h[1-6]", tag):
            self._heading = None
            self.parts.append("\n\n")
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        if self._skip_depth:
            return
        if self._heading is not None:
            data = " ".join(data.split())
        self.parts.append(data)


def html_to_markdown(html: str) -> tuple[str, str, dict[str, str]]:
    """Wandelt HTML in Text mit Markdown-Überschriften um.

    Gibt ``(text, titel, meta)`` zurück. Skripte, Styles und Navigation werden
    verworfen. ``meta`` enthält die ``gw-*``-Meta-Angaben ohne Präfix.
    """
    parser = _HtmlExtractor()
    parser.feed(html)
    parser.close()
    raw = "".join(parser.parts)
    lines = [" ".join(line.split()) if not line.startswith("#") else line.strip()
             for line in raw.splitlines()]  # fmt: skip
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"
    return text, " ".join(parser.title.split()), parser.meta


# --- Einzelne Dateien --------------------------------------------------------


def _read_text(path: Path, max_bytes: int) -> str:
    data = _read_bytes(path, max_bytes)
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestError(f"{path}: keine gültige UTF-8-Datei ({exc.reason})") from exc


def _read_bytes(path: Path, max_bytes: int) -> bytes:
    try:
        size = path.stat().st_size
        if size > max_bytes:
            raise IngestError(f"{path}: Datei grösser als {max_bytes} Bytes")
        return path.read_bytes()
    except OSError as exc:
        raise IngestError(f"{path}: nicht lesbar ({exc})") from exc


def _first_heading(text: str) -> str:
    match = re.search(r"^#[ \t]+(.+?)[ \t#]*$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def _resolve_policy(
    explicit: AccessPolicy | None,
    relative: str,
    manifest: AclManifest | None,
    default_policy: AccessPolicy | None,
) -> AccessPolicy:
    if explicit is not None:
        return explicit
    if manifest is not None:
        policy = manifest.policy_for(relative)
        if policy is not None:
            return policy
    if default_policy is not None:
        return default_policy
    raise IngestError(
        f"Keine Zugriffsregel für {relative!r}: weder im Dokument noch in acl.json; "
        "ohne Regel wird nicht indexiert"
    )


def load_file(
    path: str | Path,
    *,
    doc_id: str | None = None,
    manifest: AclManifest | None = None,
    default_policy: AccessPolicy | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> Document:
    """Lädt eine einzelne Datei; ``doc_id`` ist standardmässig der Dateiname."""
    path = Path(path)
    relative = doc_id or path.name
    suffix = path.suffix.casefold()
    if suffix not in SUPPORTED_SUFFIXES:
        raise IngestError(f"{path}: Dateityp {suffix!r} wird nicht unterstützt")

    explicit: AccessPolicy | None
    pages: tuple[PageSpan, ...] = ()
    media_type: MediaType = "text/markdown"
    metadata: dict[str, str] = {}
    if suffix == ".pdf":
        text, title, pages = _load_pdf(path, max_bytes)
        explicit, media_type = None, "text/plain"
    elif suffix in {".html", ".htm"}:
        text, title, meta = html_to_markdown(_read_text(path, max_bytes))
        explicit = policy_from_fields(meta)
        title = title or _first_heading(text)
    else:
        fields, text, _ = split_front_matter(_read_text(path, max_bytes))
        explicit = policy_from_fields(fields)
        title = next((fields[k] for k in _TITLE_KEYS if k in fields), "")
        metadata = {k: v for k, v in fields.items() if k not in _ACL_KEYS and k not in _TITLE_KEYS}
        if suffix == ".txt":
            media_type = "text/plain"
            title = title or next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        else:
            title = title or _first_heading(text)

    policy = _resolve_policy(explicit, relative, manifest, default_policy)
    if not policy.grants_anyone:
        logger.warning("Zugriffsregel von %s gibt niemandem Zugriff", relative)
    return Document(
        doc_id=relative,
        text=text,
        policy=policy,
        title=title,
        source=relative,
        media_type=media_type,
        pages=pages,
        metadata=metadata,
    )


def _load_pdf(path: Path, max_bytes: int) -> tuple[str, str, tuple[PageSpan, ...]]:
    try:
        from pypdf import PdfReader  # optionale Abhängigkeit (Extra "pdf")
        from pypdf.errors import PdfReadError
    except ImportError as exc:
        raise IngestError("PDF-Unterstützung fehlt: pip install 'gradweight-rag[pdf]'") from exc
    _read_bytes(path, max_bytes)  # Grössenprüfung
    try:
        reader = PdfReader(str(path))
        page_texts = [page.extract_text() or "" for page in reader.pages]
        title = str(reader.metadata.title or "") if reader.metadata else ""
    except (PdfReadError, OSError, ValueError) as exc:
        raise IngestError(f"{path}: PDF nicht lesbar ({exc})") from exc
    parts: list[str] = []
    spans: list[PageSpan] = []
    offset = 0
    for number, page_text in enumerate(page_texts, start=1):
        cleaned = page_text.strip()
        if cleaned:
            spans.append(PageSpan(number, offset, offset + len(cleaned)))
            parts.append(cleaned)
            offset += len(cleaned) + 2
    return "\n\n".join(parts), title, tuple(spans)


# --- Verzeichnisse -----------------------------------------------------------


def iter_source_files(root: Path, suffixes: Sequence[str] = SUPPORTED_SUFFIXES) -> list[Path]:
    """Unterstützte Dateien unter ``root``, sortiert, ohne versteckte Pfade.

    Symbolische Links werden übersprungen, damit keine Dateien ausserhalb von
    ``root`` indexiert werden.
    """
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        rel_parts = path.relative_to(root).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if path.is_symlink():
            logger.warning("Symbolischer Link übersprungen: %s", path)
            continue
        if path.is_file() and path.suffix.casefold() in suffixes and path.name != MANIFEST_NAME:
            files.append(path)
    return files


def load_directory(
    root: str | Path,
    *,
    manifest: AclManifest | str | Path | None = None,
    default_policy: AccessPolicy | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    on_file: Callable[[Path], None] | None = None,
) -> list[Document]:
    """Lädt alle unterstützten Dateien unter ``root``.

    Liegt im Wurzelverzeichnis eine ``acl.json`` und wird kein ``manifest``
    übergeben, wird sie verwendet. Die ``doc_id`` ist der relative POSIX-Pfad.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise IngestError(f"Verzeichnis nicht gefunden: {root_path}")
    if manifest is None and (root_path / MANIFEST_NAME).is_file():
        manifest = root_path / MANIFEST_NAME
    resolved = AclManifest.load(manifest) if isinstance(manifest, (str, Path)) else manifest
    documents: list[Document] = []
    for path in iter_source_files(root_path):
        if on_file is not None:
            on_file(path)
        relative = path.relative_to(root_path).as_posix()
        documents.append(
            load_file(
                path,
                doc_id=relative,
                manifest=resolved,
                default_policy=default_policy,
                max_bytes=max_bytes,
            )
        )
    return documents


def documents_from_texts(
    items: Iterable[tuple[str, str, AccessPolicy]], *, media_type: MediaType = "text/markdown"
) -> list[Document]:
    """Erzeugt Dokumente direkt aus ``(doc_id, text, policy)``-Tupeln."""
    docs = []
    for doc_id, text, policy in items:
        fields, body, _ = split_front_matter(text)
        title = next((fields[k] for k in _TITLE_KEYS if k in fields), "") or _first_heading(body)
        docs.append(
            Document(
                doc_id=doc_id,
                text=body,
                policy=policy,
                title=title,
                source=doc_id,
                media_type=media_type,
            )
        )
    return docs
