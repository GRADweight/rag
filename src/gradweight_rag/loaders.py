"""Loader für Text, Markdown, HTML und PDF mit Zugriffsregeln.

Jedes Dokument braucht eine Zugriffsregel:

* **Basisregel**: die erste passende Regel eines :class:`AclManifest` (``acl.json``),
  sonst die ausdrücklich übergebene Standardregel ``default_policy``.
* **Dokumentregel** (optional): Front Matter (Markdown/Text) oder
  ``<meta name="gw-classification">``, ``gw-groups``, ``gw-users`` im ``<head>`` (HTML).
  Sie darf die Basisregel nur verschärfen (:meth:`AccessPolicy.narrows`), nie lockern.

Im Zweifel wird nicht indexiert (:class:`~gradweight_rag.errors.IngestError`):
ohne Regel, bei lockernder Dokumentregel, bei doppelten oder nicht lesbaren Angaben
und bei Zugriffsangaben ausserhalb eines gültigen Kopfs (zum Beispiel eine Zeile
``klassifizierung: …`` im Text, weil der Kopf falsch geschrieben ist).
Pfadmuster in ``acl.json`` werden ohne Rücksicht auf Gross-/Kleinschreibung und
Unicode-Normalform verglichen.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from .acl import AccessPolicy, Classification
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
_ACL_LINE = re.compile(
    r"^[ \t>*-]*(klassifizierung|classification|gruppen|groups|benutzer|users)[ \t]*:",
    re.IGNORECASE | re.MULTILINE,
)

FieldValue = str | tuple[str, ...]
"""Wert eines Front-Matter-Felds: Text oder Liste."""


# --- Manifest ----------------------------------------------------------------


def normalize_relative_path(path: str) -> str:
    """Vergleichsform eines relativen Pfads: NFC, ``/`` als Trenner, ohne Gross-/Kleinschreibung.

    >>> normalize_relative_path("HR/./Lohnbänder//Band.md")
    'hr/lohnbänder/band.md'
    """
    unified = unicodedata.normalize("NFC", path).replace("\\", "/")
    parts = [part for part in unified.split("/") if part not in {"", "."}]
    if ".." in parts:
        raise ConfigurationError(f"Pfad darf '..' nicht enthalten: {path!r}")
    return "/".join(parts).casefold()


@functools.lru_cache(maxsize=1024)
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
        regex = glob_to_regex(normalize_relative_path(self.pattern))
        return regex.fullmatch(normalize_relative_path(relative_path)) is not None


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
            pattern = str(raw["pattern"])
            normalize_relative_path(pattern)  # weist '..' ab
            rules.append(AclRule(pattern, AccessPolicy.from_dict(body)))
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


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    if value[:1] in "\"'" or value[-1:] in "\"'":
        raise IngestError(f"Unvollständige Anführungszeichen: {value!r}")
    return value


def _parse_value(value: str) -> FieldValue:
    if value.startswith("{"):
        raise IngestError(f"Verschachtelte Werte werden nicht unterstützt: {value!r}")
    if value.startswith("["):
        inner = value[1:-1]
        if not value.endswith("]") or any(ch in inner for ch in "[]{}"):
            raise IngestError(f"Ungültige Liste: {value!r}")
        items = [_unquote(item.strip()) for item in inner.split(",")] if inner.strip() else []
        if any(not item for item in items):
            raise IngestError(f"Leerer Listeneintrag: {value!r}")
        return tuple(items)
    return _unquote(value)


def split_front_matter(text: str) -> tuple[dict[str, FieldValue], str, int]:
    """Trennt einen Front-Matter-Kopf (``---`` … ``---``) vom Text.

    Gibt ``(felder, rest, offset)`` zurück; ``offset`` ist die Position des Rests im
    Originaltext. Unterstützt wird eine Teilmenge von YAML: ``schlüssel: wert``,
    Listen als ``[a, b]`` oder als eingerückte ``- a``-Zeilen, Kommentare. Vor dem
    Kopf sind ein BOM und Leerzeilen erlaubt, nach ``---`` Leerzeichen. Doppelte
    Schlüssel, verschachtelte Strukturen und ein fehlendes Ende sind Fehler.

    >>> split_front_matter("\\n--- \\ngruppen: [hr, 'gl']\\n---\\nText")[0]
    {'gruppen': ('hr', 'gl')}
    """
    offset = 1 if text.startswith("\ufeff") else 0
    lines = text[offset:].splitlines(keepends=True)
    index = 0
    while index < len(lines) and not lines[index].strip():
        offset += len(lines[index])
        index += 1
    if index >= len(lines) or lines[index].strip() != "---":
        return {}, text, 0
    offset += len(lines[index])
    fields: dict[str, FieldValue] = {}
    list_key: str | None = None
    for line in lines[index + 1 :]:
        offset += len(line)
        stripped = line.strip()
        if stripped in {"---", "..."}:
            return fields, text[offset:], offset
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "-" or stripped.startswith("- "):
            item = _unquote(stripped[1:].strip())
            if list_key is None or not item:
                raise IngestError(f"Listeneintrag ohne Schlüssel oder leer: {stripped!r}")
            current = fields[list_key]
            fields[list_key] = (*(current if isinstance(current, tuple) else ()), item)
            continue
        if line[:1] in {" ", "\t"}:
            raise IngestError(f"Verschachtelte Front-Matter-Zeile: {stripped!r}")
        key, sep, value = stripped.partition(":")
        key = key.strip().casefold()
        if not sep or not key:
            raise IngestError(f"Ungültige Front-Matter-Zeile: {stripped!r}")
        if key in fields:
            raise IngestError(f"Front-Matter-Schlüssel doppelt: {key!r}")
        value = value.strip()
        list_key = key if not value else None
        fields[key] = _parse_value(value) if value else ()
    raise IngestError("Front Matter ohne abschliessendes '---'")


def _as_list(value: FieldValue) -> list[str]:
    if isinstance(value, tuple):
        return [item.strip() for item in value]
    return [part.strip() for part in value.split(",") if part.strip()]


def _as_text(value: FieldValue) -> str:
    return ", ".join(value) if isinstance(value, tuple) else value


def policy_from_fields(fields: Mapping[str, FieldValue]) -> AccessPolicy | None:
    """Zugriffsregel aus Front-Matter- oder Meta-Feldern; ``None`` ohne ACL-Angaben."""
    acl: dict[str, FieldValue] = {}
    for key, value in fields.items():
        target = _ACL_KEYS.get(key.casefold())
        if target is not None:
            if target in acl:
                raise IngestError(f"Zugriffsfeld doppelt angegeben: {key!r}")
            acl[target] = value
    if not acl:
        return None
    classification = acl.get("classification")
    if not isinstance(classification, str) or not classification:
        raise IngestError("Zugriffsangaben ohne gültige 'klassifizierung'")
    try:
        return AccessPolicy.create(
            classification,
            groups=_as_list(acl.get("groups", ())),
            users=_as_list(acl.get("users", ())),
        )
    except ConfigurationError as exc:
        raise IngestError(str(exc)) from exc


def reject_stray_acl_lines(text: str, where: str) -> None:
    """Zugriffsangaben ausserhalb eines gültigen Kopfs sind ein Fehler (nicht ignorieren)."""
    match = _ACL_LINE.search(text)
    if match:
        line = text.count("\n", 0, match.start()) + 1
        raise IngestError(
            f"{where}: Zugriffsangabe {match.group(1)!r} in Zeile {line} steht nicht in einem "
            "gültigen Front-Matter-Kopf; Kopf korrigieren (beginnt und endet mit '---')"
        )


def _declared_classifications(text: str) -> list[Classification]:
    declared = []
    for match in re.finditer(
        r"^[ \t]*(?:klassifizierung|classification)[ \t]*:[ \t]*(.+?)[ \t]*$",
        text,
        re.IGNORECASE | re.MULTILINE,
    ):
        try:
            declared.append(Classification.parse(match.group(1)))
        except ConfigurationError:
            continue
    return declared


# --- HTML --------------------------------------------------------------------

_SKIP_TAGS = {"script", "style", "noscript", "template", "head", "nav", "svg"}
_HEAD_TAGS = {"html", "head", "title", "meta", "link", "style", "script", "base", "noscript",
              "template"}  # fmt: skip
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
        self._in_body = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "body" or tag not in _HEAD_TAGS:
            self._in_body = True
        if tag == "meta":
            values = {k: v or "" for k, v in attrs}
            name = values.get("name", "").strip().casefold()
            if name.startswith("gw-"):
                if self._in_body:
                    raise IngestError(f"Meta-Angabe {name!r} ausserhalb von <head>")
                if name[3:] in self.meta:
                    raise IngestError(f"Meta-Angabe {name!r} doppelt")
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
    document_rule: AccessPolicy | None,
    relative: str,
    manifest: AclManifest | None,
    default_policy: AccessPolicy | None,
) -> AccessPolicy:
    base = manifest.policy_for(relative) if manifest is not None else None
    origin = "Regel aus acl.json"
    if base is None:
        base, origin = default_policy, "Standardregel"
    if document_rule is None:
        if base is None:
            raise IngestError(
                f"Keine Zugriffsregel für {relative!r}: weder im Dokument noch in acl.json; "
                "ohne Regel wird nicht indexiert"
            )
        return base
    if base is not None and not document_rule.narrows(base):
        raise IngestError(
            f"Die Zugriffsregel im Dokument {relative!r} lockert die {origin} "
            f"({document_rule.to_dict()} gegenüber {base.to_dict()}); erlaubt sind nur "
            "Verschärfungen"
        )
    return document_rule


def load_file(
    path: str | Path,
    *,
    root: str | Path | None = None,
    doc_id: str | None = None,
    manifest: AclManifest | None = None,
    default_policy: AccessPolicy | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> Document:
    """Lädt eine einzelne Datei.

    ``doc_id`` ist der relative Pfad (aus ``root`` berechnet oder direkt angegeben).
    Mit ``manifest`` ist einer der beiden Pflicht, weil die Pfadmuster sonst gegen den
    blossen Dateinamen geprüft würden; ohne Manifest gilt der Dateiname.
    """
    path = Path(path)
    if doc_id is None and root is not None:
        try:
            doc_id = path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError as exc:
            raise IngestError(f"{path} liegt nicht unter {root}") from exc
    if doc_id is None and manifest is not None:
        raise ConfigurationError(
            "Mit acl.json braucht load_file den relativen Pfad: root= oder doc_id= angeben"
        )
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
        try:
            text, title, meta = html_to_markdown(_read_text(path, max_bytes))
        except IngestError as exc:
            raise IngestError(f"{relative}: {exc}") from exc
        reject_stray_acl_lines(text, relative)
        explicit = policy_from_fields(meta)
        title = title or _first_heading(text)
    else:
        try:
            fields, text, _ = split_front_matter(_read_text(path, max_bytes))
        except IngestError as exc:
            raise IngestError(f"{relative}: {exc}") from exc
        reject_stray_acl_lines(text, relative)
        explicit = policy_from_fields(fields)
        title = next((_as_text(fields[k]) for k in _TITLE_KEYS if k in fields), "")
        metadata = {
            k: _as_text(v) for k, v in fields.items() if k not in _ACL_KEYS and k not in _TITLE_KEYS
        }
        if suffix == ".txt":
            media_type = "text/plain"
            title = title or next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        else:
            title = title or _first_heading(text)

    policy = _resolve_policy(explicit, relative, manifest, default_policy)
    if suffix == ".pdf":
        # PDF hat keinen Kopf; nennt der Text eine höhere Stufe als die Regel, abbrechen.
        stricter = [c for c in _declared_classifications(text) if c > policy.classification]
        if stricter:
            raise IngestError(
                f"{relative}: Text nennt Klassifizierung {stricter[0].label!r}, Regel ist "
                f"{policy.classification.label!r}; acl.json anpassen"
            )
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

    Symbolische Links (Dateien und Verzeichnisse) werden nicht verfolgt, damit keine
    Dateien ausserhalb von ``root`` indexiert werden.
    """
    base = root.resolve()
    files: list[Path] = []
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(directory)
        for name in sorted(dirnames):
            if (current / name).is_symlink():
                logger.warning("Symbolischer Link übersprungen: %s", current / name)
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and not (current / d).is_symlink()
        )
        for name in sorted(filenames):
            path = current / name
            if name.startswith(".") or name == MANIFEST_NAME:
                continue
            if path.is_symlink():
                logger.warning("Symbolischer Link übersprungen: %s", path)
                continue
            if path.suffix.casefold() in suffixes and path.resolve().is_relative_to(base):
                files.append(path)
    return sorted(files)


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
        title = next((_as_text(fields[k]) for k in _TITLE_KEYS if k in fields), "")
        title = title or _first_heading(body)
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
