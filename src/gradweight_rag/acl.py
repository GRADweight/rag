"""Zugriffsmodell: Klassifizierung, Zugriffsregel pro Dokument und Principal.

Ein Principal darf einen Abschnitt genau dann lesen, wenn **beide** Bedingungen
erfüllt sind:

1. Die Freigabestufe (``clearance``) des Principals ist mindestens so hoch wie die
   Klassifizierung des Dokuments (zwingende Komponente).
2. Der Principal ist namentlich in ``users`` aufgeführt oder gehört zu mindestens
   einer Gruppe in ``groups`` (diskretionäre Komponente). Die Pseudogruppe
   :data:`EVERYONE` steht für alle authentifizierten Principals.

Eine Regel ohne Gruppen und ohne Benutzer gibt niemandem Zugriff (Standard:
verweigern). Gruppen- und Benutzerkennungen werden exakt verglichen; Gross- und
Kleinschreibung zählen.
"""

from __future__ import annotations

import enum
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .errors import ConfigurationError

EVERYONE = "*"
"""Pseudogruppe für «alle authentifizierten Principals»."""

_MAX_NAME_LENGTH = 256


class Classification(enum.IntEnum):
    """Geordnete Klassifizierungsstufen (höher bedeutet schutzbedürftiger)."""

    PUBLIC = 0
    INTERNAL = 1
    CONFIDENTIAL = 2
    STRICTLY_CONFIDENTIAL = 3

    @property
    def label(self) -> str:
        """Deutsche Bezeichnung der Stufe."""
        return _LABELS[self]

    @classmethod
    def parse(cls, value: str | int | Classification) -> Classification:
        """Liest eine Stufe aus Zahl, deutschem oder englischem Namen.

        Unbekannte Werte führen zu :class:`~gradweight_rag.errors.ConfigurationError`
        statt zu einer stillschweigenden Standardstufe.

        >>> Classification.parse("streng vertraulich")
        <Classification.STRICTLY_CONFIDENTIAL: 3>
        >>> Classification.parse("Oeffentlich").label
        'öffentlich'
        """
        if isinstance(value, Classification):
            return value
        if isinstance(value, bool):
            raise ConfigurationError(f"Ungültige Klassifizierung: {value!r}")
        if isinstance(value, int):
            try:
                return cls(value)
            except ValueError:
                raise ConfigurationError(f"Ungültige Klassifizierung: {value!r}") from None
        key = _normalize_label(value)
        try:
            return _ALIASES[key]
        except KeyError:
            raise ConfigurationError(f"Unbekannte Klassifizierung: {value!r}") from None


_LABELS = {
    Classification.PUBLIC: "öffentlich",
    Classification.INTERNAL: "intern",
    Classification.CONFIDENTIAL: "vertraulich",
    Classification.STRICTLY_CONFIDENTIAL: "streng vertraulich",
}


def _normalize_label(value: str) -> str:
    folded = value.strip().casefold()
    folded = folded.replace("ö", "oe").replace("_", " ").replace("-", " ")
    return " ".join(folded.split())


_ALIASES: dict[str, Classification] = {
    "oeffentlich": Classification.PUBLIC,
    "public": Classification.PUBLIC,
    "intern": Classification.INTERNAL,
    "internal": Classification.INTERNAL,
    "vertraulich": Classification.CONFIDENTIAL,
    "confidential": Classification.CONFIDENTIAL,
    "streng vertraulich": Classification.STRICTLY_CONFIDENTIAL,
    "strictly confidential": Classification.STRICTLY_CONFIDENTIAL,
}


def _validate_name(name: str, kind: str, *, allow_everyone: bool) -> str:
    if not isinstance(name, str):
        raise ConfigurationError(f"{kind} muss ein String sein, nicht {type(name).__name__}")
    if name != name.strip() or not name:
        raise ConfigurationError(f"{kind} darf nicht leer sein oder mit Leerraum beginnen/enden")
    if len(name) > _MAX_NAME_LENGTH:
        raise ConfigurationError(f"{kind} ist länger als {_MAX_NAME_LENGTH} Zeichen")
    if any(unicodedata.category(ch).startswith("C") for ch in name):
        raise ConfigurationError(f"{kind} enthält Steuerzeichen: {name!r}")
    if name == EVERYONE and not allow_everyone:
        raise ConfigurationError(f"{kind} darf nicht die Pseudogruppe {EVERYONE!r} sein")
    if EVERYONE in name and name != EVERYONE:
        raise ConfigurationError(f"{kind} darf {EVERYONE!r} nicht enthalten: {name!r}")
    return name


def _names(values: Iterable[str], kind: str, *, allow_everyone: bool) -> frozenset[str]:
    if isinstance(values, str):
        raise ConfigurationError(f"{kind}: erwartet eine Sammlung, nicht einen einzelnen String")
    return frozenset(_validate_name(v, kind, allow_everyone=allow_everyone) for v in values)


@dataclass(frozen=True, slots=True)
class AccessPolicy:
    """Zugriffsregel eines Dokuments (wird auf jeden Abschnitt übertragen)."""

    classification: Classification
    groups: frozenset[str] = frozenset()
    users: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "classification", Classification.parse(self.classification))
        object.__setattr__(self, "groups", _names(self.groups, "Gruppe", allow_everyone=True))
        object.__setattr__(self, "users", _names(self.users, "Benutzer", allow_everyone=False))

    @classmethod
    def create(
        cls,
        classification: str | int | Classification,
        *,
        groups: Iterable[str] = (),
        users: Iterable[str] = (),
    ) -> AccessPolicy:
        """Bequemer Konstruktor, der beliebige Sammlungen annimmt."""
        return cls(
            Classification.parse(classification),
            groups=_names(groups, "Gruppe", allow_everyone=True),
            users=_names(users, "Benutzer", allow_everyone=False),
        )

    @classmethod
    def public(cls) -> AccessPolicy:
        """Öffentlich und für alle authentifizierten Principals lesbar."""
        return cls(Classification.PUBLIC, groups=frozenset({EVERYONE}))

    @property
    def grants_anyone(self) -> bool:
        """``False``, wenn die Regel niemandem Zugriff gibt."""
        return bool(self.groups or self.users)

    def narrows(self, other: AccessPolicy) -> bool:
        """``True``, wenn diese Regel höchstens so viel freigibt wie ``other``.

        Dann gilt für jeden Principal: Wer nach dieser Regel lesen darf, darf es auch
        nach ``other``. Gruppenmitgliedschaften sind beim Indexieren unbekannt; eine
        namentliche Freigabe zählt daher nur als Verschärfung, wenn ``other`` dieselbe
        Person oder alle (``*``) freigibt.

        >>> folder = AccessPolicy.create("vertraulich", groups=["hr", "gl"])
        >>> AccessPolicy.create("streng vertraulich", groups=["gl"]).narrows(folder)
        True
        >>> AccessPolicy.create("intern", groups=["hr"]).narrows(folder)
        False
        """
        if self.classification < other.classification:
            return False
        if EVERYONE in other.groups:
            return True
        return self.groups <= other.groups and self.users <= other.users

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification.label,
            "groups": sorted(self.groups),
            "users": sorted(self.users),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> AccessPolicy:
        """Liest eine Regel; unbekannte Schlüssel sind ein Fehler."""
        allowed = {"classification", "groups", "users"}
        unknown = set(data) - allowed
        if unknown:
            raise ConfigurationError(f"Unbekannte Felder in Zugriffsregel: {sorted(unknown)}")
        if "classification" not in data:
            raise ConfigurationError("Zugriffsregel ohne 'classification'")
        classification = data["classification"]
        if not isinstance(classification, (str, int)):
            raise ConfigurationError(f"Ungültige Klassifizierung: {classification!r}")
        return cls.create(
            classification,
            groups=_string_list(data.get("groups", []), "groups"),
            users=_string_list(data.get("users", []), "users"),
        )


def _string_list(value: object, field: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigurationError(f"'{field}' muss eine Liste von Strings sein")
    return list(value)


@dataclass(frozen=True, slots=True)
class Principal:
    """Die anfragende Person oder der anfragende Dienst.

    Der Principal muss aus dem authentifizierten Kontext der Anwendung stammen
    (zum Beispiel aus einem geprüften Token), nie aus frei wählbaren
    Anfrageparametern. Die Pseudogruppe :data:`EVERYONE` darf nicht als Gruppe
    gesetzt werden; sie gilt implizit für jeden Principal.
    """

    user_id: str
    groups: frozenset[str] = frozenset()
    clearance: Classification = Classification.PUBLIC

    def __post_init__(self) -> None:
        _validate_name(self.user_id, "Benutzer", allow_everyone=False)
        object.__setattr__(self, "groups", _names(self.groups, "Gruppe", allow_everyone=False))
        object.__setattr__(self, "clearance", Classification.parse(self.clearance))

    @classmethod
    def create(
        cls,
        user_id: str,
        *,
        groups: Iterable[str] = (),
        clearance: str | int | Classification = Classification.PUBLIC,
    ) -> Principal:
        """Bequemer Konstruktor, der beliebige Sammlungen annimmt."""
        return cls(
            user_id,
            groups=_names(groups, "Gruppe", allow_everyone=False),
            clearance=Classification.parse(clearance),
        )

    @property
    def effective_groups(self) -> frozenset[str]:
        """Eigene Gruppen plus :data:`EVERYONE`."""
        return self.groups | {EVERYONE}


def is_authorized(principal: Principal, policy: AccessPolicy) -> bool:
    """Prüft, ob ``principal`` Inhalte mit der Regel ``policy`` lesen darf.

    >>> hr = Principal.create("b.meier", groups=["hr"], clearance="vertraulich")
    >>> lohn = AccessPolicy.create("vertraulich", groups=["hr"])
    >>> is_authorized(hr, lohn)
    True
    >>> is_authorized(Principal.create("gast"), lohn)
    False
    """
    if principal.clearance < policy.classification:
        return False
    if principal.user_id in policy.users:
        return True
    return not policy.groups.isdisjoint(principal.effective_groups)
