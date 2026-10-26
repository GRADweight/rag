"""Textanalyse für deutschsprachige Suche und Zahlenprüfung.

Die Analyse ist bewusst einfach und nachvollziehbar:

* **Normalisierung** (:func:`fold`): Unicode-NFKC, ``casefold`` (``ß`` → ``ss``),
  Entfernen diakritischer Zeichen (``ä`` → ``a``, ``é`` → ``e``) und die
  Umschreibungsregel des Snowball-Algorithmus «German2», wie sie auch Lucenes
  ``GermanNormalizationFilter`` verwendet: ``ae`` → ``a``, ``oe`` → ``o`` und
  ``ue`` → ``u``, ausser nach einem Vokal oder ``q``. Damit finden «Grösse»
  und «Groesse» denselben Begriff.
* **Tokenisierung** (:func:`tokenize`): Wörter und Zahlen; Schweizer
  Tausendertrennzeichen (``62'000``) werden entfernt. Bindestrich-Komposita
  liefern die Teile und die zusammengeschriebene Form
  (``Home-Office`` → ``home``, ``office``, ``homeoffice``).
* **Stoppwörter**: eine kurze, feste Liste deutscher Funktionswörter.
* **Stemming** (:func:`cistem`): CISTEM nach Weissweiler und Fraser (GSCL 2017)
  im Modus ohne Gross-/Kleinschreibung.

Komposita ohne Bindestrich («Ferientage») werden **nicht** zerlegt. Diese Lücke
schliesst teilweise die Zeichen-n-Gramm-Einbettung
(:class:`~gradweight_rag.embeddings.HashingEmbedder`) in der hybriden Suche.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

ANALYZER_VERSION = "de-cistem-v1"

_AE_OE = re.compile(r"[ao]e")
_UE = re.compile(r"(?<![aeiouyq])ue")
_THOUSANDS = re.compile(r"(?<=[0-9])['’  ](?=[0-9]{3}(?![0-9]))")
_WORD = r"(?:[a-z0-9]*[a-z][a-z0-9]*|[0-9]+(?:[.,][0-9]+)*)"
_TOKEN = re.compile(rf"{_WORD}(?:-{_WORD})*")


def fold(text: str) -> str:
    """Normalisiert Text für den Vergleich (siehe Moduldokumentation).

    >>> fold("Grösse") == fold("Groesse") == fold("GRÖSSE")
    True
    >>> fold("Strasse") == fold("Straße")
    True
    >>> fold("Quelle"), fold("Feuer")
    ('quelle', 'feuer')
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    folded = unicodedata.normalize("NFKD", folded)
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    folded = _AE_OE.sub(lambda m: m.group(0)[0], folded)
    return _UE.sub("u", folded)


def tokenize(text: str) -> list[str]:
    """Zerlegt Text in normalisierte Tokens (ohne Stoppwort-Filter, ohne Stemming).

    >>> tokenize("IT-Sicherheit: CHF 62'000, 0,70 pro km")
    ['it', 'sicherheit', 'itsicherheit', 'chf', '62000', '0.70', 'pro', 'km']
    """
    folded = _THOUSANDS.sub("", fold(text))
    tokens: list[str] = []
    for match in _TOKEN.finditer(folded):
        raw = match.group(0)
        if "-" in raw:
            parts = [_norm_number(p) for p in raw.split("-")]
            tokens.extend(parts)
            tokens.append("".join(parts))
        else:
            tokens.append(_norm_number(raw))
    return tokens


def _norm_number(token: str) -> str:
    return token.replace(",", ".") if token[:1].isdigit() else token


# --- CISTEM ------------------------------------------------------------------

_STRIP_GE = re.compile(r"^ge(.{4,})")
_REPL_XX = re.compile(r"(.)\1")
_STRIP_EMR = re.compile(r"e[mr]$")
_STRIP_ND = re.compile(r"nd$")
_STRIP_T = re.compile(r"t$")
_STRIP_ESN = re.compile(r"[esn]$")
_REPL_XX_BACK = re.compile(r"(.)\*")


def cistem(word: str) -> str:
    """CISTEM-Stemmer (Weissweiler & Fraser 2017), Modus ohne Gross-/Kleinschreibung.

    >>> cistem("Ferientage"), cistem("Mitarbeitende"), cistem("Mitarbeiter")
    ('ferientag', 'mitarbei', 'mitarbei')
    """
    if not word:
        return word
    w = word.lower().replace("ü", "u").replace("ö", "o").replace("ä", "a").replace("ß", "ss")
    w = _STRIP_GE.sub(r"\1", w)
    w = w.replace("sch", "$").replace("ei", "%").replace("ie", "&")
    w = _REPL_XX.sub(r"\1*", w)
    while len(w) > 3:
        if len(w) > 5:
            w, n = _STRIP_EMR.subn("", w)
            if n:
                continue
            w, n = _STRIP_ND.subn("", w)
            if n:
                continue
        w, n = _STRIP_T.subn("", w)
        if n:
            continue
        w, n = _STRIP_ESN.subn("", w)
        if n:
            continue
        break
    w = _REPL_XX_BACK.sub(r"\1\1", w)
    return w.replace("%", "ei").replace("&", "ie").replace("$", "sch")


# --- Stoppwörter -------------------------------------------------------------

_STOPWORDS_RAW = """
aber alle allem allen aller alles als also am an andere anderen anderer anderes auch auf aus
bei beim bin bis bist da damit dann das dass daß dein deine dem den denn der des dessen die
dies diese diesem diesen dieser dieses dir doch dort du durch ein eine einem einen einer eines
er es etwas euch euer eure für gegen gewesen hab habe haben hat hatte hatten hier hin ich ihm
ihn ihnen ihr ihre ihrem ihren ihrer im in indem ins ist ja jede jedem jeden jeder jedes jetzt
kein keine man manche mein meine meinem meinen meiner mich mir mit nach nicht nichts noch nun
nur ob oder ohne sehr sein seine sich sie sind so solche sondern sonst um und uns unser unsere
unter vom von vor wann war waren warum was weil weshalb weswegen wieso woher wohin welche
welchem welchen welcher welches wenn wer werde werden wie wieder wir wird wirst wo wurde wurden
zu zum zur zwar zwischen viel viele gibt darf dürfen kann können konnte muss müssen soll sollen
will wollen möchte the and or of to is are in on for what how when where which who
"""

STOPWORDS: frozenset[str] = frozenset(fold(w) for w in _STOPWORDS_RAW.split())
"""Feste Stoppwortliste (normalisiert). Einzelbuchstaben sind bewusst nicht enthalten."""


@dataclass(frozen=True, slots=True)
class Analyzer:
    """Konfigurierbare Analysekette für BM25 und Konfidenzschätzung."""

    stem: bool = True
    remove_stopwords: bool = True

    @property
    def version(self) -> str:
        return f"{ANALYZER_VERSION}:stem={int(self.stem)}:stop={int(self.remove_stopwords)}"

    def terms(self, text: str) -> list[str]:
        """Suchbegriffe eines Texts in Reihenfolge (mit Wiederholungen).

        >>> Analyzer().terms("Wie viele Ferientage habe ich?")
        ['ferientag']
        """
        out: list[str] = []
        for token in tokenize(text):
            if self.remove_stopwords and token in STOPWORDS:
                continue
            if self.stem and not token[0].isdigit():
                token = cistem(token)
            if token:
                out.append(token)
        return out


PARTIAL_MATCH_WEIGHT = 0.5
MIN_PARTIAL_LENGTH = 4


def term_match_weight(term: str, terms: frozenset[str]) -> float:
    """Wie gut ``term`` in ``terms`` vorkommt: 1 exakt, 0.5 als Kompositumteil, sonst 0.

    Ein Teiltreffer liegt vor, wenn ein Begriff mit mindestens
    :data:`MIN_PARTIAL_LENGTH` Zeichen Anfang oder Ende des anderen ist
    («ferientag» und «ferie», «kilometerentschadigung» und «kilometer»).

    >>> term_match_weight("ferientag", frozenset({"ferie", "tag"}))
    0.5
    """
    if term in terms:
        return 1.0
    if len(term) < MIN_PARTIAL_LENGTH or term[0].isdigit():
        return 0.0
    for other in terms:
        if len(other) < MIN_PARTIAL_LENGTH or other[0].isdigit():
            continue
        if (
            other.startswith(term)
            or other.endswith(term)
            or term.startswith(other)
            or term.endswith(other)
        ):
            return PARTIAL_MATCH_WEIGHT
    return 0.0


# --- Zahlen für die Belegprüfung -----------------------------------------------

_NUMBER = re.compile(
    r"(?<!\w)(?:[0-9]{1,3}(?:['’  ][0-9]{3})+(?:[.,][0-9]+)?|[0-9]+(?:[.,:][0-9]+)*)"
)
_CITATION = re.compile(r"\[\s*[0-9]+(?:\s*,\s*[0-9]+)*\s*\]")


def strip_citations(text: str) -> str:
    """Entfernt Quellenmarker wie ``[1]`` oder ``[1, 2]``."""
    return _CITATION.sub(" ", text)


def _canonical_number(raw: str) -> tuple[str, list[str]]:
    cleaned = re.sub(r"['’  ]", "", raw)
    groups = re.split(r"[.,:]", cleaned)
    first = groups[0].lstrip("0") or "0"
    canonical = ".".join([first, *groups[1:]])
    parts: list[str] = []
    if len(groups) > 2 or ":" in raw:
        parts = [g.lstrip("0") or "0" for g in groups]
    return canonical, parts


def extract_numbers(text: str) -> list[str]:
    """Zahlen in kanonischer Form (Reihenfolge des Auftretens).

    Tausendertrennzeichen werden entfernt, Dezimalkomma wird zum Punkt,
    ``:`` in Uhrzeiten ebenfalls. Quellenmarker zählen nicht als Zahlen.

    >>> extract_numbers("CHF 62'000 bis 0,70; um 08:00 Uhr [2]")
    ['62000', '0.70', '8.00']
    """
    return [_canonical_number(m.group(0))[0] for m in _NUMBER.finditer(strip_citations(text))]


def number_atoms(texts: Iterable[str]) -> frozenset[str]:
    """Alle Zahlen, die in ``texts`` belegt sind.

    Mehrteilige Angaben wie Daten (``1.9.2023``) und Uhrzeiten (``9:00``)
    belegen zusätzlich ihre Teile, damit «2023» aus «1.9.2023» belegt ist.
    """
    atoms: set[str] = set()
    for text in texts:
        for match in _NUMBER.finditer(text):
            canonical, parts = _canonical_number(match.group(0))
            atoms.add(canonical)
            atoms.update(parts)
    return frozenset(atoms)
