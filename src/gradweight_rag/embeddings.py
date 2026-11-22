"""Embeddings: deterministische Offline-Einbettung und OpenAI-kompatibler Adapter.

:class:`HashingEmbedder` braucht weder Modell noch Netzwerk. Er bildet
Zeichen-n-Gramme (Standard 3 bis 5) der normalisierten Wörter und einen
Merkmalswert pro Wortstamm, hasht sie mit BLAKE2b in einen Vektor fester Länge
(mit Vorzeichen-Trick gegen Kollisionsverzerrung) und gewichtet sublinear
(``1 + log tf``). Es gibt **kein IDF**: Ein Vektor hängt nur vom eigenen Text
ab, nicht vom übrigen Korpus. Das ist Absicht (siehe
``docs/zugriffskontrolle.md``, Statistik-Isolation) und macht die Einbettung
reproduzierbar. Semantik im Sinne eines Sprachmodells bildet sie nicht ab;
Synonyme wie «Urlaub» und «Ferien» findet sie nicht.

:class:`OpenAICompatibleEmbedder` spricht ``POST {base_url}/embeddings`` im
OpenAI-Format an (OpenAI, Ollama unter ``http://localhost:11434/v1``, vLLM,
LiteLLM).
"""

from __future__ import annotations

import functools
import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Protocol

from .errors import ConfigurationError, EmbeddingError, TransportError
from .text import STOPWORDS, cistem, tokenize
from .transport import (
    Transport,
    UrllibTransport,
    post_json_with_retries,
    secret_from_env,
    validate_base_url,
)


class Embedder(Protocol):
    """Schnittstelle aller Embedder."""

    @property
    def model_id(self) -> str:
        """Kennung des Vektorraums; Index und Anfrage müssen übereinstimmen."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def config(self) -> dict[str, object]:
        """Parameter zum Wiederherstellen (ohne Geheimnisse)."""
        ...


def l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(math.fsum(x * x for x in vector))
    if norm == 0.0:
        return [0.0] * len(vector)
    return [x / norm for x in vector]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Skalarprodukt (bei normalisierten Vektoren gleich der Kosinus-Ähnlichkeit)."""
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


@functools.lru_cache(maxsize=200_000)
def _bucket(feature: str, dimension: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    return value % dimension, (1.0 if value >> 63 == 0 else -1.0)


class HashingEmbedder:
    """Deterministische Zeichen-n-Gramm-Einbettung ohne Modell (für Tests und Demos)."""

    def __init__(self, dimension: int = 1024, ngram_range: tuple[int, int] = (3, 5)) -> None:
        low, high = ngram_range
        if dimension < 16 or not 1 <= low <= high <= 8:
            raise ConfigurationError("Ungültige Parameter für HashingEmbedder")
        self.dimension = dimension
        self.ngram_range = (low, high)

    @property
    def model_id(self) -> str:
        low, high = self.ngram_range
        return f"hashing-chargram-v1:d={self.dimension}:n={low}-{high}"

    def config(self) -> dict[str, object]:
        return {
            "type": "hashing",
            "dimension": self.dimension,
            "ngram_range": list(self.ngram_range),
        }

    def features(self, text: str) -> Counter[str]:
        low, high = self.ngram_range
        counts: Counter[str] = Counter()
        for token in tokenize(text):
            if token in STOPWORDS:
                continue
            padded = f"<{token}>"
            for n in range(low, high + 1):
                for i in range(len(padded) - n + 1):
                    counts[padded[i : i + n]] += 1
            stem = token if token[0].isdigit() else cistem(token)
            counts[f"w:{stem}"] += 1
        return counts

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for feature, count in sorted(self.features(text).items()):
            index, sign = _bucket(feature, self.dimension)
            vector[index] += sign * (1.0 + math.log(count))
        return l2_normalize(vector)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class OpenAICompatibleEmbedder:
    """Adapter für ``/embeddings`` im OpenAI-Format.

    ``api_key`` wird nie protokolliert und nicht in :meth:`config` gespeichert.
    Statt des Schlüssels kann ``api_key_env`` den Namen einer Umgebungsvariablen
    angeben. ``query_prefix``/``document_prefix`` sind für Modelle gedacht, die
    Präfixe erwarten (z. B. ``"search_query: "`` bei nomic-embed-text).
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        api_key_env: str | None = None,
        transport: Transport | None = None,
        timeout: float = 30.0,
        max_retries: int = 2,
        batch_size: int = 64,
        query_prefix: str = "",
        document_prefix: str = "",
    ) -> None:
        if not model:
            raise ConfigurationError("model darf nicht leer sein")
        if batch_size < 1 or timeout <= 0:
            raise ConfigurationError("batch_size >= 1 und timeout > 0 erforderlich")
        self.base_url = validate_base_url(base_url)
        self.model = model
        self.api_key_env = api_key_env
        self._api_key = api_key if api_key is not None else secret_from_env(api_key_env)
        self.transport = transport or UrllibTransport()
        self.timeout = timeout
        self.max_retries = max_retries
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self._dimension: int | None = None

    def __repr__(self) -> str:
        return f"OpenAICompatibleEmbedder(base_url={self.base_url!r}, model={self.model!r})"

    @property
    def model_id(self) -> str:
        prefixes = hashlib.sha256(
            f"{self.query_prefix}\x1f{self.document_prefix}".encode()
        ).hexdigest()[:8]
        return f"openai-compatible:{self.model}:p={prefixes}"

    def config(self) -> dict[str, object]:
        return {
            "type": "openai",
            "base_url": self.base_url,
            "model": self.model,
            "api_key_env": self.api_key_env,
            "query_prefix": self.query_prefix,
            "document_prefix": self.document_prefix,
        }

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [self.document_prefix + t for t in texts[i : i + self.batch_size]]
            out.extend(self._request(batch))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._request([self.query_prefix + text])[0]

    def _request(self, batch: list[str]) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        try:
            response = post_json_with_retries(
                self.transport,
                f"{self.base_url}/embeddings",
                {"model": self.model, "input": batch, "encoding_format": "float"},
                headers=headers,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
        except TransportError as exc:
            raise EmbeddingError(f"Embedding-Dienst nicht verfügbar: {exc}") from exc
        vectors = parse_embedding_response(response, expected=len(batch))
        dimension = len(vectors[0])
        if self._dimension is None:
            self._dimension = dimension
        elif dimension != self._dimension:
            raise EmbeddingError(f"Dimension wechselt von {self._dimension} auf {dimension}")
        return [l2_normalize(v) for v in vectors]


def parse_embedding_response(response: object, *, expected: int) -> list[list[float]]:
    """Validiert eine OpenAI-``/embeddings``-Antwort strikt und sortiert nach ``index``."""
    if not isinstance(response, Mapping) or not isinstance(response.get("data"), list):
        raise EmbeddingError("Antwort ohne 'data'-Liste")
    items = response["data"]
    if len(items) != expected:
        raise EmbeddingError(f"{len(items)} Vektoren erhalten, {expected} erwartet")
    by_index: dict[int, list[float]] = {}
    for item in items:
        if not isinstance(item, Mapping):
            raise EmbeddingError("Eintrag in 'data' ist kein Objekt")
        index, vector = item.get("index"), item.get("embedding")
        if not isinstance(index, int) or isinstance(index, bool) or not isinstance(vector, list):
            raise EmbeddingError("Eintrag ohne gültiges 'index'/'embedding'")
        if not vector or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
            for x in vector
        ):
            raise EmbeddingError("Vektor leer oder mit ungültigen Werten")
        by_index[index] = [float(x) for x in vector]
    if set(by_index) != set(range(expected)):
        raise EmbeddingError("Indizes der Vektoren sind unvollständig oder doppelt")
    vectors = [by_index[i] for i in range(expected)]
    if len({len(v) for v in vectors}) != 1:
        raise EmbeddingError("Vektoren haben unterschiedliche Dimensionen")
    return vectors


def embedder_from_config(config: Mapping[str, object]) -> Embedder:
    """Stellt einen Embedder aus :meth:`Embedder.config` wieder her."""
    kind = config.get("type")
    if kind == "hashing":
        dimension = config.get("dimension")
        ngram = config.get("ngram_range")
        if not isinstance(dimension, int) or not isinstance(ngram, list) or len(ngram) != 2:
            raise ConfigurationError("Ungültige Hashing-Konfiguration")
        return HashingEmbedder(dimension, (int(ngram[0]), int(ngram[1])))
    if kind == "openai":
        base_url, model = config.get("base_url"), config.get("model")
        if not isinstance(base_url, str) or not isinstance(model, str):
            raise ConfigurationError("Ungültige OpenAI-Embedding-Konfiguration")
        env = config.get("api_key_env")
        return OpenAICompatibleEmbedder(
            base_url=base_url,
            model=model,
            api_key_env=env if isinstance(env, str) else None,
            query_prefix=str(config.get("query_prefix", "")),
            document_prefix=str(config.get("document_prefix", "")),
        )
    raise ConfigurationError(f"Unbekannter Embedder-Typ: {kind!r}")
