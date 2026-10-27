"""Beispiel: minimale HTTP-API mit FastAPI (Extra ``api``). Kein gehärteter Server.

Zeigt das Muster, nicht einen Produktivbetrieb:

* Der Principal kommt ausschliesslich aus dem ``Authorization``-Header und wird
  von einem austauschbaren :class:`~gradweight_rag.auth.PrincipalVerifier`
  ermittelt. Der Anfragekörper enthält nur die Frage; zusätzliche Felder wie
  ``groups`` oder ``clearance`` werden mit HTTP 422 abgewiesen.
* Die Enthaltung ist für «gibt es nicht» und «nicht freigegeben» identisch.

Es fehlen bewusst: TLS, Rate-Limiting, ein Verifier gegen einen echten Identity
Provider (Signatur, Ablauf, Aussteller und Zielgruppe prüfen), Betriebslogging.

Start mit Demo-Tokens (nur lokal)::

    export GW_RAG_DEMO_TOKENS='{"<zufälliges Token, mind. 16 Zeichen>":
        {"user_id": "a.keller", "groups": ["mitarbeitende"], "clearance": "intern"}}'
    uvicorn examples.http_api:app --host 127.0.0.1 --port 8000
"""

# Kein «from __future__ import annotations»: FastAPI muss die Annotationen zur
# Laufzeit auswerten. Mit verzögerten Annotationen erkennt FastAPI die lokal
# definierte Abhängigkeit nicht und macht «principal» zum Query-Parameter.
import os
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from gradweight_rag import (
    AuthenticationError,
    Chunker,
    ExtractiveGenerator,
    HashingEmbedder,
    HybridRetriever,
    InMemoryIndex,
    Principal,
    PrincipalVerifier,
    RagPipeline,
    StaticTokenVerifier,
    __version__,
    load_directory,
)
from gradweight_rag.evaluation import data_dir


class AskRequest(BaseModel):
    """Nur die Frage; Angaben zum Principal sind hier nicht erlaubt."""

    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)


class CitationOut(BaseModel):
    number: int
    location: str


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    label: str
    citations: list[CitationOut]


def create_app(pipeline: RagPipeline, verifier: PrincipalVerifier) -> FastAPI:
    app = FastAPI(title="gradweight-rag Beispiel-API", version=__version__)

    def current_principal(
        authorization: Annotated[str | None, Header()] = None,
    ) -> Principal:
        try:
            return verifier.verify(authorization)
        except AuthenticationError:
            raise HTTPException(
                status_code=401,
                detail="Nicht angemeldet",
                headers={"WWW-Authenticate": "Bearer"},
            ) from None

    @app.post("/ask")
    def ask(
        request: AskRequest, principal: Annotated[Principal, Depends(current_principal)]
    ) -> AskResponse:
        answer = pipeline.answer(request.question, principal=principal)
        return AskResponse(
            answer=answer.text,
            abstained=answer.abstained,
            label="" if answer.abstained else answer.label,
            citations=[CitationOut(number=c.number, location=c.location) for c in answer.citations],
        )

    return app


def demo_pipeline() -> RagPipeline:
    """Pipeline über das fiktive Demo-Korpus mit extraktivem Generator."""
    embedder = HashingEmbedder()
    documents = load_directory(data_dir() / "korpus")
    index = InMemoryIndex.build(Chunker().split_all(documents), embedder)
    return RagPipeline(HybridRetriever(index, embedder), ExtractiveGenerator())


def _app_from_environment() -> FastAPI | None:
    tokens = os.environ.get("GW_RAG_DEMO_TOKENS")
    if not tokens:
        return None
    return create_app(demo_pipeline(), StaticTokenVerifier.from_json(tokens))


app = _app_from_environment()
