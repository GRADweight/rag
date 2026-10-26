"""gradweight_rag: berechtigungsbewusstes Retrieval-Augmented Generation.

Kurzüberblick::

    from gradweight_rag import (
        Chunker, ExtractiveGenerator, HashingEmbedder, HybridRetriever,
        InMemoryIndex, Principal, RagPipeline, load_directory,
    )

    documents = load_directory("handbuch/")          # Zugriffsregel pro Dokument Pflicht
    embedder = HashingEmbedder()
    index = InMemoryIndex.build(Chunker().split_all(documents), embedder)
    pipeline = RagPipeline(HybridRetriever(index, embedder), ExtractiveGenerator())
    principal = Principal.create("a.keller", groups=["mitarbeitende"], clearance="intern")
    answer = pipeline.answer("Wie viele Ferientage habe ich?", principal=principal)
"""

from __future__ import annotations

from .acl import EVERYONE, AccessPolicy, Classification, Principal, is_authorized
from .audit import AuditEvent, AuditSink, JsonlAuditSink, MemoryAuditSink
from .auth import PrincipalVerifier, StaticTokenVerifier
from .chunking import Chunker, ChunkingConfig
from .documents import Chunk, Document, PageSpan
from .embeddings import Embedder, HashingEmbedder, OpenAICompatibleEmbedder
from .errors import (
    AccessViolationError,
    AuditError,
    AuthenticationError,
    ConfigurationError,
    EmbeddingError,
    IndexFormatError,
    IngestError,
    LLMError,
    RagError,
    TransportError,
)
from .fusion import maximal_marginal_relevance, reciprocal_rank_fusion
from .generation import ExtractiveGenerator, Generation, Generator, LLMGenerator
from .grounding import GroundingReport, check_grounding
from .index import BM25Params, InMemoryIndex
from .llm import ChatMessage, ChatModel, OpenAICompatibleChat
from .loaders import AclManifest, load_directory, load_file
from .pipeline import (
    ABSTAIN_MESSAGE,
    AbstainReason,
    Answer,
    AnswerPolicy,
    Citation,
    RagPipeline,
)
from .prompting import PromptConfig, build_messages
from .retrieval import Hit, HybridRetriever, Reranker, RetrievalConfig, Retriever
from .text import Analyzer

__version__ = "2.0.0"

__all__ = [
    "ABSTAIN_MESSAGE",
    "EVERYONE",
    "AbstainReason",
    "AccessPolicy",
    "AccessViolationError",
    "AclManifest",
    "Analyzer",
    "Answer",
    "AnswerPolicy",
    "AuditError",
    "AuditEvent",
    "AuditSink",
    "AuthenticationError",
    "BM25Params",
    "ChatMessage",
    "ChatModel",
    "Chunk",
    "Chunker",
    "ChunkingConfig",
    "Citation",
    "Classification",
    "ConfigurationError",
    "Document",
    "Embedder",
    "EmbeddingError",
    "ExtractiveGenerator",
    "Generation",
    "Generator",
    "GroundingReport",
    "HashingEmbedder",
    "Hit",
    "HybridRetriever",
    "InMemoryIndex",
    "IndexFormatError",
    "IngestError",
    "JsonlAuditSink",
    "LLMError",
    "LLMGenerator",
    "MemoryAuditSink",
    "OpenAICompatibleChat",
    "OpenAICompatibleEmbedder",
    "PageSpan",
    "Principal",
    "PrincipalVerifier",
    "PromptConfig",
    "RagError",
    "RagPipeline",
    "Reranker",
    "RetrievalConfig",
    "Retriever",
    "StaticTokenVerifier",
    "TransportError",
    "__version__",
    "build_messages",
    "check_grounding",
    "is_authorized",
    "load_directory",
    "load_file",
    "maximal_marginal_relevance",
    "reciprocal_rank_fusion",
]
