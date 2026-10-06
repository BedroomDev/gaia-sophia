"""Retrieval-augmented knowledge base: chunking, embedding, storing, searching."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gaia.rag.chunker import Chunk, chunk_text, parse_front_matter
from gaia.rag.embedder import Embedder, HashEmbedder, LocalEmbedder, OpenAIEmbedder, build_embedder
from gaia.rag.search import KnowledgeSearch, SearchFilters, format_for_speech
from gaia.rag.store import CONVERSATIONS_COLLECTION, ChromaStore, Hit
from gaia.rag.translate import LLMQueryTranslator, QueryTranslator

if TYPE_CHECKING:  # pragma: no cover - typing only
    from gaia.config import Settings

__all__ = [
    "Chunk",
    "ChromaStore",
    "Embedder",
    "HashEmbedder",
    "Hit",
    "KnowledgeSearch",
    "LLMQueryTranslator",
    "LocalEmbedder",
    "OpenAIEmbedder",
    "QueryTranslator",
    "SearchFilters",
    "build_embedder",
    "build_from_settings",
    "chunk_text",
    "format_for_speech",
    "parse_front_matter",
]


def build_from_settings(settings: Settings) -> tuple[ChromaStore, Embedder, KnowledgeSearch]:
    """Build the store, embedder and search facade described by ``settings``."""
    store = ChromaStore(settings.chroma_dir)
    embedder = build_embedder(settings)
    translator: QueryTranslator | None = None
    if settings.query_translation and settings.openrouter_api_key:
        translator = LLMQueryTranslator(settings.openrouter_api_key, settings.translation_model)
    # Cosine thresholds mean nothing for the bag-of-words hash embedder.
    min_similarity = 0.0 if embedder.name.startswith("hash") else settings.search_min_similarity
    search = KnowledgeSearch(
        store,
        embedder,
        translator,
        settings.knowledge_language,
        hybrid=settings.search_hybrid,
        min_similarity=min_similarity,
        recency_weight=settings.search_recency_weight,
        recency_halflife_days=settings.search_recency_halflife_days,
        conversation_store=(
            store.sibling(CONVERSATIONS_COLLECTION) if settings.conversations_searchable else None
        ),
    )
    return store, embedder, search
