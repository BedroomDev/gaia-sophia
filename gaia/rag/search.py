"""Semantic search over the ingested knowledge base."""

from __future__ import annotations

import asyncio
import logging
import re

from gaia.rag.embedder import Embedder
from gaia.rag.store import ChromaStore, Hit, Where
from gaia.rag.translate import QueryTranslator

logger = logging.getLogger(__name__)

_MARKDOWN_NOISE = re.compile(r"^\s{0,3}#{1,6}\s+|[*_`>]|^\s*[-–]\s+", re.MULTILINE)
_WHITESPACE = re.compile(r"\s+")
_EDGE_PUNCTUATION = re.compile(r"^[^\w]+|[^\w]+$")

#: How much of a chunk identifies it when its metadata carries no index.
_KEY_CHARS = 80


class KnowledgeSearch:
    """Embed a query and retrieve the closest knowledge chunks.

    With a ``translator`` the query is also searched for in
    ``knowledge_language``: the two hit lists are merged, so a German question
    still finds an English transcript even where the multilingual embedder
    alone would not have reached it.
    """

    def __init__(
        self,
        store: ChromaStore,
        embedder: Embedder,
        translator: QueryTranslator | None = None,
        knowledge_language: str = "en",
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.translator = translator
        self.knowledge_language = knowledge_language
        self._background: set[asyncio.Task[object]] = set()

    async def search(
        self,
        query: str,
        k: int = 5,
        where: Where = None,
        translation_budget_s: float | None = None,
    ) -> list[Hit]:
        """Return up to ``k`` chunks most similar to ``query``.

        ``translation_budget_s`` caps how long the translation may be waited
        for: ``0`` means cache only (never the network), ``None`` the full wait.
        """
        if not query or not query.strip():
            return []
        if self.translator is None:
            return await self._search_one(query, k, where)
        if translation_budget_s is not None:
            return await self._search_budgeted(query, k, where, translation_budget_s)
        plain = asyncio.create_task(self._search_one(query, k, where))
        translated = await self._translate(query)
        if not translated or _normalise(translated) == _normalise(query):
            return await plain
        hits, translated_hits = await asyncio.gather(
            plain, self._search_quietly(translated, k, where)
        )
        return _merge(hits, translated_hits, k=k)

    async def warm(self) -> None:
        """Load the embedding model and touch the store; never raises."""
        try:
            vectors = await self.embedder.embed(["warm"])
            if vectors:
                self.store.query(vectors[0], k=1)
        except Exception:
            logger.debug("Knowledge warm-up failed", exc_info=True)

    def random(self, where: Where = None) -> Hit | None:
        """Return a random chunk, or ``None`` when the store is empty."""
        return self.store.random_chunk(where=where)

    # -- internals ---------------------------------------------------------

    async def _search_budgeted(
        self, query: str, k: int, where: Where, budget_s: float
    ) -> list[Hit]:
        """Plain search at once; the translation only as far as the budget allows."""
        plain = asyncio.create_task(self._search_one(query, k, where))
        translated: str | None = None
        lookup = getattr(self.translator, "cached", None)
        if callable(lookup):
            try:
                translated = lookup(query, self.knowledge_language)
            except Exception:
                logger.info("translation cache lookup failed", exc_info=True)
        if translated is None and budget_s > 0:
            task = asyncio.create_task(self._translate(query))
            try:
                translated = await asyncio.wait_for(asyncio.shield(task), budget_s)
            except TimeoutError:
                # Let it finish in the background so the cache gets filled.
                self._background.add(task)
                task.add_done_callback(self._reap)
                return await plain
        if not translated or _normalise(translated) == _normalise(query):
            return await plain
        hits, translated_hits = await asyncio.gather(
            plain, self._search_quietly(translated, k, where)
        )
        return _merge(hits, translated_hits, k=k)

    def _reap(self, task: asyncio.Task[object]) -> None:
        self._background.discard(task)
        if not task.cancelled():
            task.exception()  # swallow: a failed translation costs nothing

    async def _search_one(self, query: str, k: int, where: Where) -> list[Hit]:
        vectors = await self.embedder.embed([query])
        if not vectors:
            return []
        return self.store.query(vectors[0], k=k, where=where)

    async def _search_quietly(self, query: str, k: int, where: Where) -> list[Hit]:
        """Search for a translated query; a failure here costs nothing."""
        try:
            return await self._search_one(query, k, where)
        except Exception:
            logger.info("search for the translated query failed", exc_info=True)
            return []

    async def _translate(self, query: str) -> str | None:
        """Ask the translator for ``query`` in the knowledge language."""
        if self.translator is None:  # pragma: no cover - guarded by the caller
            return None
        try:
            return await self.translator.translate(query, self.knowledge_language)
        except Exception:
            logger.info("query translation raised — searching as asked", exc_info=True)
            return None


def _normalise(query: str) -> str:
    """Lowercase, collapse whitespace and drop punctuation at either end."""
    return _EDGE_PUNCTUATION.sub("", _WHITESPACE.sub(" ", query).strip().lower())


def _merge(hits: list[Hit], other: list[Hit], k: int) -> list[Hit]:
    """Combine two hit lists, keeping the best score per chunk."""
    best: dict[tuple[str, object], Hit] = {}
    for hit in [*hits, *other]:
        key = (hit.source, hit.meta.get("index") or hit.text[:_KEY_CHARS])
        current = best.get(key)
        if current is None or hit.score > current.score:
            best[key] = hit
    return sorted(best.values(), key=lambda hit: hit.score, reverse=True)[:k]


def format_for_speech(hits: list[Hit], max_chars: int = 800) -> str:
    """Render ``hits`` as one plain-text passage suitable for text-to-speech.

    Markdown decoration is stripped and the result is capped at ``max_chars``
    characters in total, cutting at a sentence or word boundary.
    """
    parts: list[str] = []
    used = 0
    for hit in hits:
        body = _plain(hit.text)
        if not body:
            continue
        prefix = f"{hit.title}: " if hit.title else ""
        budget = max_chars - used - (2 if parts else 0)
        if budget <= len(prefix) + 20:
            break
        piece = prefix + _truncate(body, budget - len(prefix))
        used += len(piece) + (2 if parts else 0)
        parts.append(piece)
    return "\n\n".join(parts)


def _plain(text: str) -> str:
    return _WHITESPACE.sub(" ", _MARKDOWN_NOISE.sub("", text)).strip()


def _truncate(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for boundary in (". ", "! ", "? "):
        index = cut.rfind(boundary)
        if index > limit // 2:
            return cut[: index + 1]
    index = cut.rfind(" ")
    return (cut[:index] if index > limit // 2 else cut).rstrip() + "…"
