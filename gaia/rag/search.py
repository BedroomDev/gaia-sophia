"""Semantic (and optionally hybrid lexical) search over the knowledge base."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from datetime import UTC, date, datetime
from typing import Any

from gaia.rag.bm25 import LexicalIndex, tokenize
from gaia.rag.embedder import Embedder
from gaia.rag.store import ChromaStore, Hit, Where
from gaia.rag.translate import QueryTranslator

logger = logging.getLogger(__name__)

_MARKDOWN_NOISE = re.compile(r"^\s{0,3}#{1,6}\s+|[*_`>]|^\s*[-–]\s+", re.MULTILINE)
_WHITESPACE = re.compile(r"\s+")
_EDGE_PUNCTUATION = re.compile(r"^[^\w]+|[^\w]+$")

#: How much of a chunk identifies it when its metadata carries no index.
_KEY_CHARS = 80

#: Reciprocal-rank-fusion constant.
_RRF_K = 60
#: A lexical hit must score at least this share of the best lexical score.
_LEXICAL_FLOOR = 0.35
#: Prefix of visitor-conversation sources (also catches a not yet migrated index).
_CONVERSATION_PREFIX = "conversations/"


@dataclass(frozen=True)
class SearchFilters:
    """Optional narrowing of a search; every set field must match.

    ``event`` and ``speaker`` match case-insensitively as substrings (event in
    ``meta.event`` or the title; speaker in ``meta.speakers``,
    ``meta.chunk_speakers`` or the title), ``kind`` exactly, ``since`` against
    the ISO ``meta.date`` (undated chunks never match), ``source_prefix`` as a
    prefix of the source path.
    """

    event: str | None = None
    speaker: str | None = None
    kind: str | None = None
    since: str | None = None
    source_prefix: str | None = None

    def active(self) -> bool:
        """Whether any field is set."""
        return any(getattr(self, field.name) for field in fields(self))

    def matches(self, source: str, title: str, meta: dict[str, Any]) -> bool:
        """Whether a chunk with ``source``, ``title`` and ``meta`` passes."""
        if self.event:
            needle = self.event.lower()
            if needle not in f"{meta.get('event') or ''}\n{title}".lower():
                return False
        if self.speaker:
            needle = self.speaker.lower()
            haystack = f"{meta.get('speakers') or ''}\n{meta.get('chunk_speakers') or ''}\n{title}"
            if needle not in haystack.lower():
                return False
        if self.kind and str(meta.get("kind") or "") != self.kind:
            return False
        if self.since:
            dated = str(meta.get("date") or "")
            if not dated or dated < self.since:
                return False
        return not (self.source_prefix and not source.startswith(self.source_prefix))


def _is_conversation(source: str, meta: dict[str, Any]) -> bool:
    return meta.get("kind") == "conversation" or source.startswith(_CONVERSATION_PREFIX)


class KnowledgeSearch:
    """Embed a query and retrieve the closest knowledge chunks.

    With a ``translator`` the query is also searched for in
    ``knowledge_language``: the two hit lists are merged, so a German question
    still finds an English transcript even where the multilingual embedder
    alone would not have reached it.

    With ``hybrid`` a BM25 index over all chunks is fused with the vector hits
    (reciprocal rank fusion, times a recency bonus). The index is built in a
    worker thread and rebuilt whenever ``store.revision`` moves; until it is
    ready the search stays purely vector based and never waits for it.
    ``store.revision`` only counts writes through this very store object, so
    the chunk count (``store.count()``, read at most every
    ``external_check_s`` seconds) is part of the index state too: a
    ``gaia-ingest`` in another process triggers a rebuild within that
    interval. Limit: an outside change that leaves the chunk count exactly as
    it was (e.g. a file re-ingested into the same number of chunks) goes
    unnoticed until a restart or ``invalidate()``.
    Visitor conversations are left out unless ``include_conversations`` is
    asked for (then ``conversation_store`` is fused in as another list).
    """

    def __init__(
        self,
        store: ChromaStore,
        embedder: Embedder,
        translator: QueryTranslator | None = None,
        knowledge_language: str = "en",
        *,
        hybrid: bool = False,
        min_similarity: float = 0.0,
        recency_weight: float = 0.0,
        recency_halflife_days: float = 365.0,
        conversation_store: ChromaStore | None = None,
        clock: Callable[[], datetime] | None = None,
        external_check_s: float = 30.0,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.translator = translator
        self.knowledge_language = knowledge_language
        self.hybrid = hybrid
        self.min_similarity = min_similarity
        self.recency_weight = recency_weight
        self.recency_halflife_days = recency_halflife_days
        self.conversation_store = conversation_store
        self._clock = clock or (lambda: datetime.now(UTC))
        self._background: set[asyncio.Task[object]] = set()
        # Lexical index state; swapped as a whole once a build finishes.
        self._lexical: LexicalIndex | None = None
        self._lexical_meta: dict[str, tuple[str, str, dict[str, Any]]] = {}
        self._lexical_task: asyncio.Task[None] | None = None
        self._lexical_built: tuple[int, int, int] | None = None
        self._lexical_failed: tuple[int, int, int] | None = None
        self._generation = 0
        # Writes by other processes / store objects, seen via the chunk count.
        self.external_check_s = external_check_s
        self._monotonic: Callable[[], float] = time.monotonic
        self._external_count = 0
        self._external_checked: float | None = None

    async def search(
        self,
        query: str,
        k: int = 5,
        where: Where = None,
        translation_budget_s: float | None = None,
        *,
        filters: SearchFilters | None = None,
        include_conversations: bool = False,
    ) -> list[Hit]:
        """Return up to ``k`` chunks most relevant to ``query``.

        ``translation_budget_s`` caps how long the translation may be waited
        for: ``0`` means cache only (never the network), ``None`` the full wait.
        """
        if not query or not query.strip():
            return []
        opts = _Options(where, filters, include_conversations)
        if self.translator is None:
            return await self._search_one(query, k, opts)
        if translation_budget_s is not None:
            return await self._search_budgeted(query, k, opts, translation_budget_s)
        plain = asyncio.create_task(self._search_one(query, k, opts))
        translated = await self._translate(query)
        if not translated or _normalise(translated) == _normalise(query):
            return await plain
        hits, translated_hits = await asyncio.gather(
            plain, self._search_quietly(translated, k, opts)
        )
        return _merge(hits, translated_hits, k=k)

    async def warm(self) -> None:
        """Load the embedding model, touch the store and build the lexical index.

        Never raises. Cancelling the wait (a warm-up timeout) does not stop
        the index build, which finishes in the background.
        """
        try:
            vectors = await self.embedder.embed(["warm"])
            if vectors:
                self.store.query(vectors[0], k=1)
        except Exception:
            logger.debug("Knowledge warm-up failed", exc_info=True)
        try:
            task = self._ensure_lexical()
            if task is not None:
                await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("Lexical index warm-up failed", exc_info=True)

    def invalidate(self) -> None:
        """Mark the lexical index stale; the next search rebuilds it in the background."""
        self._generation += 1

    def random(self, where: Where = None) -> Hit | None:
        """Return a random chunk, or ``None`` when the store is empty."""
        return self.store.random_chunk(where=where)

    # -- internals ---------------------------------------------------------

    async def _search_budgeted(
        self, query: str, k: int, opts: _Options, budget_s: float
    ) -> list[Hit]:
        """Plain search at once; the translation only as far as the budget allows."""
        plain = asyncio.create_task(self._search_one(query, k, opts))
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
            plain, self._search_quietly(translated, k, opts)
        )
        return _merge(hits, translated_hits, k=k)

    def _reap(self, task: asyncio.Task[object]) -> None:
        self._background.discard(task)
        if not task.cancelled():
            task.exception()  # swallow: a failed translation costs nothing

    async def _search_one(self, query: str, k: int, opts: _Options) -> list[Hit]:
        """Search for one phrasing of the query: vector, lexical, fused."""
        if k <= 0:
            return []
        vectors = await self.embedder.embed([query])
        if not vectors:
            return []
        vector = vectors[0]
        filters = opts.filters if opts.filters is not None and opts.filters.active() else None
        pool = max(4 * k, 24) * (3 if filters is not None else 1)

        hits = [
            hit
            for hit in self.store.query(vector, k=pool, where=opts.where)
            if self._similar_enough(hit)
            and (opts.include_conversations or not _is_conversation(hit.source, hit.meta))
            and (filters is None or filters.matches(hit.source, hit.title, hit.meta))
        ]
        conversations = self._conversation_hits(vector, pool, opts, filters)

        if not self.hybrid:
            # Plain vector search: order and scores exactly as the store gives them.
            for hit in hits:
                hit.rank = hit.score
            if conversations:
                for hit in conversations:
                    hit.rank = hit.score
                hits = sorted([*hits, *conversations], key=lambda hit: hit.rank, reverse=True)
            return hits[:k]

        lists = [hits]
        lexical = self._lexical_hits(query, pool, opts, filters)
        if lexical:
            lists.append(lexical)
        if conversations:
            lists.append(conversations)
        return self._fuse(lists)[:k]

    def _similar_enough(self, hit: Hit) -> bool:
        return self.min_similarity <= 0.0 or hit.score >= self.min_similarity

    def _conversation_hits(
        self, vector: list[float], pool: int, opts: _Options, filters: SearchFilters | None
    ) -> list[Hit]:
        if not opts.include_conversations or self.conversation_store is None:
            return []
        try:
            found = self.conversation_store.query(vector, k=pool, where=opts.where)
        except Exception:
            logger.info("conversation search failed", exc_info=True)
            return []
        return [
            hit
            for hit in found
            if self._similar_enough(hit)
            and (filters is None or filters.matches(hit.source, hit.title, hit.meta))
        ]

    def _lexical_hits(
        self, query: str, pool: int, opts: _Options, filters: SearchFilters | None
    ) -> list[Hit]:
        """BM25 hits from the ready index; ``[]`` while it is (re)built or on error."""
        try:
            self._ensure_lexical()
            index, metas = self._lexical, self._lexical_meta
            if index is None or opts.where:
                # A Chroma ``where`` cannot be evaluated against the cached metas.
                return []
            terms = set(tokenize(query))
            if not terms:
                return []

            def allowed(chunk_id: str) -> bool:
                entry = metas.get(chunk_id)
                if entry is None:
                    return False
                source, title, meta = entry
                if not opts.include_conversations and _is_conversation(source, meta):
                    return False
                return filters is None or filters.matches(source, title, meta)

            found = index.search(query, pool, allowed)
            if not found:
                return []
            floor = _LEXICAL_FLOOR * found[0][1]
            need = min(2, len(terms))
            ids = [
                chunk_id for chunk_id, score, matched in found if score >= floor and matched >= need
            ]
            hits = self.store.get(ids)
            for hit in hits:
                hit.score = 0.0
            return hits
        except Exception:
            logger.warning("lexical search failed — vector results only", exc_info=True)
            return []

    def _fuse(self, lists: list[list[Hit]]) -> list[Hit]:
        """Reciprocal rank fusion times a recency bonus; sets ``hit.rank``."""
        fused: dict[object, Hit] = {}
        totals: dict[object, float] = {}
        for hits in lists:
            for position, hit in enumerate(hits, start=1):
                key = _key(hit)
                if key not in fused:
                    fused[key] = hit  # the vector list comes first and keeps its cosine
                totals[key] = totals.get(key, 0.0) + 1.0 / (_RRF_K + position)
        today = self._clock().date()
        for key, hit in fused.items():
            hit.rank = totals[key] * self._recency(hit, today)
        return sorted(fused.values(), key=lambda hit: hit.rank, reverse=True)

    def _recency(self, hit: Hit, today: date) -> float:
        if self.recency_weight <= 0.0 or self.recency_halflife_days <= 0.0:
            return 1.0
        dated = _parse_date(hit.meta.get("date"))
        if dated is None:
            return 1.0
        age = max(0, (today - dated).days)
        return 1.0 + self.recency_weight * 0.5 ** (age / self.recency_halflife_days)

    # -- lexical index lifecycle -------------------------------------------

    def _lexical_state(self) -> tuple[int, int, int]:
        return (
            int(getattr(self.store, "revision", 0) or 0),
            self._generation,
            self._external_count,
        )

    def _refresh_external_count(self) -> None:
        """Re-read ``store.count()`` once ``external_check_s`` has passed; never raises."""
        now = self._monotonic()
        if (
            self._external_checked is not None
            and now - self._external_checked < self.external_check_s
        ):
            return
        self._external_checked = now
        counter = getattr(self.store, "count", None)
        if not callable(counter):
            return
        try:
            self._external_count = int(counter())
        except Exception:
            logger.debug("chunk count unavailable — keeping the last one", exc_info=True)

    def _ensure_lexical(self) -> asyncio.Task[None] | None:
        """Start a background (re)build when the index is missing or stale."""
        if not self.hybrid:
            return None
        if self._lexical_task is not None and not self._lexical_task.done():
            return self._lexical_task
        self._refresh_external_count()
        state = self._lexical_state()
        if state in (self._lexical_built, self._lexical_failed):
            return None
        task = asyncio.get_running_loop().create_task(self._rebuild_lexical(state))
        self._lexical_task = task
        return task

    async def _rebuild_lexical(self, state: tuple[int, int, int]) -> None:
        try:
            index, metas = await asyncio.to_thread(self._build_lexical)
        except Exception:
            self._lexical_failed = state
            logger.warning("building the lexical index failed — vector search only", exc_info=True)
            return
        self._lexical, self._lexical_meta = index, metas
        self._lexical_built = state
        self._lexical_failed = None
        logger.info("lexical index ready: %d chunks", len(index))

    def _build_lexical(self) -> tuple[LexicalIndex, dict[str, tuple[str, str, dict[str, Any]]]]:
        docs: list[tuple[str, str]] = []
        metas: dict[str, tuple[str, str, dict[str, Any]]] = {}
        for hit in self.store.iter_chunks():
            if not hit.id:
                continue
            docs.append((hit.id, hit.text))
            metas[hit.id] = (hit.source, hit.title, hit.meta)
        return LexicalIndex(docs), metas

    async def _search_quietly(self, query: str, k: int, opts: _Options) -> list[Hit]:
        """Search for a translated query; a failure here costs nothing."""
        try:
            return await self._search_one(query, k, opts)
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


@dataclass(frozen=True, slots=True)
class _Options:
    where: Where
    filters: SearchFilters | None
    include_conversations: bool


def _key(hit: Hit) -> object:
    """Identity of a chunk: its store id, else source plus index (or text head)."""
    return hit.id or (hit.source, hit.meta.get("index") or hit.text[:_KEY_CHARS])


def _parse_date(value: object) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _merge(hits: list[Hit], other: list[Hit], k: int) -> list[Hit]:
    """Combine two hit lists, keeping the best rank per chunk."""
    best: dict[object, Hit] = {}
    for hit in [*hits, *other]:
        key = _key(hit)
        current = best.get(key)
        if current is None or hit.rank > current.rank:
            best[key] = hit
    return sorted(best.values(), key=lambda hit: hit.rank, reverse=True)[:k]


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
