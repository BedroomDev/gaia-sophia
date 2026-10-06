"""Recall with a translation budget: cache-only, merged, or timed out."""

from __future__ import annotations

import asyncio
from typing import Any

from gaia.rag.search import KnowledgeSearch
from gaia.rag.store import Hit
from gaia.services import Deps, knowledge_search


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(len(texts[0]))]]


class FakeStore:
    """Returns a hit named after the query vector length."""

    def __init__(self) -> None:
        self.queries: list[list[float]] = []

    def query(self, embedding: list[float], k: int = 5, where: Any = None) -> list[Hit]:
        self.queries.append(embedding)
        n = int(embedding[0])
        return [Hit(text=f"chunk-{n}", source=f"s{n}", score=1.0 / (n or 1), meta={"index": n})]


class CachedTranslator:
    def __init__(self, cache: dict[str, str] | None = None, delay: float = 0.0) -> None:
        self.cache = cache or {}
        self.delay = delay
        self.translate_calls: list[str] = []

    def cached(self, query: str, target_language: str) -> str | None:
        return self.cache.get(query)

    async def translate(self, query: str, target_language: str) -> str | None:
        self.translate_calls.append(query)
        await asyncio.sleep(self.delay)
        self.cache[query] = "translated query"
        return self.cache[query]


def _search(translator: Any) -> KnowledgeSearch:
    return KnowledgeSearch(FakeStore(), FakeEmbedder(), translator)  # type: ignore[arg-type]


async def test_budget_zero_never_calls_translator() -> None:
    translator = CachedTranslator()
    hits = await _search(translator).search("frage", translation_budget_s=0.0)
    assert [h.text for h in hits] == ["chunk-5"]
    assert translator.translate_calls == []


async def test_cache_hit_is_merged() -> None:
    translator = CachedTranslator({"frage": "a much longer english query"})
    hits = await _search(translator).search("frage", translation_budget_s=0.0)
    assert {h.text for h in hits} == {"chunk-5", "chunk-27"}
    assert translator.translate_calls == []


async def test_budget_timeout_returns_plain_then_fills_cache() -> None:
    translator = CachedTranslator(delay=0.1)
    search = _search(translator)
    hits = await search.search("frage", translation_budget_s=0.01)
    assert [h.text for h in hits] == ["chunk-5"]
    assert "frage" not in translator.cache
    await asyncio.gather(*search._background)
    assert translator.cache["frage"] == "translated query"
    assert not search._background


async def test_budget_in_time_merges() -> None:
    translator = CachedTranslator(delay=0.0)
    hits = await _search(translator).search("frage", translation_budget_s=1.0)
    assert {h.text for h in hits} == {"chunk-5", "chunk-16"}


async def test_none_keeps_old_path() -> None:
    translator = CachedTranslator()
    hits = await _search(translator).search("frage")
    assert translator.translate_calls == ["frage"]
    assert {h.text for h in hits} == {"chunk-5", "chunk-16"}


async def test_warm_does_not_translate() -> None:
    translator = CachedTranslator()
    search = _search(translator)
    await search.warm()
    assert translator.translate_calls == []
    assert search.embedder.calls == [["warm"]]  # type: ignore[attr-defined]


async def test_warm_never_raises() -> None:
    class Boom:
        async def embed(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("no model")

    await KnowledgeSearch(FakeStore(), Boom()).warm()  # type: ignore[arg-type]


async def test_service_passes_budget_only_when_given() -> None:
    class Plain:
        async def search(self, query: str, k: int = 5) -> list[Hit]:
            return []

    class Budgeted:
        seen: Any = "unset"

        async def search(
            self, query: str, k: int = 5, translation_budget_s: Any = None
        ) -> list[Hit]:
            Budgeted.seen = translation_budget_s
            return []

    deps = Deps.__new__(Deps)
    object.__setattr__(deps, "search", Plain())
    assert (await knowledge_search(deps, "x"))["results"] == []
    object.__setattr__(deps, "search", Budgeted())
    await knowledge_search(deps, "x", translation_budget_s=0.0)
    assert Budgeted.seen == 0.0


async def test_service_only_passes_budget_to_searches_that_take_it() -> None:
    class Plain:
        calls: list[dict[str, Any]] = []

        async def search(self, query: str, k: int = 5) -> list[Hit]:
            Plain.calls.append({"query": query, "k": k})
            return [Hit(text="found", source="s.md", score=1.0)]

    class Open:
        seen: dict[str, Any] = {}

        async def search(self, query: str, k: int = 5, **kwargs: Any) -> list[Hit]:
            Open.seen = dict(kwargs)
            return []

    deps = Deps.__new__(Deps)
    object.__setattr__(deps, "search", Plain())
    found = await knowledge_search(deps, "x", translation_budget_s=0.0)
    assert [hit["text"] for hit in found["results"]] == ["found"]
    assert Plain.calls == [{"query": "x", "k": 5}]

    object.__setattr__(deps, "search", Open())
    await knowledge_search(deps, "x", translation_budget_s=0.0)
    assert Open.seen == {"translation_budget_s": 0.0}


def test_translator_cached_lookup() -> None:
    from gaia.rag.translate import LLMQueryTranslator

    t = LLMQueryTranslator("k", "m")
    assert t.cached("Hallo", "en") is None
    t._remember(("hallo", "en"), "hello")
    assert t.cached("Hallo", "en") == "hello"
