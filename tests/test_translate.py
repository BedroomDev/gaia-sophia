"""Query translation and the dual-query search built on it.

The LLM is an :class:`httpx.MockTransport`, the store is a tmp Chroma with a
:class:`HashEmbedder`: a German query shares no tokens with an English chunk,
so anything the merged search finds it found through the translation.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from gaia.rag.chunker import Chunk
from gaia.rag.embedder import HashEmbedder
from gaia.rag.search import KnowledgeSearch
from gaia.rag.store import ChromaStore
from gaia.rag.translate import LLMQueryTranslator

GERMAN = "Zukunft des Essens"
ENGLISH = "future of food"

CHUNKS = [
    Chunk(
        text="The future of food is fermentation, seed saving and kitchens we share.",
        index=0,
        source="food.md",
        title="Future of Food",
    ),
    Chunk(
        text="Silence in the dome, everyone breathing together before a word is spoken.",
        index=1,
        source="silence.md",
        title="Silence",
    ),
]


# ------------------------------------------------------------------ doubles


class FakeTranslator:
    """A translator with a fixed phrasebook — or a grudge."""

    def __init__(self, table: dict[str, str] | None = None, error: Exception | None = None) -> None:
        self.table = table or {}
        self.error = error
        self.calls: list[tuple[str, str]] = []

    async def translate(self, query: str, target_language: str) -> str | None:
        self.calls.append((query, target_language))
        if self.error is not None:
            raise self.error
        return self.table.get(query)


def _translator(handler: object, **kwargs: object) -> LLMQueryTranslator:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]
    return LLMQueryTranslator("test-key", "test/model", client=client, **kwargs)  # type: ignore[arg-type]


def _reply(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


# ------------------------------------------------------------------ fixtures


@pytest.fixture
def store(tmp_path: Path) -> ChromaStore:
    return ChromaStore(tmp_path / "chroma")


@pytest.fixture
async def filled(store: ChromaStore) -> tuple[ChromaStore, HashEmbedder]:
    embedder = HashEmbedder(dim=512)
    vectors = await embedder.embed([chunk.text for chunk in CHUNKS])
    store.upsert(CHUNKS, vectors)
    return store, embedder


# ------------------------------------------------------------- the translator


async def test_translation_is_cleaned_up() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-key"
        return _reply('  "future of food" \n')

    translator = _translator(handler)
    assert await translator.translate(GERMAN, "en") == ENGLISH
    await translator.aclose()


async def test_the_prompt_carries_query_and_target_language() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return _reply(ENGLISH)

    translator = _translator(handler)
    await translator.translate(GERMAN, "en")
    messages = seen["messages"]
    assert isinstance(messages, list)
    assert messages[0]["role"] == "system"
    assert messages[1]["content"] == f"Target language: en\nQuery: {GERMAN}"
    assert seen["max_tokens"] == 100
    assert seen["temperature"] == 0
    await translator.aclose()


async def test_a_timeout_is_no_translation() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("too slow", request=request)

    translator = _translator(handler, timeout_s=0.01)
    assert await translator.translate(GERMAN, "en") is None
    await translator.aclose()


async def test_an_error_response_is_no_translation() -> None:
    translator = _translator(lambda request: httpx.Response(500, text="nope"))
    assert await translator.translate(GERMAN, "en") is None
    await translator.aclose()


async def test_an_empty_reply_is_no_translation() -> None:
    translator = _translator(lambda request: _reply("   "))
    assert await translator.translate(GERMAN, "en") is None
    await translator.aclose()


async def test_a_blank_query_is_never_sent() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        raise AssertionError("blank queries are not worth a request")

    translator = _translator(handler)
    assert await translator.translate("   ", "en") is None
    await translator.aclose()


async def test_the_cache_saves_the_second_request() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _reply(ENGLISH)

    translator = _translator(handler)
    assert await translator.translate(GERMAN, "en") == ENGLISH
    assert await translator.translate(GERMAN.upper(), "en") == ENGLISH
    assert calls == 1
    assert await translator.translate(GERMAN, "fr") == ENGLISH
    assert calls == 2
    await translator.aclose()


async def test_failures_are_not_cached() -> None:
    replies = [httpx.Response(500), _reply(ENGLISH)]

    def handler(request: httpx.Request) -> httpx.Response:
        return replies.pop(0)

    translator = _translator(handler)
    assert await translator.translate(GERMAN, "en") is None
    assert await translator.translate(GERMAN, "en") == ENGLISH
    assert not replies
    await translator.aclose()


# ------------------------------------------------------------- the dual search


async def test_a_german_query_finds_the_english_chunk(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    translator = FakeTranslator({GERMAN: ENGLISH})
    plain = KnowledgeSearch(store, embedder)
    dual = KnowledgeSearch(store, embedder, translator, "en")

    plain_hits = await plain.search(GERMAN, k=2)
    hits = await dual.search(GERMAN, k=2)

    assert translator.calls == [(GERMAN, "en")]
    assert hits[0].source == "food.md"
    assert hits[0].score > 0.5
    plain_food = next(hit for hit in plain_hits if hit.source == "food.md")
    assert hits[0].score > plain_food.score


async def test_the_same_chunk_is_merged_once(filled: tuple[ChromaStore, HashEmbedder]) -> None:
    store, embedder = filled
    dual = KnowledgeSearch(store, embedder, FakeTranslator({GERMAN: ENGLISH}), "en")

    hits = await dual.search(GERMAN, k=5)

    assert len(hits) == len(CHUNKS)
    assert len({(hit.source, hit.meta["index"]) for hit in hits}) == len(hits)
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


async def test_k_still_caps_the_merged_list(filled: tuple[ChromaStore, HashEmbedder]) -> None:
    store, embedder = filled
    dual = KnowledgeSearch(store, embedder, FakeTranslator({GERMAN: ENGLISH}), "en")

    hits = await dual.search(GERMAN, k=1)

    assert len(hits) == 1
    assert hits[0].source == "food.md"


async def test_no_translation_is_the_plain_search(filled: tuple[ChromaStore, HashEmbedder]) -> None:
    store, embedder = filled
    plain = await KnowledgeSearch(store, embedder).search(ENGLISH, k=2)
    dual = await KnowledgeSearch(store, embedder, FakeTranslator(), "en").search(ENGLISH, k=2)
    assert [(hit.source, hit.score) for hit in dual] == [(hit.source, hit.score) for hit in plain]


async def test_an_unchanged_translation_searches_once(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    translator = FakeTranslator({ENGLISH: " Future of Food. "})
    dual = KnowledgeSearch(store, embedder, translator, "en")

    hits = await dual.search(ENGLISH, k=2)
    plain = await KnowledgeSearch(store, embedder).search(ENGLISH, k=2)

    assert [(hit.source, hit.score) for hit in hits] == [(hit.source, hit.score) for hit in plain]


async def test_a_raising_translator_leaves_the_plain_results(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    translator = FakeTranslator(error=RuntimeError("the model is asleep"))
    dual = KnowledgeSearch(store, embedder, translator, "en")

    hits = await dual.search(GERMAN, k=2)
    plain = await KnowledgeSearch(store, embedder).search(GERMAN, k=2)

    assert [(hit.source, hit.score) for hit in hits] == [(hit.source, hit.score) for hit in plain]


async def test_a_blank_query_never_reaches_the_translator(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    translator = FakeTranslator({GERMAN: ENGLISH})
    assert await KnowledgeSearch(store, embedder, translator, "en").search("  ") == []
    assert translator.calls == []
