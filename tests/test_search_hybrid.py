"""Hybrid search: BM25 + vector (RRF), filters, recency, conversations.

Hash embedder and a tmp Chroma; the documents are invented for the test.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from gaia.rag.chunker import Chunk
from gaia.rag.embedder import HashEmbedder
from gaia.rag.search import KnowledgeSearch, SearchFilters, _merge
from gaia.rag.store import CONVERSATIONS_COLLECTION, ChromaStore, Hit

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _chunk(source: str, text: str, index: int = 0, **meta: Any) -> Chunk:
    return Chunk(text=text, index=index, source=source, title=meta.pop("title", source), meta=meta)


CHUNKS = [
    _chunk(
        "sessions/summer/fire.md",
        "We sat with the ember until the quartz stone was warm in every hand.",
        event="Summer Circle",
        speakers=["Mira", "Jonas"],
        chunk_speakers="Mira",
        kind="session",
        date="2025-07-19",
        title="Fire Night",
    ),
    _chunk(
        "sessions/summer/ocean.md",
        "The ocean keeps no score; it gives itself back to us as rain.",
        event="Summer Circle",
        speakers=["Mira"],
        kind="session",
        date="2025-07-20",
        title="Ocean Morning",
    ),
    _chunk(
        "sessions/winter/seeds.md",
        "Seeds wait in the dark soil; an ember of life waits in every seed.",
        event="Winter Gathering",
        speakers=["Ana"],
        kind="session",
        date="2024-12-21",
        title="Seed Keeping",
    ),
    _chunk(
        "docs/notes.md",
        "Practical notes about the dome and the projector, no gathering at all.",
        kind="document",
        title="Notes",
    ),
    _chunk(
        "conversations/2025-08-01-visitor.md",
        "A visitor asked about the ember and the quartz stone.",
        kind="conversation",
        date="2025-08-01",
    ),
    _chunk(
        "legacy/talk.md",
        "Visitor talk about the ember and quartz, stored before the migration.",
        kind="conversation",
    ),
]


async def _fill(store: ChromaStore, embedder: HashEmbedder, chunks: list[Chunk]) -> None:
    vectors = await embedder.embed([chunk.text for chunk in chunks])
    store.upsert(chunks, vectors)


@pytest.fixture
async def filled(tmp_path: Path) -> tuple[ChromaStore, HashEmbedder]:
    store = ChromaStore(tmp_path / "chroma")
    embedder = HashEmbedder(dim=512)
    await _fill(store, embedder, CHUNKS)
    return store, embedder


def _hybrid(store: ChromaStore, embedder: HashEmbedder, **kwargs: Any) -> KnowledgeSearch:
    kwargs.setdefault("clock", lambda: NOW)
    return KnowledgeSearch(store, embedder, hybrid=True, **kwargs)


async def _ready(search: KnowledgeSearch) -> None:
    await search.warm()
    assert search._lexical is not None


# ------------------------------------------------------------ plain behaviour


async def test_plain_search_matches_the_store_order(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    vector = (await embedder.embed(["ember quartz"]))[0]
    expected = [
        hit
        for hit in store.query(vector, k=10)
        if not hit.source.startswith("conversations/") and hit.meta.get("kind") != "conversation"
    ][:3]
    hits = await KnowledgeSearch(store, embedder).search("ember quartz", k=3)
    assert [(h.id, h.score) for h in hits] == [(h.id, h.score) for h in expected]
    assert all(h.rank == h.score for h in hits)
    assert all(h.id for h in hits)


async def test_plain_search_never_builds_a_lexical_index(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    search = KnowledgeSearch(store, embedder)
    await search.warm()
    await search.search("ember")
    assert search._lexical is None
    assert search._lexical_task is None


async def test_min_similarity_drops_weak_vector_hits(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    loose = await KnowledgeSearch(store, embedder).search("ember quartz", k=5)
    strict = await KnowledgeSearch(store, embedder, min_similarity=0.99).search("ember quartz", k=5)
    assert loose
    assert strict == []


# -------------------------------------------------------------- conversations


async def test_conversations_are_left_out_by_default(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    for search in (KnowledgeSearch(store, embedder), _hybrid(store, embedder)):
        await search.warm()
        hits = await search.search("visitor ember quartz", k=10)
        sources = {hit.source for hit in hits}
        assert "conversations/2025-08-01-visitor.md" not in sources
        assert "legacy/talk.md" not in sources
        assert "sessions/summer/fire.md" in sources


async def test_include_conversations_keeps_them(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    search = _hybrid(store, embedder)
    await _ready(search)
    hits = await search.search("visitor ember quartz", k=10, include_conversations=True)
    sources = {hit.source for hit in hits}
    assert {"conversations/2025-08-01-visitor.md", "legacy/talk.md"} <= sources


async def test_conversation_store_is_fused_only_on_request(tmp_path: Path) -> None:
    store = ChromaStore(tmp_path / "chroma")
    embedder = HashEmbedder(dim=512)
    talks = store.sibling(CONVERSATIONS_COLLECTION)
    await _fill(store, embedder, CHUNKS[:4])
    await _fill(
        talks,
        embedder,
        [_chunk("conversations/x.md", "A visitor spoke of ember and quartz.", kind="conversation")],
    )
    for hybrid in (False, True):
        search = KnowledgeSearch(store, embedder, hybrid=hybrid, conversation_store=talks)
        await search.warm()
        default = await search.search("visitor ember quartz", k=10)
        assert "conversations/x.md" not in {hit.source for hit in default}
        asked = await search.search("visitor ember quartz", k=10, include_conversations=True)
        assert "conversations/x.md" in {hit.source for hit in asked}
        assert [h.rank for h in asked] == sorted((h.rank for h in asked), reverse=True)


# -------------------------------------------------------------------- filters


@pytest.mark.parametrize("hybrid", [False, True])
async def test_filters(filled: tuple[ChromaStore, HashEmbedder], hybrid: bool) -> None:
    store, embedder = filled
    search = KnowledgeSearch(store, embedder, hybrid=hybrid)
    await search.warm()

    async def sources(**filters: str) -> set[str]:
        hits = await search.search("ember ocean seed notes", k=10, filters=SearchFilters(**filters))
        return {hit.source for hit in hits}

    assert await sources(event="summer circle") == {
        "sessions/summer/fire.md",
        "sessions/summer/ocean.md",
    }
    assert await sources(event="seed keeping") == {"sessions/winter/seeds.md"}  # title match
    assert await sources(speaker="ana") == {"sessions/winter/seeds.md"}
    assert await sources(speaker="mira") == {"sessions/summer/fire.md", "sessions/summer/ocean.md"}
    assert await sources(kind="document") == {"docs/notes.md"}
    assert await sources(since="2025-07-20") == {"sessions/summer/ocean.md"}
    assert await sources(source_prefix="sessions/winter/") == {"sessions/winter/seeds.md"}
    assert await sources(event="summer", speaker="jonas") == {"sessions/summer/fire.md"}
    assert await sources(event="nowhere") == set()
    # An empty filter is no filter.
    unfiltered = await search.search("ember ocean seed notes", k=10)
    empty = await search.search("ember ocean seed notes", k=10, filters=SearchFilters())
    assert {h.id for h in empty} == {h.id for h in unfiltered}


def test_search_filters_active() -> None:
    assert not SearchFilters().active()
    assert SearchFilters(kind="session").active()


# --------------------------------------------------------------------- hybrid


async def test_search_before_the_index_is_ready_is_vector_only(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    search = _hybrid(store, embedder, min_similarity=0.99)
    hits = await search.search("ember quartz", k=5)  # starts the build, does not wait
    assert hits == []
    assert search._lexical is None
    assert search._lexical_task is not None
    await search._lexical_task
    assert search._lexical is not None
    hits = await search.search("ember quartz", k=5)
    assert [hit.source for hit in hits] == ["sessions/summer/fire.md"]


async def test_lexical_only_hits_have_zero_score_and_a_rank(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    search = _hybrid(store, embedder, min_similarity=0.99)
    await _ready(search)
    hits = await search.search("ember quartz", k=5)
    # seeds.md has "ember" only: below the two-term floor.
    assert [hit.source for hit in hits] == ["sessions/summer/fire.md"]
    assert hits[0].score == 0.0
    assert hits[0].rank > 0.0
    assert hits[0].id == "sessions/summer/fire.md#0"
    assert "quartz" in hits[0].text


async def test_single_term_query_needs_one_term(filled: tuple[ChromaStore, HashEmbedder]) -> None:
    store, embedder = filled
    search = _hybrid(store, embedder, min_similarity=0.99)
    await _ready(search)
    hits = await search.search("ember", k=5)
    assert {hit.source for hit in hits} >= {"sessions/summer/fire.md", "sessions/winter/seeds.md"}


async def test_fusion_scores_are_rrf_and_keep_the_cosine(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    plain = await KnowledgeSearch(store, embedder).search("ember quartz", k=5)
    search = _hybrid(store, embedder)
    await _ready(search)
    hits = await search.search("ember quartz", k=5)
    assert hits[0].source == "sessions/summer/fire.md"
    # Top of both lists: 2 × 1/61.
    assert hits[0].rank == pytest.approx(2 / 61)
    cosine = {hit.id: hit.score for hit in plain}
    for hit in hits:
        assert hit.score == pytest.approx(cosine[hit.id])
    assert [h.rank for h in hits] == sorted((h.rank for h in hits), reverse=True)


async def test_recency_bonus_prefers_newer_memories(tmp_path: Path) -> None:
    store = ChromaStore(tmp_path / "chroma")
    embedder = HashEmbedder(dim=512)
    text = "The drum circle under the old oak tree."
    await _fill(
        store,
        embedder,
        [
            _chunk("old.md", text, date="2015-06-01"),
            _chunk("new.md", text, date="2025-12-01"),
            _chunk("undated.md", text),
        ],
    )
    search = _hybrid(store, embedder, recency_weight=0.5, recency_halflife_days=365.0)
    await _ready(search)
    hits = await search.search("drum circle oak", k=3)
    assert hits[0].source == "new.md"
    by_source = {hit.source: hit for hit in hits}
    assert by_source["new.md"].rank > by_source["old.md"].rank
    without = _hybrid(store, embedder)
    await _ready(without)
    flat = await without.search("drum circle oak", k=3)
    assert all(hit.rank <= 2 / 61 + 1e-12 for hit in flat)  # pure RRF, no bonus


async def test_index_is_rebuilt_after_a_write(filled: tuple[ChromaStore, HashEmbedder]) -> None:
    store, embedder = filled
    search = _hybrid(store, embedder, min_similarity=0.99)
    await _ready(search)
    assert await search.search("obsidian mirror", k=5) == []

    await _fill(store, embedder, [_chunk("new.md", "An obsidian mirror held the moonlight.")])
    hits = await search.search("obsidian mirror", k=5)  # stale index, rebuild starts
    assert hits == []
    assert search._lexical_task is not None
    await search._lexical_task
    hits = await search.search("obsidian mirror", k=5)
    assert [hit.source for hit in hits] == ["new.md"]

    store.delete_by_source("new.md")
    await search.search("obsidian mirror", k=5)
    await search._lexical_task
    assert await search.search("obsidian mirror", k=5) == []


async def test_a_write_by_another_store_triggers_a_rebuild(
    filled: tuple[ChromaStore, HashEmbedder], tmp_path: Path
) -> None:
    store, embedder = filled
    search = _hybrid(store, embedder, min_similarity=0.99, external_check_s=0)
    await _ready(search)
    assert await search.search("obsidian mirror", k=5) == []

    # Another process (here: another store object) writes; our revision stays put.
    revision = store.revision
    other = ChromaStore(tmp_path / "chroma")
    await _fill(other, embedder, [_chunk("new.md", "An obsidian mirror held the moonlight.")])
    assert store.revision == revision

    assert await search.search("obsidian mirror", k=5) == []  # stale index, rebuild starts
    assert search._lexical_task is not None
    await search._lexical_task
    hits = await search.search("obsidian mirror", k=5)
    assert [hit.source for hit in hits] == ["new.md"]


class _CountingStore:
    """The real store, except that ``count()`` (as seen by the search) is logged."""

    def __init__(self, store: ChromaStore, *, fail: bool = False) -> None:
        self._store = store
        self.fail = fail
        self.calls = 0

    def count(self) -> int:
        self.calls += 1
        if self.fail:
            raise RuntimeError("count failed")
        return self._store.count()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)


async def test_the_chunk_count_is_read_at_most_every_interval(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    counting = _CountingStore(store)
    search = _hybrid(counting, embedder)  # type: ignore[arg-type]
    now = [1000.0]
    search._monotonic = lambda: now[0]
    await _ready(search)
    assert counting.calls == 1

    now[0] += 10.0
    await search.search("ember")
    now[0] += 19.0
    await search.search("ember")
    assert counting.calls == 1  # still within the 30 s

    now[0] += 2.0
    await search.search("ember")
    assert counting.calls == 2

    # Plain vector search never counts.
    plain = KnowledgeSearch(counting, embedder)  # type: ignore[arg-type]
    plain._monotonic = lambda: now[0]
    await plain.search("ember")
    assert counting.calls == 2


async def test_a_failing_count_keeps_the_index(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    counting = _CountingStore(store)
    search = _hybrid(counting, embedder, external_check_s=0)  # type: ignore[arg-type]
    await _ready(search)
    first = search._lexical

    counting.fail = True
    assert await search.search("ember quartz", k=3)
    assert counting.calls == 2
    assert search._lexical is first
    assert search._lexical_task is not None and search._lexical_task.done()


async def test_invalidate_forces_a_rebuild(filled: tuple[ChromaStore, HashEmbedder]) -> None:
    store, embedder = filled
    search = _hybrid(store, embedder)
    await _ready(search)
    first = search._lexical
    await search.search("ember")
    assert search._lexical is first  # nothing changed: no rebuild
    search.invalidate()
    await search.search("ember")
    await search._lexical_task
    assert search._lexical is not first


async def test_a_failing_build_falls_back_to_vectors(
    filled: tuple[ChromaStore, HashEmbedder], caplog: pytest.LogCaptureFixture
) -> None:
    store, embedder = filled

    class Broken(ChromaStore):
        def iter_chunks(self, page: int = 1000) -> Any:
            raise RuntimeError("disk on fire")

    broken = store.sibling(store.collection_name)
    broken.__class__ = Broken
    search = _hybrid(broken, embedder)  # type: ignore[arg-type]
    await search.warm()
    assert search._lexical is None
    assert "lexical index failed" in caplog.text
    hits = await search.search("ember quartz", k=3)
    plain = await KnowledgeSearch(store, embedder).search("ember quartz", k=3)
    assert [h.id for h in hits] == [h.id for h in plain]
    # No retry storm: the same revision is not rebuilt again.
    await search.search("ember quartz", k=3)
    assert search._lexical_task is not None and search._lexical_task.done()


async def test_a_slow_build_never_blocks_a_search(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    store, embedder = filled
    search = _hybrid(store, embedder)
    release = asyncio.Event()
    loop = asyncio.get_running_loop()
    original = search._build_lexical

    def slow() -> Any:
        asyncio.run_coroutine_threadsafe(release.wait(), loop).result(timeout=5)
        return original()

    search._build_lexical = slow  # type: ignore[method-assign]
    hits = await asyncio.wait_for(search.search("ember quartz", k=3), timeout=1.0)
    assert hits
    assert search._lexical is None
    release.set()
    await search._lexical_task
    assert search._lexical is not None


async def test_where_is_still_honoured(filled: tuple[ChromaStore, HashEmbedder]) -> None:
    store, embedder = filled
    search = _hybrid(store, embedder)
    await _ready(search)
    hits = await search.search("ember quartz", k=5, where={"source": "sessions/winter/seeds.md"})
    assert {hit.source for hit in hits} == {"sessions/winter/seeds.md"}


async def test_warm_survives_a_timeout(filled: tuple[ChromaStore, HashEmbedder]) -> None:
    store, embedder = filled
    search = _hybrid(store, embedder)
    try:
        await asyncio.wait_for(search.warm(), timeout=0.0)
    except TimeoutError:
        pass
    if search._lexical_task is not None:
        await search._lexical_task
    await search.warm()
    assert search._lexical is not None


# ---------------------------------------------------------------------- merge


def test_merge_keys_by_id_and_keeps_the_best_rank() -> None:
    a = Hit(text="one", source="s.md", id="s.md#0", score=0.2, rank=0.01)
    a_better = Hit(text="one", source="s.md", id="s.md#0", score=0.1, rank=0.03)
    b = Hit(text="two", source="s.md", id="s.md#1", score=0.9, rank=0.02)
    merged = _merge([a, b], [a_better], k=5)
    assert [(h.id, h.rank) for h in merged] == [("s.md#0", 0.03), ("s.md#1", 0.02)]
    assert len(_merge([a, b], [a_better], k=1)) == 1


async def test_translated_hybrid_search_merges_by_rank(
    filled: tuple[ChromaStore, HashEmbedder],
) -> None:
    class Translator:
        async def translate(self, query: str, target_language: str) -> str | None:
            return "ember quartz"

    store, embedder = filled
    search = KnowledgeSearch(store, embedder, Translator(), "en", hybrid=True)  # type: ignore[arg-type]
    await _ready(search)
    hits = await search.search("Glut Quarz", k=5)
    assert hits[0].source == "sessions/summer/fire.md"
    assert len({h.id for h in hits}) == len(hits)
    assert [h.rank for h in hits] == sorted((h.rank for h in hits), reverse=True)
