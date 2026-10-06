"""Search over a freshly ingested document (hash embedder, tmp chroma).

The document is written here rather than read from ``knowledge/``: that
directory holds the real gatherings now, and a test must never depend on — or
add to — production material. The circle below never happened.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gaia.rag.chunker import Chunk
from gaia.rag.embedder import HashEmbedder
from gaia.rag.ingest import Ingestor
from gaia.rag.search import KnowledgeSearch, format_for_speech
from gaia.rag.store import CONVERSATIONS_COLLECTION, ChromaStore, Hit

DOCUMENT = "summer_circle.md"

SAMPLE = """---
title: Water Carries, Fire Remembers
date: 2025-07-19
event: Gaia Sophia Gathering — Summer Circle
speakers: [Mira, Jonas]
tags: [water, fire, memory]
---

# Water Carries, Fire Remembers

## What the ocean does

Mira: The ocean keeps no score. It takes what we hand it and gives the ocean
back to us as rain.
Jonas: Every river in this room is the ocean walking the long way home.

## What the fire does

Jonas: Fire remembers. Fire remembers the evening the water carried off.
Mira: We sat with the flames until the last ember agreed with us.
"""


@pytest.fixture
async def search(tmp_path: Path) -> KnowledgeSearch:
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / DOCUMENT).write_text(SAMPLE, encoding="utf-8")
    store = ChromaStore(tmp_path / "chroma")
    embedder = HashEmbedder(dim=512)
    ingestor = Ingestor(store, embedder, knowledge_dir, tmp_path / "ingest_manifest.json")
    report = await ingestor.ingest()
    assert report.added == 1
    assert report.chunks > 0
    return KnowledgeSearch(store, embedder)


async def test_query_finds_the_sample(search: KnowledgeSearch) -> None:
    hits = await search.search("ocean", k=3)
    assert hits
    assert hits[0].source == DOCUMENT
    assert hits[0].title == "Water Carries, Fire Remembers"
    assert "ocean" in hits[0].text.lower()
    assert hits[0].score > 0.0


async def test_metadata_survives_the_round_trip(search: KnowledgeSearch) -> None:
    hits = await search.search("fire remembers", k=1)
    assert hits
    meta = hits[0].meta
    assert meta["event"] == "Gaia Sophia Gathering — Summer Circle"
    assert "fire" in meta["tags"]
    assert "section" in meta


async def test_where_filter_is_applied(search: KnowledgeSearch) -> None:
    assert await search.search("ocean", k=3, where={"source": DOCUMENT})
    assert await search.search("ocean", k=3, where={"source": "nope.md"}) == []


async def test_blank_query_returns_nothing(search: KnowledgeSearch) -> None:
    assert await search.search("   ") == []


async def test_random_chunk_returns_a_hit(search: KnowledgeSearch) -> None:
    hit = search.random()
    assert isinstance(hit, Hit)
    assert hit.text.strip()
    assert hit.source == DOCUMENT


async def test_random_chunk_on_empty_store(tmp_path: Path) -> None:
    store = ChromaStore(tmp_path / "empty")
    assert store.random_chunk() is None


async def test_format_for_speech_respects_budget(search: KnowledgeSearch) -> None:
    hits = await search.search("ocean fire", k=5)
    spoken = format_for_speech(hits, max_chars=300)
    assert spoken
    assert len(spoken) <= 300
    assert "#" not in spoken
    assert format_for_speech([], max_chars=300) == ""


# ------------------------------------------------------------ store additions


async def test_query_fills_the_chunk_id(search: KnowledgeSearch) -> None:
    hits = await search.search("ocean", k=3)
    assert hits
    assert all(hit.id.startswith(f"{DOCUMENT}#") for hit in hits)
    assert all(hit.rank == hit.score for hit in hits)


async def test_store_get_keeps_the_order_and_skips_unknown(search: KnowledgeSearch) -> None:
    store = search.store
    ids = [hit.id for hit in store.iter_chunks()]
    assert len(ids) == store.count() >= 2
    wanted = [ids[1], "nope#9", ids[0]]
    hits = store.get(wanted)
    assert [hit.id for hit in hits] == [ids[1], ids[0]]
    assert all(hit.text and hit.source == DOCUMENT and hit.score == 0.0 for hit in hits)
    assert store.get([]) == []


async def test_iter_chunks_pages_through_everything(search: KnowledgeSearch) -> None:
    store = search.store
    everything = [hit.id for hit in store.iter_chunks()]
    paged = [hit.id for hit in store.iter_chunks(page=1)]
    assert sorted(paged) == sorted(everything)
    assert len(set(paged)) == store.count()


async def test_revision_moves_on_writes(tmp_path: Path) -> None:
    store = ChromaStore(tmp_path / "chroma")
    embedder = HashEmbedder(dim=64)
    assert store.revision == 0
    chunk = Chunk(text="a quiet circle", index=0, source="q.md")
    store.upsert([chunk], await embedder.embed([chunk.text]))
    assert store.revision == 1
    store.upsert([], [])
    assert store.revision == 1
    store.delete_by_source("missing.md")
    assert store.revision == 1  # nothing removed, nothing to rebuild
    store.delete_by_source("q.md")
    assert store.revision == 2
    assert store.count() == 0
    store.delete_by_source("q.md")
    assert store.revision == 2


async def test_sibling_shares_the_client(tmp_path: Path) -> None:
    store = ChromaStore(tmp_path / "chroma")
    talks = store.sibling(CONVERSATIONS_COLLECTION)
    assert talks._client is store._client
    assert talks.collection_name == "gaia_conversations"
    assert talks.persist_dir == store.persist_dir
    embedder = HashEmbedder(dim=64)
    chunk = Chunk(text="a visitor said hello", index=0, source="conversations/v.md")
    talks.upsert([chunk], await embedder.embed([chunk.text]))
    assert talks.count() == 1
    assert store.count() == 0
    assert talks.revision == 1
    assert store.revision == 0
