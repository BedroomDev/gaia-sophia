"""Mass ingest: versioned digests, resumable runs, the conversation collection."""

from __future__ import annotations

import json
import logging
import types
from collections.abc import Sequence
from pathlib import Path

import pytest

from gaia.config import Settings
from gaia.rag import build_from_settings
from gaia.rag import ingest as ingest_module
from gaia.rag.embedder import HashEmbedder
from gaia.rag.ingest import Ingestor, incremental_ingest
from gaia.rag.search import KnowledgeSearch
from gaia.rag.store import CONVERSATIONS_COLLECTION, ChromaStore

SESSION = """---
title: Fire Circle
date: 2025-07-10
event: UP Games
---

# Fire Circle

## Opening

Phil spoke about the kingfisher that waited by the river every morning of the camp.
"""

CONVERSATION = """---
title: A talk with Gaia
source: gaia-talk
---

**Visitor:** I told Gaia about the heron standing in the shallow water at dawn.

**Gaia:** The heron is patient, and so am I.
"""


def long_doc(words: int = 900) -> str:
    body = " ".join(f"word{i}" for i in range(words))
    return f"# Long\n\n{body}\n"


class CountingEmbedder(HashEmbedder):
    """Hash embedder that records each call and can fail on a given call."""

    def __init__(self, fail_on: int | None = None) -> None:
        super().__init__()
        self.calls: list[list[str]] = []
        self.fail_on = fail_on

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            raise KeyboardInterrupt("simulated abort")
        return await super().embed(texts)


@pytest.fixture
def knowledge(tmp_path: Path) -> Path:
    root = tmp_path / "knowledge"
    (root / "sessions" / "up-games").mkdir(parents=True)
    (root / "conversations").mkdir()
    (root / "sessions" / "up-games" / "fire.md").write_text(SESSION, encoding="utf-8")
    (root / "conversations" / "2025-07-10_2200-repl.md").write_text(CONVERSATION, encoding="utf-8")
    return root


def make(
    tmp_path: Path,
    knowledge: Path,
    *,
    embedder: HashEmbedder | None = None,
    conversations: bool = True,
    **kwargs: object,
) -> Ingestor:
    store = ChromaStore(tmp_path / "chroma")
    return Ingestor(
        store,
        embedder or HashEmbedder(),
        knowledge,
        tmp_path / "ingest_manifest.json",
        conversation_store=store.sibling(CONVERSATIONS_COLLECTION) if conversations else None,
        **kwargs,  # type: ignore[arg-type]
    )


def all_ids(store: ChromaStore) -> list[str]:
    return [hit.id for hit in store.iter_chunks()]


# --------------------------------------------------------------- collections


async def test_conversations_go_to_their_own_collection(tmp_path: Path, knowledge: Path) -> None:
    ingestor = make(tmp_path, knowledge)
    report = await ingestor.ingest()

    assert report.added == 2
    assert ingestor.store.sources() == {"sessions/up-games/fire.md"}
    assert ingestor.conversation_store is not None
    assert ingestor.conversation_store.sources() == {"conversations/2025-07-10_2200-repl.md"}

    search = KnowledgeSearch(ingestor.store, ingestor.embedder)
    hits = await search.search("heron standing in the shallow water", k=5)
    assert not any("heron" in hit.text for hit in hits)


async def test_without_a_conversation_store_everything_stays_in_one(
    tmp_path: Path, knowledge: Path
) -> None:
    ingestor = make(tmp_path, knowledge, conversations=False)
    await ingestor.ingest()
    assert ingestor.store.sources() == {
        "sessions/up-games/fire.md",
        "conversations/2025-07-10_2200-repl.md",
    }


async def test_conversations_in_the_old_index_are_migrated(tmp_path: Path, knowledge: Path) -> None:
    await make(tmp_path, knowledge, conversations=False).ingest()

    ingestor = make(tmp_path, knowledge)
    report = await ingestor.ingest()

    assert report.migrated == 1
    assert report.skipped == 1
    assert ingestor.store.sources() == {"sessions/up-games/fire.md"}
    assert ingestor.conversation_store is not None
    assert ingestor.conversation_store.sources() == {"conversations/2025-07-10_2200-repl.md"}

    again = await ingestor.ingest()
    assert (again.migrated, again.skipped, again.updated, again.added) == (0, 2, 0, 0)


async def test_stale_sources_are_removed_from_both_stores(tmp_path: Path, knowledge: Path) -> None:
    ingestor = make(tmp_path, knowledge)
    await ingestor.ingest()
    (knowledge / "conversations" / "2025-07-10_2200-repl.md").unlink()
    (knowledge / "sessions" / "up-games" / "fire.md").unlink()

    report = await ingestor.ingest()

    assert report.removed == 2
    assert ingestor.store.count() == 0
    assert ingestor.conversation_store is not None
    assert ingestor.conversation_store.count() == 0
    assert json.loads(ingestor.manifest_path.read_text(encoding="utf-8")) == {}


async def test_incremental_ingest_uses_the_conversation_collection(
    tmp_path: Path, knowledge: Path
) -> None:
    settings = Settings(
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
        knowledge_dir=knowledge,
        data_dir=tmp_path / "data",
        chunk_max_words=50,
        chunk_overlap_words=10,
    )
    store = ChromaStore(settings.chroma_dir)
    report = await incremental_ingest(store, HashEmbedder(), settings)

    assert report is not None and report.added == 2
    assert store.sources() == {"sessions/up-games/fire.md"}
    assert store.sibling(CONVERSATIONS_COLLECTION).sources() == {
        "conversations/2025-07-10_2200-repl.md"
    }


# ------------------------------------------------------------- what is read


async def test_generated_and_raw_material_is_not_indexed(tmp_path: Path, knowledge: Path) -> None:
    for relative in (
        "CURRENT.md",
        "INDEX.md",
        "README.md",
        "raw/up-games/original.txt",
        "inbox/new.md",
        "eval/gold.md",
        "sessions/up-games/raw/nested.md",
    ):
        path = knowledge / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(long_doc(40), encoding="utf-8")

    ingestor = make(tmp_path, knowledge)
    await ingestor.ingest()

    indexed = ingestor.store.sources()
    assert ingestor.conversation_store is not None
    indexed |= ingestor.conversation_store.sources()
    assert indexed == {"sessions/up-games/fire.md", "conversations/2025-07-10_2200-repl.md"}


# ----------------------------------------------------------- index version


async def test_the_digest_includes_the_index_version(
    tmp_path: Path, knowledge: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ingestor = make(tmp_path, knowledge)
    await ingestor.ingest()
    manifest = json.loads(ingestor.manifest_path.read_text(encoding="utf-8"))
    raw = (knowledge / "sessions" / "up-games" / "fire.md").read_bytes()
    source = "sessions/up-games/fire.md"
    assert manifest[source] == ingestor.digest(raw, source)

    monkeypatch.setattr(ingest_module, "INDEX_VERSION", "999")
    report = await ingestor.ingest()

    assert (report.updated, report.skipped) == (2, 0)
    assert ingestor.store.sources() == {"sessions/up-games/fire.md"}
    again = await ingestor.ingest()
    assert again.skipped == 2


# ------------------------------------------------------------ embedding


async def test_chunks_are_embedded_with_their_context_in_batches(
    tmp_path: Path, knowledge: Path
) -> None:
    (knowledge / "sessions" / "up-games" / "long.md").write_text(long_doc(), encoding="utf-8")
    embedder = CountingEmbedder()
    ingestor = make(
        tmp_path, knowledge, embedder=embedder, max_words=100, overlap_words=10, batch_size=3
    )
    await ingestor.ingest()

    assert all(len(call) <= 3 for call in embedder.calls)
    assert any(
        text.startswith("Fire Circle — 2025-07-10 — UP Games")
        for call in embedder.calls
        for text in call
    )
    stored = [hit.text for hit in ingestor.store.iter_chunks()]
    assert stored and not any(text.startswith("Fire Circle —") for text in stored)
    long_chunks = [hit for hit in ingestor.store.iter_chunks() if hit.source.endswith("long.md")]
    assert len(long_chunks) > 3


async def test_progress_is_reported_per_indexed_file(tmp_path: Path, knowledge: Path) -> None:
    seen: list[tuple[int, int, str, int]] = []
    ingestor = make(tmp_path, knowledge, progress=lambda *args: seen.append(args))
    await ingestor.ingest()

    assert [(i, n, source) for i, n, source, _ in seen] == [
        (1, 2, "conversations/2025-07-10_2200-repl.md"),
        (2, 2, "sessions/up-games/fire.md"),
    ]
    assert all(chunks >= 1 for *_, chunks in seen)

    seen.clear()
    await ingestor.ingest()
    assert seen == []


# ----------------------------------------------------------- resumability


async def test_an_interrupted_run_resumes_without_doubling(tmp_path: Path, knowledge: Path) -> None:
    (knowledge / "sessions" / "up-games" / "long.md").write_text(long_doc(), encoding="utf-8")
    kwargs = {"max_words": 100, "overlap_words": 10, "batch_size": 2}

    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    clean = make(clean_dir, knowledge, **kwargs)
    await clean.ingest()
    expected = sorted(all_ids(clean.store))

    # Abort in the middle of the long file, after some of its batches were written.
    broken = make(tmp_path, knowledge, embedder=CountingEmbedder(fail_on=5), **kwargs)
    with pytest.raises(KeyboardInterrupt):
        await broken.ingest()
    assert 0 < sum(hit.source.endswith("long.md") for hit in broken.store.iter_chunks())
    manifest = json.loads(broken.manifest_path.read_text(encoding="utf-8"))
    assert "sessions/up-games/long.md" not in manifest
    assert not list(tmp_path.glob("*.tmp"))

    resumed = make(tmp_path, knowledge, **kwargs)
    report = await resumed.ingest()

    assert report.skipped == 2  # both short files finished before the abort
    assert report.added == 1
    assert sorted(all_ids(resumed.store)) == expected
    assert len(all_ids(resumed.store)) == len(set(all_ids(resumed.store)))


async def test_an_interrupted_reindex_is_not_mistaken_for_done(
    tmp_path: Path, knowledge: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (knowledge / "sessions" / "up-games" / "long.md").write_text(long_doc(), encoding="utf-8")
    kwargs = {"max_words": 100, "overlap_words": 10, "batch_size": 2}
    await make(tmp_path, knowledge, **kwargs).ingest()
    expected = sorted(all_ids(make(tmp_path, knowledge, **kwargs).store))

    monkeypatch.setattr(ingest_module, "INDEX_VERSION", "999")
    broken = make(tmp_path, knowledge, embedder=CountingEmbedder(fail_on=5), **kwargs)
    with pytest.raises(KeyboardInterrupt):
        await broken.ingest()

    resumed = make(tmp_path, knowledge, **kwargs)
    report = await resumed.ingest()
    assert report.skipped == 2
    assert report.added + report.updated == 1  # its entry was dropped before re-indexing
    assert sorted(all_ids(resumed.store)) == expected


# ------------------------------------------------------------ only / limit


async def test_only_and_limit_restrict_the_run(tmp_path: Path, knowledge: Path) -> None:
    ingestor = make(tmp_path, knowledge)
    report = await ingestor.ingest(only="sessions/")
    assert report.added == 1
    assert ingestor.conversation_store is not None
    assert ingestor.conversation_store.count() == 0

    (knowledge / "sessions" / "up-games" / "b.md").write_text(long_doc(40), encoding="utf-8")
    (knowledge / "sessions" / "up-games" / "c.md").write_text(long_doc(40), encoding="utf-8")
    limited = await ingestor.ingest(limit=1)
    assert limited.added == 1
    assert limited.removed == 0

    rest = await ingestor.ingest()
    assert rest.added == 2
    assert ingestor.store.sources() == {
        "sessions/up-games/fire.md",
        "sessions/up-games/b.md",
        "sessions/up-games/c.md",
    }


async def test_reset_with_only_leaves_other_sources_alone(tmp_path: Path, knowledge: Path) -> None:
    ingestor = make(tmp_path, knowledge)
    await ingestor.ingest()
    report = await ingestor.ingest(reset=True, only="sessions/")
    assert (report.added, report.skipped) == (1, 0)
    assert ingestor.conversation_store is not None
    assert ingestor.conversation_store.count() > 0


# ------------------------------------------------------------------ status


async def test_status_counts_by_kind_and_event(tmp_path: Path, knowledge: Path) -> None:
    ingestor = make(tmp_path, knowledge)
    await ingestor.ingest()

    status = ingestor.status()
    assert status["by_kind"]["session"]["sources"] == 1  # type: ignore[index]
    assert status["by_kind"]["conversation"]["sources"] == 1  # type: ignore[index]
    assert status["by_event"]["UP Games"]["sources"] == 1  # type: ignore[index]
    assert "sources" not in status
    assert status["conversation_chunks"] == ingestor.conversation_store.count()  # type: ignore[union-attr]

    listed = ingestor.status(sources=True)
    assert listed["sources"] == [
        "conversations/2025-07-10_2200-repl.md",
        "sessions/up-games/fire.md",
    ]


# --------------------------------------------------------------------- CLI


def cli_settings(tmp_path: Path, knowledge: Path) -> Settings:
    return Settings(
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
        knowledge_dir=knowledge,
        data_dir=tmp_path / "data",
    )


def test_cli_ingest_prints_progress_and_survives_a_broken_overview(
    tmp_path: Path,
    knowledge: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = cli_settings(tmp_path, knowledge)
    monkeypatch.setattr(ingest_module, "get_settings", lambda: settings)

    def broken(_settings: Settings) -> None:
        raise RuntimeError("no overview today")

    monkeypatch.setitem(
        __import__("sys").modules,
        "gaia.rag.overview",
        types.SimpleNamespace(build_overview=broken),
    )
    with caplog.at_level(logging.WARNING, logger="gaia.rag.ingest"):
        assert ingest_module.main(["ingest", "--overview"]) == 0

    out = capsys.readouterr()
    assert "[1/2] conversations/2025-07-10_2200-repl.md (" in out.err
    assert "[2/2] sessions/up-games/fire.md (" in out.err
    assert json.loads(out.out)["added"] == 2
    assert "overview build failed" in caplog.text

    assert ingest_module.main(["status", "--sources"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["sources"] == [
        "conversations/2025-07-10_2200-repl.md",
        "sessions/up-games/fire.md",
    ]


# ------------------------------------------------------- search wiring


def test_build_from_settings_wires_the_search_settings(tmp_path: Path) -> None:
    settings = Settings(
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
        knowledge_dir=tmp_path / "knowledge",
        data_dir=tmp_path / "data",
        query_translation=False,
        search_min_similarity=0.4,
        search_recency_weight=0.2,
        search_recency_halflife_days=100.0,
    )
    _store, _embedder, search = build_from_settings(settings)
    assert search.hybrid is True
    assert search.min_similarity == 0.0  # meaningless for the hash embedder
    assert search.recency_weight == 0.2
    assert search.recency_halflife_days == 100.0
    assert search.conversation_store is None

    searchable = settings.model_copy(update={"conversations_searchable": True})
    _store, _embedder, search = build_from_settings(searchable)
    assert search.conversation_store is not None
    assert search.conversation_store.collection_name == CONVERSATIONS_COLLECTION


def test_build_from_settings_keeps_the_threshold_for_real_embedders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gaia.rag as rag

    class Real(HashEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.name = "local:test"

    monkeypatch.setattr(rag, "build_embedder", lambda _settings: Real())
    settings = Settings(
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
        query_translation=False,
        search_min_similarity=0.4,
    )
    _store, _embedder, search = build_from_settings(settings)
    assert search.min_similarity == 0.4
