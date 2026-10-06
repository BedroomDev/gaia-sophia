"""Ingest regressions: folder defaults, salted digests, dimensions, stubs, the lock."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

import pytest

from gaia.config import Settings
from gaia.rag import ingest as ingest_module
from gaia.rag.chunker import Chunk
from gaia.rag.embedder import HashEmbedder
from gaia.rag.ingest import (
    EMPTY_MARK,
    LOCK_NAME,
    DimensionMismatch,
    IngestBusy,
    Ingestor,
    incremental_ingest,
)
from gaia.rag.store import CONVERSATIONS_COLLECTION, ChromaStore

BARE_SESSION = """# Night Song

## Opening

Phil spoke about the kingfisher that waited by the river every morning of the camp.
"""

STUB = "# Only a title\n"


@pytest.fixture
def knowledge(tmp_path: Path) -> Path:
    root = tmp_path / "knowledge"
    (root / "sessions" / "up-games").mkdir(parents=True)
    (root / "sessions" / "up-games" / "_meta.yaml").write_text(
        "event: UP Games 2025\nlocation: Lake Camp\n", encoding="utf-8"
    )
    (root / "sessions" / "up-games" / "night.md").write_text(BARE_SESSION, encoding="utf-8")
    return root


def make(
    tmp_path: Path,
    knowledge: Path,
    *,
    embedder: HashEmbedder | None = None,
    **kwargs: object,
) -> Ingestor:
    store = ChromaStore(tmp_path / "chroma")
    return Ingestor(
        store,
        embedder or HashEmbedder(),
        knowledge,
        tmp_path / "ingest_manifest.json",
        conversation_store=store.sibling(CONVERSATIONS_COLLECTION),
        **kwargs,  # type: ignore[arg-type]
    )


def manifest_of(ingestor: Ingestor) -> dict[str, str]:
    return json.loads(ingestor.manifest_path.read_text(encoding="utf-8"))


# ------------------------------------------------------------ B9: defaults


async def test_folder_defaults_reach_the_chunks_and_changes_reindex(
    tmp_path: Path, knowledge: Path
) -> None:
    ingestor = make(tmp_path, knowledge)
    await ingestor.ingest()
    metas = [hit.meta for hit in ingestor.store.iter_chunks()]
    assert metas and all(meta["event"] == "UP Games 2025" for meta in metas)
    assert all(meta["location"] == "Lake Camp" for meta in metas)
    assert ingestor.status()["by_event"]["UP Games 2025"]["sources"] == 1  # type: ignore[index]

    (knowledge / "sessions" / "up-games" / "_meta.yaml").write_text(
        "event: UP Games 2026\n", encoding="utf-8"
    )
    report = await ingestor.ingest()
    assert (report.updated, report.skipped) == (1, 0)
    assert {hit.meta["event"] for hit in ingestor.store.iter_chunks()} == {"UP Games 2026"}


async def test_front_matter_beats_folder_defaults(tmp_path: Path, knowledge: Path) -> None:
    (knowledge / "sessions" / "up-games" / "night.md").write_text(
        "---\nevent: Own Event\nlocation: ''\n---\n\n" + BARE_SESSION, encoding="utf-8"
    )
    ingestor = make(tmp_path, knowledge)
    await ingestor.ingest()
    metas = [hit.meta for hit in ingestor.store.iter_chunks()]
    assert {meta["event"] for meta in metas} == {"Own Event"}
    assert {meta["location"] for meta in metas} == {"Lake Camp"}


async def test_the_misc_folder_is_no_event(tmp_path: Path, knowledge: Path) -> None:
    (knowledge / "sessions" / "misc").mkdir()
    (knowledge / "sessions" / "misc" / "loose.md").write_text(BARE_SESSION, encoding="utf-8")
    ingestor = make(tmp_path, knowledge)
    await ingestor.ingest()

    loose = [hit for hit in ingestor.store.iter_chunks() if hit.source.endswith("loose.md")]
    assert loose and all(not hit.meta.get("event") for hit in loose)
    assert ingestor._defaults("sessions/misc/loose.md") == {}
    assert ingestor._defaults("notes/other.md") == {}


# --------------------------------------------------------------- B10: salt


async def test_changed_chunk_settings_reindex_without_reset(
    tmp_path: Path, knowledge: Path
) -> None:
    first = make(tmp_path, knowledge, max_words=400, overlap_words=60)
    await first.ingest()
    assert (await first.ingest()).skipped == 1

    second = make(tmp_path, knowledge, max_words=120, overlap_words=20)
    assert second.salt != first.salt
    assert second.salt.startswith(f"{ingest_module.INDEX_VERSION}|120|20|hash-64|")
    report = await second.ingest()
    assert (report.updated, report.skipped) == (1, 0)
    assert second.status()["index_salt"] == second.salt


async def test_max_seq_length_of_the_embedder_is_part_of_the_salt(
    tmp_path: Path, knowledge: Path
) -> None:
    class Windowed(HashEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.max_seq_length = 256

    plain = make(tmp_path, knowledge)
    windowed = make(tmp_path, knowledge, embedder=Windowed())
    assert plain.salt.endswith("|0")
    assert windowed.salt.endswith("|256")


async def test_a_different_dimension_is_refused_before_anything_changes(
    tmp_path: Path, knowledge: Path
) -> None:
    await make(tmp_path, knowledge, embedder=HashEmbedder(64)).ingest()
    (knowledge / "sessions" / "up-games" / "night.md").write_text(
        BARE_SESSION + "\nA new paragraph about the heron at dawn by the water.\n",
        encoding="utf-8",
    )
    before = manifest_of(make(tmp_path, knowledge))

    smaller = make(tmp_path, knowledge, embedder=HashEmbedder(32))
    ids = [hit.id for hit in smaller.store.iter_chunks()]
    revision = smaller.store.revision
    with pytest.raises(DimensionMismatch) as caught:
        await smaller.ingest()
    message = str(caught.value)
    assert "32" in message and "64" in message and "gaia-ingest ingest --reset" in message
    assert manifest_of(smaller) == before
    assert [hit.id for hit in smaller.store.iter_chunks()] == ids
    assert smaller.store.revision == revision
    assert smaller.store.dimension() == 64

    with pytest.raises(DimensionMismatch):
        await smaller.ingest(reset=True, only="sessions/")
    assert [hit.id for hit in smaller.store.iter_chunks()] == ids

    report = await smaller.ingest(reset=True)
    assert report.added == 1
    assert smaller.store.dimension() == 32
    assert (await smaller.ingest()).skipped == 1


async def test_a_reset_with_the_same_dimension_keeps_the_collection(
    tmp_path: Path, knowledge: Path
) -> None:
    ingestor = make(tmp_path, knowledge)
    await ingestor.ingest()
    collection = ingestor.store._collection
    await ingestor.ingest(reset=True)
    assert ingestor.store._collection is collection


# -------------------------------------------------------------- B11: stubs


async def test_stubs_are_skipped_while_unchanged(tmp_path: Path, knowledge: Path) -> None:
    (knowledge / "sessions" / "up-games" / "stub.md").write_text(STUB, encoding="utf-8")
    ingestor = make(tmp_path, knowledge)
    first = await ingestor.ingest()
    assert first.added == 2
    raw = STUB.encode()
    source = "sessions/up-games/stub.md"
    assert manifest_of(ingestor)[source] == ingestor.digest(raw, source) + EMPTY_MARK

    revision = ingestor.store.revision
    conv_revision = ingestor.conversation_store.revision  # type: ignore[union-attr]
    for _ in range(2):
        report = await ingestor.ingest()
        assert (report.skipped, report.updated, report.added) == (2, 0, 0)
    assert ingestor.store.revision == revision
    assert ingestor.conversation_store.revision == conv_revision  # type: ignore[union-attr]

    (knowledge / "sessions" / "up-games" / "stub.md").write_text(
        STUB + "\nNow it has a real paragraph with enough words to count.\n", encoding="utf-8"
    )
    report = await ingestor.ingest()
    assert report.updated == 1
    assert not manifest_of(ingestor)[source].endswith(EMPTY_MARK)


async def test_a_source_in_both_collections_counts_as_migrated(
    tmp_path: Path, knowledge: Path
) -> None:
    ingestor = make(tmp_path, knowledge)
    await ingestor.ingest()
    source = "sessions/up-games/night.md"
    stray = list(ingestor.store.iter_chunks())
    assert ingestor.conversation_store is not None
    chunk = Chunk(text=stray[0].text, index=0, source=source, title="x", meta={})
    ingestor.conversation_store.upsert([chunk], [HashEmbedder().embed_one(chunk.text)])

    report = await ingestor.ingest()
    assert (report.migrated, report.updated) == (1, 0)
    assert ingestor.store.sources() == {source}
    assert ingestor.conversation_store.sources() == set()


# --------------------------------------------------------------- B14: lock


def hold_lock(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.write(fd, b"4242\n")
    return fd


async def test_a_held_lock_makes_ingest_busy(tmp_path: Path, knowledge: Path) -> None:
    ingestor = make(tmp_path, knowledge)
    fd = hold_lock(tmp_path / LOCK_NAME)
    try:
        with pytest.raises(IngestBusy) as caught:
            await ingestor.ingest()
        assert "4242" in str(caught.value)
        assert ingestor.store.count() == 0
        assert not ingestor.manifest_path.exists()

        waiting = make(tmp_path, knowledge, lock_wait_s=0.3)
        with pytest.raises(IngestBusy):
            await waiting.ingest()
    finally:
        os.close(fd)

    report = await ingestor.ingest()
    assert report.added == 1
    assert (tmp_path / LOCK_NAME).exists()
    assert (tmp_path / LOCK_NAME).read_text(encoding="utf-8").strip() == str(os.getpid())


async def test_incremental_ingest_skips_while_busy(tmp_path: Path, knowledge: Path) -> None:
    settings = Settings(
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
        knowledge_dir=knowledge,
        data_dir=tmp_path / "data",
    )
    store = ChromaStore(settings.chroma_dir)
    fd = hold_lock(tmp_path / LOCK_NAME)
    try:
        assert await incremental_ingest(store, HashEmbedder(), settings) is None
    finally:
        os.close(fd)
    assert store.count() == 0
    report = await incremental_ingest(store, HashEmbedder(), settings)
    assert report is not None and report.added == 1


async def test_an_orphaned_lock_file_does_not_block(tmp_path: Path, knowledge: Path) -> None:
    (tmp_path / LOCK_NAME).write_text("99999999\n", encoding="utf-8")
    report = await make(tmp_path, knowledge).ingest()
    assert report.added == 1


async def test_the_lock_is_released_after_an_abort(tmp_path: Path, knowledge: Path) -> None:
    class Exploding(HashEmbedder):
        async def embed(self, texts):  # type: ignore[no-untyped-def]
            raise KeyboardInterrupt("abort")

    with pytest.raises(KeyboardInterrupt):
        await make(tmp_path, knowledge, embedder=Exploding()).ingest()
    fd = hold_lock(tmp_path / LOCK_NAME)  # would raise if still held
    os.close(fd)


def test_cli_reports_busy_and_mismatch_on_stderr(
    tmp_path: Path,
    knowledge: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = Settings(
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
        knowledge_dir=knowledge,
        data_dir=tmp_path / "data",
    )
    monkeypatch.setattr(ingest_module, "get_settings", lambda: settings)
    monkeypatch.setattr(ingest_module, "CLI_LOCK_WAIT_S", 0.0)
    fd = hold_lock(tmp_path / LOCK_NAME)
    try:
        assert ingest_module.main(["ingest"]) == 1
    finally:
        os.close(fd)
    assert "another ingest is running" in capsys.readouterr().err

    async def refuse(self: Ingestor, **_kwargs: object) -> object:
        raise DimensionMismatch("index holds 64, embedder makes 32")

    monkeypatch.setattr(ingest_module.Ingestor, "ingest", refuse)
    assert ingest_module.main(["ingest"]) == 1
    assert "index holds 64" in capsys.readouterr().err
