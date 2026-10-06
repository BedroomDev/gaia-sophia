"""Incremental ingest behaviour: hashing, skipping, deleting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gaia.rag.embedder import HashEmbedder
from gaia.rag.ingest import Ingestor
from gaia.rag.store import ChromaStore

DOC_A = """---
title: Ocean
tags: [water]
---

# Ocean

The tide came in while we were still setting up.
"""

DOC_B = """# Fire

Nobody blew the flame out. It seemed rude.
"""


@pytest.fixture
def ingestor(tmp_path: Path) -> Ingestor:
    knowledge_dir = tmp_path / "knowledge"
    (knowledge_dir / "nested").mkdir(parents=True)
    (knowledge_dir / "ocean.md").write_text(DOC_A, encoding="utf-8")
    (knowledge_dir / "nested" / "fire.txt").write_text(DOC_B, encoding="utf-8")
    return Ingestor(
        ChromaStore(tmp_path / "chroma"),
        HashEmbedder(),
        knowledge_dir,
        tmp_path / "ingest_manifest.json",
    )


async def test_first_run_adds_everything(ingestor: Ingestor) -> None:
    report = await ingestor.ingest()
    assert (report.added, report.updated, report.skipped, report.removed) == (2, 0, 0, 0)
    assert report.chunks >= 2
    assert ingestor.store.sources() == {"ocean.md", "nested/fire.txt"}
    manifest = json.loads(ingestor.manifest_path.read_text(encoding="utf-8"))
    assert set(manifest) == {"ocean.md", "nested/fire.txt"}


async def test_second_run_skips_unchanged_files(ingestor: Ingestor) -> None:
    await ingestor.ingest()
    chunks_before = ingestor.store.count()
    report = await ingestor.ingest()
    assert (report.added, report.updated, report.skipped, report.removed) == (0, 0, 2, 0)
    assert report.chunks == 0
    assert ingestor.store.count() == chunks_before


async def test_changed_file_is_updated(ingestor: Ingestor) -> None:
    await ingestor.ingest()
    (ingestor.knowledge_dir / "ocean.md").write_text(
        DOC_A + "\n## Later\n\nThe plankton bloomed.\n", encoding="utf-8"
    )
    report = await ingestor.ingest()
    assert (report.added, report.updated, report.skipped) == (0, 1, 1)
    assert ingestor.store.sources() == {"ocean.md", "nested/fire.txt"}


async def test_deleted_file_is_removed_from_the_store(ingestor: Ingestor) -> None:
    await ingestor.ingest()
    (ingestor.knowledge_dir / "nested" / "fire.txt").unlink()
    report = await ingestor.ingest()
    assert (report.added, report.updated, report.skipped, report.removed) == (0, 0, 1, 1)
    assert ingestor.store.sources() == {"ocean.md"}
    manifest = json.loads(ingestor.manifest_path.read_text(encoding="utf-8"))
    assert set(manifest) == {"ocean.md"}


async def test_reset_reindexes_everything(ingestor: Ingestor) -> None:
    await ingestor.ingest()
    report = await ingestor.ingest(reset=True)
    assert (report.added, report.updated, report.skipped, report.removed) == (2, 0, 0, 0)
    assert ingestor.store.sources() == {"ocean.md", "nested/fire.txt"}


async def test_readme_and_dotfiles_are_not_ingested(ingestor: Ingestor) -> None:
    (ingestor.knowledge_dir / "README.md").write_text(
        "# How to write knowledge\n", encoding="utf-8"
    )
    (ingestor.knowledge_dir / ".hidden.md").write_text("# Hidden\n", encoding="utf-8")
    report = await ingestor.ingest()
    assert report.added == 2
    assert ingestor.store.sources() == {"ocean.md", "nested/fire.txt"}


async def test_status_reports_what_is_indexed(ingestor: Ingestor) -> None:
    await ingestor.ingest()
    status = ingestor.status()
    assert status["files"] == 2
    assert status["manifest_entries"] == 2
    assert status["chunks"] == ingestor.store.count()
    assert status["embedder"] == "hash-64"
