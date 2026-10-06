"""Ingest the knowledge directory into the vector store.

Files are hashed into a JSON manifest so unchanged documents are skipped on
subsequent runs; changed documents are re-chunked and files that disappeared
from disk are dropped from the store.  Exposed as the ``gaia-ingest`` CLI.

Scale and safety:

* The digest covers :data:`INDEX_VERSION`, so changing how chunks are built or
  embedded re-indexes everything on the next run, once.
* The manifest is written atomically after every file and a document's entry
  is dropped *before* it is re-indexed, so an interrupted run simply resumes:
  nothing half-indexed is ever mistaken for done, and since a source is always
  deleted before it is written, a restart never doubles the index.
* Visitor conversations (``kind == "conversation"``) go to a separate
  collection when a ``conversation_store`` is given; conversations still
  sitting in the main store from an older index are moved over.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import logging
import os
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from gaia.config import Settings, get_settings
from gaia.rag import build_from_settings
from gaia.rag.chunker import Chunk, chunk_text, parse_front_matter
from gaia.rag.embedder import Embedder
from gaia.rag.schema import KIND_CONVERSATION, normalise_meta
from gaia.rag.store import CONVERSATIONS_COLLECTION, ChromaStore

logger = logging.getLogger(__name__)

SUFFIXES = {".md", ".txt"}
MANIFEST_NAME = "ingest_manifest.json"
#: Part of every file digest; bump it to re-index everything once.
INDEX_VERSION = "2"
#: Top-level files that describe the knowledge rather than being knowledge.
SKIP_FILES = {"README.md", "CURRENT.md", "INDEX.md"}
#: Folders (anywhere below the knowledge dir) that are never indexed.
SKIP_DIRS = {"raw", "inbox", "eval"}

#: ``progress(i, n, source, chunks)`` — file ``i`` of ``n`` was just indexed.
Progress = Callable[[int, int, str, int], None]


class IngestReport(BaseModel):
    """Outcome of one ingest run."""

    added: int = 0
    updated: int = 0
    skipped: int = 0
    removed: int = 0
    chunks: int = 0
    migrated: int = 0


def manifest_path_for(settings: Settings) -> Path:
    """Return the manifest location derived from ``settings.chroma_dir``."""
    return settings.chroma_dir.parent / MANIFEST_NAME


def file_digest(raw: bytes) -> str:
    """Digest of a document's bytes, salted with :data:`INDEX_VERSION`."""
    return hashlib.sha256(INDEX_VERSION.encode() + raw).hexdigest()


class Ingestor:
    """Walks ``knowledge_dir`` and keeps the store(s) in sync with it."""

    def __init__(
        self,
        store: ChromaStore,
        embedder: Embedder,
        knowledge_dir: Path | str,
        manifest_path: Path | str,
        *,
        conversation_store: ChromaStore | None = None,
        max_words: int = 400,
        overlap_words: int = 60,
        batch_size: int = 64,
        progress: Progress | None = None,
    ) -> None:
        self.store = store
        self.conversation_store = conversation_store
        self.embedder = embedder
        self.knowledge_dir = Path(knowledge_dir)
        self.manifest_path = Path(manifest_path)
        self.max_words = max_words
        self.overlap_words = overlap_words
        self.batch_size = max(1, int(batch_size))
        self.progress = progress

    @property
    def _stores(self) -> list[ChromaStore]:
        stores = [self.store]
        if self.conversation_store is not None:
            stores.append(self.conversation_store)
        return stores

    # ------------------------------------------------------------------ files

    def iter_files(self) -> list[Path]:
        """Return the ingestable documents below ``knowledge_dir``, sorted."""
        if not self.knowledge_dir.is_dir():
            logger.warning("knowledge dir %s does not exist", self.knowledge_dir)
            return []
        files: list[Path] = []
        for path in sorted(self.knowledge_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUFFIXES:
                continue
            relative = path.relative_to(self.knowledge_dir)
            if any(part.startswith(".") for part in relative.parts):
                continue
            if any(part in SKIP_DIRS for part in relative.parts[:-1]):
                continue  # originals, the unsorted inbox and eval sets
            if relative.as_posix() in SKIP_FILES:
                continue  # documentation and generated overviews are not knowledge
            files.append(path)
        return files

    def _relpath(self, path: Path) -> str:
        return path.relative_to(self.knowledge_dir).as_posix()

    # --------------------------------------------------------------- manifest

    def load_manifest(self) -> dict[str, str]:
        """Read the ``{relpath: sha256}`` manifest, tolerating a missing file."""
        if not self.manifest_path.is_file():
            return {}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("unreadable manifest %s — starting fresh", self.manifest_path)
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(key): str(value) for key, value in data.items()}

    def save_manifest(self, manifest: dict[str, str]) -> None:
        """Persist the manifest atomically (temp file + ``os.replace``)."""
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_name(self.manifest_path.name + ".tmp")
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    # ---------------------------------------------------------------- ingest

    async def ingest(
        self, reset: bool = False, only: str | None = None, limit: int | None = None
    ) -> IngestReport:
        """Synchronise the store(s) with the knowledge directory.

        ``only`` restricts the run (including ``reset`` and stale removal) to
        sources starting with that prefix; ``limit`` caps how many documents
        are (re-)indexed in this run — the rest follow on the next one.
        """
        report = IngestReport()
        prefix = (only or "").strip().removeprefix("./")

        def in_scope(source: str) -> bool:
            return not prefix or source.startswith(prefix)

        manifest = self.load_manifest()
        if reset:
            for store in self._stores:
                for source in store.sources():
                    if in_scope(source):
                        store.delete_by_source(source)
            manifest = {key: value for key, value in manifest.items() if not in_scope(key)}
            self.save_manifest(manifest)
            logger.info("reset: cleared %s", prefix or self.store.persist_dir)

        main_sources = self.store.sources()
        conv_sources = (
            self.conversation_store.sources() if self.conversation_store is not None else set()
        )
        files = [path for path in self.iter_files() if in_scope(self._relpath(path))]
        total = len(files)
        seen: set[str] = set()
        indexed = 0
        for position, path in enumerate(files, start=1):
            relative = self._relpath(path)
            seen.add(relative)
            if limit is not None and indexed >= limit:
                continue
            try:
                raw = path.read_bytes()
            except OSError:
                logger.exception("cannot read %s — skipping", path)
                continue
            digest = file_digest(raw)
            text = raw.decode("utf-8", errors="replace")
            migrating = False
            if manifest.get(relative) == digest:
                in_main = relative in main_sources
                in_conv = relative in conv_sources
                if in_conv and not in_main:
                    report.skipped += 1
                    continue
                if in_main and not in_conv:
                    if not self._is_conversation(relative, text):
                        report.skipped += 1
                        continue
                    migrating = True  # an old index kept this conversation with the knowledge
            is_new = relative not in manifest
            if not is_new:
                # Forget the old digest first: an interrupted re-index must not look done.
                manifest.pop(relative, None)
                self.save_manifest(manifest)
            count = await self._index(relative, text)
            indexed += 1
            report.chunks += count
            manifest[relative] = digest
            self.save_manifest(manifest)
            if migrating:
                report.migrated += 1
            elif is_new:
                report.added += 1
            else:
                report.updated += 1
            if self.progress is not None:
                self.progress(position, total, relative, count)

        stale = {
            source
            for source in (set(manifest) | main_sources | conv_sources)
            if in_scope(source) and source not in seen
        }
        for source in sorted(stale):
            for store in self._stores:
                store.delete_by_source(source)
            manifest.pop(source, None)
            report.removed += 1
            logger.info("removed %s from the knowledge store", source)
        self.save_manifest(manifest)

        logger.info("ingest done: %s", report.model_dump())
        return report

    def _is_conversation(self, source: str, text: str) -> bool:
        """Whether ``source`` belongs in the conversation collection."""
        if self.conversation_store is None:
            return False
        front, _ = parse_front_matter(text)
        return normalise_meta(front, source).get("kind") == KIND_CONVERSATION

    def _target(self, chunks: list[Chunk]) -> ChromaStore:
        if (
            self.conversation_store is not None
            and chunks
            and chunks[0].meta.get("kind") == KIND_CONVERSATION
        ):
            return self.conversation_store
        return self.store

    async def _index(self, source: str, text: str) -> int:
        """Re-chunk, embed and upsert one document; returns the chunk count."""
        for store in self._stores:
            store.delete_by_source(source)
        chunks = chunk_text(
            text, source=source, max_words=self.max_words, overlap_words=self.overlap_words
        )
        if not chunks:
            logger.warning("no chunks produced for %s", source)
            return 0
        target = self._target(chunks)
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            embeddings = await self.embedder.embed([chunk.embedding_text() for chunk in batch])
            target.upsert(batch, embeddings)
        logger.info("indexed %s (%d chunks) into %s", source, len(chunks), target.collection_name)
        return len(chunks)

    # ---------------------------------------------------------------- status

    def status(self, sources: bool = False) -> dict[str, object]:
        """Summarise what is on disk and in the store(s), counted by kind and event."""
        files = self.iter_files()
        manifest = self.load_manifest()
        kind_chunks: Counter[str] = Counter()
        event_chunks: Counter[str] = Counter()
        kind_sources: dict[str, set[str]] = {}
        event_sources: dict[str, set[str]] = {}
        all_sources: set[str] = set()
        for store in self._stores:
            for hit in store.iter_chunks():
                kind = str(hit.meta.get("kind") or "unknown")
                event = str(hit.meta.get("event") or "") or "(none)"
                kind_chunks[kind] += 1
                event_chunks[event] += 1
                kind_sources.setdefault(kind, set()).add(hit.source)
                event_sources.setdefault(event, set()).add(hit.source)
                all_sources.add(hit.source)
        by_kind = {
            key: {"sources": len(kind_sources[key]), "chunks": kind_chunks[key]}
            for key in sorted(kind_chunks)
        }
        by_event = {
            key: {"sources": len(event_sources[key]), "chunks": event_chunks[key]}
            for key in sorted(event_chunks)
        }
        result: dict[str, object] = {
            "knowledge_dir": str(self.knowledge_dir),
            "files": len(files),
            "manifest_entries": len(manifest),
            "index_version": INDEX_VERSION,
            "chunks": self.store.count(),
            "conversation_chunks": (
                self.conversation_store.count() if self.conversation_store is not None else 0
            ),
            "by_kind": by_kind,
            "by_event": by_event,
            "embedder": self.embedder.name,
            "dim": self.embedder.dim,
            "persist_dir": str(self.store.persist_dir),
            "manifest_path": str(self.manifest_path),
        }
        if sources:
            result["sources"] = sorted(all_sources)
        return result


def _conversation_store_for(store: Any) -> ChromaStore | None:
    """The conversation collection next to ``store``, if it can have one."""
    sibling = getattr(store, "sibling", None)
    if sibling is None:
        return None
    return sibling(CONVERSATIONS_COLLECTION)


def build_ingestor(settings: Settings, progress: Progress | None = None) -> Ingestor:
    """Build an :class:`Ingestor` from ``settings``."""
    store, embedder, _ = build_from_settings(settings)
    return Ingestor(
        store,
        embedder,
        settings.knowledge_dir,
        manifest_path_for(settings),
        conversation_store=_conversation_store_for(store),
        max_words=settings.chunk_max_words,
        overlap_words=settings.chunk_overlap_words,
        batch_size=settings.embed_batch_size,
        progress=progress,
    )


async def incremental_ingest(
    store: ChromaStore, embedder: Embedder, settings: Settings
) -> IngestReport | None:
    """Fold whatever is new on disk into the store; never raises.

    Called after a conversation is written to the knowledge directory — from the
    ElevenLabs webhook and from the text REPL.  Conversations land in their own
    collection, apart from the knowledge Gaia remembers from.
    """
    try:
        ingestor = Ingestor(
            store,
            embedder,
            settings.knowledge_dir,
            manifest_path_for(settings),
            conversation_store=_conversation_store_for(store),
            max_words=settings.chunk_max_words,
            overlap_words=settings.chunk_overlap_words,
            batch_size=settings.embed_batch_size,
        )
        report = await ingestor.ingest()
    except Exception:
        logger.exception("incremental ingest failed")
        return None
    logger.info("incremental ingest: %s", report.model_dump())
    return report


def _print_progress(position: int, total: int, source: str, chunks: int) -> None:
    print(f"[{position}/{total}] {source} ({chunks})", file=sys.stderr, flush=True)


def _build_overview(settings: Settings) -> None:
    """Refresh ``CURRENT.md``/``INDEX.md``; failures only warn."""
    try:
        from gaia.rag.overview import build_overview

        result = build_overview(settings)
        if inspect.isawaitable(result):
            result = asyncio.run(result)
    except ImportError:
        logger.warning("overview unavailable (gaia.rag.overview missing) — skipped")
        return
    except Exception:
        logger.warning("overview build failed — skipped", exc_info=True)
        return
    dump = getattr(result, "model_dump", None)
    print(json.dumps(dump() if callable(dump) else str(result), indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    """``gaia-ingest`` entry point."""
    parser = argparse.ArgumentParser(prog="gaia-ingest", description="Gaia knowledge ingestion")
    subparsers = parser.add_subparsers(dest="command", required=True)
    ingest_parser = subparsers.add_parser("ingest", help="ingest new and changed documents")
    ingest_parser.add_argument(
        "--reset", action="store_true", help="drop the existing index and re-ingest everything"
    )
    ingest_parser.add_argument(
        "--only",
        metavar="PREFIX",
        default=None,
        help="only touch sources whose path below knowledge/ starts with PREFIX",
    )
    ingest_parser.add_argument(
        "--limit",
        metavar="N",
        type=int,
        default=None,
        help="index at most N new or changed documents in this run",
    )
    ingest_parser.add_argument(
        "--overview",
        action="store_true",
        help="rebuild knowledge/CURRENT.md and INDEX.md afterwards",
    )
    status_parser = subparsers.add_parser("status", help="show what is indexed")
    status_parser.add_argument(
        "--sources", action="store_true", help="also list every indexed source"
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(), format="%(levelname)s %(name)s: %(message)s"
    )

    if args.command == "status":
        ingestor = build_ingestor(settings)
        print(json.dumps(ingestor.status(sources=args.sources), indent=2))
        return 0

    ingestor = build_ingestor(settings, progress=_print_progress)
    report = asyncio.run(ingestor.ingest(reset=args.reset, only=args.only, limit=args.limit))
    print(json.dumps(report.model_dump(), indent=2))
    if args.overview:
        _build_overview(settings)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
