"""Ingest the knowledge directory into the vector store.

Files are hashed into a JSON manifest so unchanged documents are skipped on
subsequent runs; changed documents are re-chunked and files that disappeared
from disk are dropped from the store.  Exposed as the ``gaia-ingest`` CLI.

Scale and safety:

* The digest is salted with :data:`INDEX_VERSION`, the chunk settings, the
  embedder (name and ``max_seq_length``) and the folder ``_meta.yaml``
  defaults, so changing how chunks are built or embedded re-indexes the
  affected documents on the next run, once — no ``--reset`` needed.
* An embedder whose vectors have a different dimension than the index is
  refused (:class:`DimensionMismatch`) before anything is touched; a full
  ``--reset`` recreates the collection for the new dimension instead.
* Documents that yield no chunks (stubs) are remembered as such in the
  manifest (digest + :data:`EMPTY_MARK`) and skipped while unchanged.
* Only one ingest runs at a time: ``ingest.lock`` next to the manifest is held
  with ``flock`` for the whole run (:class:`IngestBusy` otherwise).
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
import contextlib
import hashlib
import inspect
import json
import logging
import os
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from gaia.config import Settings, get_settings
from gaia.rag import build_from_settings
from gaia.rag.chunker import Chunk, chunk_text, parse_front_matter, with_defaults
from gaia.rag.embedder import Embedder
from gaia.rag.schema import (
    KIND_CONVERSATION,
    MISC_EVENT,
    SESSIONS_DIR,
    folder_defaults,
    normalise_meta,
)
from gaia.rag.store import CONVERSATIONS_COLLECTION, ChromaStore

try:
    import fcntl
except ImportError:  # pragma: no cover - not on POSIX
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

SUFFIXES = {".md", ".txt"}
MANIFEST_NAME = "ingest_manifest.json"
#: Part of every file digest; bump it to re-index everything once.
INDEX_VERSION = "3"
#: Appended to a manifest digest when the document produced no chunks.
EMPTY_MARK = "#0"
#: Lock file (next to the manifest) held while an ingest runs.
LOCK_NAME = "ingest.lock"
#: How often a waiting ingest retries the lock, in seconds.
LOCK_POLL_S = 0.25
#: How long the ``gaia-ingest`` CLI waits for a running ingest, in seconds.
CLI_LOCK_WAIT_S = 30.0
_PROBE_TEXT = "dimension probe"
#: Top-level files that describe the knowledge rather than being knowledge.
SKIP_FILES = {"README.md", "CURRENT.md", "INDEX.md"}
#: Folders (anywhere below the knowledge dir) that are never indexed.
SKIP_DIRS = {"raw", "inbox", "eval"}

#: ``progress(i, n, source, chunks)`` — file ``i`` of ``n`` was just indexed.
Progress = Callable[[int, int, str, int], None]


class IngestBusy(RuntimeError):
    """Another ingest holds the lock."""


class DimensionMismatch(RuntimeError):
    """The embedder's vectors do not fit the existing index."""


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


def file_digest(raw: bytes, salt: str | None = None) -> str:
    """Digest of a document's bytes, salted with ``salt`` (default :data:`INDEX_VERSION`)."""
    if salt is None:
        salt = INDEX_VERSION
    return hashlib.sha256(salt.encode() + raw).hexdigest()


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
        lock_wait_s: float = 0.0,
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
        self.lock_wait_s = max(0.0, float(lock_wait_s))

    @property
    def salt(self) -> str:
        """Everything besides a file's bytes that decides how it is indexed."""
        seq = getattr(self.embedder, "max_seq_length", 0) or 0
        return f"{INDEX_VERSION}|{self.max_words}|{self.overlap_words}|{self.embedder.name}|{seq}"

    def _defaults(self, relative: str) -> dict[str, Any]:
        """Folder ``_meta.yaml`` defaults for a ``sessions/…`` document (else ``{}``)."""
        parts = relative.split("/")
        if len(parts) < 2 or parts[0] != SESSIONS_DIR:
            return {}
        merged = folder_defaults(self.knowledge_dir / relative, self.knowledge_dir / SESSIONS_DIR)
        defaults: dict[str, Any] = {}
        for key, value in merged.items():
            if key == "title" or value is None or value == "" or value == [] or value == {}:
                continue
            if key == "event" and str(value) == MISC_EVENT:
                continue  # the drop box for event-less sessions is not an event
            defaults[key] = value
        return defaults

    def digest(self, raw: bytes, relative: str) -> str:
        """Manifest digest of ``raw`` at ``relative``, salted with :attr:`salt` and defaults."""
        defaults = json.dumps(self._defaults(relative), sort_keys=True, default=str)
        return file_digest(raw, self.salt + "|" + defaults)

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

        Raises :class:`IngestBusy` when another ingest holds the lock longer
        than ``lock_wait_s``, and :class:`DimensionMismatch` when the embedder
        does not fit the existing index (nothing is changed then).
        """
        lock = await self._acquire_lock()
        try:
            return await self._ingest(reset=reset, only=only, limit=limit)
        finally:
            self._release_lock(lock)

    # ------------------------------------------------------------------ lock

    @property
    def lock_path(self) -> Path:
        """The lock file next to the manifest."""
        return self.manifest_path.parent / LOCK_NAME

    async def _acquire_lock(self) -> int | None:
        """Take the ingest lock (waiting up to ``lock_wait_s``); ``None`` without ``fcntl``."""
        if fcntl is None:  # pragma: no cover - not on POSIX
            return None
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            deadline = time.monotonic() + self.lock_wait_s
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        holder = _read_pid(self.lock_path)
                        raise IngestBusy(
                            f"another ingest is running (pid {holder or 'unknown'}, "
                            f"lock {self.lock_path}) — try again when it has finished"
                        ) from None
                    await asyncio.sleep(LOCK_POLL_S)
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, f"{os.getpid()}\n".encode())
        except BaseException:
            os.close(fd)
            raise
        return fd

    @staticmethod
    def _release_lock(fd: int | None) -> None:
        """Release the lock taken by :meth:`_acquire_lock`; the file stays."""
        if fd is None or fcntl is None:
            return
        try:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    # ------------------------------------------------------------- dimension

    async def _probe_dimension(self) -> int:
        vectors = await self.embedder.embed([_PROBE_TEXT])
        return len(vectors[0])

    def _mismatch(self, store: ChromaStore, have: int, probe: int, hint: str) -> str:
        return (
            f"embedder {self.embedder.name} produces {probe}-dimensional vectors, but the "
            f"index {store.collection_name} in {store.persist_dir} holds {have}-dimensional "
            f"ones — {hint}"
        )

    async def _check_dimension(self) -> None:
        """Raise :class:`DimensionMismatch` if the embedder does not fit a non-empty store."""
        dims = [(store, store.dimension()) for store in self._stores]
        known = [(store, dim) for store, dim in dims if dim is not None]
        if not known:
            return
        probe = await self._probe_dimension()
        for store, dim in known:
            if dim != probe:
                raise DimensionMismatch(
                    self._mismatch(
                        store,
                        dim,
                        probe,
                        "run `gaia-ingest ingest --reset` (then restart the server)",
                    )
                )

    # ---------------------------------------------------------------- ingest

    async def _ingest(self, reset: bool, only: str | None, limit: int | None) -> IngestReport:
        report = IngestReport()
        prefix = (only or "").strip().removeprefix("./")

        def in_scope(source: str) -> bool:
            return not prefix or source.startswith(prefix)

        manifest = self.load_manifest()
        checked = False
        if reset:
            # Read the old dimensions before anything is deleted.
            old = [(store, store.dimension()) for store in self._stores]
            mismatched: list[ChromaStore] = []
            if any(dim is not None for _, dim in old):
                probe = await self._probe_dimension()
                for store, dim in old:
                    if dim is None or dim == probe:
                        continue
                    if prefix:
                        raise DimensionMismatch(
                            self._mismatch(
                                store,
                                dim,
                                probe,
                                "a partial reset cannot change it; run "
                                "`gaia-ingest ingest --reset` without --only "
                                "(then restart the server)",
                            )
                        )
                    mismatched.append(store)
            for store in self._stores:
                for source in store.sources():
                    if in_scope(source):
                        store.delete_by_source(source)
            for store in mismatched:
                store.recreate()
                logger.info("reset: recreated %s for the new dimension", store.collection_name)
            manifest = {key: value for key, value in manifest.items() if not in_scope(key)}
            self.save_manifest(manifest)
            logger.info("reset: cleared %s", prefix or self.store.persist_dir)
            checked = True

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
            digest = self.digest(raw, relative)
            text = raw.decode("utf-8", errors="replace")
            migrating = False
            entry = manifest.get(relative)
            in_main = relative in main_sources
            in_conv = relative in conv_sources
            if entry == digest + EMPTY_MARK and not in_main and not in_conv:
                report.skipped += 1  # an unchanged stub: nothing to index
                continue
            if entry == digest:
                if in_conv and not in_main:
                    report.skipped += 1
                    continue
                if in_main and not in_conv:
                    if not self._is_conversation(relative, text):
                        report.skipped += 1
                        continue
                    migrating = True  # an old index kept this conversation with the knowledge
                elif in_main and in_conv:
                    migrating = True  # left in both collections; settle it in one
            if not checked:
                # Before the manifest or a store is touched for the first document.
                await self._check_dimension()
                checked = True
            is_new = relative not in manifest
            if not is_new:
                # Forget the old digest first: an interrupted re-index must not look done.
                manifest.pop(relative, None)
                self.save_manifest(manifest)
            count = await self._index(relative, text)
            indexed += 1
            report.chunks += count
            manifest[relative] = digest if count else digest + EMPTY_MARK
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
        merged = with_defaults(front, self._defaults(source))
        return normalise_meta(merged, source).get("kind") == KIND_CONVERSATION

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
            text,
            source=source,
            max_words=self.max_words,
            overlap_words=self.overlap_words,
            defaults=self._defaults(source),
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
            "index_salt": self.salt,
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


def _read_pid(path: Path) -> str:
    """The PID written into the lock file, or ``""``."""
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def build_ingestor(
    settings: Settings, progress: Progress | None = None, lock_wait_s: float = 0.0
) -> Ingestor:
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
        lock_wait_s=lock_wait_s,
    )


async def incremental_ingest(
    store: ChromaStore, embedder: Embedder, settings: Settings
) -> IngestReport | None:
    """Fold whatever is new on disk into the store; never raises.

    Called after a conversation is written to the knowledge directory — from the
    ElevenLabs webhook and from the text REPL.  Conversations land in their own
    collection, apart from the knowledge Gaia remembers from.  While another
    ingest holds the lock the run is skipped; the next one catches up.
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
    except IngestBusy as exc:
        logger.info("incremental ingest skipped, next run catches up: %s", exc)
        return None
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

    ingestor = build_ingestor(settings, progress=_print_progress, lock_wait_s=CLI_LOCK_WAIT_S)
    try:
        report = asyncio.run(ingestor.ingest(reset=args.reset, only=args.only, limit=args.limit))
    except (IngestBusy, DimensionMismatch) as exc:
        print(f"gaia-ingest: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report.model_dump(), indent=2))
    if args.overview:
        _build_overview(settings)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
