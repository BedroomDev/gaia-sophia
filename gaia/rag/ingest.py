"""Ingest the knowledge directory into the vector store.

Files are hashed into a JSON manifest so unchanged documents are skipped on
subsequent runs; changed documents are re-chunked and files that disappeared
from disk are dropped from the store.  Exposed as the ``gaia-ingest`` CLI.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
from pathlib import Path

from pydantic import BaseModel

from gaia.config import Settings, get_settings
from gaia.rag import build_from_settings
from gaia.rag.chunker import chunk_text
from gaia.rag.embedder import Embedder
from gaia.rag.store import ChromaStore

logger = logging.getLogger(__name__)

SUFFIXES = {".md", ".txt"}
MANIFEST_NAME = "ingest_manifest.json"


class IngestReport(BaseModel):
    """Outcome of one ingest run."""

    added: int = 0
    updated: int = 0
    skipped: int = 0
    removed: int = 0
    chunks: int = 0


def manifest_path_for(settings: Settings) -> Path:
    """Return the manifest location derived from ``settings.chroma_dir``."""
    return settings.chroma_dir.parent / MANIFEST_NAME


class Ingestor:
    """Walks ``knowledge_dir`` and keeps the store in sync with it."""

    def __init__(
        self,
        store: ChromaStore,
        embedder: Embedder,
        knowledge_dir: Path | str,
        manifest_path: Path | str,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.knowledge_dir = Path(knowledge_dir)
        self.manifest_path = Path(manifest_path)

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
            if relative.as_posix() == "README.md":
                continue  # the format documentation is not knowledge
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
        """Persist the manifest next to the Chroma directory."""
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    # ---------------------------------------------------------------- ingest

    async def ingest(self, reset: bool = False) -> IngestReport:
        """Synchronise the store with the knowledge directory."""
        report = IngestReport()
        manifest = {} if reset else self.load_manifest()
        if reset:
            for source in self.store.sources():
                self.store.delete_by_source(source)
            logger.info("reset: cleared %s", self.store.persist_dir)

        stored = self.store.sources()
        seen: set[str] = set()
        for path in self.iter_files():
            relative = self._relpath(path)
            seen.add(relative)
            try:
                raw = path.read_bytes()
            except OSError:
                logger.exception("cannot read %s — skipping", path)
                continue
            digest = hashlib.sha256(raw).hexdigest()
            if manifest.get(relative) == digest and relative in stored:
                report.skipped += 1
                continue
            is_new = relative not in manifest
            count = await self._index(relative, raw.decode("utf-8", errors="replace"))
            report.chunks += count
            manifest[relative] = digest
            if is_new:
                report.added += 1
            else:
                report.updated += 1

        for stale in sorted((set(manifest) | stored) - seen):
            self.store.delete_by_source(stale)
            manifest.pop(stale, None)
            report.removed += 1
            logger.info("removed %s from the knowledge store", stale)

        self.save_manifest(manifest)
        logger.info("ingest done: %s", report.model_dump())
        return report

    async def _index(self, source: str, text: str) -> int:
        """Re-chunk, embed and upsert one document; returns the chunk count."""
        self.store.delete_by_source(source)
        chunks = chunk_text(text, source=source)
        if not chunks:
            logger.warning("no chunks produced for %s", source)
            return 0
        embeddings = await self.embedder.embed([chunk.text for chunk in chunks])
        self.store.upsert(chunks, embeddings)
        logger.info("indexed %s (%d chunks)", source, len(chunks))
        return len(chunks)

    def status(self) -> dict[str, object]:
        """Return a summary of what is on disk and what is in the store."""
        files = self.iter_files()
        manifest = self.load_manifest()
        return {
            "knowledge_dir": str(self.knowledge_dir),
            "files": len(files),
            "manifest_entries": len(manifest),
            "chunks": self.store.count(),
            "sources": sorted(self.store.sources()),
            "embedder": self.embedder.name,
            "dim": self.embedder.dim,
            "persist_dir": str(self.store.persist_dir),
            "manifest_path": str(self.manifest_path),
        }


def build_ingestor(settings: Settings) -> Ingestor:
    """Build an :class:`Ingestor` from ``settings``."""
    store, embedder, _ = build_from_settings(settings)
    return Ingestor(store, embedder, settings.knowledge_dir, manifest_path_for(settings))


async def incremental_ingest(
    store: ChromaStore, embedder: Embedder, settings: Settings
) -> IngestReport | None:
    """Fold whatever is new on disk into the store; never raises.

    Called after a conversation is written to the knowledge directory — from the
    ElevenLabs webhook and from the text REPL — so the words spoken tonight are
    searchable straight away.
    """
    try:
        ingestor = Ingestor(store, embedder, settings.knowledge_dir, manifest_path_for(settings))
        report = await ingestor.ingest()
    except Exception:
        logger.exception("incremental ingest failed")
        return None
    logger.info("incremental ingest: %s", report.model_dump())
    return report


def main(argv: list[str] | None = None) -> int:
    """``gaia-ingest`` entry point."""
    parser = argparse.ArgumentParser(prog="gaia-ingest", description="Gaia knowledge ingestion")
    subparsers = parser.add_subparsers(dest="command", required=True)
    ingest_parser = subparsers.add_parser("ingest", help="ingest new and changed documents")
    ingest_parser.add_argument(
        "--reset", action="store_true", help="drop the existing index and re-ingest everything"
    )
    subparsers.add_parser("status", help="show what is indexed")
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(), format="%(levelname)s %(name)s: %(message)s"
    )
    ingestor = build_ingestor(settings)

    if args.command == "status":
        print(json.dumps(ingestor.status(), indent=2))
        return 0

    report = asyncio.run(ingestor.ingest(reset=args.reset))
    print(json.dumps(report.model_dump(), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
