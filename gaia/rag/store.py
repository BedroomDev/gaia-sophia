"""Chroma-backed vector store for knowledge chunks."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel, Field

from gaia.rag.chunker import Chunk

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION = "gaia_knowledge"

Where = dict[str, Any] | None


class Hit(BaseModel):
    """A single retrieved chunk."""

    text: str
    source: str = ""
    title: str = ""
    score: float = 0.0
    meta: dict[str, Any] = Field(default_factory=dict)


def _sanitise(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Reduce metadata to the scalar types Chroma accepts."""
    clean: dict[str, str | int | float | bool] = {}
    for key, value in meta.items():
        if value is None:
            continue
        if isinstance(value, bool | int | float | str):
            clean[str(key)] = value
        elif isinstance(value, list | tuple | set):
            clean[str(key)] = ", ".join(str(item) for item in value)
        else:
            clean[str(key)] = str(value)
    return clean


class ChromaStore:
    """Persistent Chroma collection holding embedded knowledge chunks."""

    def __init__(self, persist_dir: Path | str, collection: str = DEFAULT_COLLECTION) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        """Insert or replace ``chunks`` together with their ``embeddings``."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError(f"got {len(chunks)} chunks but {len(embeddings)} embeddings")
        ids = [f"{chunk.source}#{chunk.index}" for chunk in chunks]
        metadatas = [
            _sanitise(
                {
                    **chunk.meta,
                    "source": chunk.source,
                    "title": chunk.title,
                    "index": chunk.index,
                }
            )
            for chunk in chunks
        ]
        self._collection.upsert(
            ids=ids,
            documents=[chunk.text for chunk in chunks],
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(chunks)

    def query(self, embedding: list[float], k: int = 5, where: Where = None) -> list[Hit]:
        """Return the ``k`` nearest chunks to ``embedding``."""
        if k <= 0 or self.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=k,
            where=where or None,
            include=["documents", "metadatas", "distances"],
        )
        return [
            self._to_hit(document, metadata, distance)
            for document, metadata, distance in zip(
                (result.get("documents") or [[]])[0],
                (result.get("metadatas") or [[]])[0],
                (result.get("distances") or [[]])[0],
                strict=False,
            )
        ]

    def delete_by_source(self, source: str) -> None:
        """Remove every chunk belonging to ``source``."""
        self._collection.delete(where={"source": source})

    def count(self) -> int:
        """Return the number of stored chunks."""
        return int(self._collection.count())

    def sources(self) -> set[str]:
        """Return the set of document sources currently stored."""
        result = self._collection.get(include=["metadatas"])
        return {
            str(metadata.get("source", ""))
            for metadata in (result.get("metadatas") or [])
            if metadata and metadata.get("source")
        }

    def random_chunk(self, where: Where = None) -> Hit | None:
        """Return a random stored chunk (used for ambient/idle utterances)."""
        if where:
            total = len(self._collection.get(where=where, include=[]).get("ids") or [])
        else:
            total = self.count()
        if total == 0:
            return None
        result = self._collection.get(
            where=where or None,
            limit=1,
            offset=random.randrange(total),
            include=["documents", "metadatas"],
        )
        documents = result.get("documents") or []
        if not documents:
            return None
        metadatas = result.get("metadatas") or [{}]
        return self._to_hit(documents[0], metadatas[0], None)

    @staticmethod
    def _to_hit(document: str | None, metadata: Any, distance: float | None) -> Hit:
        meta = dict(metadata or {})
        return Hit(
            text=document or "",
            source=str(meta.get("source", "")),
            title=str(meta.get("title", "")),
            score=0.0 if distance is None else 1.0 - float(distance),
            meta=meta,
        )
