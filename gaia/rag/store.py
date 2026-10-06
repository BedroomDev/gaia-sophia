"""Chroma-backed vector store for knowledge chunks."""

from __future__ import annotations

import logging
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel, Field

from gaia.rag.chunker import Chunk

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION = "gaia_knowledge"
#: Visitor conversations live apart from the knowledge, in the same directory.
CONVERSATIONS_COLLECTION = "gaia_conversations"

Where = dict[str, Any] | None


class Hit(BaseModel):
    """A single retrieved chunk."""

    text: str
    source: str = ""
    title: str = ""
    score: float = 0.0
    meta: dict[str, Any] = Field(default_factory=dict)
    #: Store id of the chunk (``source#index``); empty when unknown.
    id: str = ""
    #: Ordering key set by the search (fused rank, or the cosine score).
    rank: float = 0.0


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
        self._collection = self._open(collection)
        #: Bumped on every write through this instance (upsert, delete).
        self.revision = 0

    def _open(self, collection: str) -> Any:
        return self._client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )

    def sibling(self, collection: str) -> ChromaStore:
        """Return a store for another ``collection`` sharing this client."""
        other = object.__new__(type(self))
        other.persist_dir = self.persist_dir
        other.collection_name = collection
        other._client = self._client
        other._collection = self._open(collection)
        other.revision = 0
        return other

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
        self.revision += 1
        return len(chunks)

    def query(self, embedding: list[float], k: int = 5, where: Where = None) -> list[Hit]:
        """Return the ``k`` nearest chunks to ``embedding``."""
        total = self.count()
        if k <= 0 or total == 0:
            return []
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(k, total),
            where=where or None,
            include=["documents", "metadatas", "distances"],
        )
        return [
            self._to_hit(document, metadata, distance, chunk_id)
            for chunk_id, document, metadata, distance in zip(
                (result.get("ids") or [[]])[0],
                (result.get("documents") or [[]])[0],
                (result.get("metadatas") or [[]])[0],
                (result.get("distances") or [[]])[0],
                strict=False,
            )
        ]

    def get(self, ids: list[str]) -> list[Hit]:
        """Return the stored chunks for ``ids``, in that order (unknown ids skipped)."""
        if not ids:
            return []
        result = self._collection.get(ids=list(ids), include=["documents", "metadatas"])
        found = {
            chunk_id: self._to_hit(document, metadata, None, chunk_id)
            for chunk_id, document, metadata in zip(
                result.get("ids") or [],
                result.get("documents") or [],
                result.get("metadatas") or [],
                strict=False,
            )
        }
        return [found[chunk_id] for chunk_id in ids if chunk_id in found]

    def iter_chunks(self, page: int = 1000) -> Iterator[Hit]:
        """Yield every stored chunk, fetched ``page`` at a time."""
        offset = 0
        page = max(1, page)
        while True:
            result = self._collection.get(
                limit=page, offset=offset, include=["documents", "metadatas"]
            )
            ids = result.get("ids") or []
            if not ids:
                return
            for chunk_id, document, metadata in zip(
                ids,
                result.get("documents") or [],
                result.get("metadatas") or [],
                strict=False,
            ):
                yield self._to_hit(document, metadata, None, chunk_id)
            if len(ids) < page:
                return
            offset += len(ids)

    def delete_by_source(self, source: str) -> None:
        """Remove every chunk belonging to ``source``.

        ``revision`` only moves when something was actually removed, so a
        precautionary delete of an unknown source triggers no index rebuild.
        """
        existing = self._collection.get(where={"source": source}, include=[]).get("ids") or []
        if not existing:
            return
        self._collection.delete(ids=list(existing))
        self.revision += 1

    def dimension(self) -> int | None:
        """Length of the stored embeddings, or ``None`` while the collection is empty."""
        result = self._collection.get(limit=1, include=["embeddings"])
        embeddings = result.get("embeddings")
        if embeddings is None or len(embeddings) == 0:
            return None
        first = embeddings[0]
        if first is None:
            return None
        return len(first)

    def recreate(self) -> None:
        """Drop the collection and open it afresh (e.g. for a new embedding dimension).

        Other :class:`ChromaStore` instances on the same collection keep their
        old handle; restart processes that hold one.
        """
        self._client.delete_collection(self.collection_name)
        self._collection = self._open(self.collection_name)
        self.revision += 1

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
    def _to_hit(
        document: str | None, metadata: Any, distance: float | None, chunk_id: str = ""
    ) -> Hit:
        meta = dict(metadata or {})
        return Hit(
            text=document or "",
            source=str(meta.get("source", "")),
            title=str(meta.get("title", "")),
            score=0.0 if distance is None else 1.0 - float(distance),
            meta=meta,
            id=str(chunk_id or ""),
        )
