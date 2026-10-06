"""Embedding backends.

Three interchangeable implementations: :class:`HashEmbedder` (deterministic,
offline, used by the tests), :class:`OpenAIEmbedder` and :class:`LocalEmbedder`
(sentence-transformers, optional dependency).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:  # pragma: no cover - typing only
    from gaia.config import Settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_OPENAI_BATCH = 100
_OPENAI_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


@runtime_checkable
class Embedder(Protocol):
    """Anything that can turn texts into vectors of a fixed dimension."""

    name: str
    dim: int

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per input text, in order."""
        ...


def _l2_normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder — no network, no model.

    Tokens are hashed into ``dim`` buckets (blake2b, so it is stable across
    processes unlike :func:`hash`) and the resulting vector is L2 normalised.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def embed_one(self, text: str) -> list[float]:
        """Embed a single text (synchronous helper)."""
        vector = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            tokens = [text.strip().lower() or "∅"]
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            vector[int.from_bytes(digest, "big") % self.dim] += 1.0
        return _l2_normalise(vector)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one hashed vector per text."""
        return [self.embed_one(text) for text in texts]


class OpenAIEmbedder:
    """Embeddings via the OpenAI API, batched in groups of 100."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        from openai import AsyncOpenAI

        self.model = model
        self.name = f"openai:{model}"
        self.dim = _OPENAI_DIMS.get(model, 1536)
        self._client = AsyncOpenAI(api_key=api_key)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed ``texts``, sending at most 100 inputs per request."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _OPENAI_BATCH):
            batch = list(texts[start : start + _OPENAI_BATCH])
            if not batch:
                continue
            response = await self._client.embeddings.create(model=self.model, input=batch)
            for item in sorted(response.data, key=lambda entry: entry.index):
                vectors.append(list(item.embedding))
        if vectors:
            self.dim = len(vectors[0])
        return vectors


class LocalEmbedder:
    """Embeddings via ``sentence-transformers`` (optional extra ``local``).

    ``max_seq_length`` caps how many tokens of a text the model reads; ``0``
    keeps the model's own default (128 for the MiniLM models).
    """

    def __init__(
        self, model_name: str = "all-MiniLM-L6-v2", dim: int = 384, max_seq_length: int = 0
    ) -> None:
        self.model_name = model_name
        self.name = f"local:{model_name}"
        self.dim = dim
        self.max_seq_length = max(0, int(max_seq_length or 0))
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("loading sentence-transformers model %s", self.model_name)
            model = SentenceTransformer(self.model_name)
            if self.max_seq_length > 0:
                model.max_seq_length = self.max_seq_length
                logger.info("max_seq_length set to %d", self.max_seq_length)
            self._model = model
            self.dim = int(model.get_sentence_embedding_dimension())
        return self._model

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._load()
        matrix = model.encode(list(texts), normalize_embeddings=True)
        return [[float(value) for value in row] for row in matrix]

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed ``texts`` in a worker thread so the event loop stays free."""
        if not texts:
            return []
        return await asyncio.to_thread(self._encode, texts)


def build_embedder(settings: Settings) -> Embedder:
    """Build the embedder named by ``settings.embedder`` (hash|openai|local)."""
    kind = (settings.embedder or "hash").strip().lower()
    if kind == "openai":
        if not settings.openai_api_key:
            logger.warning("embedder=openai but no openai_api_key set — falling back to hash")
            return HashEmbedder()
        return OpenAIEmbedder(settings.openai_api_key, settings.embedding_model)
    if kind == "local":
        return LocalEmbedder(
            settings.local_embedding_model,
            max_seq_length=getattr(settings, "local_max_seq_length", 0) or 0,
        )
    if kind != "hash":
        logger.warning("unknown embedder %r — falling back to hash", settings.embedder)
    return HashEmbedder()
