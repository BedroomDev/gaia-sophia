"""Translating a search query into the language the knowledge is written in.

The embedder is multilingual, which carries most of the way: a German question
usually still lands near its English chunk.  This module is the second layer —
a tiny, fast LLM call that restates the query in the knowledge language, so the
store can be searched twice and the two hit lists merged.

A translation is a nice-to-have: every failure (no key, timeout, non-2xx, empty
answer) is an INFO line and a ``None``, and the plain search stands on its own.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

import httpx

logger = logging.getLogger(__name__)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

#: Sent with every request so OpenRouter can attribute the traffic.
REFERER = "https://gaia-sophia.local"
APP_TITLE = "Gaia Sophia"

SYSTEM_PROMPT = (
    "You translate search queries. Reply with ONLY the translated query, "
    "nothing else. If the query is already in the target language, reply with "
    "it unchanged."
)

#: A query is a handful of words; anything longer is not a translation.
MAX_TOKENS = 100

#: How many translations are remembered before the oldest one is dropped.
CACHE_LIMIT = 256

#: Quote characters an obliging model likes to wrap its answer in.
_QUOTES = "\"'`«»„“”‘’"


@runtime_checkable
class QueryTranslator(Protocol):
    """Anything that can restate a query in another language."""

    async def translate(self, query: str, target_language: str) -> str | None:
        """Return ``query`` in ``target_language``, or ``None`` when unavailable."""
        ...


class LLMQueryTranslator:
    """Query translation through OpenRouter, cached and never raising."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_s: float = 4.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self._client = client
        self._owns_client = client is None
        self._cache: dict[tuple[str, str], str] = {}

    # -- lifecycle ---------------------------------------------------------

    @property
    def client(self) -> httpx.AsyncClient:
        """The HTTP client, created on first use unless one was handed in."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout_s)
        return self._client

    async def aclose(self) -> None:
        """Close the client, but only if this translator opened it."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    # -- translating -------------------------------------------------------

    async def translate(self, query: str, target_language: str) -> str | None:
        """Return ``query`` in ``target_language``, or ``None`` on any failure."""
        if not query or not query.strip():
            return None
        key = (query.lower(), target_language)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache[key] = self._cache.pop(key)  # keep it warm (LRU)
            return cached
        translated = await self._ask(query, target_language)
        if translated is None:
            return None
        self._remember(key, translated)
        return translated

    def cached(self, query: str, target_language: str) -> str | None:
        """Return a remembered translation, or ``None``. Never touches the network."""
        if not query or not query.strip():
            return None
        key = (query.lower(), target_language)
        hit = self._cache.get(key)
        if hit is not None:
            self._cache[key] = self._cache.pop(key)  # keep it warm (LRU)
        return hit

    async def _ask(self, query: str, target_language: str) -> str | None:
        """One completion; every failure becomes an INFO line and ``None``."""
        try:
            response = await self.client.post(
                OPENROUTER_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "HTTP-Referer": REFERER,
                    "X-Title": APP_TITLE,
                },
                json={
                    "model": self.model,
                    "max_tokens": MAX_TOKENS,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"Target language: {target_language}\nQuery: {query}",
                        },
                    ],
                },
                timeout=self.timeout_s,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
        except Exception as exc:
            logger.info("query translation failed (%s) — searching as asked", exc)
            return None
        cleaned = _clean(str(content or ""))
        if not cleaned:
            logger.info("empty translation for %r — searching as asked", query)
            return None
        return cleaned

    def _remember(self, key: tuple[str, str], translated: str) -> None:
        """Cache one translation, evicting the oldest entry past the limit."""
        self._cache[key] = translated
        while len(self._cache) > CACHE_LIMIT:
            del self._cache[next(iter(self._cache))]


def _clean(text: str) -> str:
    """Strip surrounding whitespace and quotes from a model's answer."""
    return text.strip().strip(_QUOTES).strip()
