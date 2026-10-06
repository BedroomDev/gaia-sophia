"""A small, blocking chat-completion helper for the offline knowledge tools.

``gaia-prep``, ``gaia-transcribe`` and ``gaia-overview`` all need one thing from
an LLM: send a prompt, get text back.  This module is that one thing, against
OpenRouter's OpenAI-compatible endpoint, with the same headers as
``gaia.rag.translate``.  Rate limits and server errors are retried with
backoff; every other failure is a warning and a ``None``.  It never raises.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

#: Sent with every request so OpenRouter can attribute the traffic.
REFERER = "https://gaia-sophia.local"
APP_TITLE = "Gaia Sophia"

#: Seconds waited before retry ``n`` is ``BACKOFF_BASE_S * 2**n`` (tests patch this).
BACKOFF_BASE_S = 2.0


def chat(
    client: httpx.Client,
    api_key: str,
    model: str,
    prompt: str,
    *,
    system: str | None = None,
    max_tokens: int = 1200,
    temperature: float = 0.2,
    timeout: float = 180.0,
    retries: int = 2,
) -> str | None:
    """Return the model's answer to ``prompt``, or ``None`` on any failure.

    ``retries`` extra attempts are made after a 429, a 5xx or a transport
    error; any other failure (4xx, malformed body, empty answer) gives up at
    once.
    """
    if not api_key:
        logger.warning("no OPENROUTER key, skipping LLM call")
        return None
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": messages,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": REFERER,
        "X-Title": APP_TITLE,
    }

    attempts = max(0, retries) + 1
    for attempt in range(attempts):
        try:
            response = client.post(OPENROUTER_URL, headers=headers, json=payload, timeout=timeout)
            status = response.status_code
            if status == 429 or status >= 500:
                logger.warning(
                    "LLM call got HTTP %s (attempt %d/%d)", status, attempt + 1, attempts
                )
            else:
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                text = str(content or "").strip()
                if not text:
                    logger.warning("LLM call returned an empty answer")
                return text or None
        except httpx.TransportError as exc:
            logger.warning("LLM call failed (%s) (attempt %d/%d)", exc, attempt + 1, attempts)
        except Exception as exc:
            logger.warning("LLM call failed (%s)", exc)
            return None
        if attempt + 1 < attempts:
            time.sleep(BACKOFF_BASE_S * 2**attempt)
    return None
