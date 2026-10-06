"""A minimal async client for the ElevenLabs Conversational AI API.

Only the handful of endpoints ``gaia-agent`` needs are wrapped: reading and
patching the agent, and listing, creating and updating server tools.  Every
non-2xx response becomes an :class:`ElevenLabsError` carrying the status and
the body, because that body is where the platform explains what it disliked.
"""

from __future__ import annotations

import logging
from types import TracebackType
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.elevenlabs.io"
DEFAULT_TIMEOUT = 30.0

API_KEY_HEADER = "xi-api-key"


class ElevenLabsError(RuntimeError):
    """An ElevenLabs request came back with a non-2xx status."""

    def __init__(self, status_code: int, body: str, method: str = "", url: str = "") -> None:
        self.status_code = status_code
        self.body = body
        where = f" on {method} {url}" if url else ""
        super().__init__(f"ElevenLabs returned {status_code}{where}: {body}")


class ElevenLabsClient:
    """Async HTTP client for the endpoints the agent sync needs."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={API_KEY_HEADER: api_key, "Accept": "application/json"},
            timeout=timeout,
            transport=transport,
        )

    # ------------------------------------------------------------- lifecycle

    async def aclose(self) -> None:
        """Close the underlying connection pool."""
        await self._client.aclose()

    async def __aenter__(self) -> ElevenLabsClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    # --------------------------------------------------------------- agents

    async def get_agent(self, agent_id: str) -> dict[str, Any]:
        """Return the full configuration of one agent."""
        return await self._request("GET", f"/v1/convai/agents/{agent_id}")

    async def patch_agent(self, agent_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Apply a partial update to one agent and return the new configuration."""
        return await self._request("PATCH", f"/v1/convai/agents/{agent_id}", json=payload)

    # ---------------------------------------------------------------- tools

    async def list_tools(self) -> list[dict[str, Any]]:
        """Return every server tool on the account.

        The API wraps the list in a ``tools`` key; the wrapper is unpacked here
        so callers always see a plain list.
        """
        response = await self._request("GET", "/v1/convai/tools")
        if isinstance(response, list):
            return response
        tools = response.get("tools", [])
        return list(tools) if isinstance(tools, list) else []

    async def create_tool(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create a server tool and return it, including its new id."""
        return await self._request("POST", "/v1/convai/tools", json=payload)

    async def update_tool(self, tool_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Overwrite an existing server tool."""
        return await self._request("PATCH", f"/v1/convai/tools/{tool_id}", json=payload)

    # -------------------------------------------------------------- plumbing

    async def _request(self, method: str, path: str, json: dict[str, Any] | None = None) -> Any:
        """Send one request, raising :class:`ElevenLabsError` on a non-2xx reply."""
        logger.debug("%s %s", method, path)
        response = await self._client.request(method, path, json=json)
        if not 200 <= response.status_code < 300:
            raise ElevenLabsError(
                response.status_code, response.text, method, f"{self.base_url}{path}"
            )
        if not response.content:
            return {}
        try:
            return response.json()
        except ValueError:
            return {"raw": response.text}
