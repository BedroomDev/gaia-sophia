"""OSC projection driver — fires UDP messages at a media server (Resolume, TouchDesigner, …)."""

from __future__ import annotations

import logging
from typing import Any

from pythonosc.udp_client import SimpleUDPClient

from gaia.scenes.models import ProjectionState

logger = logging.getLogger(__name__)


class OscProjection:
    """Sends scene, intensity, transition and per-parameter OSC messages."""

    driver = "osc"

    def __init__(self, host: str, port: int, prefix: str = "/gaia") -> None:
        self.host = host
        self.port = port
        self.prefix = "/" + prefix.strip("/")
        self.last_state: ProjectionState | None = None
        self._client: SimpleUDPClient | None = None

    def _get_client(self) -> SimpleUDPClient | None:
        if self._client is None:
            try:
                self._client = SimpleUDPClient(self.host, self.port)
            except Exception:
                logger.exception("Could not create the OSC client for %s:%s", self.host, self.port)
                return None
        return self._client

    async def start(self) -> None:
        """Create the UDP client (OSC is connectionless, so this cannot fail late)."""
        self._get_client()
        logger.info(
            "OscProjection sending to %s:%s with prefix %s", self.host, self.port, self.prefix
        )

    async def stop(self) -> None:
        """Drop the UDP client."""
        self._client = None

    async def apply(self, state: ProjectionState, transition_s: float = 0.0) -> None:
        """Send the projection state as a small burst of OSC messages."""
        client = self._get_client()
        if client is None:
            return
        messages: list[tuple[str, Any]] = [
            (f"{self.prefix}/scene", state.cue),
            (f"{self.prefix}/intensity", float(state.intensity)),
            (f"{self.prefix}/transition", float(transition_s)),
        ]
        for key, value in state.params.items():
            messages.append((f"{self.prefix}/param/{key}", value))
        try:
            for address, value in messages:
                client.send_message(address, value)
        except Exception:
            logger.exception("Could not send OSC messages to %s:%s", self.host, self.port)
            return
        self.last_state = state

    async def health(self) -> dict[str, Any]:
        """OSC is fire-and-forget: report only whether a client exists."""
        return {
            "driver": self.driver,
            "ok": self._get_client() is not None,
            "host": self.host,
            "port": self.port,
            "prefix": self.prefix,
        }
