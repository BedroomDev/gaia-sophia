"""MQTT sphere driver.

``aiomqtt`` is an optional dependency (extra ``mqtt``). Without it the driver
degrades to logging the payloads it would have published.
"""

from __future__ import annotations

import json
import logging
from contextlib import AsyncExitStack
from typing import Any

from gaia.scenes.models import SphereState

logger = logging.getLogger(__name__)

try:  # pragma: no cover - depends on the optional extra being installed
    import aiomqtt
except ImportError:  # pragma: no cover
    aiomqtt = None  # type: ignore[assignment]


def to_payload(state: SphereState, transition_s: float = 0.0) -> dict[str, Any]:
    """Build the JSON-serialisable message body for a sphere state."""
    payload = state.model_dump()
    payload["transition_s"] = transition_s
    return payload


class MqttSphere:
    """Publishes sphere states as JSON to a single MQTT topic."""

    driver = "mqtt"

    def __init__(self, host: str, port: int = 1883, topic: str = "gaia/sphere") -> None:
        self.host = host
        self.port = port
        self.topic = topic
        self.last_state: SphereState | None = None
        self._client: Any = None
        self._stack: AsyncExitStack | None = None

    @property
    def available(self) -> bool:
        """Whether ``aiomqtt`` is importable."""
        return aiomqtt is not None

    async def start(self) -> None:
        """Connect to the broker, or warn once that we are running in log-only mode."""
        if not self.available:
            logger.warning(
                "aiomqtt is not installed — MqttSphere logs payloads instead of "
                "publishing them (install the 'mqtt' extra to enable it)"
            )
            return
        stack = AsyncExitStack()
        try:
            self._client = await stack.enter_async_context(
                aiomqtt.Client(hostname=self.host, port=self.port)
            )
        except Exception:
            logger.exception("Could not connect to the MQTT broker at %s:%s", self.host, self.port)
            await stack.aclose()
            self._client = None
            return
        self._stack = stack
        logger.info("MqttSphere connected to %s:%s, topic %s", self.host, self.port, self.topic)

    async def stop(self) -> None:
        """Disconnect from the broker."""
        if self._stack is not None:
            try:
                await self._stack.aclose()
            except Exception:
                logger.exception("Error disconnecting from the MQTT broker")
            self._stack = None
        self._client = None

    async def apply(self, state: SphereState, transition_s: float = 0.0) -> None:
        """Publish the state to ``topic`` (or log it when MQTT is unavailable)."""
        body = json.dumps(to_payload(state, transition_s))
        if self._client is None:
            logger.debug("MqttSphere would publish to %s: %s", self.topic, body)
            self.last_state = state
            return
        try:
            await self._client.publish(self.topic, payload=body)
        except Exception:
            logger.exception("Could not publish sphere state to %s", self.topic)
            return
        self.last_state = state

    async def health(self) -> dict[str, Any]:
        """Report broker target and whether a connection is live."""
        return {
            "driver": self.driver,
            "ok": self._client is not None,
            "host": self.host,
            "port": self.port,
            "topic": self.topic,
            "aiomqtt": self.available,
        }
