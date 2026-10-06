"""WLED sphere driver — HTTP JSON API over the local network."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from gaia.scenes.models import SphereState

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_S = 3.0

#: Effect name (as used in scenes) -> WLED effect id.
WLED_EFFECTS: dict[str, int] = {
    "solid": 0,
    "breathe": 2,
    "wave": 67,
    "fire": 66,
    "sparkle": 20,
    "rainbow": 9,
}

BLACK = [0, 0, 0]


def hex_to_rgb(value: str | None) -> list[int]:
    """Convert ``#rrggbb`` (or ``#rgb``) to ``[r, g, b]``; unparsable input is black."""
    if not value:
        return list(BLACK)
    text = value.strip().lstrip("#")
    if len(text) == 3:
        text = "".join(c * 2 for c in text)
    if len(text) != 6:
        logger.warning("Cannot parse colour %r, falling back to black", value)
        return list(BLACK)
    try:
        return [int(text[i : i + 2], 16) for i in (0, 2, 4)]
    except ValueError:
        logger.warning("Cannot parse colour %r, falling back to black", value)
        return list(BLACK)


def to_wled_json(state: SphereState, transition_s: float = 0.0) -> dict[str, Any]:
    """Translate a :class:`SphereState` into a WLED ``/json/state`` payload."""
    brightness = max(0.0, min(1.0, state.brightness))
    speed = max(0.0, min(1.0, state.speed))
    primary = hex_to_rgb(state.color)
    secondary = hex_to_rgb(state.color2 or state.color)
    return {
        "on": brightness > 0,
        "bri": round(brightness * 255),
        # WLED counts transitions in 100 ms units.
        "transition": max(0, round(transition_s * 10)),
        "seg": [
            {
                "id": 0,
                "col": [primary, secondary, list(BLACK)],
                "fx": WLED_EFFECTS.get(state.effect, WLED_EFFECTS["solid"]),
                "sx": round(speed * 255),
            }
        ],
    }


class WledSphere:
    """Pushes sphere states to a WLED controller. Network errors are logged, never raised."""

    driver = "wled"

    def __init__(self, host: str) -> None:
        self.host = host
        self.last_state: SphereState | None = None
        self._client: httpx.AsyncClient | None = None

    @property
    def base_url(self) -> str:
        """Root URL of the WLED controller."""
        return f"http://{self.host}"

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=REQUEST_TIMEOUT_S)
        return self._client

    async def start(self) -> None:
        """Open the shared HTTP client."""
        self._get_client()
        logger.info("WledSphere targeting %s", self.base_url)

    async def stop(self) -> None:
        """Close the shared HTTP client."""
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                logger.exception("Error closing the WLED client")
            self._client = None

    async def apply(self, state: SphereState, transition_s: float = 0.0) -> None:
        """POST the translated state to ``/json/state``."""
        payload = to_wled_json(state, transition_s)
        try:
            response = await self._get_client().post(f"{self.base_url}/json/state", json=payload)
            response.raise_for_status()
        except Exception:
            logger.exception("Could not apply sphere state to WLED at %s", self.host)
            return
        self.last_state = state

    async def health(self) -> dict[str, Any]:
        """Ask the controller for ``/json/info``."""
        info: dict[str, Any] = {}
        ok = False
        try:
            response = await self._get_client().get(f"{self.base_url}/json/info")
            response.raise_for_status()
            data = response.json()
            if isinstance(data, dict):
                info = data
            ok = True
        except Exception:
            logger.warning("WLED at %s is not reachable", self.host, exc_info=True)
        return {
            "driver": self.driver,
            "ok": ok,
            "host": self.host,
            "name": info.get("name"),
        }
