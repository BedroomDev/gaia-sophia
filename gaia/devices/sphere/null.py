"""A sphere driver that only logs — the default, and what tests run against."""

from __future__ import annotations

import logging
from typing import Any

from gaia.scenes.models import SphereState

logger = logging.getLogger(__name__)

MAX_APPLIED = 100


class NullSphere:
    """Records what it was asked to render instead of talking to hardware."""

    driver = "null"

    def __init__(self) -> None:
        self.last_state: SphereState | None = None
        self.last_transition_s: float | None = None
        self.applied: list[SphereState] = []

    async def start(self) -> None:
        """Nothing to acquire."""
        logger.debug("NullSphere started")

    async def stop(self) -> None:
        """Nothing to release."""
        logger.debug("NullSphere stopped")

    async def apply(self, state: SphereState, transition_s: float = 0.0) -> None:
        """Remember ``state`` and log it."""
        self.last_state = state
        self.last_transition_s = transition_s
        self.applied.append(state)
        if len(self.applied) > MAX_APPLIED:
            del self.applied[:-MAX_APPLIED]
        logger.debug(
            "NullSphere apply color=%s effect=%s brightness=%.2f speed=%.2f transition=%.2fs",
            state.color,
            state.effect,
            state.brightness,
            state.speed,
            transition_s,
        )

    async def health(self) -> dict[str, Any]:
        """Always healthy."""
        return {"driver": self.driver, "ok": True}
