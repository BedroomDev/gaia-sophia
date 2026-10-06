"""A projection driver that only logs — the default, and what tests run against."""

from __future__ import annotations

import logging
from typing import Any

from gaia.scenes.models import ProjectionState

logger = logging.getLogger(__name__)

MAX_APPLIED = 100


class NullProjection:
    """Records what it was asked to render instead of talking to a projector."""

    driver = "null"

    def __init__(self) -> None:
        self.last_state: ProjectionState | None = None
        self.last_transition_s: float | None = None
        self.applied: list[ProjectionState] = []

    async def start(self) -> None:
        """Nothing to acquire."""
        logger.debug("NullProjection started")

    async def stop(self) -> None:
        """Nothing to release."""
        logger.debug("NullProjection stopped")

    async def apply(self, state: ProjectionState, transition_s: float = 0.0) -> None:
        """Remember ``state`` and log it."""
        self.last_state = state
        self.last_transition_s = transition_s
        self.applied.append(state)
        if len(self.applied) > MAX_APPLIED:
            del self.applied[:-MAX_APPLIED]
        logger.debug(
            "NullProjection apply cue=%s intensity=%.2f params=%s transition=%.2fs",
            state.cue,
            state.intensity,
            state.params,
            transition_s,
        )

    async def health(self) -> dict[str, Any]:
        """Always healthy."""
        return {"driver": self.driver, "ok": True}
