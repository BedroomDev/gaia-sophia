"""Device protocols.

Devices are best-effort outputs: they log and swallow their own errors and must
never raise into the API layer.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from gaia.scenes.models import ProjectionState, SphereState


@runtime_checkable
class SphereDevice(Protocol):
    """Anything that can render a :class:`SphereState`."""

    driver: str

    async def start(self) -> None:
        """Acquire connections/resources."""
        ...

    async def stop(self) -> None:
        """Release connections/resources."""
        ...

    async def apply(self, state: SphereState, transition_s: float = 0.0) -> None:
        """Render ``state``, optionally fading over ``transition_s`` seconds."""
        ...

    async def health(self) -> dict[str, Any]:
        """Return a small status mapping (never raises)."""
        ...


@runtime_checkable
class ProjectionDevice(Protocol):
    """Anything that can render a :class:`ProjectionState`."""

    driver: str

    async def start(self) -> None:
        """Acquire connections/resources."""
        ...

    async def stop(self) -> None:
        """Release connections/resources."""
        ...

    async def apply(self, state: ProjectionState, transition_s: float = 0.0) -> None:
        """Render ``state``, optionally fading over ``transition_s`` seconds."""
        ...

    async def health(self) -> dict[str, Any]:
        """Return a small status mapping (never raises)."""
        ...
