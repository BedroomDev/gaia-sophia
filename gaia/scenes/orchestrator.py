"""Turns scene requests into device calls and keeps track of what is showing."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from gaia.events import EventBus
from gaia.scenes.models import ProjectionState, Scene, SphereState
from gaia.scenes.registry import SceneRegistry

if TYPE_CHECKING:  # pragma: no cover - annotation only; importing the device
    # manager eagerly would close a scenes <-> devices import cycle.
    from gaia.devices.manager import DeviceManager

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(UTC)


class SceneOrchestrator:
    """The single place that knows what the installation is currently doing."""

    def __init__(self, registry: SceneRegistry, devices: DeviceManager, bus: EventBus) -> None:
        self.registry = registry
        self.devices = devices
        self.bus = bus
        self.current_scene: Scene | None = None
        self.current_sphere: SphereState | None = None
        self.current_projection: ProjectionState | None = None
        self.last_change_at: datetime | None = None
        self._started_at = _now()

    def resolve(self, scene: str | Scene) -> Scene:
        """Return the :class:`Scene` for a name or pass a Scene through.

        Raises:
            KeyError: if no scene with that name is registered.
        """
        if isinstance(scene, Scene):
            return scene
        found = self.registry.get(scene)
        if found is None:
            raise KeyError(scene)
        return found

    async def apply(self, scene: str | Scene, transition_s: float = 1.0) -> Scene:
        """Render ``scene`` on both devices and record it as current."""
        resolved = self.resolve(scene)
        await self._fan_out(resolved.sphere, resolved.projection, transition_s)
        self.current_scene = resolved
        self.current_sphere = resolved.sphere.model_copy(deep=True)
        self.current_projection = resolved.projection.model_copy(deep=True)
        self.last_change_at = _now()
        self.bus.publish("scene_changed", scene=resolved.name, transition_s=transition_s)
        logger.info("Scene %s applied over %.2fs", resolved.name, transition_s)
        return resolved

    async def set_sphere(self, transition_s: float = 0.5, **partial: Any) -> SphereState:
        """Update single fields of the current sphere state, leaving the rest alone."""
        base = self.current_sphere or SphereState()
        updated = SphereState.model_validate({**base.model_dump(), **partial})
        await self._apply_sphere(updated, transition_s)
        self.current_sphere = updated
        self.last_change_at = _now()
        self.bus.publish(
            "sphere_changed",
            sphere=updated.model_dump(),
            transition_s=transition_s,
        )
        return updated

    async def pulse(self, brightness_delta: float, duration_s: float) -> None:
        """Briefly shift brightness and fade back — the installation's heartbeat.

        Emits no events and leaves ``current_sphere`` untouched.
        """
        base = self.current_sphere or SphereState()
        half = max(0.0, duration_s) / 2
        target = min(1.0, max(0.0, base.brightness + brightness_delta))
        boosted = SphereState.model_validate({**base.model_dump(), "brightness": target})
        await self._apply_sphere(boosted, half)
        await asyncio.sleep(half)
        await self._apply_sphere(base, half)

    def state(self) -> dict[str, Any]:
        """A JSON-friendly snapshot of what is currently showing."""
        return {
            "scene": self.current_scene.name if self.current_scene else None,
            "sphere": self.current_sphere.model_dump() if self.current_sphere else None,
            "projection": (
                self.current_projection.model_dump() if self.current_projection else None
            ),
            "last_change_at": self.last_change_at.isoformat() if self.last_change_at else None,
        }

    def idle_seconds(self) -> float:
        """Seconds since the last change (or since startup, if nothing changed yet)."""
        since = self.last_change_at or self._started_at
        return (_now() - since).total_seconds()

    async def _fan_out(
        self, sphere: SphereState, projection: ProjectionState, transition_s: float
    ) -> None:
        results = await asyncio.gather(
            self.devices.sphere.apply(sphere, transition_s),
            self.devices.projection.apply(projection, transition_s),
            return_exceptions=True,
        )
        for label, result in zip(("sphere", "projection"), results, strict=True):
            if isinstance(result, BaseException):
                logger.error("%s device failed to apply state", label, exc_info=result)

    async def _apply_sphere(self, state: SphereState, transition_s: float) -> None:
        try:
            await self.devices.sphere.apply(state, transition_s)
        except Exception:
            logger.exception("sphere device failed to apply state")
