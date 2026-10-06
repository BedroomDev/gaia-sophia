"""Builds and owns the configured output devices."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from gaia.config import Settings
from gaia.devices.base import ProjectionDevice, SphereDevice
from gaia.devices.projection.null import NullProjection
from gaia.devices.projection.osc import OscProjection
from gaia.devices.sphere.mqtt import MqttSphere
from gaia.devices.sphere.null import NullSphere
from gaia.devices.sphere.wled import WledSphere

logger = logging.getLogger(__name__)


def _build_null_sphere(settings: Settings) -> SphereDevice:
    return NullSphere()


def _build_wled_sphere(settings: Settings) -> SphereDevice:
    if not settings.wled_host.strip():
        logger.warning("sphere_driver is 'wled' but GAIA_WLED_HOST is empty, using null sphere")
        return NullSphere()
    return WledSphere(host=settings.wled_host)


def _build_mqtt_sphere(settings: Settings) -> SphereDevice:
    return MqttSphere(
        host=settings.mqtt_host,
        port=settings.mqtt_port,
        topic=settings.mqtt_topic,
    )


def _build_null_projection(settings: Settings) -> ProjectionDevice:
    return NullProjection()


def _build_osc_projection(settings: Settings) -> ProjectionDevice:
    return OscProjection(host=settings.osc_host, port=settings.osc_port)


#: Driver name -> factory, as selected by ``settings.sphere_driver``.
SPHERE_DRIVERS: dict[str, Callable[[Settings], SphereDevice]] = {
    "null": _build_null_sphere,
    "wled": _build_wled_sphere,
    "mqtt": _build_mqtt_sphere,
}

#: Driver name -> factory, as selected by ``settings.projection_driver``.
PROJECTION_DRIVERS: dict[str, Callable[[Settings], ProjectionDevice]] = {
    "null": _build_null_projection,
    "osc": _build_osc_projection,
}


class DeviceManager:
    """Holds one sphere and one projection device and manages their lifecycle."""

    def __init__(self, sphere: SphereDevice, projection: ProjectionDevice) -> None:
        self.sphere = sphere
        self.projection = projection

    @classmethod
    def from_settings(cls, settings: Settings) -> DeviceManager:
        """Instantiate the drivers named in ``settings``, falling back to null."""
        return cls(
            sphere=cls._build(
                SPHERE_DRIVERS, settings.sphere_driver, settings, "sphere", _build_null_sphere
            ),
            projection=cls._build(
                PROJECTION_DRIVERS,
                settings.projection_driver,
                settings,
                "projection",
                _build_null_projection,
            ),
        )

    @staticmethod
    def _build(
        drivers: dict[str, Callable[[Settings], Any]],
        name: str,
        settings: Settings,
        kind: str,
        fallback: Callable[[Settings], Any],
    ) -> Any:
        factory = drivers.get(name.strip().lower())
        if factory is None:
            logger.warning(
                "Unknown %s driver %r, falling back to null (known: %s)",
                kind,
                name,
                ", ".join(sorted(drivers)),
            )
            factory = fallback
        try:
            return factory(settings)
        except Exception:
            logger.exception("Could not build %s driver %r, falling back to null", kind, name)
            return fallback(settings)

    async def start(self) -> None:
        """Start both devices; failures are logged, not raised."""
        for device in (self.sphere, self.projection):
            try:
                await device.start()
            except Exception:
                logger.exception("Could not start device %s", getattr(device, "driver", device))

    async def stop(self) -> None:
        """Stop both devices; failures are logged, not raised."""
        for device in (self.sphere, self.projection):
            try:
                await device.stop()
            except Exception:
                logger.exception("Could not stop device %s", getattr(device, "driver", device))

    async def health(self) -> dict[str, Any]:
        """Collect both device health reports."""
        return {
            "sphere": await self._health(self.sphere),
            "projection": await self._health(self.projection),
        }

    @staticmethod
    async def _health(device: Any) -> dict[str, Any]:
        try:
            return await device.health()
        except Exception:
            logger.exception("Health check failed for %s", getattr(device, "driver", device))
            return {"driver": getattr(device, "driver", "unknown"), "ok": False}
