"""Driver selection, lifecycle and health reporting."""

from __future__ import annotations

import pytest

from gaia.config import Settings
from gaia.devices.manager import PROJECTION_DRIVERS, SPHERE_DRIVERS, DeviceManager
from gaia.devices.projection.null import NullProjection
from gaia.devices.projection.osc import OscProjection
from gaia.devices.sphere.mqtt import MqttSphere
from gaia.devices.sphere.null import NullSphere
from gaia.devices.sphere.wled import WledSphere


def make_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "sphere_driver": "null",
        "projection_driver": "null",
        "wled_host": "192.168.1.50",
        "mqtt_host": "broker.local",
        "mqtt_port": 1884,
        "mqtt_topic": "gaia/test",
        "osc_host": "10.0.0.5",
        "osc_port": 9001,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)  # type: ignore[arg-type]


def test_default_drivers_are_null() -> None:
    manager = DeviceManager.from_settings(make_settings())
    assert isinstance(manager.sphere, NullSphere)
    assert isinstance(manager.projection, NullProjection)


def test_wled_driver_gets_its_host() -> None:
    manager = DeviceManager.from_settings(make_settings(sphere_driver="wled"))
    assert isinstance(manager.sphere, WledSphere)
    assert manager.sphere.host == "192.168.1.50"
    assert manager.sphere.base_url == "http://192.168.1.50"


def test_mqtt_driver_gets_broker_and_topic() -> None:
    manager = DeviceManager.from_settings(make_settings(sphere_driver="mqtt"))
    assert isinstance(manager.sphere, MqttSphere)
    assert (manager.sphere.host, manager.sphere.port) == ("broker.local", 1884)
    assert manager.sphere.topic == "gaia/test"


def test_osc_driver_gets_host_and_port() -> None:
    manager = DeviceManager.from_settings(make_settings(projection_driver="osc"))
    assert isinstance(manager.projection, OscProjection)
    assert (manager.projection.host, manager.projection.port) == ("10.0.0.5", 9001)
    assert manager.projection.prefix == "/gaia"


def test_driver_names_are_normalised() -> None:
    manager = DeviceManager.from_settings(
        make_settings(sphere_driver=" WLED ", projection_driver="OSC")
    )
    assert isinstance(manager.sphere, WledSphere)
    assert isinstance(manager.projection, OscProjection)


def test_unknown_drivers_fall_back_to_null(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        manager = DeviceManager.from_settings(
            make_settings(sphere_driver="hologram", projection_driver="laser")
        )
    assert isinstance(manager.sphere, NullSphere)
    assert isinstance(manager.projection, NullProjection)
    assert "hologram" in caplog.text
    assert "laser" in caplog.text


def test_registries_cover_the_documented_drivers() -> None:
    assert set(SPHERE_DRIVERS) == {"null", "wled", "mqtt"}
    assert set(PROJECTION_DRIVERS) == {"null", "osc"}


async def test_lifecycle_and_health_with_null_devices() -> None:
    manager = DeviceManager(sphere=NullSphere(), projection=NullProjection())
    await manager.start()
    assert await manager.health() == {
        "sphere": {"driver": "null", "ok": True},
        "projection": {"driver": "null", "ok": True},
    }
    await manager.stop()


async def test_a_broken_device_does_not_break_startup_or_health() -> None:
    class BrokenSphere(NullSphere):
        async def start(self) -> None:
            raise RuntimeError("no hardware")

        async def stop(self) -> None:
            raise RuntimeError("no hardware")

        async def health(self) -> dict[str, object]:
            raise RuntimeError("no hardware")

    manager = DeviceManager(sphere=BrokenSphere(), projection=NullProjection())
    await manager.start()
    health = await manager.health()
    assert health["sphere"] == {"driver": "null", "ok": False}
    assert health["projection"]["ok"] is True
    await manager.stop()
