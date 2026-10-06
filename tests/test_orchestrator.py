"""Orchestrator behaviour, exercised against the null devices."""

from __future__ import annotations

import pytest

from gaia.devices.manager import DeviceManager
from gaia.devices.projection.null import NullProjection
from gaia.devices.sphere.null import NullSphere
from gaia.events import EventBus
from gaia.scenes.models import Scene, SphereState
from gaia.scenes.orchestrator import SceneOrchestrator
from gaia.scenes.registry import SceneRegistry


@pytest.fixture
def sphere() -> NullSphere:
    return NullSphere()


@pytest.fixture
def projection() -> NullProjection:
    return NullProjection()


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def orchestrator(
    sphere: NullSphere, projection: NullProjection, bus: EventBus
) -> SceneOrchestrator:
    return SceneOrchestrator(
        registry=SceneRegistry(),
        devices=DeviceManager(sphere=sphere, projection=projection),
        bus=bus,
    )


async def test_apply_by_name_reaches_both_devices(
    orchestrator: SceneOrchestrator, sphere: NullSphere, projection: NullProjection
) -> None:
    scene = await orchestrator.apply("fire", transition_s=2.0)

    assert scene.name == "fire"
    assert sphere.last_state == scene.sphere
    assert sphere.last_transition_s == 2.0
    assert projection.last_state == scene.projection
    assert projection.last_transition_s == 2.0
    assert orchestrator.current_scene is scene
    assert orchestrator.last_change_at is not None


async def test_apply_is_case_insensitive(orchestrator: SceneOrchestrator) -> None:
    scene = await orchestrator.apply("OCEAN")
    assert scene.name == "ocean"


async def test_apply_accepts_a_scene_object(
    orchestrator: SceneOrchestrator, sphere: NullSphere
) -> None:
    custom = Scene(name="ad-hoc", sphere=SphereState(color="#010203"))
    applied = await orchestrator.apply(custom)
    assert applied is custom
    assert sphere.last_state is not None
    assert sphere.last_state.color == "#010203"


async def test_unknown_scene_raises_key_error(orchestrator: SceneOrchestrator) -> None:
    with pytest.raises(KeyError):
        await orchestrator.apply("does-not-exist")


async def test_current_state_is_a_copy(orchestrator: SceneOrchestrator) -> None:
    scene = await orchestrator.apply("forest")
    assert orchestrator.current_sphere == scene.sphere
    assert orchestrator.current_sphere is not scene.sphere
    assert orchestrator.current_projection is not scene.projection

    assert orchestrator.current_sphere is not None
    orchestrator.current_sphere.brightness = 0.01
    assert scene.sphere.brightness != 0.01


async def test_set_sphere_updates_only_the_given_fields(
    orchestrator: SceneOrchestrator, sphere: NullSphere, projection: NullProjection
) -> None:
    scene = await orchestrator.apply("ocean")
    before_projection_calls = len(projection.applied)

    updated = await orchestrator.set_sphere(color="#ABCDEF", transition_s=0.25)

    assert updated.color == "#ABCDEF"
    assert updated.effect == scene.sphere.effect
    assert updated.brightness == scene.sphere.brightness
    assert orchestrator.current_sphere == updated
    assert sphere.last_state == updated
    assert sphere.last_transition_s == 0.25
    # the projection is untouched by a sphere-only update
    assert len(projection.applied) == before_projection_calls


async def test_set_sphere_rejects_out_of_range_values(
    orchestrator: SceneOrchestrator,
) -> None:
    with pytest.raises(ValueError):
        await orchestrator.set_sphere(brightness=5.0)


async def test_set_sphere_without_a_current_scene_uses_defaults(
    orchestrator: SceneOrchestrator,
) -> None:
    updated = await orchestrator.set_sphere(effect="sparkle")
    assert updated.effect == "sparkle"
    assert updated.color == SphereState().color


async def test_pulse_restores_brightness(
    orchestrator: SceneOrchestrator, sphere: NullSphere
) -> None:
    scene = await orchestrator.apply("idle")
    baseline = scene.sphere.brightness

    await orchestrator.pulse(brightness_delta=0.2, duration_s=0.02)

    boosted, restored = sphere.applied[-2], sphere.applied[-1]
    assert boosted.brightness == pytest.approx(baseline + 0.2)
    assert restored.brightness == pytest.approx(baseline)
    assert sphere.last_transition_s == pytest.approx(0.01)
    # the pulse is transient — it must not become the current state
    assert orchestrator.current_sphere is not None
    assert orchestrator.current_sphere.brightness == pytest.approx(baseline)


async def test_pulse_clamps_to_the_valid_range(
    orchestrator: SceneOrchestrator, sphere: NullSphere
) -> None:
    await orchestrator.apply("fire")  # brightness 0.9
    await orchestrator.pulse(brightness_delta=0.5, duration_s=0.02)
    assert sphere.applied[-2].brightness == 1.0


async def test_pulse_publishes_nothing(orchestrator: SceneOrchestrator, bus: EventBus) -> None:
    await orchestrator.apply("idle")
    before = len(bus.history())
    await orchestrator.pulse(brightness_delta=0.1, duration_s=0.02)
    assert len(bus.history()) == before


async def test_events_are_published(orchestrator: SceneOrchestrator, bus: EventBus) -> None:
    queue = bus.subscribe()

    await orchestrator.apply("cosmos", transition_s=1.5)
    await orchestrator.set_sphere(color="#FFFFFF", transition_s=0.5)

    scene_event = queue.get_nowait()
    assert scene_event.type == "scene_changed"
    assert scene_event.data == {"scene": "cosmos", "transition_s": 1.5}

    sphere_event = queue.get_nowait()
    assert sphere_event.type == "sphere_changed"
    assert sphere_event.data["transition_s"] == 0.5
    assert sphere_event.data["sphere"]["color"] == "#FFFFFF"

    assert [e.type for e in bus.history()] == ["scene_changed", "sphere_changed"]


async def test_state_snapshot(orchestrator: SceneOrchestrator) -> None:
    assert orchestrator.state() == {
        "scene": None,
        "sphere": None,
        "projection": None,
        "last_change_at": None,
    }

    scene = await orchestrator.apply("heart")
    snapshot = orchestrator.state()
    assert snapshot["scene"] == "heart"
    assert snapshot["sphere"] == scene.sphere.model_dump()
    assert snapshot["projection"] == scene.projection.model_dump()
    assert isinstance(snapshot["last_change_at"], str)


async def test_idle_seconds_resets_on_change(orchestrator: SceneOrchestrator) -> None:
    assert orchestrator.idle_seconds() >= 0.0
    await orchestrator.apply("idle")
    assert orchestrator.idle_seconds() < 1.0


async def test_a_failing_device_does_not_break_apply(
    projection: NullProjection, bus: EventBus
) -> None:
    class BrokenSphere(NullSphere):
        async def apply(self, state, transition_s=0.0):  # type: ignore[override]
            raise RuntimeError("no hardware")

    orchestrator = SceneOrchestrator(
        registry=SceneRegistry(),
        devices=DeviceManager(sphere=BrokenSphere(), projection=projection),
        bus=bus,
    )

    scene = await orchestrator.apply("fire")

    assert orchestrator.current_scene is scene
    assert projection.last_state == scene.projection
    assert bus.history()[-1].type == "scene_changed"
