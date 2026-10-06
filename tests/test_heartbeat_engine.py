"""The heartbeat engine: pulse, scheduling, notifications and self-description."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest

from gaia.config import Settings
from gaia.devices.manager import DeviceManager
from gaia.devices.projection.null import NullProjection
from gaia.devices.sphere.null import NullSphere
from gaia.events import EventBus
from gaia.heartbeat.engine import HeartbeatEngine, humanise_duration
from gaia.heartbeat.scheduler import TICK_JOB_ID
from gaia.heartbeat.vitals import VitalsModel
from gaia.scenes.orchestrator import SceneOrchestrator
from gaia.scenes.registry import SceneRegistry

START = datetime(2024, 6, 1, 12, 0, tzinfo=UTC)

#: Absurdly fast, so a test beats ten times a second instead of once.
TEST_BPM = 600.0


class FakeClock:
    def __init__(self, now: datetime = START) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now += timedelta(seconds=seconds)
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def sphere() -> NullSphere:
    return NullSphere()


@pytest.fixture
def orchestrator(sphere: NullSphere, bus: EventBus) -> SceneOrchestrator:
    return SceneOrchestrator(
        registry=SceneRegistry(),
        devices=DeviceManager(sphere=sphere, projection=NullProjection()),
        bus=bus,
    )


def build_engine(
    orchestrator: SceneOrchestrator, bus: EventBus, clock: FakeClock, **overrides: object
) -> HeartbeatEngine:
    settings = Settings(**{"heartbeat_enabled": True, **overrides})  # type: ignore[arg-type]
    vitals = VitalsModel(clock=clock)
    vitals.bpm = TEST_BPM
    return HeartbeatEngine(
        orchestrator=orchestrator,
        registry=orchestrator.registry,
        vitals=vitals,
        settings=settings,
        bus=bus,
    )


@pytest.fixture
async def engine(
    orchestrator: SceneOrchestrator, bus: EventBus, clock: FakeClock
) -> AsyncIterator[HeartbeatEngine]:
    built = build_engine(orchestrator, bus, clock)
    yield built
    await built.stop()


async def wait_for_beats(engine: HeartbeatEngine, count: int, timeout_s: float = 2.0) -> None:
    """Give the pulse loop a moment to produce ``count`` beats."""
    deadline = asyncio.get_running_loop().time() + timeout_s
    while engine.vitals.beats < count:
        if asyncio.get_running_loop().time() > deadline:
            pytest.fail(f"only {engine.vitals.beats} beats after {timeout_s}s")
        await asyncio.sleep(0.01)


# -- lifecycle -------------------------------------------------------------


async def test_the_heart_beats_and_says_so(engine: HeartbeatEngine, bus: EventBus) -> None:
    queue = bus.subscribe()
    await engine.orchestrator.apply("idle")
    await engine.start()

    await wait_for_beats(engine, 2)
    await engine.stop()

    assert engine.vitals.beats >= 2
    beats = [e for e in bus.history() if e.type == "beat"]
    assert len(beats) >= 2
    assert beats[0].data["bpm"] == pytest.approx(TEST_BPM, abs=1.0)
    assert [e.data["beats"] for e in beats] == list(range(1, len(beats) + 1))
    assert queue.qsize() > 0


async def test_a_beat_is_visible_but_transient(engine: HeartbeatEngine, sphere: NullSphere) -> None:
    scene = await engine.orchestrator.apply("idle")
    await engine.start()
    await wait_for_beats(engine, 2)
    await engine.stop()

    brightnesses = [state.brightness for state in sphere.applied]
    assert max(brightnesses) > scene.sphere.brightness
    assert engine.orchestrator.current_sphere is not None
    assert engine.orchestrator.current_sphere.brightness == scene.sphere.brightness


async def test_stop_is_idempotent_and_leaves_nothing_running(engine: HeartbeatEngine) -> None:
    await engine.start()
    await wait_for_beats(engine, 1)
    await engine.stop()
    await engine.stop()

    assert engine.running is False
    assert engine.scheduler is None
    assert bus_is_clean(engine)


def bus_is_clean(engine: HeartbeatEngine) -> bool:
    return engine.bus.subscriber_count == 0


async def test_starting_twice_is_harmless(engine: HeartbeatEngine) -> None:
    await engine.start()
    await engine.start()
    assert engine.bus.subscriber_count == 1


async def test_every_behaviour_gets_a_job(engine: HeartbeatEngine) -> None:
    await engine.start()

    assert engine.scheduler is not None
    job_ids = {job.id for job in engine.scheduler.get_jobs()}
    assert TICK_JOB_ID in job_ids
    assert {b.name for b in engine.behaviours} <= job_ids


async def test_disabled_heartbeat_still_tracks_vitals(
    orchestrator: SceneOrchestrator, bus: EventBus, clock: FakeClock, sphere: NullSphere
) -> None:
    engine = build_engine(orchestrator, bus, clock, heartbeat_enabled=False)
    await engine.start()
    await asyncio.sleep(0.05)

    assert engine.scheduler is not None
    assert {job.id for job in engine.scheduler.get_jobs()} == {TICK_JOB_ID}
    assert engine.vitals.beats == 0
    assert [e for e in bus.history() if e.type == "beat"] == []
    assert sphere.applied == []

    await engine.tick()  # the tick job would do exactly this
    assert engine.vitals.mood == "resting"

    await engine.stop()


async def test_pulse_can_be_switched_off(
    orchestrator: SceneOrchestrator, bus: EventBus, clock: FakeClock, sphere: NullSphere
) -> None:
    engine = build_engine(orchestrator, bus, clock, pulse_enabled=False, breath_enabled=False)
    await engine.start()
    await wait_for_beats(engine, 2)
    await engine.stop()

    assert engine.vitals.beats >= 2  # she still keeps time
    assert sphere.applied == []  # she just does not show it


# -- events ----------------------------------------------------------------


async def test_notify_updates_the_vitals_and_the_bus(
    engine: HeartbeatEngine, bus: EventBus, clock: FakeClock
) -> None:
    event = engine.notify("conversation_started", conversation_id="abc")

    assert engine.vitals.in_conversation is True
    assert engine.vitals.attention == 1.0
    assert engine.vitals.last_interaction_at == clock.now
    assert event.type == "conversation_started"
    assert bus.history()[-1].data == {"conversation_id": "abc"}

    engine.notify("conversation_ended")
    assert engine.vitals.in_conversation is False


async def test_scene_changes_published_elsewhere_still_register(
    engine: HeartbeatEngine,
) -> None:
    await engine.start()
    before = engine.vitals.energy

    await engine.orchestrator.apply("fire")  # publishes on the bus, not via notify()
    await asyncio.sleep(0.05)

    assert engine.vitals.energy == pytest.approx(before + 0.05)
    assert engine.vitals.last_interaction_at is None  # a scene change is not company


async def test_beats_are_not_fed_back_into_the_vitals(engine: HeartbeatEngine) -> None:
    await engine.start()
    await wait_for_beats(engine, 3)
    await engine.stop()

    assert engine.vitals.last_interaction_at is None


# -- speaking about herself ------------------------------------------------


async def test_describe_for_speech(engine: HeartbeatEngine, clock: FakeClock) -> None:
    engine.notify("user_spoke")
    engine.notify("conversation_ended")
    clock.advance(40 * 60)
    engine.vitals.tick(40 * 60)
    engine.vitals.bpm = 48.0
    engine.vitals.remember_thought("the way water finds its level", source="Opening Circle")

    spoken = engine.describe_for_speech()

    assert isinstance(spoken, str)
    assert "48 beats a minute" in spoken
    assert "40 minutes since anyone spoke to me" in spoken
    assert "the way water finds its level" in spoken
    assert "Opening Circle" in spoken
    assert spoken.startswith("I'm ")


async def test_describe_for_speech_before_anyone_arrives(engine: HeartbeatEngine) -> None:
    spoken = engine.describe_for_speech()

    assert "Nobody has spoken to me yet." in spoken
    assert "beats a minute" in spoken


async def test_describe_for_speech_during_a_conversation(engine: HeartbeatEngine) -> None:
    engine.notify("conversation_started")
    spoken = engine.describe_for_speech()

    assert "We're in the middle of a conversation." in spoken


def test_snapshot_matches_the_vitals(engine: HeartbeatEngine) -> None:
    engine.vitals.beats = 12
    snapshot = engine.snapshot()

    assert snapshot.beats == 12
    assert snapshot.bpm == pytest.approx(TEST_BPM)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "a few seconds"),
        (44, "a few seconds"),
        (60, "a minute"),
        (150, "2 minutes"),
        (40 * 60, "40 minutes"),
        (60 * 60, "about an hour"),
        (5 * 3600, "5 hours"),
        (30 * 3600, "a day"),
        (72 * 3600, "3 days"),
    ],
)
def test_humanise_duration(seconds: float, expected: str) -> None:
    assert humanise_duration(seconds) == expected
