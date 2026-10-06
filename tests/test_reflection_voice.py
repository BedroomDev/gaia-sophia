"""Reflection speaking aloud through the shared speaker (GS-14), against a fake."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from gaia.config import Settings
from gaia.devices.manager import DeviceManager
from gaia.devices.projection.null import NullProjection
from gaia.devices.sphere.null import NullSphere
from gaia.events import EventBus
from gaia.heartbeat.behaviours import (
    REFLECTION_SPOKEN_MAX_CHARS,
    Context,
    Reflection,
    _whole_sentences,
)
from gaia.heartbeat.vitals import VitalsModel
from gaia.scenes.orchestrator import SceneOrchestrator
from gaia.scenes.registry import SceneRegistry

START = datetime(2024, 6, 1, 12, 0, tzinfo=UTC)
MUSING = "I still hear that water. I wish for a tide that carries us all."


class FakeClock:
    def __init__(self, now: datetime = START) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now += timedelta(seconds=seconds)
        return self.now


@dataclass
class FakeHit:
    text: str
    title: str | None = "Circle"
    source: str | None = None
    meta: dict[str, Any] = field(default_factory=lambda: {"section": "Opening > Summary"})


class FakeStore:
    def random_chunk(self) -> FakeHit:
        return FakeHit(text="A circle around the fire.")


class FakeSpeaker:
    """Records interjections; returns a task, or ``None`` when ``refuse``."""

    def __init__(self, *, refuse: bool = False, boom: bool = False) -> None:
        self.calls: list[tuple[str, str]] = []
        self.refuse = refuse
        self.boom = boom
        self.tasks: list[asyncio.Task[None]] = []

    async def interject(self, text: str, *, owner: str = "reflection") -> asyncio.Task[None] | None:
        if self.boom:
            raise RuntimeError("speaker exploded")
        self.calls.append((text, owner))
        if self.refuse:
            return None
        task = asyncio.ensure_future(asyncio.sleep(0))
        self.tasks.append(task)
        return task


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def speaker() -> FakeSpeaker:
    return FakeSpeaker()


def make_ctx(clock: FakeClock, bus: EventBus, speaker: Any, **settings: Any) -> Context:
    orchestrator = SceneOrchestrator(
        registry=SceneRegistry(),
        devices=DeviceManager(sphere=NullSphere(), projection=NullProjection()),
        bus=bus,
    )
    vitals = VitalsModel(clock=clock)
    vitals.last_interaction_at = START - timedelta(seconds=600)
    return Context(
        orchestrator=orchestrator,
        registry=orchestrator.registry,
        vitals=vitals,
        settings=Settings(_env_file=None, openrouter_api_key="", **settings),
        bus=bus,
        store=FakeStore(),
        speaker=speaker,
    )


@pytest.fixture
def on(clock: FakeClock, bus: EventBus, speaker: FakeSpeaker) -> Context:
    return make_ctx(clock, bus, speaker, reflection_voice=True)


@pytest.fixture(autouse=True)
def musing(monkeypatch: pytest.MonkeyPatch) -> dict[str, str | None]:
    state: dict[str, str | None] = {"text": MUSING}

    async def fake_muse(
        text: str, title: str, settings: Settings, client: Any = None
    ) -> str | None:
        return state["text"]

    monkeypatch.setattr("gaia.heartbeat.behaviours.muse", fake_muse)
    return state


def events(bus: EventBus, type: str) -> list[Any]:
    return [e for e in bus.history() if e.type == type]


async def test_default_off_never_speaks(
    clock: FakeClock, bus: EventBus, speaker: FakeSpeaker
) -> None:
    ctx = make_ctx(clock, bus, speaker)
    await Reflection().run(ctx)
    assert speaker.calls == []
    assert events(bus, "thought")[-1].data["spoken"] is False


async def test_on_speaks_a_musing_once(on: Context, bus: EventBus, speaker: FakeSpeaker) -> None:
    await Reflection().run(on)
    assert speaker.calls == [(MUSING, "reflection")]
    assert events(bus, "thought")[-1].data["spoken"] is True


async def test_rate_limit_then_again(on: Context, clock: FakeClock, speaker: FakeSpeaker) -> None:
    reflection = Reflection()
    await reflection.run(on)
    clock.advance(9 * 60)
    await reflection.run(on)
    assert len(speaker.calls) == 1
    clock.advance(61)
    await reflection.run(on)
    assert len(speaker.calls) == 2


async def test_never_in_conversation(on: Context, speaker: FakeSpeaker) -> None:
    on.vitals.in_conversation = True
    await Reflection().run(on)
    assert speaker.calls == []


async def test_quiet_after_interaction(on: Context, clock: FakeClock, speaker: FakeSpeaker) -> None:
    on.vitals.last_interaction_at = clock.now - timedelta(seconds=60)
    await Reflection().run(on)
    assert speaker.calls == []
    clock.advance(61)
    await Reflection().run(on)
    assert len(speaker.calls) == 1


async def test_speaks_in_an_empty_dome_nobody_has_talked_to(
    on: Context, clock: FakeClock, speaker: FakeSpeaker
) -> None:
    on.vitals.last_interaction_at = None
    reflection = Reflection()
    await reflection.run(on)
    assert len(speaker.calls) == 1
    clock.advance(60)
    await reflection.run(on)
    assert len(speaker.calls) == 1
    on.vitals.in_conversation = True
    clock.advance(11 * 60)
    await reflection.run(on)
    assert len(speaker.calls) == 1


async def test_memory_excerpt_is_never_spoken(
    on: Context, bus: EventBus, speaker: FakeSpeaker, musing: dict[str, str | None]
) -> None:
    musing["text"] = None
    await Reflection().run(on)
    assert speaker.calls == []
    last = events(bus, "thought")[-1].data
    assert last["kind"] == "memory"
    assert last["spoken"] is False


async def test_no_speaker_is_harmless(clock: FakeClock, bus: EventBus) -> None:
    ctx = make_ctx(clock, bus, None, reflection_voice=True)
    await Reflection().run(ctx)
    assert events(bus, "thought")[-1].data["spoken"] is False


async def test_refused_interject_keeps_rate_limit_untouched(
    clock: FakeClock, bus: EventBus
) -> None:
    speaker = FakeSpeaker(refuse=True)
    ctx = make_ctx(clock, bus, speaker, reflection_voice=True)
    reflection = Reflection()
    await reflection.run(ctx)
    assert events(bus, "thought")[-1].data["spoken"] is False
    assert reflection._last_spoken_at is None
    speaker.refuse = False
    await reflection.run(ctx)
    assert len(speaker.calls) == 2
    assert events(bus, "thought")[-1].data["spoken"] is True


async def test_voice_events_started_and_ended(
    on: Context, bus: EventBus, speaker: FakeSpeaker
) -> None:
    await Reflection().run(on)
    started = events(bus, "reflection_voice")
    assert started[0].data["state"] == "started"
    assert started[0].data["text"] == MUSING
    await asyncio.gather(*speaker.tasks)
    await asyncio.sleep(0)
    ended = events(bus, "reflection_voice")[-1].data
    assert ended["state"] == "ended"
    assert ended["interrupted"] is False


async def test_voice_event_reports_interruption(on: Context, bus: EventBus) -> None:
    class Hanging(FakeSpeaker):
        async def interject(self, text: str, *, owner: str = "reflection") -> asyncio.Task[None]:
            task = asyncio.ensure_future(asyncio.sleep(60))
            self.tasks.append(task)
            return task

    hanging = Hanging()
    on.speaker = hanging
    await Reflection().run(on)
    hanging.tasks[0].cancel()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert events(bus, "reflection_voice")[-1].data["interrupted"] is True


async def test_throwing_speaker_does_not_break_the_behaviour(
    clock: FakeClock, bus: EventBus
) -> None:
    ctx = make_ctx(clock, bus, FakeSpeaker(boom=True), reflection_voice=True)
    reflection = Reflection()
    await reflection.run(ctx)
    assert events(bus, "thought")[-1].data["spoken"] is False
    assert reflection._last_spoken_at is None


def test_whole_sentences() -> None:
    assert _whole_sentences("One. Two! Three?", 100) == "One. Two! Three?"
    assert _whole_sentences("One. Two is long enough", 12) == "One."
    assert _whole_sentences("no sentence end here", 100) == ""
    assert _whole_sentences("A very long first sentence.", 5) == ""
    assert _whole_sentences("  One.\n\n  Two. ", 100) == "One. Two."


async def test_long_musing_is_cut_at_a_sentence_end(
    on: Context, speaker: FakeSpeaker, musing: dict[str, str | None]
) -> None:
    first = "A" * 200 + "."
    musing["text"] = f"{first} {'B' * 200}."
    await Reflection().run(on)
    assert speaker.calls[0][0] == first
    assert len(speaker.calls[0][0]) <= REFLECTION_SPOKEN_MAX_CHARS


async def test_a_stopped_reflection_is_reported_as_interrupted(
    clock: FakeClock, bus: EventBus
) -> None:
    """A stopped player ends the playback normally, not cancelled — still an interruption."""
    from gaia.conversation.speech import Speaker

    class Voice:
        audio_format = "wav"

        async def synth(self, text: str) -> bytes:
            return b"RIFF"

        async def aclose(self) -> None: ...

    class Player:
        def __init__(self) -> None:
            self.done = asyncio.Event()

        async def play(self, audio: bytes, fmt: str) -> None:
            await self.done.wait()  # returns normally once stopped

        async def stop(self) -> None:
            # Like a real device: stopping lets the playback run out before returning.
            self.done.set()
            for _ in range(5):
                await asyncio.sleep(0)

    speaker = Speaker(Voice(), Player())
    ctx = make_ctx(clock, bus, speaker, reflection_voice=True)
    await Reflection().run(ctx)
    task = speaker._task
    assert task is not None and not task.done()

    await speaker.stop()
    await asyncio.sleep(0)

    assert not task.cancelled()
    assert speaker.was_stopped(task) is True
    assert events(bus, "reflection_voice")[-1].data["interrupted"] is True


async def test_a_reflection_that_finished_is_not_interrupted(
    clock: FakeClock, bus: EventBus
) -> None:
    from gaia.conversation.speech import Speaker

    class Voice:
        audio_format = "wav"

        async def synth(self, text: str) -> bytes:
            return b"RIFF"

        async def aclose(self) -> None: ...

    class Player:
        async def play(self, audio: bytes, fmt: str) -> None:
            return None

        async def stop(self) -> None: ...

    speaker = Speaker(Voice(), Player())
    ctx = make_ctx(clock, bus, speaker, reflection_voice=True)
    await Reflection().run(ctx)
    task = speaker._task
    assert task is not None
    await task
    await asyncio.sleep(0)

    assert speaker.was_stopped(task) is False
    assert events(bus, "reflection_voice")[-1].data["interrupted"] is False
