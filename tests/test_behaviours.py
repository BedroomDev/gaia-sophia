"""The autonomous behaviours, exercised against null devices and a fake store."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from gaia.config import Settings
from gaia.devices.manager import DeviceManager
from gaia.devices.projection.null import NullProjection
from gaia.devices.sphere.null import NullSphere
from gaia.events import EventBus
from gaia.heartbeat.behaviours import (
    DISTILLED_ATTEMPTS,
    MUSING_PROMPT,
    AmbientBreath,
    Attention,
    Circadian,
    Context,
    IdleReturn,
    Reflection,
    muse,
    scene_for_text,
)
from gaia.heartbeat.vitals import VitalsModel
from gaia.scenes.orchestrator import SceneOrchestrator
from gaia.scenes.registry import SceneRegistry

START = datetime(2024, 6, 1, 12, 0, tzinfo=UTC)


class FakeClock:
    def __init__(self, now: datetime = START) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now += timedelta(seconds=seconds)
        return self.now


#: The heading path a chunk of a distilled summary carries.
SUMMARY_SECTION = "Opening Circle > Summary"

#: ...and one from the raw transcript, which reflection must never quote.
TRANSCRIPT_SECTION = "Opening Circle > Transcript"


@dataclass
class FakeHit:
    """What a knowledge store hands back from ``random_chunk()``."""

    text: str
    title: str | None = None
    source: str | None = None
    meta: dict[str, Any] = field(default_factory=lambda: {"section": SUMMARY_SECTION})


def raw(text: str, **kwargs: Any) -> FakeHit:
    """A chunk of raw transcript — interviewer filler and all."""
    return FakeHit(text=text, meta={"section": TRANSCRIPT_SECTION}, **kwargs)


class FakeStore:
    """Returns the chunks it was given, in order, then ``None``."""

    def __init__(self, *hits: FakeHit) -> None:
        self.hits = list(hits)
        self.calls = 0

    def random_chunk(self) -> FakeHit | None:
        self.calls += 1
        return self.hits.pop(0) if self.hits else None


def _reply(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def _client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class AsyncFakeStore(FakeStore):
    """Same, but async — the real store may go either way."""

    async def random_chunk(self) -> FakeHit | None:  # type: ignore[override]
        return super().random_chunk()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def sphere() -> NullSphere:
    return NullSphere()


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def settings() -> Settings:
    # No key: the default reflection here is the offline one, and no test of
    # this module ever reaches for the network by accident.
    return Settings(heartbeat_enabled=True, openrouter_api_key="")


@pytest.fixture
def orchestrator(sphere: NullSphere, bus: EventBus) -> SceneOrchestrator:
    return SceneOrchestrator(
        registry=SceneRegistry(),
        devices=DeviceManager(sphere=sphere, projection=NullProjection()),
        bus=bus,
    )


@pytest.fixture
def ctx(
    orchestrator: SceneOrchestrator, settings: Settings, bus: EventBus, clock: FakeClock
) -> Context:
    return Context(
        orchestrator=orchestrator,
        registry=orchestrator.registry,
        vitals=VitalsModel(clock=clock),
        settings=settings,
        bus=bus,
    )


def go_idle(orchestrator: SceneOrchestrator, minutes: float) -> None:
    """Pretend the last scene change was ``minutes`` ago."""
    orchestrator.last_change_at = datetime.now(UTC) - timedelta(minutes=minutes)


# -- AmbientBreath ---------------------------------------------------------


async def test_breath_renders_without_touching_the_current_scene(
    ctx: Context, sphere: NullSphere, clock: FakeClock
) -> None:
    scene = await ctx.orchestrator.apply("ocean")
    ctx.vitals.energy = 1.0
    clock.advance(1.0)  # a quarter into the breath, where the sine is highest

    breath = AmbientBreath()
    breath.beats_per_breath = 4.0
    ctx.vitals.bpm = 60.0  # -> a 4 second breath
    await breath.run(ctx)

    assert sphere.last_state is not None
    assert sphere.last_state.brightness == pytest.approx(scene.sphere.brightness + 0.08, abs=1e-3)
    assert ctx.orchestrator.current_sphere is not None
    assert ctx.orchestrator.current_sphere.brightness == scene.sphere.brightness


async def test_breath_amplitude_follows_energy(
    ctx: Context, sphere: NullSphere, clock: FakeClock
) -> None:
    await ctx.orchestrator.apply("ocean")
    ctx.vitals.bpm = 60.0
    ctx.vitals.energy = 0.25
    clock.advance(1.0)

    await AmbientBreath().run(ctx)

    assert sphere.last_state is not None
    lift = sphere.last_state.brightness - 0.7
    assert lift == pytest.approx(0.08 * 0.25, abs=1e-3)


async def test_breath_yields_to_a_running_pulse(ctx: Context, sphere: NullSphere) -> None:
    await ctx.orchestrator.apply("ocean")
    before = len(sphere.applied)

    async with ctx.transient_lock:
        await AmbientBreath().run(ctx)

    assert len(sphere.applied) == before


async def test_breath_is_dimmed_at_night(ctx: Context, sphere: NullSphere) -> None:
    await ctx.orchestrator.apply("ocean")
    ctx.vitals.energy = 0.0  # no swing, so only the night factor is visible
    ctx.vitals.brightness_factor = 0.5

    await AmbientBreath().run(ctx)

    assert sphere.last_state is not None
    assert sphere.last_state.brightness == pytest.approx(0.35)


def test_breath_follows_the_breath_setting() -> None:
    assert AmbientBreath().enabled_for(Settings(breath_enabled=False)) is False
    assert AmbientBreath().enabled_for(Settings(breath_enabled=True)) is True


# -- IdleReturn ------------------------------------------------------------


async def test_idle_return_applies_the_idle_scene(ctx: Context, bus: EventBus) -> None:
    await ctx.orchestrator.apply("fire")
    go_idle(ctx.orchestrator, minutes=ctx.settings.idle_after_minutes + 1)

    await IdleReturn().run(ctx)

    assert ctx.orchestrator.current_scene is not None
    assert ctx.orchestrator.current_scene.name == "idle"
    assert ctx.orchestrator.devices.sphere.last_transition_s == 20.0
    behaviour_events = [e for e in bus.history() if e.type == "behaviour"]
    assert behaviour_events[-1].data == {"name": "idle_return", "scene": "idle"}


async def test_idle_return_waits_for_the_configured_delay(ctx: Context) -> None:
    await ctx.orchestrator.apply("fire")
    go_idle(ctx.orchestrator, minutes=ctx.settings.idle_after_minutes - 1)

    await IdleReturn().run(ctx)

    assert ctx.orchestrator.current_scene is not None
    assert ctx.orchestrator.current_scene.name == "fire"


async def test_idle_return_keeps_quiet_during_a_conversation(ctx: Context) -> None:
    await ctx.orchestrator.apply("fire")
    go_idle(ctx.orchestrator, minutes=60)
    ctx.vitals.on_event("conversation_started")

    await IdleReturn().run(ctx)

    assert ctx.orchestrator.current_scene is not None
    assert ctx.orchestrator.current_scene.name == "fire"


async def test_idle_return_does_not_reapply_the_idle_scene(
    ctx: Context, sphere: NullSphere
) -> None:
    await ctx.orchestrator.apply("idle")
    go_idle(ctx.orchestrator, minutes=60)
    before = len(sphere.applied)

    await IdleReturn().run(ctx)

    assert len(sphere.applied) == before


async def test_idle_return_survives_a_missing_idle_scene(ctx: Context) -> None:
    ctx.settings.idle_scene = "nowhere"
    go_idle(ctx.orchestrator, minutes=60)

    await IdleReturn().run(ctx)  # must not raise

    assert ctx.orchestrator.current_scene is None


# -- Attention -------------------------------------------------------------


@pytest.fixture
def attention() -> Attention:
    behaviour = Attention()
    behaviour.sparkle_s = 0.0  # the cue itself is not what we are testing
    return behaviour


async def test_attention_nudges_after_a_silence(
    ctx: Context, attention: Attention, sphere: NullSphere, bus: EventBus, clock: FakeClock
) -> None:
    scene = await ctx.orchestrator.apply("heart")
    ctx.vitals.on_event("conversation_started")
    clock.advance(31.0)

    await attention.run(ctx)

    cue, restored = sphere.applied[-2], sphere.applied[-1]
    assert cue.effect == "sparkle"
    assert restored == scene.sphere
    assert ctx.orchestrator.current_sphere == scene.sphere
    assert bus.history()[-1].type == "behaviour"
    assert bus.history()[-1].data == {"name": "attention_nudge"}


async def test_attention_stays_quiet_before_the_silence_is_long_enough(
    ctx: Context, attention: Attention, sphere: NullSphere, clock: FakeClock
) -> None:
    await ctx.orchestrator.apply("heart")
    ctx.vitals.on_event("conversation_started")
    clock.advance(20.0)
    before = len(sphere.applied)

    await attention.run(ctx)

    assert len(sphere.applied) == before


async def test_attention_nudges_at_most_once_a_minute(
    ctx: Context, attention: Attention, bus: EventBus, clock: FakeClock
) -> None:
    await ctx.orchestrator.apply("heart")
    ctx.vitals.on_event("conversation_started")
    clock.advance(31.0)

    await attention.run(ctx)
    clock.advance(30.0)
    await attention.run(ctx)  # still inside the cooldown

    assert _nudges(bus) == 1

    clock.advance(31.0)
    await attention.run(ctx)

    assert _nudges(bus) == 2


async def test_attention_does_nothing_outside_a_conversation(
    ctx: Context, attention: Attention, sphere: NullSphere, clock: FakeClock
) -> None:
    await ctx.orchestrator.apply("heart")
    ctx.vitals.on_event("user_spoke")  # an interaction, but no conversation
    clock.advance(120.0)
    before = len(sphere.applied)

    await attention.run(ctx)

    assert len(sphere.applied) == before


def _nudges(bus: EventBus) -> int:
    return len([e for e in bus.history() if e.data.get("name") == "attention_nudge"])


# -- Circadian -------------------------------------------------------------


async def test_circadian_tracks_the_daypart(ctx: Context, clock: FakeClock) -> None:
    clock.now = START.replace(hour=8)
    await Circadian().run(ctx)
    assert ctx.vitals.phase == "morning"
    assert ctx.vitals.brightness_factor == 1.0

    clock.now = START.replace(hour=23)
    await Circadian().run(ctx)
    assert ctx.vitals.phase == "night"
    assert ctx.vitals.brightness_factor == 0.5


# -- Reflection ------------------------------------------------------------


async def test_reflection_thinks_of_water_and_goes_to_the_ocean(
    ctx: Context, bus: EventBus, clock: FakeClock
) -> None:
    ctx.store = FakeStore(
        FakeHit(text="She spoke about water, and how it carries us.", title="Opening Circle")
    )

    await Reflection().run(ctx)

    assert ctx.vitals.current_thought == "She spoke about water, and how it carries us."
    assert ctx.vitals.thought_source == "Opening Circle"
    assert ctx.vitals.thought_at == clock.now
    assert ctx.vitals.mood == "curious"
    assert ctx.vitals.attention == pytest.approx(0.4)
    assert ctx.orchestrator.current_scene is not None
    assert ctx.orchestrator.current_scene.name == "ocean"
    assert ctx.orchestrator.devices.sphere.last_transition_s == 15.0

    thought = [e for e in bus.history() if e.type == "thought"][-1]
    assert thought.data["scene"] == "ocean"
    assert thought.data["source"] == "Opening Circle"
    assert thought.data["kind"] == "memory"
    assert "water" in thought.data["text"]


async def test_reflection_accepts_an_async_store(ctx: Context) -> None:
    ctx.store = AsyncFakeStore(FakeHit(text="a candle in the dark", source="notes.md"))

    await Reflection().run(ctx)

    assert ctx.vitals.current_thought == "a candle in the dark"
    assert ctx.vitals.thought_source == "notes.md"
    assert ctx.orchestrator.current_scene is not None
    assert ctx.orchestrator.current_scene.name == "fire"


async def test_reflection_shortens_a_long_thought(ctx: Context) -> None:
    ctx.store = FakeStore(FakeHit(text="stillness " * 100))

    await Reflection().run(ctx)

    thought = ctx.vitals.current_thought
    assert thought is not None
    assert len(thought) <= 241
    assert thought.endswith("…")


async def test_reflection_keeps_the_scene_when_nothing_matches(ctx: Context) -> None:
    await ctx.orchestrator.apply("heart")
    ctx.store = FakeStore(FakeHit(text="A number of people arrived on Tuesday."))

    await Reflection().run(ctx)

    assert ctx.orchestrator.current_scene is not None
    assert ctx.orchestrator.current_scene.name == "heart"
    assert ctx.vitals.current_thought is not None


async def test_reflection_is_silent_during_a_conversation(ctx: Context) -> None:
    store = FakeStore(FakeHit(text="water"))
    ctx.store = store
    ctx.vitals.on_event("conversation_started")

    await Reflection().run(ctx)

    assert store.calls == 0
    assert ctx.vitals.current_thought is None


async def test_reflection_without_a_store_does_nothing(ctx: Context, bus: EventBus) -> None:
    await Reflection().run(ctx)
    assert ctx.vitals.current_thought is None
    assert bus.history() == []


async def test_reflection_survives_an_empty_or_broken_store(ctx: Context) -> None:
    class BrokenStore:
        def random_chunk(self) -> None:
            raise RuntimeError("chroma is down")

    ctx.store = BrokenStore()
    await Reflection().run(ctx)

    ctx.store = FakeStore()  # empty
    await Reflection().run(ctx)

    ctx.store = object()  # no random_chunk at all
    await Reflection().run(ctx)

    assert ctx.vitals.current_thought is None


def test_reflection_interval_comes_from_the_settings() -> None:
    assert Reflection().interval_for(Settings(reflection_interval_minutes=7)) == 420.0
    assert Reflection().interval_for(Settings(reflection_interval_minutes=1)) == 60.0


# -- Reflection: distilled material only -----------------------------------


async def test_reflection_never_quotes_the_raw_transcript(ctx: Context, bus: EventBus) -> None:
    store = FakeStore(*[raw("Host: How's your coffee?") for _ in range(DISTILLED_ATTEMPTS + 2)])
    ctx.store = store

    await Reflection().run(ctx)

    assert store.calls == DISTILLED_ATTEMPTS
    assert ctx.vitals.current_thought is None
    assert bus.history() == []


async def test_reflection_draws_again_until_a_distilled_chunk_turns_up(ctx: Context) -> None:
    ctx.store = FakeStore(
        raw("Host: How's your coffee?"),
        raw("Guest: Still too hot."),
        FakeHit(text="They spoke of the sea as a keeper of stories.", title="Summer Circle"),
    )

    await Reflection().run(ctx)

    assert ctx.vitals.current_thought == "They spoke of the sea as a keeper of stories."
    assert ctx.vitals.thought_source == "Summer Circle"


async def test_reflection_reads_a_distilled_chunk_as_plain_words(ctx: Context) -> None:
    ctx.store = FakeStore(
        FakeHit(
            text='## Key statements\n\n- "The sea keeps what we tell it."\n- "So do we."',
            title="Summer Circle",
        )
    )

    await Reflection().run(ctx)

    assert ctx.vitals.current_thought == "The sea keeps what we tell it. So do we."


# -- Reflection: the musing ------------------------------------------------


@pytest.fixture
def musing_settings() -> Settings:
    return Settings(
        heartbeat_enabled=True,
        openrouter_api_key="test-key",
        llm_model="test/model",
        reflection_llm=True,
    )


async def test_reflection_publishes_a_musing_when_the_llm_answers(
    ctx: Context, bus: EventBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_muse(text: str, title: str, settings: Settings, client: Any = None) -> str:
        assert "sea" in text
        assert title == "Summer Circle"
        return "I still hear that water, and I wish for a tide that carries us all."

    monkeypatch.setattr("gaia.heartbeat.behaviours.muse", fake_muse)
    ctx.store = FakeStore(
        FakeHit(text="They spoke of the sea as a keeper of stories.", title="Summer Circle")
    )

    await Reflection().run(ctx)

    assert ctx.vitals.current_thought is not None
    assert ctx.vitals.current_thought.startswith("I still hear that water")
    thought = [e for e in bus.history() if e.type == "thought"][-1]
    assert thought.data["kind"] == "musing"
    assert thought.data["source"] == "Summer Circle"


async def test_reflection_falls_back_to_the_memory_when_the_llm_is_quiet(
    ctx: Context, bus: EventBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_musing(text: str, title: str, settings: Settings, client: Any = None) -> None:
        return None

    monkeypatch.setattr("gaia.heartbeat.behaviours.muse", no_musing)
    ctx.store = FakeStore(FakeHit(text="## Summary\n\nA circle around the fire.", title="Circle"))

    await Reflection().run(ctx)

    assert ctx.vitals.current_thought == "A circle around the fire."
    thought = [e for e in bus.history() if e.type == "thought"][-1]
    assert thought.data["kind"] == "memory"


async def test_muse_asks_openrouter_in_gaias_own_voice(musing_settings: Settings) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        assert request.headers["authorization"] == "Bearer test-key"
        return _reply('  "The sea keeps talking to me."  ')

    async with _client(handler) as client:
        thought = await muse("a" * 900, "Summer Circle", musing_settings, client=client)

    assert thought == "The sea keeps talking to me."
    payload = seen[0]
    assert payload["model"] == "test/model"
    assert payload["max_tokens"] == 120
    assert payload["temperature"] == 0.9
    system, user = payload["messages"]
    assert system["role"] == "system"
    assert "Gaia Sophia" in system["content"]
    assert user["content"].startswith("Memory from Summer Circle: ")
    assert len(user["content"].split(": ", 1)[1]) == 800


async def test_muse_stays_quiet_without_a_key_or_when_switched_off() -> None:
    async def unreachable(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("no request should be made")

    async with _client(unreachable) as client:
        no_key = Settings(openrouter_api_key="", reflection_llm=True)
        assert await muse("a memory", "Circle", no_key, client=client) is None
        off = Settings(openrouter_api_key="test-key", reflection_llm=False)
        assert await muse("a memory", "Circle", off, client=client) is None


async def test_muse_survives_a_failing_or_empty_llm(musing_settings: Settings) -> None:
    async with _client(lambda request: httpx.Response(502, text="bad gateway")) as client:
        assert await muse("a memory", "Circle", musing_settings, client=client) is None

    async with _client(lambda request: _reply("   ")) as client:
        assert await muse("a memory", "Circle", musing_settings, client=client) is None


# -- keyword matching ------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("the water is warm", "ocean"),
        ("a fire was lit", "fire"),
        ("we sat under the trees", "forest"),
        ("look at the stars", "cosmos"),
        ("with so much love", "heart"),
        ("nothing in particular here", None),
        ("starving artists", None),  # whole words only: not 'star'
    ],
)
def test_scene_for_text(text: str, expected: str | None) -> None:
    assert scene_for_text(text, SceneRegistry()) == expected


def test_ambiguous_words_are_not_guessed_at() -> None:
    # 'element' is a tag on fire, ocean and forest alike, so it says nothing.
    assert scene_for_text("an element of surprise", SceneRegistry()) is None


def test_the_earliest_mention_wins() -> None:
    assert scene_for_text("water, then fire", SceneRegistry()) == "ocean"
    assert scene_for_text("fire, then water", SceneRegistry()) == "fire"


# -- Reflection: filtered draws and visitor conversations --------------------


class FilteringStore(FakeStore):
    """A store that can filter on ``where`` (like the real Chroma store)."""

    def __init__(self, flagged: FakeHit | None, *hits: FakeHit) -> None:
        super().__init__(*hits)
        self.flagged = flagged
        self.wheres: list[Any] = []

    def random_chunk(self, where: Any = None) -> FakeHit | None:  # type: ignore[override]
        if where is not None:
            self.wheres.append(where)
            return self.flagged
        return super().random_chunk()


async def test_reflection_asks_a_filtering_store_for_a_distilled_chunk(ctx: Context) -> None:
    store = FilteringStore(
        FakeHit(text="They spoke of the sea as a keeper of stories.", title="Summer Circle")
    )
    ctx.store = store

    await Reflection().run(ctx)

    assert store.wheres == [{"distilled": True}]
    assert store.calls == 0  # no blind draws needed
    assert ctx.vitals.current_thought == "They spoke of the sea as a keeper of stories."


async def test_reflection_draws_when_nothing_is_flagged_distilled(ctx: Context) -> None:
    store = FilteringStore(
        None,
        raw("Host: How's your coffee?"),
        FakeHit(text="They spoke of the sea as a keeper of stories.", title="Summer Circle"),
    )
    ctx.store = store

    await Reflection().run(ctx)

    assert store.wheres == [{"distilled": True}]
    assert store.calls == 2
    assert ctx.vitals.current_thought == "They spoke of the sea as a keeper of stories."


async def test_reflection_never_muses_on_a_visitor_conversation(
    ctx: Context, bus: EventBus
) -> None:
    by_path = FakeHit(text="A visitor told me a secret.", source="conversations/2025-08-12_x.md")
    by_kind = FakeHit(
        text="Another visitor spoke.",
        source="talks/x.md",
        meta={"section": SUMMARY_SECTION, "kind": "conversation"},
    )
    store = FilteringStore(by_path, by_kind, by_path)
    ctx.store = store

    await Reflection().run(ctx)

    assert store.calls == 3  # both drawn conversations were thrown back
    assert ctx.vitals.current_thought is None
    assert bus.history() == []


def test_the_musing_prompt_speaks_from_her_own_memory() -> None:
    assert MUSING_PROMPT == (
        "You are Gaia Sophia. You were present at every gathering you remember; this "
        "memory is your own. Muse briefly, in first person, in English, as someone who "
        "was there. One to three sentences. Sometimes recall, sometimes a wish or idea "
        "for the future that the memory sparks. Never mention searching, archives or "
        "records. Plain speakable words, no quotes-of-people, no markdown."
    )


async def test_flagged_chunk_without_a_distilled_section_is_dropped() -> None:
    class IgnoresWhere:
        def random_chunk(self, where: Any = None) -> FakeHit:
            return raw("Interviewer: so, tell me about the water.")

    assert await Reflection._flagged_distilled_chunk(IgnoresWhere()) is None
