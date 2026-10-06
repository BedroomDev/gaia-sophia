"""Vital signs: decay, mood transitions, pulse easing and dayparts."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from gaia.heartbeat.vitals import (
    CIRCADIAN_ENERGY,
    MOOD_BPM,
    VitalsModel,
    mood_for,
    phase_for,
    target_bpm,
)

START = datetime(2024, 6, 1, 12, 0, tzinfo=UTC)


class FakeClock:
    """A clock the tests move by hand."""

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
def vitals(clock: FakeClock) -> VitalsModel:
    return VitalsModel(clock=clock)


# -- pure functions --------------------------------------------------------


@pytest.mark.parametrize(
    ("hour", "expected"),
    [
        (0, "night"),
        (4, "night"),
        (5, "morning"),
        (10, "morning"),
        (11, "day"),
        (16, "day"),
        (17, "evening"),
        (21, "evening"),
        (22, "night"),
        (23, "night"),
    ],
)
def test_phase_for_covers_the_day(hour: int, expected: str) -> None:
    assert phase_for(START.replace(hour=hour)) == expected


def test_target_bpm_follows_the_mood() -> None:
    for mood, base in MOOD_BPM.items():
        assert target_bpm(mood, 0.5) == pytest.approx(base)
    assert target_bpm("resting", 1.0) > target_bpm("resting", 0.5)
    assert target_bpm("resting", 0.0) < target_bpm("resting", 0.5)
    assert target_bpm("excited", 0.5) > target_bpm("resting", 0.5)


def test_target_bpm_energy_span_is_bounded() -> None:
    assert target_bpm("resting", 1.0) == pytest.approx(MOOD_BPM["resting"] + 6.0)
    assert target_bpm("resting", 0.0) == pytest.approx(MOOD_BPM["resting"] - 6.0)


@pytest.mark.parametrize(
    ("attention", "energy", "in_conversation", "expected"),
    [
        (1.0, 0.9, True, "excited"),
        (0.2, 0.9, True, "engaged"),
        (1.0, 0.1, True, "engaged"),  # somebody is here, tired or not
        (0.0, 0.2, False, "tired"),
        (0.9, 0.8, False, "attentive"),
        (0.4, 0.8, False, "curious"),
        (0.0, 0.8, False, "resting"),
    ],
)
def test_mood_for(attention: float, energy: float, in_conversation: bool, expected: str) -> None:
    assert mood_for(attention, energy, in_conversation) == expected


# -- decay -----------------------------------------------------------------


def test_attention_decays_when_nobody_is_talking(vitals: VitalsModel) -> None:
    vitals.on_event("user_spoke")
    assert vitals.attention == 1.0

    vitals.tick(90.0)  # exactly one time constant
    assert vitals.attention == pytest.approx(0.3679, abs=1e-3)

    vitals.tick(900.0)
    assert vitals.attention < 0.01


def test_attention_holds_during_a_conversation(vitals: VitalsModel) -> None:
    vitals.on_event("conversation_started")
    vitals.tick(600.0)
    assert vitals.attention == 1.0

    vitals.on_event("conversation_ended")
    vitals.tick(600.0)
    assert vitals.attention < 0.01


def test_energy_drifts_toward_the_circadian_baseline(clock: FakeClock) -> None:
    vitals = VitalsModel(clock=clock, energy=1.0)
    vitals.phase = "night"

    vitals.tick(600.0)
    assert vitals.energy < 1.0
    assert vitals.energy > CIRCADIAN_ENERGY["night"]

    vitals.tick(6000.0)
    assert vitals.energy == pytest.approx(CIRCADIAN_ENERGY["night"], abs=0.01)


def test_energy_climbs_toward_a_higher_baseline(clock: FakeClock) -> None:
    vitals = VitalsModel(clock=clock, energy=0.1)
    vitals.phase = "day"
    vitals.tick(6000.0)
    assert vitals.energy == pytest.approx(CIRCADIAN_ENERGY["day"], abs=0.01)


def test_bpm_eases_instead_of_jumping(vitals: VitalsModel) -> None:
    resting_bpm = vitals.bpm
    vitals.on_event("conversation_started")
    target = target_bpm(vitals.mood, vitals.energy)

    vitals.tick(0.5)
    after_half_a_second = vitals.bpm
    assert resting_bpm < after_half_a_second < target  # part of the way, not all of it

    vitals.tick(8.0)
    assert after_half_a_second < vitals.bpm < target

    vitals.tick(60.0)
    assert vitals.bpm == pytest.approx(target_bpm(vitals.mood, vitals.energy), abs=0.5)


def test_mood_is_recomputed_on_every_tick(vitals: VitalsModel) -> None:
    vitals.on_event("user_spoke")
    vitals.tick(0.0)
    assert vitals.mood == "attentive"

    vitals.tick(300.0)
    assert vitals.mood == "resting"


# -- events ----------------------------------------------------------------


def test_conversation_started_lifts_everything(vitals: VitalsModel, clock: FakeClock) -> None:
    before = vitals.energy
    vitals.on_event("conversation_started")

    assert vitals.in_conversation is True
    assert vitals.attention == 1.0
    assert vitals.energy == pytest.approx(before + 0.15)
    assert vitals.last_interaction_at == clock.now
    assert vitals.mood in {"engaged", "excited"}


def test_agent_spoke_never_lowers_attention(vitals: VitalsModel) -> None:
    vitals.attention = 0.95
    vitals.on_event("agent_spoke")
    assert vitals.attention == 0.95

    vitals.attention = 0.1
    vitals.on_event("agent_spoke")
    assert vitals.attention == 0.8


def test_tool_used_and_scene_changed(vitals: VitalsModel) -> None:
    before = vitals.energy
    vitals.on_event("tool_used")
    assert vitals.attention == 0.9
    assert vitals.energy == pytest.approx(before + 0.05)

    energy = vitals.energy
    vitals.on_event("scene_changed")
    assert vitals.energy == pytest.approx(energy + 0.05)


def test_scene_changes_are_not_interactions(vitals: VitalsModel) -> None:
    vitals.on_event("scene_changed")
    assert vitals.last_interaction_at is None


def test_values_stay_clamped(vitals: VitalsModel) -> None:
    vitals.energy = 0.98
    for _ in range(5):
        vitals.on_event("conversation_started")
    assert vitals.energy == 1.0
    assert vitals.attention == 1.0


def test_unknown_events_are_ignored(vitals: VitalsModel) -> None:
    before = vitals.snapshot()
    vitals.on_event("something_else")
    assert vitals.snapshot() == before


# -- snapshot --------------------------------------------------------------


def test_snapshot_reports_time_since_the_last_interaction(
    vitals: VitalsModel, clock: FakeClock
) -> None:
    assert vitals.snapshot().seconds_since_interaction is None

    vitals.on_event("user_spoke")
    clock.advance(120.0)
    snapshot = vitals.snapshot()

    assert snapshot.seconds_since_interaction == pytest.approx(120.0)
    assert snapshot.uptime_s == pytest.approx(120.0)
    assert snapshot.beats == 0


def test_snapshot_carries_the_current_thought(vitals: VitalsModel, clock: FakeClock) -> None:
    vitals.remember_thought("the river remembers", source="Ocean Talk")
    snapshot = vitals.snapshot()

    assert snapshot.current_thought == "the river remembers"
    assert snapshot.thought_source == "Ocean Talk"
    assert snapshot.thought_at == clock.now
