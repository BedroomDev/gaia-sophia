"""Gaia's vital signs.

Everything here is deliberately boring arithmetic: a mood, an energy level, an
attention level and a pulse that *eases* toward its target instead of jumping.
The easing is the point — a heart rate that steps between values reads as a
machine, one that glides reads as a body.

The module keeps two halves apart: pure functions (:func:`phase_for`,
:func:`target_bpm`, :func:`mood_for`) that are trivially testable, and
:class:`VitalsModel`, the mutable state holder the engine ticks.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Mood = Literal["resting", "curious", "attentive", "engaged", "excited", "tired"]
Phase = Literal["morning", "day", "evening", "night"]

#: Baseline heart rate per mood, in beats per minute.
MOOD_BPM: dict[Mood, float] = {
    "tired": 42.0,
    "resting": 48.0,
    "curious": 56.0,
    "attentive": 62.0,
    "engaged": 74.0,
    "excited": 88.0,
}

#: How far energy may push the pulse away from its mood baseline, in bpm.
ENERGY_BPM_SPAN = 6.0

#: Energy level Gaia drifts toward during each part of the day.
CIRCADIAN_ENERGY: dict[Phase, float] = {
    "morning": 0.6,
    "day": 0.7,
    "evening": 0.5,
    "night": 0.25,
}

#: Time constants (seconds) for the three exponential glides.
ATTENTION_TAU_S = 90.0
ENERGY_TAU_S = 600.0
BPM_TAU_S = 8.0

#: Events that count as somebody being there.
INTERACTION_EVENTS = frozenset(
    {"conversation_started", "conversation_ended", "user_spoke", "agent_spoke", "tool_used"}
)

#: Every event type :meth:`VitalsModel.on_event` reacts to.
KNOWN_EVENTS = INTERACTION_EVENTS | {"scene_changed"}


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _local_now() -> datetime:
    """Wall-clock time with the local timezone attached."""
    return datetime.now().astimezone()


def _glide(current: float, target: float, dt_s: float, tau_s: float) -> float:
    """Move ``current`` toward ``target`` exponentially with time constant ``tau_s``."""
    if tau_s <= 0.0:
        return target
    if dt_s <= 0.0:
        return current
    return current + (target - current) * (1.0 - math.exp(-dt_s / tau_s))


class Vitals(BaseModel):
    """An immutable snapshot of how Gaia is doing right now."""

    mood: Mood = "resting"
    energy: float = Field(default=0.6, ge=0.0, le=1.0)
    attention: float = Field(default=0.0, ge=0.0, le=1.0)
    bpm: float = 48.0
    beats: int = 0
    uptime_s: float = 0.0
    phase: Phase = "day"
    in_conversation: bool = False
    last_interaction_at: datetime | None = None
    seconds_since_interaction: float | None = None
    current_thought: str | None = None
    thought_source: str | None = None
    thought_at: datetime | None = None


def phase_for(dt: datetime) -> Phase:
    """Which part of the day ``dt`` falls in.

    The hour is read as given, so the injected clock decides the timezone; the
    default clock is local time, which is what the installation stands in.
    """
    hour = dt.hour
    if 5 <= hour < 11:
        return "morning"
    if 11 <= hour < 17:
        return "day"
    if 17 <= hour < 22:
        return "evening"
    return "night"


def target_bpm(mood: Mood, energy: float) -> float:
    """The heart rate ``mood`` asks for, nudged by ``energy``.

    Energy of 0.5 is neutral; the extremes shift the pulse by
    :data:`ENERGY_BPM_SPAN` beats in either direction.
    """
    base = MOOD_BPM.get(mood, MOOD_BPM["resting"])
    return base + (_clamp(energy) - 0.5) * 2.0 * ENERGY_BPM_SPAN


def mood_for(attention: float, energy: float, in_conversation: bool) -> Mood:
    """Pick the mood that matches the current attention and energy.

    Being in conversation always wins: somebody is here, so Gaia is at least
    engaged even when her energy has drained.
    """
    attention = _clamp(attention)
    energy = _clamp(energy)
    if in_conversation:
        return "excited" if attention >= 0.75 and energy >= 0.75 else "engaged"
    if energy <= 0.3:
        return "tired"
    if attention >= 0.6:
        return "attentive"
    if attention >= 0.25:
        return "curious"
    return "resting"


class VitalsModel:
    """Mutable vital signs, ticked by the heartbeat engine.

    Not a pydantic model on purpose — it is living state that gets written many
    times a second; :meth:`snapshot` is where it becomes a validated
    :class:`Vitals` for the API and for speech.
    """

    def __init__(
        self,
        clock: Callable[[], datetime] | None = None,
        energy: float = 0.6,
        attention: float = 0.0,
        in_conversation: bool = False,
    ) -> None:
        self.clock: Callable[[], datetime] = clock or _local_now
        self.started_at: datetime = self.clock()
        self.energy = _clamp(energy)
        self.attention = _clamp(attention)
        self.in_conversation = in_conversation
        self.phase: Phase = phase_for(self.started_at)
        self.mood: Mood = mood_for(self.attention, self.energy, self.in_conversation)
        self.bpm: float = target_bpm(self.mood, self.energy)
        self.beats: int = 0
        self.last_interaction_at: datetime | None = None
        self.current_thought: str | None = None
        self.thought_source: str | None = None
        self.thought_at: datetime | None = None
        #: Scales transient brightness — dimmed at night by the Circadian behaviour.
        self.brightness_factor: float = 1.0

    @property
    def uptime_s(self) -> float:
        """Seconds since this model was created."""
        return (self.clock() - self.started_at).total_seconds()

    def seconds_since_interaction(self, now: datetime | None = None) -> float | None:
        """Seconds since anybody last interacted, or ``None`` if nobody has."""
        if self.last_interaction_at is None:
            return None
        return ((now or self.clock()) - self.last_interaction_at).total_seconds()

    def tick(self, dt_s: float, now: datetime | None = None) -> None:
        """Advance the decays by ``dt_s`` seconds.

        Attention falls away when nobody is talking, energy drifts toward the
        baseline for the current daypart, and the pulse eases toward whatever
        the resulting mood asks for.
        """
        now = now or self.clock()
        if dt_s > 0.0:
            if not self.in_conversation:
                self.attention = _clamp(_glide(self.attention, 0.0, dt_s, ATTENTION_TAU_S))
            baseline = CIRCADIAN_ENERGY.get(self.phase, 0.6)
            self.energy = _clamp(_glide(self.energy, baseline, dt_s, ENERGY_TAU_S))
        self.mood = mood_for(self.attention, self.energy, self.in_conversation)
        self.bpm = _glide(self.bpm, target_bpm(self.mood, self.energy), dt_s, BPM_TAU_S)

    def on_event(self, type: str, now: datetime | None = None) -> None:
        """Fold an event into the vitals. Unknown types are ignored."""
        if type not in KNOWN_EVENTS:
            return
        now = now or self.clock()
        if type == "conversation_started":
            self.in_conversation = True
            self.attention = 1.0
            self.energy = _clamp(self.energy + 0.15)
        elif type == "user_spoke":
            self.attention = 1.0
        elif type == "agent_spoke":
            self.attention = max(self.attention, 0.8)
        elif type == "tool_used":
            self.energy = _clamp(self.energy + 0.05)
            self.attention = 0.9
        elif type == "conversation_ended":
            self.in_conversation = False
        elif type == "scene_changed":
            self.energy = _clamp(self.energy + 0.05)
        if type in INTERACTION_EVENTS:
            self.last_interaction_at = now
        self.mood = mood_for(self.attention, self.energy, self.in_conversation)

    def remember_thought(
        self, text: str, source: str | None = None, now: datetime | None = None
    ) -> None:
        """Record what Gaia has just been thinking about."""
        self.current_thought = text
        self.thought_source = source
        self.thought_at = now or self.clock()

    def snapshot(self) -> Vitals:
        """A validated, JSON-friendly copy of the current vitals."""
        now = self.clock()
        return Vitals(
            mood=self.mood,
            energy=_clamp(self.energy),
            attention=_clamp(self.attention),
            bpm=self.bpm,
            beats=self.beats,
            uptime_s=(now - self.started_at).total_seconds(),
            phase=self.phase,
            in_conversation=self.in_conversation,
            last_interaction_at=self.last_interaction_at,
            seconds_since_interaction=self.seconds_since_interaction(now),
            current_thought=self.current_thought,
            thought_source=self.thought_source,
            thought_at=self.thought_at,
        )
