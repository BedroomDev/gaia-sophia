"""The heartbeat engine: a pulse, a scheduler, and a voice for both.

The engine owns two rhythms. The fast one is the pulse loop, which asks the
orchestrator for a short brightness systole once per beat — the visible sign
that somebody is home. The slow one is an APScheduler that ticks the vitals
once a second and runs each behaviour on its own interval.

Nothing here decides *what* Gaia feels; that lives in
:mod:`gaia.heartbeat.vitals`. The engine only keeps the time.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from gaia.config import Settings
from gaia.events import Event, EventBus
from gaia.heartbeat.behaviours import BEHAVIOURS, Behaviour, Context
from gaia.heartbeat.scheduler import create_scheduler
from gaia.heartbeat.vitals import Vitals, VitalsModel
from gaia.scenes.orchestrator import SceneOrchestrator
from gaia.scenes.registry import SceneRegistry

logger = logging.getLogger(__name__)

#: Slowest pulse we will honour, so a broken bpm cannot spin the loop.
MIN_BPM = 20.0

#: Brightness lift of a beat: a floor plus whatever attention adds.
PULSE_BASE_DELTA = 0.10
PULSE_ATTENTION_DELTA = 0.15

#: A systole is never longer than this, however slow the heart.
MAX_SYSTOLE_S = 0.6

#: Fraction of the beat period the systole may occupy.
SYSTOLE_DUTY = 0.45

#: Events published by others that the vitals should still feel.
FED_EVENTS = frozenset({"scene_changed"})

MOOD_SENTENCES: dict[str, str] = {
    "resting": "I'm resting.",
    "curious": "I'm curious about something.",
    "attentive": "I'm paying attention.",
    "engaged": "I'm right here with you.",
    "excited": "I'm lit up.",
    "tired": "I'm tired.",
}


def humanise_duration(seconds: float) -> str:
    """Turn a number of seconds into something worth saying out loud."""
    s = max(0.0, seconds)
    if s < 45:
        return "a few seconds"
    minutes = s / 60.0
    if minutes < 1.5:
        return "a minute"
    if minutes < 60:
        return f"{round(minutes)} minutes"
    hours = minutes / 60.0
    if hours < 1.5:
        return "about an hour"
    if hours < 24:
        return f"{round(hours)} hours"
    days = hours / 24.0
    return "a day" if days < 1.5 else f"{round(days)} days"


def _pulse_word(bpm: float) -> str:
    if bpm < 50:
        return "slow"
    if bpm < 60:
        return "calm"
    if bpm < 70:
        return "steady"
    if bpm < 80:
        return "quick"
    return "fast"


class HeartbeatEngine:
    """Keeps Gaia visibly alive between conversations."""

    def __init__(
        self,
        orchestrator: SceneOrchestrator,
        registry: SceneRegistry,
        vitals: VitalsModel,
        settings: Settings,
        bus: EventBus,
        store: object | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.registry = registry
        self.vitals = vitals
        self.settings = settings
        self.bus = bus
        self.store = store
        self.ctx = Context(
            orchestrator=orchestrator,
            registry=registry,
            vitals=vitals,
            settings=settings,
            bus=bus,
            store=store,
        )
        self.behaviours: list[Behaviour] = [cls() for cls in BEHAVIOURS]
        self.running = False
        self._scheduler: AsyncIOScheduler | None = None
        self._pulse_task: asyncio.Task[None] | None = None
        self._events_task: asyncio.Task[None] | None = None
        self._events_queue: asyncio.Queue[Event] | None = None
        self._last_tick_at: float | None = None

    @property
    def scheduler(self) -> AsyncIOScheduler | None:
        """The scheduler running the behaviours, once :meth:`start` has been called."""
        return self._scheduler

    # -- lifecycle ---------------------------------------------------------

    async def start(self) -> None:
        """Start the scheduler, and — if enabled — the pulse and event feed."""
        if self.running:
            logger.debug("Heartbeat engine already running")
            return
        self.running = True
        self._last_tick_at = time.monotonic()
        self._scheduler = create_scheduler(self)
        self._scheduler.start()
        if self.settings.heartbeat_enabled:
            self._events_queue = self.bus.subscribe()
            self._events_task = asyncio.create_task(self._consume_events(), name="heartbeat-events")
            self._pulse_task = asyncio.create_task(self._pulse_loop(), name="heartbeat-pulse")
            logger.info("Heartbeat started with %d behaviours", len(self.behaviours))
        else:
            logger.info("Heartbeat disabled — vitals will still be tracked")

    async def stop(self) -> None:
        """Stop everything the engine started. Safe to call twice."""
        self.running = False
        for task in (self._pulse_task, self._events_task):
            if task is None:
                continue
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._pulse_task = None
        self._events_task = None
        if self._events_queue is not None:
            self.bus.unsubscribe(self._events_queue)
            self._events_queue = None
        if self._scheduler is not None:
            if self._scheduler.running:
                self._scheduler.shutdown(wait=False)
            self._scheduler = None
        logger.info("Heartbeat stopped after %d beats", self.vitals.beats)

    # -- scheduled work ----------------------------------------------------

    async def tick(self) -> None:
        """Advance the vitals by however long it has actually been."""
        now = time.monotonic()
        dt_s = now - (self._last_tick_at if self._last_tick_at is not None else now)
        self._last_tick_at = now
        self.vitals.tick(dt_s)

    async def run_behaviour(self, behaviour: Behaviour) -> None:
        """Run one behaviour, never letting it break the scheduler."""
        try:
            await behaviour.run(self.ctx)
        except Exception:
            logger.exception("Behaviour %s failed", behaviour.name)

    # -- the pulse ---------------------------------------------------------

    async def _pulse_loop(self) -> None:
        """One systole per beat, at whatever rate the vitals currently ask for."""
        loop = asyncio.get_running_loop()
        while self.running:
            started = loop.time()
            bpm = max(MIN_BPM, self.vitals.bpm)
            period_s = 60.0 / bpm
            if self.settings.pulse_enabled:
                delta = PULSE_BASE_DELTA + PULSE_ATTENTION_DELTA * self.vitals.attention
                duration_s = min(MAX_SYSTOLE_S, period_s * SYSTOLE_DUTY)
                async with self.ctx.transient_lock:
                    try:
                        await self.orchestrator.pulse(delta, duration_s)
                    except Exception:
                        logger.exception("Pulse failed")
            self.vitals.beats += 1
            self.bus.publish("beat", bpm=round(bpm, 1), beats=self.vitals.beats)
            remaining = period_s - (loop.time() - started)
            if remaining > 0:
                await asyncio.sleep(remaining)

    async def _consume_events(self) -> None:
        """Feed events published elsewhere (scene changes) into the vitals."""
        queue = self._events_queue
        if queue is None:  # pragma: no cover - defensive
            return
        while True:
            event = await queue.get()
            if event.type in FED_EVENTS:
                self.vitals.on_event(event.type)

    # -- outside world -----------------------------------------------------

    def notify(self, event_type: str, **data: Any) -> Event:
        """Tell Gaia something happened: it lands in her vitals and on the bus."""
        self.vitals.on_event(event_type)
        return self.bus.publish(event_type, **data)

    def snapshot(self) -> Vitals:
        """The current vitals, ready to serialise."""
        return self.vitals.snapshot()

    def describe_for_speech(self) -> str:
        """A short first-person paragraph Gaia can say about her own state."""
        v = self.snapshot()
        parts = [MOOD_SENTENCES.get(v.mood, "I'm here.")]
        parts.append(f"My pulse is {_pulse_word(v.bpm)}, about {round(v.bpm)} beats a minute.")
        if v.in_conversation:
            parts.append("We're in the middle of a conversation.")
        elif v.seconds_since_interaction is None:
            parts.append("Nobody has spoken to me yet.")
        else:
            parts.append(
                f"It's been {humanise_duration(v.seconds_since_interaction)} "
                "since anyone spoke to me."
            )
        if v.current_thought:
            thought = f"I was just thinking about {v.current_thought}"
            if v.thought_source:
                thought += f" — that's from {v.thought_source}"
            parts.append(thought.rstrip(".") + ".")
        return " ".join(parts)
