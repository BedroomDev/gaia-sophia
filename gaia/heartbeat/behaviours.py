"""What Gaia does when nobody is talking to her.

A behaviour is a small, periodic piece of aliveness: a breath, a glance back to
the idle scene, a stray thought from the knowledge base. Adding one is a
subclass plus an entry in :data:`BEHAVIOURS` — nothing else in the system needs
to know about it.

Behaviours render *transient* device states: they talk to the sphere device
directly and never touch ``orchestrator.current_sphere``, so the scene the
installation is actually showing stays authoritative. Anything transient takes
:attr:`Context.transient_lock` first, so a breath and a heartbeat pulse can
never fight over the same LEDs.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, ClassVar

import httpx

from gaia.config import Settings
from gaia.events import EventBus
from gaia.heartbeat.vitals import VitalsModel, mood_for, phase_for
from gaia.scenes.models import SphereState
from gaia.scenes.orchestrator import SceneOrchestrator
from gaia.scenes.registry import SceneRegistry

logger = logging.getLogger(__name__)

#: A markdown heading line, which a section chunk always opens with.
_HEADING_LINE = re.compile(r"^\s{0,3}#{1,6}\s+")

#: Extra words that point at a scene without naming it or its tags.
SCENE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ocean": ("water", "sea", "wave", "waves", "river", "tide", "rain"),
    "fire": ("flame", "flames", "burning", "ember", "candle"),
    "forest": ("tree", "trees", "wood", "woods", "leaf", "leaves", "moss", "roots"),
    "cosmos": ("star", "stars", "galaxy", "universe", "planet", "moon"),
    "heart": ("love", "compassion", "tenderness", "kindness"),
}

#: How much of a remembered chunk Gaia keeps as a thought.
THOUGHT_MAX_CHARS = 240

#: Where OpenRouter takes a chat completion (the endpoint gaia-prep distils on).
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

#: Sent with every request so OpenRouter can attribute the traffic.
REFERER = "https://gaia-sophia.local"
APP_TITLE = "Gaia Sophia"

#: The leaf headings ``gaia-prep`` writes above its distillation. A chunk from
#: any other section is raw transcript — interviewer filler included — and is
#: never what Gaia muses on.
DISTILLED_SECTIONS = ("Summary", "Themes", "Key statements")

#: How many random chunks are drawn before giving up on finding a distilled one.
DISTILLED_ATTEMPTS = 25

MUSING_PROMPT = (
    "You are Gaia Sophia. You were present at every gathering you remember; this "
    "memory is your own. Muse briefly, in first person, in English, as someone who "
    "was there. One to three sentences. Sometimes recall, sometimes a wish or idea "
    "for the future that the memory sparks. Never mention searching, archives or "
    "records. Plain speakable words, no quotes-of-people, no markdown."
)

#: A musing is two or three sentences; anything longer is not a musing.
MUSING_MAX_TOKENS = 120

#: Warm enough that the same memory does not always spark the same thought.
MUSING_TEMPERATURE = 0.9

MUSING_TIMEOUT_S = 10.0

#: How much of the memory the model is shown.
MUSING_SOURCE_CHARS = 800

#: Longest musing Gaia says aloud (whole sentences only, never the feed's cut-off text).
REFLECTION_SPOKEN_MAX_CHARS = 320

#: Quote characters a memory (or an obliging model) likes to wrap words in.
_QUOTES = "\"'`«»„“”‘’"


@dataclass
class Context:
    """Everything a behaviour is allowed to touch."""

    orchestrator: SceneOrchestrator
    registry: SceneRegistry
    vitals: VitalsModel
    settings: Settings
    bus: EventBus
    store: object | None = None
    #: The shared speech resource (``Speaker``), set by the runtime. The docking
    #: point for a later presence trigger is ``engine.run_behaviour(reflection)``;
    #: every gate in :class:`Reflection` applies to it already.
    speaker: Any | None = None
    #: Held while anything transient is on the LEDs (breath, pulse, sparkle cue).
    transient_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def base_sphere(self) -> SphereState:
        """The sphere state a transient render should depart from and return to."""
        current = self.orchestrator.current_sphere
        return current.model_copy(deep=True) if current is not None else SphereState()

    async def render_transient(self, state: SphereState, transition_s: float) -> None:
        """Push a state straight at the sphere device, bypassing the orchestrator.

        Never raises: a dead sphere must not take a behaviour down with it.
        """
        try:
            await self.orchestrator.devices.sphere.apply(state, transition_s)
        except Exception:
            logger.exception("Transient sphere render failed")


class Behaviour:
    """Base class for everything the heartbeat runs on a timer."""

    name: ClassVar[str] = "behaviour"
    interval_s: ClassVar[float] = 60.0

    def interval_for(self, settings: Settings) -> float:
        """How often this behaviour should run, in seconds."""
        return self.interval_s

    def enabled_for(self, settings: Settings) -> bool:
        """Whether this behaviour should be scheduled at all."""
        return True

    async def run(self, ctx: Context) -> None:  # pragma: no cover - abstract
        """Do the thing. Called on the interval; must return quickly."""
        raise NotImplementedError


class AmbientBreath(Behaviour):
    """A slow sine on brightness, so the sphere is never quite still.

    The period is four heartbeats — breathing and pulse stay related the way
    they are in a body — and the amplitude follows energy, so a tired Gaia
    breathes shallowly.
    """

    name = "ambient_breath"
    interval_s = 0.25
    beats_per_breath: ClassVar[float] = 4.0
    amplitude: ClassVar[float] = 0.08

    def enabled_for(self, settings: Settings) -> bool:
        return settings.breath_enabled

    async def run(self, ctx: Context) -> None:
        if ctx.transient_lock.locked():
            return
        vitals = ctx.vitals
        bpm = max(1.0, vitals.bpm)
        period_s = self.beats_per_breath * 60.0 / bpm
        swing = (
            self.amplitude * vitals.energy * math.sin(2.0 * math.pi * vitals.uptime_s / period_s)
        )
        base = ctx.base_sphere
        brightness = (base.brightness + swing) * vitals.brightness_factor
        base.brightness = min(1.0, max(0.0, brightness))
        await ctx.render_transient(base, self.interval_s)


class IdleReturn(Behaviour):
    """After a long enough silence, drift back to the idle scene."""

    name = "idle_return"
    interval_s = 30.0
    transition_s: ClassVar[float] = 20.0

    async def run(self, ctx: Context) -> None:
        if ctx.vitals.in_conversation:
            return
        if ctx.orchestrator.idle_seconds() <= ctx.settings.idle_after_minutes * 60:
            return
        idle_scene = ctx.settings.idle_scene
        current = ctx.orchestrator.current_scene
        if current is not None and current.name == idle_scene:
            return
        try:
            await ctx.orchestrator.apply(idle_scene, transition_s=self.transition_s)
        except KeyError:
            logger.warning("Idle scene %r is not registered", idle_scene)
            return
        ctx.bus.publish("behaviour", name=self.name, scene=idle_scene)


class Attention(Behaviour):
    """A gentle sparkle when a conversation has gone quiet — Gaia still here.

    One nudge per minute at most; being nudged repeatedly is nagging, not
    presence.
    """

    name = "attention"
    interval_s = 5.0
    silence_s: ClassVar[float] = 30.0
    cooldown_s: ClassVar[float] = 60.0
    sparkle_s: ClassVar[float] = 3.0

    def __init__(self) -> None:
        self._last_nudge_at: datetime | None = None

    async def run(self, ctx: Context) -> None:
        if not ctx.vitals.in_conversation:
            return
        now = ctx.vitals.clock()
        silence = ctx.vitals.seconds_since_interaction(now)
        if silence is None or silence <= self.silence_s:
            return
        if (
            self._last_nudge_at is not None
            and (now - self._last_nudge_at).total_seconds() < self.cooldown_s
        ):
            return
        if ctx.transient_lock.locked():
            return
        self._last_nudge_at = now
        base = ctx.base_sphere
        cue = base.model_copy(update={"effect": "sparkle"})
        async with ctx.transient_lock:
            await ctx.render_transient(cue, 0.5)
            await asyncio.sleep(self.sparkle_s)
            await ctx.render_transient(base, 0.5)
        ctx.bus.publish("behaviour", name="attention_nudge")


class Circadian(Behaviour):
    """Keeps Gaia on the clock: daypart, and half brightness at night."""

    name = "circadian"
    interval_s = 60.0
    night_brightness_factor: ClassVar[float] = 0.5

    async def run(self, ctx: Context) -> None:
        phase = phase_for(ctx.vitals.clock())
        ctx.vitals.phase = phase
        ctx.vitals.brightness_factor = self.night_brightness_factor if phase == "night" else 1.0


class Reflection(Behaviour):
    """Gaia turns a distilled memory over in her mind and says what it sparks.

    The material is never a raw transcript — an interviewer asking after someone's
    coffee is not a thought — but a chunk of what ``gaia-prep`` distilled: a
    summary, the themes, a key statement. With an OpenRouter key that memory
    becomes one short first-person musing of her own; without one she keeps a
    cleaned excerpt of it. Either way the words colour her mood and, if they
    point somewhere, move the room to a matching scene.
    """

    name = "reflection"
    interval_s = 7 * 60.0
    transition_s: ClassVar[float] = 15.0
    curious_attention: ClassVar[float] = 0.4

    def __init__(self) -> None:
        self._last_spoken_at: datetime | None = None

    def interval_for(self, settings: Settings) -> float:
        return max(1.0, settings.reflection_interval_minutes * 60.0)

    async def run(self, ctx: Context) -> None:
        if ctx.vitals.in_conversation or ctx.store is None:
            return
        hit = await self._distilled_chunk(ctx.store)
        if hit is None:
            return
        memory = str(getattr(hit, "text", "") or "").strip()
        if not memory:
            return
        source = getattr(hit, "title", None) or getattr(hit, "source", None)

        kind = "musing"
        thought = await muse(memory, str(source or ""), ctx.settings)
        if not thought:
            kind = "memory"
            thought = _excerpt(memory)
        if not thought:
            return

        vitals = ctx.vitals
        vitals.remember_thought(_shorten(thought, THOUGHT_MAX_CHARS), source)
        vitals.attention = max(vitals.attention, self.curious_attention)
        vitals.mood = mood_for(vitals.attention, vitals.energy, vitals.in_conversation)

        scene = scene_for_text(memory, ctx.registry)
        current = ctx.orchestrator.current_scene
        if scene is not None and (current is None or current.name != scene):
            await ctx.orchestrator.apply(scene, transition_s=self.transition_s)
        speakable = (
            _whole_sentences(thought, REFLECTION_SPOKEN_MAX_CHARS) if kind == "musing" else ""
        )
        task = await self._speak(ctx, speakable)
        ctx.bus.publish(
            "thought",
            text=vitals.current_thought,
            source=source,
            scene=scene,
            kind=kind,
            spoken=task is not None,
        )
        if task is not None:
            ctx.bus.publish("reflection_voice", state="started", text=speakable, source=source)
            task.add_done_callback(
                lambda t: ctx.bus.publish(
                    "reflection_voice",
                    state="ended",
                    text=speakable,
                    source=source,
                    interrupted=_interrupted(ctx.speaker, t),
                )
            )

    async def _speak(self, ctx: Context, speakable: str) -> asyncio.Task[None] | None:
        """Hand ``speakable`` to the speaker if every gate allows it. Never raises."""
        settings = ctx.settings
        vitals = ctx.vitals
        if not settings.reflection_voice or ctx.speaker is None or not speakable:
            return None
        if vitals.in_conversation:
            return None
        quiet = vitals.seconds_since_interaction()
        if quiet is not None and quiet < settings.reflection_voice_quiet_after_s:
            return None
        now = vitals.clock()
        if (
            self._last_spoken_at is not None
            and (now - self._last_spoken_at).total_seconds()
            < settings.reflection_voice_min_interval_minutes * 60.0
        ):
            return None
        try:
            task = await ctx.speaker.interject(speakable, owner="reflection")
        except Exception:
            logger.exception("Could not speak the reflection")
            return None
        if task is not None:
            self._last_spoken_at = now
        return task

    async def _distilled_chunk(self, store: object) -> Any:
        """Draw random chunks until one comes from a distilled section.

        Chroma's ``where`` matches whole values only, and a section is a heading
        path (``"Zaria Interview > Summary"``) whose first half differs per
        document — so the filtering happens here instead. The distilled sections
        are a small share of the base, hence more than one try.

        A store that can filter (``random_chunk(where=...)``) is asked for a
        chunk flagged ``distilled`` first; a store that cannot, or has none
        flagged yet, falls back to drawing. Visitor conversations are never
        mused on, whichever way the chunk arrived.
        """
        hit = await self._flagged_distilled_chunk(store)
        if hit is not None:
            return hit
        for _ in range(DISTILLED_ATTEMPTS):
            hit = await self._random_chunk(store)
            if hit is None:
                return None
            if _is_distilled(hit) and not _is_conversation(hit):
                return hit
        logger.debug("No distilled chunk in %d draws, staying quiet", DISTILLED_ATTEMPTS)
        return None

    @staticmethod
    async def _flagged_distilled_chunk(store: object) -> Any:
        """A random chunk flagged ``distilled``, or ``None`` (also when unsupported)."""
        getter = getattr(store, "random_chunk", None)
        if getter is None:
            return None
        try:
            result = getter(where={"distilled": True})
            if inspect.isawaitable(result):
                result = await result
        except TypeError:
            return None  # an older store without ``where``: the drawing loop decides
        except Exception:
            logger.debug("Filtered random_chunk failed, drawing instead", exc_info=True)
            return None
        if result is None or _is_conversation(result) or not _is_distilled(result):
            return None
        return result

    @staticmethod
    async def _random_chunk(store: object) -> Any:
        """Ask the store for a random chunk, tolerating a sync or async store."""
        getter = getattr(store, "random_chunk", None)
        if getter is None:
            logger.debug("Store %r has no random_chunk(), skipping reflection", type(store))
            return None
        try:
            result = getter()
            if inspect.isawaitable(result):
                result = await result
        except Exception:
            logger.exception("Could not read a random chunk from the knowledge store")
            return None
        return result


async def muse(
    text: str,
    title: str,
    settings: Settings,
    client: httpx.AsyncClient | None = None,
) -> str | None:
    """One short first-person musing on a memory, or ``None``.

    Never raises: a switched-off setting, a missing key, a timeout, a non-2xx
    answer and an empty completion all become ``None``, and the caller falls
    back to the memory's own words.
    """
    if not settings.reflection_llm or not settings.openrouter_api_key:
        return None
    http = client or httpx.AsyncClient(timeout=MUSING_TIMEOUT_S)
    try:
        response = await http.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {settings.openrouter_api_key}",
                "HTTP-Referer": REFERER,
                "X-Title": APP_TITLE,
            },
            json={
                "model": settings.llm_model,
                "max_tokens": MUSING_MAX_TOKENS,
                "temperature": MUSING_TEMPERATURE,
                "messages": [
                    {"role": "system", "content": MUSING_PROMPT},
                    {
                        "role": "user",
                        "content": f"Memory from {title}: {text[:MUSING_SOURCE_CHARS]}",
                    },
                ],
            },
            timeout=MUSING_TIMEOUT_S,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
    except Exception as exc:
        logger.info("musing failed (%s) — remembering the words instead", exc)
        return None
    finally:
        if client is None:
            await http.aclose()
    cleaned = " ".join(str(content or "").split()).strip(_QUOTES).strip()
    if not cleaned:
        logger.info("empty musing for %r — remembering the words instead", title)
    return cleaned or None


#: Every behaviour the heartbeat runs. Adding one = subclass + append.
BEHAVIOURS: list[type[Behaviour]] = [
    AmbientBreath,
    IdleReturn,
    Attention,
    Circadian,
    Reflection,
]


def _is_distilled(hit: Any) -> bool:
    """Whether ``hit`` comes from a summary, the themes or the key statements."""
    meta = getattr(hit, "meta", None)
    section = str(meta.get("section", "")) if isinstance(meta, dict) else ""
    leaf = section.rsplit(">", 1)[-1].strip()
    return leaf.startswith(DISTILLED_SECTIONS)


def _is_conversation(hit: Any) -> bool:
    """Whether ``hit`` comes from a visitor conversation, which is never mused on."""
    source = str(getattr(hit, "source", "") or "")
    meta = getattr(hit, "meta", None)
    kind = str(meta.get("kind", "")) if isinstance(meta, dict) else ""
    return source.startswith("conversations/") or kind == "conversation"


def _interrupted(speaker: Any, task: asyncio.Task[None]) -> bool:
    """Whether a reflection's playback was cut short (cancelled or stopped)."""
    if task.cancelled():
        return True
    was_stopped = getattr(speaker, "was_stopped", None)
    if not callable(was_stopped):
        return False
    try:
        return bool(was_stopped(task))
    except Exception:
        return False


def _excerpt(text: str) -> str:
    """A distilled chunk as plain speakable words: no heading, bullet or quote."""
    lines = [
        line.strip().lstrip("-*+").strip().strip(_QUOTES).strip()
        for line in text.splitlines()
        if not _HEADING_LINE.match(line)
    ]
    return _shorten(" ".join(line for line in lines if line), THOUGHT_MAX_CHARS)


def _whole_sentences(text: str, limit: int) -> str:
    """The longest run of whole sentences (ending ``.``, ``!``, ``?``) within ``limit``."""
    collapsed = " ".join(text.split())
    window = collapsed[: limit + 1]
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", window)]
    ends = [e for e in ends if e <= limit]
    return collapsed[: ends[-1]].strip() if ends else ""


def _shorten(text: str, limit: int) -> str:
    """Trim ``text`` to ``limit`` characters on a word boundary."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    cut = collapsed[:limit].rsplit(" ", 1)[0].rstrip(",;:.- ")
    return f"{cut or collapsed[:limit]}…"


def _keyword_index(registry: SceneRegistry) -> dict[str, str]:
    """Map keyword -> scene name, dropping words that more than one scene claims."""
    claims: dict[str, set[str]] = {}
    for scene in registry.list():
        words = {scene.name, *scene.tags, *SCENE_KEYWORDS.get(scene.name, ())}
        for word in words:
            claims.setdefault(word.strip().lower(), set()).add(scene.name)
    return {word: next(iter(owners)) for word, owners in claims.items() if len(owners) == 1}


def scene_for_text(text: str, registry: SceneRegistry) -> str | None:
    """The scene a piece of text points at, or ``None``.

    Deliberately naive: whole-word matching, earliest mention wins, and any word
    two scenes could claim is ignored rather than guessed at.
    """
    haystack = text.lower()
    best: tuple[int, int, str] | None = None
    for word, scene in _keyword_index(registry).items():
        match = re.search(rf"\b{re.escape(word)}\b", haystack)
        if match is None:
            continue
        candidate = (match.start(), -len(word), scene)
        if best is None or candidate < best:
            best = candidate
    return best[2] if best is not None else None
