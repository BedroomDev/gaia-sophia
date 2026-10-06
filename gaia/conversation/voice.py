"""The whole loop: somebody speaks, Gaia hears, thinks, and answers out loud.

This is the part that runs *inside* the server process, so every turn it takes
lands on the same event bus the projection system is already watching — the
``user_utterance`` and ``agent_utterance`` events of ``docs/FEED.md`` come out
of :class:`~gaia.conversation.brain.Brain` exactly as they do in the text REPL,
plus a ``session_state`` event announcing which of four things Gaia is doing:

    idle → listening → thinking → speaking → listening → … → idle

``idle`` means nobody is here.  The first utterance opens a
:class:`~gaia.conversation.session.TalkSession`, and
``voice_session_timeout_s`` of silence closes it again — which is when the
conversation is written into the knowledge base and becomes memory.

The microphone is never closed while she talks, so a visitor can cut her off
mid-sentence: sustained speech during ``speaking`` kills the player and we are
listening again.  "Sustained" is the whole trick — in the dome the speakers
stand next to the microphone, so she hears herself, and a single voiced frame
of her own voice would cut her off in the middle of her first word.  Three
guards make that unlikely: ``barge_in_enabled`` turns interruption off
altogether, ``barge_in_grace_s`` ignores the opening seconds of a reply, and
``barge_in_min_speech_s`` waits for an unbroken run of voice before believing
that somebody is really talking over her.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from typing import Any

from gaia.config import Settings
from gaia.conversation.audio import (
    MicStream,
    Player,
    Segmenter,
    build_vad,
    duration_s,
    resolve_device,
)
from gaia.conversation.brain import Brain
from gaia.conversation.session import TalkSession
from gaia.conversation.stt import STT, build_stt
from gaia.conversation.tts import TTS, build_tts
from gaia.services import Deps

logger = logging.getLogger(__name__)

IDLE = "idle"
LISTENING = "listening"
THINKING = "thinking"
SPEAKING = "speaking"

#: How often the watchdog asks whether the conversation has gone quiet.
SWEEP_INTERVAL_S = 1.0

#: ``source`` written into the front matter of a spoken conversation.
VOICE_SOURCE = "gaia-voice"

#: Filename suffix that distinguishes a spoken transcript from a typed one.
VOICE_LABEL = "voice"


class VoiceLoop:
    """Gaia's ears and mouth, wired to her mind.

    Everything hardware-shaped is built in :meth:`start` rather than in
    ``__init__``, so constructing a loop on a machine with no microphone — or
    with a missing API key — costs nothing and tells you about it at the moment
    you actually ask her to listen.
    """

    def __init__(
        self,
        deps: Deps,
        brain: Brain,
        settings: Settings,
        bus: Any | None = None,
        *,
        stt: STT | None = None,
        tts: TTS | None = None,
        mic: Any | None = None,
        player: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.deps = deps
        self.brain = brain
        self.settings = settings
        self.bus = bus if bus is not None else deps.bus
        #: Whether talking over her interrupts her, changeable while she runs.
        self.barge_in_enabled = settings.barge_in_enabled
        self._clock = clock
        self._stt = stt
        self._tts = tts
        self._mic = mic
        self._player = player
        self._segmenter: Segmenter | None = None
        self._session: TalkSession | None = None
        self._state = IDLE
        self._task: asyncio.Task[None] | None = None
        self._watchdog: asyncio.Task[None] | None = None
        self._speaking: asyncio.Task[None] | None = None
        self._speaking_since: float | None = None
        self._barge_run_s = 0.0
        self._last_speech = self._clock()
        self._running = False
        #: True while a turn is being handled, to guard against re-entry.
        self._handling = False
        #: Clock time until which utterances are ignored after a reply ends.
        self._reopen_at: float | None = None

    # -- what it looks like from outside -----------------------------------

    @property
    def state(self) -> str:
        """One of ``idle``, ``listening``, ``thinking``, ``speaking``."""
        return self._state

    @property
    def running(self) -> bool:
        """Whether the loop is currently reading the microphone."""
        return self._running

    def status(self) -> dict[str, Any]:
        """A small report for ``POST /tools/voice`` and the dashboard."""
        return {
            "running": self._running,
            "state": self._state,
            "stt": self.settings.stt,
            "tts": self.settings.tts,
            "barge_in": self.barge_in_enabled,
        }

    def set_barge_in(self, enabled: bool) -> bool:
        """Allow or forbid being interrupted, from the next frame onwards.

        The dashboard flips this while she is running: an echoey room can take
        interruption away without restarting the loop, and give it back later.
        """
        self.barge_in_enabled = bool(enabled)
        self._barge_run_s = 0.0
        logger.info("Barge-in %s", "on" if self.barge_in_enabled else "off")
        return self.barge_in_enabled

    # -- lifecycle ---------------------------------------------------------

    async def start(self) -> None:
        """Open the microphone and begin listening. Raises if it cannot."""
        if self._running:
            return
        if self._stt is None:
            self._stt = build_stt(self.settings)
        if self._tts is None:
            self._tts = build_tts(self.settings)
        if self._player is None:
            self._player = Player(resolve_device(self.settings.speaker_device, "output"))
        if self._mic is None:
            self._mic = MicStream(resolve_device(self.settings.mic_device, "input"))
        self._segmenter = Segmenter(
            build_vad(self.settings.vad, self.settings.vad_aggressiveness),
            min_silence_s=self.settings.min_silence_s,
            max_utterance_s=self.settings.max_utterance_s,
            min_speech_s=self.settings.min_speech_s,
        )
        self._mic.start()
        self._running = True
        self._last_speech = self._clock()
        self._set_state(LISTENING)
        self._task = asyncio.create_task(self._run(), name="gaia-voice")
        self._watchdog = asyncio.create_task(self._sweep_forever(), name="gaia-voice-watchdog")
        logger.info("Voice loop listening (stt=%s, tts=%s)", self.settings.stt, self.settings.tts)

    async def stop(self) -> None:
        """Stop listening, end any open conversation and let the mic go."""
        if not self._running and self._task is None:
            return
        self._running = False
        for task in (self._task, self._watchdog, self._speaking):
            await _cancel(task)
        self._task = self._watchdog = self._speaking = None
        self._speaking_since = None
        self._barge_run_s = 0.0
        self._reopen_at = None
        if self._player is not None:
            with contextlib.suppress(Exception):
                await self._player.stop()
        if self._mic is not None:
            with contextlib.suppress(Exception):
                self._mic.stop()
        await self._end_session()
        for part in (self._stt, self._tts):
            if part is not None:
                with contextlib.suppress(Exception):
                    await part.aclose()
        self._set_state(IDLE)
        logger.info("Voice loop stopped")

    # -- the loop ----------------------------------------------------------

    async def _run(self) -> None:
        """Read frames until cancelled, turning speech into conversation."""
        assert self._mic is not None
        try:
            async for frame in self._mic.frames():
                if not self._running:
                    return
                await self.feed(frame)
        except asyncio.CancelledError:  # pragma: no cover - normal shutdown
            raise
        except Exception:
            logger.exception("The voice loop fell over")
            self._running = False
            self._set_state(IDLE)

    async def feed(self, frame: bytes) -> None:
        """Handle one 30 ms frame. Public so a test can drive the loop by hand."""
        segmenter = self._segmenter
        if segmenter is None:
            return
        self._reap_speaking()
        # While she is speaking and cannot be interrupted, don't even listen:
        # the microphone sits next to the speakers, so every frame here is her
        # own voice, and buffering it only risks transcribing herself.
        if self._state == SPEAKING and not self.barge_in_enabled:
            return
        utterance = segmenter.feed(frame)
        if self._state == SPEAKING:
            await self._maybe_barge_in(segmenter)
        if utterance is None:
            return
        # Only start a new turn when the loop is free. A segment that completes
        # while she is thinking or speaking is her own voice or the room, not a
        # visitor waiting for an answer, so it must not open a second turn.
        if self._handling or self._state not in {IDLE, LISTENING}:
            logger.info("ignoring an utterance while %s", self._state)
            return
        if self._reopen_at is not None and self._clock() < self._reopen_at:
            logger.info("ignoring an utterance within the mic-reopen delay")
            segmenter.reset()
            return
        await self._on_utterance(utterance)

    async def _maybe_barge_in(self, segmenter: Segmenter) -> None:
        """Weigh one frame heard while she is speaking: a visitor, or herself?

        The microphone sits next to the speakers, so most of what arrives here
        is her own voice.  Only an unbroken run of ``barge_in_min_speech_s``,
        starting no sooner than ``barge_in_grace_s`` after the reply began,
        counts as somebody talking over her — echo comes in blips, and her
        opening words are exactly when the microphone hears her loudest.
        """
        if not self.barge_in_enabled:
            return
        if not segmenter.last_voiced:
            self._barge_run_s = 0.0
            return
        self._barge_run_s += segmenter.frame_ms / 1000
        since = self._speaking_since
        waited = self._clock() - since if since is not None else 0.0
        if waited < self.settings.barge_in_grace_s:
            logger.debug("Ignoring %.2fs of voice %.2fs into the reply", self._barge_run_s, waited)
            return
        if self._barge_run_s < self.settings.barge_in_min_speech_s:
            logger.debug("Ignoring %.2fs of voice — not sustained yet", self._barge_run_s)
            return
        logger.info("barge-in after %.1fs of speech", self._barge_run_s)
        await self._barge_in()

    async def _on_utterance(self, utterance: bytes) -> None:
        """One whole turn: transcribe, weigh what came back, think, speak.

        Nothing downstream — no session, no brain, no ``user_spoke`` for the
        heartbeat — hears about a segment until the gate has passed it, so a
        room with music in it never nudges Gaia into being attentive.
        """
        self._handling = True
        try:
            self._last_speech = self._clock()
            assert self._stt is not None
            self._set_state(THINKING)
            heard = await self._stt.transcribe(utterance)
            text = heard.text.strip()
            reason = self._rejection(text, heard.confidence)
            if reason is not None:
                logger.info("dropped: %s (%.1fs of audio)", reason, duration_s(utterance))
                self._set_state(LISTENING)
                return
            session = await self._ensure_session()
            reply = await session.turn(text)
            self._last_speech = self._clock()
            await self._speak(reply.text)
        finally:
            self._handling = False

    def _rejection(self, text: str, confidence: float | None) -> str | None:
        """Why this transcript is not a turn, or ``None`` when it is one.

        A confidence of ``None`` means the provider had no opinion, which is
        not the same as a low one: it passes.
        """
        if not text:
            return "nothing intelligible"
        words = len(text.split())
        if words < self.settings.stt_min_words:
            return f"{words} word" if words == 1 else f"{words} words"
        if confidence is not None and confidence < self.settings.stt_min_confidence:
            return f"confidence {confidence:.2f}"
        return None

    async def _speak(self, text: str) -> None:
        """Synthesise the reply and start playing it, without blocking the ears."""
        assert self._tts is not None
        # Never overwrite a still-playing reply: stop it first, so at most one
        # playback task can ever exist even if some future path double-calls.
        if self._speaking is not None and not self._speaking.done():
            await _cancel(self._speaking)
            self._speaking = None
            self._speaking_since = None
        self._set_state(SPEAKING)
        audio = await self._tts.synth(text)
        if not audio:
            if self._tts.audio_format == "none":
                print(f"gaia> {text}")
            self._set_state(LISTENING)
            return
        assert self._player is not None
        self._speaking = asyncio.create_task(
            self._player.play(audio, self._tts.audio_format), name="gaia-voice-play"
        )
        self._speaking_since = self._clock()
        self._barge_run_s = 0.0

    async def _barge_in(self) -> None:
        """Somebody spoke over her: stop the playback and listen again."""
        logger.info("Interrupted mid-sentence")
        if self._player is not None:
            with contextlib.suppress(Exception):
                await self._player.stop()
        await _cancel(self._speaking)
        self._speaking = None
        self._speaking_since = None
        self._barge_run_s = 0.0
        # Throw away whatever the segmenter was holding — her tail, the room's
        # reverb — so only the visitor's continuing speech becomes an utterance.
        if self._segmenter is not None:
            self._segmenter.reset()
        self._set_state(LISTENING)

    def _reap_speaking(self) -> None:
        """Notice that the last reply finished playing."""
        task = self._speaking
        if task is not None and task.done():
            self._speaking = None
            self._speaking_since = None
            self._barge_run_s = 0.0
            if self._state == SPEAKING:
                # Discard the acoustic tail of her own voice and hold the ears
                # shut for a beat, so the end of a reply is never transcribed.
                if self._segmenter is not None:
                    self._segmenter.reset()
                self._reopen_at = self._clock() + self.settings.mic_reopen_delay_s
                self._set_state(LISTENING)

    # -- conversation lifecycle -------------------------------------------

    async def _ensure_session(self) -> TalkSession:
        """Open a conversation the first time somebody says something."""
        if self._session is None:
            self._session = TalkSession(
                self.brain,
                self.deps,
                self.settings,
                source=VOICE_SOURCE,
                label=VOICE_LABEL,
            )
            await self._session.start()
        return self._session

    async def _end_session(self) -> None:
        """Close the conversation, write it down, and forget the thread of it.

        The brain outlives a single visitor here, unlike in the text REPL, so
        its short-term history is cleared: whoever walks up next starts a
        conversation of their own. The long memory is the transcript.
        """
        session, self._session = self._session, None
        if session is None:
            return
        try:
            await session.end()
        except Exception:
            logger.exception("Could not write the conversation down")
        history = getattr(self.brain, "history", None)
        if isinstance(history, list):
            history.clear()

    async def _sweep_forever(self) -> None:
        """Ask once a second whether the room has gone quiet for good."""
        interval = max(0.05, min(SWEEP_INTERVAL_S, self.settings.voice_session_timeout_s / 4))
        while self._running:
            await asyncio.sleep(interval)
            await self.sweep()

    async def sweep(self) -> None:
        """End the conversation once nobody has spoken for long enough."""
        if self._session is None or self._state in {THINKING, SPEAKING}:
            return
        if self._clock() - self._last_speech < self.settings.voice_session_timeout_s:
            return
        logger.info("Nobody has spoken for a while; closing the conversation")
        await self._end_session()
        self._set_state(LISTENING if self._running else IDLE)

    # -- events ------------------------------------------------------------

    def _set_state(self, state: str) -> None:
        """Move to ``state`` and tell everyone watching the stream."""
        if state == self._state:
            return
        self._state = state
        self._publish("session_state", state=state)

    def _publish(self, type: str, **data: Any) -> None:
        """Announce something on the bus; never raises."""
        if self.bus is None:
            return
        try:
            self.bus.publish(type, **data)
        except Exception:  # pragma: no cover - the bus never raises in practice
            logger.exception("Could not publish %s", type)


async def _cancel(task: asyncio.Task[None] | None) -> None:
    """Cancel ``task`` and wait for it to notice."""
    if task is None or task.done():
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task


def build_voice_loop(deps: Deps, settings: Settings, bus: Any | None = None) -> VoiceLoop:
    """Assemble a loop with a brain of its own, ready to :meth:`~VoiceLoop.start`."""
    return VoiceLoop(deps, Brain(deps, settings), settings, bus)


__all__ = [
    "IDLE",
    "LISTENING",
    "SPEAKING",
    "THINKING",
    "VOICE_LABEL",
    "VOICE_SOURCE",
    "VoiceLoop",
    "build_voice_loop",
]
