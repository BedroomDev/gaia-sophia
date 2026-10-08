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

With ``voice_streaming`` on (the default) a turn runs in a task of its own:
the brain hands over every finished sentence, and the shared
:class:`~gaia.conversation.speech.Speaker` starts speaking the first one while
the rest is still being thought.  ``voice_streaming=false`` keeps the old
whole-reply path for A/B measurements.  Both go through the same ``Speaker``,
which the heartbeat's reflections use too — while a reflection plays, the loop
treats it like her own reply, so she never wakes herself up.

Two things hide latency in the silence that ends an utterance.  With
``stt_speculative`` on (and a cloud transcriber), ``stt_early_silence_s`` of
quiet starts transcribing the open segment in the background; if the visitor
stays quiet the transcript is already there at the endpoint, if they go on it
is thrown away.  The segmenter still decides alone when a turn ends and what is
noise, and the speculative transcript passes the same gate as any other.  And
when somebody starts to speak, the connections to the transcriber, the voice
and the mind are warmed, so the first request of a conversation finds them open.

The loop is hardware-agnostic: anything satisfying AudioSource/AudioSink will
do; gaia.conversation.web feeds it from a browser.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from gaia.config import Settings
from gaia.conversation import timing
from gaia.conversation.audio import (
    AudioSink,
    AudioSource,
    MicStream,
    Player,
    Segmenter,
    build_vad,
    duration_s,
    resolve_device,
)
from gaia.conversation.brain import Brain
from gaia.conversation.session import TalkSession
from gaia.conversation.speech import CONVERSATION, REFLECTION, Speaker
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

#: At most this many speculative transcriptions are started per open segment.
SPEC_MAX_PER_SEGMENT = 3

#: Connections are warmed at most this often when somebody starts to speak.
WARM_INTERVAL_S = 20.0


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
        mic: AudioSource | None = None,
        player: AudioSink | None = None,
        clock: Callable[[], float] = time.monotonic,
        speaker: Speaker | None = None,
        source: str = VOICE_SOURCE,
        label: str = VOICE_LABEL,
        on_state: Callable[[str], None] | None = None,
    ) -> None:
        self.deps = deps
        self.brain = brain
        self.settings = settings
        self.bus = bus if bus is not None else deps.bus
        #: Where the transcript says it came from, and how it is labelled.
        self.source = source
        self.label = label
        self._on_state = on_state
        #: Whether talking over her interrupts her, changeable while she runs.
        self.barge_in_enabled = settings.barge_in_enabled
        self._clock = clock
        self._stt = stt
        self._tts = tts
        self._mic = mic
        self._player = player
        #: The one mouth, shared with the heartbeat when the runtime hands it in.
        self._speaker = speaker
        #: Whether :meth:`stop` may close the voice — not when someone else owns it.
        self._owns_speaker = speaker is None
        #: The streamed turn being thought and spoken, if any.
        self._turn_task: asyncio.Task[None] | None = None
        #: True while a reflection was heard playing (see :meth:`feed`).
        self._foreign = False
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
        #: The early transcription of the open segment, while it is still valid.
        self._spec: asyncio.Task[Any] | None = None
        #: Speculative transcriptions started for the open segment so far.
        self._spec_starts = 0
        #: Clock time of the last warm-up, to keep it rare.
        self._warmed_at: float | None = None
        #: Warm-up tasks in flight, held so they are not collected mid-request.
        self._warming: set[asyncio.Task[None]] = set()

    # -- what it looks like from outside -----------------------------------

    @property
    def state(self) -> str:
        """One of ``idle``, ``listening``, ``thinking``, ``speaking``."""
        return self._state

    @property
    def running(self) -> bool:
        """Whether the loop is currently reading the microphone."""
        return self._running

    @property
    def engaged(self) -> bool:
        """Whether somebody is being heard, answered or talked with right now.

        The speaker's guard: a reflection may only interject while this is
        False — which includes the first utterance, before a session exists.
        """
        segmenter = self._segmenter
        return (
            self._handling
            or self._state in {THINKING, SPEAKING}
            or self._session is not None
            or (segmenter is not None and segmenter.speaking)
        )

    def status(self) -> dict[str, Any]:
        """A small report for ``POST /tools/voice`` and the dashboard."""
        return {
            "running": self._running,
            "state": self._state,
            "stt": self.settings.stt,
            "tts": self.settings.tts,
            "barge_in": self.barge_in_enabled,
            "source": self.source,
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
        speaker = self._speaker
        if self._tts is None:
            self._tts = speaker.tts if speaker is not None else build_tts(self.settings)
        if self._player is None:
            self._player = (
                speaker.player
                if speaker is not None
                else Player(resolve_device(self.settings.speaker_device, "output"))
            )
        if speaker is None:
            speaker = self._speaker = Speaker(self._tts, self._player, clock=self._clock)
            self._owns_speaker = True
        speaker.guard = lambda: self.engaged
        if self._mic is None:
            self._mic = MicStream(resolve_device(self.settings.mic_device, "input"))
        self._segmenter = Segmenter(
            build_vad(
                self.settings.vad,
                self.settings.vad_aggressiveness,
                self.settings.vad_noise_gate_db,
            ),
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
        speaker = self._speaker
        if speaker is not None:
            speaker.guard = None
        for task in (self._task, self._watchdog, self._turn_task):
            await _cancel(task)
        await _cancel(self._spec)
        self._spec = None
        for warming in list(self._warming):
            await _cancel(warming)
        if speaker is not None:
            with contextlib.suppress(Exception):
                await speaker.stop()
        await _cancel(self._speaking)
        self._task = self._watchdog = self._speaking = self._turn_task = None
        self._handling = False
        self._foreign = False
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
        # A speaker handed in by the runtime is shared with the heartbeat and
        # closed by the runtime; only a voice of our own is closed here.
        parts = (self._stt, self._tts) if self._owns_speaker else (self._stt,)
        for part in parts:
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
        speaker = self._speaker
        if speaker is not None and speaker.busy and speaker.owner == REFLECTION:
            await self._hear_reflection(segmenter, speaker, frame)
            return
        if self._foreign:
            # A reflection just ended: forget its tail and hold the ears shut
            # for a beat, exactly as after one of her replies.
            self._foreign = False
            self._barge_run_s = 0.0
            segmenter.reset()
            self._drop_spec()
            self._reopen_at = self._clock() + self.settings.mic_reopen_delay_s
        # While she is speaking and cannot be interrupted, don't even listen:
        # the microphone sits next to the speakers, so every frame here is her
        # own voice, and buffering it only risks transcribing herself.
        if self._state == SPEAKING and not self.barge_in_enabled:
            return
        was_open = segmenter.speaking
        utterance = segmenter.feed(frame)
        if not was_open and segmenter.speaking:
            # Somebody started to speak: a fresh segment, and a moment to warm up.
            self._spec_starts = 0
            self._warm()
        if self._state == SPEAKING:
            await self._maybe_barge_in(segmenter)
        if utterance is None:
            self._weigh_speculation(segmenter)
            return
        # Only start a new turn when the loop is free. A segment that completes
        # while she is thinking or speaking is her own voice or the room, not a
        # visitor waiting for an answer, so it must not open a second turn.
        if self._handling or self._state not in {IDLE, LISTENING}:
            logger.info("ignoring an utterance while %s", self._state)
            self._drop_spec()
            self._dropped("busy", utterance)
            return
        if self._reopen_at is not None and self._clock() < self._reopen_at:
            logger.info("ignoring an utterance within the mic-reopen delay")
            segmenter.reset()
            self._drop_spec()
            self._dropped("reopen_delay", utterance)
            return
        await self._on_utterance(utterance)

    # -- hiding latency in the silence -------------------------------------

    def _weigh_speculation(self, segmenter: Segmenter) -> None:
        """After a frame that finished nothing: drop a stale guess, or start one.

        A guess is stale once the visitor speaks again or the segment closed
        without an utterance (too short, too gappy).  A new one starts after
        ``stt_early_silence_s`` of quiet, but only on audio the segmenter would
        hand on right now — the same length and density checks, so music blips
        never cost a transcription.
        """
        if self._spec is not None:
            if segmenter.last_voiced or not segmenter.speaking:
                self._drop_spec()
            return
        if not self._may_speculate():
            return
        if self._spec_starts >= SPEC_MAX_PER_SEGMENT:
            return
        if segmenter.trailing_silence_s < self.settings.stt_early_silence_s:
            return
        if (audio := segmenter.pending()) is None:
            return
        assert self._stt is not None
        self._spec_starts += 1
        task = asyncio.create_task(self._stt.transcribe(audio), name="gaia-voice-spec-stt")
        task.add_done_callback(_retrieve)
        self._spec = task

    def _may_speculate(self) -> bool:
        """Whether an early transcription is allowed at all right now."""
        return (
            self.settings.stt_speculative
            and bool(getattr(self._stt, "speculative_ok", False))
            and self._state in {IDLE, LISTENING}
            and not self._handling
        )

    def _drop_spec(self) -> None:
        """Forget the early transcription; the audio it heard is no longer the turn."""
        task, self._spec = self._spec, None
        if task is not None and not task.done():
            task.cancel()

    async def _transcribe(self, utterance: bytes, spec: asyncio.Task[Any] | None) -> Any:
        """The transcript of ``utterance``: the early guess if it held, else a fresh one.

        A valid guess covers the whole utterance but its closing silence, so
        its text is the text.  If it failed or was cancelled, the utterance is
        transcribed as if there never had been one.
        """
        assert self._stt is not None
        if spec is not None:
            try:
                await asyncio.wait({spec})
            except asyncio.CancelledError:
                spec.cancel()
                raise
            if not spec.cancelled() and spec.exception() is None:
                timing.note("speculative_stt", True)
                return spec.result()
            logger.debug("speculative transcription failed; transcribing again")
        timing.note("speculative_stt", False)
        return await self._stt.transcribe(utterance)

    def _warm(self) -> None:
        """Open the connections a turn is about to need, at most every ``WARM_INTERVAL_S``."""
        now = self._clock()
        if self._warmed_at is not None and now - self._warmed_at < WARM_INTERVAL_S:
            return
        self._warmed_at = now
        tts = getattr(self._speaker, "tts", None) if self._speaker is not None else self._tts
        for part in (self._stt, tts, self.brain):
            warm = getattr(part, "warm", None)
            if not callable(warm):
                continue
            task = asyncio.create_task(_quietly(warm), name="gaia-voice-warm")
            self._warming.add(task)
            task.add_done_callback(self._warming.discard)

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
        if not self._talked_over(segmenter, self._speaking_since):
            return
        logger.info("barge-in after %.1fs of speech", self._barge_run_s)
        await self._barge_in()

    def _talked_over(self, segmenter: Segmenter, since: float | None) -> bool:
        """Count one frame towards a barge-in; True once it is sustained and past grace.

        ``since`` is when the audio began; without it no time has passed yet,
        so the grace window still protects her.
        """
        if not segmenter.last_voiced:
            self._barge_run_s = 0.0
            return False
        self._barge_run_s += segmenter.frame_ms / 1000
        waited = self._clock() - since if since is not None else 0.0
        if waited < self.settings.barge_in_grace_s:
            logger.debug("Ignoring %.2fs of voice %.2fs into the reply", self._barge_run_s, waited)
            return False
        if self._barge_run_s < self.settings.barge_in_min_speech_s:
            logger.debug("Ignoring %.2fs of voice — not sustained yet", self._barge_run_s)
            return False
        return True

    async def _hear_reflection(self, segmenter: Segmenter, speaker: Speaker, frame: bytes) -> None:
        """One frame while a reflection is playing: her own voice, unless talked over.

        Nothing heard here becomes a turn, and ``session_state`` does not
        change.  With barge-in off the frame is dropped unheard; with it on the
        usual grace and sustain rules decide whether a visitor cut her off.
        """
        if not self._foreign:
            self._foreign = True
            self._barge_run_s = 0.0
        if not self.barge_in_enabled:
            return
        heard = segmenter.feed(frame)  # a segment finishing here is her own voice: dropped
        if heard is not None:
            self._dropped("busy", heard)
        if not self._talked_over(segmenter, speaker.started_at):
            return
        logger.info("reflection interrupted after %.1fs of speech", self._barge_run_s)
        with contextlib.suppress(Exception):
            await speaker.stop()
        self._barge_run_s = 0.0
        segmenter.reset()
        self._drop_spec()

    async def _on_utterance(self, utterance: bytes) -> None:
        """One whole turn: transcribe, weigh what came back, think, speak.

        Nothing downstream — no session, no brain, no ``user_spoke`` for the
        heartbeat — hears about a segment until the gate has passed it, so a
        room with music in it never nudges Gaia into being attentive.
        """
        self._handling = True
        handed_off = False
        spec, self._spec = self._spec, None
        timer = timing.TurnTimer()
        timer.mark("endpoint")
        segmenter = self._segmenter
        silence_s = segmenter.min_silence_frames * segmenter.frame_ms / 1000 if segmenter else 0.0
        timer.mark("speech_end", at=timer.clock() - silence_s)
        token = timing.activate(timer)
        try:
            self._last_speech = self._clock()
            self._set_state(THINKING)
            heard = await self._transcribe(utterance, spec)
            timer.mark("stt_done")
            text = heard.text.strip()
            reason = self._rejection(text, heard.confidence)
            if reason is not None:
                logger.info("dropped: %s (%.1fs of audio)", reason, duration_s(utterance))
                self._dropped(
                    self._rejection_code(text, heard.confidence),
                    utterance,
                    words=len(text.split()) if text else None,
                    confidence=heard.confidence,
                )
                self._set_state(LISTENING)
                return
            session = await self._ensure_session()
            if self.settings.voice_streaming:
                # The turn runs on in a task of its own, so the ears keep
                # listening for a barge-in; ``_handling`` stays set until it ends.
                task = asyncio.create_task(
                    self._run_turn(session, text, timer), name="gaia-voice-turn"
                )
                task.add_done_callback(self._turn_ended)
                self._turn_task = task
                handed_off = True
                return
            reply = await session.turn(text)
            self._last_speech = self._clock()
            await self._speak(reply.text)
        finally:
            timing.deactivate(token)
            if not handed_off:
                self._handling = False

    async def _run_turn(self, session: TalkSession, text: str, timer: timing.TurnTimer) -> None:
        """Think and speak one streamed turn; every sentence is spoken as it arrives.

        Cancelled by a barge-in or :meth:`stop`.  Whatever happens,
        ``_handling`` is released, the sentence source is closed and the timer
        is deactivated, so the speaker never waits on a turn that is gone.
        """
        token = timing.activate(timer)
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        spoke = False

        def on_sentence(sentence: str) -> None:
            nonlocal spoke
            queue.put_nowait(sentence)
            if not spoke:
                spoke = True
                timer.mark("tts_request")
                # Only while there is a voice to speak with: a speech task that
                # already died (no output device) must not leave her "speaking".
                if speaking is not None and not speaking.done():
                    self._set_state(SPEAKING)

        speaking: asyncio.Task[None] | None = None
        try:
            assert self._speaker is not None
            speaking = await self._speaker.speak_stream(
                _drain(queue),
                owner=CONVERSATION,
                on_first_audio=lambda: self._on_first_audio(timer),
            )
            self._speaking = speaking
            try:
                await session.turn(text, on_sentence=on_sentence)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("The streamed turn failed")
        finally:
            queue.put_nowait(None)
            if self._turn_task is asyncio.current_task():
                self._turn_task = None
            self._handling = False
            timing.deactivate(token)
            self._latency_when_quiet(timer, speaking)
        self._last_speech = self._clock()
        if self._state == SPEAKING:
            current = self._speaking
            if current is None or current.done():
                # The voice gave out before the reply was done; the text is in
                # the feed and the transcript, the ears must open again.
                self._speaking = None
                self._settle_after_speech()
        elif self._state == THINKING:
            self._set_state(LISTENING)

    def _turn_ended(self, task: asyncio.Task[None]) -> None:
        """Release the loop even if the turn was cancelled before it ever ran.

        A turn that ran released ``_handling`` and ``_turn_task`` in its own
        ``finally``; by the time this callback fires a new turn may already own
        the loop, so only a task that is still ``_turn_task`` — one cancelled
        before its first step — releases anything here.
        """
        if self._turn_task is task:
            self._turn_task = None
            self._handling = False

    def _on_first_audio(self, timer: timing.TurnTimer) -> None:
        """Her voice is audible: the grace window starts, and the latency is known."""
        self._speaking_since = self._clock()
        self._barge_run_s = 0.0
        timer.mark("first_audio")
        self._publish_latency(timer)

    def _latency_when_quiet(
        self, timer: timing.TurnTimer, speaking: asyncio.Task[None] | None
    ) -> None:
        """Publish the latency of a turn that may never make a sound.

        Audio can still be on its way when the brain is done (the voice is a
        sentence behind), so while the speech task lives the report waits for
        it to end; ``_on_first_audio`` usually gets there first.
        """
        if timer.reported:
            return
        if speaking is not None and not speaking.done():
            speaking.add_done_callback(lambda _task: self._publish_latency(timer))
            return
        self._publish_latency(timer)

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

    def _rejection_code(self, text: str, confidence: float | None) -> str:
        """The ``segment_dropped`` reason for a transcript :meth:`_rejection` refused."""
        if not text:
            return "empty"
        if len(text.split()) < self.settings.stt_min_words:
            return "too_short"
        if confidence is not None and confidence < self.settings.stt_min_confidence:
            return "low_confidence"
        return "empty"  # pragma: no cover - only called after a rejection

    def _dropped(
        self,
        reason: str,
        utterance: bytes,
        *,
        words: int | None = None,
        confidence: float | None = None,
    ) -> None:
        """Announce a segment that never became a turn — never with its text."""
        data: dict[str, Any] = {"reason": reason, "duration_s": round(duration_s(utterance), 2)}
        if words is not None:
            data["words"] = words
        if confidence is not None:
            data["confidence"] = round(float(confidence), 3)
        self._publish("segment_dropped", **data)

    async def _speak(self, text: str) -> None:
        """Synthesise the whole reply and start playing it, without blocking the ears.

        The old, unstreamed path (``voice_streaming=false``).  The speaker
        stops whatever was still playing first, so at most one playback task
        can ever exist even if some path double-calls.
        """
        assert self._speaker is not None
        self._speaking = None
        self._speaking_since = None
        self._set_state(SPEAKING)
        timing.mark("tts_request")
        task = await self._speaker.speak(text, owner=CONVERSATION)
        if task is None:
            self._publish_latency()
            self._set_state(LISTENING)
            return
        timing.mark("first_audio")
        self._speaking = task
        self._speaking_since = self._clock()
        self._barge_run_s = 0.0
        self._publish_latency()

    def _publish_latency(self, timer: timing.TurnTimer | None = None) -> None:
        """Log and publish this turn's latency, exactly once per turn."""
        if timer is None:
            timer = timing.current()
        if timer is None or timer.reported:
            return
        timer.reported = True
        try:
            report = timer.report()
            timing.latency_logger.info(timing.format_report(report))
            self._publish("turn_latency", **report)
        except Exception:  # pragma: no cover - measuring must never break a turn
            logger.exception("Could not report turn latency")

    async def _barge_in(self) -> None:
        """Somebody spoke over her: stop the playback and listen again."""
        logger.info("Interrupted mid-sentence")
        if self._speaker is not None:
            with contextlib.suppress(Exception):
                await self._speaker.stop()
        elif self._player is not None:
            with contextlib.suppress(Exception):
                await self._player.stop()
        await _cancel(self._speaking)
        # Then the thinking: the brain books what was already said, and the
        # turn's ``finally`` releases ``_handling`` for the visitor's next words.
        await _cancel(self._turn_task)
        self._speaking = None
        self._speaking_since = None
        self._barge_run_s = 0.0
        # Throw away whatever the segmenter was holding — her tail, the room's
        # reverb — so only the visitor's continuing speech becomes an utterance.
        if self._segmenter is not None:
            self._segmenter.reset()
        self._drop_spec()
        self._set_state(LISTENING)

    def _reap_speaking(self) -> None:
        """Notice that the last reply finished playing."""
        task = self._speaking
        if task is not None and task.done():
            self._speaking = None
            self._speaking_since = None
            self._barge_run_s = 0.0
            if self._state == SPEAKING:
                self._settle_after_speech()
        elif (
            task is None
            and self._state == SPEAKING
            and not self._handling
            and self._turn_task is None
        ):
            # Never "speaking" without a voice: nothing would ever reap it.
            self._settle_after_speech()

    def _settle_after_speech(self) -> None:
        """From ``speaking`` back to ``listening``, with the ears shut for a beat.

        Discard the acoustic tail of her own voice and hold off for
        ``mic_reopen_delay_s``, so the end of a reply is never transcribed.
        """
        self._speaking_since = None
        self._barge_run_s = 0.0
        if self._segmenter is not None:
            self._segmenter.reset()
        self._drop_spec()
        self._reopen_at = self._clock() + self.settings.mic_reopen_delay_s
        self._last_speech = self._clock()
        self._set_state(LISTENING)

    # -- conversation lifecycle -------------------------------------------

    async def _ensure_session(self) -> TalkSession:
        """Open a conversation the first time somebody says something."""
        if self._session is None:
            self._session = TalkSession(
                self.brain,
                self.deps,
                self.settings,
                source=self.source,
                label=self.label,
            )
            await self._session.start()
        return self._session

    async def _end_session(self) -> None:
        """Close the conversation, write it down, and forget the thread of it.

        The brain outlives a single visitor here, unlike in the text REPL, so
        it forgets this conversation — its short-term history, what it read and
        what it is still reading: whoever walks up next starts a conversation
        of their own. The long memory is the transcript.
        """
        session, self._session = self._session, None
        if session is None:
            return
        try:
            await session.end()
        except Exception:
            logger.exception("Could not write the conversation down")
        end = getattr(self.brain, "end_conversation", None)
        if callable(end):
            await end()
        else:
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
        if self._on_state is not None:
            try:
                self._on_state(state)
            except Exception:
                logger.exception("on_state callback failed for %s", state)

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


def _retrieve(task: asyncio.Task[Any]) -> None:
    """Mark a dropped guess's failure as seen, so asyncio does not complain of it."""
    if not task.cancelled():
        task.exception()


async def _quietly(warm: Callable[[], Any]) -> None:
    """Run one ``warm()``; a warm-up that fails is only a missed chance."""
    try:
        result = warm()
        if inspect.isawaitable(result):
            await result
    except Exception:
        logger.debug("warm-up failed", exc_info=True)


async def _drain(queue: asyncio.Queue[str | None]) -> AsyncIterator[str]:
    """The sentences put into ``queue``, until ``None`` ends them."""
    while True:
        sentence = await queue.get()
        if sentence is None:
            return
        yield sentence


def build_voice_loop(
    deps: Deps,
    settings: Settings,
    bus: Any | None = None,
    speaker: Speaker | None = None,
) -> VoiceLoop:
    """Assemble a loop with a brain of its own, ready to :meth:`~VoiceLoop.start`."""
    return VoiceLoop(deps, Brain(deps, settings), settings, bus, speaker=speaker)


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
