"""A browser as Gaia's microphone and loudspeaker.

One WebSocket is one conversation.  Nothing here knows about FastAPI: the API
layer hands in three coroutines — send a JSON message, send bytes, close the
socket — and feeds whatever arrives into :class:`WebVoiceSession`.  Behind it
runs the very same :class:`~gaia.conversation.voice.VoiceLoop` as in the dome,
with a :class:`WebSocketMic` for ears and a :class:`WebSocketPlayer` for a
mouth, so turn-taking, barge-in, speculative transcription, latency reports and
the transcript are one code path, not two.

WebSocket protocol (server view):

* Client -> server, binary: PCM16LE 16 kHz mono, any length; the server cuts
  it into 960-byte frames (``frames_of``) and keeps the ragged rest as carry.
* Client -> server, text (JSON): ``{"type":"stop"}`` (end the conversation),
  ``{"type":"ping"}`` (answered with ``{"type":"pong"}``).  Unknown types are
  ignored (debug log).
* Server -> client, text:
  ``{"type":"hello","session_id":str,"sample_rate":16000,"tts":"elevenlabs"|"none","state":str,"barge_in":bool}``
  once after the accept;
  ``{"type":"state","state":"idle"|"listening"|"thinking"|"speaking"}`` on
  every change;
  ``{"type":"audio_start"}`` before the first PCM chunk of a reply,
  ``{"type":"audio_end"}`` after the last one, ``{"type":"audio_stop"}`` when
  the playback was cut short (barge-in/stop; the client discards everything
  it has buffered);
  ``{"type":"busy","reason":"disabled"|"occupied"|"dome_voice_active","message":str}``
  followed by close;
  ``{"type":"error","message":str}``;
  ``{"type":"bye","reason":"stopped"|"server_shutdown"|"disconnected"|"error"}``
  before the close;
  ``{"type":"pong"}``.
* Server -> client, binary: PCM16LE 16 kHz mono chunks of the current reply
  (only valid between ``audio_start`` and ``audio_end``/``audio_stop``).

Subtitles, thoughts and the sphere still come over the SSE feed; only the
``state`` is relayed on the socket as well.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from gaia.config import Settings
from gaia.conversation.audio import (
    CHANNELS,
    FRAME_BYTES,
    FRAME_MS,
    SAMPLE_RATE,
    SAMPLE_WIDTH,
    frames_of,
    peak,
)
from gaia.conversation.brain import Brain
from gaia.conversation.speech import Speaker
from gaia.conversation.stt import STT, build_stt
from gaia.conversation.tts import TTS, build_tts
from gaia.conversation.voice import VoiceLoop
from gaia.services import Deps

logger = logging.getLogger(__name__)

WEB_SOURCE = "gaia-web"  # front matter ``source`` of a browser conversation
WEB_LABEL = "web"  # filename suffix: <date>_<hhmm>-web.md
WEB_CHUNK_BYTES = 16_000  # 0.5 s of PCM16@16k; whole replies (non-streamed play) are cut into this
CLOSE_DISABLED = 4000  # WebSocket close codes the API uses
CLOSE_BUSY = 4001
CLOSE_ERROR = 4002

DISABLED_MESSAGE = (
    "Talking to Gaia in the browser is switched off on this server (GAIA_WEB_VOICE_ENABLED)."
)
OCCUPIED_MESSAGE = "Gaia is in a conversation right now. Please try again in a moment."
DOME_ACTIVE_MESSAGE = "Gaia is listening in the room right now; the browser cannot join."

#: The voices a browser can play: raw PCM from ElevenLabs, or none at all.
WEB_TTS_CHOICES = ("auto", "elevenlabs", "none")

#: How long :meth:`WebVoiceSession.stop` lets pending state messages go out.
STATE_FLUSH_TIMEOUT_S = 1.0

SendJson = Callable[[dict[str, Any]], Awaitable[None]]
SendBytes = Callable[[bytes], Awaitable[None]]
CloseSocket = Callable[[], Awaitable[None]]


# ------------------------------------------------------------------------ mic


class WebSocketMic:
    """AudioSource fed by push(): bytes from the socket become 30 ms frames on a queue."""

    def __init__(self, queue_size: int = 200) -> None:
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=queue_size)
        self._carry = b""
        self.dropped = 0
        self.received = 0  # whole frames that arrived (queued or dropped)
        self.peak = 0  # loudest sample seen, 0..32768: tells silence from sound in the log
        self._running = False

    def start(self) -> None:
        """Begin accepting audio."""
        self._running = True

    def stop(self) -> None:
        """Stop accepting audio and end :meth:`frames`."""
        self._running = False
        with contextlib.suppress(asyncio.QueueFull):
            self.queue.put_nowait(None)
        if self.dropped:
            logger.debug("dropped %d browser frames while busy", self.dropped)

    def push(self, data: bytes) -> int:
        """Queue every whole frame in ``carry + data``; return how many were queued."""
        if not self._running:
            return 0
        pcm = self._carry + data
        frames = frames_of(pcm, FRAME_BYTES)
        self._carry = pcm[len(frames) * FRAME_BYTES :]
        self.received += len(frames)
        queued = 0
        for frame in frames:
            self.peak = max(self.peak, peak(frame))
            try:
                self.queue.put_nowait(frame)
            except asyncio.QueueFull:
                self.dropped += 1
            else:
                queued += 1
        return queued

    async def frames(self) -> AsyncIterator[bytes]:
        """Yield frames as they arrive, until :meth:`stop`."""
        while True:
            frame = await self.queue.get()
            if frame is None:
                return
            yield frame


# --------------------------------------------------------------------- player


class WebSocketPlayer:
    """AudioSink that forwards PCM to the browser and estimates when it has been heard."""

    def __init__(
        self,
        send_json: SendJson,
        send_bytes: SendBytes,
        *,
        tail_s: float = 0.3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._send_json_raw = send_json
        self._send_bytes_raw = send_bytes
        self.tail_s = tail_s
        self._clock = clock
        self._stopped = False
        self._closed = False
        self._active = False
        self._stop_sent = False
        self._warned_format = False
        self._wake = asyncio.Event()
        self.started_at: float | None = None
        self.bytes_sent = 0
        self.playhead = 0.0

    @property
    def playing(self) -> bool:
        """Whether a reply is being forwarded or still assumed to be playing."""
        return self._active

    # -- playback ----------------------------------------------------------

    async def play(self, audio: bytes, fmt: str = "pcm") -> None:
        """Send a whole reply in chunks; return once the browser has played it."""
        if fmt != "pcm":
            if not self._warned_format:
                self._warned_format = True
                logger.warning("the browser can only play pcm, not %s; staying silent", fmt)
            return
        if not audio:
            return
        self._begin()
        try:
            await self._send_json({"type": "audio_start"})
            for offset in range(0, len(audio), WEB_CHUNK_BYTES):
                if self._stopped or self._closed:
                    break
                if self.started_at is None:
                    self.started_at = self._clock()
                chunk = audio[offset : offset + WEB_CHUNK_BYTES]
                if await self._send_bytes(chunk):
                    self.bytes_sent += len(chunk)
                    self._advance_playhead(len(chunk))
            if not self._stopped and not self._closed:
                await self._send_json({"type": "audio_end"})
                await self._wait_until_heard()
        except BaseException:
            self._stopped = True
            raise
        finally:
            self._active = False

    async def play_stream(
        self,
        chunks: AsyncIterator[bytes],
        on_first_audio: Callable[[], None] | None = None,
    ) -> None:
        """Forward PCM while it is still arriving; return once it has been heard.

        Odd-length chunks are joined with a carry so only whole samples go out.
        :meth:`stop` ends the forwarding promptly, even while the source is
        waiting for its next chunk.
        """
        self._begin()
        wake = self._wake
        iterator = aiter(chunks)
        stop_wait = asyncio.ensure_future(wake.wait())
        next_chunk: asyncio.Future[bytes] | None = None
        started = False
        try:
            carry = b""
            while not self._stopped and not self._closed:
                next_chunk = asyncio.ensure_future(anext(iterator))
                await asyncio.wait({next_chunk, stop_wait}, return_when=asyncio.FIRST_COMPLETED)
                if not next_chunk.done():
                    break  # stopped while the source was still thinking
                try:
                    chunk = next_chunk.result()
                except StopAsyncIteration:
                    next_chunk = None
                    break
                next_chunk = None
                if self._stopped or self._closed:
                    break
                data = carry + chunk
                cut = len(data) - len(data) % SAMPLE_WIDTH
                carry = data[cut:]
                if not cut:
                    continue
                if not started:
                    started = True
                    await self._send_json({"type": "audio_start"})
                    self.started_at = self._clock()
                    if on_first_audio is not None:
                        try:
                            on_first_audio()
                        except Exception:
                            logger.exception("on_first_audio callback failed")
                if await self._send_bytes(data[:cut]):
                    self.bytes_sent += cut
                    self._advance_playhead(cut)
            if carry:
                logger.debug("dropping a ragged %d byte tail of streamed audio", len(carry))
            if started and not self._stopped and not self._closed:
                await self._send_json({"type": "audio_end"})
                await self._wait_until_heard()
        except BaseException:
            self._stopped = True
            raise
        finally:
            try:
                if not stop_wait.done():
                    stop_wait.cancel()
                if next_chunk is not None:
                    if not next_chunk.done():
                        next_chunk.cancel()
                        await asyncio.wait({next_chunk})
                    if not next_chunk.cancelled():
                        next_chunk.exception()  # retrieved, so asyncio does not warn
                aclose = getattr(iterator, "aclose", None)
                if aclose is not None:
                    with contextlib.suppress(Exception):
                        await aclose()
            finally:
                self._active = False

    async def stop(self) -> None:
        """Cut the current playback short and tell the browser to drop its buffer."""
        self._stopped = True
        self._wake.set()
        if self._active and not self._closed and not self._stop_sent:
            self._stop_sent = True
            await self._send_json({"type": "audio_stop"})

    # -- internals ---------------------------------------------------------

    def _begin(self) -> None:
        """Reset everything that belongs to one playback."""
        self._stopped = False
        self._stop_sent = False
        self._active = True
        self._wake = asyncio.Event()
        self.started_at = None
        self.bytes_sent = 0
        self.playhead = 0.0

    def _advance_playhead(self, nbytes: int) -> None:
        """Track where the browser's playhead ends after this chunk.

        The browser schedules each chunk at ``max(playhead, now)``, so a chunk
        that arrives after the previous one ran out starts late, not back to back.
        """
        chunk_s = nbytes / (SAMPLE_RATE * SAMPLE_WIDTH * CHANNELS)
        self.playhead = max(self.playhead, self._clock()) + chunk_s

    async def _wait_until_heard(self) -> None:
        """Sleep until the browser should have played everything sent, or until stopped."""
        if self.started_at is None or self._stopped:
            return
        deadline = self.playhead + self.tail_s
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._wake.wait(), timeout=max(0.0, deadline - self._clock()))

    async def _send_json(self, message: dict[str, Any]) -> bool:
        """Send one control message; a broken socket is noted, never raised."""
        if self._closed:
            return False
        try:
            await self._send_json_raw(message)
        except Exception:
            logger.debug("could not send %s to the browser", message.get("type"), exc_info=True)
            self._closed = True
            return False
        return True

    async def _send_bytes(self, data: bytes) -> bool:
        """Send one audio chunk; a broken socket is noted, never raised."""
        if self._closed:
            return False
        try:
            await self._send_bytes_raw(data)
        except Exception:
            logger.debug("could not send audio to the browser", exc_info=True)
            self._closed = True
            return False
        return True


# -------------------------------------------------------------------- settings


class WebVoiceUnavailable(RuntimeError):
    """Why a browser cannot talk to her right now."""

    def __init__(self, reason: str, message: str, close_code: int) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message
        self.close_code = close_code


def resolve_web_tts(settings: Settings) -> str:
    """The voice a browser conversation speaks with: ``elevenlabs`` or ``none``.

    Raises:
        ValueError: for anything but ``auto``, ``elevenlabs`` or ``none`` — the
            browser can only play raw PCM, so ``say`` is refused.
    """
    kind = (settings.web_voice_tts or "auto").strip().lower()
    if kind not in WEB_TTS_CHOICES:
        raise ValueError(
            f"Unknown GAIA_WEB_VOICE_TTS={settings.web_voice_tts!r}; "
            "use 'auto', 'elevenlabs' or 'none' (the browser can only play pcm)."
        )
    if kind == "auto":
        if settings.elevenlabs_api_key and settings.elevenlabs_voice_id:
            return "elevenlabs"
        return "none"
    return kind


def web_settings(settings: Settings) -> Settings:
    """The settings of a browser conversation: its own voice, barge-in rules and noise gate."""
    return settings.model_copy(
        update={
            "tts": resolve_web_tts(settings),
            "barge_in_enabled": settings.web_barge_in_enabled,
            "barge_in_grace_s": settings.web_barge_in_grace_s,
            "barge_in_min_speech_s": settings.web_barge_in_min_speech_s,
            "vad_noise_gate_db": settings.web_vad_noise_gate_db,
        }
    )


# --------------------------------------------------------------------- session


class WebVoiceSession:
    """One browser, one conversation: its own brain, voice and VoiceLoop over the socket."""

    def __init__(
        self,
        session_id: str,
        deps: Deps,
        settings: Settings,
        bus: Any,
        send_json: SendJson,
        send_bytes: SendBytes,
        close_socket: CloseSocket | None = None,
        *,
        stt: STT,
        tts: TTS,
        brain: Any,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.session_id = session_id
        self.settings = settings
        self.brain = brain
        self._send_json = send_json
        self._close_socket = close_socket
        self._clock = clock
        self.mic = WebSocketMic()
        self.player = WebSocketPlayer(
            send_json, send_bytes, tail_s=settings.web_playback_tail_s, clock=clock
        )
        self.speaker = Speaker(tts, self.player, clock=clock)
        self.loop = VoiceLoop(
            deps,
            brain,
            settings,
            bus,
            stt=stt,
            mic=self.mic,
            speaker=self.speaker,
            clock=clock,
            source=WEB_SOURCE,
            label=WEB_LABEL,
            on_state=self._relay_state,
        )
        self.phase = "new"
        self.stop_requested = False
        self.started_at: float | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def state(self) -> str:
        """What the loop is doing: ``idle``, ``listening``, ``thinking`` or ``speaking``."""
        return self.loop.state

    def hello(self) -> dict[str, Any]:
        """The first message the browser receives."""
        return {
            "type": "hello",
            "session_id": self.session_id,
            "sample_rate": SAMPLE_RATE,
            "tts": self.settings.tts,
            "state": self.loop.state,
            "barge_in": self.loop.barge_in_enabled,
        }

    async def start(self) -> None:
        """Start listening to the browser."""
        await self.loop.start()
        self.started_at = self._clock()
        self.phase = "live"
        logger.info("browser conversation %s is live", self.session_id)

    def feed_audio(self, data: bytes) -> int:
        """Hand microphone bytes from the socket to the loop; returns frames queued."""
        if self.phase != "live":
            return 0
        return self.mic.push(data)

    async def handle_text(self, text: str) -> dict[str, Any] | None:
        """Handle one JSON text message; returns the reply to send, if any."""
        try:
            message = json.loads(text)
        except (TypeError, ValueError):
            return {"type": "error", "message": "not json"}
        kind = message.get("type") if isinstance(message, dict) else None
        if kind == "ping":
            return {"type": "pong"}
        if kind == "stop":
            self.stop_requested = True
            return None
        logger.debug("ignoring a %r message from the browser", kind)
        return None

    async def stop(self, reason: str = "stopped") -> None:
        """End the conversation (writing the transcript), say goodbye and close."""
        if self.phase in {"closing", "closed"}:
            return
        self.phase = "closing"
        try:
            await self.loop.stop()
        except Exception:
            logger.exception("could not stop the browser conversation %s", self.session_id)
        # The session owns this voice; a VoiceLoop never closes a speaker handed in.
        with contextlib.suppress(Exception):
            await self.speaker.aclose()
        aclose = getattr(self.brain, "aclose", None)
        if aclose is not None:
            with contextlib.suppress(Exception):
                await aclose()
        # Let the last state messages (``idle``) go out before the goodbye.
        pending = {task for task in self._tasks if not task.done()}
        if pending:
            await asyncio.wait(pending, timeout=STATE_FLUSH_TIMEOUT_S)
        with contextlib.suppress(Exception):
            await self._send_json({"type": "bye", "reason": reason})
        if self._close_socket is not None:
            with contextlib.suppress(Exception):
                await self._close_socket()
        for task in list(self._tasks):
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._tasks.clear()
        self.phase = "closed"
        mic = self.mic
        logger.info(
            "browser conversation %s ended (%s): %d frames heard (%.1fs), %d dropped, peak %d",
            self.session_id,
            reason,
            mic.received,
            mic.received * FRAME_MS / 1000,
            mic.dropped,
            mic.peak,
        )

    def _relay_state(self, state: str) -> None:
        """Tell the browser about a new state, without blocking the loop."""
        if self.phase == "closed":
            return
        task = asyncio.create_task(self._send_state(state), name="gaia-web-state")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _send_state(self, state: str) -> None:
        try:
            await self._send_json({"type": "state", "state": state})
        except Exception:
            logger.debug("could not relay state %s to the browser", state, exc_info=True)

    def status(self) -> dict[str, Any]:
        """A small report for the dashboard."""
        since = self._clock() - self.started_at if self.started_at is not None else 0.0
        return {
            "id": self.session_id,
            "state": self.loop.state,
            "phase": self.phase,
            "since_s": round(since, 1),
        }


# --------------------------------------------------------------------- manager


class WebVoiceManager:
    """Hands out at most ``web_voice_max_sessions`` browser conversations at a time."""

    def __init__(
        self,
        runtime: Any,
        *,
        stt_factory: Callable[[Settings], STT] = build_stt,
        tts_factory: Callable[[Settings], TTS] = build_tts,
        brain_factory: Callable[[Deps, Settings], Any] = Brain,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.runtime = runtime
        self.stt_factory = stt_factory
        self.tts_factory = tts_factory
        self.brain_factory = brain_factory
        self._clock = clock
        #: Slots by session id; ``None`` while a session is still being built.
        self._sessions: dict[str, WebVoiceSession | None] = {}

    @property
    def enabled(self) -> bool:
        """Whether browsers may talk to her at all."""
        return bool(self.runtime.settings.web_voice_enabled)

    @property
    def capacity(self) -> int:
        """How many browser conversations may run at once."""
        return int(self.runtime.settings.web_voice_max_sessions)

    @property
    def sessions(self) -> list[WebVoiceSession]:
        """The browser conversations that are fully open."""
        return [session for session in self._sessions.values() if session is not None]

    def _dome_active(self) -> bool:
        voice = getattr(self.runtime, "voice", None)
        return voice is not None and bool(getattr(voice, "running", False))

    def status(self) -> dict[str, Any]:
        """A small report for the dashboard and the API."""
        try:
            tts = resolve_web_tts(self.runtime.settings)
        except ValueError:
            tts = "none"
        count = len(self._sessions)
        return {
            "enabled": self.enabled,
            "tts": tts,
            "sessions": count,
            "capacity": self.capacity,
            "busy": count >= self.capacity,
            "dome_voice_active": self._dome_active(),
            "states": [session.status() for session in self.sessions],
        }

    async def open(
        self,
        send_json: SendJson,
        send_bytes: SendBytes,
        close_socket: CloseSocket | None = None,
    ) -> WebVoiceSession:
        """Open a browser conversation, or raise :class:`WebVoiceUnavailable`.

        Raises:
            WebVoiceUnavailable: when switched off, while the dome is listening,
                or when every slot is taken.
            ValueError: when the configured voice cannot play in a browser.
        """
        if not self.enabled:
            raise WebVoiceUnavailable("disabled", DISABLED_MESSAGE, CLOSE_DISABLED)
        if self._dome_active():
            raise WebVoiceUnavailable("dome_voice_active", DOME_ACTIVE_MESSAGE, CLOSE_BUSY)
        if len(self._sessions) >= self.capacity:
            raise WebVoiceUnavailable("occupied", OCCUPIED_MESSAGE, CLOSE_BUSY)
        session_id = uuid.uuid4().hex[:8]
        while session_id in self._sessions:  # pragma: no cover - astronomically rare
            session_id = uuid.uuid4().hex[:8]
        # Reserve the slot before the first await, so two sockets cannot both get it.
        self._sessions[session_id] = None
        stt: Any = None
        tts: Any = None
        brain: Any = None
        session: WebVoiceSession | None = None
        try:
            settings = web_settings(self.runtime.settings)
            stt = self.stt_factory(settings)
            tts = self.tts_factory(settings)
            fmt = getattr(tts, "audio_format", None)
            if fmt not in {"pcm", "none"}:
                raise ValueError(f"the browser can only play pcm, not {fmt!r}")
            deps = self.runtime.deps()
            brain = self.brain_factory(deps, settings)
            session = WebVoiceSession(
                session_id,
                deps,
                settings,
                self.runtime.bus,
                send_json,
                send_bytes,
                close_socket,
                stt=stt,
                tts=tts,
                brain=brain,
                clock=self._clock,
            )
            await session.start()
        except BaseException:
            self._sessions.pop(session_id, None)
            if session is not None:
                with contextlib.suppress(Exception):
                    await session.loop.stop()
            for part in (stt, tts, brain):
                aclose = getattr(part, "aclose", None)
                if aclose is not None:
                    with contextlib.suppress(Exception):
                        await aclose()
            raise
        self._sessions[session_id] = session
        logger.info("browser conversation %s opened", session_id)
        return session

    async def close(self, session: WebVoiceSession, reason: str = "disconnected") -> None:
        """End ``session`` and free its slot."""
        try:
            await session.stop(reason)
        except Exception:
            logger.exception("could not close the browser conversation %s", session.session_id)
        finally:
            self._sessions.pop(session.session_id, None)

    async def stop_all(self, reason: str = "server_shutdown") -> None:
        """End every browser conversation, e.g. when the server shuts down."""
        for session in self.sessions:
            await self.close(session, reason)


__all__ = [
    "CLOSE_BUSY",
    "CLOSE_DISABLED",
    "CLOSE_ERROR",
    "DISABLED_MESSAGE",
    "DOME_ACTIVE_MESSAGE",
    "OCCUPIED_MESSAGE",
    "WEB_CHUNK_BYTES",
    "WEB_LABEL",
    "WEB_SOURCE",
    "CloseSocket",
    "SendBytes",
    "SendJson",
    "WebSocketMic",
    "WebSocketPlayer",
    "WebVoiceManager",
    "WebVoiceSession",
    "WebVoiceUnavailable",
    "resolve_web_tts",
    "web_settings",
]
