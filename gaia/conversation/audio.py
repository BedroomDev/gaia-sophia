"""Gaia's ears and mouth at the level of samples.

Everything here is deliberately small and hardware-shy: :mod:`sounddevice` is
imported *inside* the functions that need it, so importing this module on a
machine without PortAudio — a CI runner, say — costs nothing and raises
nothing.  What the rest of the package sees is four plain pieces:

* :class:`MicStream` — 16 kHz mono int16 frames arriving on an asyncio queue,
* :class:`Segmenter` — those frames cut into whole utterances by a :class:`VAD`,
* :class:`WebrtcVAD` / :class:`EnergyVAD` — the two ways of hearing speech,
* :class:`Player` — bytes going back out, killable mid-sentence for barge-in.

Sample rate, width and frame size are fixed: 16 kHz signed 16-bit mono in 30 ms
frames is what WebRTC's VAD accepts, what Whisper wants, and what ElevenLabs
Scribe is happy to receive wrapped in a WAV header.
"""

from __future__ import annotations

import array
import asyncio
import contextlib
import io
import logging
import math
import queue
import shutil
import tempfile
import wave
from collections import deque
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

#: The one sample format the whole voice path speaks.
SAMPLE_RATE = 16_000
SAMPLE_WIDTH = 2
CHANNELS = 1

#: WebRTC's VAD only accepts 10, 20 or 30 ms; 30 ms is the calmest.
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * SAMPLE_WIDTH

#: Shorter than this and it was a cough, not a sentence.
MIN_SPEECH_S = 0.3

#: How much of a segment has to be voiced before it counts as an utterance.
#: Speech is continuous; music and room noise trip the VAD in blips, so a
#: segment that is mostly gaps between blips is not somebody talking.
MIN_SPEECH_RATIO = 0.55

#: How strict :class:`WebrtcVAD` is by default: 0 hears everything, 3 rejects
#: most non-speech.
VAD_AGGRESSIVENESS = 3

#: How much audio from *before* the first speech frame we keep, so utterances
#: do not start clipped.
PREROLL_FRAMES = 8

#: How much streamed audio :meth:`Player.play_stream` collects before the
#: first write, so a slow second chunk does not underrun the speaker.
STREAM_PREBUFFER_S = 0.06

#: How long the stream writer waits for the next chunk before looking again
#: whether it has been stopped.
_STREAM_POLL_S = 0.05

#: Queue markers for the stream writer: the source has ended / wake up and look.
_STREAM_END = object()
_STREAM_WAKE = object()

DeviceKind = Literal["input", "output"]


# --------------------------------------------------------------------- devices


def list_devices() -> list[dict[str, Any]]:
    """Every audio device PortAudio can see, marked input/output/default.

    Returns an empty list — with a warning — when :mod:`sounddevice` or the
    audio subsystem is not available, because listing devices is something a
    user does to find out *whether* they have any.
    """
    try:
        import sounddevice
    except Exception as exc:  # pragma: no cover - depends on the host
        logger.warning("No audio devices available: %s", exc)
        return []
    try:
        raw = sounddevice.query_devices()
        default_in, default_out = sounddevice.default.device
    except Exception as exc:  # pragma: no cover - depends on the host
        logger.warning("Could not query audio devices: %s", exc)
        return []
    devices: list[dict[str, Any]] = []
    for index, device in enumerate(raw):
        inputs = int(device.get("max_input_channels", 0))
        outputs = int(device.get("max_output_channels", 0))
        devices.append(
            {
                "index": index,
                "name": str(device.get("name", "")),
                "input": inputs > 0,
                "output": outputs > 0,
                "channels_in": inputs,
                "channels_out": outputs,
                "sample_rate": float(device.get("default_samplerate", 0.0)),
                "default_input": index == default_in,
                "default_output": index == default_out,
            }
        )
    return devices


def resolve_device(spec: str, kind: DeviceKind = "input") -> int | None:
    """Turn ``spec`` into a PortAudio device index.

    ``spec`` may be an index (``"3"``), a case-insensitive substring of a device
    name (``"scarlett"``), or empty for "whatever the system default is".
    Unknown names log a warning and fall back to the default, because a typo in
    ``.env`` should not stop the installation from speaking.
    """
    spec = (spec or "").strip()
    if not spec:
        return None
    if spec.lstrip("-").isdigit():
        return int(spec)
    wanted = spec.casefold()
    for device in list_devices():
        if not device[kind]:
            continue
        if wanted in device["name"].casefold():
            return int(device["index"])
    logger.warning("No %s device matching %r, using the default", kind, spec)
    return None


def format_devices(devices: list[dict[str, Any]]) -> str:
    """Render :func:`list_devices` as a table for ``gaia-talk --list-devices``."""
    if not devices:
        return "No audio devices found."
    width = max(len(device["name"]) for device in devices)
    lines = [f"{'idx':>3}  {'name'.ljust(width)}  in out  default"]
    for device in devices:
        marks = []
        if device["default_input"]:
            marks.append("in")
        if device["default_output"]:
            marks.append("out")
        lines.append(
            f"{device['index']:>3}  {device['name'].ljust(width)}  "
            f"{device['channels_in']:>2} {device['channels_out']:>3}  {','.join(marks)}"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------------ wav


def wav_bytes(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Wrap raw mono 16-bit PCM in a WAV container, in memory."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(CHANNELS)
        handle.setsampwidth(SAMPLE_WIDTH)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)
    return buffer.getvalue()


def duration_s(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> float:
    """How long ``pcm`` lasts, in seconds."""
    return len(pcm) / (sample_rate * SAMPLE_WIDTH * CHANNELS)


def rms(frame: bytes) -> float:
    """Root-mean-square level of one frame, 0..32768."""
    if not frame:
        return 0.0
    samples = array.array("h")
    samples.frombytes(frame[: len(frame) - len(frame) % SAMPLE_WIDTH])
    if not samples:
        return 0.0
    total = math.fsum(float(sample) * float(sample) for sample in samples)
    return math.sqrt(total / len(samples))


def peak(frame: bytes) -> int:
    """The loudest sample of one frame, 0..32768."""
    samples = array.array("h")
    samples.frombytes(frame[: len(frame) - len(frame) % SAMPLE_WIDTH])
    if not samples:
        return 0
    # max/min run in C; abs() per sample in a generator would cost the event loop.
    return max(max(samples), -min(samples))


def frames_of(pcm: bytes, frame_bytes: int = FRAME_BYTES) -> list[bytes]:
    """Cut ``pcm`` into whole frames, dropping any ragged tail."""
    count = len(pcm) // frame_bytes
    return [pcm[i * frame_bytes : (i + 1) * frame_bytes] for i in range(count)]


# ------------------------------------------------------------------------ vad


@runtime_checkable
class VAD(Protocol):
    """Decides, frame by frame, whether somebody is speaking."""

    def is_speech(self, frame: bytes) -> bool:
        """``True`` when this 30 ms frame contains voice."""


@runtime_checkable
class AudioSource(Protocol):
    """Frames in: whatever hands the loop 30 ms of 16 kHz mono PCM16 at a time."""

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def frames(self) -> AsyncIterator[bytes]: ...


@runtime_checkable
class AudioSink(Protocol):
    """Audio out: plays what the voice renders and can be cut short for barge-in."""

    async def play(self, audio: bytes, fmt: str = "pcm") -> None: ...

    async def stop(self) -> None: ...


class EnergyVAD:
    """Speech detection by loudness, with a noise floor that follows the room.

    The floor tracks quiet frames slowly upwards and loud ones not at all, so a
    humming projector raises the bar rather than triggering it.  Always
    available — no wheels, no compiler — and therefore the fallback whenever
    ``webrtcvad`` is missing.
    """

    def __init__(
        self,
        threshold_ratio: float = 3.0,
        floor_alpha: float = 0.02,
        min_floor: float = 60.0,
    ) -> None:
        self.threshold_ratio = threshold_ratio
        self.floor_alpha = floor_alpha
        self.min_floor = min_floor
        self.floor = min_floor

    def is_speech(self, frame: bytes) -> bool:
        """``True`` when the frame is loud enough against the current floor."""
        level = rms(frame)
        speaking = level > max(self.floor * self.threshold_ratio, self.min_floor)
        if not speaking:
            self.floor += (level - self.floor) * self.floor_alpha
            self.floor = max(self.floor, 1.0)
        return speaking


class WebrtcVAD:
    """WebRTC's voice activity detector, as strict as :data:`VAD_AGGRESSIVENESS`."""

    def __init__(
        self, aggressiveness: int = VAD_AGGRESSIVENESS, sample_rate: int = SAMPLE_RATE
    ) -> None:
        import webrtcvad

        self._vad = webrtcvad.Vad(aggressiveness)
        self._sample_rate = sample_rate

    def is_speech(self, frame: bytes) -> bool:
        """``True`` when WebRTC hears voice; malformed frames count as silence."""
        if len(frame) != FRAME_BYTES:
            return False
        try:
            return bool(self._vad.is_speech(frame, self._sample_rate))
        except Exception:  # pragma: no cover - defensive
            logger.debug("webrtcvad rejected a frame", exc_info=True)
            return False


class NoiseGateVAD:
    """Another VAD, but only for voice clearly louder than the room around it.

    In a café the background *is* speech — other people talking — so WebRTC
    rightly hears voice in every frame, the segment never finds its closing
    silence and the visitor waits for the ``max_utterance_s`` cap.  The gate
    takes the quietest frame of the last ``window_s`` seconds as the room's
    noise floor (minimum statistics): a visitor's pauses between words keep
    it down at the room however long the sentence, while chatter without
    pauses sets it at the chatter.  A frame passes on only when it is
    ``margin_db`` above that floor.
    """

    def __init__(self, vad: VAD, margin_db: float, window_s: float = 2.0) -> None:
        self.vad = vad
        self.ratio = 10 ** (margin_db / 20)
        self.levels: deque[float] = deque(maxlen=max(1, round(window_s * 1000 / FRAME_MS)))

    @property
    def floor(self) -> float | None:
        """The room's level: the quietest frame in the window, ``None`` before any."""
        return min(self.levels) if self.levels else None

    def is_speech(self, frame: bytes) -> bool:
        """``True`` when the inner VAD hears voice that stands out from the room."""
        level = max(rms(frame), 1.0)
        self.levels.append(level)
        loud = level >= min(self.levels) * self.ratio
        # Ask the inner VAD every frame, so a stateful one keeps its own history.
        return self.vad.is_speech(frame) and loud


def build_vad(
    kind: str = "auto",
    aggressiveness: int = VAD_AGGRESSIVENESS,
    noise_gate_db: float = 0.0,
) -> VAD:
    """Return the VAD named by ``kind``: ``auto`` prefers WebRTC, then energy.

    ``aggressiveness`` is WebRTC's own 0..3 knob and is ignored by
    :class:`EnergyVAD`, which follows the room instead.  A positive
    ``noise_gate_db`` wraps the result in a :class:`NoiseGateVAD`.
    """
    vad = _build_vad(kind, aggressiveness)
    if noise_gate_db > 0:
        return NoiseGateVAD(vad, noise_gate_db)
    return vad


def _build_vad(kind: str, aggressiveness: int) -> VAD:
    kind = (kind or "auto").strip().lower()
    if kind == "energy":
        return EnergyVAD()
    try:
        return WebrtcVAD(aggressiveness)
    except Exception as exc:
        if kind == "webrtc":
            raise RuntimeError(
                "GAIA_VAD=webrtc but webrtcvad could not be loaded "
                f"({exc}). Install webrtcvad-wheels or set GAIA_VAD=energy."
            ) from exc
        logger.info("webrtcvad unavailable (%s), listening by energy instead", exc)
        return EnergyVAD()


# ------------------------------------------------------------------ segmenting


class Segmenter:
    """Frames in, whole utterances out.

    Speech opens a segment (with a little pre-roll so the first syllable
    survives), ``min_silence_s`` of quiet closes it, and ``max_utterance_s``
    closes it whether the visitor is finished or not.  A segment is only handed
    on when it holds at least ``min_speech_s`` of voice *and* that voice is
    dense enough — ``min_speech_ratio`` of the window between the first and the
    last voiced frame.  Background music trips the VAD in blips, and blips
    scattered over ten seconds add up to half a second of "speech" without
    anybody having said a word.
    """

    def __init__(
        self,
        vad: VAD,
        min_silence_s: float = 0.8,
        max_utterance_s: float = 30.0,
        min_speech_s: float = MIN_SPEECH_S,
        frame_ms: int = FRAME_MS,
        min_speech_ratio: float = MIN_SPEECH_RATIO,
    ) -> None:
        self.vad = vad
        self.frame_ms = frame_ms
        self.min_silence_frames = max(1, round(min_silence_s * 1000 / frame_ms))
        self.max_frames = max(1, round(max_utterance_s * 1000 / frame_ms))
        self.min_speech_frames = max(1, round(min_speech_s * 1000 / frame_ms))
        self.min_speech_ratio = min_speech_ratio
        #: Whether the *last* frame fed in held voice — the raw per-frame answer
        #: of the VAD, unlike :attr:`speaking`, which is about a whole segment.
        #: Barge-in reads it to tell a sustained voice from a single blip.
        self.last_voiced = False
        self._preroll: list[bytes] = []
        self._frames: list[bytes] = []
        self._speech_frames = 0
        self._silence_frames = 0
        self._window_frames = 0
        self._since_open = 0
        self._open = False

    @property
    def speaking(self) -> bool:
        """Whether a segment is currently open."""
        return self._open

    @property
    def trailing_silence_s(self) -> float:
        """How long the open segment has been quiet at its end; 0.0 with none open."""
        if not self._open:
            return 0.0
        return self._silence_frames * self.frame_ms / 1000

    def pending(self) -> bytes | None:
        """The open segment's audio, if :meth:`_close` would hand it on right now.

        Applies exactly the same length and density checks as :meth:`_close`,
        but changes nothing — the segment stays open and keeps growing.  Used
        to start transcribing early while the visitor may still go on talking.
        """
        if not self._open:
            return None
        speech_frames, window = self._speech_frames, self._window_frames
        if speech_frames < self.min_speech_frames:
            return None
        if window and speech_frames / window < self.min_speech_ratio:
            return None
        return b"".join(self._frames)

    def reset(self) -> None:
        """Forget any half-heard utterance.

        The lists are replaced rather than cleared: :meth:`_close` hands the
        frames it just collected to the caller and then resets, so emptying
        them in place would hand back an empty utterance.
        """
        self._preroll = []
        self._frames = []
        self._speech_frames = 0
        self._silence_frames = 0
        self._window_frames = 0
        self._since_open = 0
        self._open = False

    def feed(self, frame: bytes) -> bytes | None:
        """Take one frame; return the finished utterance when one just ended."""
        speech = self.vad.is_speech(frame)
        self.last_voiced = speech
        if not self._open:
            if not speech:
                self._preroll.append(frame)
                del self._preroll[:-PREROLL_FRAMES]
                return None
            self._open = True
            self._frames = [*self._preroll, frame]
            self._preroll = []
            self._speech_frames = 1
            self._silence_frames = 0
            self._since_open = 1
            self._window_frames = 1
            return None

        self._frames.append(frame)
        self._since_open += 1
        if speech:
            self._speech_frames += 1
            self._silence_frames = 0
            self._window_frames = self._since_open
        else:
            self._silence_frames += 1
        if self._silence_frames >= self.min_silence_frames:
            return self._close()
        if len(self._frames) >= self.max_frames:
            logger.debug("Utterance hit the %d frame cap", self.max_frames)
            return self._close()
        return None

    def _close(self) -> bytes | None:
        """End the open segment, unless it was too short or too gappy to mean anything.

        The ratio is measured over the window from the first voiced frame to
        the last, so neither the pre-roll nor the trailing silence that closed
        the segment counts against a visitor who simply stopped talking.
        """
        frames, speech_frames, window = self._frames, self._speech_frames, self._window_frames
        self.reset()
        if speech_frames < self.min_speech_frames:
            return None
        if window and speech_frames / window < self.min_speech_ratio:
            logger.info(
                "Ignoring %d voiced frames spread over %d — noise, not speech",
                speech_frames,
                window,
            )
            return None
        return b"".join(frames)


# ------------------------------------------------------------------------ mic


class MicStream:
    """A microphone as an async iterator of 30 ms frames.

    PortAudio calls back on its own thread; frames are handed to the loop with
    ``call_soon_threadsafe`` and dropped rather than queued forever when
    nobody is reading — falling behind the microphone is better than growing
    without bound.  Implements :class:`AudioSource`.
    """

    def __init__(
        self,
        device: int | None = None,
        sample_rate: int = SAMPLE_RATE,
        frame_samples: int = FRAME_SAMPLES,
        queue_size: int = 100,
    ) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=queue_size)
        self._stream: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._dropped = 0

    def start(self) -> None:
        """Open the input stream. Raises if there is no usable microphone."""
        import sounddevice

        self._loop = asyncio.get_running_loop()
        self._stream = sounddevice.RawInputStream(
            samplerate=self.sample_rate,
            blocksize=self.frame_samples,
            device=self.device,
            channels=CHANNELS,
            dtype="int16",
            callback=self._on_audio,
        )
        self._stream.start()
        logger.info(
            "Microphone open on device %s",
            "default" if self.device is None else self.device,
        )

    def stop(self) -> None:
        """Close the input stream; safe to call twice."""
        stream, self._stream = self._stream, None
        if stream is None:
            return
        with contextlib.suppress(Exception):
            stream.stop()
        with contextlib.suppress(Exception):
            stream.close()
        if self._dropped:
            logger.debug("Dropped %d microphone frames while busy", self._dropped)

    def _on_audio(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        """PortAudio callback — runs on its thread, so it only hands work over."""
        if status:  # pragma: no cover - hardware chatter
            logger.debug("Microphone status: %s", status)
        loop = self._loop
        if loop is None or loop.is_closed():  # pragma: no cover - shutdown race
            return
        loop.call_soon_threadsafe(self._offer, bytes(indata))

    def _offer(self, frame: bytes) -> None:
        try:
            self.queue.put_nowait(frame)
        except asyncio.QueueFull:
            self._dropped += 1

    async def frames(self) -> AsyncIterator[bytes]:
        """Yield frames as they arrive, forever."""
        while True:
            yield await self.queue.get()


# --------------------------------------------------------------------- player


class Player:
    """Plays what Gaia says, and shuts up when interrupted.

    MP3 (what ElevenLabs returns) is handed to the platform player — ``afplay``
    on macOS, ``ffplay``/``mpg123`` elsewhere — as a temporary file, so no audio
    decoding library has to be installed.  Raw PCM goes straight to PortAudio.
    :meth:`stop` kills whichever of the two is running, which is what makes
    barge-in possible.  Implements :class:`AudioSink`.
    """

    #: Command line templates tried in order for encoded audio (mp3, aiff, wav).
    ENCODED_PLAYERS: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("afplay", ()),
        ("ffplay", ("-nodisp", "-autoexit", "-loglevel", "quiet")),
        ("mpg123", ("-q",)),
    )

    def __init__(
        self,
        device: int | None = None,
        sample_rate: int = SAMPLE_RATE,
        stream_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self._stream_factory: Callable[[], Any] = stream_factory or self._default_stream
        self._process: asyncio.subprocess.Process | None = None
        self._stream_queue: queue.Queue[Any] | None = None
        self._stopped = False

    def _default_stream(self) -> Any:
        """A PortAudio output stream for this player's device and rate (not started)."""
        import sounddevice

        return sounddevice.RawOutputStream(
            samplerate=self.sample_rate,
            device=self.device,
            channels=CHANNELS,
            dtype="int16",
        )

    async def play(self, audio: bytes, fmt: str = "mp3") -> None:
        """Play ``audio``, returning when it has finished or been stopped."""
        if not audio:
            return
        self._stopped = False
        if fmt == "pcm":
            await self._play_pcm(audio)
        else:
            await self._play_encoded(audio, fmt)

    async def stop(self) -> None:
        """Cut the current playback short."""
        self._stopped = True
        stream_queue = self._stream_queue
        if stream_queue is not None:
            stream_queue.put_nowait(_STREAM_WAKE)
        process, self._process = self._process, None
        if process is None or process.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        with contextlib.suppress(Exception):
            await process.wait()

    async def _play_encoded(self, audio: bytes, fmt: str) -> None:
        """Write to a temp file and hand it to whichever player exists."""
        command = self._player_command()
        if command is None:
            logger.warning("No command-line audio player found, staying silent")
            return
        path = Path(tempfile.mkdtemp(prefix="gaia-tts-")) / f"say.{fmt}"
        path.write_bytes(audio)
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                str(path),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            if self._stopped:  # stop() landed between play() and spawn
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
            self._process = process
            await process.wait()
        finally:
            self._process = None
            shutil.rmtree(path.parent, ignore_errors=True)

    def _player_command(self) -> list[str] | None:
        for name, flags in self.ENCODED_PLAYERS:
            found = shutil.which(name)
            if found:
                return [found, *flags]
        return None

    async def play_stream(
        self,
        chunks: AsyncIterator[bytes],
        on_first_audio: Callable[[], None] | None = None,
    ) -> None:
        """Play raw PCM while it is still arriving; return once it has been heard.

        One output stream serves the whole of ``chunks``.  A writer thread
        holds back the first write until :data:`STREAM_PREBUFFER_S` of audio
        (or the end of the source) is there, then feeds PortAudio frame by
        frame.  ``on_first_audio`` is called once on the event loop just
        before the first write.  The call only returns after the stream has
        played out — or promptly, without the rest, after :meth:`stop`.  When
        cancelled or when ``chunks`` raises, the writer is stopped and joined,
        the source is closed and the error passes on.
        """
        self._stopped = False
        loop = asyncio.get_running_loop()
        pipe: queue.Queue[Any] = queue.Queue()
        self._stream_queue = pipe
        iterator = aiter(chunks)
        writer = asyncio.ensure_future(
            asyncio.to_thread(self._write_stream, pipe, loop, on_first_audio)
        )
        next_chunk: asyncio.Future[bytes] | None = None
        try:
            carry = b""
            while True:
                next_chunk = asyncio.ensure_future(anext(iterator))
                await asyncio.wait({next_chunk, writer}, return_when=asyncio.FIRST_COMPLETED)
                if writer.done():
                    break  # the writer is gone before the end: stopped, or it failed
                try:
                    chunk = next_chunk.result()
                except StopAsyncIteration:
                    next_chunk = None
                    break
                next_chunk = None
                data = carry + chunk
                cut = len(data) - len(data) % SAMPLE_WIDTH
                carry = data[cut:]
                if cut:
                    pipe.put(data[:cut])
            if carry:
                logger.debug("Dropping a ragged %d byte tail of streamed audio", len(carry))
            pipe.put(_STREAM_END)
            await asyncio.shield(writer)
        except BaseException:
            self._stopped = True
            pipe.put(_STREAM_WAKE)
            raise
        finally:
            try:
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
                if not writer.done():
                    await asyncio.wait({writer})  # join the thread; it is stopping
                if not writer.cancelled() and writer.exception() is not None:
                    logger.debug("Stream writer failed", exc_info=writer.exception())
            finally:
                if self._stream_queue is pipe:
                    self._stream_queue = None

    def _write_stream(
        self,
        pipe: queue.Queue[Any],
        loop: asyncio.AbstractEventLoop,
        on_first_audio: Callable[[], None] | None,
    ) -> None:
        """Writer thread for :meth:`play_stream`: prebuffer, then frame by frame."""
        prebuffer = round(STREAM_PREBUFFER_S * self.sample_rate) * SAMPLE_WIDTH * CHANNELS
        stream = self._stream_factory()
        try:
            stream.start()
            buffer = bytearray()
            ended = False
            started = False
            while not self._stopped:
                wanted = prebuffer if not started else FRAME_BYTES
                if not ended and len(buffer) < wanted:
                    try:
                        item = pipe.get(timeout=_STREAM_POLL_S)
                    except queue.Empty:
                        continue
                    if item is _STREAM_END:
                        ended = True
                    elif item is not _STREAM_WAKE:
                        buffer += item
                    continue
                if not buffer:
                    break  # the source ended and everything has been written
                if not started:
                    started = True
                    if on_first_audio is not None:
                        with contextlib.suppress(RuntimeError):  # loop already closed
                            loop.call_soon_threadsafe(on_first_audio)
                size = min(FRAME_BYTES, len(buffer))
                stream.write(bytes(buffer[:size]))
                del buffer[:size]
        finally:
            if self._stopped:
                halt = getattr(stream, "abort", None) or stream.stop
            else:
                halt = stream.stop  # waits until the last frame has been heard
            with contextlib.suppress(Exception):
                halt()
            with contextlib.suppress(Exception):
                stream.close()

    async def _play_pcm(self, audio: bytes) -> None:
        """Blocking PortAudio playback, pushed onto a worker thread."""

        def run() -> None:
            stream = self._stream_factory()
            stream.start()
            try:
                for offset in range(0, len(audio), FRAME_BYTES):
                    if self._stopped:
                        break
                    stream.write(audio[offset : offset + FRAME_BYTES])
            finally:
                with contextlib.suppress(Exception):
                    stream.stop()
                    stream.close()

        await asyncio.to_thread(run)


__all__ = [
    "CHANNELS",
    "FRAME_BYTES",
    "FRAME_MS",
    "FRAME_SAMPLES",
    "MIN_SPEECH_RATIO",
    "MIN_SPEECH_S",
    "SAMPLE_RATE",
    "SAMPLE_WIDTH",
    "STREAM_PREBUFFER_S",
    "VAD_AGGRESSIVENESS",
    "AudioSink",
    "AudioSource",
    "EnergyVAD",
    "MicStream",
    "NoiseGateVAD",
    "Player",
    "Segmenter",
    "VAD",
    "WebrtcVAD",
    "build_vad",
    "duration_s",
    "format_devices",
    "frames_of",
    "list_devices",
    "peak",
    "resolve_device",
    "rms",
    "wav_bytes",
]
