"""Speculative transcription and warm-ups: latency hidden in the closing silence.

The segmenter still decides alone when an utterance ends and what is noise;
these tests check that an early transcript is used only when the visitor really
stayed quiet, that music never costs a transcription, that the gate still
weighs every transcript, and that warming the connections is rare and harmless.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from gaia.config import Settings
from gaia.conversation.audio import FRAME_BYTES, FRAME_SAMPLES, SAMPLE_RATE
from gaia.conversation.brain import BrainReply
from gaia.conversation.stt import Transcript
from gaia.conversation.voice import SPEC_MAX_PER_SEGMENT, VoiceLoop
from gaia.events import EventBus
from gaia.services import Deps


def silence(frames: int) -> list[bytes]:
    return [b"\x00" * FRAME_BYTES for _ in range(frames)]


def tone(frames: int, amplitude: int = 8000) -> list[bytes]:
    out = []
    phase = 0
    for _ in range(frames):
        samples = bytearray()
        for _index in range(FRAME_SAMPLES):
            value = int(amplitude * math.sin(2 * math.pi * 440.0 * phase / SAMPLE_RATE))
            samples += value.to_bytes(2, "little", signed=True)
            phase += 1
        out.append(bytes(samples))
    return out


#: 0.3 s of early silence is 10 frames; 0.8 s closes the utterance after 27.
EARLY = 10
CLOSE = 27


class FakeMic:
    def start(self) -> None: ...

    def stop(self) -> None: ...

    async def frames(self) -> Any:
        await asyncio.Event().wait()
        yield b""  # pragma: no cover


class SpecSTT:
    """A cloud-like transcriber that says how many frames it heard.

    With ``gate`` every call waits for it; with ``fail_first`` the first call
    raises.  ``started`` records each call as it begins.
    """

    speculative_ok = True

    def __init__(
        self,
        text: str | None = None,
        *,
        gate: asyncio.Event | None = None,
        fail_first: bool = False,
    ) -> None:
        self.text = text
        self.gate = gate
        self.fail_first = fail_first
        self.started: list[int] = []
        self.finished: list[int] = []
        self.cancelled = 0
        self.warmed = 0

    async def transcribe(self, pcm16_16k: bytes) -> Transcript:
        frames = len(pcm16_16k) // FRAME_BYTES
        self.started.append(frames)
        try:
            if self.gate is not None:
                await self.gate.wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if self.fail_first and len(self.started) == 1:
            raise RuntimeError("scribe hiccup")
        self.finished.append(frames)
        text = self.text if self.text is not None else f"I said {frames} frames"
        return Transcript(text=text, confidence=0.9)

    async def warm(self) -> None:
        self.warmed += 1

    async def aclose(self) -> None: ...


class LocalSTT(SpecSTT):
    """Like Whisper: never worth running speculatively."""

    speculative_ok = False


class BareSTT:
    """A transcriber that does not say anything about speculation at all."""

    def __init__(self) -> None:
        self.started: list[int] = []

    async def transcribe(self, pcm16_16k: bytes) -> Transcript:
        self.started.append(len(pcm16_16k) // FRAME_BYTES)
        return Transcript(text="hello there you", confidence=0.9)

    async def aclose(self) -> None: ...


class FakeBrain:
    def __init__(self, *, warm_raises: bool = False) -> None:
        self.asked: list[str] = []
        self.warm_raises = warm_raises
        self.warmed = 0
        self.history: list[dict[str, Any]] = []

    async def respond(
        self, user_text: str, on_sentence: Callable[[str], None] | None = None
    ) -> BrainReply:
        self.asked.append(user_text)
        if on_sentence is not None:
            on_sentence("Mm, yes.")
        return BrainReply(text="Mm, yes.", streamed=on_sentence is not None)

    async def warm(self) -> None:
        self.warmed += 1
        if self.warm_raises:
            raise RuntimeError("no network")

    async def aclose(self) -> None: ...


class ClipTTS:
    audio_format = "aiff"

    def __init__(self) -> None:
        self.warmed = 0

    async def synth(self, text: str) -> bytes:
        return b"FORM" + text.encode()

    def warm(self) -> None:  # a synchronous warm-up that throws must not matter
        self.warmed += 1
        raise RuntimeError("boom")

    async def aclose(self) -> None: ...


class ClipPlayer:
    def __init__(self) -> None:
        self.played: list[bytes] = []

    async def play(self, audio: bytes, fmt: str = "pcm") -> None:
        self.played.append(audio)

    async def stop(self) -> None: ...


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "sphere_driver": "null",
        "projection_driver": "null",
        "heartbeat_enabled": False,
        "embedder": "hash",
        "chroma_dir": tmp_path / "chroma",
        "knowledge_dir": tmp_path / "knowledge",
        "data_dir": tmp_path / "data",
        "scenes_dir": "scenes",
        "stt": "whisper",
        "tts": "none",
        "vad": "energy",
        "min_silence_s": 0.8,
        "stt_early_silence_s": 0.3,
        "voice_session_timeout_s": 90,
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


def make_loop(
    settings: Settings,
    bus: EventBus,
    stt: Any,
    *,
    brain: FakeBrain | None = None,
    tts: Any | None = None,
    clock: FakeClock | None = None,
) -> VoiceLoop:
    return VoiceLoop(
        Deps(settings=settings, bus=bus),
        brain or FakeBrain(),  # type: ignore[arg-type]
        settings,
        bus,
        stt=stt,
        tts=tts or ClipTTS(),
        mic=FakeMic(),
        player=ClipPlayer(),
        clock=clock or FakeClock(),
    )


async def feed_all(loop: VoiceLoop, frames: list[bytes]) -> None:
    """Feed frame by frame, letting background tasks run in between like the mic does."""
    for frame in frames:
        await loop.feed(frame)
        await asyncio.sleep(0)


async def until(condition: Callable[[], bool], timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition never became true")
        await asyncio.sleep(0.001)


async def settle(loop: VoiceLoop) -> None:
    await until(lambda: loop._turn_task is None and not loop._handling)
    if loop._speaking is not None:
        await asyncio.wait_for(asyncio.shield(loop._speaking), timeout=2)


def latencies(bus: EventBus) -> list[dict[str, Any]]:
    return [e.data for e in bus.history(200) if e.type == "turn_latency"]


# ------------------------------------------------------------- the early guess


@pytest.mark.parametrize("streaming", [True, False])
async def test_quiet_visitor_uses_the_speculative_transcript(
    tmp_path: Path, bus: EventBus, streaming: bool
) -> None:
    settings = make_settings(tmp_path, voice_streaming=streaming)
    stt = SpecSTT()
    brain = FakeBrain()
    loop = make_loop(settings, bus, stt, brain=brain)
    await loop.start()

    await feed_all(loop, [*silence(5), *tone(20), *silence(EARLY)])
    assert len(stt.started) == 1  # started at 0.3 s of quiet, before the endpoint
    spec_frames = stt.started[0]

    await feed_all(loop, silence(CLOSE - EARLY))
    await settle(loop)

    assert stt.started == [spec_frames]  # no second transcription
    assert brain.asked == [f"I said {spec_frames} frames"]
    [report] = latencies(bus)
    assert report["speculative_stt"] is True
    await loop.stop()


async def test_visitor_keeps_talking_and_the_guess_is_thrown_away(
    settings: Settings, bus: EventBus
) -> None:
    stt = SpecSTT()
    brain = FakeBrain()
    loop = make_loop(settings, bus, stt, brain=brain)
    await loop.start()

    await feed_all(loop, [*silence(5), *tone(20), *silence(EARLY)])
    assert len(stt.started) == 1
    spec = loop._spec
    assert spec is not None
    # The pause was only a breath: the visitor goes on.
    await feed_all(loop, tone(15))
    assert loop._spec is None
    assert spec.done()

    await feed_all(loop, silence(CLOSE))
    await settle(loop)

    # A fresh guess on the final pause covers the whole utterance and is used.
    assert len(stt.started) == 2
    final = stt.started[-1]
    assert final > stt.started[0]  # the whole utterance, not the early part
    assert brain.asked == [f"I said {final} frames"]
    [report] = latencies(bus)
    assert report["speculative_stt"] is True
    await loop.stop()


async def test_at_most_a_few_guesses_per_segment(settings: Settings, bus: EventBus) -> None:
    stt = SpecSTT()
    loop = make_loop(settings, bus, stt)
    await loop.start()

    frames = [*silence(5), *tone(20)]
    for _ in range(SPEC_MAX_PER_SEGMENT + 2):
        frames += [*silence(EARLY + 1), *tone(15)]
    await feed_all(loop, frames)

    assert len(stt.started) == SPEC_MAX_PER_SEGMENT
    await loop.stop()


async def test_music_blips_never_cost_a_transcription(settings: Settings, bus: EventBus) -> None:
    stt = SpecSTT()
    brain = FakeBrain()
    loop = make_loop(settings, bus, stt, brain=brain)
    await loop.start()

    blips: list[bytes] = []
    for _ in range(20):
        blips += [*tone(1), *silence(3)]
    await feed_all(loop, [*silence(5), *blips, *silence(CLOSE)])

    assert stt.started == []
    assert brain.asked == []
    await loop.stop()


@pytest.mark.parametrize("stt_factory", [LocalSTT, BareSTT])
async def test_never_without_speculative_ok(
    settings: Settings, bus: EventBus, stt_factory: Callable[[], Any]
) -> None:
    stt = stt_factory()
    loop = make_loop(settings, bus, stt)
    await loop.start()

    await feed_all(loop, [*silence(5), *tone(20), *silence(EARLY + 5)])
    assert stt.started == []
    assert loop._spec is None

    await feed_all(loop, silence(CLOSE))
    await settle(loop)
    assert len(stt.started) == 1  # only the ordinary transcription at the endpoint
    await loop.stop()


async def test_never_with_the_setting_off(tmp_path: Path, bus: EventBus) -> None:
    settings = make_settings(tmp_path, stt_speculative=False)
    stt = SpecSTT()
    loop = make_loop(settings, bus, stt)
    await loop.start()

    await feed_all(loop, [*silence(5), *tone(20), *silence(EARLY + 5)])
    assert stt.started == []

    await feed_all(loop, silence(CLOSE))
    await settle(loop)
    assert len(stt.started) == 1
    [report] = latencies(bus)
    assert report["speculative_stt"] is False
    await loop.stop()


async def test_a_failing_guess_falls_back_to_a_fresh_transcription(
    settings: Settings, bus: EventBus
) -> None:
    stt = SpecSTT(fail_first=True)
    brain = FakeBrain()
    loop = make_loop(settings, bus, stt, brain=brain)
    await loop.start()

    await feed_all(loop, [*silence(5), *tone(20), *silence(CLOSE)])
    await settle(loop)

    assert len(stt.started) == 2
    assert brain.asked == [f"I said {stt.started[1]} frames"]
    [report] = latencies(bus)
    assert report["speculative_stt"] is False
    await loop.stop()


async def test_a_rejected_guess_makes_no_turn(settings: Settings, bus: EventBus) -> None:
    stt = SpecSTT(text="hm")  # one word: the gate drops it
    brain = FakeBrain()
    loop = make_loop(settings, bus, stt, brain=brain)
    await loop.start()

    await feed_all(loop, [*silence(5), *tone(20), *silence(CLOSE)])
    await settle(loop)

    assert len(stt.started) == 1  # the guess was used, and weighed like any transcript
    assert brain.asked == []
    assert latencies(bus) == []
    assert loop.state == "listening"
    assert loop._session is None
    await loop.stop()


async def test_a_guess_still_in_flight_is_awaited_at_the_endpoint(
    settings: Settings, bus: EventBus
) -> None:
    gate = asyncio.Event()
    stt = SpecSTT(gate=gate)
    brain = FakeBrain()
    loop = make_loop(settings, bus, stt, brain=brain)
    await loop.start()

    await feed_all(loop, [*silence(5), *tone(20), *silence(CLOSE - 1)])
    feeding = asyncio.create_task(loop.feed(silence(1)[0]))
    await until(lambda: loop.state == "thinking")
    gate.set()
    await feeding
    await settle(loop)

    assert stt.started == stt.finished
    assert len(stt.started) == 1
    assert brain.asked == [f"I said {stt.started[0]} frames"]
    await loop.stop()


async def test_stop_cancels_a_pending_guess(settings: Settings, bus: EventBus) -> None:
    stt = SpecSTT(gate=asyncio.Event())  # never answers
    loop = make_loop(settings, bus, stt)
    await loop.start()

    await feed_all(loop, [*silence(5), *tone(20), *silence(EARLY + 2)])
    spec = loop._spec
    assert spec is not None and not spec.done()

    await asyncio.wait_for(loop.stop(), timeout=2)
    assert spec.cancelled()
    assert stt.cancelled == 1
    assert loop._spec is None


async def test_a_reset_drops_the_guess(settings: Settings, bus: EventBus) -> None:
    stt = SpecSTT(gate=asyncio.Event())
    loop = make_loop(settings, bus, stt)
    await loop.start()

    await feed_all(loop, [*silence(5), *tone(20), *silence(EARLY + 2)])
    spec = loop._spec
    assert spec is not None
    await loop._barge_in()  # one of the places that resets the segmenter
    await asyncio.sleep(0)

    assert loop._spec is None
    assert spec.cancelled()
    await loop.stop()


# ------------------------------------------------------------------- warm-ups


async def test_warm_up_when_somebody_starts_to_speak_and_throttled(
    settings: Settings, bus: EventBus
) -> None:
    stt = SpecSTT(text="hm")  # keep the loop free: every segment is dropped
    brain = FakeBrain(warm_raises=True)
    tts = ClipTTS()
    clock = FakeClock()
    loop = make_loop(settings, bus, stt, brain=brain, tts=tts, clock=clock)
    await loop.start()

    await feed_all(loop, silence(5))
    assert (stt.warmed, tts.warmed, brain.warmed) == (0, 0, 0)

    await feed_all(loop, [*tone(20), *silence(CLOSE)])
    await settle(loop)
    await until(lambda: not loop._warming)
    assert (stt.warmed, tts.warmed, brain.warmed) == (1, 1, 1)

    clock.advance(5.0)
    await feed_all(loop, [*tone(20), *silence(CLOSE)])
    await settle(loop)
    await until(lambda: not loop._warming)
    assert (stt.warmed, tts.warmed, brain.warmed) == (1, 1, 1)  # throttled

    clock.advance(20.0)
    await feed_all(loop, [*tone(20), *silence(CLOSE)])
    await settle(loop)
    await until(lambda: not loop._warming)
    assert (stt.warmed, tts.warmed, brain.warmed) == (2, 2, 2)

    assert loop.running  # throwing warm-ups changed nothing
    await loop.stop()
