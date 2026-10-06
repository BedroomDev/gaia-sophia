"""Every spoken turn reports its latency exactly once; dropped turns report none."""

from __future__ import annotations

import asyncio
import logging
import math
from pathlib import Path
from typing import Any

import pytest

from gaia.config import Settings
from gaia.conversation.audio import FRAME_BYTES, FRAME_SAMPLES, SAMPLE_RATE
from gaia.conversation.brain import BrainReply
from gaia.conversation.stt import Transcript
from gaia.conversation.tts import NoTTS
from gaia.conversation.voice import VoiceLoop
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


#: Quiet, then somebody speaks, then quiet long enough to close the utterance.
ONE_UTTERANCE = [*silence(5), *tone(20), *silence(15)]


class FakeMic:
    """A microphone that plays back a fixed list of frames, then waits forever."""

    def __init__(self, frames: list[bytes]) -> None:
        self._frames = list(frames)
        self.drained = asyncio.Event()
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    async def frames(self) -> Any:
        for frame in self._frames:
            yield frame
        self.drained.set()
        await asyncio.Event().wait()


class FakeSTT:
    """Hears the same thing every time, as surely as it is told to."""

    def __init__(self, text: str = "hello there", confidence: float | None = None) -> None:
        self.text = text
        self.confidence = confidence
        self.heard: list[int] = []

    async def transcribe(self, pcm16_16k: bytes) -> Transcript:
        self.heard.append(len(pcm16_16k))
        return Transcript(text=self.text, confidence=self.confidence)

    async def aclose(self) -> None: ...


class FakeBrain:
    """Answers without OpenRouter, and remembers what it was asked."""

    def __init__(self, reply: str = "hi") -> None:
        self.reply = reply
        self.asked: list[str] = []

    async def respond(self, user_text: str) -> BrainReply:
        self.asked.append(user_text)
        return BrainReply(text=self.reply)

    async def aclose(self) -> None: ...


class FakePlayer:
    """Plays until somebody stops it, which is what barge-in needs."""

    def __init__(self) -> None:
        self.playing = asyncio.Event()
        self.done = asyncio.Event()
        self.stopped = False

    async def play(self, audio: bytes, fmt: str = "pcm") -> None:
        self.playing.set()
        await self.done.wait()

    async def stop(self) -> None:
        self.stopped = True
        self.done.set()


class FakeClock:
    """A monotonic clock that only moves when a test says so."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class LoudTTS:
    """A voice that returns audio, so the loop really enters ``speaking``."""

    audio_format = "pcm"

    async def synth(self, text: str) -> bytes:
        return b"\x00\x01" * 100

    async def aclose(self) -> None: ...


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        sphere_driver="null",
        projection_driver="null",
        heartbeat_enabled=False,
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
        knowledge_dir=tmp_path / "knowledge",
        data_dir=tmp_path / "data",
        scenes_dir="scenes",
        stt="whisper",
        tts="none",
        vad="energy",
        min_silence_s=0.3,
        voice_session_timeout_s=90,
        voice_streaming=False,
    )


def latencies(bus: EventBus) -> list[dict[str, Any]]:
    return [e.data for e in bus.history(200) if e.type == "turn_latency"]


async def run(settings: Settings, bus: EventBus, **parts: Any) -> None:
    mic = FakeMic(ONE_UTTERANCE)
    loop = VoiceLoop(
        Deps(settings=settings, bus=bus),
        FakeBrain(),  # type: ignore[arg-type]
        settings,
        bus,
        stt=parts.pop("stt", None) or FakeSTT(),  # type: ignore[arg-type]
        tts=parts.pop("tts", None) or NoTTS(),
        mic=mic,
        player=FakePlayer(),
    )
    await loop.start()
    await asyncio.wait_for(mic.drained.wait(), timeout=5)
    await loop.stop()


async def test_a_silent_tts_turn_reports_once(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    bus = EventBus()
    with caplog.at_level(logging.INFO, logger="gaia.latency"):
        await run(settings, bus)
    events = latencies(bus)
    assert len(events) == 1
    assert events[0]["first_audio_ms"] is None
    assert events[0]["endpoint_ms"] == 300
    assert events[0]["tool_rounds"] == 0
    assert events[0]["streamed"] is False
    lines = [r for r in caplog.records if r.name == "gaia.latency"]
    assert len(lines) == 1
    assert lines[0].getMessage().startswith("turn latency:")


async def test_a_turn_with_audio_reports_first_audio(settings: Settings) -> None:
    bus = EventBus()
    await run(settings, bus, tts=LoudTTS())
    events = latencies(bus)
    assert len(events) == 1
    assert events[0]["first_audio_ms"] is not None
    assert events[0]["response_ms"] is not None
    assert events[0]["tts_ttfa_ms"] is not None


async def test_a_dropped_turn_reports_nothing(settings: Settings) -> None:
    bus = EventBus()
    await run(settings, bus, stt=FakeSTT(""))
    assert latencies(bus) == []
