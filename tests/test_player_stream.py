"""Streamed playback and the segmenter's peek at an open utterance.

No audio hardware is touched: the player gets a fake stream factory that only
records what would have reached PortAudio.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
from collections.abc import AsyncIterator

import pytest

from gaia.conversation.audio import (
    FRAME_BYTES,
    FRAME_SAMPLES,
    SAMPLE_RATE,
    SAMPLE_WIDTH,
    STREAM_PREBUFFER_S,
    EnergyVAD,
    Player,
    Segmenter,
)

PREBUFFER_BYTES = round(STREAM_PREBUFFER_S * SAMPLE_RATE) * SAMPLE_WIDTH


class FakeStream:
    """Stands in for ``sounddevice.RawOutputStream`` and remembers everything."""

    def __init__(self, write_delay: float = 0.0) -> None:
        self.write_delay = write_delay
        self.writes: list[bytes] = []
        self.events: list[str] = []
        self.lock = threading.Lock()

    def start(self) -> None:
        self.events.append("start")

    def write(self, data: bytes) -> None:
        if self.write_delay:
            time.sleep(self.write_delay)
        with self.lock:
            self.writes.append(bytes(data))
        self.events.append("write")

    def stop(self) -> None:
        self.events.append("stop")

    def abort(self) -> None:
        self.events.append("abort")

    def close(self) -> None:
        self.events.append("close")

    @property
    def written(self) -> bytes:
        with self.lock:
            return b"".join(self.writes)


def player_with(stream: FakeStream) -> Player:
    return Player(stream_factory=lambda: stream)


async def source(*chunks: bytes) -> AsyncIterator[bytes]:
    for chunk in chunks:
        yield chunk
        await asyncio.sleep(0)


def pcm(length: int) -> bytes:
    return bytes(index % 251 for index in range(length))


async def wait_until(condition, timeout: float = 2.0) -> None:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition never came true")
        await asyncio.sleep(0.005)


# ------------------------------------------------------------------- player


async def test_every_byte_arrives_in_order_in_whole_frames() -> None:
    stream = FakeStream()
    audio = pcm(FRAME_BYTES * 7 + 100)
    pieces = [audio[i : i + 777] for i in range(0, len(audio), 777)]

    await player_with(stream).play_stream(source(*pieces))

    assert stream.written == audio
    assert all(len(chunk) == FRAME_BYTES for chunk in stream.writes[:-1])
    assert all(len(chunk) % SAMPLE_WIDTH == 0 for chunk in stream.writes)
    assert stream.events[0] == "start"
    assert stream.events[-2:] == ["stop", "close"]
    assert "abort" not in stream.events


async def test_odd_chunk_boundaries_never_split_a_sample() -> None:
    stream = FakeStream()
    audio = pcm(FRAME_BYTES * 3)
    pieces = [audio[:1], audio[1:4], audio[4:1001], audio[1001:]]

    await player_with(stream).play_stream(source(*pieces))

    assert stream.written == audio
    assert all(len(chunk) % SAMPLE_WIDTH == 0 for chunk in stream.writes)


async def test_a_ragged_last_byte_is_dropped() -> None:
    stream = FakeStream()
    audio = pcm(FRAME_BYTES + 3)

    await player_with(stream).play_stream(source(audio))

    assert stream.written == audio[:-1]


async def test_first_audio_is_announced_exactly_once() -> None:
    stream = FakeStream()
    calls: list[int] = []
    audio = pcm(FRAME_BYTES * 10)

    await player_with(stream).play_stream(
        source(*[audio[i : i + 500] for i in range(0, len(audio), 500)]),
        on_first_audio=lambda: calls.append(1),
    )

    assert calls == [1]


async def test_the_first_write_waits_for_the_prebuffer() -> None:
    stream = FakeStream()
    release = asyncio.Event()

    async def slow() -> AsyncIterator[bytes]:
        yield pcm(FRAME_BYTES)  # less than the prebuffer
        await release.wait()
        yield pcm(PREBUFFER_BYTES)

    task = asyncio.create_task(player_with(stream).play_stream(slow()))
    await asyncio.sleep(0.15)
    assert stream.writes == []
    release.set()
    await asyncio.wait_for(task, 2.0)
    assert len(stream.written) == FRAME_BYTES + PREBUFFER_BYTES


async def test_a_short_source_is_played_without_reaching_the_prebuffer() -> None:
    stream = FakeStream()
    audio = pcm(FRAME_BYTES // 2)

    await player_with(stream).play_stream(source(audio))

    assert stream.written == audio


async def test_an_empty_source_is_quiet_and_harmless() -> None:
    stream = FakeStream()
    calls: list[str] = []

    await player_with(stream).play_stream(source(), on_first_audio=lambda: calls.append("x"))
    await player_with(stream).play_stream(source(b"", b""))

    assert calls == []
    assert stream.writes == []
    assert stream.events.count("close") == 2


async def endless(started: asyncio.Event, closed: list[bool]) -> AsyncIterator[bytes]:
    """A source that keeps coming, then hangs — like a TTS still talking."""
    try:
        for _ in range(5):
            yield pcm(FRAME_BYTES * 2)
        started.set()
        await asyncio.Event().wait()
        yield b""  # pragma: no cover - never reached
    finally:
        closed.append(True)


async def test_stop_cuts_the_stream_short_and_returns_promptly() -> None:
    stream = FakeStream(write_delay=0.01)
    player = player_with(stream)
    started = asyncio.Event()
    closed: list[bool] = []
    first = asyncio.Event()

    task = asyncio.create_task(player.play_stream(endless(started, closed), first.set))
    await asyncio.wait_for(first.wait(), 2.0)
    await asyncio.wait_for(started.wait(), 2.0)
    await player.stop()

    began = time.monotonic()
    await asyncio.wait_for(task, 1.0)
    assert time.monotonic() - began < 0.5
    assert len(stream.written) < FRAME_BYTES * 10
    assert "abort" in stream.events
    assert stream.events[-1] == "close"
    assert closed == [True]


async def test_stop_mid_stream_skips_the_rest_of_a_finite_source() -> None:
    stream = FakeStream(write_delay=0.02)
    player = player_with(stream)
    audio = pcm(FRAME_BYTES * 40)
    first = asyncio.Event()

    task = asyncio.create_task(player.play_stream(source(audio), first.set))
    await asyncio.wait_for(first.wait(), 2.0)
    await player.stop()
    await asyncio.wait_for(task, 1.0)

    assert 0 < len(stream.written) < len(audio)
    assert audio.startswith(stream.written)
    assert stream.events[-1] == "close"


async def test_cancelling_stops_the_writer_and_closes_the_source() -> None:
    stream = FakeStream()
    player = player_with(stream)
    started = asyncio.Event()
    closed: list[bool] = []

    task = asyncio.create_task(player.play_stream(endless(started, closed)))
    await asyncio.wait_for(started.wait(), 2.0)
    await wait_until(lambda: bool(stream.writes))
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1.0)
    assert closed == [True]
    assert stream.events[-1] == "close"  # the writer thread has finished
    assert player._stream_queue is None


async def test_cancelling_while_waiting_for_playout_still_joins_the_writer() -> None:
    stream = FakeStream(write_delay=0.02)
    player = player_with(stream)
    first = asyncio.Event()

    task = asyncio.create_task(player.play_stream(source(pcm(FRAME_BYTES * 40)), first.set))
    await asyncio.wait_for(first.wait(), 2.0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1.0)
    assert stream.events[-1] == "close"
    assert len(stream.written) < FRAME_BYTES * 40


async def test_a_failing_source_is_cleaned_up_and_passed_on() -> None:
    stream = FakeStream()

    async def broken() -> AsyncIterator[bytes]:
        yield pcm(FRAME_BYTES * 4)
        raise ValueError("tts went away")

    with pytest.raises(ValueError, match="tts went away"):
        await asyncio.wait_for(player_with(stream).play_stream(broken()), 2.0)
    assert stream.events[-1] == "close"


async def test_a_failing_device_is_passed_on() -> None:
    def no_device() -> FakeStream:
        raise OSError("no speaker")

    player = Player(stream_factory=no_device)
    with pytest.raises(OSError, match="no speaker"):
        await asyncio.wait_for(player.play_stream(source(pcm(FRAME_BYTES * 4))), 2.0)


async def test_plain_pcm_playback_uses_the_same_factory() -> None:
    stream = FakeStream()
    audio = pcm(FRAME_BYTES * 3 + 10)

    await player_with(stream).play(audio, "pcm")

    assert stream.written == audio
    assert stream.events[0] == "start"
    assert stream.events[-1] == "close"


# ---------------------------------------------------------------- segmenter


def silence(frames: int = 1) -> list[bytes]:
    return [b"\x00" * FRAME_BYTES for _ in range(frames)]


def tone(frames: int = 1, amplitude: int = 8000, hz: float = 440.0) -> list[bytes]:
    out = []
    phase = 0
    for _ in range(frames):
        samples = bytearray()
        for _index in range(FRAME_SAMPLES):
            value = int(amplitude * math.sin(2 * math.pi * hz * phase / SAMPLE_RATE))
            samples += value.to_bytes(2, "little", signed=True)
            phase += 1
        out.append(bytes(samples))
    return out


def segmenter() -> Segmenter:
    return Segmenter(EnergyVAD(), min_silence_s=0.3, max_utterance_s=5.0, min_speech_s=0.3)


def blips() -> list[bytes]:
    frames: list[bytes] = []
    for _ in range(18):
        frames += tone(1)
        frames += silence(3)
    return frames


def test_nothing_is_pending_while_nobody_speaks() -> None:
    cutter = segmenter()
    for frame in silence(10):
        cutter.feed(frame)
    assert cutter.pending() is None
    assert cutter.trailing_silence_s == 0.0


def test_music_blips_are_never_pending() -> None:
    cutter = segmenter()
    for frame in [*silence(5), *blips()]:
        cutter.feed(frame)
        assert cutter.pending() is None


def test_dense_speech_is_pending_before_it_closes() -> None:
    cutter = segmenter()
    for frame in [*silence(5), *tone(18), *silence(4)]:
        assert cutter.feed(frame) is None
    peek = cutter.pending()

    assert peek is not None
    assert cutter.speaking
    assert cutter.trailing_silence_s == pytest.approx(4 * 0.03)


def test_too_little_speech_is_not_pending() -> None:
    cutter = segmenter()
    for frame in [*silence(5), *tone(3)]:
        cutter.feed(frame)
    assert cutter.speaking
    assert cutter.pending() is None


def test_peeking_changes_nothing() -> None:
    """With and without pending(), the same frames give the same utterances."""
    frames = [*silence(5), *tone(18), *silence(15), *blips(), *silence(15), *tone(12), *silence(15)]
    plain, peeked = segmenter(), segmenter()
    found_plain: list[bytes] = []
    found_peeked: list[bytes] = []
    for frame in frames:
        if (out := plain.feed(frame)) is not None:
            found_plain.append(out)
        peeked.pending()
        _ = peeked.trailing_silence_s
        if (out := peeked.feed(frame)) is not None:
            found_peeked.append(out)
        peeked.pending()

    assert found_peeked == found_plain
    assert len(found_plain) == 2


def test_pending_is_what_closing_now_would_hand_on() -> None:
    cutter = segmenter()
    for frame in [*silence(5), *tone(18), *silence(3)]:
        cutter.feed(frame)
    peek = cutter.pending()
    assert peek == cutter._close()


def test_trailing_silence_resets_when_the_voice_returns() -> None:
    cutter = segmenter()
    for frame in [*silence(2), *tone(10), *silence(5)]:
        cutter.feed(frame)
    assert cutter.trailing_silence_s == pytest.approx(0.15)
    cutter.feed(tone(1)[0])
    assert cutter.trailing_silence_s == 0.0
