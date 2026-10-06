"""The streamed voice turn: she starts speaking at the first finished sentence.

Everything is a stand-in — microphone, transcriber, brain, voice and player —
so what is under test is the loop around the shared :class:`Speaker`: the
states it announces, the one ``turn_latency`` per turn, barge-in in the middle
of a stream, and reflections that must never wake her up.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gaia.config import Settings
from gaia.conversation import timing
from gaia.conversation.audio import FRAME_BYTES, FRAME_SAMPLES, SAMPLE_RATE
from gaia.conversation.brain import BrainReply
from gaia.conversation.session import GAIA, VISITOR
from gaia.conversation.speech import Speaker
from gaia.conversation.stt import Transcript
from gaia.conversation.tts import NoTTS
from gaia.conversation.voice import VoiceLoop
from gaia.events import EventBus
from gaia.runtime import Runtime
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

    def start(self) -> None: ...

    def stop(self) -> None: ...

    async def frames(self) -> Any:
        for frame in self._frames:
            yield frame
        self.drained.set()
        await asyncio.Event().wait()


class FakeSTT:
    def __init__(self, text: str = "hello there") -> None:
        self.text = text

    async def transcribe(self, pcm16_16k: bytes) -> Transcript:
        return Transcript(text=self.text, confidence=None)

    async def aclose(self) -> None: ...


class StreamBrain:
    """Hands over sentences one by one, like the streaming brain does.

    With ``hold`` the first turn stops after its first sentence until
    ``release`` is set, so a test can look at her mid-answer.
    """

    def __init__(self, *sentences: str, hold: bool = False, fail: bool = False) -> None:
        self.sentences = list(sentences) if sentences else ["I am here.", "Come closer."]
        self.hold = hold
        self.fail = fail
        self.release = asyncio.Event()
        self.asked: list[str] = []
        self.callbacks: list[Callable[[str], None] | None] = []
        self.finished = 0
        self.cancelled = 0
        self.history: list[dict[str, Any]] = []

    async def respond(
        self, user_text: str, on_sentence: Callable[[str], None] | None = None
    ) -> BrainReply:
        self.asked.append(user_text)
        self.callbacks.append(on_sentence)
        hold, self.hold = self.hold, False
        if on_sentence is not None:
            timing.note("streamed", True)
        try:
            if self.fail:
                raise RuntimeError("the mind went blank")
            for index, sentence in enumerate(self.sentences):
                if on_sentence is not None:
                    on_sentence(sentence)
                if index == 0 and hold:
                    await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        self.finished += 1
        return BrainReply(text=" ".join(self.sentences), streamed=on_sentence is not None)

    async def aclose(self) -> None: ...


class StreamTTS:
    """A PCM voice with ``stream()``; with ``gate`` it waits before the first chunk."""

    audio_format = "pcm"

    def __init__(self, gate: asyncio.Event | None = None) -> None:
        self.gate = gate
        self.streamed: list[str] = []
        self.closed = False

    async def stream(self, text: str, previous_text: str = "") -> AsyncIterator[bytes]:
        self.streamed.append(text)
        if self.gate is not None:
            await self.gate.wait()
        yield b"\x00\x01" * 50

    async def synth(self, text: str) -> bytes:
        return b"\x00\x01" * 50

    async def aclose(self) -> None:
        self.closed = True


class SayTTS:
    """Like macOS ``say``: whole AIFF clips, no streaming."""

    audio_format = "aiff"

    def __init__(self) -> None:
        self.synthesised: list[str] = []

    async def synth(self, text: str) -> bytes:
        self.synthesised.append(text)
        return b"FORM" + text.encode()

    async def aclose(self) -> None: ...


class ClipPlayer:
    """Plays whole clips (path B); with ``hold`` it keeps playing until stopped."""

    def __init__(self, hold: bool = False) -> None:
        self.hold = hold
        self.chunks: list[bytes] = []
        self.played: list[tuple[bytes, str]] = []
        self.stops = 0
        self.first_audio = asyncio.Event()
        self._stop = asyncio.Event()

    async def play(self, audio: bytes, fmt: str = "pcm") -> None:
        self._stop = asyncio.Event()  # like the real player: a new clip starts unstopped
        self.played.append((audio, fmt))
        self.first_audio.set()
        if self.hold:
            await self._stop.wait()

    async def stop(self) -> None:
        self.stops += 1
        self._stop.set()


class StreamPlayer(ClipPlayer):
    """Adds ``play_stream`` and consumes PCM like the real player (path A)."""

    async def play_stream(
        self, chunks: AsyncIterator[bytes], on_first_audio: Callable[[], None] | None = None
    ) -> None:
        self._stop = asyncio.Event()
        async for chunk in chunks:
            if self._stop.is_set():
                return
            if not self.chunks and on_first_audio is not None:
                on_first_audio()
            self.chunks.append(chunk)
            self.first_audio.set()
        if self.hold:
            await self._stop.wait()


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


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
    )


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


def states(bus: EventBus) -> list[str]:
    return [e.data["state"] for e in bus.history(200) if e.type == "session_state"]


def latencies(bus: EventBus) -> list[dict[str, Any]]:
    return [e.data for e in bus.history(200) if e.type == "turn_latency"]


def make_loop(
    settings: Settings,
    bus: EventBus,
    *,
    brain: Any | None = None,
    tts: Any | None = None,
    player: Any | None = None,
    clock: Callable[[], float] | None = None,
    speaker: Speaker | None = None,
) -> VoiceLoop:
    return VoiceLoop(
        Deps(settings=settings, bus=bus),
        brain or StreamBrain(),  # type: ignore[arg-type]
        settings,
        bus,
        stt=FakeSTT(),  # type: ignore[arg-type]
        tts=tts or StreamTTS(),
        mic=FakeMic([]),
        player=player or StreamPlayer(),
        clock=clock or FakeClock(),
        speaker=speaker,
    )


async def until(condition: Callable[[], bool], timeout: float = 2.0) -> None:
    """Let the event loop run until ``condition`` holds."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition never became true")
        await asyncio.sleep(0.001)


async def feed_all(loop: VoiceLoop, frames: list[bytes]) -> None:
    for frame in frames:
        await loop.feed(frame)


async def finish_turn(loop: VoiceLoop) -> None:
    """Wait for the streamed turn and its speech, then reap with one quiet frame."""
    await until(lambda: loop._turn_task is None and not loop._handling)
    speaking = loop._speaking
    if speaking is not None:
        await asyncio.wait_for(asyncio.shield(speaking), timeout=2)
    await loop.feed(silence(1)[0])


# ------------------------------------------------------------ the streamed turn


async def test_states_walk_listening_thinking_speaking_listening(
    settings: Settings, bus: EventBus
) -> None:
    brain = StreamBrain()
    player = StreamPlayer()
    loop = make_loop(settings, bus, brain=brain, player=player)
    await loop.start()
    await feed_all(loop, ONE_UTTERANCE)
    await finish_turn(loop)

    assert states(bus) == ["listening", "thinking", "speaking", "listening"]
    assert brain.asked == ["hello there"]
    assert player.chunks  # the audio was really played
    await loop.stop()
    assert loop.state == "idle"


async def test_speaking_begins_at_the_first_sentence_before_the_reply_is_done(
    settings: Settings, bus: EventBus
) -> None:
    brain = StreamBrain("First, a short one.", "Then the rest of it.", hold=True)
    player = StreamPlayer()
    loop = make_loop(settings, bus, brain=brain, player=player)
    await loop.start()
    await feed_all(loop, ONE_UTTERANCE)
    await asyncio.wait_for(player.first_audio.wait(), timeout=2)

    assert loop.state == "speaking"
    assert brain.finished == 0  # still thinking about the second sentence
    assert loop._handling is True

    brain.release.set()
    await finish_turn(loop)
    assert brain.finished == 1
    assert loop.state == "listening"
    await loop.stop()


async def test_exactly_one_streamed_turn_latency(settings: Settings, bus: EventBus) -> None:
    loop = make_loop(settings, bus)
    await loop.start()
    await feed_all(loop, ONE_UTTERANCE)
    await finish_turn(loop)
    await loop.stop()

    events = latencies(bus)
    assert len(events) == 1
    assert events[0]["streamed"] is True
    assert events[0]["first_audio_ms"] is not None
    assert events[0]["response_ms"] is not None
    assert events[0]["tts_ttfa_ms"] is not None
    assert timing.current() is None  # the context variable was never leaked here


async def test_audio_that_arrives_after_the_brain_is_done_still_counts(
    settings: Settings, bus: EventBus
) -> None:
    """A one-sentence reply: the brain finishes before the voice has made a sound."""
    gate = asyncio.Event()
    brain = StreamBrain("Only this.")
    player = StreamPlayer()
    loop = make_loop(settings, bus, brain=brain, tts=StreamTTS(gate), player=player)
    await loop.start()
    await feed_all(loop, ONE_UTTERANCE)
    await until(lambda: brain.finished == 1 and not loop._handling)
    assert latencies(bus) == []  # not yet: the first audio is still coming

    gate.set()
    await finish_turn(loop)
    events = latencies(bus)
    assert len(events) == 1
    assert events[0]["first_audio_ms"] is not None
    await loop.stop()


async def test_a_reply_without_a_sentence_goes_back_to_listening(
    settings: Settings, bus: EventBus
) -> None:
    class Mute(StreamBrain):
        async def respond(
            self, user_text: str, on_sentence: Callable[[str], None] | None = None
        ) -> BrainReply:
            self.asked.append(user_text)
            return BrainReply(text="")

    loop = make_loop(settings, bus, brain=Mute())
    await loop.start()
    await feed_all(loop, ONE_UTTERANCE)
    await until(lambda: not loop._handling and loop.state == "listening")

    assert states(bus) == ["listening", "thinking", "listening"]
    await until(lambda: len(latencies(bus)) == 1)
    assert latencies(bus)[0]["first_audio_ms"] is None
    await loop.stop()
    assert len(latencies(bus)) == 1


async def test_a_failing_brain_releases_the_loop(settings: Settings, bus: EventBus) -> None:
    loop = make_loop(settings, bus, brain=StreamBrain(fail=True))
    await loop.start()
    await feed_all(loop, ONE_UTTERANCE)
    await until(lambda: not loop._handling and loop.state == "listening")

    await until(lambda: len(latencies(bus)) == 1)
    await loop.stop()
    assert len(latencies(bus)) == 1


async def test_no_tts_runs_sentence_by_sentence(
    settings: Settings, bus: EventBus, capsys: pytest.CaptureFixture[str]
) -> None:
    brain = StreamBrain("I am here.", "Come closer.")
    loop = make_loop(settings, bus, brain=brain, tts=NoTTS())
    await loop.start()
    await feed_all(loop, ONE_UTTERANCE)
    await finish_turn(loop)

    out = capsys.readouterr().out
    assert "gaia> I am here." in out and "gaia> Come closer." in out
    assert brain.callbacks[0] is not None
    assert states(bus) == ["listening", "thinking", "speaking", "listening"]
    assert len(latencies(bus)) == 1
    await loop.stop()


async def test_a_say_like_voice_plays_each_sentence_as_a_clip(
    settings: Settings, bus: EventBus
) -> None:
    tts, player = SayTTS(), ClipPlayer()
    loop = make_loop(settings, bus, tts=tts, player=player)
    await loop.start()
    await feed_all(loop, ONE_UTTERANCE)
    await finish_turn(loop)

    assert tts.synthesised == ["I am here.", "Come closer."]
    assert [fmt for _audio, fmt in player.played] == ["aiff", "aiff"]
    events = latencies(bus)
    assert len(events) == 1 and events[0]["first_audio_ms"] is not None
    await loop.stop()


async def test_the_old_path_passes_no_sentence_callback(settings: Settings, bus: EventBus) -> None:
    legacy = settings.model_copy(update={"voice_streaming": False})
    brain = StreamBrain()
    loop = make_loop(legacy, bus, brain=brain)
    await loop.start()
    await feed_all(loop, ONE_UTTERANCE)

    assert brain.callbacks == [None]
    assert loop._turn_task is None
    await loop.stop()


# -------------------------------------------------------------------- barge-in


async def test_barge_in_mid_stream_stops_the_voice_cancels_the_brain_and_answers_again(
    settings: Settings, bus: EventBus
) -> None:
    eager = settings.model_copy(update={"barge_in_grace_s": 0.0})
    clock = FakeClock()
    brain = StreamBrain("Let me think about that.", "And here it is.", hold=True)
    player = StreamPlayer(hold=True)
    loop = make_loop(eager, bus, brain=brain, player=player, clock=clock)
    await loop.start()
    await feed_all(loop, ONE_UTTERANCE)
    await asyncio.wait_for(player.first_audio.wait(), timeout=2)
    session = loop._session
    assert session is not None
    clock.advance(5.0)

    await feed_all(loop, tone(50))  # sustained: past the 1.2 s threshold

    assert player.stops >= 1
    assert brain.cancelled == 1
    assert loop.state == "listening"
    assert loop._handling is False
    assert loop._turn_task is None
    # The brain's cancel path booked what she had already said.
    assert session.turns == [(VISITOR, "hello there"), (GAIA, "Let me think about that.")]

    player.hold = False  # the answer to the interruption plays to its end
    await feed_all(loop, [*tone(30), *silence(15)])  # the visitor finishes a sentence
    await until(lambda: len(brain.asked) == 2)
    await finish_turn(loop)
    assert brain.finished == 1
    assert len(latencies(bus)) == 2
    await loop.stop()


async def test_with_barge_in_off_no_frame_reaches_the_segmenter_while_speaking(
    settings: Settings, bus: EventBus
) -> None:
    patient = settings.model_copy(update={"barge_in_enabled": False})
    clock = FakeClock()
    player = StreamPlayer(hold=True)
    brain = StreamBrain()
    loop = make_loop(patient, bus, brain=brain, player=player, clock=clock)
    await loop.start()
    await feed_all(loop, ONE_UTTERANCE)
    await asyncio.wait_for(player.first_audio.wait(), timeout=2)
    assert loop.state == "speaking"

    seen: list[bytes] = []
    segmenter = loop._segmenter
    assert segmenter is not None
    original = segmenter.feed

    def spy(frame: bytes) -> Any:
        seen.append(frame)
        return original(frame)

    segmenter.feed = spy  # type: ignore[method-assign]
    clock.advance(30.0)
    await feed_all(loop, [*tone(60), *silence(15)])

    assert seen == []
    assert brain.asked == ["hello there"]
    assert loop.state == "speaking"
    await asyncio.wait_for(loop.stop(), timeout=2)


async def test_stopping_mid_turn_never_hangs(settings: Settings, bus: EventBus) -> None:
    brain = StreamBrain(hold=True)
    player = StreamPlayer(hold=True)
    loop = make_loop(settings, bus, brain=brain, player=player)
    await loop.start()
    await feed_all(loop, ONE_UTTERANCE)
    await asyncio.wait_for(player.first_audio.wait(), timeout=2)

    await asyncio.wait_for(loop.stop(), timeout=2)
    assert brain.cancelled == 1
    assert loop._handling is False
    assert loop.state == "idle"
    assert loop._speaker is not None and not loop._speaker.busy
    await asyncio.sleep(0)
    assert len(latencies(bus)) == 1


# ----------------------------------------------------------------- reflections


async def reflecting(
    settings: Settings, bus: EventBus, clock: FakeClock
) -> tuple[VoiceLoop, Speaker, StreamPlayer, StreamBrain, asyncio.Task[None]]:
    """A listening loop whose speaker is in the middle of a reflection."""
    player = StreamPlayer(hold=True)
    speaker = Speaker(StreamTTS(), player, clock=clock)
    brain = StreamBrain()
    loop = make_loop(settings, bus, brain=brain, player=player, clock=clock, speaker=speaker)
    await loop.start()
    task = await speaker.interject("The river remembers.", owner="reflection")
    assert task is not None
    await asyncio.wait_for(player.first_audio.wait(), timeout=2)
    return loop, speaker, player, brain, task


async def test_a_reflection_with_barge_in_off_is_not_heard_at_all(
    settings: Settings, bus: EventBus
) -> None:
    patient = settings.model_copy(update={"barge_in_enabled": False})
    clock = FakeClock()
    loop, speaker, player, brain, task = await reflecting(patient, bus, clock)
    segmenter = loop._segmenter
    assert segmenter is not None

    seen: list[bytes] = []
    original_feed = segmenter.feed

    def spy(frame: bytes) -> Any:
        seen.append(frame)
        return original_feed(frame)

    segmenter.feed = spy  # type: ignore[method-assign]
    await feed_all(loop, [*tone(30), *silence(15)])
    assert seen == []
    assert brain.asked == []

    # The reflection ends: the next frame resets the ears and arms the delay.
    resets: list[bool] = []
    original_reset = segmenter.reset

    def reset_spy() -> None:
        resets.append(True)
        original_reset()

    segmenter.reset = reset_spy  # type: ignore[method-assign]
    await player.stop()
    await asyncio.wait_for(asyncio.shield(task), timeout=2)
    await loop.feed(silence(1)[0])
    assert resets == [True]
    assert loop._reopen_at == pytest.approx(clock.now + patient.mic_reopen_delay_s)

    # Her tail, within the reopen delay, is not a turn.
    await feed_all(loop, [*tone(20), *silence(15)])
    assert brain.asked == []
    assert states(bus) == ["listening"]  # session_state never moved
    await loop.stop()


async def test_a_reflection_is_never_answered_as_a_turn(settings: Settings, bus: EventBus) -> None:
    """With barge-in on, a segment that finishes during a reflection is dropped."""
    clock = FakeClock()
    loop, speaker, _player, brain, _task = await reflecting(settings, bus, clock)
    # Within the grace window: heard, but never a turn and never an interruption.
    await feed_all(loop, [*tone(20), *silence(15)])

    assert brain.asked == []
    assert speaker.busy
    assert states(bus) == ["listening"]
    await loop.stop()


async def test_talking_over_a_reflection_stops_it(settings: Settings, bus: EventBus) -> None:
    clock = FakeClock()
    loop, speaker, player, brain, task = await reflecting(settings, bus, clock)
    clock.advance(5.0)

    await feed_all(loop, tone(50))

    assert task.done()
    assert not speaker.busy
    assert player.stops >= 1
    assert brain.asked == []
    assert states(bus) == ["listening"]

    await loop.feed(silence(1)[0])  # reflection over: reset and the reopen delay
    assert loop._reopen_at is not None and loop._reopen_at > clock.now
    await loop.stop()


async def test_interject_declines_while_she_is_engaged(settings: Settings, bus: EventBus) -> None:
    brain = StreamBrain(hold=True)
    player = StreamPlayer(hold=True)
    clock = FakeClock()
    speaker = Speaker(StreamTTS(), player, clock=clock)
    loop = make_loop(settings, bus, brain=brain, player=player, clock=clock, speaker=speaker)
    await loop.start()
    assert loop.engaged is False

    await feed_all(loop, [*silence(5), *tone(5)])  # somebody has started talking
    assert loop.engaged is True
    assert await speaker.interject("A thought.") is None

    await feed_all(loop, [*tone(15), *silence(15)])  # their turn is being answered
    await asyncio.wait_for(player.first_audio.wait(), timeout=2)
    assert await speaker.interject("A thought.") is None
    assert speaker.owner == "conversation"
    await loop.stop()


async def test_the_guard_is_removed_when_the_loop_stops(settings: Settings, bus: EventBus) -> None:
    speaker = Speaker(StreamTTS(), StreamPlayer())
    loop = make_loop(settings, bus, speaker=speaker)
    await loop.start()
    assert speaker.guard is not None
    await loop.stop()
    assert speaker.guard is None


async def test_a_shared_speaker_is_not_closed_by_the_loop(
    settings: Settings, bus: EventBus
) -> None:
    tts = StreamTTS()
    speaker = Speaker(tts, StreamPlayer())
    loop = make_loop(settings, bus, tts=tts, speaker=speaker)
    await loop.start()
    await loop.stop()
    assert tts.closed is False


# --------------------------------------------------------------------- runtime


class FakeHeartbeat:
    def __init__(self) -> None:
        self.ctx = SimpleNamespace(speaker=None)

    async def start(self) -> None: ...

    async def stop(self) -> None: ...


class FakeDevices:
    async def start(self) -> None: ...

    async def stop(self) -> None: ...


class FakeOrchestrator:
    async def apply(self, *_args: Any, **_kwargs: Any) -> None: ...


def runtime_for(settings: Settings) -> Runtime:
    return Runtime(
        settings=settings,
        registry=None,  # type: ignore[arg-type]
        devices=FakeDevices(),  # type: ignore[arg-type]
        bus=EventBus(),
        orchestrator=FakeOrchestrator(),  # type: ignore[arg-type]
        store=None,
        search=None,
        vitals=None,
        heartbeat=FakeHeartbeat(),
    )


async def test_under_pytest_reflections_never_build_a_voice(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[bool] = []
    monkeypatch.setattr(Runtime, "ensure_speaker", lambda self: built.append(True))
    loud = settings.model_copy(update={"reflection_voice": True, "heartbeat_enabled": True})
    runtime = runtime_for(loud)
    await runtime.start()
    await runtime.stop()
    assert built == []
    assert runtime.heartbeat.ctx.speaker is None


async def test_reflection_voice_hands_the_speaker_to_the_heartbeat(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    speaker = Speaker(StreamTTS(), StreamPlayer())
    monkeypatch.setattr("gaia.runtime.under_pytest", lambda: False)
    monkeypatch.setattr(Runtime, "ensure_speaker", lambda self: speaker)
    loud = settings.model_copy(
        update={"reflection_voice": True, "heartbeat_enabled": True, "voice_enabled": False}
    )
    runtime = runtime_for(loud)
    await runtime._start_heartbeat()
    runtime._start_reflection_voice()
    assert runtime.heartbeat.ctx.speaker is speaker


async def test_reflection_voice_stays_off_by_default(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[bool] = []
    monkeypatch.setattr("gaia.runtime.under_pytest", lambda: False)
    monkeypatch.setattr(Runtime, "ensure_speaker", lambda self: built.append(True))
    runtime = runtime_for(settings.model_copy(update={"heartbeat_enabled": True}))
    runtime._start_reflection_voice()
    assert built == []


async def test_start_voice_shares_the_speaker_with_loop_and_heartbeat(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    speaker = Speaker(StreamTTS(), StreamPlayer())
    handed: list[Any] = []

    class Loop:
        def set_barge_in(self, enabled: bool) -> bool:
            return enabled

        async def start(self) -> None: ...

        async def stop(self) -> None: ...

        def status(self) -> dict[str, Any]:
            return {"running": True}

    def fake_build(_deps: Any, _settings: Any, _bus: Any = None, speaker: Any = None) -> Loop:
        handed.append(speaker)
        return Loop()

    monkeypatch.setattr(Runtime, "ensure_speaker", lambda self: speaker)
    monkeypatch.setattr("gaia.conversation.voice.build_voice_loop", fake_build)
    runtime = runtime_for(settings)
    assert await runtime.start_voice() == {"running": True}
    assert handed == [speaker]
    assert runtime.heartbeat.ctx.speaker is speaker


async def test_ensure_speaker_builds_once_and_stop_closes_it(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    tts = StreamTTS()
    calls: list[bool] = []

    def fake_build_tts(_settings: Any) -> StreamTTS:
        calls.append(True)
        return tts

    monkeypatch.setattr("gaia.conversation.tts.build_tts", fake_build_tts)
    monkeypatch.setattr("gaia.conversation.audio.resolve_device", lambda *_a: None)
    runtime = runtime_for(settings)
    first = runtime.ensure_speaker()
    assert first is not None and runtime.ensure_speaker() is first
    assert calls == [True]
    await runtime.stop()
    assert tts.closed is True


async def test_a_broken_voice_is_a_warning_not_a_crash(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(_settings: Any) -> Any:
        raise RuntimeError("no key")

    monkeypatch.setattr("gaia.conversation.tts.build_tts", broken)
    runtime = runtime_for(settings)
    assert runtime.ensure_speaker() is None
    assert "no key" in caplog.text


# ------------------------------------------------------------- speaker.stop()


async def test_stop_without_a_live_speech_leaves_the_player_alone() -> None:
    """Only a speech of ours is stopped; an idle speaker never touches the player."""
    player = ClipPlayer(hold=True)
    speaker = Speaker(SayTTS(), player)
    await speaker.stop()
    assert player.stops == 0

    task = await speaker.speak("One.")
    assert task is not None
    await asyncio.wait_for(player.first_audio.wait(), timeout=2)
    await speaker.stop()
    assert player.stops == 1 and task.done()

    await speaker.stop()  # finished: nothing to stop any more
    assert player.stops == 1


# ------------------------------------------------- a voice that gives out (B1)


class DeadOutput(StreamPlayer):
    """An output device that is gone: ``play_stream`` fails at once."""

    async def play_stream(
        self, chunks: AsyncIterator[bytes], on_first_audio: Callable[[], None] | None = None
    ) -> None:
        raise OSError("output device unavailable")


class BrokenMidway(StreamPlayer):
    """Plays the first chunk, then the device dies."""

    async def play_stream(
        self, chunks: AsyncIterator[bytes], on_first_audio: Callable[[], None] | None = None
    ) -> None:
        async for chunk in chunks:
            if on_first_audio is not None:
                on_first_audio()
            self.chunks.append(chunk)
            self.first_audio.set()
            raise OSError("output device lost")


class SlowBrain(StreamBrain):
    """Thinks a moment before the first sentence, so a dead voice has died by then."""

    async def respond(
        self, user_text: str, on_sentence: Callable[[str], None] | None = None
    ) -> BrainReply:
        await asyncio.sleep(0.02)
        return await super().respond(user_text, on_sentence)


async def test_a_voice_that_dies_before_the_first_sentence_never_leaves_her_deaf(
    settings: Settings, bus: EventBus
) -> None:
    clock = FakeClock()
    brain = SlowBrain("I am here.", "Come closer.")
    loop = make_loop(settings, bus, brain=brain, player=DeadOutput(), clock=clock)
    await loop.start()
    await feed_all(loop, ONE_UTTERANCE)
    await until(lambda: loop._turn_task is None and not loop._handling)
    await loop.feed(silence(1)[0])

    assert loop.state == "listening"
    assert "speaking" not in states(bus)
    session = loop._session
    assert session is not None and session.turns[-1] == (GAIA, "I am here. Come closer.")
    assert len(latencies(bus)) == 1

    clock.advance(5.0)
    await feed_all(loop, ONE_UTTERANCE)  # the next visitor sentence is answered
    await until(lambda: len(brain.asked) == 2 and not loop._handling)
    await loop.feed(silence(1)[0])
    assert loop.state == "listening"
    assert len(latencies(bus)) == 2

    clock.advance(settings.voice_session_timeout_s + 1)
    await loop.sweep()  # the conversation ends, and reflections may speak again
    assert loop.engaged is False
    await loop.stop()


async def test_a_voice_that_dies_between_sentences_returns_to_listening(
    settings: Settings, bus: EventBus
) -> None:
    clock = FakeClock()
    brain = StreamBrain("First, a short one.", "Then the rest of it.", hold=True)
    player = BrokenMidway()
    loop = make_loop(settings, bus, brain=brain, player=player, clock=clock)
    await loop.start()
    await feed_all(loop, ONE_UTTERANCE)
    await asyncio.wait_for(player.first_audio.wait(), timeout=2)
    speaking = loop._speaking
    assert speaking is not None
    await asyncio.wait_for(asyncio.shield(speaking), timeout=2)  # the voice is gone
    assert loop.state == "speaking"

    brain.release.set()  # no frame reaps in between: the turn's end must settle it
    await until(lambda: loop._turn_task is None and not loop._handling)

    assert loop.state == "listening"
    assert loop._reopen_at is not None
    assert len(latencies(bus)) == 1
    clock.advance(5.0)
    await feed_all(loop, ONE_UTTERANCE)
    await until(lambda: len(brain.asked) == 2)
    await loop.stop()


async def test_a_segment_dropped_during_a_reflection_is_announced(
    settings: Settings, bus: EventBus
) -> None:
    """Her own voice during a reflection never becomes a turn — and says so, without text."""
    clock = FakeClock()
    loop, _speaker, _player, brain, _task = await reflecting(settings, bus, clock)
    await feed_all(loop, [*tone(20), *silence(15)])

    dropped = [dict(e.data) for e in bus.history(200) if e.type == "segment_dropped"]
    assert [e["reason"] for e in dropped] == ["busy"]
    assert set(dropped[0]) <= {"reason", "duration_s", "ts"}
    assert brain.asked == []
    await loop.stop()
