"""The whole loop, driven by a microphone that is really just a list of frames.

Nothing here touches hardware or the network: the mic, the player, the
transcriber and the brain are all stand-ins, so what is actually under test is
the state machine — which states are announced, in which order, when the
conversation opens and closes, and what happens when somebody talks over her.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gaia.config import Settings
from gaia.conversation import timing
from gaia.conversation.audio import FRAME_BYTES, FRAME_SAMPLES, SAMPLE_RATE
from gaia.conversation.brain import BrainReply
from gaia.conversation.stt import Transcript
from gaia.conversation.tts import NoTTS
from gaia.conversation.voice import VOICE_SOURCE, VoiceLoop, build_voice_loop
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


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


def states(bus: EventBus) -> list[str]:
    """Every state Gaia announced, in order."""
    return [e.data["state"] for e in bus.history(200) if e.type == "session_state"]


def loop_for(
    settings: Settings,
    bus: EventBus,
    frames: list[bytes],
    clock: Callable[[], float] = time.monotonic,
    **parts: Any,
) -> tuple[VoiceLoop, FakeMic]:
    mic = FakeMic(frames)
    deps = Deps(settings=settings, bus=bus)
    loop = VoiceLoop(
        deps,
        parts.pop("brain", None) or FakeBrain(),  # type: ignore[arg-type]
        settings,
        bus,
        stt=parts.pop("stt", None) or FakeSTT(),  # type: ignore[arg-type]
        tts=parts.pop("tts", None) or NoTTS(),
        mic=mic,
        player=parts.pop("player", None) or FakePlayer(),
        clock=clock,
    )
    return loop, mic


async def run_through(loop: VoiceLoop, mic: FakeMic) -> None:
    """Start the loop, let it eat every frame, then stop it."""
    await loop.start()
    await asyncio.wait_for(mic.drained.wait(), timeout=5)
    await loop.stop()


# ----------------------------------------------------------- the state machine


async def test_one_utterance_walks_through_every_state(
    settings: Settings, bus: EventBus, capsys: pytest.CaptureFixture[str]
) -> None:
    brain = FakeBrain("I am here.")
    loop, mic = loop_for(settings, bus, ONE_UTTERANCE, brain=brain)
    await run_through(loop, mic)

    assert states(bus) == ["listening", "thinking", "speaking", "listening", "idle"]
    assert brain.asked == ["hello there"]
    assert "gaia> I am here." in capsys.readouterr().out


async def test_the_loop_starts_and_stops_the_microphone(settings: Settings, bus: EventBus) -> None:
    loop, mic = loop_for(settings, bus, silence(5))
    await run_through(loop, mic)

    assert mic.started and mic.stopped
    assert loop.running is False
    assert loop.state == "idle"


async def test_silence_alone_never_leaves_listening(settings: Settings, bus: EventBus) -> None:
    loop, mic = loop_for(settings, bus, silence(60))
    await run_through(loop, mic)

    assert states(bus) == ["listening", "idle"]


async def test_an_unintelligible_utterance_goes_straight_back_to_listening(
    settings: Settings, bus: EventBus
) -> None:
    brain = FakeBrain()
    loop, mic = loop_for(settings, bus, ONE_UTTERANCE, stt=FakeSTT(""), brain=brain)
    await run_through(loop, mic)

    assert states(bus) == ["listening", "thinking", "listening", "idle"]
    assert brain.asked == []


async def test_two_utterances_are_two_turns(settings: Settings, bus: EventBus) -> None:
    brain = FakeBrain()
    frames = [*ONE_UTTERANCE, *tone(20), *silence(15)]
    loop, mic = loop_for(settings, bus, frames, brain=brain)
    await run_through(loop, mic)

    assert brain.asked == ["hello there", "hello there"]


async def test_the_status_says_what_she_is_using(settings: Settings, bus: EventBus) -> None:
    loop, _mic = loop_for(settings, bus, silence(1))
    assert loop.status() == {
        "running": False,
        "state": "idle",
        "stt": "whisper",
        "tts": "none",
        "barge_in": True,
        "source": "gaia-voice",
    }


async def test_starting_twice_is_harmless(settings: Settings, bus: EventBus) -> None:
    loop, mic = loop_for(settings, bus, silence(5))
    await loop.start()
    await loop.start()
    await asyncio.wait_for(mic.drained.wait(), timeout=5)
    await loop.stop()
    assert states(bus) == ["listening", "idle"]


async def test_stopping_without_starting_is_harmless(settings: Settings, bus: EventBus) -> None:
    loop, _mic = loop_for(settings, bus, silence(1))
    await loop.stop()
    assert loop.state == "idle"


# ------------------------------------------------------------------ the gate


async def test_a_single_word_is_dropped_as_noise(settings: Settings, bus: EventBus) -> None:
    brain = FakeBrain()
    loop, mic = loop_for(settings, bus, ONE_UTTERANCE, stt=FakeSTT("hm"), brain=brain)
    await run_through(loop, mic)

    assert states(bus) == ["listening", "thinking", "listening", "idle"]
    assert brain.asked == []


async def test_a_doubtful_transcript_is_dropped_as_noise(settings: Settings, bus: EventBus) -> None:
    brain = FakeBrain()
    doubtful = FakeSTT("thanks for watching everyone", confidence=0.21)
    loop, mic = loop_for(settings, bus, ONE_UTTERANCE, stt=doubtful, brain=brain)
    await run_through(loop, mic)

    assert brain.asked == []


async def test_a_confident_transcript_is_heard(settings: Settings, bus: EventBus) -> None:
    brain = FakeBrain()
    sure = FakeSTT("come closer", confidence=0.91)
    loop, mic = loop_for(settings, bus, ONE_UTTERANCE, stt=sure, brain=brain)
    await run_through(loop, mic)

    assert brain.asked == ["come closer"]


async def test_a_provider_with_no_opinion_is_believed(settings: Settings, bus: EventBus) -> None:
    """``None`` means the transcriber had no score to offer, not that it doubts."""
    brain = FakeBrain()
    loop, mic = loop_for(settings, bus, ONE_UTTERANCE, stt=FakeSTT("come closer"), brain=brain)
    await run_through(loop, mic)

    assert brain.asked == ["come closer"]


async def test_a_dropped_segment_never_reaches_the_heartbeat(
    settings: Settings, bus: EventBus
) -> None:
    """Music must not make her attentive: nothing downstream hears about it."""
    heard: list[str] = []

    class Engine:
        def notify(self, event_type: str, **_data: Any) -> None:
            heard.append(event_type)

    mic = FakeMic(ONE_UTTERANCE)
    deps = Deps(settings=settings, bus=bus, heartbeat=Engine())
    loop = VoiceLoop(
        deps,
        FakeBrain(),  # type: ignore[arg-type]
        settings,
        bus,
        stt=FakeSTT("hm"),  # type: ignore[arg-type]
        tts=NoTTS(),
        mic=mic,
        player=FakePlayer(),
    )
    await run_through(loop, mic)

    assert heard == []
    assert not [event for event in bus.history(200) if event.type == "user_utterance"]


async def test_the_gate_says_why_it_dropped_a_segment(
    settings: Settings, bus: EventBus, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="gaia.conversation.voice")
    loop, mic = loop_for(settings, bus, ONE_UTTERANCE, stt=FakeSTT("hm", confidence=0.9))
    await run_through(loop, mic)

    assert "dropped: 1 word" in caplog.text


async def test_the_gate_says_when_it_doubted_a_segment(
    settings: Settings, bus: EventBus, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="gaia.conversation.voice")
    loop, mic = loop_for(settings, bus, ONE_UTTERANCE, stt=FakeSTT("one two", confidence=0.21))
    await run_through(loop, mic)

    assert "dropped: confidence 0.21" in caplog.text


# ------------------------------------------------------------------- barge-in


async def speaking_loop(
    settings: Settings, bus: EventBus, clock: FakeClock, **parts: Any
) -> tuple[VoiceLoop, FakePlayer]:
    """Walk her by hand as far as ``speaking``, with a reply playing."""
    player = FakePlayer()
    loop, _mic = loop_for(settings, bus, [], clock, tts=LoudTTS(), player=player, **parts)
    await loop.start()
    for frame in ONE_UTTERANCE:
        await loop.feed(frame)
    assert loop.state == "speaking"
    return loop, player


async def test_talking_over_her_stops_the_playback(settings: Settings, bus: EventBus) -> None:
    eager = settings.model_copy(update={"barge_in_grace_s": 0.0})
    player = FakePlayer()
    # A real interruption is sustained speech: it trips the barge-in threshold
    # and then keeps going, so what remains after the segmenter is reset is
    # still long enough to be answered as the visitor's turn.
    frames = [*ONE_UTTERANCE, *tone(70), *silence(15)]
    loop, mic = loop_for(eager, bus, frames, tts=LoudTTS(), player=player)
    await run_through(loop, mic)

    assert player.playing.is_set()
    assert player.stopped is True
    assert states(bus).count("speaking") == 2


async def test_one_voiced_frame_is_her_own_echo_not_an_interruption(
    settings: Settings, bus: EventBus
) -> None:
    """A blip of her own voice coming back through the microphone is not a visitor."""
    clock = FakeClock()
    loop, player = await speaking_loop(settings, bus, clock)
    clock.advance(5.0)
    await loop.feed(tone(1)[0])

    assert player.stopped is False
    assert loop.state == "speaking"
    await loop.stop()


async def test_sustained_speech_over_her_stops_the_playback(
    settings: Settings, bus: EventBus, caplog: pytest.LogCaptureFixture
) -> None:
    """Somebody who keeps talking past the threshold really does cut her off."""
    caplog.set_level("INFO", logger="gaia.conversation.voice")
    clock = FakeClock()
    loop, player = await speaking_loop(settings, bus, clock)
    clock.advance(5.0)
    for frame in tone(50):  # 1.5s, past the 1.2s threshold
        await loop.feed(frame)

    assert player.stopped is True
    assert loop.state == "listening"
    assert "barge-in after" in caplog.text
    await loop.stop()


async def test_her_opening_words_are_protected_by_the_grace_window(
    settings: Settings, bus: EventBus
) -> None:
    """Within the grace window even sustained voice is taken for her own."""
    clock = FakeClock()
    loop, player = await speaking_loop(settings, bus, clock)
    clock.advance(settings.barge_in_grace_s / 2)
    for frame in tone(80):  # 2.4s of voice, and still no interruption
        await loop.feed(frame)

    assert player.stopped is False
    assert loop.state == "speaking"
    await loop.stop()


async def test_a_gap_in_the_voice_starts_the_run_again(settings: Settings, bus: EventBus) -> None:
    """Blips with silence between them never add up to an interruption."""
    clock = FakeClock()
    loop, player = await speaking_loop(settings, bus, clock)
    clock.advance(5.0)
    for _ in range(10):
        for frame in tone(20):  # 0.6s, then a gap that resets the run
            await loop.feed(frame)
        await loop.feed(silence(1)[0])

    assert player.stopped is False
    assert loop.state == "speaking"
    await loop.stop()


async def test_barge_in_can_be_turned_off_entirely(settings: Settings, bus: EventBus) -> None:
    """An echoey dome sets ``GAIA_BARGE_IN_ENABLED=false`` and she finishes her sentence."""
    patient = settings.model_copy(update={"barge_in_enabled": False})
    clock = FakeClock()
    loop, player = await speaking_loop(patient, bus, clock)
    clock.advance(30.0)
    for frame in tone(100):
        await loop.feed(frame)

    assert player.stopped is False
    assert loop.state == "speaking"
    await loop.stop()


async def test_barge_in_can_be_switched_off_while_she_is_speaking(
    settings: Settings, bus: EventBus
) -> None:
    """The dashboard toggle takes effect on the next frame, without a restart."""
    clock = FakeClock()
    loop, player = await speaking_loop(settings, bus, clock)
    assert loop.status()["barge_in"] is True
    loop.set_barge_in(False)
    clock.advance(5.0)
    for frame in tone(100):
        await loop.feed(frame)

    assert loop.status()["barge_in"] is False
    assert player.stopped is False
    assert loop.state == "speaking"
    await loop.stop()


async def test_she_keeps_speaking_while_the_room_is_quiet(
    settings: Settings, bus: EventBus
) -> None:
    player = FakePlayer()
    loop, mic = loop_for(
        settings, bus, [*ONE_UTTERANCE, *silence(30)], tts=LoudTTS(), player=player
    )
    await loop.start()
    await asyncio.wait_for(mic.drained.wait(), timeout=5)

    assert loop.state == "speaking"
    assert player.stopped is False
    await loop.stop()


# ------------------------------------------------------- conversation lifecycle


async def test_the_conversation_is_written_down_when_it_ends(
    settings: Settings, bus: EventBus
) -> None:
    loop, mic = loop_for(settings, bus, ONE_UTTERANCE, brain=FakeBrain("I am here."))
    await run_through(loop, mic)

    written = sorted((settings.knowledge_dir / "conversations").glob("*-voice.md"))
    assert len(written) == 1
    text = written[0].read_text(encoding="utf-8")
    assert f"source: {VOICE_SOURCE}" in text
    assert "**Visitor:** hello there" in text
    assert "**Gaia:** I am here." in text


async def test_nobody_speaking_leaves_no_transcript(settings: Settings, bus: EventBus) -> None:
    loop, mic = loop_for(settings, bus, silence(40))
    await run_through(loop, mic)

    assert not (settings.knowledge_dir / "conversations").exists()


async def test_a_long_silence_closes_the_conversation(settings: Settings, bus: EventBus) -> None:
    """After the timeout the transcript is written, without stopping the loop."""
    quiet = settings.model_copy(update={"voice_session_timeout_s": 0.2})
    loop, mic = loop_for(quiet, bus, ONE_UTTERANCE)
    await loop.start()
    await asyncio.wait_for(mic.drained.wait(), timeout=5)

    assert (await _wait_for_transcript(quiet)) is not None
    assert loop.running is True
    await loop.stop()


async def test_the_next_visitor_starts_a_conversation_of_their_own(
    settings: Settings, bus: EventBus
) -> None:
    """The brain outlives the session, so its short-term thread must not."""
    brain = FakeBrain()
    brain.history = [{"role": "user", "content": "something private"}]  # type: ignore[attr-defined]
    loop, mic = loop_for(settings, bus, ONE_UTTERANCE, brain=brain)
    await run_through(loop, mic)

    assert brain.history == []  # type: ignore[attr-defined]


class ForgetfulBrain(FakeBrain):
    """A brain that knows how to end a conversation by itself."""

    def __init__(self) -> None:
        super().__init__()
        self.ended = False

    async def end_conversation(self) -> None:
        self.ended = True


async def test_the_brain_ends_the_conversation_itself_when_it_can(
    settings: Settings, bus: EventBus
) -> None:
    """What was read and is still being read goes with the visitor, too."""
    brain = ForgetfulBrain()
    loop, mic = loop_for(settings, bus, ONE_UTTERANCE, brain=brain)
    await run_through(loop, mic)

    assert brain.ended is True


async def test_the_conversation_is_announced_on_the_bus(settings: Settings, bus: EventBus) -> None:
    loop, mic = loop_for(settings, bus, ONE_UTTERANCE)
    await run_through(loop, mic)

    assert any(event.type == "conversation_logged" for event in bus.history(200))


async def _wait_for_transcript(settings: Settings, timeout: float = 5.0) -> Path | None:
    """Poll until the session watchdog has written the conversation out."""
    folder = settings.knowledge_dir / "conversations"
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        found = sorted(folder.glob("*-voice.md")) if folder.exists() else []
        if found:
            return found[0]
        await asyncio.sleep(0.05)
    return None


# --------------------------------------------------------------------- wiring


def test_build_voice_loop_gives_her_a_brain_of_her_own(settings: Settings) -> None:
    bus = EventBus()
    loop = build_voice_loop(Deps(settings=settings, bus=bus), settings, bus)
    assert loop.brain is not None
    assert loop.state == "idle"
    assert loop.running is False


# ------------------------------------------------ one voice at a time (bug fix)


async def test_a_completed_utterance_while_speaking_starts_no_second_turn(
    settings: Settings, bus: EventBus
) -> None:
    """Her own voice looping back mid-reply must not open a second turn.

    While she is speaking, a segment that completes is echo or the room, not a
    visitor waiting for an answer: no second brain turn, no second playback.
    """
    brain = FakeBrain()
    clock = FakeClock()
    loop, _player = await speaking_loop(settings, bus, clock, brain=brain)
    first_task = loop._speaking
    assert brain.asked == ["hello there"]

    # Within the grace window, so this never becomes a barge-in.
    for frame in [*tone(20), *silence(15)]:
        await loop.feed(frame)

    assert brain.asked == ["hello there"]  # no second turn ran
    assert loop._speaking is first_task  # the first playback was never replaced
    assert loop.state == "speaking"
    await loop.stop()


async def test_with_barge_off_the_mic_stops_reaching_the_segmenter(
    settings: Settings, bus: EventBus
) -> None:
    """When she cannot be interrupted, she does not even listen while speaking."""
    patient = settings.model_copy(update={"barge_in_enabled": False})
    brain = FakeBrain()
    clock = FakeClock()
    loop, player = await speaking_loop(patient, bus, clock, brain=brain)

    seen: list[bytes] = []
    segmenter = loop._segmenter
    assert segmenter is not None
    original = segmenter.feed

    def spy(frame: bytes) -> Any:
        seen.append(frame)
        return original(frame)

    segmenter.feed = spy  # type: ignore[method-assign]

    for frame in [*tone(30), *silence(15)]:
        await loop.feed(frame)

    assert seen == []  # no frame reached the segmenter while she spoke
    assert brain.asked == ["hello there"]  # so no self-turn
    assert player.stopped is False
    assert loop.state == "speaking"
    await loop.stop()


async def test_a_barge_in_resets_the_segmenter(settings: Settings, bus: EventBus) -> None:
    """A real interruption throws away her half-captured tail before answering."""
    eager = settings.model_copy(update={"barge_in_grace_s": 0.0})
    clock = FakeClock()
    loop, _player = await speaking_loop(eager, bus, clock)
    clock.advance(5.0)

    resets: list[bool] = []
    segmenter = loop._segmenter
    assert segmenter is not None
    original = segmenter.reset

    def spy() -> None:
        resets.append(True)
        original()

    segmenter.reset = spy  # type: ignore[method-assign]

    for frame in tone(50):
        await loop.feed(frame)

    assert loop.state == "listening"
    assert resets  # the segmenter was cleared on the interruption
    await loop.stop()


async def test_a_real_interruption_is_still_answered(settings: Settings, bus: EventBus) -> None:
    """The visitor who talks over her and finishes a sentence gets a reply."""
    eager = settings.model_copy(update={"barge_in_grace_s": 0.0})
    brain = FakeBrain()
    clock = FakeClock()
    loop, player = await speaking_loop(eager, bus, clock, brain=brain)
    assert brain.asked == ["hello there"]
    clock.advance(5.0)

    # Sustained speech trips the barge-in and keeps going into a whole sentence.
    for frame in [*tone(50), *tone(30), *silence(15)]:
        await loop.feed(frame)

    assert player.stopped is True
    assert brain.asked == ["hello there", "hello there"]  # the interruption answered
    await loop.stop()


async def test_the_reply_tail_within_the_reopen_delay_is_ignored(
    settings: Settings, bus: EventBus
) -> None:
    """The acoustic tail of a finished reply must not become her next turn."""
    brain = FakeBrain()
    clock = FakeClock()
    loop, player = await speaking_loop(settings, bus, clock, brain=brain)
    assert brain.asked == ["hello there"]

    # The reply finishes playing; the next frame reaps it and arms the cooldown.
    player.done.set()
    await loop._speaking  # let the playback task complete
    await loop.feed(silence(1)[0])
    assert loop.state == "listening"

    # Her tail forms an utterance within the reopen delay and is thrown away.
    clock.advance(settings.mic_reopen_delay_s / 2)
    for frame in [*tone(20), *silence(15)]:
        await loop.feed(frame)

    assert brain.asked == ["hello there"]  # no self-turn from the tail
    await loop.stop()


async def test_speak_never_overwrites_a_live_playback(settings: Settings, bus: EventBus) -> None:
    """Calling _speak twice cancels the first task before starting the second."""
    player = FakePlayer()
    loop, _mic = loop_for(settings, bus, [], tts=LoudTTS(), player=player)
    await loop.start()

    await loop._speak("one")
    first = loop._speaking
    assert first is not None and not first.done()

    await loop._speak("two")
    second = loop._speaking
    assert second is not None and second is not first
    assert first.cancelled() or first.done()  # the first playback was stopped

    await loop.stop()


# ------------------------------------------------------- dropped segments


def dropped(bus: EventBus) -> list[dict[str, Any]]:
    """Every ``segment_dropped`` payload, in order."""
    return [dict(e.data) for e in bus.history(200) if e.type == "segment_dropped"]


@pytest.mark.parametrize(
    ("stt", "reason", "extra"),
    [
        (FakeSTT(""), "empty", {}),
        (FakeSTT("hm", confidence=0.9), "too_short", {"words": 1, "confidence": 0.9}),
        (
            FakeSTT("thanks for watching", confidence=0.21),
            "low_confidence",
            {"words": 3, "confidence": 0.21},
        ),
    ],
)
async def test_a_rejected_transcript_is_announced_without_its_text(
    settings: Settings, bus: EventBus, stt: FakeSTT, reason: str, extra: dict[str, Any]
) -> None:
    loop, mic = loop_for(settings, bus, ONE_UTTERANCE, stt=stt)
    await run_through(loop, mic)

    [event] = dropped(bus)
    assert event["reason"] == reason
    assert event["duration_s"] > 0
    for key, value in extra.items():
        assert event[key] == value
    assert set(event) <= {"reason", "duration_s", "words", "confidence", "ts"}
    if stt.text:
        assert stt.text not in str(event)


async def test_a_heard_utterance_is_never_announced_as_dropped(
    settings: Settings, bus: EventBus
) -> None:
    loop, mic = loop_for(settings, bus, ONE_UTTERANCE)
    await run_through(loop, mic)
    assert dropped(bus) == []


async def test_a_segment_while_she_speaks_is_announced_as_busy(
    settings: Settings, bus: EventBus
) -> None:
    clock = FakeClock()
    loop, _player = await speaking_loop(settings, bus, clock)
    for frame in [*tone(20), *silence(15)]:  # within the grace window: no barge-in
        await loop.feed(frame)

    events = dropped(bus)
    assert [e["reason"] for e in events] == ["busy"]
    assert events[0]["duration_s"] > 0
    await loop.stop()


async def test_the_reply_tail_is_announced_as_dropped_in_the_reopen_delay(
    settings: Settings, bus: EventBus
) -> None:
    clock = FakeClock()
    loop, player = await speaking_loop(settings, bus, clock)
    player.done.set()
    await loop._speaking
    await loop.feed(silence(1)[0])
    clock.advance(settings.mic_reopen_delay_s / 2)
    for frame in [*tone(20), *silence(15)]:
        await loop.feed(frame)

    assert [e["reason"] for e in dropped(bus)] == ["reopen_delay"]
    await loop.stop()


# --------------------------------------------------- the _handling race


async def test_a_new_turn_during_the_old_turns_callback_keeps_handling(
    settings: Settings, bus: EventBus
) -> None:
    """Regression: the old turn's done-callback must not release the next turn."""
    loop, _mic = loop_for(settings, bus, [])
    await loop.start()

    async def turn(text: str, on_sentence: Any = None) -> None:
        return None

    session = SimpleNamespace(turn=turn)
    old = asyncio.create_task(loop._run_turn(session, "hi", timing.TurnTimer()))  # type: ignore[arg-type]
    newer = asyncio.create_task(asyncio.Event().wait())

    def next_turn_starts(_task: asyncio.Task[None]) -> None:
        # Between the old turn's ``finally`` and its ``_turn_ended`` callback,
        # the next utterance opens a turn of its own.
        assert loop._handling is False and loop._turn_task is None
        loop._handling = True
        loop._turn_task = newer

    old.add_done_callback(next_turn_starts)
    old.add_done_callback(loop._turn_ended)
    loop._turn_task = old
    loop._handling = True
    await old
    await asyncio.sleep(0)

    assert loop._handling is True
    assert loop._turn_task is newer
    newer.cancel()
    await loop.stop()


async def test_a_turn_cancelled_before_it_ran_releases_the_loop(
    settings: Settings, bus: EventBus
) -> None:
    loop, _mic = loop_for(settings, bus, [])
    await loop.start()

    async def turn(text: str, on_sentence: Any = None) -> None:  # pragma: no cover
        return None

    session = SimpleNamespace(turn=turn)
    task = asyncio.create_task(loop._run_turn(session, "hi", timing.TurnTimer()))  # type: ignore[arg-type]
    task.add_done_callback(loop._turn_ended)
    loop._turn_task = task
    loop._handling = True
    task.cancel()  # before its first step: its ``finally`` never runs
    await asyncio.wait({task})
    await asyncio.sleep(0)

    assert loop._handling is False
    assert loop._turn_task is None
    await loop.stop()


async def test_a_finished_turn_clears_its_own_task(settings: Settings, bus: EventBus) -> None:
    loop, _mic = loop_for(settings, bus, [])
    await loop.start()

    async def turn(text: str, on_sentence: Any = None) -> None:
        return None

    session = SimpleNamespace(turn=turn)
    task = asyncio.create_task(loop._run_turn(session, "hi", timing.TurnTimer()))  # type: ignore[arg-type]
    loop._turn_task = task
    loop._handling = True
    await task

    assert loop._turn_task is None
    assert loop._handling is False
    await loop.stop()
