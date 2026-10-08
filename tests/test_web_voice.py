"""A browser as microphone and loudspeaker, without a browser or a network.

The socket is an outbox that records everything sent; the transcriber, the
brain and the voice are stand-ins.  Under test: re-framing of incoming audio,
the playback protocol (audio_start / chunks / audio_end / audio_stop), the
capacity rules of the manager and a whole conversation through the real
:class:`~gaia.conversation.voice.VoiceLoop`.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gaia import services
from gaia.config import Settings
from gaia.conversation.audio import FRAME_BYTES, FRAME_SAMPLES, SAMPLE_RATE
from gaia.conversation.brain import BrainReply
from gaia.conversation.stt import Transcript
from gaia.conversation.tts import NoTTS
from gaia.conversation.web import (
    CLOSE_BUSY,
    CLOSE_DISABLED,
    WEB_SOURCE,
    WebSocketMic,
    WebSocketPlayer,
    WebVoiceManager,
    WebVoiceSession,
    WebVoiceUnavailable,
    resolve_web_tts,
    web_settings,
)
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


ONE_UTTERANCE = [*silence(5), *tone(20), *silence(15)]


# ----------------------------------------------------------------------- fakes


class Outbox:
    """The socket: remembers every message, and whether it was closed."""

    def __init__(self, fail_bytes: bool = False) -> None:
        self.sent: list[dict[str, Any] | bytes] = []
        self.closed = False
        self.fail_bytes = fail_bytes

    async def send_json(self, message: dict[str, Any]) -> None:
        self.sent.append(message)

    async def send_bytes(self, data: bytes) -> None:
        if self.fail_bytes:
            raise ConnectionError("socket gone")
        self.sent.append(data)

    async def close(self) -> None:
        self.closed = True

    def messages(self, kind: str | None = None) -> list[dict[str, Any]]:
        found = [item for item in self.sent if isinstance(item, dict)]
        return [m for m in found if kind is None or m.get("type") == kind]

    def states(self) -> list[str]:
        return [m["state"] for m in self.messages("state")]

    def audio(self) -> list[bytes]:
        return [item for item in self.sent if isinstance(item, bytes)]


class FakeSTT:
    def __init__(self, text: str = "hello there") -> None:
        self.text = text

    async def transcribe(self, pcm16_16k: bytes) -> Transcript:
        return Transcript(text=self.text, confidence=None)

    async def aclose(self) -> None: ...


class FakeBrain:
    """Answers like the real brain: announces both utterances, streams sentences."""

    def __init__(
        self, deps: Deps, settings: Settings, reply: str = "I am here. Come closer."
    ) -> None:
        self.deps = deps
        self.settings = settings
        self.reply = reply
        self.asked: list[str] = []
        self.history: list[dict[str, Any]] = []

    async def respond(
        self, user_text: str, on_sentence: Callable[[str], None] | None = None
    ) -> BrainReply:
        self.asked.append(user_text)
        services.publish(self.deps, "user_utterance", text=user_text)
        if on_sentence is not None:
            for sentence in self.reply.replace(". ", ".\n").splitlines():
                on_sentence(sentence)
        services.publish(self.deps, "agent_utterance", text=self.reply, tools_used=[])
        return BrainReply(text=self.reply)

    async def aclose(self) -> None: ...


class LoudTTS:
    """A streaming PCM voice: two frames of audio per sentence."""

    audio_format = "pcm"

    async def synth(self, text: str) -> bytes:
        return b"\x00\x01" * FRAME_SAMPLES

    async def stream(self, text: str, previous_text: str = "") -> AsyncIterator[bytes]:
        for _ in range(2):
            yield b"\x00\x01" * (FRAME_BYTES // 2)

    async def aclose(self) -> None: ...


class SayTTS:
    audio_format = "aiff"

    async def synth(self, text: str) -> bytes:
        return b"FORM"

    async def aclose(self) -> None: ...


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class Heartbeat:
    """Like the real engine: what it is told shows up on the bus."""

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus

    def notify(self, event_type: str, **data: Any) -> None:
        self.bus.publish(event_type, **data)


async def chunks_of(*parts: bytes) -> AsyncIterator[bytes]:
    for part in parts:
        yield part


# -------------------------------------------------------------------- fixtures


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
        web_voice_enabled=True,
        web_voice_tts="none",
        web_playback_tail_s=0.0,
    )


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


def runtime_for(settings: Settings, bus: EventBus, voice: Any = None) -> SimpleNamespace:
    heartbeat = Heartbeat(bus)
    return SimpleNamespace(
        settings=settings,
        bus=bus,
        voice=voice,
        deps=lambda: Deps(settings=settings, bus=bus, heartbeat=heartbeat),
    )


def manager_for(
    settings: Settings, bus: EventBus, voice: Any = None, tts: Any = None
) -> WebVoiceManager:
    return WebVoiceManager(
        runtime_for(settings, bus, voice),
        stt_factory=lambda _settings: FakeSTT(),  # type: ignore[arg-type,return-value]
        tts_factory=lambda _settings: tts if tts is not None else NoTTS(),  # type: ignore[arg-type,return-value]
        brain_factory=FakeBrain,
    )


async def open_session(manager: WebVoiceManager, outbox: Outbox) -> WebVoiceSession:
    return await manager.open(outbox.send_json, outbox.send_bytes, outbox.close)


async def wait_for_event(bus: EventBus, kind: str, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if any(event.type == kind for event in bus.history(500)):
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"no {kind} event within {timeout}s")


async def wait_until_heard(session: WebVoiceSession, timeout: float = 5.0) -> None:
    """Until the loop has taken every queued microphone frame off the queue."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not session.mic.queue.empty():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"{session.mic.queue.qsize()} frames still queued")
        await asyncio.sleep(0.01)
    # The last frame is off the queue; let the loop finish handling it.
    await asyncio.sleep(0.05)


async def wait_for_state(session: WebVoiceSession, state: str, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if session.state == state:
            return
        # The browser keeps streaming its microphone; quiet frames let the loop
        # notice that the reply has finished playing.
        session.feed_audio(silence(1)[0])
        await asyncio.sleep(0.02)
    raise AssertionError(f"never reached {state}, still {session.state}")


# ------------------------------------------------------------------------ mic


async def test_the_mic_reframes_bytes_and_keeps_the_carry() -> None:
    mic = WebSocketMic()
    mic.start()
    assert mic.push(b"\x01" * 1500) == 1
    assert len(mic._carry) == 540
    assert mic.push(b"\x02" * 420) == 1
    assert mic._carry == b""
    assert mic.queue.qsize() == 2
    first = mic.queue.get_nowait()
    assert first is not None and len(first) == FRAME_BYTES


async def test_the_mic_ignores_audio_before_it_starts() -> None:
    mic = WebSocketMic()
    assert mic.push(b"\x00" * FRAME_BYTES * 3) == 0
    assert mic.queue.qsize() == 0


async def test_a_full_mic_queue_counts_what_it_dropped() -> None:
    mic = WebSocketMic(queue_size=1)
    mic.start()
    assert mic.push(b"\x00" * FRAME_BYTES * 3) == 1
    assert mic.dropped == 2


async def test_the_mic_counts_frames_and_their_peak() -> None:
    mic = WebSocketMic(queue_size=1)
    mic.start()
    mic.push(b"".join(tone(3, amplitude=5000)))
    assert mic.received == 3
    assert mic.dropped == 2
    assert 4900 < mic.peak <= 5000


async def test_stopping_the_mic_ends_its_frames() -> None:
    mic = WebSocketMic()
    mic.start()
    mic.push(b"\x00" * FRAME_BYTES * 2)
    mic.stop()

    async def collect() -> list[bytes]:
        return [frame async for frame in mic.frames()]

    frames = await asyncio.wait_for(collect(), timeout=1)
    assert len(frames) == 2
    assert mic.push(b"\x00" * FRAME_BYTES) == 0


# --------------------------------------------------------------------- player


async def test_a_stream_is_framed_by_audio_start_and_audio_end() -> None:
    outbox = Outbox()
    player = WebSocketPlayer(outbox.send_json, outbox.send_bytes, tail_s=0.0, clock=FakeClock())
    first_audio: list[bool] = []

    await player.play_stream(
        chunks_of(b"\x00" * FRAME_BYTES, b"\x01" * FRAME_BYTES),
        on_first_audio=lambda: first_audio.append(True),
    )

    assert outbox.sent[0] == {"type": "audio_start"}
    assert isinstance(outbox.sent[1], bytes)
    assert isinstance(outbox.sent[2], bytes)
    assert outbox.sent[3] == {"type": "audio_end"}
    assert len(outbox.sent) == 4
    assert first_audio == [True]
    assert player.playing is False


async def test_odd_chunks_are_joined_into_whole_samples() -> None:
    outbox = Outbox()
    player = WebSocketPlayer(outbox.send_json, outbox.send_bytes, tail_s=0.0, clock=FakeClock())

    await player.play_stream(chunks_of(b"\x00" * 3, b"\x00" * 5, b"\x00" * 7))

    sent = outbox.audio()
    assert all(len(chunk) % 2 == 0 for chunk in sent)
    assert sum(len(chunk) for chunk in sent) == 14  # the odd last byte is dropped


async def test_a_whole_reply_is_cut_into_chunks() -> None:
    outbox = Outbox()
    player = WebSocketPlayer(outbox.send_json, outbox.send_bytes, tail_s=0.0, clock=FakeClock())

    await player.play(b"\x00" * 40_000, "pcm")

    assert outbox.sent[0] == {"type": "audio_start"}
    assert [len(chunk) for chunk in outbox.audio()] == [16_000, 16_000, 8_000]
    assert outbox.sent[-1] == {"type": "audio_end"}


async def test_the_browser_cannot_play_aiff() -> None:
    outbox = Outbox()
    player = WebSocketPlayer(outbox.send_json, outbox.send_bytes, tail_s=0.0)

    await player.play(b"FORM....", fmt="aiff")

    assert outbox.sent == []


async def test_stopping_a_long_stream_sends_audio_stop_and_returns() -> None:
    outbox = Outbox()
    player = WebSocketPlayer(outbox.send_json, outbox.send_bytes, tail_s=0.0)
    never = asyncio.Event()

    async def endless() -> AsyncIterator[bytes]:
        yield b"\x00" * FRAME_BYTES
        await never.wait()
        yield b"\x00" * FRAME_BYTES  # pragma: no cover

    task = asyncio.create_task(player.play_stream(endless()))
    while not outbox.audio():
        await asyncio.sleep(0.01)
    assert player.playing is True

    await player.stop()
    await asyncio.wait_for(task, timeout=1)

    assert {"type": "audio_stop"} in outbox.sent
    assert {"type": "audio_end"} not in outbox.sent
    assert player.playing is False


async def test_a_broken_socket_never_raises_out_of_the_stream() -> None:
    outbox = Outbox(fail_bytes=True)
    player = WebSocketPlayer(outbox.send_json, outbox.send_bytes, tail_s=0.0)

    await player.play_stream(chunks_of(b"\x00" * FRAME_BYTES, b"\x00" * FRAME_BYTES))

    assert outbox.audio() == []
    assert {"type": "audio_end"} not in outbox.sent


async def test_the_player_waits_until_the_browser_has_heard_it() -> None:
    outbox = Outbox()
    clock = FakeClock()
    player = WebSocketPlayer(outbox.send_json, outbox.send_bytes, tail_s=0.0, clock=clock)
    task = asyncio.create_task(player.play_stream(chunks_of(b"\x00" * 32_000)))  # 1 s of audio
    await asyncio.sleep(0.05)
    assert not task.done()  # still "playing" in the browser

    await player.stop()
    await asyncio.wait_for(task, timeout=1)


async def test_a_late_chunk_pushes_the_end_of_playback_back() -> None:
    outbox = Outbox()
    clock = FakeClock(10.0)
    player = WebSocketPlayer(outbox.send_json, outbox.send_bytes, tail_s=0.0, clock=clock)
    half_second = b"\x00" * 16_000  # 0.5 s of 16 kHz mono 16-bit audio

    async def slow_tts() -> AsyncIterator[bytes]:
        yield half_second
        clock.advance(1.0)  # the second chunk arrives after the first ran out
        yield half_second

    task = asyncio.create_task(player.play_stream(slow_tts()))
    while len(outbox.audio()) < 2:
        await asyncio.sleep(0.01)

    # The browser played 0.5 s, sat silent, then played the second 0.5 s from 11.0.
    assert player.playhead == pytest.approx(11.5)
    await asyncio.sleep(0.05)
    assert not task.done()  # a bytes-only estimate would have ended at 11.0

    await player.stop()
    await asyncio.wait_for(task, timeout=1)


# ------------------------------------------------------------------- settings


def test_auto_without_a_key_is_silent(settings: Settings) -> None:
    assert resolve_web_tts(settings.model_copy(update={"web_voice_tts": "auto"})) == "none"


def test_auto_with_a_key_and_voice_is_elevenlabs(settings: Settings) -> None:
    configured = settings.model_copy(
        update={
            "web_voice_tts": "auto",
            "elevenlabs_api_key": "key",
            "elevenlabs_voice_id": "voice",
        }
    )
    assert resolve_web_tts(configured) == "elevenlabs"


def test_say_cannot_speak_in_a_browser(settings: Settings) -> None:
    with pytest.raises(ValueError):
        resolve_web_tts(settings.model_copy(update={"web_voice_tts": "say"}))


def test_web_settings_take_the_browser_rules(settings: Settings) -> None:
    source = settings.model_copy(
        update={
            "voice_enabled": True,
            "web_barge_in_enabled": False,
            "web_barge_in_grace_s": 0.25,
            "web_barge_in_min_speech_s": 0.4,
            "web_vad_noise_gate_db": 7.5,
        }
    )
    web = web_settings(source)
    assert web.vad_noise_gate_db == 7.5

    assert web.tts == "none"
    assert web.barge_in_enabled is False
    assert web.barge_in_grace_s == 0.25
    assert web.barge_in_min_speech_s == 0.4
    assert web.voice_enabled is True


# -------------------------------------------------------------------- manager


async def test_a_disabled_server_turns_the_browser_away(settings: Settings, bus: EventBus) -> None:
    manager = manager_for(settings.model_copy(update={"web_voice_enabled": False}), bus)

    with pytest.raises(WebVoiceUnavailable) as caught:
        await open_session(manager, Outbox())

    assert caught.value.reason == "disabled"
    assert caught.value.close_code == CLOSE_DISABLED == 4000


async def test_the_dome_voice_has_priority(settings: Settings, bus: EventBus) -> None:
    manager = manager_for(settings, bus, voice=SimpleNamespace(running=True))

    with pytest.raises(WebVoiceUnavailable) as caught:
        await open_session(manager, Outbox())

    assert caught.value.reason == "dome_voice_active"
    assert manager.status()["dome_voice_active"] is True


async def test_a_second_browser_waits_for_the_first(settings: Settings, bus: EventBus) -> None:
    manager = manager_for(settings, bus)
    first = await open_session(manager, Outbox())

    with pytest.raises(WebVoiceUnavailable) as caught:
        await open_session(manager, Outbox())
    assert caught.value.reason == "occupied"
    assert caught.value.close_code == CLOSE_BUSY == 4001
    assert "in a conversation right now" in caught.value.message
    assert manager.status()["busy"] is True

    await manager.close(first)
    second = await open_session(manager, Outbox())
    assert manager.sessions == [second]
    await manager.stop_all()


async def test_stop_all_says_goodbye_and_closes(settings: Settings, bus: EventBus) -> None:
    manager = manager_for(settings, bus)
    outbox = Outbox()
    await open_session(manager, outbox)

    await manager.stop_all()

    assert {"type": "bye", "reason": "server_shutdown"} in outbox.sent
    assert outbox.closed is True
    assert manager.sessions == []
    assert manager.status()["sessions"] == 0


async def test_a_failing_factory_frees_the_slot(settings: Settings, bus: EventBus) -> None:
    manager = manager_for(settings, bus)

    def broken(_settings: Settings) -> Any:
        raise ValueError("no voice")

    manager.tts_factory = broken
    with pytest.raises(ValueError):
        await open_session(manager, Outbox())
    assert manager.status()["sessions"] == 0

    manager.tts_factory = lambda _settings: NoTTS()
    session = await open_session(manager, Outbox())
    assert session.phase == "live"
    await manager.stop_all()


async def test_a_voice_the_browser_cannot_play_is_refused(
    settings: Settings, bus: EventBus
) -> None:
    manager = manager_for(settings, bus, tts=SayTTS())

    with pytest.raises(ValueError):
        await open_session(manager, Outbox())
    assert manager.status()["sessions"] == 0


# -------------------------------------------------------------------- session


async def test_a_whole_conversation_through_the_socket(settings: Settings, bus: EventBus) -> None:
    manager = manager_for(settings, bus)
    outbox = Outbox()
    session = await open_session(manager, outbox)

    hello = session.hello()
    assert hello["sample_rate"] == 16000
    assert hello["tts"] == "none"
    assert hello["type"] == "hello"

    session.feed_audio(b"".join(ONE_UTTERANCE))
    await wait_for_event(bus, "agent_utterance")
    await wait_for_state(session, "listening")
    await session.stop()

    assert outbox.states() == ["listening", "thinking", "speaking", "listening", "idle"]
    kinds = {event.type for event in bus.history(500)}
    assert {
        "conversation_started",
        "user_utterance",
        "agent_utterance",
        "session_state",
        "conversation_ended",
        "turn_latency",
    } <= kinds
    written = sorted((settings.knowledge_dir / "conversations").glob("*-web.md"))
    assert len(written) == 1
    assert f"source: {WEB_SOURCE}" in written[0].read_text(encoding="utf-8")
    assert outbox.messages("bye") == [{"type": "bye", "reason": "stopped"}]
    assert outbox.closed is True
    assert session.status()["phase"] == "closed"
    await manager.close(session)


async def test_a_visitor_in_a_cafe_still_gets_a_turn(
    settings: Settings, bus: EventBus, caplog: pytest.LogCaptureFixture
) -> None:
    """Chatter all around trips the VAD in every frame; the noise gate still ends the turn.

    The energy VAD stands in for WebRTC in a café: background loud enough
    from the first frame is voice to it, so without the gate the segment
    would stay open until ``max_utterance_s``.  The chatter goes on after the
    sentence for longer than the closing silence needs; every frame fits the
    mic queue, so none is dropped however the loop is scheduled.
    """
    manager = manager_for(settings, bus)
    outbox = Outbox()
    session = await open_session(manager, outbox)
    chatter = tone(1, amplitude=2000)[0]

    frames = [*[chatter] * 20, *tone(20, amplitude=16000), *[chatter] * 60]
    assert len(frames) < session.mic.queue.maxsize
    for frame in frames:
        session.feed_audio(frame)
    await wait_for_event(bus, "user_utterance")
    with caplog.at_level("INFO", logger="gaia.conversation.web"):
        await manager.close(session, "stopped")

    assert "thinking" in outbox.states()
    assert "100 frames heard (3.0s), 0 dropped, peak 16000" in caplog.text


async def test_without_the_gate_a_cafe_keeps_the_utterance_open(
    settings: Settings, bus: EventBus
) -> None:
    manager = manager_for(settings.model_copy(update={"web_vad_noise_gate_db": 0.0}), bus)
    outbox = Outbox()
    session = await open_session(manager, outbox)
    chatter = tone(1, amplitude=2000)[0]

    frames = [*[chatter] * 20, *tone(20, amplitude=16000), *[chatter] * 60]
    assert len(frames) < session.mic.queue.maxsize
    for frame in frames:
        session.feed_audio(frame)
    await wait_until_heard(session)

    # Every frame went through the segmenter, the closing silence would have
    # long passed, and still the utterance is open.
    segmenter = session.loop._segmenter
    assert segmenter is not None and segmenter.speaking
    assert session.state == "listening"
    assert "thinking" not in outbox.states()
    assert not any(event.type == "user_utterance" for event in bus.history(500))
    await manager.close(session, "stopped")


async def test_a_spoken_reply_reaches_the_browser(settings: Settings, bus: EventBus) -> None:
    manager = manager_for(settings, bus, tts=LoudTTS())
    outbox = Outbox()
    session = await open_session(manager, outbox)

    session.feed_audio(b"".join(ONE_UTTERANCE))
    await wait_for_event(bus, "agent_utterance")
    await wait_for_state(session, "listening")
    await manager.close(session, "stopped")

    assert "speaking" in outbox.states()
    assert outbox.states()[-2:] == ["listening", "idle"]
    assert {"type": "audio_start"} in outbox.sent
    assert {"type": "audio_end"} in outbox.sent
    assert outbox.audio()
    assert manager.sessions == []


async def test_text_messages_from_the_browser(settings: Settings, bus: EventBus) -> None:
    manager = manager_for(settings, bus)
    session = await open_session(manager, Outbox())

    assert await session.handle_text(json.dumps({"type": "ping"})) == {"type": "pong"}
    assert await session.handle_text(json.dumps({"type": "dance"})) is None
    assert session.stop_requested is False
    assert await session.handle_text(json.dumps({"type": "stop"})) is None
    assert session.stop_requested is True
    assert await session.handle_text("{not json") == {"type": "error", "message": "not json"}
    await manager.stop_all()
