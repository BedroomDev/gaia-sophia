"""The shared speaking resource: one mouth, interruptible, polite to visitors."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

import pytest

from gaia.conversation.speech import CONVERSATION, REFLECTION, Speaker


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class FakeTTS:
    """A whole-text voice without ``stream`` (like ``say`` or NoTTS)."""

    def __init__(self, audio_format: str = "aiff", silent: bool = False) -> None:
        self.audio_format = audio_format
        self.silent = silent
        self.synthesised: list[str] = []
        self.closed = False

    async def synth(self, text: str) -> bytes:
        self.synthesised.append(text)
        if self.silent or self.audio_format == "none":
            return b""
        return f"<{text}>".encode()

    async def aclose(self) -> None:
        self.closed = True


class FakeStreamTTS(FakeTTS):
    """A PCM voice with ``stream``; sentences can fail or hang on request."""

    def __init__(
        self,
        fail: set[str] | None = None,
        fail_synth: bool = False,
        hang: set[str] | None = None,
    ) -> None:
        super().__init__("pcm")
        self.fail = fail or set()
        self.fail_synth = fail_synth
        self.hang = hang or set()
        self.calls: list[tuple[str, str]] = []
        self.open_streams = 0
        self.closed_streams = 0
        self.first_chunk = asyncio.Event()

    async def synth(self, text: str) -> bytes:
        self.synthesised.append(text)
        if self.fail_synth:
            raise RuntimeError("synth down")
        return f"[{text}]".encode()

    async def stream(self, text: str, previous_text: str = "") -> AsyncIterator[bytes]:
        self.calls.append((text, previous_text))
        self.open_streams += 1
        try:
            if text in self.fail:
                raise RuntimeError("status 500")
            yield f"{text}|".encode()
            self.first_chunk.set()
            if text in self.hang:
                await asyncio.Event().wait()
            yield b"."
        finally:
            self.closed_streams += 1


class FakePlayer:
    """``play`` only; can be told to hold each playback until stopped."""

    def __init__(self, hold: bool = False) -> None:
        self.hold = hold
        self.played: list[tuple[bytes, str]] = []
        self.stops = 0
        self._release = asyncio.Event()

    async def play(self, audio: bytes, fmt: str = "mp3") -> None:
        self.played.append((audio, fmt))
        if self.hold:
            self._release.clear()
            await self._release.wait()

    async def stop(self) -> None:
        self.stops += 1
        self._release.set()


class FakeStreamPlayer(FakePlayer):
    """Adds ``play_stream``: consumes the chunks like the real player does."""

    def __init__(self, fail_open: bool = False) -> None:
        super().__init__()
        self.fail_open = fail_open
        self.chunks: list[bytes] = []
        self.first_audio_calls = 0

    async def play_stream(
        self,
        chunks: AsyncIterator[bytes],
        on_first_audio: Callable[[], None] | None = None,
    ) -> None:
        if self.fail_open:
            raise OSError("no output device")
        iterator = aiter(chunks)
        try:
            async for chunk in iterator:
                if not self.chunks and on_first_audio is not None:
                    self.first_audio_calls += 1
                    on_first_audio()
                self.chunks.append(chunk)
        finally:
            await iterator.aclose()


async def source(*sentences: str) -> AsyncIterator[str]:
    for sentence in sentences:
        yield sentence


class QueueSource:
    """A sentence source fed by hand, ended by ``None``; records what was read."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.read: list[str] = []

    async def __call__(self) -> AsyncIterator[str]:
        while (item := await self.queue.get()) is not None:
            self.read.append(item)
            yield item


async def finish(task: asyncio.Task[None] | None) -> None:
    assert task is not None
    await asyncio.wait_for(task, timeout=2)


# -- path A: streamed PCM ------------------------------------------------------


async def test_stream_speaks_sentences_in_order_and_previous_text_grows() -> None:
    tts, player = FakeStreamTTS(), FakeStreamPlayer()
    speaker = Speaker(tts, player)
    task = await speaker.speak_stream(source("One.", "Two.", "Three."))
    await finish(task)
    assert [text for text, _ in tts.calls] == ["One.", "Two.", "Three."]
    assert [prev for _, prev in tts.calls] == ["", "One.", "One. Two."]
    assert player.chunks == [b"One.|", b".", b"Two.|", b".", b"Three.|", b"."]
    assert player.played == []  # never the whole-text path
    assert tts.open_streams == tts.closed_streams == 3


async def test_previous_text_keeps_only_the_last_300_chars() -> None:
    tts, player = FakeStreamTTS(), FakeStreamPlayer()
    speaker = Speaker(tts, player)
    long = "x" * 250 + "."
    await finish(await speaker.speak_stream(source(long, long, "end.")))
    assert len(tts.calls[2][1]) == 300
    assert tts.calls[2][1].endswith(long)


async def test_on_first_audio_fires_once_and_sets_started_at() -> None:
    clock = FakeClock()
    tts, player = FakeStreamTTS(), FakeStreamPlayer()
    speaker = Speaker(tts, player, clock=clock)
    calls: list[float] = []
    clock.now = 7.0
    task = await speaker.speak_stream(
        source("A.", "B."), on_first_audio=lambda: calls.append(clock())
    )
    assert speaker.started_at is None  # nothing heard yet
    await finish(task)
    assert calls == [7.0]
    assert speaker.started_at == 7.0


async def test_stream_error_falls_back_to_synth() -> None:
    tts, player = FakeStreamTTS(fail={"Two."}), FakeStreamPlayer()
    speaker = Speaker(tts, player)
    await finish(await speaker.speak_stream(source("One.", "Two.", "Three.")))
    assert tts.synthesised == ["Two."]
    assert player.chunks == [b"One.|", b".", b"[Two.]", b"Three.|", b"."]
    assert tts.calls[2] == ("Three.", "One. Two.")


async def test_two_silent_sentences_in_a_row_silence_the_rest() -> None:
    tts = FakeStreamTTS(fail={"Two.", "Three."}, fail_synth=True)
    player = FakeStreamPlayer()
    speaker = Speaker(tts, player)
    task = await speaker.speak_stream(source("One.", "Two.", "Three.", "Four.", "Five."))
    await finish(task)
    assert [text for text, _ in tts.calls] == ["One.", "Two.", "Three."]
    assert player.chunks == [b"One.|", b"."]
    assert not speaker.busy


async def test_silenced_rest_is_drained_from_the_source() -> None:
    tts = FakeStreamTTS(fail={"Two.", "Three."}, fail_synth=True)
    speaker = Speaker(tts, FakeStreamPlayer())
    feed = QueueSource()
    task = await speaker.speak_stream(feed())
    for sentence in ("Two.", "Three.", "Four.", "Five."):
        feed.queue.put_nowait(sentence)
    feed.queue.put_nowait(None)
    await finish(task)
    assert feed.read == ["Two.", "Three.", "Four.", "Five."]
    assert [text for text, _ in tts.calls] == ["Two.", "Three."]


async def test_one_failure_then_success_resets_the_count() -> None:
    tts = FakeStreamTTS(fail={"Two.", "Four."}, fail_synth=True)
    player = FakeStreamPlayer()
    speaker = Speaker(tts, player)
    await finish(await speaker.speak_stream(source("One.", "Two.", "Three.", "Four.", "Five.")))
    assert [text for text, _ in tts.calls] == ["One.", "Two.", "Three.", "Four.", "Five."]


async def test_stop_mid_sentence_ends_the_task_and_closes_the_tts_stream() -> None:
    clock = FakeClock()
    tts, player = FakeStreamTTS(hang={"Long."}), FakeStreamPlayer()
    speaker = Speaker(tts, player, clock=clock)
    feed = QueueSource()
    task = await speaker.speak_stream(feed())
    feed.queue.put_nowait("Long.")
    await asyncio.wait_for(tts.first_chunk.wait(), timeout=2)
    assert speaker.busy
    stops_before = player.stops
    clock.now = 123.0
    await speaker.stop()
    assert task.done()
    assert tts.open_streams == tts.closed_streams == 1
    assert player.stops == stops_before + 1
    assert not speaker.busy
    assert speaker.owner is None
    assert speaker.ended_at == 123.0


async def test_player_failure_never_escapes_the_task() -> None:
    tts, player = FakeStreamTTS(), FakeStreamPlayer(fail_open=True)
    speaker = Speaker(tts, player)
    task = await speaker.speak_stream(source("One."))
    await finish(task)  # would raise if the error escaped
    assert not task.cancelled()
    assert task.exception() is None
    assert not speaker.busy


# -- path B: whole sentences ---------------------------------------------------


async def test_path_b_aiff_synthesises_and_plays_each_sentence() -> None:
    tts, player = FakeTTS("aiff"), FakeStreamPlayer()  # no stream() -> path B
    speaker = Speaker(tts, player)
    fired: list[bool] = []
    await finish(
        await speaker.speak_stream(
            source("One.", "Two."), on_first_audio=lambda: fired.append(True)
        )
    )
    assert tts.synthesised == ["One.", "Two."]
    assert player.played == [(b"<One.>", "aiff"), (b"<Two.>", "aiff")]
    assert player.chunks == []
    assert fired == [True]


async def test_path_b_when_player_cannot_stream() -> None:
    tts, player = FakeStreamTTS(), FakePlayer()  # pcm voice, but no play_stream
    speaker = Speaker(tts, player)
    await finish(await speaker.speak_stream(source("One.", "Two.")))
    assert tts.calls == []
    assert player.played == [(b"[One.]", "pcm"), (b"[Two.]", "pcm")]


async def test_path_b_none_prints_each_sentence(capsys: pytest.CaptureFixture[str]) -> None:
    tts, player = FakeTTS("none"), FakePlayer()
    speaker = Speaker(tts, player)
    fired: list[bool] = []
    await finish(
        await speaker.speak_stream(
            source("One.", "Two."), on_first_audio=lambda: fired.append(True)
        )
    )
    assert capsys.readouterr().out == "gaia> One.\ngaia> Two.\n"
    assert player.played == []
    assert fired == []
    assert speaker.started_at is None


# -- speak: the whole-text path --------------------------------------------------


async def test_speak_plays_the_whole_text() -> None:
    clock = FakeClock()
    tts, player = FakeTTS("aiff"), FakePlayer()
    speaker = Speaker(tts, player, clock=clock)
    clock.now = 5.0
    task = await speaker.speak("Hello there.")
    assert speaker.owner == CONVERSATION
    assert speaker.started_at == 5.0
    await finish(task)
    assert player.played == [(b"<Hello there.>", "aiff")]


async def test_speak_without_audio_returns_none_and_prints_for_none(
    capsys: pytest.CaptureFixture[str],
) -> None:
    speaker = Speaker(FakeTTS("none"), FakePlayer())
    assert await speaker.speak("Hello.") is None
    assert capsys.readouterr().out == "gaia> Hello.\n"
    quiet = Speaker(FakeTTS("aiff", silent=True), FakePlayer())
    assert await quiet.speak("Hello.") is None
    assert capsys.readouterr().out == ""


async def test_speak_stops_a_live_playback_first() -> None:
    tts, player = FakeTTS("aiff"), FakePlayer(hold=True)
    speaker = Speaker(tts, player)
    first = await speaker.speak("One.")
    await asyncio.sleep(0)
    second = await speaker.speak("Two.")
    assert first is not None and first.done()
    assert second is not None and not second.done()
    await speaker.stop()
    assert second.done()


# -- ownership, busy, interject ----------------------------------------------------


async def test_owner_busy_and_ended_at() -> None:
    clock = FakeClock()
    speaker = Speaker(FakeTTS("aiff"), FakePlayer(hold=True), clock=clock)
    assert not speaker.busy and speaker.owner is None and speaker.ended_at is None
    task = await speaker.speak_stream(source("One."), owner=REFLECTION)
    await asyncio.sleep(0)
    assert speaker.busy
    assert speaker.owner == REFLECTION
    clock.now = 200.0
    await speaker.stop()
    assert task.done()
    assert not speaker.busy
    assert speaker.owner is None
    assert speaker.ended_at == 200.0


async def test_ended_at_set_when_speech_runs_out() -> None:
    clock = FakeClock()
    speaker = Speaker(FakeTTS("aiff"), FakePlayer(), clock=clock)
    clock.now = 42.0
    await finish(await speaker.speak_stream(source("One.")))
    assert speaker.ended_at == 42.0
    assert speaker.owner is None


async def test_speak_stream_during_speech_stops_the_old_one() -> None:
    tts, player = FakeTTS("aiff"), FakePlayer(hold=True)
    speaker = Speaker(tts, player)
    old = await speaker.speak_stream(source("Old one.", "Old two."), owner=REFLECTION)
    await asyncio.sleep(0)
    assert player.played == [(b"<Old one.>", "aiff")]
    new = await speaker.speak_stream(source("New."), owner=CONVERSATION)
    assert old.done()
    assert player.stops >= 1
    assert speaker.owner == CONVERSATION
    await asyncio.sleep(0)
    assert player.played[-1] == (b"<New.>", "aiff")
    assert (b"<Old two.>", "aiff") not in player.played
    await speaker.stop()
    assert new.done()


async def test_interject_speaks_when_quiet() -> None:
    tts, player = FakeTTS("aiff"), FakePlayer()
    speaker = Speaker(tts, player)
    task = await speaker.interject("A thought.")
    assert task is not None
    assert speaker.owner == REFLECTION
    await finish(task)
    assert player.played == [(b"<A thought.>", "aiff")]


async def test_interject_declines_while_busy() -> None:
    tts, player = FakeTTS("aiff"), FakePlayer(hold=True)
    speaker = Speaker(tts, player)
    talk = await speaker.speak_stream(source("Talking."))
    await asyncio.sleep(0)
    assert await speaker.interject("A thought.") is None
    assert not talk.done()
    assert speaker.owner == CONVERSATION
    await speaker.stop()


async def test_interject_declines_when_guard_says_engaged() -> None:
    tts, player = FakeTTS("aiff"), FakePlayer()
    speaker = Speaker(tts, player)
    speaker.guard = lambda: True
    assert await speaker.interject("A thought.") is None
    assert tts.synthesised == []
    speaker.guard = lambda: False
    assert await speaker.interject("A thought.") is not None


async def test_interject_declines_when_guard_raises() -> None:
    speaker = Speaker(FakeTTS("aiff"), FakePlayer())

    def broken() -> bool:
        raise RuntimeError("boom")

    speaker.guard = broken
    assert await speaker.interject("A thought.") is None


async def test_interject_never_awaits_before_starting() -> None:
    class YieldingPlayer(FakePlayer):
        async def stop(self) -> None:
            await asyncio.sleep(0)  # would let a racer in if interject awaited it
            await super().stop()

    speaker = Speaker(FakeTTS("aiff"), YieldingPlayer(hold=True))
    first, second = await asyncio.gather(speaker.interject("One."), speaker.interject("Two."))
    assert (first is None) != (second is None)
    await speaker.stop()


async def test_aclose_stops_and_closes_the_voice() -> None:
    tts, player = FakeTTS("aiff"), FakePlayer(hold=True)
    speaker = Speaker(tts, player)
    task = await speaker.speak_stream(source("One."))
    await asyncio.sleep(0)
    await speaker.aclose()
    assert task.done()
    assert tts.closed
