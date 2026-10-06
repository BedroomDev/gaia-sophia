"""Choosing an ear and a voice, and the two that talk to ElevenLabs.

No network and no `say`: every HTTP call goes through an
:class:`httpx.MockTransport`, and ``say`` is a three-line shell script written
into ``tmp_path``, so the whole file runs offline on any machine.
"""

from __future__ import annotations

import io
import json
import math
import stat
import tempfile
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest

from gaia.config import Settings
from gaia.conversation.stt import (
    ELEVENLABS_STT_URL,
    SCRIBE_MODEL,
    ElevenLabsSTT,
    Transcript,
    WhisperSTT,
    build_stt,
)
from gaia.conversation.tts import (
    MISSING_SAY,
    OUTPUT_FORMAT,
    ElevenLabsTTS,
    MacSayTTS,
    NoTTS,
    build_tts,
)

KEY = "xi-test-key"
VOICE = "rW1MDHrqSp352rxwCg6l"

#: A second of quiet, which is plenty to post.
PCM = b"\x00\x01" * 16_000


def configured(**overrides: Any) -> Settings:
    """Settings with nothing configured, unless the test says otherwise.

    ``.env`` is deliberately shut out: what the developer's own machine happens
    to have a key for must not decide which provider these tests get.
    """
    blank = {"elevenlabs_api_key": "", "elevenlabs_voice_id": "", "openrouter_api_key": ""}
    return Settings(_env_file=None, **{**blank, **overrides})


def responding(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# ------------------------------------------------------------- choosing an ear


def test_auto_transcribes_locally_without_a_key() -> None:
    assert isinstance(build_stt(configured(stt="auto")), WhisperSTT)


def test_auto_reaches_for_scribe_when_there_is_a_key() -> None:
    assert isinstance(build_stt(configured(stt="auto", elevenlabs_api_key=KEY)), ElevenLabsSTT)


def test_whisper_can_be_asked_for_even_with_a_key() -> None:
    stt = build_stt(configured(stt="whisper", elevenlabs_api_key=KEY, whisper_model="small"))
    assert isinstance(stt, WhisperSTT)
    assert stt.model_name == "small"


def test_asking_for_scribe_without_a_key_says_which_key() -> None:
    with pytest.raises(ValueError, match="GAIA_ELEVENLABS_API_KEY"):
        build_stt(configured(stt="elevenlabs"))


def test_an_unknown_transcriber_is_an_error() -> None:
    with pytest.raises(ValueError, match="deepgram"):
        build_stt(configured(stt="deepgram"))


# ----------------------------------------------------------- choosing a voice


def test_auto_uses_elevenlabs_when_key_and_voice_are_both_there() -> None:
    tts = build_tts(configured(tts="auto", elevenlabs_api_key=KEY, elevenlabs_voice_id=VOICE))
    assert isinstance(tts, ElevenLabsTTS)
    assert tts.voice_id == VOICE


def test_auto_falls_back_to_say_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MacSayTTS, "available", classmethod(lambda cls: True))
    assert isinstance(build_tts(configured(tts="auto")), MacSayTTS)


def test_auto_falls_back_to_say_when_the_voice_id_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(MacSayTTS, "available", classmethod(lambda cls: True))
    tts = build_tts(configured(tts="auto", elevenlabs_api_key=KEY))
    assert isinstance(tts, MacSayTTS)


def test_auto_goes_silent_on_a_machine_with_neither(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MacSayTTS, "available", classmethod(lambda cls: False))
    assert isinstance(build_tts(configured(tts="auto")), NoTTS)


def test_the_say_voice_is_passed_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MacSayTTS, "available", classmethod(lambda cls: True))
    tts = build_tts(configured(tts="say", say_voice="Anna"))
    assert isinstance(tts, MacSayTTS)
    assert tts.voice == "Anna"


def test_none_stays_silent_even_with_a_key() -> None:
    tts = build_tts(configured(tts="none", elevenlabs_api_key=KEY, elevenlabs_voice_id=VOICE))
    assert isinstance(tts, NoTTS)
    assert tts.audio_format == "none"


def test_asking_for_elevenlabs_without_a_voice_says_which_setting() -> None:
    with pytest.raises(ValueError, match="GAIA_ELEVENLABS_VOICE_ID"):
        build_tts(configured(tts="elevenlabs", elevenlabs_api_key=KEY))


def test_asking_for_elevenlabs_without_a_key_says_which_setting() -> None:
    with pytest.raises(ValueError, match="GAIA_ELEVENLABS_API_KEY"):
        build_tts(configured(tts="elevenlabs", elevenlabs_voice_id=VOICE))


def test_asking_for_say_where_there_is_none_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gaia.conversation.tts.shutil.which", lambda _name: None)
    with pytest.raises(ValueError, match="`say`"):
        build_tts(configured(tts="say"))
    assert "GAIA_TTS=say" in MISSING_SAY


def test_an_unknown_voice_is_an_error() -> None:
    with pytest.raises(ValueError, match="espeak"):
        build_tts(configured(tts="espeak"))


# -------------------------------------------------------------- scribe, mocked


async def test_scribe_gets_a_wav_and_gives_back_words() -> None:
    seen: dict[str, Any] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("xi-api-key")
        seen["body"] = request.content
        return httpx.Response(200, json={"text": "  hello there  "})

    stt = ElevenLabsSTT(KEY, client=responding(handle))
    assert await stt.transcribe(PCM) == Transcript("hello there", None)
    await stt.aclose()

    assert seen["url"] == ELEVENLABS_STT_URL
    assert seen["key"] == KEY
    assert SCRIBE_MODEL.encode() in seen["body"]
    assert b"RIFF" in seen["body"] and b"WAVE" in seen["body"]


async def test_the_posted_wav_really_is_the_audio() -> None:
    captured: dict[str, bytes] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        body = request.content
        start = body.index(b"RIFF")
        captured["wav"] = body[start : body.index(b"\r\n--", start)]
        return httpx.Response(200, json={"text": "ok"})

    await ElevenLabsSTT(KEY, client=responding(handle)).transcribe(PCM)

    with wave.open(io.BytesIO(captured["wav"]), "rb") as handle_:
        assert handle_.getframerate() == 16_000
        assert handle_.readframes(handle_.getnframes()) == PCM


async def test_scribe_falling_over_is_heard_as_silence() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    assert await ElevenLabsSTT(KEY, client=responding(handle)).transcribe(PCM) == Transcript()


async def test_nothing_recorded_is_never_posted() -> None:
    def handle(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        raise AssertionError("empty audio should not be posted")

    assert await ElevenLabsSTT(KEY, client=responding(handle)).transcribe(b"") == Transcript()


# ------------------------------------------------------------- how sure it is


class Segment:
    """One faster-whisper segment, as far as the confidence maths can tell."""

    def __init__(self, text: str, avg_logprob: float, no_speech_prob: float) -> None:
        self.text = text
        self.avg_logprob = avg_logprob
        self.no_speech_prob = no_speech_prob


class FakeWhisperModel:
    """A model that hands back whatever segments the test wants heard."""

    def __init__(self, *segments: Any) -> None:
        self.segments = segments

    def transcribe(self, samples: Any, **_kwargs: Any) -> tuple[Any, Any]:
        return iter(self.segments), object()


async def whispered(*segments: Any) -> Transcript:
    """Run :class:`WhisperSTT` over a model that never has to be loaded."""
    stt = WhisperSTT()
    stt._model = FakeWhisperModel(*segments)
    return await stt.transcribe(PCM)


async def test_whisper_is_sure_of_words_it_heard_clearly() -> None:
    heard = await whispered(Segment(" come closer ", avg_logprob=-0.1, no_speech_prob=0.01))

    assert heard.text == "come closer"
    assert heard.confidence is not None
    assert heard.confidence > 0.85


async def test_whisper_doubts_words_invented_over_music() -> None:
    """A poor average log probability *and* a high no-speech probability."""
    heard = await whispered(Segment("thanks for watching", avg_logprob=-1.4, no_speech_prob=0.7))

    assert heard.confidence is not None
    assert heard.confidence < 0.4


async def test_whisper_averages_across_segments() -> None:
    heard = await whispered(
        Segment("one", avg_logprob=-0.1, no_speech_prob=0.0),
        Segment("two", avg_logprob=-0.1, no_speech_prob=0.0),
    )

    assert heard.text == "one two"
    assert heard.confidence == pytest.approx(math.exp(-0.1), abs=0.001)


async def test_whisper_has_no_opinion_without_scores() -> None:
    class Bare:
        text = "hello"

    stt = WhisperSTT()
    stt._model = FakeWhisperModel(Bare())
    assert (await stt.transcribe(PCM)).confidence is None


async def test_scribe_confidence_comes_from_the_language_probability() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "hello there", "language_probability": 0.93})

    heard = await ElevenLabsSTT(KEY, client=responding(handle)).transcribe(PCM)

    assert heard == Transcript("hello there", 0.93)


async def test_scribe_without_a_language_probability_has_no_opinion() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "hello there"})

    assert (await ElevenLabsSTT(KEY, client=responding(handle)).transcribe(PCM)).confidence is None


async def test_a_nonsense_language_probability_is_ignored() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "hi", "language_probability": "very"})

    assert (await ElevenLabsSTT(KEY, client=responding(handle)).transcribe(PCM)).confidence is None


# ----------------------------------------------------------- the voice, mocked


async def test_elevenlabs_asks_for_raw_pcm_in_her_own_voice() -> None:
    seen: dict[str, Any] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("xi-api-key")
        seen["json"] = json.loads(request.content)
        return httpx.Response(200, content=b"\x01\x02\x03")

    tts = ElevenLabsTTS(KEY, VOICE, client=responding(handle))
    assert await tts.synth("come closer") == b"\x01\x02\x03"
    assert tts.audio_format == "pcm"
    await tts.aclose()

    assert VOICE in seen["url"]
    assert f"output_format={OUTPUT_FORMAT}" in seen["url"]
    assert seen["key"] == KEY
    assert seen["json"]["text"] == "come closer"
    assert seen["json"]["model_id"] == "eleven_turbo_v2_5"
    assert seen["json"]["voice_settings"] == {
        "stability": 0.55,
        "similarity_boost": 0.8,
        "speed": 0.89,
    }


async def test_the_voice_settings_come_from_the_settings() -> None:
    body: dict[str, Any] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        body.update(json.loads(request.content))
        return httpx.Response(200, content=b"pcm")

    settings = configured(
        tts="elevenlabs",
        elevenlabs_api_key=KEY,
        elevenlabs_voice_id=VOICE,
        elevenlabs_tts_model="eleven_v3",
        elevenlabs_stability=0.1,
        elevenlabs_similarity=0.2,
        elevenlabs_speed=1.1,
    )
    await build_tts(settings, client=responding(handle)).synth("hello")

    assert body["model_id"] == "eleven_v3"
    assert body["voice_settings"]["stability"] == 0.1
    assert body["voice_settings"]["similarity_boost"] == 0.2
    assert body["voice_settings"]["speed"] == 1.1


async def test_a_failed_synthesis_leaves_her_silent_rather_than_crashing() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="nope")

    assert await ElevenLabsTTS(KEY, VOICE, client=responding(handle)).synth("hello") == b""


async def test_an_empty_line_is_never_synthesised() -> None:
    def handle(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        raise AssertionError("empty text should not be synthesised")

    assert await ElevenLabsTTS(KEY, VOICE, client=responding(handle)).synth("   ") == b""


async def test_no_tts_says_nothing_at_all() -> None:
    voice = NoTTS()
    assert await voice.synth("anything") == b""
    await voice.aclose()


# ------------------------------------------------------------------ macOS say


@pytest.fixture
def fake_say(tmp_path: Path) -> Path:
    """A stand-in for ``say`` that writes bytes where it is told to."""
    script = tmp_path / "say"
    script.write_text(
        "#!/bin/sh\n"
        'out=""\n'
        'while [ $# -gt 0 ]; do\n  case "$1" in\n'
        '    --output-file) out="$2"; shift 2 ;;\n'
        "    *) shift ;;\n"
        "  esac\ndone\n"
        'printf "FORM-AIFF" > "$out"\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


@pytest.fixture
def broken_say(tmp_path: Path) -> Path:
    """A ``say`` that fails, the way it does when a voice does not exist."""
    script = tmp_path / "broken-say"
    script.write_text("#!/bin/sh\necho 'Voice not found' >&2\nexit 1\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


async def test_say_renders_the_line_to_a_file_we_can_play(fake_say: Path) -> None:
    tts = MacSayTTS(command=str(fake_say))
    assert await tts.synth("come closer") == b"FORM-AIFF"
    assert tts.audio_format == "aiff"
    await tts.aclose()


async def test_say_passes_the_chosen_voice(fake_say: Path, tmp_path: Path) -> None:
    recorder = tmp_path / "recorder"
    recorder.write_text(
        "#!/bin/sh\n"
        f'echo "$@" > {tmp_path / "argv"}\n'
        'out=""\n'
        'while [ $# -gt 0 ]; do\n  case "$1" in\n'
        '    --output-file) out="$2"; shift 2 ;;\n'
        "    *) shift ;;\n"
        "  esac\ndone\n"
        'printf "FORM" > "$out"\n'
    )
    recorder.chmod(recorder.stat().st_mode | stat.S_IEXEC)

    await MacSayTTS(voice="Anna", command=str(recorder)).synth("hallo")
    argv = (tmp_path / "argv").read_text()
    assert "-v Anna" in argv
    assert "hallo" in argv


async def test_say_failing_leaves_her_silent(broken_say: Path) -> None:
    assert await MacSayTTS(command=str(broken_say)).synth("hello") == b""


async def test_say_never_renders_an_empty_line(fake_say: Path) -> None:
    assert await MacSayTTS(command=str(fake_say)).synth("  ") == b""


def test_say_without_say_is_refused_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gaia.conversation.tts.shutil.which", lambda _name: None)
    with pytest.raises(ValueError, match="`say`"):
        MacSayTTS()
    assert MacSayTTS.available() is False


async def test_say_leaves_no_temporary_files_behind(
    fake_say: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The directory it renders into is removed once the bytes are read out."""
    own = tmp_path / "tmp"
    own.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(own))
    assert await MacSayTTS(command=str(fake_say)).synth("hello") == b"FORM-AIFF"
    assert not list(own.iterdir())
