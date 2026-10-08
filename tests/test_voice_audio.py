"""Hearing, at the level of samples: the VAD, the segmenter and the plumbing.

Nothing here opens a device — the PCM is generated, and :mod:`sounddevice` is
only ever imported inside the functions that genuinely need hardware, so the
whole file runs on a machine with no sound card at all.
"""

from __future__ import annotations

import asyncio
import io
import math
import wave

import pytest

from gaia.conversation import audio
from gaia.conversation.audio import (
    FRAME_BYTES,
    FRAME_SAMPLES,
    MIN_SPEECH_RATIO,
    SAMPLE_RATE,
    EnergyVAD,
    NoiseGateVAD,
    Player,
    Segmenter,
    build_vad,
    duration_s,
    format_devices,
    frames_of,
    list_devices,
    peak,
    resolve_device,
    rms,
    wav_bytes,
)


def silence(frames: int = 1) -> list[bytes]:
    """``frames`` frames of nothing at all."""
    return [b"\x00" * FRAME_BYTES for _ in range(frames)]


def tone(frames: int = 1, amplitude: int = 8000, hz: float = 440.0) -> list[bytes]:
    """``frames`` frames of a sine wave loud enough to count as speech."""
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


# ------------------------------------------------------------------------ vad


def test_energy_vad_hears_a_tone_and_not_silence() -> None:
    vad = EnergyVAD()
    assert vad.is_speech(tone()[0])
    assert not vad.is_speech(silence()[0])


def test_energy_vad_raises_its_floor_in_a_noisy_room() -> None:
    vad = EnergyVAD()
    quiet_hiss = tone(1, amplitude=200)[0]
    for _ in range(500):
        vad.is_speech(quiet_hiss)
    assert vad.floor > vad.min_floor
    assert not vad.is_speech(quiet_hiss)
    assert vad.is_speech(tone(1, amplitude=12000)[0])


def test_an_empty_frame_is_silence() -> None:
    assert rms(b"") == 0.0
    assert not EnergyVAD().is_speech(b"")


def test_build_vad_falls_back_to_energy_when_asked() -> None:
    assert isinstance(build_vad("energy"), EnergyVAD)


def test_build_vad_auto_returns_something_that_hears() -> None:
    """Whichever detector is available, a loud tone has to register as speech."""
    assert build_vad("auto").is_speech(tone()[0])


class HearsVoiceEverywhere:
    """WebRTC in a café: the chatter at the other tables is voice, too."""

    def is_speech(self, frame: bytes) -> bool:
        return rms(frame) > 0


def test_the_noise_gate_only_passes_voice_above_the_room() -> None:
    gate = NoiseGateVAD(HearsVoiceEverywhere(), margin_db=9.0)
    chatter = tone(1, amplitude=1500)[0]

    assert not any(gate.is_speech(chatter) for _ in range(50))
    assert gate.is_speech(tone(1, amplitude=12000)[0])
    assert not gate.is_speech(silence()[0])


def test_a_cafe_no_longer_keeps_an_utterance_open() -> None:
    """Chatter, a sentence at the microphone, chatter: the sentence still ends."""
    frames = [*tone(30, amplitude=1500), *tone(30, amplitude=12000), *tone(60, amplitude=1500)]
    open_ended = Segmenter(HearsVoiceEverywhere(), min_silence_s=0.3, min_speech_s=0.3)
    gated = Segmenter(
        NoiseGateVAD(HearsVoiceEverywhere(), margin_db=9.0), min_silence_s=0.3, min_speech_s=0.3
    )

    assert [u for u in map(open_ended.feed, frames) if u] == []
    assert open_ended.speaking
    utterances = [u for u in map(gated.feed, frames) if u]
    assert len(utterances) == 1
    assert not gated.speaking


def test_a_quiet_speaker_keeps_the_floor_at_the_room() -> None:
    """Three seconds of voice 12 dB above the chatter, with pauses for breath.

    The pauses every ~400 ms drop to the room's level; however long the
    visitor talks, the floor stays there and her voice keeps passing.
    """
    gate = NoiseGateVAD(HearsVoiceEverywhere(), margin_db=9.0)
    room = 1500
    voice = int(room * 10 ** (12 / 20))
    for frame in tone(67, amplitude=room):
        gate.is_speech(frame)

    voiced = passed = 0
    for index, frame in enumerate(tone(100, amplitude=voice)):
        if index % 13 >= 11:  # two frames of room every 13, about every 400 ms
            gate.is_speech(tone(1, amplitude=room)[0])
            continue
        voiced += 1
        passed += gate.is_speech(frame)

    assert passed > 0.9 * voiced
    assert gate.floor is not None and gate.floor < rms(tone(1, amplitude=room)[0]) * 1.1


def test_voice_right_after_the_first_quiet_frames_counts_at_once() -> None:
    gate = NoiseGateVAD(HearsVoiceEverywhere(), margin_db=9.0)
    for frame in tone(5, amplitude=28):  # RMS around 20: the browser's quiet start
        assert not gate.is_speech(frame)

    loud = int(28 * 10 ** (20 / 20))
    assert gate.is_speech(tone(1, amplitude=loud)[0])


def test_build_vad_wraps_in_a_noise_gate_only_when_asked() -> None:
    assert isinstance(build_vad("energy"), EnergyVAD)
    gated = build_vad("energy", noise_gate_db=9.0)
    assert isinstance(gated, NoiseGateVAD)
    assert isinstance(gated.vad, EnergyVAD)


def test_peak_is_the_loudest_sample() -> None:
    assert peak(silence()[0]) == 0
    assert 7900 < peak(tone(1, amplitude=8000)[0]) <= 8000
    assert peak(b"") == 0
    assert peak(b"\x00\x80") == 32768
    assert peak(b"\x10\x00\x7f") == 16


def test_naming_a_missing_vad_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_webrtc(*_args: object, **_kwargs: object) -> object:
        raise ImportError("no wheels here")

    monkeypatch.setattr(audio, "WebrtcVAD", no_webrtc)
    assert isinstance(build_vad("auto"), EnergyVAD)
    with pytest.raises(RuntimeError, match="webrtcvad"):
        build_vad("webrtc")


# ------------------------------------------------------------------ segmenter


def segmenter(**overrides: float) -> Segmenter:
    defaults = {"min_silence_s": 0.3, "max_utterance_s": 5.0, "min_speech_s": 0.3}
    return Segmenter(EnergyVAD(), **{**defaults, **overrides})  # type: ignore[arg-type]


def collect(cutter: Segmenter, frames: list[bytes]) -> list[bytes]:
    """Feed every frame and gather whatever utterances came out."""
    return [found for frame in frames if (found := cutter.feed(frame)) is not None]


def test_speech_between_silences_becomes_one_utterance() -> None:
    cutter = segmenter()
    found = collect(cutter, [*silence(10), *tone(20), *silence(15)])

    assert len(found) == 1
    assert duration_s(found[0]) == pytest.approx(38 * 0.03, abs=0.02)
    assert not cutter.speaking


def test_two_sentences_become_two_utterances() -> None:
    frames = [*silence(5), *tone(20), *silence(15), *tone(20), *silence(15)]
    assert len(collect(segmenter(), frames)) == 2


def test_a_cough_is_not_an_utterance() -> None:
    assert collect(segmenter(), [*silence(5), *tone(3), *silence(15)]) == []


def test_a_long_talker_is_cut_off_at_the_cap() -> None:
    found = collect(segmenter(max_utterance_s=0.3), tone(40))
    assert found
    assert duration_s(found[0]) <= 0.31


def test_the_first_syllable_survives_the_preroll() -> None:
    """The frames before the VAD woke up are kept, so nothing is clipped."""
    cutter = segmenter()
    found = collect(cutter, [*silence(20), *tone(20), *silence(15)])
    assert len(found[0]) > 20 * FRAME_BYTES


def test_music_blips_never_add_up_to_an_utterance() -> None:
    """Half a second of voiced frames, but scattered — that is a room, not a visitor."""
    blips: list[bytes] = []
    for _ in range(18):
        blips += tone(1)
        blips += silence(3)
    found = collect(segmenter(), [*silence(5), *blips, *silence(15)])

    assert found == []


def test_sustained_speech_still_gets_through() -> None:
    """The same amount of voice, said in one breath, is an utterance."""
    found = collect(segmenter(), [*silence(5), *tone(18), *silence(15)])

    assert len(found) == 1


def test_a_pause_for_breath_does_not_cost_the_utterance() -> None:
    """Real speech has gaps in it; the ratio has to survive them."""
    frames = [*silence(5), *tone(10), *silence(2), *tone(10), *silence(15)]
    found = collect(segmenter(), frames)

    assert len(found) == 1


def test_the_ratio_is_measured_between_the_first_and_last_voiced_frame() -> None:
    """Neither the pre-roll nor the silence that closed the segment counts against it."""
    found = collect(segmenter(min_silence_s=0.9), [*silence(8), *tone(12), *silence(40)])

    assert len(found) == 1


def test_the_ratio_can_be_turned_off() -> None:
    blips: list[bytes] = []
    for _ in range(18):
        blips += tone(1)
        blips += silence(3)
    found = collect(segmenter(min_speech_ratio=0.0), [*silence(5), *blips, *silence(15)])

    assert len(found) == 1
    assert MIN_SPEECH_RATIO > 0.5


def test_the_segmenter_knows_while_somebody_is_speaking() -> None:
    cutter = segmenter()
    for frame in [*silence(3), *tone(5)]:
        cutter.feed(frame)
    assert cutter.speaking
    cutter.reset()
    assert not cutter.speaking


def test_frames_of_drops_the_ragged_tail() -> None:
    assert len(frames_of(b"\x00" * (FRAME_BYTES * 3 + 7))) == 3


# ------------------------------------------------------------------------ wav


def test_pcm_is_wrapped_in_a_readable_wav() -> None:
    pcm = b"".join(tone(5))
    with wave.open(io.BytesIO(wav_bytes(pcm)), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == SAMPLE_RATE
        assert handle.readframes(handle.getnframes()) == pcm


def test_a_wav_header_costs_forty_four_bytes() -> None:
    pcm = b"\x00" * 320
    assert len(wav_bytes(pcm)) == len(pcm) + 44


def test_duration_counts_seconds_not_bytes() -> None:
    assert duration_s(b"\x00" * (SAMPLE_RATE * 2)) == pytest.approx(1.0)


# --------------------------------------------------------------------- devices


DEVICES = [
    {
        "index": 0,
        "name": "MacBook Pro Microphone",
        "input": True,
        "output": False,
        "channels_in": 1,
        "channels_out": 0,
        "sample_rate": 48000.0,
        "default_input": True,
        "default_output": False,
    },
    {
        "index": 1,
        "name": "Scarlett 2i2 USB",
        "input": True,
        "output": True,
        "channels_in": 2,
        "channels_out": 2,
        "sample_rate": 48000.0,
        "default_input": False,
        "default_output": True,
    },
]


@pytest.fixture
def devices(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    monkeypatch.setattr(audio, "list_devices", lambda: DEVICES)
    return DEVICES


def test_an_empty_spec_means_the_system_default(devices: list[dict[str, object]]) -> None:
    assert resolve_device("", "input") is None
    assert resolve_device("   ", "output") is None


def test_a_device_can_be_named_by_index(devices: list[dict[str, object]]) -> None:
    assert resolve_device("1", "input") == 1


def test_a_device_can_be_named_by_part_of_its_name(devices: list[dict[str, object]]) -> None:
    assert resolve_device("scarlett", "input") == 1
    assert resolve_device("MacBook", "input") == 0


def test_an_output_only_match_is_not_used_as_a_microphone(
    devices: list[dict[str, object]],
) -> None:
    assert resolve_device("MacBook", "output") is None


def test_an_unknown_name_falls_back_to_the_default(devices: list[dict[str, object]]) -> None:
    assert resolve_device("no such thing", "input") is None


def test_the_device_table_names_every_device(devices: list[dict[str, object]]) -> None:
    table = format_devices(DEVICES)
    assert "Scarlett 2i2 USB" in table
    assert "MacBook Pro Microphone" in table


def test_the_device_table_says_so_when_there_is_nothing() -> None:
    assert format_devices([]) == "No audio devices found."


def test_listing_devices_never_raises() -> None:
    """Whatever this machine has, asking about it must not blow up."""
    assert isinstance(list_devices(), list)


# ---------------------------------------------------------------------- player


async def test_the_player_ignores_empty_audio() -> None:
    await Player().play(b"", "pcm")


async def test_stopping_kills_the_playback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Barge-in: the subprocess is killed, and ``play`` returns straight away."""
    player = Player()
    monkeypatch.setattr(Player, "_player_command", lambda self: ["/bin/sh", "-c", "sleep 30 #"])

    playing = asyncio.create_task(player.play(b"pretend-audio", "aiff"))
    while player._process is None:
        await asyncio.sleep(0.01)

    await player.stop()
    await asyncio.wait_for(playing, timeout=5)
    assert player._process is None


async def test_with_no_player_installed_she_simply_stays_quiet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Player, "_player_command", lambda self: None)
    await Player().play(b"pretend-audio", "aiff")
