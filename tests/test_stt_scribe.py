"""Scribe v2 in production: raw PCM, no audio-event tags, same confidence source."""

from __future__ import annotations

import httpx

from gaia.config import Settings
from gaia.conversation.stt import ElevenLabsSTT, Transcript, WhisperSTT, build_stt

KEY = "xi-test"
PCM = b"\x01\x02" * 800


def responding(captured: list[httpx.Request], payload: dict | None = None) -> httpx.AsyncClient:
    def handle(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=payload or {"text": "hello", "language_probability": 0.9})

    return httpx.AsyncClient(transport=httpx.MockTransport(handle))


def settings(**kwargs: object) -> Settings:
    return Settings(_env_file=None, stt="elevenlabs", elevenlabs_api_key=KEY, **kwargs)  # type: ignore[arg-type]


async def test_build_stt_sends_scribe_v2_raw_pcm_without_tags() -> None:
    seen: list[httpx.Request] = []
    stt = build_stt(settings(), client=responding(seen))
    heard = await stt.transcribe(PCM)
    body = seen[0].content
    assert b"scribe_v2" in body
    assert b"pcm_s16le_16" in body
    assert b"tag_audio_events" in body
    assert b"language_code" not in body
    assert PCM in body
    assert b"RIFF" not in body
    assert heard == Transcript(text="hello", confidence=0.9)


async def test_class_defaults_still_send_wav() -> None:
    seen: list[httpx.Request] = []
    await ElevenLabsSTT(KEY, client=responding(seen)).transcribe(PCM)
    body = seen[0].content
    assert b"RIFF" in body
    assert b"pcm_s16le_16" not in body
    assert b"tag_audio_events" not in body
    assert b"scribe_v1" in body


async def test_raw_pcm_needs_16k() -> None:
    seen: list[httpx.Request] = []
    stt = ElevenLabsSTT(KEY, client=responding(seen), sample_rate=8000, raw_pcm=True)
    await stt.transcribe(PCM)
    assert b"RIFF" in seen[0].content
    assert b"pcm_s16le_16" not in seen[0].content


async def test_confidence_comes_from_language_probability() -> None:
    seen: list[httpx.Request] = []
    payload = {"text": "x", "language_probability": 0.31}
    stt = build_stt(settings(), client=responding(seen, payload))
    assert (await stt.transcribe(PCM)).confidence == 0.31


def test_speculative_flags() -> None:
    assert ElevenLabsSTT.speculative_ok is True
    assert WhisperSTT.speculative_ok is False


async def test_warm_swallows_errors_and_heads() -> None:
    seen: list[httpx.Request] = []
    client = responding(seen)
    stt = ElevenLabsSTT(KEY, client=client)
    await stt.warm()
    assert seen[0].method == "HEAD"

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    await ElevenLabsSTT(KEY, client=httpx.AsyncClient(transport=httpx.MockTransport(boom))).warm()
