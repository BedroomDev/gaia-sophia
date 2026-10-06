"""Streaming TTS: one sentence in, PCM chunks out, over a mocked transport."""

from __future__ import annotations

import json

import httpx
import pytest

from gaia.conversation.tts import ElevenLabsTTS, StreamingTTS, TTSStreamError

KEY = "key"
VOICE = "voice123"


def make(handler) -> ElevenLabsTTS:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return ElevenLabsTTS(KEY, VOICE, client=client)


async def collect(tts: ElevenLabsTTS, *args: str) -> list[bytes]:
    return [chunk async for chunk in tts.stream(*args)]


async def test_request_shape() -> None:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"\x01\x02")

    tts = make(handle)
    await collect(tts, "come closer")
    request = seen[0]
    assert request.url.path.endswith(f"/{VOICE}/stream")
    assert request.url.params["output_format"] == "pcm_16000"
    assert "optimize_streaming_latency" not in request.url.params
    assert request.headers["xi-api-key"] == KEY
    body = json.loads(request.content)
    assert body["text"] == "come closer"
    assert "optimize_streaming_latency" not in body
    assert "previous_text" not in body
    await tts.aclose()


async def test_previous_text_is_sent_and_trimmed() -> None:
    bodies: list[dict] = []

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, content=b"\x01\x02")

    tts = make(handle)
    await collect(tts, "next", "x" * 500)
    assert bodies[0]["previous_text"] == "x" * 300


async def test_chunks_arrive_in_order() -> None:
    async def body():
        for part in (b"\x01\x02", b"", b"\x03\x04", b"\x05\x06"):
            yield part

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body())

    assert await collect(make(handle), "hello") == [b"\x01\x02", b"\x03\x04", b"\x05\x06"]


async def test_unauthorised_raises_stream_error() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "nope"})

    with pytest.raises(TTSStreamError, match="status 401"):
        await collect(make(handle), "hello")


async def test_empty_text_sends_no_request() -> None:
    calls: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, content=b"\x01\x02")

    assert await collect(make(handle), "   ") == []
    assert calls == []


async def test_warm_swallows_errors() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    await make(handle).warm()


async def test_warm_sends_head() -> None:
    methods: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        return httpx.Response(200)

    await make(handle).warm()
    assert methods == ["HEAD"]


def test_streaming_protocol() -> None:
    assert isinstance(ElevenLabsTTS(KEY, VOICE), StreamingTTS)
