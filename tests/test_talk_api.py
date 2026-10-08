"""The /talk page, its status and the /talk/ws protocol, end to end over a TestClient.

The transcriber, the brain and the voice are the stand-ins from
``tests/test_web_voice.py``; everything between the socket and the bus is real.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from gaia.config import Settings
from gaia.conversation.tts import NoTTS
from gaia.main import create_app
from tests.test_web_voice import ONE_UTTERANCE, FakeBrain, FakeSTT, LoudTTS, silence


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "sphere_driver": "null",
        "projection_driver": "null",
        "heartbeat_enabled": False,
        "voice_enabled": False,
        "embedder": "hash",
        "chroma_dir": tmp_path / "chroma",
        "knowledge_dir": tmp_path / "knowledge",
        "data_dir": tmp_path / "data",
        "tool_secret": "test",
        "web_voice_enabled": True,
        "web_voice_tts": "none",
        "vad": "energy",
        "min_silence_s": 0.3,
        "stt": "whisper",
        "tts": "none",
        "web_playback_tail_s": 0.0,
        **overrides,
    }
    return Settings(_env_file=None, **values)


def fake_parts(app: Any, tts: Any = None) -> None:
    """Swap the manager's real transcriber, voice and brain for the stand-ins."""
    manager = app.state.web_voice
    manager.stt_factory = lambda _settings: FakeSTT()
    manager.tts_factory = lambda _settings: tts if tts is not None else NoTTS()
    manager.brain_factory = lambda deps, settings: FakeBrain(deps, settings, "I am here.")


@pytest.fixture
def app(tmp_path: Path) -> Any:
    app = create_app(make_settings(tmp_path))
    fake_parts(app)
    return app


@pytest.fixture
def client(app: Any):
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def disabled_client(tmp_path: Path):
    app = create_app(make_settings(tmp_path, web_voice_enabled=False))
    fake_parts(app)
    with TestClient(app) as test_client:
        yield test_client


# --------------------------------------------------------------------- helpers


def receive(ws: Any, timeout: float = 5.0) -> dict[str, Any]:
    """The next raw message from the server, or fail after ``timeout`` seconds."""

    async def _next() -> dict[str, Any]:
        with anyio.fail_after(timeout):
            return await ws._send_rx.receive()

    return ws.portal.call(_next)


def drain(ws: Any, until: Any, timeout: float = 10.0) -> list[dict[str, Any] | bytes]:
    """Collect messages (JSON as dicts, audio as bytes) until ``until(message)`` holds."""
    deadline = time.monotonic() + timeout
    seen: list[dict[str, Any] | bytes] = []
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            raise AssertionError(f"gave up waiting; saw {seen!r}")
        message = receive(ws, left)
        if message["type"] == "websocket.close":
            raise WebSocketDisconnect(code=message.get("code", 1000))
        item: dict[str, Any] | bytes
        if message.get("bytes") is not None:
            item = message["bytes"]
        else:
            item = json.loads(message["text"])
        seen.append(item)
        if isinstance(item, dict) and until(item):
            return seen


class Microphone:
    """Keeps streaming quiet frames like a browser, so the loop notices a reply has ended."""

    def __init__(self, ws: Any, interval_s: float = 0.02) -> None:
        self.ws = ws
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        frame = silence(1)[0]
        while not self._stop.wait(self.interval_s):
            try:
                self.ws.send_bytes(frame)
            except Exception:
                return

    def __enter__(self) -> Microphone:
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


def back_to_listening(ws: Any) -> list[dict[str, Any] | bytes]:
    """Messages up to the ``listening`` that follows a ``thinking``."""
    thought = False

    def done(message: dict[str, Any]) -> bool:
        nonlocal thought
        if message == {"type": "state", "state": "thinking"}:
            thought = True
        return thought and message == {"type": "state", "state": "listening"}

    return drain(ws, done)


def wait_until_free(client: TestClient, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if client.get("/talk/status").json()["sessions"] == 0:
            return
        time.sleep(0.02)
    raise AssertionError("the browser conversation never freed its slot")


def refused(client: TestClient, **kwargs: Any) -> tuple[dict[str, Any], int]:
    """Connect, read the ``busy`` message and the close code that follows it."""
    with client.websocket_connect("/talk/ws", **kwargs) as ws:
        busy = ws.receive_json()
        with pytest.raises(WebSocketDisconnect) as info:
            ws.receive_json()
    return busy, info.value.code


# ----------------------------------------------------------------------- pages


def test_the_talk_page_is_served_and_never_cached(client: TestClient) -> None:
    response = client.get("/talk")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "no-store" in response.headers["cache-control"]
    assert "/static/talk/talk.js" in response.text
    assert "<iframe" in response.text
    assert 'src="/sphere' in response.text
    assert 'src="/projection' in response.text


def test_the_talk_assets_speak_the_protocol(client: TestClient) -> None:
    script = client.get("/static/talk/talk.js")
    assert script.status_code == 200
    for needle in (
        "'/talk/ws'",
        "'audio_stop'",
        "getUserMedia",
        "/static/talk/mic-worklet.js",
        "/static/shared/feed.js",
    ):
        assert needle in script.text, needle
    worklet = client.get("/static/talk/mic-worklet.js")
    assert worklet.status_code == 200
    assert "registerProcessor('gaia-mic'" in worklet.text


def test_the_status_reports_a_free_slot(client: TestClient) -> None:
    status = client.get("/talk/status").json()
    assert status["enabled"] is True
    assert status["capacity"] == 1
    assert status["busy"] is False
    assert status["sessions"] == 0


def test_the_status_without_a_manager_is_off(app: Any) -> None:
    app.state.web_voice = None
    with TestClient(app) as test_client:
        status = test_client.get("/talk/status").json()
    assert status["enabled"] is False
    assert status["capacity"] == 0
    assert status["states"] == []


# ---------------------------------------------------------------------- socket


def test_a_disabled_server_says_so_and_closes(disabled_client: TestClient) -> None:
    busy, code = refused(disabled_client)
    assert busy["type"] == "busy"
    assert busy["reason"] == "disabled"
    assert "GAIA_WEB_VOICE_ENABLED" in busy["message"]
    assert code == 4000


def test_a_whole_conversation_over_the_socket(client: TestClient, tmp_path: Path) -> None:
    with client.websocket_connect("/talk/ws") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
        assert hello["sample_rate"] == 16000
        assert hello["tts"] == "none"

        ws.send_json({"type": "ping"})
        assert drain(ws, lambda m: m["type"] == "pong")[-1] == {"type": "pong"}

        ws.send_bytes(b"".join(ONE_UTTERANCE))
        with Microphone(ws):
            seen = back_to_listening(ws)
        states = [m["state"] for m in seen if isinstance(m, dict) and m["type"] == "state"]
        assert "thinking" in states

        ws.send_json({"type": "stop"})
        rest = drain(ws, lambda m: m["type"] == "bye")
        assert rest[-1] == {"type": "bye", "reason": "stopped"}
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()

    wait_until_free(client)
    kinds = {event["type"] for event in client.get("/events?n=500").json()["events"]}
    assert {"user_utterance", "agent_utterance", "conversation_ended"} <= kinds
    written = sorted((tmp_path / "knowledge" / "conversations").glob("*-web.md"))
    assert len(written) == 1


def test_a_spoken_reply_streams_audio_to_the_browser(app: Any) -> None:
    fake_parts(app, tts=LoudTTS())
    with TestClient(app) as client, client.websocket_connect("/talk/ws") as ws:
        assert ws.receive_json()["type"] == "hello"
        ws.send_bytes(b"".join(ONE_UTTERANCE))
        with Microphone(ws):
            seen = back_to_listening(ws)

        assert {"type": "audio_start"} in seen
        assert {"type": "audio_end"} in seen
        start = seen.index({"type": "audio_start"})
        end = seen.index({"type": "audio_end"})
        assert any(isinstance(item, bytes) for item in seen[start:end])

        ws.send_json({"type": "stop"})
        assert drain(ws, lambda m: m["type"] == "bye")[-1]["reason"] == "stopped"


def test_a_second_browser_is_turned_away_until_the_first_leaves(client: TestClient) -> None:
    with client.websocket_connect("/talk/ws") as first:
        assert first.receive_json()["type"] == "hello"
        busy, code = refused(client)
        assert busy["reason"] == "occupied"
        assert code == 4001
        assert client.get("/talk/status").json()["busy"] is True

    wait_until_free(client)
    with client.websocket_connect("/talk/ws") as again:
        assert again.receive_json()["type"] == "hello"


class DomeVoice:
    running = True

    def status(self) -> dict[str, Any]:
        return {}

    async def stop(self) -> None: ...


def test_the_dome_voice_has_priority(client: TestClient) -> None:
    client.app.state.runtime.voice = DomeVoice()  # type: ignore[attr-defined]
    busy, code = refused(client)
    assert busy["reason"] == "dome_voice_active"
    assert code == 4001
    assert client.get("/talk/status").json()["dome_voice_active"] is True


def test_a_cross_site_handshake_is_refused(client: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect) as info:
        with client.websocket_connect("/talk/ws", headers={"Sec-Fetch-Site": "cross-site"}):
            pass
    assert info.value.code == 1008
    assert client.get("/talk/status").json()["sessions"] == 0


def test_a_server_shutdown_ends_the_conversation(client: TestClient) -> None:
    with client.websocket_connect("/talk/ws") as ws:
        assert ws.receive_json()["type"] == "hello"
        client.app.state.stopping = True  # type: ignore[attr-defined]
        bye = drain(ws, lambda m: m["type"] == "bye")[-1]
        assert bye == {"type": "bye", "reason": "server_shutdown"}
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_the_runtime_stops_every_browser_conversation(app: Any) -> None:
    with TestClient(app) as client:
        assert client.get("/talk/status").json()["sessions"] == 0
    stopped: list[str] = []

    async def stop_all(reason: str = "server_shutdown") -> None:
        stopped.append(reason)

    app.state.runtime.web_voice = SimpleNamespace(stop_all=stop_all)
    anyio.run(app.state.runtime.stop)
    assert stopped == ["server_shutdown"]
