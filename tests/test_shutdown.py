"""Shutting down cleanly: open SSE streams must not hold the server (and the mic) open.

A real uvicorn server runs on a free port on 127.0.0.1 with voice and heartbeat
off; nothing touches audio hardware or the network beyond loopback.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import socket
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from gaia import main as gaia_main
from gaia.config import Settings
from gaia.main import PID_FILE, GaiaServer, create_app, server_config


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
        "scenes_dir": "scenes",
        "host": "127.0.0.1",
        "log_level": "WARNING",
        **overrides,
    }
    return Settings(_env_file=None, **values)


class QuietServer(GaiaServer):
    """A ``GaiaServer`` that leaves the test process's signal handlers alone.

    uvicorn re-raises every signal ``handle_exit`` saw once ``serve()`` ends,
    which would deliver a real SIGTERM to pytest.
    """

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_create_app_starts_not_stopping(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path))
    assert app.state.stopping is False


def test_handle_exit_marks_the_app_as_stopping(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path))
    server = GaiaServer(server_config(app, make_settings(tmp_path)))

    server.handle_exit(signal.SIGTERM, None)

    assert app.state.stopping is True
    assert server.should_exit is True


@pytest.mark.parametrize(("grace", "expected"), [(3.0, 3), (2.6, 3), (1.2, 1)])
def test_the_graceful_timeout_comes_from_the_settings(
    tmp_path: Path, grace: float, expected: int
) -> None:
    settings = make_settings(tmp_path, shutdown_grace_s=grace)
    config = server_config(create_app(settings), settings)
    assert config.timeout_graceful_shutdown == expected


async def test_an_open_event_stream_does_not_hold_the_shutdown(tmp_path: Path) -> None:
    """A dashboard tab left open used to keep the old server alive indefinitely."""
    # A long grace: if the stream ignored ``stopping``, the shutdown would hang.
    settings = make_settings(tmp_path, port=free_port(), shutdown_grace_s=30.0)
    app = create_app(settings)
    server = QuietServer(server_config(app, settings))
    serving = asyncio.create_task(server.serve())
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline, "server never started"
            assert not serving.done(), "server exited during startup"
            await asyncio.sleep(0.05)

        url = f"http://127.0.0.1:{settings.port}/heartbeat/stream"
        async with (
            httpx.AsyncClient(timeout=10) as client,
            client.stream("GET", url) as response,
        ):
            assert response.status_code == 200
            lines = response.aiter_lines()
            first = await asyncio.wait_for(anext(lines), timeout=5)
            assert first.startswith("event: vitals")

            begun = time.monotonic()
            server.handle_exit(signal.SIGTERM, None)
            await asyncio.wait_for(asyncio.shield(serving), timeout=5)
            elapsed = time.monotonic() - begun
    finally:
        if not serving.done():
            server.force_exit = True
            server.should_exit = True
            await asyncio.wait({serving}, timeout=5)

    # The stream ends on its own within half a second, long before the grace runs out.
    assert elapsed < 2.0, f"shutdown took {elapsed:.2f}s with an open SSE stream"


async def test_the_stream_ends_when_the_app_is_stopping(tmp_path: Path) -> None:
    """The SSE generator itself notices ``app.state.stopping`` within ~0.5 s."""
    from starlette.requests import Request

    from gaia.api.heartbeat import _events

    app = create_app(make_settings(tmp_path))

    async def receive() -> dict[str, Any]:
        await asyncio.Event().wait()  # the client never disconnects
        return {"type": "http.disconnect"}  # pragma: no cover

    request = Request({"type": "http", "app": app, "headers": []}, receive)
    stream = _events(request)
    first = await asyncio.wait_for(anext(stream), timeout=2)
    assert first.startswith("event: vitals")

    app.state.stopping = True
    begun = time.monotonic()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(stream), timeout=2)
    assert time.monotonic() - begun < 1.0


def test_run_writes_and_removes_the_pid_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = make_settings(tmp_path, tool_secret="change-me")
    pid_path = settings.data_dir / PID_FILE
    seen: list[str] = []

    def fake_run(self: GaiaServer, sockets: Any = None) -> None:
        seen.append(pid_path.read_text().strip())

    monkeypatch.setattr(gaia_main, "get_settings", lambda: settings)
    monkeypatch.setattr(gaia_main, "configure_logging", lambda level: None)
    monkeypatch.setattr(GaiaServer, "run", fake_run)
    caplog.set_level(logging.WARNING, logger="gaia.main")

    gaia_main.run()

    assert seen == [str(os.getpid())]
    assert not pid_path.exists()
    assert "GAIA_TOOL_SECRET" in caplog.text


def test_run_removes_the_pid_file_even_when_the_server_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = make_settings(tmp_path, tool_secret="a-real-secret")
    pid_path = settings.data_dir / PID_FILE

    def broken_run(self: GaiaServer, sockets: Any = None) -> None:
        raise RuntimeError("port in use")

    monkeypatch.setattr(gaia_main, "get_settings", lambda: settings)
    monkeypatch.setattr(gaia_main, "configure_logging", lambda level: None)
    monkeypatch.setattr(GaiaServer, "run", broken_run)
    caplog.set_level(logging.WARNING, logger="gaia.main")

    with pytest.raises(RuntimeError):
        gaia_main.run()

    assert not pid_path.exists()
    assert "GAIA_TOOL_SECRET" not in caplog.text
