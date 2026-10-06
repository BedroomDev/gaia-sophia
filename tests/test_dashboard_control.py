"""The dashboard's own scene/sphere/voice controls: no tool secret, behind the login."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import socket
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from gaia.config import Settings
from gaia.main import GaiaServer, create_app, server_config

TOOL_SECRET = "s3cret-not-default"
USER = "gaia"
PASSWORD = "open-sesame"
AUTH = {"Authorization": "Basic " + base64.b64encode(f"{USER}:{PASSWORD}".encode()).decode()}
JSON = {"Content-Type": "application/json"}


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
        "query_translation": False,
        "tool_secret": TOOL_SECRET,
        "basic_auth_user": USER,
        "basic_auth_password": PASSWORD,
        **overrides,
    }
    return Settings(_env_file=None, **values)


@pytest.fixture
def client(tmp_path: Path):
    with TestClient(create_app(make_settings(tmp_path))) as test_client:
        yield test_client


def post(client: TestClient, path: str, body: dict[str, Any], **headers: str) -> httpx.Response:
    return client.post(
        f"/dashboard/control/{path}",
        content=json.dumps(body),
        headers={**AUTH, **JSON, **headers},
    )


def last_event(client: TestClient, kind: str) -> dict[str, Any]:
    events = client.get("/events", headers=AUTH).json()["events"]
    matching = [event for event in events if event["type"] == kind]
    assert matching, f"no {kind} event"
    return matching[-1]["data"]


def test_every_scene_can_be_set_without_a_tool_secret(client: TestClient) -> None:
    scenes = [s["name"] for s in client.get("/dashboard/config", headers=AUTH).json()["scenes"]]
    assert len(scenes) == 6
    for name in scenes:
        response = post(client, "set_scene", {"scene": name, "transition_seconds": 2})
        assert response.status_code == 200, response.text
        assert response.json()["scene"] == name
        assert last_event(client, "scene_changed")["scene"] == name
        assert client.get("/health", headers=AUTH).json()["scene"]["scene"] == name


def test_set_scene_reports_the_tool_use(client: TestClient) -> None:
    post(client, "set_scene", {"scene": "ocean"})
    assert last_event(client, "tool_used")["tool"] == "set_scene"


@pytest.mark.parametrize(
    ("body", "field", "expected"),
    [
        ({"color": "#ff3366"}, "color", "#ff3366"),
        ({"effect": "sparkle"}, "effect", "sparkle"),
        ({"brightness": 0.6}, "brightness", 0.6),
    ],
)
def test_the_sphere_can_be_nudged(
    client: TestClient, body: dict[str, Any], field: str, expected: Any
) -> None:
    response = post(client, "set_sphere", body)
    assert response.status_code == 200, response.text
    assert last_event(client, "sphere_changed")["sphere"][field] == expected


def test_an_unknown_scene_is_404(client: TestClient) -> None:
    response = post(client, "set_scene", {"scene": "nowhere"})
    assert response.status_code == 404
    assert "fire" in response.json()["available"]


def test_voice_status(client: TestClient) -> None:
    response = post(client, "voice", {"action": "status"})
    assert response.status_code == 200
    assert response.json()["running"] is False


def test_cross_site_requests_are_refused(client: TestClient) -> None:
    refused = post(client, "set_scene", {"scene": "fire"}, **{"Sec-Fetch-Site": "cross-site"})
    assert refused.status_code == 403
    assert refused.json()["detail"] == "Cross-site control requests are not allowed"

    allowed = post(client, "set_scene", {"scene": "fire"}, **{"Sec-Fetch-Site": "same-origin"})
    assert allowed.status_code == 200


def test_without_a_password_the_controls_are_open(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path, basic_auth_password=""))
    with TestClient(app) as open_client:
        response = open_client.post("/dashboard/control/set_scene", json={"scene": "fire"})
        assert response.status_code == 200
        assert response.json()["scene"] == "fire"


# ── Real uvicorn on 127.0.0.1: the live feed sees what the dashboard does ──────


class QuietServer(GaiaServer):
    """A ``GaiaServer`` that leaves the test process's signal handlers alone."""

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def next_event(lines: AsyncIterator[str], kind: str, timeout: float = 5.0) -> dict[str, Any]:
    """Read SSE lines until ``event: <kind>`` and return its parsed ``data:``."""
    deadline = time.monotonic() + timeout
    waiting = False
    while True:
        remaining = deadline - time.monotonic()
        assert remaining > 0, f"no {kind} event within {timeout}s"
        line = await asyncio.wait_for(anext(lines), timeout=remaining)
        if line.startswith("event: "):
            waiting = line == f"event: {kind}"
        elif waiting and line.startswith("data: "):
            return json.loads(line[len("data: ") :])


async def test_the_live_stream_sees_the_dashboard_controls(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, host="127.0.0.1", port=free_port(), log_level="WARNING")
    app = create_app(settings)
    server = QuietServer(server_config(app, settings))
    serving = asyncio.create_task(server.serve())
    base = f"http://127.0.0.1:{settings.port}"
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline, "server never started"
            assert not serving.done(), "server exited during startup"
            await asyncio.sleep(0.05)

        async with httpx.AsyncClient(base_url=base, timeout=10) as anonymous:
            refused = await anonymous.get("/heartbeat/stream")
            assert refused.status_code == 401

        async with (
            httpx.AsyncClient(base_url=base, timeout=10, headers=AUTH) as listener,
            listener.stream("GET", "/heartbeat/stream") as stream,
            httpx.AsyncClient(base_url=base, timeout=10, headers={**AUTH, **JSON}) as dashboard,
        ):
            assert stream.status_code == 200
            lines = stream.aiter_lines()
            first = await asyncio.wait_for(anext(lines), timeout=5)
            assert first.startswith("event: vitals")

            scene = await dashboard.post(
                "/dashboard/control/set_scene",
                content=json.dumps({"scene": "fire", "transition_seconds": 2}),
            )
            assert scene.status_code == 200, scene.text
            assert (await next_event(lines, "scene_changed"))["scene"] == "fire"

            sphere = await dashboard.post(
                "/dashboard/control/set_sphere", content=json.dumps({"effect": "sparkle"})
            )
            assert sphere.status_code == 200, sphere.text
            assert (await next_event(lines, "sphere_changed"))["sphere"]["effect"] == "sparkle"
    finally:
        server.should_exit = True
        app.state.stopping = True
        try:
            await asyncio.wait_for(asyncio.shield(serving), timeout=5)
        finally:
            if not serving.done():
                server.force_exit = True
                await asyncio.wait({serving}, timeout=5)
