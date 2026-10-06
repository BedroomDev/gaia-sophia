"""Health, heartbeat and event endpoints — all read-only, no secret required."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gaia import __version__
from gaia.config import Settings
from gaia.main import create_app


@pytest.fixture
def client(tmp_path: Path):
    app = create_app(
        Settings(
            sphere_driver="null",
            projection_driver="null",
            heartbeat_enabled=False,
            embedder="hash",
            chroma_dir=tmp_path / "chroma",
            knowledge_dir=tmp_path / "knowledge",
            scenes_dir="scenes",
            tool_secret="test",
        )
    )
    with TestClient(app) as test_client:
        yield test_client


def test_healthz_is_a_bare_liveness_probe(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_health_reports_devices_and_scene(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["version"] == __version__
    assert body["devices"]["sphere"]["driver"] == "null"
    assert body["devices"]["projection"]["ok"] is True
    assert body["scene"]["scene"] == "idle"


def test_health_reports_the_knowledge_size(client: TestClient) -> None:
    knowledge = client.get("/health").json()["knowledge"]
    assert knowledge is None or isinstance(knowledge["chunks"], int)


def test_heartbeat_returns_vitals_or_null(client: TestClient) -> None:
    response = client.get("/heartbeat")
    assert response.status_code == 200
    body = response.json()
    assert body is None or isinstance(body, dict)


def test_events_lists_the_startup_scene_change(client: TestClient) -> None:
    response = client.get("/events")
    assert response.status_code == 200
    events = response.json()["events"]
    assert any(event["type"] == "scene_changed" for event in events)


def test_events_respects_n(client: TestClient) -> None:
    client.post("/tools/set_scene", json={"scene": "heart"}, headers={"X-Gaia-Tool-Secret": "test"})
    response = client.get("/events", params={"n": 1})
    assert response.status_code == 200
    assert len(response.json()["events"]) == 1


def test_wled_without_a_host_falls_back_to_null(tmp_path: Path) -> None:
    app = create_app(
        Settings(
            sphere_driver="wled",
            wled_host="",
            projection_driver="null",
            heartbeat_enabled=False,
            embedder="hash",
            chroma_dir=tmp_path / "chroma",
            knowledge_dir=tmp_path / "knowledge",
            scenes_dir="scenes",
            tool_secret="test",
        )
    )
    assert app.state.devices.sphere.driver == "null"
