"""The ElevenLabs server tools, exercised end-to-end against null devices."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gaia.config import Settings
from gaia.main import create_app

SECRET = "test"
AUTH = {"X-Gaia-Tool-Secret": SECRET}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        sphere_driver="null",
        projection_driver="null",
        heartbeat_enabled=False,
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
        knowledge_dir=tmp_path / "knowledge",
        scenes_dir="scenes",
        query_translation=False,
        tool_secret=SECRET,
    )


@pytest.fixture
def client(settings: Settings):
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def sphere_device(client: TestClient):
    return client.app.state.devices.sphere


def test_missing_secret_is_unauthorized(client: TestClient) -> None:
    response = client.post("/tools/list_scenes")
    assert response.status_code == 401


def test_wrong_secret_is_unauthorized(client: TestClient) -> None:
    response = client.post("/tools/list_scenes", headers={"X-Gaia-Tool-Secret": "nope"})
    assert response.status_code == 401


def test_set_scene_applies_to_the_sphere(client: TestClient) -> None:
    response = client.post("/tools/set_scene", json={"scene": "fire"}, headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["scene"] == "fire"
    assert body["description"]
    assert body["sphere"]["effect"] == "fire"
    assert body["projection"]["cue"] == "fire"

    last = sphere_device(client).last_state
    assert last is not None
    assert last.color == body["sphere"]["color"]


def test_set_scene_is_case_insensitive(client: TestClient) -> None:
    response = client.post("/tools/set_scene", json={"scene": " Ocean "}, headers=AUTH)
    assert response.status_code == 200
    assert response.json()["scene"] == "ocean"


def test_unknown_scene_lists_the_available_ones(client: TestClient) -> None:
    response = client.post("/tools/set_scene", json={"scene": "volcano"}, headers=AUTH)
    assert response.status_code == 404
    body = response.json()
    assert "volcano" in body["detail"]
    assert "fire" in body["available"]


def test_list_scenes_returns_the_six_builtins(client: TestClient) -> None:
    response = client.post("/tools/list_scenes", headers=AUTH)
    assert response.status_code == 200
    scenes = response.json()["scenes"]
    assert len(scenes) == 6
    assert {s["name"] for s in scenes} == {"idle", "fire", "ocean", "forest", "cosmos", "heart"}
    assert all("description" in s and "tags" in s for s in scenes)


def test_set_sphere_updates_only_the_given_fields(client: TestClient) -> None:
    client.post("/tools/set_scene", json={"scene": "fire"}, headers=AUTH)
    response = client.post("/tools/set_sphere", json={"brightness": 0.2}, headers=AUTH)
    assert response.status_code == 200
    sphere = response.json()["sphere"]
    assert sphere["brightness"] == pytest.approx(0.2)
    assert sphere["effect"] == "fire"
    assert sphere_device(client).last_state.brightness == pytest.approx(0.2)


def test_set_sphere_rejects_a_bad_colour(client: TestClient) -> None:
    response = client.post("/tools/set_sphere", json={"color": "red"}, headers=AUTH)
    assert response.status_code == 422


def test_set_sphere_accepts_a_hex_colour(client: TestClient) -> None:
    response = client.post("/tools/set_sphere", json={"color": "#A1b2C3"}, headers=AUTH)
    assert response.status_code == 200
    assert response.json()["sphere"]["color"] == "#A1b2C3"


def test_knowledge_search_returns_a_result_list(client: TestClient) -> None:
    response = client.post(
        "/tools/knowledge_search", json={"query": "what did we talk about"}, headers=AUTH
    )
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["results"], list)
    assert isinstance(body["spoken"], str)


def test_self_state_speaks_even_without_a_heartbeat(client: TestClient) -> None:
    response = client.post("/tools/self_state", headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["spoken"], str)
    assert body["spoken"]
    assert "scene" in body


def test_current_state_reports_the_applied_scene(client: TestClient) -> None:
    client.post("/tools/set_scene", json={"scene": "cosmos"}, headers=AUTH)
    response = client.post("/tools/current_state", headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["scene"] == "cosmos"
    assert body["sphere"]["effect"] == "sparkle"
    assert "vitals" in body


def test_conversation_event_is_accepted(client: TestClient) -> None:
    response = client.post(
        "/tools/conversation_event",
        json={"type": "conversation_started", "conversation_id": "abc"},
        headers=AUTH,
    )
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_conversation_event_rejects_an_unknown_type(client: TestClient) -> None:
    response = client.post("/tools/conversation_event", json={"type": "nope"}, headers=AUTH)
    assert response.status_code == 422


def test_unknown_payload_keys_are_ignored(client: TestClient) -> None:
    response = client.post(
        "/tools/set_scene", json={"scene": "forest", "unexpected": "value"}, headers=AUTH
    )
    assert response.status_code == 200


def test_voice_needs_the_secret(client: TestClient) -> None:
    assert client.post("/tools/voice", json={"action": "status"}).status_code == 401


def test_voice_status_says_it_is_not_running(client: TestClient) -> None:
    response = client.post("/tools/voice", json={"action": "status"}, headers=AUTH)
    assert response.status_code == 200
    assert response.json() == {
        "running": False,
        "state": "idle",
        "stt": client.app.state.settings.stt,
        "tts": client.app.state.settings.tts,
        "barge_in": client.app.state.settings.barge_in_enabled,
    }


def test_barge_in_can_be_turned_off_over_the_tool_api(client: TestClient) -> None:
    """The dashboard toggle: remembered even before the voice loop exists."""
    response = client.post(
        "/tools/voice", json={"action": "set_barge_in", "enabled": False}, headers=AUTH
    )
    assert response.status_code == 200
    assert response.json()["barge_in"] is False

    again = client.post("/tools/voice", json={"action": "status"}, headers=AUTH)
    assert again.json()["barge_in"] is False


def test_barge_in_can_be_turned_back_on(client: TestClient) -> None:
    client.post("/tools/voice", json={"action": "set_barge_in", "enabled": False}, headers=AUTH)
    response = client.post(
        "/tools/voice", json={"action": "set_barge_in", "enabled": True}, headers=AUTH
    )
    assert response.json()["barge_in"] is True


def test_voice_status_is_the_default_action(client: TestClient) -> None:
    response = client.post("/tools/voice", json={}, headers=AUTH)
    assert response.status_code == 200
    assert response.json()["running"] is False


def test_stopping_a_voice_that_never_ran_is_harmless(client: TestClient) -> None:
    response = client.post("/tools/voice", json={"action": "stop"}, headers=AUTH)
    assert response.status_code == 200
    assert response.json()["running"] is False


def test_voice_rejects_an_unknown_action(client: TestClient) -> None:
    response = client.post("/tools/voice", json={"action": "dance"}, headers=AUTH)
    assert response.status_code == 422


def test_starting_the_voice_without_a_microphone_reports_the_reason(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A laptop with no input device gets an explanation, not a 500."""

    def no_microphone(*_args: object, **_kwargs: object) -> object:
        raise OSError("no default input device")

    monkeypatch.setattr("gaia.conversation.audio.MicStream.start", no_microphone)
    response = client.post("/tools/voice", json={"action": "start"}, headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["running"] is False
    assert "no default input device" in body["error"]


def test_display_shows_text_in_the_room(client: TestClient) -> None:
    response = client.post(
        "/tools/display",
        json={"text": "Anna", "image_url": "https://evil.example/x.png", "seconds": 8},
        headers=AUTH,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["text"] == "Anna"
    assert body["image_url"] == ""
    assert body["seconds"] == 8


def test_display_rejects_out_of_range_seconds(client: TestClient) -> None:
    response = client.post("/tools/display", json={"text": "x", "seconds": 500}, headers=AUTH)
    assert response.status_code == 422


def test_display_needs_the_secret(client: TestClient) -> None:
    assert client.post("/tools/display", json={"text": "x"}).status_code == 401
