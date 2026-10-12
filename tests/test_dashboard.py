"""The dashboard page, its config endpoint and the static assets it loads."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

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
            tool_secret="test",
        )
    )
    with TestClient(app) as test_client:
        yield test_client


def test_dashboard_serves_the_page(client: TestClient) -> None:
    response = client.get("/dashboard")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Gaia" in response.text


def test_dashboard_is_never_cached(client: TestClient) -> None:
    assert "no-store" in client.get("/dashboard").headers["cache-control"]


def test_config_lists_every_scene(client: TestClient) -> None:
    response = client.get("/dashboard/config")
    assert response.status_code == 200
    body = response.json()
    assert body["secret_required"] is False
    assert len(body["scenes"]) == 6
    assert {"name", "description", "tags"} <= set(body["scenes"][0])


def test_config_needs_no_secret(client: TestClient) -> None:
    assert client.get("/dashboard/config").status_code == 200


def test_static_assets_are_served(client: TestClient) -> None:
    for asset in ("dashboard.js", "dashboard.css"):
        response = client.get(f"/static/dashboard/{asset}")
        assert response.status_code == 200, asset
        assert response.text


def test_the_page_has_a_status_line_under_the_sphere(client: TestClient) -> None:
    page = client.get("/dashboard").text
    assert 'id="status"' in page
    assert 'id="status-text"' in page
    assert 'id="status-thinking"' in page
    # It sits between the sphere and the bpm readout, and starts hidden.
    assert page.index('id="status"') < page.index('id="bpm"')
    assert page.index('id="sphere"') < page.index('id="status"')


def test_static_assets_are_never_cached(client: TestClient) -> None:
    # The page is no-store, so a stale script would silently outlive the page
    # that loaded it — and half the dashboard would go on running yesterday.
    for asset in ("dashboard.js", "dashboard.css"):
        headers = client.get(f"/static/dashboard/{asset}").headers
        assert "no-store" in headers["cache-control"], asset


def test_a_scene_change_repaints_the_centre_panel(client: TestClient) -> None:
    script = client.get("/static/dashboard/dashboard.js").text
    handler = script.split("addEventListener('scene_changed'", 1)[1].split("});", 1)[0]
    assert "renderScene(d.scene)" in handler
    assert "refreshSphere(d.transition_s)" in handler
    # The fade is set by refreshSphere, right before the scene's sphere is painted.
    assert "setFade(" not in handler
    # ...and that refresh repaints the sphere and the scene panel from the same
    # /health answer, whose scene block is {scene: name, sphere: {...}}.
    refresh = script.split("async function refreshSphere(fadeS)", 1)[1].split("\n}", 1)[0]
    assert "paintSphere(health.scene.sphere)" in refresh
    assert refresh.index("setFade(fadeS)") < refresh.index("paintSphere(health.scene.sphere)")
    assert "renderScene(health.scene.scene)" in refresh


def test_the_script_follows_the_session_state(client: TestClient) -> None:
    script = client.get("/static/dashboard/dashboard.js").text
    assert "session_state" in script
    assert "renderSessionState" in script
    for label in ("Listening", "Thinking", "Speaking"):
        assert label in script


def test_the_script_shows_what_she_is_reaching_for(client: TestClient) -> None:
    script = client.get("/static/dashboard/dashboard.js").text
    assert "addEventListener('thinking'" in script
    assert "showThinking" in script
    assert "THINKING_LINGER_MS = 6000" in script


def test_the_thoughts_panel_is_seeded_from_the_vitals(client: TestClient) -> None:
    script = client.get("/static/dashboard/dashboard.js").text
    assert "seedThought" in script
    assert "current_thought" in script


def test_the_stylesheet_dresses_the_status_line(client: TestClient) -> None:
    css = client.get("/static/dashboard/dashboard.css").text
    assert ".status-dot" in css
    assert "@keyframes listening" in css
    assert "@keyframes ellipsis" in css
    assert ".status-thinking" in css


def test_the_page_has_the_control_panel_elements(client: TestClient) -> None:
    page = client.get("/dashboard").text
    for element_id in (
        "transcript", "voice-start", "voice-stop", "voice-status", "voice-control",
        "barge-toggle", "ctl-color", "ctl-color2", "ctl-effect", "ctl-brightness",
        "ctl-speed", "latency-body", "ignored-count", "ignored-last", "sphere-surface",
    ):
        if element_id == "sphere-surface":
            continue  # created by the script, not the page
        assert f'id="{element_id}"' in page, element_id
    assert 'href="/sphere"' in page
    assert 'href="/projection"' in page
    # The voice block is no longer hidden while the voice is stopped.
    assert 'id="voice-control" hidden' not in page


def test_the_script_handles_the_new_feed_events(client: TestClient) -> None:
    script = client.get("/static/dashboard/dashboard.js").text
    for event in (
        "user_utterance", "agent_utterance_delta", "agent_utterance",
        "turn_latency", "segment_dropped", "display",
    ):
        assert f"addEventListener('{event}'" in script, event
    assert "/dashboard/control/set_sphere" in script
    assert "action: 'start'" in script or "voiceAction('start')" in script
    assert "X-Gaia-Tool-Secret" not in script


def test_the_page_has_no_secret_input(client: TestClient) -> None:
    page = client.get("/dashboard").text
    script = client.get("/static/dashboard/dashboard.js").text
    assert 'id="secret' not in page
    assert "localStorage.getItem" not in script
    assert "/tools/" not in script


def test_the_calls_the_dashboard_makes_work_behind_the_login(tmp_path: Path) -> None:
    app = create_app(
        Settings(
            _env_file=None,
            sphere_driver="null",
            projection_driver="null",
            heartbeat_enabled=False,
            voice_enabled=False,
            embedder="hash",
            chroma_dir=tmp_path / "chroma",
            knowledge_dir=tmp_path / "knowledge",
            data_dir=tmp_path / "data",
            tool_secret="s3cret-not-default",
            basic_auth_user="gaia",
            basic_auth_password="open-sesame",
        )
    )
    auth = {"Authorization": "Basic " + base64.b64encode(b"gaia:open-sesame").decode()}
    json_header = {"Content-Type": "application/json"}
    calls = {
        "/dashboard/control/set_scene": {"scene": "fire", "transition_seconds": 2},
        "/dashboard/control/set_sphere": {"effect": "sparkle"},
        "/dashboard/control/voice": {"action": "status"},
    }
    with TestClient(app) as test_client:
        script = test_client.get("/static/dashboard/dashboard.js", headers=auth).text
        urls = set(re.findall(r"fetch\('(/[^']+)'", script))
        assert urls == {*calls, "/health", "/dashboard/config"}

        for url, body in calls.items():
            response = test_client.post(
                url, content=json.dumps(body), headers={**auth, **json_header}
            )
            assert response.status_code == 200, url

        events = test_client.get("/events", headers=auth).json()["events"]
        scenes = [e for e in events if e["type"] == "scene_changed"]
        spheres = [e for e in events if e["type"] == "sphere_changed"]
        assert scenes and scenes[-1]["data"]["scene"] == "fire"
        assert spheres and spheres[-1]["data"]["sphere"]["effect"] == "sparkle"

        test_client.cookies.clear()  # the login cookie from above must not count
        for url, body in calls.items():
            response = test_client.post(url, content=json.dumps(body), headers=json_header)
            assert response.status_code == 401, url


def test_the_dashboard_links_the_talk_page(client: TestClient) -> None:
    assert 'href="/talk"' in client.get("/dashboard").text


def test_the_dashboard_links_the_memory_page(client: TestClient) -> None:
    assert 'href="/memory"' in client.get("/dashboard").text
