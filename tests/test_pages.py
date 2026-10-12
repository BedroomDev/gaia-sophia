"""The kiosk pages (/sphere, /projection) and the shared sphere modules."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gaia.api import dashboard as dashboard_module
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


def test_sphere_page_is_served_and_never_cached(client: TestClient) -> None:
    response = client.get("/sphere")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "no-store" in response.headers["cache-control"]
    assert "/static/sphere/sphere-page.js" in response.text


def test_missing_sphere_page_is_a_500(client: TestClient, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(dashboard_module, "STATIC_DIR", tmp_path)
    assert client.get("/sphere").status_code == 500
    assert client.get("/projection").status_code == 500


def test_projection_page_is_served_when_present(
    client: TestClient, monkeypatch, tmp_path: Path
) -> None:
    (tmp_path / "projection").mkdir()
    (tmp_path / "projection" / "index.html").write_text("<html>projection</html>")
    monkeypatch.setattr(dashboard_module, "STATIC_DIR", tmp_path)
    response = client.get("/projection")
    assert response.status_code == 200
    assert "no-store" in response.headers["cache-control"]


def test_shared_modules_are_served_and_never_cached(client: TestClient) -> None:
    for asset in ("feed.js", "sphere.js", "sphere.css"):
        response = client.get(f"/static/shared/{asset}")
        assert response.status_code == 200, asset
        assert "no-store" in response.headers["cache-control"], asset


def test_shared_modules_export_the_agreed_api(client: TestClient) -> None:
    feed = client.get("/static/shared/feed.js").text
    assert "export function connectFeed" in feed
    assert "/heartbeat/stream" in feed
    sphere = client.get("/static/shared/sphere.js").text
    assert "export function createSphere" in sphere
    for name in ("paint", "setFade", "pulse", "setBpm", "setSessionState"):
        assert name in sphere
    assert "return { paint, setFade, pulse, setBpm, setSessionState, el };" in sphere


def test_sphere_checks_colours_and_reads_styles_only_while_fading(client: TestClient) -> None:
    sphere = client.get("/static/shared/sphere.js").text
    assert "CSS.supports('color'" in sphere
    breathe = sphere.split("function breathe(now)", 1)[1]
    assert "now <= fadeUntil || settle" in breathe
    assert breathe.index("now <= fadeUntil || settle") < breathe.index("getComputedStyle")
    # A scene's sphere page sets the fade right before painting, like the dashboard.
    page = client.get("/static/sphere/sphere-page.js").text
    handler = page.split("feed.on('scene_changed'", 1)[1].split("});", 1)[0]
    assert "setFade(" not in handler
    assert "refreshSphere(d.transition_s)" in handler
    refresh = page.split("async function refreshSphere(", 1)[1].split("\n}", 1)[0]
    assert refresh.index("sphere.setFade(fadeS)") < refresh.index("paint(health.scene.sphere)")


def test_dashboard_uses_the_shared_modules(client: TestClient) -> None:
    page = client.get("/dashboard").text
    assert 'type="module"' in page
    assert "/static/shared/sphere.css" in page
    script = client.get("/static/dashboard/dashboard.js").text
    assert "/static/shared/feed.js" in script
    assert "/static/shared/sphere.js" in script
    # the sphere styles moved out of the dashboard stylesheet
    css = client.get("/static/dashboard/dashboard.css").text
    assert "@keyframes fx-fire-base" not in css
    assert "@keyframes fx-fire-base" in client.get("/static/shared/sphere.css").text


def test_sphere_page_follows_the_stream(client: TestClient) -> None:
    script = client.get("/static/sphere/sphere-page.js").text
    for event in ("sphere_changed", "scene_changed", "beat", "vitals", "session_state"):
        assert f"'{event}'" in script
    assert "/health" in script


def test_memory_page_is_served_and_never_cached(client: TestClient) -> None:
    response = client.get("/memory")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "no-store" in response.headers["cache-control"]
    assert "/static/memory/memory.js" in response.text
    script = client.get("/static/memory/memory.js")
    assert script.status_code == 200
    assert "no-store" in script.headers["cache-control"]
    for route in ("/memory/upload", "/memory/jobs", "/memory/sessions"):
        assert route in script.text, route
