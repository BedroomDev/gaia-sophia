"""The /projection page: served, never cached, and wired to the shared feed."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gaia.config import Settings
from gaia.main import create_app

ASSETS = ("projection.css", "main.js", "scenes.js", "overlay.js", "warp.js")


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


def test_projection_page_is_served_and_never_cached(client: TestClient) -> None:
    response = client.get("/projection")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "no-store" in response.headers["cache-control"]
    assert 'type="module"' in response.text
    assert "/static/projection/main.js" in response.text
    assert "/static/projection/projection.css" in response.text


def test_projection_assets_are_served_and_never_cached(client: TestClient) -> None:
    for asset in ASSETS:
        response = client.get(f"/static/projection/{asset}")
        assert response.status_code == 200, asset
        assert "no-store" in response.headers["cache-control"], asset


def test_projection_follows_the_shared_feed(client: TestClient) -> None:
    script = client.get("/static/projection/main.js").text
    assert "from '/static/shared/feed.js'" in script
    assert "connectFeed" in script
    for event in ("scene_changed", "sphere_changed", "beat", "vitals", "session_state"):
        assert f"'{event}'" in script, event
    assert "/health" in script
    assert "devicePixelRatio" in script
    assert "prefers-reduced-motion" in script


def test_projection_has_the_six_scenes(client: TestClient) -> None:
    scenes = client.get("/static/projection/scenes.js").text
    assert "export const SCENES = { idle, fire, ocean, forest, cosmos, heart }" in scenes


def test_overlay_never_renders_html(client: TestClient) -> None:
    overlay = client.get("/static/projection/overlay.js").text
    for event in (
        "thought",
        "agent_utterance_delta",
        "agent_utterance",
        "display",
        "user_utterance",
    ):
        assert f"'{event}'" in overlay, event
    assert "textContent" in overlay
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert sink not in overlay, sink


def test_no_projection_module_loads_from_a_cdn(client: TestClient) -> None:
    for asset in ("index.html", *ASSETS):
        path = "/projection" if asset == "index.html" else f"/static/projection/{asset}"
        body = client.get(path).text
        assert "http://" not in body and "https://" not in body, asset


def test_warp_exports_the_homography(client: TestClient) -> None:
    warp = client.get("/static/projection/warp.js").text
    assert "export function homography(src, dst)" in warp
    assert "matrix3d" in warp
    assert "localStorage" in warp
