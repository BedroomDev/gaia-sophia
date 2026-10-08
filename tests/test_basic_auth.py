"""The Basic Auth gate in front of pages, feed and dashboard controls."""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from gaia import main as gaia_main
from gaia.api.auth import SESSION_COOKIE, BasicAuthMiddleware, session_token
from gaia.config import Settings
from gaia.main import GaiaServer, create_app

TOOL_SECRET = "s3cret-not-default"
USER = "gaia"
PASSWORD = "open-sesame"


def basic(user: str, password: str) -> dict[str, str]:
    raw = base64.b64encode(f"{user}:{password}".encode()).decode()
    return {"Authorization": f"Basic {raw}"}


AUTH = basic(USER, PASSWORD)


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
        "webhook_allow_unsigned": False,
        "elevenlabs_webhook_secret": "",
        **overrides,
    }
    return Settings(_env_file=None, **values)


@pytest.fixture
def client(tmp_path: Path):
    with TestClient(create_app(make_settings(tmp_path))) as test_client:
        yield test_client


@pytest.fixture
def open_client(tmp_path: Path):
    app = create_app(make_settings(tmp_path, basic_auth_password=""))
    with TestClient(app) as test_client:
        yield test_client


PROTECTED_GETS = [
    "/dashboard",
    "/dashboard/config",
    "/health",
    "/heartbeat",
    "/heartbeat/stream",
    "/events",
    "/sphere",
    "/projection",
    "/static/dashboard/dashboard.js",
    "/talk",
    "/talk/status",
    "/static/talk/talk.js",
]


@pytest.mark.parametrize("path", PROTECTED_GETS)
def test_pages_need_a_login(client: TestClient, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == 'Basic realm="Gaia Sophia", charset="UTF-8"'
    assert response.headers["cache-control"] == "no-store"
    assert response.text == "Authentication required"


def test_the_dashboard_control_needs_a_login(client: TestClient) -> None:
    response = client.post("/dashboard/control/set_scene", json={"scene": "fire"})
    assert response.status_code == 401
    assert "www-authenticate" in response.headers


def test_the_tool_secret_does_not_open_the_dashboard_control(client: TestClient) -> None:
    response = client.post(
        "/dashboard/control/set_scene",
        json={"scene": "fire"},
        headers={"X-Gaia-Tool-Secret": TOOL_SECRET},
    )
    assert response.status_code == 401


@pytest.mark.parametrize("path", ["/dashboard", "/health", "/events"])
def test_the_right_login_opens_the_pages(client: TestClient, path: str) -> None:
    assert client.get(path, headers=AUTH).status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        basic(USER, "wrong"),
        basic("someone", PASSWORD),
        basic(USER, ""),
        {"Authorization": "Basic !!!not-base64!!!"},
        {"Authorization": "Basic " + base64.b64encode(b"no-colon-here").decode()},
        {"Authorization": "Bearer " + base64.b64encode(f"{USER}:{PASSWORD}".encode()).decode()},
        {"Authorization": "Basic"},
    ],
)
def test_wrong_or_broken_credentials_are_refused(
    client: TestClient, headers: dict[str, str]
) -> None:
    response = client.get("/dashboard", headers=headers)
    assert response.status_code == 401
    assert "set-cookie" not in response.headers


def test_healthz_needs_nothing(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_tools_keep_their_own_secret_and_skip_the_login(client: TestClient) -> None:
    refused = client.post("/tools/list_scenes")
    assert refused.status_code == 401
    assert "www-authenticate" not in refused.headers

    allowed = client.post("/tools/list_scenes", headers={"X-Gaia-Tool-Secret": TOOL_SECRET})
    assert allowed.status_code == 200


@pytest.mark.parametrize("path", ["/tools", "/toolsX/list_scenes", "/webhooksX/x", "/healthzX"])
def test_lookalike_paths_are_not_exempt(client: TestClient, path: str) -> None:
    response = client.post(path) if path.startswith("/tools") else client.get(path)
    assert response.status_code == 401
    assert "www-authenticate" in response.headers


def test_webhooks_skip_the_login(client: TestClient) -> None:
    # No webhook secret configured: the endpoint is off (404), not hidden behind a login (401).
    response = client.post("/webhooks/elevenlabs/post-call", content=b"{}")
    assert response.status_code == 404


def test_a_login_sets_the_session_cookie(client: TestClient) -> None:
    response = client.get("/dashboard", headers=AUTH)
    assert response.status_code == 200
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(f"{SESSION_COOKIE}={session_token(USER, PASSWORD)};")
    assert "HttpOnly" in cookie
    assert "SameSite=Lax" in cookie
    assert "Path=/" in cookie
    assert "Max-Age=2592000" in cookie
    assert "Secure" not in cookie


def test_the_cookie_is_secure_behind_https(client: TestClient) -> None:
    response = client.get("/dashboard", headers={**AUTH, "X-Forwarded-Proto": "https"})
    assert response.headers["set-cookie"].endswith("; Secure")


def test_the_session_cookie_alone_is_enough(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path))
    with TestClient(app) as fresh:
        token = session_token(USER, PASSWORD)
        response = fresh.get("/dashboard", headers={"Cookie": f"other=1; {SESSION_COOKIE}={token}"})
        assert response.status_code == 200
        assert "set-cookie" not in response.headers


@pytest.mark.parametrize(
    "token",
    ["forged", session_token(USER, "old-password"), session_token("someone", PASSWORD), ""],
)
def test_a_forged_cookie_is_refused(tmp_path: Path, token: str) -> None:
    app = create_app(make_settings(tmp_path))
    with TestClient(app) as fresh:
        response = fresh.get("/dashboard", headers={"Cookie": f"{SESSION_COOKIE}={token}"})
        assert response.status_code == 401


def test_the_session_token_is_bound_to_the_password() -> None:
    assert session_token(USER, PASSWORD) != session_token(USER, PASSWORD + "!")
    assert session_token(USER, PASSWORD) == session_token(USER, PASSWORD)


def test_without_a_password_nothing_changes(open_client: TestClient) -> None:
    response = open_client.get("/dashboard")
    assert response.status_code == 200
    assert "set-cookie" not in response.headers
    assert open_client.get("/health").status_code == 200


def test_cors_stays_outside_the_login(client: TestClient) -> None:
    response = client.options(
        "/dashboard/config",
        headers={"Origin": "https://example.org", "Access-Control-Request-Method": "GET"},
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "*"


def test_run_refuses_to_start_without_a_required_password(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = make_settings(tmp_path, basic_auth_password="", require_basic_auth=True)
    started: list[bool] = []

    def fake_run(self: GaiaServer, sockets: Any = None) -> None:
        started.append(True)

    monkeypatch.setattr(gaia_main, "get_settings", lambda: settings)
    monkeypatch.setattr(gaia_main, "configure_logging", lambda level: None)
    monkeypatch.setattr(gaia_main, "create_app", lambda s: pytest.fail("create_app was called"))
    monkeypatch.setattr(GaiaServer, "run", fake_run)
    caplog.set_level(logging.WARNING, logger="gaia.main")

    with pytest.raises(SystemExit) as exit_info:
        gaia_main.run()

    assert exit_info.value.code == 2
    assert started == []
    assert "refusing to start" in caplog.text


def test_run_warns_when_the_controls_are_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = make_settings(tmp_path, basic_auth_password="")
    monkeypatch.setattr(gaia_main, "get_settings", lambda: settings)
    monkeypatch.setattr(gaia_main, "configure_logging", lambda level: None)
    monkeypatch.setattr(GaiaServer, "run", lambda self, sockets=None: None)
    caplog.set_level(logging.WARNING, logger="gaia.main")

    gaia_main.run()

    assert "GAIA_BASIC_AUTH_PASSWORD is not set" in caplog.text


def test_run_is_quiet_about_the_login_when_a_password_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = make_settings(tmp_path, require_basic_auth=True)
    monkeypatch.setattr(gaia_main, "get_settings", lambda: settings)
    monkeypatch.setattr(gaia_main, "configure_logging", lambda level: None)
    monkeypatch.setattr(GaiaServer, "run", lambda self, sockets=None: None)
    caplog.set_level(logging.WARNING, logger="gaia.main")

    gaia_main.run()

    assert "GAIA_BASIC_AUTH_PASSWORD" not in caplog.text


def test_the_talk_socket_needs_a_login(client: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect) as info:
        with client.websocket_connect("/talk/ws"):
            pass
    assert info.value.code == 1008

    # With the login the handshake gets through to the route, which then says
    # that browser voice is switched off (it is in make_settings).
    with client.websocket_connect("/talk/ws", headers=AUTH) as websocket:
        busy = websocket.receive_json()
        assert busy["type"] == "busy"
        assert busy["reason"] == "disabled"
        with pytest.raises(WebSocketDisconnect) as closed:
            websocket.receive_json()
    assert closed.value.code == 4000


# --- WebSocket handshakes (a minimal app, independent of the Gaia routes) ---


async def _say_hi(websocket: WebSocket) -> None:
    await websocket.accept()
    await websocket.send_text("hi")
    await websocket.close()


@pytest.fixture
def ws_client():
    app = Starlette(routes=[WebSocketRoute("/ws", _say_hi), WebSocketRoute("/healthz", _say_hi)])
    with TestClient(BasicAuthMiddleware(app, username=USER, password=PASSWORD)) as test_client:
        yield test_client


def test_a_websocket_without_a_login_is_refused(ws_client: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect) as info:
        with ws_client.websocket_connect("/ws"):
            pass
    assert info.value.code == 1008


def test_a_websocket_with_basic_credentials_connects(ws_client: TestClient) -> None:
    with ws_client.websocket_connect("/ws", headers=AUTH) as websocket:
        assert websocket.receive_text() == "hi"


def test_a_websocket_with_the_session_cookie_connects(ws_client: TestClient) -> None:
    cookie = {"Cookie": f"{SESSION_COOKIE}={session_token(USER, PASSWORD)}"}
    with ws_client.websocket_connect("/ws", headers=cookie) as websocket:
        assert websocket.receive_text() == "hi"


def test_a_websocket_with_a_forged_cookie_is_refused(ws_client: TestClient) -> None:
    forged = {"Cookie": f"{SESSION_COOKIE}={session_token(USER, 'wrong')}"}
    with pytest.raises(WebSocketDisconnect) as info:
        with ws_client.websocket_connect("/ws", headers=forged):
            pass
    assert info.value.code == 1008


def test_an_exempt_websocket_path_needs_nothing(ws_client: TestClient) -> None:
    with ws_client.websocket_connect("/healthz") as websocket:
        assert websocket.receive_text() == "hi"
