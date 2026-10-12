"""The upload token and the memory login open the memory page (and only it)."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from gaia.api.auth import (
    MEMORY_COOKIE,
    SESSION_COOKIE,
    BasicAuthMiddleware,
    _is_memory_path,
    memory_token,
    session_token,
)
from gaia.config import Settings
from gaia.main import create_app

TOOL_SECRET = "s3cret-not-default"
USER = "gaia"
PASSWORD = "open-sesame"
UPLOAD_TOKEN = "feed-me-7"
MEMORY_USER = "lucian"
MEMORY_PASSWORD = "river-songs"


def basic(user: str, password: str) -> dict[str, str]:
    raw = base64.b64encode(f"{user}:{password}".encode()).decode()
    return {"Authorization": f"Basic {raw}"}


AUTH = basic(USER, PASSWORD)
LUCIAN = basic(MEMORY_USER, MEMORY_PASSWORD)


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


MEMORY_ROUTES = ["/memory", "/memory/jobs", "/static/memory/memory.js"]
OTHER_ROUTES = ["/dashboard", "/health", "/static/dashboard/x.js", "/memory-x", "/memoryfoo"]


async def _ok(request: Request) -> PlainTextResponse:
    return PlainTextResponse("ok")


def _mini_app() -> Starlette:
    return Starlette(routes=[Route(path, _ok) for path in MEMORY_ROUTES + OTHER_ROUTES])


@pytest.fixture
def client():
    app = BasicAuthMiddleware(
        _mini_app(), username=USER, password=PASSWORD, upload_token=UPLOAD_TOKEN
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def no_token_client():
    app = BasicAuthMiddleware(_mini_app(), username=USER, password=PASSWORD)
    with TestClient(app) as test_client:
        yield test_client


MEMORY_COOKIE_HEADER = {"Cookie": f"{MEMORY_COOKIE}={memory_token(UPLOAD_TOKEN)}"}


@pytest.mark.parametrize("url", ["/memory", "/memory?key=wrong", "/memory?key="])
def test_the_memory_page_needs_the_right_key(client: TestClient, url: str) -> None:
    response = client.get(url)
    assert response.status_code == 401
    assert "set-cookie" not in response.headers


def test_the_key_opens_the_memory_page_and_sets_its_cookie(client: TestClient) -> None:
    response = client.get(f"/memory?key={UPLOAD_TOKEN}")
    assert response.status_code == 200
    assert response.text == "ok"
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(f"{MEMORY_COOKIE}={memory_token(UPLOAD_TOKEN)};")
    assert "HttpOnly" in cookie
    assert "SameSite=Lax" in cookie
    assert "Path=/" in cookie
    assert "Max-Age=2592000" in cookie
    assert "Secure" not in cookie
    assert UPLOAD_TOKEN not in cookie


def test_the_memory_cookie_is_secure_behind_https(client: TestClient) -> None:
    response = client.get(f"/memory?key={UPLOAD_TOKEN}", headers={"X-Forwarded-Proto": "https"})
    assert response.status_code == 200
    assert response.headers["set-cookie"].endswith("; Secure")


@pytest.mark.parametrize("path", MEMORY_ROUTES)
def test_the_memory_cookie_alone_opens_the_memory_paths(client: TestClient, path: str) -> None:
    response = client.get(path, headers=MEMORY_COOKIE_HEADER)
    assert response.status_code == 200
    assert "set-cookie" not in response.headers


@pytest.mark.parametrize("path", OTHER_ROUTES)
def test_the_memory_cookie_opens_nothing_else(client: TestClient, path: str) -> None:
    assert client.get(path, headers=MEMORY_COOKIE_HEADER).status_code == 401


@pytest.mark.parametrize("path", OTHER_ROUTES)
def test_the_key_opens_nothing_else(client: TestClient, path: str) -> None:
    assert client.get(f"{path}?key={UPLOAD_TOKEN}").status_code == 401
    headers = {"X-Gaia-Upload-Token": UPLOAD_TOKEN}
    assert client.get(path, headers=headers).status_code == 401


def test_the_upload_header_opens_the_memory_api(client: TestClient) -> None:
    response = client.get("/memory/jobs", headers={"X-Gaia-Upload-Token": UPLOAD_TOKEN})
    assert response.status_code == 200
    assert response.headers["set-cookie"].startswith(f"{MEMORY_COOKIE}=")


def test_a_wrong_upload_header_is_refused(client: TestClient) -> None:
    response = client.get("/memory/jobs", headers={"X-Gaia-Upload-Token": "wrong"})
    assert response.status_code == 401


@pytest.mark.parametrize(
    "token", ["x" * 64, "", memory_token("old-token"), session_token(USER, PASSWORD)]
)
def test_a_forged_memory_cookie_is_refused(client: TestClient, token: str) -> None:
    response = client.get("/memory", headers={"Cookie": f"{MEMORY_COOKIE}={token}"})
    assert response.status_code == 401


def test_without_an_upload_token_the_key_does_nothing(no_token_client: TestClient) -> None:
    assert no_token_client.get("/memory?key=anything").status_code == 401
    assert no_token_client.get("/memory?key=").status_code == 401
    assert no_token_client.get("/memory", headers=MEMORY_COOKIE_HEADER).status_code == 401
    assert no_token_client.get("/memory", headers=AUTH).status_code == 200


def test_basic_still_opens_the_memory_page(client: TestClient) -> None:
    response = client.get("/memory", headers=AUTH)
    assert response.status_code == 200
    assert response.headers["set-cookie"].startswith(f"{SESSION_COOKIE}=")


def test_the_session_cookie_still_opens_the_memory_page(client: TestClient) -> None:
    cookie = {"Cookie": f"{SESSION_COOKIE}={session_token(USER, PASSWORD)}"}
    assert client.get("/memory", headers=cookie).status_code == 200


def test_the_memory_token_is_bound_to_the_upload_token() -> None:
    assert memory_token(UPLOAD_TOKEN) == memory_token(UPLOAD_TOKEN)
    assert memory_token(UPLOAD_TOKEN) != memory_token(UPLOAD_TOKEN + "!")
    assert UPLOAD_TOKEN not in memory_token(UPLOAD_TOKEN)


def test_the_real_app_keeps_its_exemptions(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path, upload_token=UPLOAD_TOKEN))
    with TestClient(app) as real:
        assert real.get("/healthz").status_code == 200
        tools = real.post("/tools/list_scenes", headers={"X-Gaia-Tool-Secret": TOOL_SECRET})
        assert tools.status_code == 200
        assert real.get(f"/dashboard?key={UPLOAD_TOKEN}").status_code == 401


# ------------------------------------------------------------ memory login


def _memory_login_client(upload_token: str = "", memory_password: str = MEMORY_PASSWORD):
    app = BasicAuthMiddleware(
        _mini_app(),
        username=USER,
        password=PASSWORD,
        upload_token=upload_token,
        memory_user=MEMORY_USER,
        memory_password=memory_password,
    )
    return TestClient(app)


@pytest.fixture
def lucian_client():
    with _memory_login_client() as test_client:
        yield test_client


LUCIAN_COOKIE = memory_token(f"{MEMORY_USER}:{MEMORY_PASSWORD}")


@pytest.mark.parametrize("path", MEMORY_ROUTES)
def test_the_memory_login_opens_the_memory_paths(lucian_client: TestClient, path: str) -> None:
    response = lucian_client.get(path, headers=LUCIAN)
    assert response.status_code == 200
    assert response.headers["set-cookie"].startswith(f"{MEMORY_COOKIE}={LUCIAN_COOKIE};")
    assert MEMORY_PASSWORD not in response.headers["set-cookie"]


@pytest.mark.parametrize("path", OTHER_ROUTES)
def test_the_memory_login_opens_nothing_else(lucian_client: TestClient, path: str) -> None:
    response = lucian_client.get(path, headers=LUCIAN)
    assert response.status_code == 401
    assert response.headers["www-authenticate"].startswith("Basic realm=")


def test_a_wrong_memory_password_is_refused(lucian_client: TestClient) -> None:
    response = lucian_client.get("/memory", headers=basic(MEMORY_USER, "wrong"))
    assert response.status_code == 401
    assert response.headers["www-authenticate"].startswith("Basic realm=")
    assert "set-cookie" not in response.headers
    assert lucian_client.get("/memory", headers=basic(USER, MEMORY_PASSWORD)).status_code == 401


def test_without_a_memory_password_the_memory_login_is_off() -> None:
    with _memory_login_client(upload_token=UPLOAD_TOKEN, memory_password="") as client:
        assert client.get("/memory", headers=basic(MEMORY_USER, "")).status_code == 401
        assert client.get("/memory", headers=LUCIAN).status_code == 401
        assert client.get(f"/memory?key={UPLOAD_TOKEN}").status_code == 200


def test_the_memory_login_cookie_opens_the_memory_page_later(lucian_client: TestClient) -> None:
    first = lucian_client.get("/memory", headers=LUCIAN)
    assert first.status_code == 200
    lucian_client.cookies.clear()
    cookie = {"Cookie": f"{MEMORY_COOKIE}={LUCIAN_COOKIE}"}
    later = lucian_client.get("/memory/status", headers=cookie)
    assert later.status_code != 401
    assert lucian_client.get("/memory/jobs", headers=cookie).status_code == 200
    assert lucian_client.get("/dashboard", headers=cookie).status_code == 401


def test_the_main_login_still_opens_the_memory_page(lucian_client: TestClient) -> None:
    response = lucian_client.get("/memory", headers=AUTH)
    assert response.status_code == 200
    assert response.headers["set-cookie"].startswith(f"{SESSION_COOKIE}=")
    assert lucian_client.get("/dashboard", headers=AUTH).status_code == 200


def test_with_a_token_the_cookie_follows_the_token() -> None:
    with _memory_login_client(upload_token=UPLOAD_TOKEN) as client:
        response = client.get("/memory", headers=LUCIAN)
        assert response.status_code == 200
        assert response.headers["set-cookie"].startswith(
            f"{MEMORY_COOKIE}={memory_token(UPLOAD_TOKEN)};"
        )
        assert client.get(f"/memory?key={UPLOAD_TOKEN}").status_code == 200


def test_without_token_and_memory_password_only_the_main_login_opens_memory() -> None:
    with _memory_login_client(upload_token="", memory_password="") as client:
        assert client.get("/memory", headers=LUCIAN).status_code == 401
        assert client.get("/memory?key=").status_code == 401
        empty = {"Cookie": f"{MEMORY_COOKIE}={memory_token('')}"}
        assert client.get("/memory", headers=empty).status_code == 401
        assert client.get("/memory", headers=AUTH).status_code == 200


def test_an_empty_key_does_not_open_memory_without_a_token(lucian_client: TestClient) -> None:
    assert lucian_client.get("/memory?key=").status_code == 401
    assert lucian_client.get("/memory", headers={"X-Gaia-Upload-Token": ""}).status_code == 401


def test_the_real_app_takes_the_memory_login(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path, memory_password=MEMORY_PASSWORD))
    with TestClient(app) as real:
        assert real.get("/memory", headers=LUCIAN).status_code == 200
        real.cookies.clear()
        assert real.get("/dashboard", headers=LUCIAN).status_code == 401


# ---------------------------------------------------------- path traversal

TRAVERSALS = [
    "/static/memory/../shared/feed.js",
    "/static/memory/%2e%2e/dashboard/index.html",
    "/static/memory/%2E%2E/dashboard/index.html",
    "/memory/../dashboard",
    "/static//memory/x.js",
    "/static/memory/./memory.js",
]


@pytest.mark.parametrize("path", TRAVERSALS)
def test_paths_that_are_not_normal_are_not_memory_paths(path: str) -> None:
    assert not _is_memory_path(path)


@pytest.mark.parametrize("path", ["/memory", "/memory/jobs", "/static/memory/memory.js"])
def test_normal_memory_paths_stay_memory_paths(path: str) -> None:
    assert _is_memory_path(path)


async def _call(app: Any, path: str, cookie: str) -> int:
    """Send one raw ASGI request (no client-side URL normalisation)."""
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "method": "GET",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"cookie", f"{MEMORY_COOKIE}={cookie}".encode())],
    }
    await app(scope, receive, send)
    return sent[0]["status"]


@pytest.mark.parametrize(
    "path",
    ["/static/memory/../shared/feed.js", "/static/memory/%2e%2e/dashboard/index.html"],
)
async def test_the_memory_cookie_does_not_open_traversals(path: str) -> None:
    async def anything(scope: Any, receive: Any, send: Any) -> None:
        await PlainTextResponse("ok")(scope, receive, send)

    app = BasicAuthMiddleware(anything, username=USER, password=PASSWORD, upload_token=UPLOAD_TOKEN)
    assert await _call(app, path, memory_token(UPLOAD_TOKEN)) == 401
    assert await _call(app, "/static/memory/memory.js", memory_token(UPLOAD_TOKEN)) == 200
