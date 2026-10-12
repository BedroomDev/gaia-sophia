"""Speaking to Descript, against a scripted drive."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from gaia.descript.client import (
    API_BASE,
    DEFAULT_RETRY_AFTER_S,
    Composition,
    DescriptAuthError,
    DescriptClient,
    DescriptError,
    DescriptRateLimited,
    FakeDescriptClient,
    Project,
    ProjectDetail,
)

KEY = "dx_bearer_test:dx_secret_test"


class Script:
    """Answers requests from a list of responses and records what it was sent."""

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def client(self) -> DescriptClient:
        http = httpx.AsyncClient(transport=httpx.MockTransport(self._handle))
        return DescriptClient(KEY, client=http)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, httpx.Response):
            return response
        return httpx.Response(200, json=response)


def page(*ids: str, next_cursor: str | None = None) -> dict[str, Any]:
    pagination: dict[str, Any] = {}
    if next_cursor:
        pagination["next_cursor"] = next_cursor
    return {
        "data": [
            {
                "id": pid,
                "name": f"Project {pid}",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-02-01T00:00:00Z",
            }
            for pid in ids
        ],
        "pagination": pagination,
    }


# ------------------------------------------------------------------ requests


async def test_status_sends_the_bearer_key_to_the_api_base() -> None:
    script = Script({"drive_id": "d1", "drive_name": "Gatherings", "api_version": "v1"})

    status = await script.client().status()

    request = script.requests[0]
    assert str(request.url) == f"{API_BASE}/status"
    assert request.method == "GET"
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert request.headers["Accept"] == "application/json"
    assert status.drive_name == "Gatherings"
    assert status.api_version == "v1"


async def test_base_url_loses_its_trailing_slash() -> None:
    script = Script({"api_version": "v1"})
    http = httpx.AsyncClient(transport=httpx.MockTransport(script._handle))

    await DescriptClient(KEY, base_url="https://example.test/v9/", client=http).status()

    assert str(script.requests[0].url) == "https://example.test/v9/status"


async def test_list_projects_follows_the_cursor_and_keeps_the_order() -> None:
    script = Script(page("a", "b", next_cursor="c2"), page("c"))

    projects = await script.client().list_projects(updated_after="2026-01-15T00:00:00Z")

    assert [project.id for project in projects] == ["a", "b", "c"]
    assert projects[0].folder_path == ""
    first, second = (request.url.params for request in script.requests)
    assert first["sort"] == "updated_at"
    assert first["direction"] == "asc"
    assert first["limit"] == "100"
    assert first["updated_after"] == "2026-01-15T00:00:00Z"
    assert "cursor" not in first
    assert second["cursor"] == "c2"
    assert script.requests[0].url.path == "/v1/projects"


async def test_list_projects_without_updated_after_leaves_it_out() -> None:
    script = Script(page("a"))

    await script.client().list_projects(sort="created_at", direction="desc", page_size=10)

    params = script.requests[0].url.params
    assert "updated_after" not in params
    assert params["sort"] == "created_at"
    assert params["direction"] == "desc"
    assert params["limit"] == "10"


async def test_get_project_parses_compositions_and_media_files() -> None:
    script = Script(
        {
            "id": "p1",
            "name": "Full moon circle",
            "drive_id": "d1",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-02-01T00:00:00Z",
            "folder_path": "Gatherings/2026",
            "media_files": {"circle.wav": {"type": "audio", "duration": 3600.5}},
            "compositions": [
                {"id": "c1", "name": "Main", "duration": 3600.5, "media_type": "audio"}
            ],
            "publishes": [],
        }
    )

    project = await script.client().get_project("p1")

    assert str(script.requests[0].url) == f"{API_BASE}/projects/p1"
    assert project.folder_path == "Gatherings/2026"
    assert project.compositions == [
        Composition(id="c1", name="Main", duration=3600.5, media_type="audio")
    ]
    assert project.media_files["circle.wav"]["duration"] == 3600.5


async def test_export_transcript_sends_the_body_and_returns_the_text() -> None:
    script = Script(
        httpx.Response(
            200, text="**Speaker 1** [00:00:01] Hello", headers={"content-type": "text/markdown"}
        )
    )

    text = await script.client().export_transcript("p1", "c1")

    request = script.requests[0]
    assert request.method == "POST"
    assert str(request.url) == f"{API_BASE}/export/transcript"
    assert request.headers["Accept"] == "text/markdown, text/plain, */*"
    assert json.loads(request.content) == {
        "project_id": "p1",
        "composition_id": "c1",
        "format": "markdown",
        "include_speaker_labels": "changes",
        "include_markers": False,
        "timecodes": {"on_paragraphs": True, "on_speakers": True},
    }
    assert text == "**Speaker 1** [00:00:01] Hello"


async def test_export_transcript_leaves_out_a_missing_composition() -> None:
    script = Script(httpx.Response(200, text="Hello", headers={"content-type": "text/plain"}))

    await script.client().export_transcript("p1", fmt="txt", speaker_labels="off")

    body = json.loads(script.requests[0].content)
    assert "composition_id" not in body
    assert body["format"] == "txt"
    assert body["include_speaker_labels"] == "off"


# ------------------------------------------------------------------ failures


async def test_401_is_an_auth_error() -> None:
    script = Script(httpx.Response(401, json={"error": "unauthorized", "message": "bad key"}))

    with pytest.raises(DescriptAuthError) as caught:
        await script.client().status()

    assert caught.value.status == 401


async def test_429_carries_retry_after() -> None:
    script = Script(httpx.Response(429, headers={"Retry-After": "7"}))

    with pytest.raises(DescriptRateLimited) as caught:
        await script.client().list_projects()

    assert caught.value.retry_after_s == 7.0
    assert caught.value.status == 429
    assert caught.value.retry_after_given is True


async def test_429_carries_the_rate_headers() -> None:
    script = Script(
        httpx.Response(
            429,
            headers={
                "Retry-After": "39",
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Consumed": "1000",
            },
        )
    )
    client = script.client()

    with pytest.raises(DescriptRateLimited) as caught:
        await client.status()

    assert caught.value.retry_after_s == 39.0
    assert caught.value.remaining == 0
    assert caught.value.consumed == 1000
    assert client.last_rate_info is not None
    assert client.last_rate_info["remaining"] == 0
    assert client.last_rate_info["consumed"] == 1000
    assert client.last_rate_info["seen_at"]


async def test_429_without_header_waits_the_default() -> None:
    script = Script(httpx.Response(429))
    client = script.client()

    with pytest.raises(DescriptRateLimited) as caught:
        await client.status()

    assert caught.value.retry_after_s == DEFAULT_RETRY_AFTER_S == 30.0
    assert caught.value.retry_after_given is False
    assert caught.value.remaining is None and caught.value.consumed is None
    assert client.last_rate_info is None


async def test_429_with_retry_after_zero_waits_the_default() -> None:
    script = Script(httpx.Response(429, headers={"Retry-After": "0"}))

    with pytest.raises(DescriptRateLimited) as caught:
        await script.client().status()

    assert caught.value.retry_after_s == DEFAULT_RETRY_AFTER_S
    assert caught.value.retry_after_given is False


async def test_429_with_a_date_retry_after_waits_the_default() -> None:
    script = Script(httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}))

    with pytest.raises(DescriptRateLimited) as caught:
        await script.client().status()

    assert caught.value.retry_after_s == DEFAULT_RETRY_AFTER_S
    assert caught.value.retry_after_given is False


async def test_500_message_lands_in_the_error() -> None:
    script = Script(httpx.Response(500, json={"error": "internal", "message": "drive on fire"}))

    with pytest.raises(DescriptError) as caught:
        await script.client().get_project("p1")

    assert "drive on fire" in str(caught.value)
    assert "500" in str(caught.value)
    assert caught.value.status == 500
    assert not isinstance(caught.value, DescriptAuthError | DescriptRateLimited)


async def test_a_timeout_is_a_descript_error() -> None:
    script = Script(httpx.ReadTimeout("slow"))

    with pytest.raises(DescriptError):
        await script.client().status()


async def test_broken_json_is_a_descript_error() -> None:
    script = Script(httpx.Response(200, content=b"{not json"))

    with pytest.raises(DescriptError):
        await script.client().status()


async def test_an_odd_listing_is_a_descript_error() -> None:
    script = Script({"items": []})

    with pytest.raises(DescriptError):
        await script.client().list_projects()


async def test_json_instead_of_text_on_export_is_an_error() -> None:
    script = Script(httpx.Response(200, json={"job_id": "j1"}))

    with pytest.raises(DescriptError, match="JSON instead of text"):
        await script.client().export_transcript("p1")


# ------------------------------------------------------------------ fake


def detail(pid: str, updated_at: str, name: str = "") -> ProjectDetail:
    return ProjectDetail(
        id=pid,
        name=name or f"Project {pid}",
        created_at="2026-01-01T00:00:00Z",
        updated_at=updated_at,
        compositions=[Composition(id=f"{pid}-c1")],
    )


async def test_fake_filters_by_updated_after_and_sorts() -> None:
    fake = FakeDescriptClient(
        [
            detail("b", "2026-03-01T00:00:00Z"),
            detail("a", "2026-02-01T00:00:00Z"),
            detail("old", "2026-01-01T00:00:00Z"),
        ]
    )

    ascending = await fake.list_projects(updated_after="2026-01-15T00:00:00Z")
    descending = await fake.list_projects(direction="desc")

    assert [project.id for project in ascending] == ["a", "b"]
    assert [project.id for project in descending] == ["b", "a", "old"]
    assert all(type(project) is Project for project in ascending)
    assert fake.calls[0] == (
        "list_projects",
        {
            "updated_after": "2026-01-15T00:00:00Z",
            "sort": "updated_at",
            "direction": "asc",
            "page_size": 100,
        },
    )


async def test_fake_get_project_and_status() -> None:
    fake = FakeDescriptClient([detail("a", "2026-02-01T00:00:00Z")], drive_name="Gatherings")

    assert (await fake.status()).drive_name == "Gatherings"
    assert (await fake.get_project("a")).compositions[0].id == "a-c1"
    with pytest.raises(DescriptError) as caught:
        await fake.get_project("missing")
    assert caught.value.status == 404
    await fake.aclose()


async def test_fake_transcript_falls_back_to_the_project() -> None:
    fake = FakeDescriptClient(transcripts={("p1", "c1"): "exact", ("p1", None): "fallback"})

    assert await fake.export_transcript("p1", "c1") == "exact"
    assert await fake.export_transcript("p1", "c2") == "fallback"
    assert await fake.export_transcript("p1") == "fallback"
    with pytest.raises(DescriptError) as caught:
        await fake.export_transcript("p2")
    assert caught.value.status == 404

    fake.transcripts[("p2", None)] = "added later"
    assert await fake.export_transcript("p2") == "added later"


async def test_fake_fail_raises_from_every_method() -> None:
    boom = DescriptRateLimited("slow down", status=429, retry_after_s=5.0)
    fake = FakeDescriptClient([detail("a", "2026-02-01T00:00:00Z")], fail=boom)

    for call in (
        fake.status(),
        fake.list_projects(),
        fake.get_project("a"),
        fake.export_transcript("a"),
    ):
        with pytest.raises(DescriptRateLimited):
            await call
    assert len(fake.calls) == 4


async def test_before_request_runs_for_every_page() -> None:
    script = Script({"api_version": "v1"}, page("a", next_cursor="c2"), page("b"))
    client = script.client()
    seen: list[int] = []

    async def hook() -> None:
        seen.append(len(script.requests))

    client.before_request = hook
    await client.status()
    await client.list_projects()
    assert seen == [0, 1, 2]  # each time before the request goes out
