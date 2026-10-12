"""Speaking to Descript: list the drive's projects, read one, export its transcript.

The recordings of the gatherings live in a Descript drive.  This module is the
only place that knows *how* to reach it: a narrow async client over the few
REST endpoints Gaia needs, read-only.  Paths and the base URL are constants, so
a change on Descript's side is a change in one place.

Everything fails as :class:`DescriptError` — a refused key as
:class:`DescriptAuthError`, a full rate limit as :class:`DescriptRateLimited`
with the seconds to wait — so callers have exactly one family to catch.
:class:`FakeDescriptClient` stands in for the drive in other packages' tests.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

API_BASE = "https://descriptapi.com/v1"
PATH_STATUS = "/status"
PATH_PROJECTS = "/projects"
PATH_PROJECT = "/projects/{project_id}"
PATH_EXPORT_TRANSCRIPT = "/export/transcript"

#: Projects per page; Descript allows at most 100.
PAGE_SIZE = 100
#: A stop for a cursor that never ends.
MAX_PAGES = 100
#: How long to wait after a 429 that names no ``Retry-After`` (seconds).
DEFAULT_RETRY_AFTER_S = 30.0
#: Rate headers Descript sends on a 429 (none on a 200, as observed).
HEADER_RETRY_AFTER = "Retry-After"
HEADER_REMAINING = "X-RateLimit-Remaining"
HEADER_CONSUMED = "X-RateLimit-Consumed"

ACCEPT_JSON = "application/json"
ACCEPT_TEXT = "text/markdown, text/plain, */*"


class Project(BaseModel):
    """One project in the drive, as the listing shows it."""

    model_config = ConfigDict(extra="ignore")

    id: str
    name: str
    created_at: str
    updated_at: str
    folder_path: str = ""


class Composition(BaseModel):
    """One composition (timeline) inside a project."""

    model_config = ConfigDict(extra="ignore")

    id: str
    name: str = ""
    duration: float = 0.0
    media_type: str = ""


class ProjectDetail(Project):
    """A project with its compositions and media files."""

    compositions: list[Composition] = []
    media_files: dict[str, dict[str, Any]] = {}


class DriveStatus(BaseModel):
    """Which drive the key opens."""

    model_config = ConfigDict(extra="ignore")

    drive_id: str | None = None
    drive_name: str | None = None
    api_version: str = ""


class DescriptError(RuntimeError):
    """Descript could not be read: network, status or answer shape."""

    def __init__(
        self, message: str, *, status: int | None = None, retry_after_s: float | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after_s = retry_after_s


class DescriptAuthError(DescriptError):
    """The key was refused (401/403)."""


class DescriptRateLimited(DescriptError):
    """Too many requests (429); ``retry_after_s`` says how long to wait.

    ``remaining`` / ``consumed`` are Descript's ``X-RateLimit-*`` counts when it
    sent them.  ``retry_after_given`` is ``False`` when ``retry_after_s`` is only
    :data:`DEFAULT_RETRY_AFTER_S` because the answer named no ``Retry-After``.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retry_after_s: float | None = None,
        remaining: int | None = None,
        consumed: int | None = None,
        retry_after_given: bool | None = None,
    ) -> None:
        super().__init__(message, status=status, retry_after_s=retry_after_s)
        self.remaining = remaining
        self.consumed = consumed
        self.retry_after_given = (
            retry_after_s is not None if retry_after_given is None else retry_after_given
        )


def _retry_after_header(response: httpx.Response) -> float | None:
    """``Retry-After`` in seconds; ``None`` if missing, zero or in the HTTP-date form.

    ``0`` is treated like a missing header (conservative: wait the default).
    """
    value = response.headers.get(HEADER_RETRY_AFTER)
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if seconds > 0 else None


def _header_int(response: httpx.Response, name: str) -> int | None:
    value = response.headers.get(name)
    if value is None:
        return None
    try:
        return int(float(value.strip()))
    except ValueError:
        return None


def _error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return ""
    if isinstance(body, dict) and isinstance(body.get("message"), str):
        return body["message"]
    return ""


class DescriptClient:
    """A narrow async client over Descript's REST API."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = API_BASE,
        timeout_s: float = 90.0,
        client: httpx.AsyncClient | None = None,
        before_request: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        #: Awaited before every HTTP request (each page counts); the syncer paces with it.
        self.before_request = before_request
        self._api_key = api_key
        self._timeout = httpx.Timeout(timeout_s, connect=10.0)
        self._client = client if client is not None else httpx.AsyncClient(timeout=self._timeout)
        #: The last ``X-RateLimit-*`` counts seen on any answer (``remaining``,
        #: ``consumed``, ``seen_at``); ``None`` until Descript sends them.
        self.last_rate_info: dict[str, Any] | None = None

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self, accept: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}", "Accept": accept}

    def _note_rate_headers(self, response: httpx.Response) -> None:
        remaining = _header_int(response, HEADER_REMAINING)
        consumed = _header_int(response, HEADER_CONSUMED)
        if remaining is None and consumed is None:
            return
        self.last_rate_info = {
            "remaining": remaining,
            "consumed": consumed,
            "seen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        accept: str = ACCEPT_JSON,
    ) -> httpx.Response:
        if self.before_request is not None:
            await self.before_request()
        try:
            response = await self._client.request(
                method,
                self.base_url + path,
                params=params,
                json=json,
                headers=self._headers(accept),
                timeout=self._timeout,
            )
            self._note_rate_headers(response)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (401, 403):
                raise DescriptAuthError(
                    f"{method} {path} was refused ({status})", status=status
                ) from exc
            if status == 429:
                retry_after = _retry_after_header(exc.response)
                raise DescriptRateLimited(
                    f"{method} {path} is rate limited",
                    status=status,
                    retry_after_s=DEFAULT_RETRY_AFTER_S if retry_after is None else retry_after,
                    remaining=_header_int(exc.response, HEADER_REMAINING),
                    consumed=_header_int(exc.response, HEADER_CONSUMED),
                    retry_after_given=retry_after is not None,
                ) from exc
            message = _error_message(exc.response)
            raise DescriptError(
                f"{method} {path} answered {status}: {message}", status=status
            ) from exc
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise DescriptError(f"{method} {path} failed: {exc!r}") from exc
        return response

    async def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        response = await self._request(method, path, **kwargs)
        try:
            return response.json()
        except ValueError as exc:
            raise DescriptError(f"{method} {path} answered no JSON: {exc!r}") from exc

    async def status(self) -> DriveStatus:
        body = await self._json("GET", PATH_STATUS)
        try:
            return DriveStatus.model_validate(body)
        except ValueError as exc:
            raise DescriptError(f"GET {PATH_STATUS} answered an odd shape: {exc!r}") from exc

    async def list_projects(
        self,
        *,
        updated_after: str | None = None,
        sort: str = "updated_at",
        direction: str = "asc",
        page_size: int = PAGE_SIZE,
    ) -> list[Project]:
        """Every project, following ``pagination.next_cursor`` (at most ``MAX_PAGES`` pages)."""
        projects: list[Project] = []
        cursor: str | None = None
        for _ in range(MAX_PAGES):
            params: dict[str, Any] = {"sort": sort, "direction": direction, "limit": page_size}
            if updated_after:
                params["updated_after"] = updated_after
            if cursor:
                params["cursor"] = cursor
            body = await self._json("GET", PATH_PROJECTS, params=params)
            try:
                projects.extend(Project.model_validate(item) for item in body["data"])
                pagination = body.get("pagination") or {}
                cursor = pagination.get("next_cursor") if isinstance(pagination, dict) else None
            except (KeyError, TypeError, AttributeError, ValueError) as exc:
                raise DescriptError(f"GET {PATH_PROJECTS} answered an odd shape: {exc!r}") from exc
            if not cursor:
                return projects
        logger.warning("Descript project listing stopped after %d pages", MAX_PAGES)
        return projects

    async def get_project(self, project_id: str) -> ProjectDetail:
        path = PATH_PROJECT.format(project_id=project_id)
        body = await self._json("GET", path)
        try:
            return ProjectDetail.model_validate(body)
        except ValueError as exc:
            raise DescriptError(f"GET {path} answered an odd shape: {exc!r}") from exc

    async def export_transcript(
        self,
        project_id: str,
        composition_id: str | None = None,
        *,
        fmt: str = "markdown",
        speaker_labels: str = "changes",
    ) -> str:
        body: dict[str, Any] = {"project_id": project_id}
        if composition_id is not None:
            body["composition_id"] = composition_id
        body.update(
            {
                "format": fmt,
                "include_speaker_labels": speaker_labels,
                "include_markers": False,
                "timecodes": {"on_paragraphs": True, "on_speakers": True},
            }
        )
        response = await self._request(
            "POST", PATH_EXPORT_TRANSCRIPT, json=body, accept=ACCEPT_TEXT
        )
        content_type = response.headers.get("content-type", "")
        if content_type.split(";")[0].strip().lower() == "application/json":
            raise DescriptError("transcript export answered JSON instead of text")
        return response.text


class FakeDescriptClient:
    """A drive for tests: canned projects and transcripts, optional failure."""

    def __init__(
        self,
        projects: list[ProjectDetail] | None = None,
        transcripts: dict[tuple[str, str | None], str] | None = None,
        *,
        drive_name: str = "Fake Drive",
        fail: Exception | None = None,
    ) -> None:
        self.projects: list[ProjectDetail] = list(projects or [])
        self.transcripts: dict[tuple[str, str | None], str] = dict(transcripts or {})
        self.drive_name = drive_name
        self.fail = fail
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _record(self, name: str, **kwargs: Any) -> None:
        self.calls.append((name, kwargs))
        if self.fail is not None:
            raise self.fail

    async def aclose(self) -> None:
        return None

    async def status(self) -> DriveStatus:
        self._record("status")
        return DriveStatus(drive_id="fake-drive", drive_name=self.drive_name, api_version="v1")

    async def list_projects(
        self,
        *,
        updated_after: str | None = None,
        sort: str = "updated_at",
        direction: str = "asc",
        page_size: int = PAGE_SIZE,
    ) -> list[Project]:
        self._record(
            "list_projects",
            updated_after=updated_after,
            sort=sort,
            direction=direction,
            page_size=page_size,
        )
        chosen = [
            project
            for project in self.projects
            if not updated_after or project.updated_at > updated_after
        ]
        chosen.sort(key=lambda project: getattr(project, sort), reverse=direction == "desc")
        fields = set(Project.model_fields)
        return [Project.model_validate(project.model_dump(include=fields)) for project in chosen]

    async def get_project(self, project_id: str) -> ProjectDetail:
        self._record("get_project", project_id=project_id)
        for project in self.projects:
            if project.id == project_id:
                return project.model_copy(deep=True)
        raise DescriptError(f"GET /projects/{project_id} answered 404: not found", status=404)

    async def export_transcript(
        self,
        project_id: str,
        composition_id: str | None = None,
        *,
        fmt: str = "markdown",
        speaker_labels: str = "changes",
    ) -> str:
        self._record(
            "export_transcript",
            project_id=project_id,
            composition_id=composition_id,
            fmt=fmt,
            speaker_labels=speaker_labels,
        )
        for key in ((project_id, composition_id), (project_id, None)):
            if key in self.transcripts:
                return self.transcripts[key]
        raise DescriptError(f"no transcript for {project_id}/{composition_id}", status=404)
