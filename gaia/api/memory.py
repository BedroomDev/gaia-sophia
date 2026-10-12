"""Feeding Gaia's memory from a browser: the ``/memory`` page and its API.

``GET /memory`` serves the page.  ``POST /memory/upload`` takes a batch of
transcripts or recordings with their event metadata, writes them below
``knowledge/inbox/<event-slug>/<batch-id>/`` (with a ``_meta.yaml``) and hands
the folder to the :class:`~gaia.rag.pipeline.PipelineRunner`, which turns it
into session files and passages in the background.  ``/memory/jobs`` reports
those runs, ``/memory/sessions`` what she remembers so far.
``/memory/descript/folders`` shows and sets which drive folders she reads.

The Basic Auth middleware (or the upload token) guards every route; the
mutating ones additionally refuse requests a browser marks as cross-site.
Uploads are streamed to disk in 1 MiB blocks and checked against the size and
count limits from the settings; a request whose ``Content-Length`` already
exceeds what the limits allow is refused before its body is parsed.  Only the
file extension decides what a file is; text files must also look like text.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import shutil
import unicodedata
import zipfile
from collections import Counter
from collections.abc import Callable, Coroutine
from datetime import date as date_type
from pathlib import Path, PurePosixPath
from typing import Annotated, Any

import yaml
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, Response
from fastapi.routing import APIRoute
from pydantic import BaseModel, ValidationError

from gaia.api import dashboard as dashboard_api
from gaia.api import state as app_state
from gaia.api.deps import verify_same_site
from gaia.descript.client import DescriptError
from gaia.rag import formats, schema
from gaia.rag.chunker import parse_front_matter
from gaia.rag.pipeline import INBOX_DIR, JobFile, kind_of, new_job_id
from gaia.rag.schema import META_FILE, SESSIONS_DIR, SessionMeta, folder_defaults
from gaia.rag.transcribe import MEDIA_SUFFIXES

logger = logging.getLogger(__name__)

router = APIRouter(tags=["memory"])

#: Text formats the prep step can turn into session files.
TEXT_SUFFIXES = frozenset(formats.SUPPORTED)
#: Longest stored file name, extension included.
MAX_NAME_CHARS = 120
#: How much of a text file must decode as UTF-8.
SNIFF_BYTES = 4096
#: Upload streaming block size.
CHUNK_BYTES = 1 << 20
#: The metadata keys written to ``_meta.yaml``, in this order.
META_KEYS = ("event", "date", "location", "speakers", "language", "session")
#: Longest event, location or session name.
MAX_FIELD_CHARS = 120
#: At most this many speakers, each at most :data:`MAX_SPEAKER_CHARS` long.
MAX_SPEAKERS = 32
MAX_SPEAKER_CHARS = 60
#: How many inbox files ``/memory/sessions`` lists at most.
MAX_PENDING = 200
#: At most this many watched Descript folders, each at most this long.
MAX_WATCHED_FOLDERS = 200
MAX_FOLDER_CHARS = 500

_LANGUAGE_RE = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})?$")
_WHITESPACE_RE = re.compile(r"\s+")
_SUMMARY_RE = re.compile(r"^## Summary\s*$", re.M)

UNAVAILABLE = "Her memory is not available on this server"
DESCRIPT_UNAVAILABLE = "Descript is not configured on this server."
SYNC_RUNNING = "A sync is already running."

#: What ``GET /memory/descript`` answers without a Descript key.
NOT_CONFIGURED_SNAPSHOT: dict[str, Any] = {
    "configured": False,
    "state": "not configured",
    "running": False,
    "drive": "",
    "last_sync": "",
    "last_full": "",
    "last_error": "",
    "next_sync": "",
    "rate_limit": {
        "limited": False,
        "retry_at": "",
        "retry_after_s": 0.0,
        "remaining": None,
        "consumed": None,
        "limited_at": "",
        "strikes": 0,
        "limit_per_hour": 1000,
        "window_limit": None,
        "interval_s": 0.0,
        "calls_last_hour": 0,
    },
    "progress": None,
    "last_round": None,
    "poll_minutes": 0,
    "folders": [],
    "selection_made": False,
    "waiting": False,
    "folders_refreshed_at": "",
    "projects": 0,
    "counts": {},
    "entries": [],
}


class ForceRequest(BaseModel):
    project_id: str
    composition_id: str


class WatchedFoldersRequest(BaseModel):
    watched: list[str]


# ----------------------------------------------------------------- helpers


def _bad_request(detail: Any) -> HTTPException:
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)


def parse_batch_meta(
    event: str,
    date: str = "",
    location: str = "",
    speakers: str = "",
    language: str = "",
    session: str = "",
) -> dict[str, Any]:
    """Validate the form fields; return only the set keys (``event`` always).

    Raises a 400 :class:`HTTPException` with an English sentence on bad input.
    """
    event = (event or "").strip()
    if not event:
        raise _bad_request("The event name is required.")
    if len(event) > MAX_FIELD_CHARS:
        raise _bad_request(f"The event name is longer than {MAX_FIELD_CHARS} characters.")
    meta: dict[str, Any] = {"event": event}

    date = (date or "").strip()
    if date:
        try:
            meta["date"] = date_type.fromisoformat(date).isoformat()
        except ValueError:
            raise _bad_request("The date must look like 2025-07-10.") from None

    for key, value in (("location", location), ("session", session)):
        value = (value or "").strip()
        if len(value) > MAX_FIELD_CHARS:
            raise _bad_request(f"The {key} is longer than {MAX_FIELD_CHARS} characters.")
        if value:
            meta[key] = value

    names = [name.strip() for name in (speakers or "").split(",") if name.strip()]
    if len(names) > MAX_SPEAKERS:
        raise _bad_request(f"At most {MAX_SPEAKERS} speakers are allowed.")
    if any(len(name) > MAX_SPEAKER_CHARS for name in names):
        raise _bad_request(f"A speaker name is longer than {MAX_SPEAKER_CHARS} characters.")
    if names:
        meta["speakers"] = names

    language = (language or "").strip()
    if language:
        if not _LANGUAGE_RE.match(language):
            raise _bad_request("The language must be a code like en or pt-BR.")
        meta["language"] = language

    return {key: meta[key] for key in META_KEYS if key in meta}


def safe_filename(name: str | None) -> str | None:
    """A harmless file name for an upload, or ``None`` if it must be refused.

    Drops any directory part, control characters and repeated whitespace;
    refuses hidden files, Office lock files, ``_meta.yaml`` and unknown
    extensions; shortens the stem so the name fits :data:`MAX_NAME_CHARS`.
    """
    if not name:
        return None
    base = PurePosixPath(name.replace("\\", "/")).name
    base = unicodedata.normalize("NFC", base)
    base = "".join(c for c in base if not unicodedata.category(c).startswith("C"))
    base = _WHITESPACE_RE.sub(" ", base).strip()
    if not base or base.startswith(".") or base.startswith("~$") or base == META_FILE:
        return None
    path = PurePosixPath(base)
    suffix = path.suffix.lower()
    if suffix not in TEXT_SUFFIXES | MEDIA_SUFFIXES:
        return None
    stem = path.name[: -len(path.suffix)].strip()
    stem = stem[: MAX_NAME_CHARS - len(suffix)].strip()
    if not stem:
        return None
    return stem + suffix


def free_path(directory: Path, stem: str, suffix: str) -> Path:
    """``directory/stem+suffix``, numbered up (``stem-2``, …) if that name is taken."""
    path = directory / f"{stem}{suffix}"
    counter = 2
    while path.exists() or path.with_name(path.name + ".part").exists():
        path = directory / f"{stem}-{counter}{suffix}"
        counter += 1
    return path


def _looks_like(path: Path, suffix: str) -> bool:
    """Whether a written text file is what its extension claims."""
    if suffix == ".docx":
        return zipfile.is_zipfile(path)
    with path.open("rb") as handle:
        head = handle.read(SNIFF_BYTES)
    try:
        head.decode("utf-8")
    except UnicodeDecodeError as exc:
        # A multi-byte character cut off at the end of the sniff window is fine.
        if exc.start < len(head) - 3 or len(head) < SNIFF_BYTES:
            return False
    return True


def upload_too_large(request: Request) -> bool:
    """Whether the declared ``Content-Length`` exceeds the whole upload allowance.

    The allowance is every file at its maximum size plus 1 MiB for the form
    fields and multipart framing.  A missing or unreadable header passes; the
    per-file streaming limit still applies.
    """
    try:
        declared = int(request.headers.get("content-length", ""))
    except ValueError:
        return False
    settings = request.app.state.settings
    allowed = (settings.upload_max_files * settings.upload_max_file_mb + 1) * 1024 * 1024
    return declared > allowed


class UploadRoute(APIRoute):
    """Checks the declared request size before FastAPI parses the multipart body."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def checked(request: Request) -> Response:
            if upload_too_large(request):
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail="The upload is larger than the server accepts.",
                )
            return await handler(request)

        return checked


def _pipeline(request: Request) -> Any | None:
    return app_state.get(request, "pipeline")


def _descript(request: Request) -> Any | None:
    return app_state.get(request, "descript")


def _descript_or_503(request: Request) -> Any:
    syncer = _descript(request)
    if syncer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=DESCRIPT_UNAVAILABLE
        )
    return syncer


def _knowledge_dir(request: Request) -> Path:
    return Path(request.app.state.settings.knowledge_dir)


# ------------------------------------------------------------------ routes


@router.get("/memory", include_in_schema=False)
async def memory_page() -> FileResponse:
    """Serve the memory upload page."""
    return dashboard_api.page_response("memory")


@router.get("/memory/status")
async def memory_status(request: Request) -> dict[str, Any]:
    """What the page may offer: formats, limits, keys, the queue and her size."""
    settings = request.app.state.settings
    pipeline = _pipeline(request)
    media = bool(settings.elevenlabs_api_key)
    snapshot = pipeline.snapshot() if pipeline is not None else {"running": None, "queued": 0}
    store = app_state.get(request, "store")
    knowledge: dict[str, Any] | None
    try:
        knowledge = {"chunks": store.count()} if store is not None else None
    except Exception:
        logger.exception("Could not count knowledge chunks")
        knowledge = None
    return {
        "enabled": pipeline is not None,
        "media": media,
        "distill": bool(settings.openrouter_api_key),
        "text_suffixes": sorted(TEXT_SUFFIXES),
        "media_suffixes": sorted(MEDIA_SUFFIXES) if media else [],
        "max_file_mb": settings.upload_max_file_mb,
        "max_files": settings.upload_max_files,
        "running": snapshot.get("running"),
        "queued": snapshot.get("queued", 0),
        "knowledge": knowledge,
    }


async def upload(
    request: Request,
    files: Annotated[list[UploadFile], File()],
    event: str = Form(...),
    date: str = Form(""),
    location: str = Form(""),
    speakers: str = Form(""),
    language: str = Form(""),
    session: str = Form(""),
) -> dict[str, Any]:
    """Store one batch in the inbox and queue it for the pipeline."""
    pipeline = _pipeline(request)
    if pipeline is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=UNAVAILABLE)
    settings = request.app.state.settings
    meta = parse_batch_meta(event, date, location, speakers, language, session)
    if len(files) > settings.upload_max_files:
        raise _bad_request(f"At most {settings.upload_max_files} files can be uploaded at a time.")

    knowledge = _knowledge_dir(request)
    batch_dir = knowledge / INBOX_DIR / schema.slugify(meta["event"]) / new_job_id()
    batch_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = settings.upload_max_file_mb * 1024 * 1024
    media_ok = bool(settings.elevenlabs_api_key)

    accepted: list[JobFile] = []
    rejected: list[dict[str, str]] = []
    for item in files:
        original = item.filename or ""
        reason = await _store_upload(item, batch_dir, max_bytes, media_ok, accepted)
        if reason:
            rejected.append({"name": original, "reason": reason})
        with contextlib.suppress(Exception):
            await item.close()

    if not accepted:
        shutil.rmtree(batch_dir, ignore_errors=True)
        raise _bad_request({"detail": "no usable file", "rejected": rejected})

    (batch_dir / META_FILE).write_text(
        yaml.safe_dump(meta, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    job = pipeline.submit(
        meta["event"], batch_dir.relative_to(knowledge).as_posix(), meta, accepted
    )
    return {"job": job.model_dump(), "rejected": rejected}


async def _store_upload(
    item: UploadFile,
    batch_dir: Path,
    max_bytes: int,
    media_ok: bool,
    accepted: list[JobFile],
) -> str:
    """Write one upload into ``batch_dir``; return why it was refused, or ``""``."""
    name = safe_filename(item.filename)
    if name is None:
        return "not an accepted file name or type"
    suffix = PurePosixPath(name).suffix
    is_media = suffix in MEDIA_SUFFIXES
    if is_media and not media_ok:
        return "no transcription key on the server"
    target = free_path(batch_dir, name[: -len(suffix)], suffix)
    if target.resolve().parent != batch_dir.resolve():
        return "not an accepted file name"
    part = target.with_name(target.name + ".part")
    size = 0
    too_big = False
    try:
        with part.open("wb") as handle:
            while chunk := await item.read(CHUNK_BYTES):
                size += len(chunk)
                if size > max_bytes:
                    too_big = True
                    break
                await asyncio.to_thread(handle.write, chunk)
        if too_big:
            part.unlink(missing_ok=True)
            return f"larger than {max_bytes // (1024 * 1024)} MiB"
        if not is_media and not await asyncio.to_thread(_looks_like, part, suffix):
            part.unlink(missing_ok=True)
            return "not a text file"
        os.replace(part, target)
    except OSError:
        logger.exception("Could not store the upload %s", target)
        part.unlink(missing_ok=True)
        return "could not be stored"
    accepted.append(JobFile(name=target.name, size=size, kind=kind_of(target.name)))
    return ""


# FastAPI parses the form before any dependency runs, so the size check lives in
# the route class.
router.add_api_route(
    "/memory/upload",
    upload,
    methods=["POST"],
    dependencies=[Depends(verify_same_site)],
    route_class_override=UploadRoute,
)


@router.get("/memory/jobs")
async def list_jobs(request: Request) -> dict[str, Any]:
    """The recent pipeline jobs, newest first."""
    pipeline = _pipeline(request)
    if pipeline is None:
        return {"jobs": []}
    return {"jobs": [job.model_dump() for job in pipeline.list()]}


@router.get("/memory/jobs/{job_id}")
async def get_job(request: Request, job_id: str) -> dict[str, Any]:
    """One job, or a 404."""
    pipeline = _pipeline(request)
    job = pipeline.get(job_id) if pipeline is not None else None
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="There is no such job.")
    return job.model_dump()


@router.post("/memory/jobs/{job_id}/retry", dependencies=[Depends(verify_same_site)])
async def retry_job(request: Request, job_id: str) -> dict[str, Any]:
    """Queue the batch of a job again."""
    pipeline = _pipeline(request)
    if pipeline is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=UNAVAILABLE)
    try:
        job = pipeline.retry(job_id)
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="There is no such job."
        ) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
    return {"job": job.model_dump()}


@router.get("/memory/descript")
async def descript_status(request: Request) -> dict[str, Any]:
    """The state of the Descript sync, or a "not configured" placeholder."""
    syncer = _descript(request)
    if syncer is None:
        return dict(NOT_CONFIGURED_SNAPSHOT)
    return dict(syncer.snapshot())


@router.post("/memory/descript/sync", dependencies=[Depends(verify_same_site)])
async def descript_sync(request: Request) -> dict[str, Any]:
    """Ask the sync for a full round now."""
    syncer = _descript_or_503(request)
    if not syncer.request_sync(full=True):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=SYNC_RUNNING)
    return {"started": True, **syncer.snapshot()}


@router.post("/memory/descript/force", dependencies=[Depends(verify_same_site)])
async def descript_force(request: Request, body: ForceRequest) -> dict[str, Any]:
    """Export one known composition again, past the length and duplicate checks."""
    syncer = _descript_or_503(request)
    entry = syncer.manifest.projects.get(body.project_id)
    if entry is None or body.composition_id not in entry.compositions:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="There is no such composition in the sync manifest.",
        )
    if syncer.running or not syncer.force(body.project_id, body.composition_id):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=SYNC_RUNNING)
    return {"started": True}


@router.get("/memory/descript/folders")
async def descript_folders(request: Request) -> dict[str, Any]:
    """The drive's folder tree and which folders she reads."""
    return _descript_or_503(request).folder_snapshot()


@router.put("/memory/descript/folders", dependencies=[Depends(verify_same_site)])
async def descript_set_folders(request: Request, body: WatchedFoldersRequest) -> dict[str, Any]:
    """Save which folders she reads; a full round follows."""
    syncer = _descript_or_503(request)
    if len(body.watched) > MAX_WATCHED_FOLDERS:
        raise _bad_request(f"At most {MAX_WATCHED_FOLDERS} folders can be watched.")
    if any(len(path) > MAX_FOLDER_CHARS for path in body.watched):
        raise _bad_request(f"A folder path is longer than {MAX_FOLDER_CHARS} characters.")
    await syncer.set_watched(body.watched)
    return syncer.folder_snapshot()


@router.post("/memory/descript/folders/refresh", dependencies=[Depends(verify_same_site)])
async def descript_refresh_folders(request: Request) -> dict[str, Any]:
    """List the drive again and rebuild only the folder index."""
    syncer = _descript_or_503(request)
    try:
        started = await syncer.refresh_folders()
    except DescriptError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from None
    if not started:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=SYNC_RUNNING)
    return syncer.folder_snapshot()


@router.get("/memory/sessions")
async def sessions(request: Request) -> dict[str, Any]:
    """The session files she remembers, grouped totals and what waits in the inbox."""
    store = app_state.get(request, "store")
    return await asyncio.to_thread(list_sessions, _knowledge_dir(request), store)


# ---------------------------------------------------------------- overview


def _chunk_counts(store: Any | None) -> Counter[str]:
    if store is None:
        return Counter()
    try:
        return Counter(hit.source for hit in store.iter_chunks())
    except Exception:
        logger.exception("Could not count the chunks per source")
        return Counter()


def _title(front: dict[str, Any], body: str, stem: str) -> str:
    title = str(front.get("title") or "").strip()
    if title:
        return title
    for line in body.splitlines():
        if line.startswith("# "):
            heading = line[2:].strip()
            if heading:
                return heading
    return stem


def list_sessions(knowledge_dir: Path, store: Any | None) -> dict[str, Any]:
    """Every session file with its metadata, words and passages; events; the inbox."""
    knowledge_dir = Path(knowledge_dir)
    sessions_root = knowledge_dir / SESSIONS_DIR
    counts = _chunk_counts(store)
    rows: list[dict[str, Any]] = []
    paths = sorted(sessions_root.rglob("*.md")) if sessions_root.is_dir() else []
    for path in paths:
        relative_parts = path.relative_to(sessions_root).parts
        if any(part.startswith(".") for part in relative_parts) or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            logger.warning("Could not read %s", path)
            continue
        front, body = parse_front_matter(text)
        defaults = folder_defaults(path, sessions_root)
        meta = {**defaults, **{k: v for k, v in front.items() if v not in (None, "", [])}}
        title = _title(front, body, path.stem)
        try:
            normalised = SessionMeta.model_validate({**meta, "title": title})
            fields = {
                "date": normalised.date,
                "event": normalised.event,
                "location": normalised.location,
                "speakers": normalised.speakers,
                "language": normalised.language,
            }
        except ValidationError:
            logger.warning("Unusable metadata in %s", path)
            fields = {"date": "", "event": "", "location": "", "speakers": [], "language": ""}
        source = path.relative_to(knowledge_dir).as_posix()
        rows.append(
            {
                "source": source,
                "title": title,
                **fields,
                "words": len(body.split("## Transcript", 1)[-1].split()),
                "chunks": counts.get(source, 0),
                "distilled": _SUMMARY_RE.search(body) is not None,
            }
        )

    events: dict[str, dict[str, Any]] = {}
    latest: dict[str, str] = {}
    for row in rows:
        name = row["event"]
        entry = events.setdefault(name, {"event": name, "sessions": 0, "words": 0, "chunks": 0})
        entry["sessions"] += 1
        entry["words"] += row["words"]
        entry["chunks"] += row["chunks"]
        latest[name] = max(latest.get(name, ""), row["date"] or "")
    by_name = sorted(events.values(), key=lambda e: e["event"])
    ordered = sorted(by_name, key=lambda e: latest[e["event"]], reverse=True)

    pending: list[str] = []
    inbox = knowledge_dir / INBOX_DIR
    if inbox.is_dir():
        for path in sorted(inbox.rglob("*")):
            if len(pending) >= MAX_PENDING:
                break
            relative = path.relative_to(inbox)
            if any(part.startswith(".") for part in relative.parts):
                continue
            if path.name == META_FILE or not path.is_file():
                continue
            pending.append(path.relative_to(knowledge_dir).as_posix())

    return {
        "sessions": rows,
        "events": ordered,
        "pending": pending,
        "totals": {
            "sessions": len(rows),
            "words": sum(row["words"] for row in rows),
            "chunks": sum(row["chunks"] for row in rows),
        },
    }
