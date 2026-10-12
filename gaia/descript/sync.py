"""Keep Gaia's memory in step with the Descript drive.

:class:`DescriptSyncer` looks at the watched folders of the drive every few
minutes (or on "Sync now"), decides per composition whether it is new,
changed, unchanged, too short or a duplicate of a session she already knows,
writes the new transcripts as Markdown files with YAML front matter into
``knowledge/inbox/descript/<event>/<batch>/`` and hands each batch to the
memory pipeline.  What it saw and decided lives in ``data/descript_sync.json``.

* Polling, not webhooks: Descript's API has none.  A round lists only projects
  updated after ``cursor − CURSOR_OVERLAP_S``; "Sync now" lists everything.
* One sync at a time; a second request while one runs is refused, not queued.
* A refused key, a rate limit or a broken drive stops the round; what was
  written so far is still submitted and the cursor never moves past a project
  that failed.
* Everything blocking (file reads and writes, the duplicate search) runs in
  worker threads.
* A batch folder is named by its own :func:`~gaia.rag.pipeline.new_job_id`
  call when it is created; the pipeline's job gets a different id on submit.
  The link between the two is ``CompositionEntry.batch_dir`` / ``job_id``.
* A session file dropped without a replacement (the new text is too short or a
  duplicate) is followed by an ingest-only job, so its chunks leave the index.
* The watched folders are the selection saved on /memory
  (``SyncManifest.watched_folders``); without one, ``GAIA_DESCRIPT_FOLDERS``.
  The drive root ``""`` stands for the whole drive.
* Every listing without ``updated_after`` rebuilds the folder index
  (``SyncManifest.folders``).  While ``descript_require_selection`` is on and
  no selection is saved, a round only refreshes that index and exports nothing.
* While a round runs, ``DescriptSyncer.progress`` says what it is doing;
  ``SyncManifest.last_round`` keeps what the last round did (also a failed or
  waiting one).
* A 429 waits exactly Descript's ``Retry-After`` (doubled only without the
  header or when limited again within ``RATE_LIMIT_WINDOW_S``); the loop then
  goes on by itself.  ``CompositionEntry.checked_for`` lets the resumed round
  skip compositions already looked at for the project's current version.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml
from pydantic import BaseModel, ValidationError

from gaia.config import Settings
from gaia.descript.client import (
    DEFAULT_RETRY_AFTER_S,
    Composition,
    DescriptAuthError,
    DescriptError,
    DescriptRateLimited,
    Project,
)
from gaia.descript.transcript import normalise_transcript
from gaia.rag.dedupe import SessionTexts, comparable
from gaia.rag.pipeline import (
    INBOX_DIR,
    KIND_TEXT,
    STATE_ABORTED,
    STATE_DONE,
    JobFile,
    new_job_id,
)
from gaia.rag.pipeline import STATE_FAILED as JOB_FAILED
from gaia.rag.prep import ACTION_FAILED, ACTION_SKIPPED_DUPLICATE
from gaia.rag.schema import META_FILE, slugify

logger = logging.getLogger(__name__)

MANIFEST_FILE = "descript_sync.json"
INBOX_SUBDIR = "descript"
SOURCE = "descript"
CURSOR_OVERLAP_S = 120
#: Descript's documented budget: 1000 requests per hour per user.
DESCRIPT_LIMIT_PER_HOUR = 1000
#: A 429 this soon after the previous one counts as "limited again in the same
#: window" and doubles the wait (as does a 429 without ``Retry-After``).
RATE_LIMIT_WINDOW_S = 120.0
#: Doublings of the wait at most (2**4 times the base).
MAX_RATE_LIMIT_DOUBLINGS = 4
#: After the wait, the loop looks again this much later (Descript counts in seconds).
RATE_LIMIT_SLACK_S = 1.0
#: The window over which ``calls_last_hour`` counts the API calls.
CALL_WINDOW_S = 3600.0
INITIAL_DELAY_S = 20.0
MAX_ENTRIES_SHOWN = 20
TASK_NAME = "gaia-descript-sync"

STATE_QUEUED = "queued"
STATE_SYNCED = "synced"
STATE_DUPLICATE = "duplicate"
STATE_SKIPPED = "skipped"
STATE_FAILED = "failed"
STATE_ERROR = "error"
ENTRY_STATES = (
    STATE_QUEUED,
    STATE_SYNCED,
    STATE_DUPLICATE,
    STATE_SKIPPED,
    STATE_FAILED,
    STATE_ERROR,
)
#: Compositions in these states are looked at again, whatever their project says.
RETRY_STATES = frozenset({STATE_ERROR, STATE_FAILED})

SYNC_IDLE = "idle"
SYNC_RUNNING = "syncing"
SYNC_ERROR = "error"

UNAUTHORIZED_ERROR = "unauthorized — check GAIA_DESCRIPT_API_KEY"
RATE_LIMITED_WAITING = "rate limited, waiting"
WAITING_FOR_SELECTION = "waiting for a folder selection"

#: The drive root as a folder path: selecting it watches the whole drive.
ROOT_FOLDER = ""
ROOT_FOLDER_NAME = "(drive root)"


# ------------------------------------------------------------------ models


class CompositionEntry(BaseModel):
    """What the syncer knows about one composition."""

    composition_id: str
    name: str = ""
    duration_s: float = 0.0
    title: str = ""
    state: str = STATE_QUEUED
    reason: str = ""
    duplicate_of: str = ""
    score: float = 0.0
    text_sha256: str = ""
    words: int = 0
    speakers: list[str] = []
    batch_dir: str = ""
    file: str = ""
    session_path: str = ""
    job_id: str = ""
    synced_at: str = ""
    forced: bool = False
    #: The project ``updated_at`` this composition was last fully looked at for;
    #: a round resumed after an abort skips it while the project is unchanged.
    checked_for: str = ""


class ProjectEntry(BaseModel):
    """What the syncer knows about one project and its compositions."""

    project_id: str
    name: str
    folder_path: str = ""
    event: str = ""
    created_at: str = ""
    updated_at: str = ""
    seen_at: str = ""
    shares_media_with: list[str] = []
    media_files: list[str] = []
    compositions: dict[str, CompositionEntry] = {}


class SyncManifest(BaseModel):
    """``data/descript_sync.json``."""

    version: int = 1
    cursor: str = ""
    last_sync: str = ""
    last_full: str = ""
    last_error: str = ""
    drive_id: str = ""
    drive_name: str = ""
    #: The folder selection from /memory; ``None`` = ``GAIA_DESCRIPT_FOLDERS``, ``[]`` = none.
    watched_folders: list[str] | None = None
    #: Folder path → number of projects directly in it (from the last full listing).
    folders: dict[str, int] = {}
    folders_refreshed_at: str = ""
    projects: dict[str, ProjectEntry] = {}
    #: What the last round did (:func:`round_summary`); ``None`` before the first.
    last_round: dict[str, Any] | None = None


@dataclass
class SyncRound:
    """What one round did."""

    full: bool
    seen: int = 0
    unchanged: int = 0
    exported: int = 0
    queued: int = 0
    skipped: int = 0
    duplicates: int = 0
    waiting: bool = False
    calls: int = 0
    errors: list[str] = field(default_factory=list)
    jobs: list[str] = field(default_factory=list)


@dataclass
class _Batch:
    """One inbox batch folder of a round: all new compositions of one event."""

    event: str
    relative: str
    files: list[JobFile] = field(default_factory=list)
    entries: list[CompositionEntry] = field(default_factory=list)


# ----------------------------------------------------------------- helpers


def folder_list(value: str) -> list[str]:
    """``"a; b;;c"`` → ``["a", "b", "c"]``."""
    return [part.strip() for part in (value or "").split(";") if part.strip()]


def event_map(value: str) -> dict[str, str]:
    """``"folder=Event;other=Other"`` → ``{"folder": "Event", "other": "Other"}``."""
    mapping: dict[str, str] = {}
    for part in (value or "").split(";"):
        if "=" not in part:
            continue
        folder, event = part.split("=", 1)
        folder, event = folder.strip(), event.strip()
        if folder and event:
            mapping[folder] = event
    return mapping


def _below(folder_path: str, folder: str) -> bool:
    """Whether ``folder_path`` is ``folder`` or lies below it; the root ``""`` holds everything."""
    return folder == ROOT_FOLDER or folder_path == folder or folder_path.startswith(folder + "/")


def watched_root(folder_path: str, folders: list[str]) -> str | None:
    """The longest watched folder that holds ``folder_path``, else ``None``."""
    matches = [folder for folder in folders if _below(folder_path, folder)]
    return max(matches, key=len) if matches else None


def folder_sort_key(path: str) -> list[str]:
    """Sort key that keeps a folder right before its subfolders (the root first)."""
    return path.split("/") if path else []


def normalise_folders(folders: list[str]) -> list[str]:
    """Trim end slashes, drop blanks and repeats; only an empty string ``""`` is the root.

    Spaces inside a path are kept as they are: drive folders can end in a space.
    """
    out: set[str] = set()
    for folder in folders:
        if folder == ROOT_FOLDER:
            out.add(ROOT_FOLDER)
            continue
        cleaned = folder.strip("/")
        if cleaned.strip():
            out.add(cleaned)
    return sorted(out, key=folder_sort_key)


def ancestors(path: str) -> list[str]:
    """``"a/b/c"`` → ``["", "a", "a/b"]``; the root has none."""
    if not path:
        return []
    parts = path.split("/")
    return [ROOT_FOLDER] + ["/".join(parts[:i]) for i in range(1, len(parts))]


def folder_tree(
    index: dict[str, int], projects: dict[str, ProjectEntry], watched: list[str]
) -> list[dict[str, Any]]:
    """One row per folder (with all its ancestors), aggregated over its subfolders."""
    paths: set[str] = {ROOT_FOLDER}
    paths.update(index)
    paths.update(p.folder_path for p in projects.values())
    paths.update(watched)
    for path in list(paths):
        paths.update(ancestors(path))
    watched_set = set(watched)
    rows: list[dict[str, Any]] = []
    for path in sorted(paths, key=folder_sort_key):
        total = sum(count for p, count in index.items() if _below(p, path))
        inside = [entry for entry in projects.values() if _below(entry.folder_path, path)]
        counts = dict.fromkeys(ENTRY_STATES, 0)
        for entry in inside:
            for centry in entry.compositions.values():
                if centry.state in counts:
                    counts[centry.state] += 1
        selected = path in watched_set
        inherited = not selected and any(a in watched_set for a in ancestors(path))
        rows.append(
            {
                "path": path,
                "name": path.split("/")[-1] if path else ROOT_FOLDER_NAME,
                "depth": len(path.split("/")) if path else 0,
                "projects": total,
                "seen": len(inside),
                "counts": counts,
                "pending": max(total - len(inside), 0),
                "selected": selected,
                "inherited": inherited,
                "watched": selected or inherited,
            }
        )
    return rows


def event_for(
    project_name: str, folder_path: str, folders: list[str], mapping: dict[str, str]
) -> str:
    """Event of a project: mapped folder (longest prefix) > first subfolder > project name."""
    mapped = [folder for folder in mapping if folder_path and _below(folder_path, folder)]
    if mapped:
        return mapping[max(mapped, key=len)]
    root = watched_root(folder_path, folders)
    if root is not None and folder_path != root:
        segment = folder_path[len(root) :].lstrip("/").split("/")[0].strip()
        if segment:
            return segment
    return project_name


def title_for(project: Project, composition: Composition, count: int) -> str:
    """The project name, or ``"<project> — <composition>"`` when the project holds several."""
    name = composition.name.strip()
    if count <= 1 or not name or name == project.name:
        return project.name
    return f"{project.name} — {name}"


def inbox_filename(project: Project, composition: Composition, count: int) -> str:
    return slugify(title_for(project, composition, count)) + ".md"


def inbox_meta(
    project: Project,
    composition: Composition,
    count: int,
    event: str,
    speakers: list[str],
) -> dict[str, Any]:
    """The front matter of an inbox file (prep takes it over into the session file)."""
    meta: dict[str, Any] = {
        "title": title_for(project, composition, count),
        "date": project.created_at[:10],
        "event": event,
    }
    if speakers:
        meta["speakers"] = list(speakers)
    meta.update(
        {
            "source": SOURCE,
            "original": f"descript:{project.id}:{composition.id}",
            "duration_s": round(float(composition.duration or 0.0), 1),
            "descript_project": project.name,
            "descript_folder": project.folder_path,
        }
    )
    return meta


def render_inbox_file(meta: dict[str, Any], body: str) -> str:
    """Front matter and transcript — no ``# Title`` line (the title is in the front matter)."""
    front = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True)
    return f"---\n{front}---\n\n{body.strip()}\n"


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _iso_z(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _unlink(path: Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        path.unlink()


def rate_limit_defaults(interval_s: float = 0.0) -> dict[str, Any]:
    """The ``rate_limit`` part of the snapshot before any 429."""
    return {
        "limited": False,
        "retry_at": "",
        "retry_after_s": 0.0,
        "remaining": None,
        "consumed": None,
        "limited_at": "",
        "strikes": 0,
        "limit_per_hour": DESCRIPT_LIMIT_PER_HOUR,
        #: The window size the last 429 showed (``consumed + remaining``), else None.
        "window_limit": None,
        "interval_s": interval_s,
        "calls_last_hour": 0,
    }


def round_summary(rnd: SyncRound, started: str, finished: str) -> dict[str, Any]:
    """``last_round``: the round's counters plus when it ran and how long."""
    try:
        duration_s = round(
            max((_parse_time(finished) - _parse_time(started)).total_seconds(), 0.0), 1
        )
    except ValueError:
        duration_s = 0.0
    return {**asdict(rnd), "started": started, "finished": finished, "duration_s": duration_s}


# ------------------------------------------------------------------ syncer


class DescriptSyncer:
    """Polls the drive and feeds new transcripts into the memory pipeline."""

    def __init__(
        self,
        settings: Settings,
        client: Any,
        pipeline: Any,
        *,
        manifest_path: Path | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.settings = settings
        self.client = client
        self.pipeline = pipeline
        self.manifest_path = (
            Path(manifest_path) if manifest_path else Path(settings.data_dir) / MANIFEST_FILE
        )
        self._now = now or (lambda: datetime.now(UTC))
        self.manifest = SyncManifest()
        self._lock = asyncio.Lock()
        self._wake = asyncio.Event()
        #: Set with ``_wake`` when the loop should only recompute its wait (a 429 outside a round).
        self._retime = False
        self._full_requested = False
        self._forced: list[tuple[str, str]] = []
        self._retry_not_before: float = 0.0
        self._rate_limit_strikes = 0
        #: ``time.monotonic()`` of the last 429; ``None`` before the first.
        self._limited_mono: float | None = None
        #: What the last 429 said (for the /memory page); see :func:`rate_limit_defaults`.
        self._rate_limit: dict[str, Any] = rate_limit_defaults()
        self._last_call: float | None = None
        #: ``time.monotonic()`` of every API call in the last hour.
        self._call_times: deque[float] = deque()
        #: The round whose API calls the pacer counts; ``None`` outside the round body.
        self._current: SyncRound | None = None
        self._task: asyncio.Task[None] | None = None
        self._dropped: list[str] = []
        self.state = SYNC_IDLE
        self.initial_delay_s = INITIAL_DELAY_S
        self.next_sync = ""
        #: What the running round is doing (for the /memory page); ``None`` between rounds.
        self.progress: dict[str, Any] | None = None

    # ------------------------------------------------------------ manifest

    @property
    def knowledge(self) -> Path:
        return Path(self.settings.knowledge_dir)

    def _iso_now(self) -> str:
        return self._now().astimezone(UTC).isoformat(timespec="seconds")

    def load(self) -> None:
        """Read the manifest; an unreadable one starts fresh (with a warning)."""
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self.manifest = SyncManifest.model_validate(data)
        except FileNotFoundError:
            self.manifest = SyncManifest()
        except (OSError, ValueError, ValidationError):
            logger.warning("unreadable %s — starting fresh", self.manifest_path)
            self.manifest = SyncManifest()

    def _dump(self) -> str:
        return self.manifest.model_dump_json(indent=2) + "\n"

    def _write(self, text: str) -> None:
        # one tmp file per write: a selection save may run next to a round
        tmp = self.manifest_path.with_name(f"{self.manifest_path.name}.{uuid4().hex}.tmp")
        try:
            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, self.manifest_path)
        except OSError:
            logger.exception("could not write %s", self.manifest_path)
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)

    def _save(self) -> None:
        """Write the manifest atomically."""
        self._write(self._dump())

    async def _asave(self) -> None:
        """:meth:`_save` from the event loop: serialise here, write in a thread."""
        await asyncio.to_thread(self._write, self._dump())

    # ----------------------------------------------------------- lifecycle

    async def start(self) -> None:
        self.load()
        if self._task is None or self._task.done():
            if self._poll_seconds() is not None:  # the first look comes after the delay
                self.next_sync = (
                    (self._now() + timedelta(seconds=self.initial_delay_s))
                    .astimezone(UTC)
                    .isoformat(timespec="seconds")
                )
            self._task = asyncio.create_task(self._run(), name=TASK_NAME)

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self.state = SYNC_IDLE

    @property
    def running(self) -> bool:
        return self._lock.locked()

    def request_sync(self, *, full: bool = True) -> bool:
        """Ask the loop for a round; ``False`` while one is running."""
        if self._lock.locked():
            return False
        self._full_requested = self._full_requested or full
        self._wake.set()
        return True

    def force(self, project_id: str, composition_id: str) -> bool:
        """Export one known composition next round, past the length and duplicate checks."""
        if self._lock.locked():
            return False
        project = self.manifest.projects.get(project_id)
        if project is None or composition_id not in project.compositions:
            return False
        if (project_id, composition_id) not in self._forced:
            self._forced.append((project_id, composition_id))
        self._wake.set()
        return True

    # ------------------------------------------------------------- folders

    def watched(self) -> list[str]:
        """The watched folders: the saved selection, else ``GAIA_DESCRIPT_FOLDERS``."""
        if self.manifest.watched_folders is not None:
            return list(self.manifest.watched_folders)
        return folder_list(self.settings.descript_folders)

    @property
    def selection_made(self) -> bool:
        return self.manifest.watched_folders is not None

    def may_export(self) -> bool:
        """Whether rounds export anything (or only refresh the folder index)."""
        return self.selection_made or not self.settings.descript_require_selection

    async def set_watched(self, folders: list[str]) -> list[str]:
        """Save the folder selection and ask for a full round."""
        self.manifest.watched_folders = normalise_folders(folders)
        self._full_requested = True
        self._wake.set()
        await self._asave()
        return list(self.manifest.watched_folders)

    def _index_folders(self, projects: list[Project]) -> None:
        """Rebuild the folder index from a complete listing."""
        counts: dict[str, int] = {}
        for p in projects:
            counts[p.folder_path] = counts.get(p.folder_path, 0) + 1
        self.manifest.folders = {path: counts[path] for path in sorted(counts, key=folder_sort_key)}
        self.manifest.folders_refreshed_at = self._iso_now()

    async def _pace(self, rnd: SyncRound | None = None) -> None:
        """Wait until ``descript_min_call_interval_s`` has passed since the last API call."""
        interval = float(self.settings.descript_min_call_interval_s or 0)
        if self._last_call is not None and interval > 0:
            rest = interval - (time.monotonic() - self._last_call)
            if rest > 0:
                await asyncio.sleep(rest)
        self._last_call = time.monotonic()
        self._call_times.append(self._last_call)
        self._prune_calls(self._last_call)
        if rnd is not None:
            rnd.calls += 1
            self._progress(rnd, calls=rnd.calls)

    def _prune_calls(self, now: float) -> None:
        while self._call_times and now - self._call_times[0] > CALL_WINDOW_S:
            self._call_times.popleft()

    def calls_last_hour(self) -> int:
        """API calls in the last :data:`CALL_WINDOW_S` seconds (not persisted)."""
        self._prune_calls(time.monotonic())
        return len(self._call_times)

    async def _pace_hook(self) -> None:
        """``before_request`` of a client that paces each HTTP request itself."""
        await self._pace(self._current)

    def _client_paces(self) -> bool:
        """Hand the pacer to the client if it takes one (the fake does not)."""
        if not hasattr(self.client, "before_request"):
            return False
        self.client.before_request = self._pace_hook
        return True

    async def _pace_call(self, rnd: SyncRound | None = None) -> None:
        """Pace one API call here, unless the client paces every request itself."""
        if not self._client_paces():
            await self._pace(rnd)

    def _rate_limit_wait(self, retry_after_s: float | None) -> float:
        """Seconds to wait after this 429: exactly ``Retry-After`` when Descript names it.

        The wait doubles per strike only when the header is missing or the
        previous 429 lies less than :data:`RATE_LIMIT_WINDOW_S` back (limited
        again in the same window); otherwise the strikes start over at one.
        """
        now = time.monotonic()
        repeated = self._limited_mono is not None and now - self._limited_mono < RATE_LIMIT_WINDOW_S
        if retry_after_s is None or repeated:
            self._rate_limit_strikes += 1
        else:
            self._rate_limit_strikes = 1
        self._limited_mono = now
        base = retry_after_s if retry_after_s is not None else DEFAULT_RETRY_AFTER_S
        return base * 2 ** min(self._rate_limit_strikes - 1, MAX_RATE_LIMIT_DOUBLINGS)

    def _rate_limited(self, exc: DescriptRateLimited) -> float:
        """Note a 429: the wait, :attr:`_rate_limit` and ``last_error``; returns the wait."""
        given = exc.retry_after_s is not None and getattr(exc, "retry_after_given", True)
        wait_s = self._rate_limit_wait(exc.retry_after_s if given else None)
        self._retry_not_before = time.monotonic() + wait_s
        remaining = getattr(exc, "remaining", None)
        consumed = getattr(exc, "consumed", None)
        now = self._now()
        self._rate_limit.update(
            limited=True,
            retry_at=(now + timedelta(seconds=wait_s))
            .astimezone(UTC)
            .isoformat(timespec="seconds"),
            retry_after_s=round(wait_s, 1),
            remaining=remaining,
            consumed=consumed,
            window_limit=(
                consumed + remaining if consumed is not None and remaining is not None else None
            ),
            limited_at=now.astimezone(UTC).isoformat(timespec="seconds"),
            strikes=self._rate_limit_strikes,
        )
        message = f"rate limited by Descript — retrying in {int(wait_s)} s"
        if consumed is not None and remaining is not None:
            message += f", {consumed} used, {remaining} left in Descript's current window"
        elif remaining is not None:
            message += f", {remaining} left in Descript's current window"
        self.manifest.last_error = message
        return wait_s

    def _expire_rate_limit(self) -> None:
        """Lift ``limited`` once the wait is over."""
        if self._rate_limit["limited"] and time.monotonic() >= self._retry_not_before:
            self._rate_limit["limited"] = False
            self._rate_limit["retry_at"] = ""

    def rate_limit_snapshot(self) -> dict[str, Any]:
        self._expire_rate_limit()
        return {
            **self._rate_limit,
            "interval_s": float(self.settings.descript_min_call_interval_s or 0),
            "calls_last_hour": self.calls_last_hour(),
        }

    async def refresh_folders(self) -> bool:
        """List the drive and rebuild only the folder index; ``False`` while a round runs."""
        if self._lock.locked():
            return False
        rest = self._retry_not_before - time.monotonic()
        if rest > 0:
            raise DescriptRateLimited(RATE_LIMITED_WAITING, retry_after_s=rest)
        async with self._lock:
            try:
                await self._pace_call()
                projects = await self.client.list_projects(sort="updated_at", direction="asc")
            except DescriptAuthError:
                self.manifest.last_error = UNAUTHORIZED_ERROR
                await self._asave()
                raise
            except DescriptRateLimited as exc:
                self._rate_limited(exc)
                self._set_next_sync()
                self._retime = True  # the loop only recomputes its wait, no round now
                self._wake.set()
                await self._asave()
                raise
            except DescriptError as exc:
                self.manifest.last_error = str(exc)
                await self._asave()
                raise
            self._index_folders(projects)
            self.manifest.last_error = ""
            await self._asave()
            return True

    def folder_snapshot(self) -> dict[str, Any]:
        """The folder tree for the /memory page; writes nothing."""
        self.reconcile(save=False)
        watched = self.watched()
        return {
            "folders": folder_tree(self.manifest.folders, self.manifest.projects, watched),
            "watched": watched,
            "selection_made": self.selection_made,
            "waiting": not self.may_export(),
            "refreshed_at": self.manifest.folders_refreshed_at,
        }

    def _poll_seconds(self) -> float | None:
        minutes = float(self.settings.descript_poll_minutes or 0)
        return minutes * 60 if minutes > 0 else None

    def _set_next_sync(self) -> None:
        if self._rate_limit["limited"] and time.monotonic() < self._retry_not_before:
            self.next_sync = self._rate_limit["retry_at"]  # the loop goes on by itself then
            return
        seconds = self._poll_seconds()
        self.next_sync = (
            (self._now() + timedelta(seconds=seconds)).astimezone(UTC).isoformat(timespec="seconds")
            if seconds is not None
            else ""
        )

    def _wait_timeout(self) -> float | None:
        """How long the loop sleeps: a poll, or less while a 429's wait runs out.

        After a 429 the loop does not wait for the next poll: it looks again
        :data:`RATE_LIMIT_SLACK_S` after the wait (a normal incremental round
        that goes on from the frozen cursor).
        """
        poll = self._poll_seconds()
        if not self._rate_limit["limited"]:
            return poll
        rest = max(self._retry_not_before - time.monotonic(), 0.0) + RATE_LIMIT_SLACK_S
        return rest if poll is None else min(poll, rest)

    async def _run(self) -> None:
        await asyncio.sleep(self.initial_delay_s)
        if self._poll_seconds() is not None:
            self._wake.set()  # with polling on, the first look comes right after the delay
        while True:
            woke = True
            try:
                await asyncio.wait_for(self._wake.wait(), self._wait_timeout())
            except TimeoutError:
                woke = False
            self._wake.clear()
            retime, self._retime = self._retime, False
            if woke and retime and not (self._full_requested or self._forced):
                continue  # only woken to sleep until the 429's wait is over
            full = self._full_requested
            self._full_requested = False
            try:
                if await self.sync(full=full) is None:
                    self._set_next_sync()  # a round was running; look again a poll later
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("descript sync round failed")

    # ------------------------------------------------------------- the round

    async def sync(self, *, full: bool = False) -> SyncRound | None:
        """One round over the drive; ``None`` if a round is already running."""
        if self._lock.locked():
            return None
        async with self._lock:
            self.state = SYNC_RUNNING
            rnd = SyncRound(full=full)
            started = self._iso_now()
            self.progress = {
                "phase": "listing",
                "started": started,
                "project": "",
                "composition": "",
                "exported": 0,
                "max": self.settings.descript_max_per_sync,
                "seen": 0,
                "unchanged": 0,
                "skipped": 0,
                "duplicates": 0,
                "errors": 0,
                "files": 0,
                "calls": 0,
            }
            self._dropped = []
            self._expire_rate_limit()
            try:
                if self.reconcile(save=False):
                    await self._asave()
            except BaseException:
                self.state = SYNC_ERROR
                self.progress = None
                self._set_next_sync()
                raise
            if time.monotonic() < self._retry_not_before:
                rnd.errors.append(RATE_LIMITED_WAITING)
                self.manifest.last_round = round_summary(rnd, started, self._iso_now())
                try:
                    await self._asave()
                finally:
                    self.state = SYNC_ERROR
                    self.progress = None
                    self._set_next_sync()
                return rnd
            batches: dict[str, _Batch] = {}
            ok = False
            limited = False
            self._current = rnd
            self._client_paces()
            try:
                await self._round(rnd, batches)
                ok = True
            except DescriptAuthError:
                logger.warning("descript sync: the key was refused")
                self.manifest.last_error = UNAUTHORIZED_ERROR
            except DescriptRateLimited as exc:
                limited = True
                self._rate_limited(exc)
                logger.warning("descript sync: %s", self.manifest.last_error)
            except (DescriptError, OSError) as exc:
                logger.warning("descript sync failed: %s", exc)
                self.manifest.last_error = str(exc)
            except Exception as exc:
                self.manifest.last_error = f"sync failed: {exc}"
                raise
            finally:
                final_state = SYNC_ERROR
                try:
                    if not limited:
                        self._rate_limit_strikes = 0
                    self._progress(
                        rnd,
                        phase="submitting",
                        project="",
                        composition="",
                        files=sum(len(b.files) for b in batches.values()),
                    )
                    self._submit(rnd, batches)
                    self._ingest_dropped(rnd)
                    if ok:
                        stamp = self._iso_now()
                        self.manifest.last_sync = stamp
                        if full:
                            self.manifest.last_full = stamp
                        self.manifest.last_error = ""
                        final_state = SYNC_IDLE
                    elif self.manifest.last_error:
                        rnd.errors.append(self.manifest.last_error)
                    self.manifest.last_round = round_summary(rnd, started, self._iso_now())
                    await self._asave()
                finally:
                    self._current = None
                    self.state = final_state
                    self.progress = None
                    self._set_next_sync()
            return rnd

    def _progress(self, rnd: SyncRound, **changes: Any) -> None:
        """Mirror the round's counters into :attr:`progress` and apply ``changes``."""
        if self.progress is None:
            return
        self.progress.update(
            seen=rnd.seen,
            unchanged=rnd.unchanged,
            exported=rnd.exported,
            skipped=rnd.skipped,
            duplicates=rnd.duplicates,
            errors=len(rnd.errors),
        )
        self.progress.update(changes)

    async def _round(self, rnd: SyncRound, batches: dict[str, _Batch]) -> None:
        settings = self.settings
        drive = await self.client.status()
        self.manifest.drive_id = drive.drive_id or ""
        self.manifest.drive_name = drive.drive_name or ""

        updated_after: str | None = None
        if not rnd.full and self.manifest.cursor:
            cursor = _parse_time(self.manifest.cursor)
            updated_after = _iso_z(cursor - timedelta(seconds=CURSOR_OVERLAP_S))
        await self._pace_call(rnd)
        projects = await self.client.list_projects(
            updated_after=updated_after, sort="updated_at", direction="asc"
        )
        self._progress(rnd, phase="scanning")
        if updated_after is None:
            self._index_folders(projects)
        if not self.may_export():
            rnd.waiting = True
            return
        folders = self.watched()
        mapping = event_map(settings.descript_event_map)
        candidates = [p for p in projects if watched_root(p.folder_path, folders) is not None]
        candidates.sort(key=lambda p: p.updated_at)

        texts = SessionTexts(settings.knowledge_dir)
        await asyncio.to_thread(texts.refresh)

        forced, self._forced = self._forced, []
        for project_id, composition_id in forced:
            await self._export_forced(rnd, batches, project_id, composition_id)

        frozen = False
        for project in candidates:
            if rnd.exported >= settings.descript_max_per_sync:
                break
            rnd.seen += 1
            self._progress(rnd, phase="scanning", project="", composition="")
            entry = self.manifest.projects.get(project.id)
            if (
                entry is not None
                and entry.updated_at == project.updated_at
                and not any(c.state in RETRY_STATES for c in entry.compositions.values())
            ):
                rnd.unchanged += 1
                if not frozen:
                    self.manifest.cursor = project.updated_at
                continue
            failed, complete = await self._sync_project(
                rnd, batches, texts, project, folders, mapping
            )
            if (failed or not complete) and not frozen:
                frozen = True
                if self.manifest.cursor and _parse_time(self.manifest.cursor) > _parse_time(
                    project.updated_at
                ):
                    self.manifest.cursor = project.updated_at
            if not frozen:
                self.manifest.cursor = project.updated_at
            await self._asave()
            if not complete:
                break  # the limit was hit inside this project; the rest comes next round

    async def _sync_project(
        self,
        rnd: SyncRound,
        batches: dict[str, _Batch],
        texts: SessionTexts,
        project: Project,
        folders: list[str],
        mapping: dict[str, str],
    ) -> tuple[bool, bool]:
        """Look at the compositions of ``project``: ``(an export failed, all were looked at)``.

        Stops before the next export once ``descript_max_per_sync`` files are
        queued; the project's ``updated_at`` then stays old, so it comes again.
        """
        settings = self.settings
        await self._pace_call(rnd)
        detail = await self.client.get_project(project.id)
        event = event_for(project.name, project.folder_path, folders, mapping)
        entry = self.manifest.projects.get(project.id)
        if entry is None:
            entry = ProjectEntry(project_id=project.id, name=project.name)
            self.manifest.projects[project.id] = entry
        entry.name = project.name
        entry.folder_path = project.folder_path
        entry.event = event
        entry.created_at = project.created_at
        media = list(detail.media_files)
        entry.media_files = media
        entry.shares_media_with = [
            other_id
            for other_id, other in self.manifest.projects.items()
            if other_id != project.id and set(other.media_files) & set(media)
        ]

        compositions = sorted(detail.compositions, key=lambda c: c.duration, reverse=True)
        count = len(compositions)
        failed = False
        for composition in compositions:
            if rnd.exported >= settings.descript_max_per_sync:
                entry.seen_at = self._iso_now()
                return failed, False
            centry = entry.compositions.get(composition.id)
            if centry is None:
                centry = CompositionEntry(composition_id=composition.id)
                entry.compositions[composition.id] = centry
            centry.name = composition.name
            centry.duration_s = round(float(composition.duration or 0.0), 1)
            centry.title = title_for(project, composition, count)
            if (
                project.updated_at
                and centry.checked_for == project.updated_at
                and centry.state not in RETRY_STATES
            ):
                rnd.unchanged += 1  # looked at for this version before the last round broke off
                continue
            self._progress(rnd, phase="reading", project=project.name, composition=composition.name)
            try:
                await self._pace_call(rnd)
                text = await self.client.export_transcript(project.id, composition.id)
            except (DescriptAuthError, DescriptRateLimited):
                raise
            except DescriptError as exc:
                centry.state, centry.reason = STATE_ERROR, str(exc)
                rnd.errors.append(f"{centry.title}: {exc}")
                failed = True
                continue
            norm = normalise_transcript(text)
            comp_text = comparable(norm.body)
            sha = hashlib.sha256(comp_text.encode("utf-8")).hexdigest()
            if centry.text_sha256 == sha and centry.state not in RETRY_STATES:
                centry.checked_for = project.updated_at
                continue  # same words as last time
            centry.text_sha256 = sha
            centry.words = norm.words
            centry.speakers = list(norm.speakers)
            centry.forced = False
            centry.duplicate_of, centry.score, centry.reason = "", 0.0, ""
            if norm.words < settings.descript_min_words:
                await self._drop_session(centry)
                centry.state = STATE_SKIPPED
                centry.reason = f"too short ({norm.words} words)"
                centry.checked_for = project.updated_at
                rnd.skipped += 1
                continue
            dup = await asyncio.to_thread(
                texts.find_duplicate,
                comp_text,
                settings.descript_duplicate_threshold,
                exclude=centry.session_path,
            )
            if dup is not None:
                await self._drop_session(centry)
                centry.state = STATE_DUPLICATE
                centry.duplicate_of, centry.score = dup[0], round(dup[1], 3)
                centry.checked_for = project.updated_at
                rnd.duplicates += 1
                continue
            await self._queue(rnd, batches, project, composition, count, event, norm, centry)
            centry.checked_for = project.updated_at
            texts.add(f"descript:{project.id}:{composition.id}", comp_text)
        entry.updated_at = project.updated_at
        entry.seen_at = self._iso_now()
        return failed, True

    async def _export_forced(
        self, rnd: SyncRound, batches: dict[str, _Batch], project_id: str, composition_id: str
    ) -> None:
        entry = self.manifest.projects.get(project_id)
        if entry is None or composition_id not in entry.compositions:
            return
        centry = entry.compositions[composition_id]
        project = Project(
            id=entry.project_id,
            name=entry.name,
            created_at=entry.created_at,
            updated_at=entry.updated_at,
            folder_path=entry.folder_path,
        )
        composition = Composition(id=composition_id, name=centry.name, duration=centry.duration_s)
        count = max(len(entry.compositions), 1)
        self._progress(rnd, phase="reading", project=entry.name, composition=centry.name)
        try:
            await self._pace_call(rnd)
            text = await self.client.export_transcript(project_id, composition_id)
        except (DescriptAuthError, DescriptRateLimited):
            raise
        except DescriptError as exc:
            centry.state, centry.reason = STATE_ERROR, str(exc)
            rnd.errors.append(f"{centry.title or entry.name}: {exc}")
            return
        norm = normalise_transcript(text)
        centry.text_sha256 = hashlib.sha256(comparable(norm.body).encode("utf-8")).hexdigest()
        centry.words = norm.words
        centry.speakers = list(norm.speakers)
        centry.title = title_for(project, composition, count)
        centry.duplicate_of, centry.score, centry.reason = "", 0.0, ""
        event = entry.event or entry.name
        await self._queue(rnd, batches, project, composition, count, event, norm, centry)
        centry.forced = True
        await self._asave()

    async def _drop_session(self, centry: CompositionEntry) -> None:
        """Delete the session file this composition produced before (if any)."""
        if centry.session_path:
            path = self.knowledge / centry.session_path
            if path.is_file():
                await asyncio.to_thread(_unlink, path)
                self._dropped.append(centry.session_path)
        centry.session_path = ""

    async def _queue(
        self,
        rnd: SyncRound,
        batches: dict[str, _Batch],
        project: Project,
        composition: Composition,
        count: int,
        event: str,
        norm: Any,
        centry: CompositionEntry,
    ) -> None:
        """Write the inbox file into this round's batch of ``event``."""
        await self._drop_session(centry)
        batch = batches.get(event)
        if batch is None:
            relative = f"{INBOX_DIR}/{INBOX_SUBDIR}/{slugify(event)}/{new_job_id()}"
            batch = _Batch(event=event, relative=relative)
            meta_text = yaml.safe_dump(
                {"event": event, "source": SOURCE}, sort_keys=False, allow_unicode=True
            )
            await asyncio.to_thread(_write_text, self.knowledge / relative / META_FILE, meta_text)
            batches[event] = batch
        name = inbox_filename(project, composition, count)
        taken = {file.name for file in batch.files}
        stem, n = name[: -len(".md")], 2
        while name in taken:
            name = f"{stem}-{n}.md"
            n += 1
        meta = inbox_meta(project, composition, count, event, norm.speakers)
        content = render_inbox_file(meta, norm.body)
        await asyncio.to_thread(_write_text, self.knowledge / batch.relative / name, content)
        batch.files.append(JobFile(name=name, size=len(content.encode("utf-8")), kind=KIND_TEXT))
        batch.entries.append(centry)
        centry.state = STATE_QUEUED
        centry.batch_dir = batch.relative
        centry.file = name
        centry.job_id = ""
        centry.synced_at = ""
        rnd.exported += 1

    def _submit(self, rnd: SyncRound, batches: dict[str, _Batch]) -> None:
        """Hand every batch of the round to the pipeline."""
        for batch in batches.values():
            if not batch.files:
                continue
            try:
                job = self.pipeline.submit(
                    batch.event,
                    batch.relative,
                    {"event": batch.event, "source": SOURCE},
                    batch.files,
                )
            except Exception as exc:
                logger.exception("descript sync: could not submit %s", batch.relative)
                rnd.errors.append(f"could not submit {batch.relative}: {exc}")
                for centry in batch.entries:  # RETRY_STATES: looked at again next round
                    centry.state = STATE_FAILED
                    centry.reason = f"could not queue the job: {exc}"
                continue
            for centry in batch.entries:
                centry.job_id = job.id
            rnd.jobs.append(job.id)
            rnd.queued += len(batch.files)

    def _ingest_dropped(self, rnd: SyncRound) -> None:
        """Re-ingest once if session files were deleted and no batch job does it anyway."""
        dropped, self._dropped = self._dropped, []
        if not dropped or rnd.jobs:
            return
        submit = getattr(self.pipeline, "submit_ingest_only", None)
        if not callable(submit):
            return
        try:
            job = submit(SOURCE, f"descript sync removed {len(dropped)} session file(s)")
        except Exception as exc:
            logger.exception("descript sync: could not queue the re-ingest")
            rnd.errors.append(f"could not queue the re-ingest: {exc}")
            return
        rnd.jobs.append(job.id)

    # ------------------------------------------------------------ reconcile

    def reconcile(self, *, save: bool = True) -> bool:
        """Carry finished pipeline jobs over into the manifest; ``True`` if anything changed.

        With ``save=False`` nothing is written (the caller saves, or the next round does).
        """
        changed = False
        for project in self.manifest.projects.values():
            for centry in project.compositions.values():
                if centry.state != STATE_QUEUED or not centry.job_id:
                    continue
                job = self.pipeline.get(centry.job_id)
                if job is None:
                    centry.state, centry.reason = STATE_FAILED, "job is gone"
                    changed = True
                    continue
                if job.state == STATE_DONE:
                    file = next((f for f in job.files if f.name == centry.file), None)
                    if file is None:
                        centry.state, centry.reason = STATE_FAILED, "file is not in its job"
                    elif file.action == ACTION_SKIPPED_DUPLICATE:
                        centry.state = STATE_DUPLICATE
                        centry.duplicate_of = file.output
                    elif file.action == ACTION_FAILED or file.error:
                        centry.state = STATE_FAILED
                        centry.reason = file.error or "prep failed"
                    else:
                        centry.state = STATE_SYNCED
                        centry.session_path = file.output
                        centry.synced_at = job.finished
                    changed = True
                elif job.state in (JOB_FAILED, STATE_ABORTED):
                    centry.state, centry.reason = STATE_FAILED, job.error
                    changed = True
        if changed and save:
            self._save()
        return changed

    # ------------------------------------------------------------- snapshot

    def snapshot(self) -> dict[str, Any]:
        """The sync's state for the /memory page (never the key); writes nothing."""
        self.reconcile(save=False)
        counts = dict.fromkeys(ENTRY_STATES, 0)
        rows: list[tuple[str, dict[str, Any]]] = []
        for project in self.manifest.projects.values():
            for centry in project.compositions.values():
                if centry.state in counts:
                    counts[centry.state] += 1
                rows.append(
                    (
                        centry.synced_at or project.seen_at,
                        {
                            "project_id": project.project_id,
                            "project": project.name,
                            "composition_id": centry.composition_id,
                            "composition": centry.name,
                            "folder_path": project.folder_path,
                            "event": project.event,
                            "title": centry.title,
                            "state": centry.state,
                            "reason": centry.reason,
                            "duplicate_of": centry.duplicate_of,
                            "score": centry.score,
                            "words": centry.words,
                            "job_id": centry.job_id,
                            "session_path": centry.session_path,
                            "synced_at": centry.synced_at,
                            "shares_media_with": list(project.shares_media_with),
                        },
                    )
                )
        rows.sort(key=lambda row: row[0], reverse=True)
        return {
            "configured": True,
            "state": self.state,
            "running": self.running,
            "drive": self.manifest.drive_name,
            "last_sync": self.manifest.last_sync,
            "last_full": self.manifest.last_full,
            "last_error": self.manifest.last_error,
            "next_sync": self.next_sync,
            "rate_limit": self.rate_limit_snapshot(),
            "progress": dict(self.progress) if self.progress is not None else None,
            "last_round": self.manifest.last_round,
            "poll_minutes": self.settings.descript_poll_minutes,
            "folders": self.watched(),
            "selection_made": self.selection_made,
            "waiting": not self.may_export(),
            "folders_refreshed_at": self.manifest.folders_refreshed_at,
            "projects": len(self.manifest.projects),
            "counts": counts,
            "entries": [row for _, row in rows[:MAX_ENTRIES_SHOWN]],
        }
