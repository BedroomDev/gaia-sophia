"""The memory pipeline: uploaded batches through transcribe → prep → ingest → overview.

The ``/memory`` page drops each upload as a batch folder below
``knowledge/inbox/<event-slug>/<batch-id>/`` (with a ``_meta.yaml``) and hands
it to :class:`PipelineRunner`, which works it off in the background.

Why inside the server process (and not a ``gaia-ingest`` subprocess):

* the ingest writes through the server's own ``store`` and ``search.embedder``,
  so ``store.revision`` moves and the lexical (BM25) index is rebuilt for sure
  (``search.invalidate()`` + ``search.warm()`` afterwards) — a second process
  would only be noticed by the chunk count, and only every 30 s;
* there is never a second Chroma ``PersistentClient`` on the same SQLite file.

Blocking steps (``prep_tree``, ``build_overview``, the ffmpeg calls inside the
transcription) run in worker threads, so the event loop keeps talking.

One job at a time: a single worker task drains an :class:`asyncio.Queue`.  The
ingest waits up to :data:`INGEST_LOCK_WAIT_S` for ``data/ingest.lock``, so a
conversation ingest running at the same moment does not fail the job.

Jobs persist in ``data/memory_jobs.json`` (atomic writes, the last
:data:`MAX_JOBS`).  A job that was queued or running when the server went down
is marked ``aborted`` on the next start; its batch folder stays in the inbox
and :meth:`PipelineRunner.retry` queues it again — transcription and prep are
idempotent through their manifests, so a retry only does what is missing.

Without an OpenRouter key nothing is distilled and the overview is rendered
offline; the whole pipeline then needs no network at all.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from gaia.config import Settings
from gaia.rag.ingest import Ingestor, _conversation_store_for, manifest_path_for
from gaia.rag.overview import build_overview
from gaia.rag.prep import (
    ACTION_FAILED as PREP_FAILED,
)
from gaia.rag.prep import (
    ACTION_SKIPPED_IMPORTED,
    INBOX_DIR,
    _move_original,
    prep_tree,
)
from gaia.rag.schema import META_FILE
from gaia.rag.transcribe import (
    ACTION_FAILED as TRANSCRIBE_FAILED,
)
from gaia.rag.transcribe import (
    ACTION_SKIPPED,
    ACTION_TRANSCRIBED,
    MEDIA_SUFFIXES,
    transcribe_file,
)

logger = logging.getLogger(__name__)

__all__ = [
    "INBOX_DIR",
    "Job",
    "JobFile",
    "PipelineRunner",
    "PipelineSteps",
    "default_steps",
    "new_job_id",
]

JOBS_FILE = "memory_jobs.json"
#: How many jobs are kept (in memory and on disk); the oldest finished go first.
MAX_JOBS = 50
#: Lines kept in a job's log.
MAX_LOG_LINES = 60
#: How long the ingest waits for another ingest (e.g. a conversation) to finish.
INGEST_LOCK_WAIT_S = 120.0

STATE_QUEUED = "queued"
STATE_RUNNING = "running"
STATE_DONE = "done"
STATE_FAILED = "failed"
STATE_ABORTED = "aborted"
ACTIVE_STATES = frozenset({STATE_QUEUED, STATE_RUNNING})

STEP_TRANSCRIBE = "transcribe"
STEP_PREP = "prep"
STEP_INGEST = "ingest"
STEP_OVERVIEW = "overview"

KIND_TEXT = "text"
KIND_MEDIA = "media"

#: ``job.meta`` flag of a job that only re-ingests (no batch folder, no files).
INGEST_ONLY = "ingest_only"

WORKER_NAME = "gaia-memory-pipeline"
RESTARTED_ERROR = "server restarted during the run"
NOTHING_IMPORTED_ERROR = "no file could be imported"
STOPPED_ERROR = "server stopped"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_job_id() -> str:
    """A sortable, unique-enough job id: ``YYYYmmdd-HHMMSS-xxxx`` (UTC)."""
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


def kind_of(name: str) -> str:
    """``media`` for recordings that need transcribing, else ``text``."""
    return KIND_MEDIA if Path(name).suffix.lower() in MEDIA_SUFFIXES else KIND_TEXT


class JobFile(BaseModel):
    """One uploaded file and what became of it."""

    name: str
    size: int = 0
    kind: str = KIND_TEXT  # text|media
    action: str = ""
    output: str = ""
    error: str = ""


class Job(BaseModel):
    """One uploaded batch on its way into Gaia's memory."""

    id: str
    created: str
    started: str = ""
    finished: str = ""
    state: str = STATE_QUEUED
    step: str = ""
    event: str
    #: Relative to the knowledge dir, e.g. ``inbox/up-games-cork/20261012-143501-ab12``.
    batch_dir: str
    meta: dict[str, Any] = Field(default_factory=dict)
    files: list[JobFile] = Field(default_factory=list)
    log: list[str] = Field(default_factory=list)
    error: str = ""
    #: ``{"transcribe": {...}, "prep": {...}, "ingest": {...}, "overview": {...}}``
    result: dict[str, Any] = Field(default_factory=dict)


# ------------------------------------------------------------------- steps


@dataclass(slots=True)
class PipelineSteps:
    """The four steps; each returns a JSON-able dict stored in ``job.result[step]``.

    ``transcribe`` and ``prep`` get the absolute batch folder.  A step may update
    ``job.files`` (``action``/``output``/``error``); raising fails the job.
    """

    transcribe: Callable[[Job, Path, Settings], Awaitable[dict[str, Any]]]
    prep: Callable[[Job, Path, Settings], Awaitable[dict[str, Any]]]
    ingest: Callable[[Job, Settings], Awaitable[dict[str, Any]]]
    overview: Callable[[Job, Settings], Awaitable[dict[str, Any]]]


def _relative_to_knowledge(path: str | Path, settings: Settings) -> str:
    try:
        return Path(path).resolve().relative_to(Path(settings.knowledge_dir).resolve()).as_posix()
    except ValueError:
        return str(path)


def _nothing_imported(job: Job) -> bool:
    """Whether every file of the job failed (in transcription or prep)."""
    return bool(job.files) and all(
        entry.error or entry.action in (PREP_FAILED, TRANSCRIBE_FAILED) for entry in job.files
    )


def _file_for(job: Job, name: str) -> JobFile | None:
    for entry in job.files:
        if entry.name == name or Path(entry.name).name == name:
            return entry
    return None


async def _transcribe_step(job: Job, batch_dir: Path, settings: Settings) -> dict[str, Any]:
    """Transcribe every recording of the batch; archive the originals that worked."""
    media = [entry for entry in job.files if entry.kind == KIND_MEDIA]
    if not media:
        return {}
    knowledge = Path(settings.knowledge_dir)
    distill = bool(settings.openrouter_api_key)
    counts = {"transcribed": 0, "skipped": 0, "failed": 0}
    duration_s = 0.0
    cost_usd = 0.0
    for entry in media:
        path = batch_dir / entry.name
        if not path.is_file():
            entry.action, entry.error = TRANSCRIBE_FAILED, "file is missing"
            counts["failed"] += 1
            continue
        result = await asyncio.to_thread(
            asyncio.run,
            transcribe_file(path, settings, root=batch_dir, distill=distill),
        )
        entry.action = result.action
        entry.error = result.error
        entry.output = _relative_to_knowledge(result.output, settings) if result.output else ""
        duration_s += result.duration_s
        cost_usd += result.cost_usd
        if result.action in (ACTION_TRANSCRIBED, ACTION_SKIPPED):
            counts["transcribed" if result.action == ACTION_TRANSCRIBED else "skipped"] += 1
            relative = Path(job.batch_dir) / entry.name
            await asyncio.to_thread(_move_original, path, relative, knowledge)
        else:
            counts["failed"] += 1
    return {**counts, "duration_s": round(duration_s, 1), "cost_usd": round(cost_usd, 4)}


async def _prep_step(job: Job, batch_dir: Path, settings: Settings) -> dict[str, Any]:
    """Turn the batch's text files into session files; originals go to ``raw/``.

    A file prep already knows (``skipped-imported``) is archived as well, so it
    does not linger in the inbox.
    """
    knowledge = Path(settings.knowledge_dir)
    report = await asyncio.to_thread(
        prep_tree,
        [batch_dir],
        settings.knowledge_dir,
        defaults={},
        distill_enabled=bool(settings.openrouter_api_key),
        move=True,
        settings=settings,
    )
    for file_report in report.files:
        entry = _file_for(job, file_report.original)
        if entry is None:
            continue
        entry.action = file_report.action
        # A duplicate points at the session that already holds its text.
        entry.output = file_report.output or file_report.duplicate_of
        entry.error = file_report.error
    for file_report in report.files:
        if file_report.action != ACTION_SKIPPED_IMPORTED:
            continue
        path = batch_dir / file_report.original
        if path.is_file():
            relative = Path(job.batch_dir) / file_report.original
            await asyncio.to_thread(_move_original, path, relative, knowledge)
    result = {
        "converted": report.converted,
        "skipped": report.skipped,
        "already_imported": report.already_imported,
        "failed": report.failed,
    }
    if report.files and all(entry.action == PREP_FAILED for entry in report.files):
        raise RuntimeError(NOTHING_IMPORTED_ERROR)
    return result


def default_steps(store: Any, search: Any) -> PipelineSteps:
    """The real steps, writing through the server's ``store`` and ``search.embedder``."""

    async def _ingest_step(job: Job, settings: Settings) -> dict[str, Any]:
        ingestor = Ingestor(
            store,
            search.embedder,
            settings.knowledge_dir,
            manifest_path_for(settings),
            conversation_store=_conversation_store_for(store),
            max_words=settings.chunk_max_words,
            overlap_words=settings.chunk_overlap_words,
            batch_size=settings.embed_batch_size,
            lock_wait_s=INGEST_LOCK_WAIT_S,
        )
        report = await ingestor.ingest()
        invalidate = getattr(search, "invalidate", None)
        if callable(invalidate):
            invalidate()
        warm = getattr(search, "warm", None)
        if callable(warm):
            await warm()
        return report.model_dump()

    async def _overview_step(job: Job, settings: Settings) -> dict[str, Any]:
        report = await asyncio.to_thread(
            build_overview, settings, use_llm=bool(settings.openrouter_api_key)
        )
        return report.model_dump()

    return PipelineSteps(
        transcribe=_transcribe_step,
        prep=_prep_step,
        ingest=_ingest_step,
        overview=_overview_step,
    )


# ------------------------------------------------------------------ runner


class PipelineRunner:
    """Queues batches and runs them one at a time, persisting every change."""

    def __init__(
        self, settings: Settings, steps: PipelineSteps, *, jobs_path: Path | None = None
    ) -> None:
        self.settings = settings
        self.steps = steps
        self.jobs_path = Path(jobs_path) if jobs_path else Path(settings.data_dir) / JOBS_FILE
        self._jobs: list[Job] = []  # oldest first
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        self._current: str | None = None

    # ------------------------------------------------------------ lifecycle

    def load(self) -> None:
        """Read the jobs file; queued/running jobs from a previous process are aborted."""
        jobs: list[Job] = []
        try:
            data = json.loads(self.jobs_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = {}
        except (OSError, ValueError):
            logger.warning("unreadable jobs file %s — starting fresh", self.jobs_path)
            data = {}
        raw_jobs = data.get("jobs") if isinstance(data, dict) else None
        for raw in raw_jobs if isinstance(raw_jobs, list) else []:
            try:
                jobs.append(Job.model_validate(raw))
            except ValidationError:
                logger.warning("dropping unreadable job entry in %s", self.jobs_path)
        changed = False
        for job in jobs:
            if job.state in ACTIVE_STATES:
                job.state = STATE_ABORTED
                job.error = RESTARTED_ERROR
                job.finished = _now()
                self._log(job, f"aborted: {RESTARTED_ERROR}")
                changed = True
        self._jobs = jobs[-MAX_JOBS:]
        if changed:
            self._save()

    async def start(self) -> None:
        """Load the persisted jobs and start the worker."""
        self.load()
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._work(), name=WORKER_NAME)

    async def stop(self) -> None:
        """Stop the worker; a job in progress is marked aborted."""
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await worker
        job = self.running
        if job is not None:
            job.state = STATE_ABORTED
            job.error = STOPPED_ERROR
            job.finished = _now()
            self._log(job, f"aborted: {STOPPED_ERROR}")
        self._current = None
        self._save()

    # ----------------------------------------------------------------- jobs

    def submit(self, event: str, batch_dir: str, meta: dict[str, Any], files: list[JobFile]) -> Job:
        """Queue a batch folder (relative to the knowledge dir) and return its job."""
        job = Job(
            id=new_job_id(),
            created=_now(),
            event=event,
            batch_dir=batch_dir,
            meta=dict(meta),
            files=[file.model_copy() for file in files],
        )
        self._log(job, f"queued ({len(job.files)} file(s))")
        self._jobs.append(job)
        self._prune()
        self._save()
        self._queue.put_nowait(job.id)
        return job

    def submit_ingest_only(self, event: str, reason: str = "") -> Job:
        """Queue a job that only runs ingest and overview.

        For when session files were deleted outside a batch (e.g. the Descript
        sync dropping a replaced transcript): the ingest removes their chunks.
        """
        return self.submit(event, "", {INGEST_ONLY: True, "reason": reason}, [])

    def retry(self, job_id: str) -> Job:
        """Queue the batch of ``job_id`` again with the files still in its folder."""
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.meta.get(INGEST_ONLY):
            return self.submit_ingest_only(job.event, str(job.meta.get("reason", "")))
        folder = Path(self.settings.knowledge_dir) / job.batch_dir
        names = (
            sorted(
                path.name
                for path in folder.iterdir()
                if path.is_file() and path.name != META_FILE and not path.name.startswith(".")
            )
            if folder.is_dir()
            else []
        )
        if not names:
            raise RuntimeError("batch folder is gone")
        files = [
            JobFile(name=name, size=(folder / name).stat().st_size, kind=kind_of(name))
            for name in names
        ]
        return self.submit(job.event, job.batch_dir, job.meta, files)

    def get(self, job_id: str) -> Job | None:
        return next((job for job in self._jobs if job.id == job_id), None)

    def list(self, limit: int = MAX_JOBS) -> list[Job]:
        """The newest ``limit`` jobs, newest first."""
        return list(reversed(self._jobs))[: max(0, limit)]

    @property
    def running(self) -> Job | None:
        return self.get(self._current) if self._current else None

    @property
    def queued(self) -> int:
        return sum(1 for job in self._jobs if job.state == STATE_QUEUED)

    def snapshot(self) -> dict[str, Any]:
        return {"running": self._current, "queued": self.queued}

    # --------------------------------------------------------------- worker

    async def _work(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                job = self.get(job_id)
                if job is None or job.state != STATE_QUEUED:
                    continue
                await self._run(job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("memory pipeline: job %s crashed the worker loop", job_id)
                crashed = self.get(job_id)
                if crashed is not None and crashed.state in ACTIVE_STATES:
                    crashed.state = STATE_FAILED
                    crashed.error = f"{crashed.step or 'pipeline'}: {exc}"
                    crashed.finished = _now()
                    crashed.step = ""
                self._current = None
                self._save()
            finally:
                self._queue.task_done()

    async def _run(self, job: Job) -> None:
        settings = self.settings
        batch_dir = Path(settings.knowledge_dir) / job.batch_dir
        self._current = job.id
        job.state = STATE_RUNNING
        job.started = _now()
        job.error = ""
        self._log(job, "started")
        self._save()

        plan = [STEP_PREP, STEP_INGEST, STEP_OVERVIEW]
        if job.meta.get(INGEST_ONLY):
            plan = [STEP_INGEST, STEP_OVERVIEW]
        elif any(file.kind == KIND_MEDIA for file in job.files):
            plan.insert(0, STEP_TRANSCRIBE)
        failed = False
        for step in plan:
            job.step = step
            self._log(job, f"{step}: started")
            self._save()
            try:
                if step == STEP_TRANSCRIBE:
                    result = await self.steps.transcribe(job, batch_dir, settings)
                elif step == STEP_PREP:
                    result = await self.steps.prep(job, batch_dir, settings)
                elif step == STEP_INGEST:
                    result = await self.steps.ingest(job, settings)
                else:
                    result = await self.steps.overview(job, settings)
            except Exception as exc:
                if step == STEP_OVERVIEW:
                    logger.warning("memory pipeline: overview failed for %s", job.id, exc_info=True)
                    job.result[step] = {"error": str(exc)}
                    self._log(job, f"overview failed: {exc}")
                    continue
                logger.warning("memory pipeline: %s failed for %s", step, job.id, exc_info=True)
                job.state = STATE_FAILED
                job.error = f"{step}: {exc}"
                self._log(job, f"{step}: failed: {exc}")
                failed = True
                break
            job.result[step] = result
            self._log(job, f"{step}: done")
            if step == STEP_PREP and _nothing_imported(job):
                job.state = STATE_FAILED
                job.error = NOTHING_IMPORTED_ERROR
                self._log(job, f"failed: {NOTHING_IMPORTED_ERROR}")
                failed = True
                break

        if not failed:
            job.state = STATE_DONE
        job.finished = _now()
        job.step = ""
        self._log(job, job.state)
        self._current = None
        self._prune()
        self._save()

    # -------------------------------------------------------------- helpers

    @staticmethod
    def _log(job: Job, message: str) -> None:
        stamp = datetime.now(UTC).strftime("%H:%M:%S")
        job.log.append(f"{stamp} {message}")
        if len(job.log) > MAX_LOG_LINES:
            del job.log[:-MAX_LOG_LINES]

    def _prune(self) -> None:
        """Drop the oldest finished jobs beyond :data:`MAX_JOBS` (active ones stay)."""
        excess = len(self._jobs) - MAX_JOBS
        if excess <= 0:
            return
        kept: list[Job] = []
        for job in self._jobs:
            if excess > 0 and job.state not in ACTIVE_STATES:
                excess -= 1
                continue
            kept.append(job)
        self._jobs = kept

    def _save(self) -> None:
        """Write ``{"jobs": [...]}`` (oldest first) atomically."""
        payload = {"jobs": [job.model_dump() for job in self._jobs[-MAX_JOBS:]]}
        try:
            self.jobs_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.jobs_path.with_name(self.jobs_path.name + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.jobs_path)
        except OSError:
            logger.exception("could not write %s", self.jobs_path)
