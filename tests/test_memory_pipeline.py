"""The memory pipeline runner: order, one job at a time, failures, persistence, real steps."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from gaia.api.memory import list_sessions
from gaia.config import Settings
from gaia.rag import build_from_settings, pipeline
from gaia.rag.ingest import LOCK_NAME, manifest_path_for
from gaia.rag.pipeline import (
    JOBS_FILE,
    KIND_MEDIA,
    KIND_TEXT,
    MAX_JOBS,
    STATE_ABORTED,
    STATE_DONE,
    STATE_FAILED,
    STATE_QUEUED,
    STATE_RUNNING,
    Job,
    JobFile,
    PipelineRunner,
    PipelineSteps,
    default_steps,
)

BATCH = "inbox/test-event/b1"
MARKER = "zephyrwhistle"
TALK = (
    "We gathered by the river in the early light and spoke about the water. "
    "The elders told of the old crossings and the songs that carried people over. "
    f"Someone mentioned the {MARKER} that the children made from reeds each summer. "
    "Then the circle turned to the fields, the harvest, and the long walk home. "
    "Every voice was heard before the fire was lit, and the night was quiet after."
)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        knowledge_dir=tmp_path / "knowledge",
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
    )


def make_batch(settings: Settings, batch: str = BATCH, files: dict[str, str] | None = None) -> Path:
    folder = Path(settings.knowledge_dir) / batch
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "_meta.yaml").write_text("event: Test Event\ndate: 2025-07-10\n", encoding="utf-8")
    for name, text in (files if files is not None else {"talk.txt": TALK}).items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


class FakeSteps:
    """Records the steps in order; can fail a step or hold one on an event."""

    def __init__(
        self,
        fail: str | None = None,
        gate: asyncio.Event | None = None,
        gate_step: str = "prep",
    ) -> None:
        self.calls: list[tuple[str, str]] = []
        self.fail = fail
        self.gate = gate
        self.gate_step = gate_step
        self.entered = asyncio.Event()

    def _step(self, name: str) -> Callable[..., Any]:
        async def run(job: Job, *args: Any) -> dict[str, Any]:
            self.calls.append((job.id, name))
            if self.gate is not None and name == self.gate_step and not self.entered.is_set():
                self.entered.set()
                await self.gate.wait()
            if self.fail == name:
                raise RuntimeError(f"{name} broke")
            return {"ran": name}

        return run

    def steps(self) -> PipelineSteps:
        return PipelineSteps(
            transcribe=self._step("transcribe"),
            prep=self._step("prep"),
            ingest=self._step("ingest"),
            overview=self._step("overview"),
        )

    def names(self, job_id: str) -> list[str]:
        return [name for jid, name in self.calls if jid == job_id]


async def wait_done(runner: PipelineRunner, job_id: str, timeout: float = 5.0) -> Job:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = runner.get(job_id)
        if job is not None and job.state not in (STATE_QUEUED, STATE_RUNNING):
            return job
        await asyncio.sleep(0.01)
    raise AssertionError(f"job {job_id} did not finish: {runner.get(job_id)}")


def text_files() -> list[JobFile]:
    return [JobFile(name="talk.txt", size=10, kind=KIND_TEXT)]


async def test_steps_run_in_order_without_and_with_media(settings: Settings) -> None:
    fake = FakeSteps()
    runner = PipelineRunner(settings, fake.steps())
    await runner.start()
    try:
        plain = runner.submit("Test Event", BATCH, {"event": "Test Event"}, text_files())
        media = runner.submit(
            "Test Event",
            BATCH,
            {},
            [*text_files(), JobFile(name="talk.mp3", size=99, kind=KIND_MEDIA)],
        )
        plain_job = await wait_done(runner, plain.id)
        media_job = await wait_done(runner, media.id)
    finally:
        await runner.stop()
    assert fake.names(plain.id) == ["prep", "ingest", "overview"]
    assert fake.names(media.id) == ["transcribe", "prep", "ingest", "overview"]
    assert plain_job.state == STATE_DONE
    assert set(plain_job.result) == {"prep", "ingest", "overview"}
    assert set(media_job.result) == {"transcribe", "prep", "ingest", "overview"}
    assert media_job.started and media_job.finished and media_job.step == ""
    assert plain_job.log


async def test_jobs_run_one_after_another(settings: Settings) -> None:
    gate = asyncio.Event()
    fake = FakeSteps(gate=gate)
    runner = PipelineRunner(settings, fake.steps())
    await runner.start()
    try:
        first = runner.submit("Test Event", BATCH, {}, text_files())
        second = runner.submit("Test Event", BATCH, {}, text_files())
        await asyncio.wait_for(fake.entered.wait(), 5)
        assert runner.running is not None and runner.running.id == first.id
        assert runner.get(second.id).state == STATE_QUEUED
        assert runner.queued == 1
        assert runner.snapshot() == {"running": first.id, "queued": 1}
        assert fake.names(second.id) == []
        gate.set()
        await wait_done(runner, first.id)
        await wait_done(runner, second.id)
    finally:
        await runner.stop()
    assert runner.get(first.id).state == STATE_DONE
    assert runner.get(second.id).state == STATE_DONE
    assert runner.running is None
    assert [job.id for job in runner.list()] == [second.id, first.id]


async def test_failing_step_fails_the_job_and_skips_the_rest(settings: Settings) -> None:
    fake = FakeSteps(fail="prep")
    runner = PipelineRunner(settings, fake.steps())
    await runner.start()
    try:
        job = await wait_done(runner, runner.submit("Test Event", BATCH, {}, text_files()).id)
    finally:
        await runner.stop()
    assert job.state == STATE_FAILED
    assert job.error.startswith("prep: ")
    assert fake.names(job.id) == ["prep"]
    assert job.finished and job.step == ""


async def test_failing_overview_still_finishes_the_job(settings: Settings) -> None:
    fake = FakeSteps(fail="overview")
    runner = PipelineRunner(settings, fake.steps())
    await runner.start()
    try:
        job = await wait_done(runner, runner.submit("Test Event", BATCH, {}, text_files()).id)
    finally:
        await runner.stop()
    assert job.state == STATE_DONE
    assert job.result["overview"]["error"] == "overview broke"
    assert any("overview failed: overview broke" in line for line in job.log)


async def test_jobs_persist_and_unfinished_ones_are_aborted(settings: Settings) -> None:
    fake = FakeSteps()
    runner = PipelineRunner(settings, fake.steps())
    await runner.start()
    try:
        job = await wait_done(runner, runner.submit("Test Event", BATCH, {}, text_files()).id)
    finally:
        await runner.stop()
    path = Path(settings.data_dir) / JOBS_FILE
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert [entry["id"] for entry in stored["jobs"]] == [job.id]
    assert stored["jobs"][0]["state"] == STATE_DONE

    again = PipelineRunner(settings, fake.steps())
    again.load()
    assert again.get(job.id) is not None and again.get(job.id).state == STATE_DONE

    stored["jobs"].append({**stored["jobs"][0], "id": "x-running", "state": STATE_RUNNING})
    stored["jobs"].append({**stored["jobs"][0], "id": "x-queued", "state": STATE_QUEUED})
    path.write_text(json.dumps(stored), encoding="utf-8")
    restarted = PipelineRunner(settings, fake.steps())
    restarted.load()
    for job_id in ("x-running", "x-queued"):
        aborted = restarted.get(job_id)
        assert aborted is not None and aborted.state == STATE_ABORTED
        assert aborted.error == "server restarted during the run"
        assert aborted.finished
    on_disk = {e["id"]: e["state"] for e in json.loads(path.read_text("utf-8"))["jobs"]}
    assert on_disk == {job.id: STATE_DONE, "x-running": STATE_ABORTED, "x-queued": STATE_ABORTED}


async def test_only_the_last_jobs_are_kept(settings: Settings) -> None:
    fake = FakeSteps()
    runner = PipelineRunner(settings, fake.steps())
    await runner.start()
    try:
        jobs = [runner.submit("Test Event", BATCH, {}, text_files()) for _ in range(MAX_JOBS + 1)]
        await wait_done(runner, jobs[-1].id)  # one at a time: the last one finishes last
        assert len(fake.calls) == 3 * len(jobs)
    finally:
        await runner.stop()
    kept = runner.list()
    assert len(kept) == MAX_JOBS
    assert kept[0].id == jobs[-1].id
    assert runner.get(jobs[0].id) is None
    stored = json.loads((Path(settings.data_dir) / JOBS_FILE).read_text("utf-8"))
    assert len(stored["jobs"]) == MAX_JOBS


async def test_retry_requeues_the_batch_folder(settings: Settings) -> None:
    folder = make_batch(settings, files={"talk.txt": TALK, "clip.mp3": "not really audio"})
    path = Path(settings.data_dir) / JOBS_FILE
    path.parent.mkdir(parents=True)
    old = Job(
        id="old",
        created="2026-10-12T10:00:00+00:00",
        state=STATE_ABORTED,
        event="Test Event",
        batch_dir=BATCH,
        meta={"event": "Test Event"},
        files=[JobFile(name="talk.txt")],
        error="server restarted during the run",
    )
    gone = old.model_copy(update={"id": "gone", "batch_dir": "inbox/test-event/missing"})
    path.write_text(json.dumps({"jobs": [old.model_dump(), gone.model_dump()]}), "utf-8")
    runner = PipelineRunner(settings, FakeSteps().steps())
    runner.load()

    job = runner.retry("old")
    assert job.id != "old" and job.state == STATE_QUEUED
    assert (job.event, job.batch_dir, job.meta) == ("Test Event", BATCH, {"event": "Test Event"})
    assert {(f.name, f.kind) for f in job.files} == {
        ("talk.txt", KIND_TEXT),
        ("clip.mp3", KIND_MEDIA),
    }
    assert next(f for f in job.files if f.name == "talk.txt").size == len(TALK)

    with pytest.raises(RuntimeError, match="batch folder is gone"):
        runner.retry("gone")
    for name in ("talk.txt", "clip.mp3"):
        (folder / name).unlink()
    with pytest.raises(RuntimeError, match="batch folder is gone"):
        runner.retry("old")
    with pytest.raises(KeyError):
        runner.retry("nope")


async def test_default_steps_offline_end_to_end(settings: Settings) -> None:
    make_batch(settings)
    store, _embedder, search = build_from_settings(settings)
    runner = PipelineRunner(settings, default_steps(store, search))
    await runner.start()
    try:
        submitted = runner.submit("Test Event", BATCH, {"event": "Test Event"}, text_files())
        job = await wait_done(runner, submitted.id, timeout=30)
    finally:
        await runner.stop()
    assert job.state == STATE_DONE, job.error
    knowledge = Path(settings.knowledge_dir)
    sessions = list((knowledge / "sessions" / "test-event").glob("*.md"))
    assert len(sessions) == 1
    assert "event: Test Event" in sessions[0].read_text(encoding="utf-8")
    assert (knowledge / "raw" / "inbox" / "test-event" / "b1" / "talk.txt").is_file()
    assert not (knowledge / BATCH / "talk.txt").exists()
    assert job.files[0].action == "converted"
    assert job.files[0].output.startswith("sessions/test-event/")
    assert job.result["prep"]["converted"] == 1
    assert job.result["ingest"]["added"] >= 1
    assert store.count() > 0
    hits = await search.search(MARKER, k=3)
    assert any(hit.source.startswith("sessions/test-event/") for hit in hits)
    assert (knowledge / "INDEX.md").is_file()


async def test_ingest_waits_for_the_lock(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    fcntl = pytest.importorskip("fcntl")
    monkeypatch.setattr(pipeline, "INGEST_LOCK_WAIT_S", 5.0)
    make_batch(settings)
    lock_path = manifest_path_for(settings).parent / LOCK_NAME
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    held = threading.Event()

    def hold() -> None:
        with lock_path.open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            held.set()
            time.sleep(0.5)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    holder = threading.Thread(target=hold)
    holder.start()
    assert held.wait(5)
    store, _embedder, search = build_from_settings(settings)
    runner = PipelineRunner(settings, default_steps(store, search))
    await runner.start()
    try:
        job = await wait_done(
            runner, runner.submit("Test Event", BATCH, {}, text_files()).id, timeout=30
        )
    finally:
        await runner.stop()
        holder.join()
    assert job.state == STATE_DONE, job.error
    assert job.result["ingest"]["added"] >= 1


async def test_a_job_where_no_file_came_through_fails(settings: Settings) -> None:
    make_batch(settings, files={})  # the recording is gone: transcription fails
    store, _embedder, search = build_from_settings(settings)
    runner = PipelineRunner(settings, default_steps(store, search))
    await runner.start()
    try:
        media = [JobFile(name="clip.mp3", size=99, kind=KIND_MEDIA)]
        job = await wait_done(runner, runner.submit("Test Event", BATCH, {}, media).id, timeout=30)
    finally:
        await runner.stop()
    assert job.state == STATE_FAILED
    assert job.error == "no file could be imported"
    assert job.files[0].action == "failed"
    assert "ingest" not in job.result
    assert job.finished and job.step == ""


async def test_a_second_upload_of_the_same_file_leaves_nothing_in_the_inbox(
    settings: Settings,
) -> None:
    second = "inbox/test-event/b2"
    make_batch(settings)
    make_batch(settings, second)
    store, _embedder, search = build_from_settings(settings)
    runner = PipelineRunner(settings, default_steps(store, search))
    await runner.start()
    try:
        first_job = await wait_done(
            runner, runner.submit("Test Event", BATCH, {}, text_files()).id, timeout=30
        )
        again = await wait_done(
            runner, runner.submit("Test Event", second, {}, text_files()).id, timeout=30
        )
    finally:
        await runner.stop()
    assert first_job.state == STATE_DONE, first_job.error
    assert again.state == STATE_DONE, again.error
    assert again.files[0].action == "skipped-imported"
    knowledge = Path(settings.knowledge_dir)
    assert sorted(p.name for p in (knowledge / second).iterdir()) == ["_meta.yaml"]
    assert (knowledge / "raw" / second / "talk.txt").is_file()
    assert list_sessions(knowledge, None)["pending"] == []


async def test_ingest_only_job_skips_prep(settings: Settings) -> None:
    fake = FakeSteps()
    runner = PipelineRunner(settings, fake.steps())
    await runner.start()
    try:
        job = runner.submit_ingest_only("descript", "removed 1 session file(s)")
        done = await wait_done(runner, job.id)
        again = runner.retry(job.id)
        await wait_done(runner, again.id)
    finally:
        await runner.stop()
    assert done.state == STATE_DONE
    assert done.files == [] and done.batch_dir == ""
    assert done.meta[pipeline.INGEST_ONLY] is True
    assert fake.names(job.id) == ["ingest", "overview"]
    assert fake.names(again.id) == ["ingest", "overview"]
