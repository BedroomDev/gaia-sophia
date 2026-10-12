"""The Descript sync: decisions per composition, inbox files, jobs, manifest, loop."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from gaia.api.memory import NOT_CONFIGURED_SNAPSHOT
from gaia.config import Settings
from gaia.descript.client import (
    DEFAULT_RETRY_AFTER_S,
    Composition,
    DescriptAuthError,
    DescriptError,
    DescriptRateLimited,
    FakeDescriptClient,
    Project,
    ProjectDetail,
)
from gaia.descript.sync import (
    DESCRIPT_LIMIT_PER_HOUR,
    MANIFEST_FILE,
    RATE_LIMITED_WAITING,
    STATE_DUPLICATE,
    STATE_ERROR,
    STATE_FAILED,
    STATE_QUEUED,
    STATE_SKIPPED,
    STATE_SYNCED,
    SYNC_ERROR,
    SYNC_IDLE,
    UNAUTHORIZED_ERROR,
    CompositionEntry,
    DescriptSyncer,
    ProjectEntry,
    SyncRound,
    ancestors,
    event_for,
    event_map,
    folder_list,
    folder_tree,
    inbox_filename,
    normalise_folders,
    render_inbox_file,
    round_summary,
    title_for,
    watched_root,
)
from gaia.rag import build_from_settings
from gaia.rag.chunker import parse_front_matter
from gaia.rag.pipeline import (
    KIND_TEXT,
    STATE_DONE,
    Job,
    JobFile,
    PipelineRunner,
    default_steps,
)
from gaia.rag.pipeline import (
    STATE_QUEUED as JOB_QUEUED,
)
from gaia.rag.pipeline import (
    STATE_RUNNING as JOB_RUNNING,
)
from gaia.rag.prep import ACTION_CONVERTED, ACTION_SKIPPED_DUPLICATE

FOLDERS = ["07 Full events", "08 Interviews", "09 Highlights"]
MAP = {"08 Interviews": "Interviews", "09 Highlights": "Highlights"}
FULL = "07 Full events/UP Games Cork"


def sentences(count: int, tag: str = "s") -> list[str]:
    return [
        f"Sentence {tag}{i} speaks of river stone{i} and the quiet{i} morning light."
        for i in range(count)
    ]


def transcript(lines: list[str], speakers: tuple[str, ...] = ("Anna Weber", "Ben Hart")) -> str:
    out = []
    for i, line in enumerate(lines):
        out.append(f"[00:{i // 60:02d}:{i % 60:02d}] **{speakers[i % len(speakers)]}:** {line}")
    return "\n\n".join(out)


def project(
    pid: str,
    name: str,
    *,
    folder: str = FULL,
    updated: str = "2026-03-01T10:00:00Z",
    comps: list[Composition] | None = None,
    media: list[str] | None = None,
) -> ProjectDetail:
    return ProjectDetail(
        id=pid,
        name=name,
        created_at="2026-02-20T09:00:00Z",
        updated_at=updated,
        folder_path=folder,
        compositions=comps
        if comps is not None
        else [Composition(id=f"{pid}-c", name=name, duration=600.0)],
        media_files={m: {} for m in (media or [])},
    )


class FakePipeline:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.submitted: list[tuple[str, str, dict[str, Any], list[JobFile]]] = []
        self.ingest_only: list[str] = []

    def submit(self, event: str, batch_dir: str, meta: dict[str, Any], files: list[JobFile]) -> Job:
        job = Job(
            id=f"job-{len(self.jobs) + 1}",
            created="",
            event=event,
            batch_dir=batch_dir,
            meta=dict(meta),
            files=[f.model_copy() for f in files],
        )
        self.jobs[job.id] = job
        self.submitted.append((event, batch_dir, dict(meta), list(files)))
        return job

    def submit_ingest_only(self, event: str, reason: str = "") -> Job:
        job = Job(
            id=f"job-{len(self.jobs) + 1}",
            created="",
            event=event,
            batch_dir="",
            meta={"ingest_only": True, "reason": reason},
        )
        self.jobs[job.id] = job
        self.ingest_only.append(job.id)
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def list(self, limit: int = 50) -> list[Job]:
        return list(self.jobs.values())[:limit]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        descript_api_key="x",
        descript_poll_minutes=0,
        descript_require_selection=False,
        descript_min_call_interval_s=0,
        data_dir=tmp_path / "data",
        knowledge_dir=tmp_path / "knowledge",
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
    )


def make(
    settings: Settings,
    projects: list[ProjectDetail],
    transcripts: dict[tuple[str, str | None], str],
) -> tuple[DescriptSyncer, FakeDescriptClient, FakePipeline]:
    client = FakeDescriptClient(projects, transcripts)
    pipe = FakePipeline()
    return DescriptSyncer(settings, client, pipe), client, pipe


def calls(client: FakeDescriptClient, name: str) -> list[dict[str, Any]]:
    return [kwargs for call, kwargs in client.calls if call == name]


def write_session(settings: Settings, relative: str, body: str) -> Path:
    path = Path(settings.knowledge_dir) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\ntitle: T\n---\n\n# T\n\n## Transcript\n\n{body}\n", encoding="utf-8")
    return path


# ----------------------------------------------------------------- helpers


def test_folder_list_and_event_map() -> None:
    assert folder_list(" a ; b;;c ;") == ["a", "b", "c"]
    assert folder_list("") == []
    assert event_map("08 Interviews=Interviews; 09 Highlights = High=lights;bad;") == {
        "08 Interviews": "Interviews",
        "09 Highlights": "High=lights",
    }


def test_watched_root() -> None:
    assert watched_root("07 Full events", FOLDERS) == "07 Full events"
    assert watched_root("07 Full events/Cork/Day 1", FOLDERS) == "07 Full events"
    assert watched_root("07 Full eventsX", FOLDERS) is None
    assert watched_root("", FOLDERS) is None
    assert watched_root("a/b/c", ["a", "a/b"]) == "a/b"
    assert watched_root("", [""]) == ""
    assert watched_root("a/b", [""]) == ""
    assert watched_root("a/b", ["", "a"]) == "a"


def test_event_for() -> None:
    default_map = event_map(Settings(_env_file=None).descript_event_map)
    assert default_map == MAP
    assert event_for("P", "07 Full events/UP Games Cork", FOLDERS, default_map) == "UP Games Cork"
    assert event_for("P", "07 Full events/UP Games Cork/Day 2", FOLDERS, default_map) == (
        "UP Games Cork"
    )
    assert event_for("Root project", "07 Full events", FOLDERS, default_map) == "Root project"
    assert event_for("P", "08 Interviews/Phil", FOLDERS, default_map) == "Interviews"
    assert event_for("P", "09 Highlights", FOLDERS, default_map) == "Highlights"
    longest = {"a": "A", "a/b": "AB"}
    assert event_for("P", "a/b/c", ["a"], longest) == "AB"
    assert event_for("Drive root", "", FOLDERS, default_map) == "Drive root"
    assert event_for("P", "07 Full events/UP Games Cork", [""], {}) == "07 Full events"
    assert event_for("Root", "", [""], {}) == "Root"


def test_title_and_filename() -> None:
    p = Project(id="p", name="Cork Gathering", created_at="", updated_at="")
    assert title_for(p, Composition(id="c", name="Highlights"), 1) == "Cork Gathering"
    assert title_for(p, Composition(id="c", name="Cork Gathering"), 3) == "Cork Gathering"
    assert title_for(p, Composition(id="c", name="Highlights"), 2) == "Cork Gathering — Highlights"
    assert inbox_filename(p, Composition(id="c", name="Highlights"), 2) == (
        "cork-gathering-highlights.md"
    )


def test_render_inbox_file_has_no_title_line() -> None:
    text = render_inbox_file({"title": "Ünïcode", "event": "E"}, "body line\n")
    assert text.startswith("---\ntitle: Ünïcode\nevent: E\n---\n\n")
    assert text.endswith("body line\n")
    assert "\n# " not in text


# --------------------------------------------------------------- the round


async def test_new_composition_is_queued(settings: Settings) -> None:
    p = project(
        "p1", "UP Games Cork", comps=[Composition(id="c1", name="UP Games Cork", duration=612.34)]
    )
    syncer, client, pipe = make(settings, [p], {("p1", "c1"): transcript(sentences(10))})
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.errors == []
    assert (rnd.seen, rnd.exported, rnd.queued, rnd.jobs) == (1, 1, 1, ["job-1"])
    assert len(pipe.submitted) == 1
    event, batch_dir, meta, files = pipe.submitted[0]
    assert event == "UP Games Cork"
    assert meta == {"event": "UP Games Cork", "source": "descript"}
    assert batch_dir.startswith("inbox/descript/up-games-cork/")
    assert [(f.name, f.kind) for f in files] == [("up-games-cork.md", KIND_TEXT)]
    knowledge = Path(settings.knowledge_dir)
    folder = knowledge / batch_dir
    assert yaml.safe_load((folder / "_meta.yaml").read_text()) == {
        "event": "UP Games Cork",
        "source": "descript",
    }
    text = (folder / "up-games-cork.md").read_text(encoding="utf-8")
    assert files[0].size == len(text.encode("utf-8"))
    front, body = parse_front_matter(text)
    assert front["title"] == "UP Games Cork"
    assert str(front["date"]) == "2026-02-20"
    assert front["event"] == "UP Games Cork"
    assert front["speakers"] == ["Anna Weber", "Ben Hart"]
    assert front["source"] == "descript"
    assert front["original"] == "descript:p1:c1"
    assert front["duration_s"] == 612.3
    assert front["descript_project"] == "UP Games Cork"
    assert front["descript_folder"] == FULL
    assert "# UP Games Cork" not in body
    assert body.strip().startswith("[00:00:00] **Anna Weber:** Sentence s0")

    manifest = json.loads((Path(settings.data_dir) / MANIFEST_FILE).read_text())
    comp = manifest["projects"]["p1"]["compositions"]["c1"]
    assert comp["state"] == STATE_QUEUED
    assert comp["job_id"] == "job-1"
    assert comp["file"] == "up-games-cork.md"
    assert comp["batch_dir"] == batch_dir
    assert comp["words"] > 20 and comp["text_sha256"]
    assert manifest["cursor"] == "2026-03-01T10:00:00Z"
    assert manifest["drive_name"] == "Fake Drive"
    assert manifest["last_full"] and manifest["last_sync"]
    assert syncer.state == SYNC_IDLE


async def test_two_compositions_one_event_one_job_and_titles(settings: Settings) -> None:
    p = project(
        "p1",
        "Cork",
        comps=[
            Composition(id="a", name="Morning", duration=100),
            Composition(id="b", name="Evening", duration=200),
        ],
    )
    other = project("p2", "Talk", updated="2026-03-02T10:00:00Z")
    transcripts = {
        ("p1", "a"): transcript(sentences(10, "m")),
        ("p1", "b"): transcript(sentences(10, "e")),
        ("p2", None): transcript(sentences(10, "t")),
    }
    syncer, _, pipe = make(settings, [p, other], transcripts)
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.queued == 3 and rnd.jobs == ["job-1"]
    assert len(pipe.submitted) == 1  # both projects sit in the same event folder
    names = sorted(f.name for f in pipe.submitted[0][3])
    assert names == ["cork-evening.md", "cork-morning.md", "talk.md"]
    titles = {c.title for c in syncer.manifest.projects["p1"].compositions.values()}
    assert titles == {"Cork — Morning", "Cork — Evening"}


async def test_unchanged_project_is_not_read_again(settings: Settings) -> None:
    syncer, client, pipe = make(
        settings, [project("p1", "Cork")], {("p1", None): transcript(sentences(10))}
    )
    await syncer.sync(full=True)
    client.calls.clear()
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.unchanged == 1 and rnd.jobs == []
    assert calls(client, "get_project") == []
    assert len(pipe.submitted) == 1


async def test_changed_updated_at_same_text_no_new_job(settings: Settings) -> None:
    p = project("p1", "Cork")
    syncer, client, pipe = make(settings, [p], {("p1", None): transcript(sentences(10))})
    await syncer.sync(full=True)
    p.updated_at = "2026-03-05T10:00:00Z"
    rnd = await syncer.sync()
    assert rnd is not None and rnd.jobs == [] and rnd.exported == 0
    assert len(calls(client, "get_project")) == 2
    assert syncer.manifest.projects["p1"].updated_at == "2026-03-05T10:00:00Z"
    assert syncer.manifest.cursor == "2026-03-05T10:00:00Z"


async def test_changed_text_replaces_old_session(settings: Settings) -> None:
    p = project("p1", "Cork")
    transcripts = {("p1", None): transcript(sentences(10))}
    syncer, _, pipe = make(settings, [p], transcripts)
    await syncer.sync(full=True)
    old = write_session(settings, "sessions/cork/cork.md", transcript(sentences(10)))
    pipe.jobs["job-1"].state = STATE_DONE
    pipe.jobs["job-1"].files[0].action = ACTION_CONVERTED
    pipe.jobs["job-1"].files[0].output = "sessions/cork/cork.md"
    assert syncer.reconcile() is True
    comp = syncer.manifest.projects["p1"].compositions["p1-c"]
    assert comp.state == STATE_SYNCED and comp.session_path == "sessions/cork/cork.md"

    p.updated_at = "2026-03-05T10:00:00Z"
    transcripts[("p1", None)] = transcript(sentences(12, "new"))
    syncer.client.transcripts = transcripts
    rnd = await syncer.sync()
    assert rnd is not None and rnd.jobs == ["job-2"]
    assert not old.exists()
    assert comp.state == STATE_QUEUED and comp.session_path == "" and comp.job_id == "job-2"


async def test_too_short_is_skipped(settings: Settings) -> None:
    syncer, _, pipe = make(settings, [project("p1", "Clip")], {("p1", None): "**Anna:** la la la"})
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.skipped == 1 and rnd.jobs == []
    comp = syncer.manifest.projects["p1"].compositions["p1-c"]
    assert comp.state == STATE_SKIPPED and comp.reason == "too short (3 words)"
    assert pipe.submitted == []


async def test_exact_excerpt_of_existing_session_is_duplicate(settings: Settings) -> None:
    write_session(settings, "sessions/ev/full.md", " ".join(sentences(50)))
    syncer, _, pipe = make(
        settings, [project("p1", "Excerpt")], {("p1", None): transcript(sentences(50)[10:30])}
    )
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.duplicates == 1 and pipe.submitted == []
    comp = syncer.manifest.projects["p1"].compositions["p1-c"]
    assert (comp.state, comp.duplicate_of, comp.score) == (
        STATE_DUPLICATE,
        "sessions/ev/full.md",
        1.0,
    )


def _near(original: list[str]) -> list[str]:
    return original[:40] + sentences(10, "z")


async def test_near_duplicate_by_threshold(settings: Settings, tmp_path: Path) -> None:
    write_session(settings, "sessions/ev/talk.md", " ".join(sentences(50)))
    syncer, _, pipe = make(
        settings, [project("p1", "Near")], {("p1", None): transcript(_near(sentences(50)))}
    )
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.duplicates == 1
    comp = syncer.manifest.projects["p1"].compositions["p1-c"]
    assert comp.state == STATE_DUPLICATE and 0.8 <= comp.score < 0.95

    strict = settings.model_copy(update={"descript_duplicate_threshold": 0.95})
    strict_syncer, _, strict_pipe = make(
        strict, [project("p1", "Near")], {("p1", None): transcript(_near(sentences(50)))}
    )
    strict_syncer.manifest_path = tmp_path / "other.json"
    rnd = await strict_syncer.sync(full=True)
    assert rnd is not None and rnd.queued == 1 and len(strict_pipe.submitted) == 1


async def test_highlight_of_full_event_in_same_round_is_duplicate(settings: Settings) -> None:
    p = project(
        "p1",
        "Cork",
        comps=[
            Composition(id="clip", name="Highlights", duration=60),
            Composition(id="full", name="Full", duration=3600),
        ],
    )
    transcripts = {
        ("p1", "full"): transcript(sentences(50)),
        ("p1", "clip"): transcript(sentences(50)[20:30]),
    }
    syncer, client, pipe = make(settings, [p], transcripts)
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.queued == 1 and rnd.duplicates == 1
    exports = [c["composition_id"] for c in calls(client, "export_transcript")]
    assert exports == ["full", "clip"]
    clip = syncer.manifest.projects["p1"].compositions["clip"]
    assert clip.state == STATE_DUPLICATE and clip.duplicate_of == "descript:p1:full"


async def test_shares_media_with(settings: Settings) -> None:
    a = project("p1", "A", media=["cam1.mp4", "audio.wav"])
    b = project("p2", "B", updated="2026-03-02T10:00:00Z", media=["audio.wav"])
    syncer, _, _ = make(
        settings,
        [a, b],
        {
            ("p1", None): transcript(sentences(10, "a")),
            ("p2", None): transcript(sentences(10, "b")),
        },
    )
    await syncer.sync(full=True)
    assert syncer.manifest.projects["p2"].shares_media_with == ["p1"]
    assert sorted(syncer.manifest.projects["p1"].media_files) == ["audio.wav", "cam1.mp4"]
    snap = syncer.snapshot()
    by_project = {e["project_id"]: e for e in snap["entries"]}
    assert by_project["p2"]["shares_media_with"] == ["p1"]


async def test_force_exports_past_duplicate_and_length(settings: Settings) -> None:
    write_session(settings, "sessions/ev/full.md", " ".join(sentences(50)))
    p = project("p1", "Excerpt")
    q = project("p2", "Short", updated="2026-03-02T10:00:00Z")
    transcripts = {("p1", None): transcript(sentences(50)[10:30]), ("p2", None): "**A:** hi"}
    syncer, client, pipe = make(settings, [p, q], transcripts)
    await syncer.sync(full=True)
    assert pipe.submitted == []
    assert syncer.force("nope", "x") is False
    assert syncer.force("p1", "p1-c") is True
    assert syncer.force("p2", "p2-c") is True
    rnd = await syncer.sync()
    assert rnd is not None and rnd.queued == 2 and len(pipe.submitted) == 1
    for pid in ("p1", "p2"):
        comp = syncer.manifest.projects[pid].compositions[f"{pid}-c"]
        assert comp.state == STATE_QUEUED and comp.forced is True and comp.job_id == "job-1"


async def test_reconcile_states(settings: Settings) -> None:
    projects = [
        project("p1", "One"),
        project("p2", "Two", folder="08 Interviews/x", updated="2026-03-02T10:00:00Z"),
        project("p3", "Three", folder="09 Highlights", updated="2026-03-03T10:00:00Z"),
    ]
    transcripts = {(f"p{i}", None): transcript(sentences(10, f"t{i}")) for i in (1, 2, 3)}
    syncer, _, pipe = make(settings, projects, transcripts)
    rnd = await syncer.sync(full=True)
    assert rnd is not None and len(rnd.jobs) == 3
    comps = {
        pid: syncer.manifest.projects[pid].compositions[f"{pid}-c"] for pid in ("p1", "p2", "p3")
    }
    jobs = {pid: pipe.jobs[c.job_id] for pid, c in comps.items()}
    assert syncer.reconcile() is False  # still queued
    jobs["p1"].state, jobs["p1"].finished = STATE_DONE, "2026-03-04T00:00:00+00:00"
    jobs["p1"].files[0].action = ACTION_CONVERTED
    jobs["p1"].files[0].output = "sessions/up-games-cork/one.md"
    jobs["p2"].state = STATE_DONE
    jobs["p2"].files[0].action = ACTION_SKIPPED_DUPLICATE
    jobs["p2"].files[0].output = "sessions/interviews/old.md"
    jobs["p3"].state, jobs["p3"].error = "failed", "ingest: broke"
    assert syncer.reconcile() is True
    assert comps["p1"].state == STATE_SYNCED
    assert comps["p1"].session_path == "sessions/up-games-cork/one.md"
    assert comps["p1"].synced_at == "2026-03-04T00:00:00+00:00"
    assert (comps["p2"].state, comps["p2"].duplicate_of) == (
        STATE_DUPLICATE,
        "sessions/interviews/old.md",
    )
    assert (comps["p3"].state, comps["p3"].reason) == (STATE_FAILED, "ingest: broke")
    pipe.jobs.clear()
    comps["p1"].state = STATE_QUEUED
    syncer.reconcile()
    assert (comps["p1"].state, comps["p1"].reason) == (STATE_FAILED, "job is gone")


async def test_max_per_sync_moves_the_cursor_step_by_step(settings: Settings) -> None:
    limited = settings.model_copy(update={"descript_max_per_sync": 1})
    a = project("p1", "A", updated="2026-03-01T10:00:00Z")
    b = project("p2", "B", updated="2026-03-02T10:00:00Z")
    transcripts = {
        ("p1", None): transcript(sentences(10, "a")),
        ("p2", None): transcript(sentences(10, "b")),
    }
    syncer, client, pipe = make(limited, [a, b], transcripts)
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.exported == 1
    assert syncer.manifest.cursor == "2026-03-01T10:00:00Z"
    assert "p2" not in syncer.manifest.projects
    client.calls.clear()
    rnd = await syncer.sync()
    assert rnd is not None and rnd.exported == 1
    assert calls(client, "list_projects")[0]["updated_after"] == "2026-03-01T09:58:00Z"
    assert syncer.manifest.cursor == "2026-03-02T10:00:00Z"
    assert syncer.manifest.projects["p2"].compositions["p2-c"].state == STATE_QUEUED
    assert len(pipe.submitted) == 2


async def test_full_sync_lists_without_updated_after(settings: Settings) -> None:
    syncer, client, _ = make(
        settings, [project("p1", "A")], {("p1", None): transcript(sentences(10))}
    )
    await syncer.sync()
    assert calls(client, "list_projects")[0]["updated_after"] is None  # no cursor yet
    client.calls.clear()
    await syncer.sync(full=True)
    assert calls(client, "list_projects")[0]["updated_after"] is None
    client.calls.clear()
    await syncer.sync()
    assert calls(client, "list_projects")[0]["updated_after"] == "2026-03-01T09:58:00Z"


async def test_unwatched_projects_are_ignored(settings: Settings) -> None:
    projects = [project("p1", "Root", folder=""), project("p2", "Elsewhere", folder="01 Raw")]
    syncer, client, pipe = make(settings, projects, {})
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.seen == 0 and rnd.errors == []
    assert calls(client, "get_project") == []


async def test_export_error_freezes_the_cursor(settings: Settings) -> None:
    a = project("p1", "A", updated="2026-03-01T10:00:00Z")
    b = project("p2", "B", updated="2026-03-02T10:00:00Z")
    c = project("p3", "C", updated="2026-03-03T10:00:00Z")
    transcripts = {
        ("p1", None): transcript(sentences(10, "a")),
        ("p3", None): transcript(sentences(10, "c")),
    }
    syncer, client, pipe = make(settings, [a, b, c], transcripts)
    rnd = await syncer.sync(full=True)
    assert rnd is not None and len(rnd.errors) == 1 and rnd.queued == 2
    comp = syncer.manifest.projects["p2"].compositions["p2-c"]
    assert comp.state == STATE_ERROR and "no transcript" in comp.reason
    assert syncer.manifest.cursor == "2026-03-01T10:00:00Z"
    assert syncer.manifest.last_error == ""  # a single composition does not fail the round

    client.transcripts[("p2", None)] = transcript(sentences(10, "b"))
    client.calls.clear()
    rnd = await syncer.sync()
    assert rnd is not None and rnd.errors == [] and rnd.queued == 1
    assert [k["project_id"] for k in calls(client, "get_project")] == ["p2"]
    assert comp.state == STATE_QUEUED
    assert syncer.manifest.cursor == "2026-03-03T10:00:00Z"


async def test_rate_limited_waits(settings: Settings) -> None:
    syncer, client, _ = make(settings, [project("p1", "A")], {})
    client.fail = DescriptRateLimited("slow down", status=429, retry_after_s=5)
    rnd = await syncer.sync(full=True)
    assert rnd is not None and syncer.state == SYNC_ERROR
    assert "rate limited" in syncer.manifest.last_error
    assert "retrying in 5 s" in syncer.manifest.last_error  # exactly Retry-After, no floor
    client.calls.clear()
    client.fail = None
    rnd = await syncer.sync()
    assert rnd is not None and rnd.errors == ["rate limited, waiting"]
    assert client.calls == []
    assert "rate limited" in syncer.manifest.last_error


async def test_auth_error(settings: Settings) -> None:
    syncer, client, _ = make(settings, [project("p1", "A")], {})
    client.fail = DescriptAuthError("refused", status=401)
    rnd = await syncer.sync(full=True)
    assert rnd is not None and syncer.state == SYNC_ERROR
    assert syncer.manifest.last_error.startswith("unauthorized")
    saved = json.loads((Path(settings.data_dir) / MANIFEST_FILE).read_text())
    assert saved["last_error"].startswith("unauthorized")


async def test_other_descript_error_fails_the_round(settings: Settings) -> None:
    syncer, client, _ = make(settings, [project("p1", "A")], {})
    client.fail = DescriptError("GET /projects answered 500: boom", status=500)
    await syncer.sync(full=True)
    assert syncer.state == SYNC_ERROR and "500" in syncer.manifest.last_error


class GatedClient(FakeDescriptClient):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.gate = asyncio.Event()
        self.entered = asyncio.Event()

    async def status(self) -> Any:
        self.entered.set()
        await self.gate.wait()
        return await super().status()


class ExportGatedClient(FakeDescriptClient):
    """Stops inside the first ``export_transcript`` until ``gate`` is set."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.gate = asyncio.Event()
        self.entered = asyncio.Event()

    async def export_transcript(
        self, project_id: str, composition_id: str | None = None, **kwargs: Any
    ) -> str:
        self.entered.set()
        await self.gate.wait()
        return await super().export_transcript(project_id, composition_id, **kwargs)


async def test_only_one_sync_at_a_time(settings: Settings) -> None:
    client = GatedClient([project("p1", "A")], {("p1", None): transcript(sentences(10))})
    syncer = DescriptSyncer(settings, client, FakePipeline())
    first = asyncio.create_task(syncer.sync(full=True))
    await asyncio.wait_for(client.entered.wait(), 5)
    assert syncer.running is True
    assert await syncer.sync() is None
    assert syncer.request_sync() is False
    assert syncer.force("p1", "p1-c") is False
    client.gate.set()
    rnd = await first
    assert rnd is not None and rnd.queued == 1
    assert syncer.running is False


async def test_start_stop_and_request_sync(settings: Settings) -> None:
    syncer, client, pipe = make(
        settings, [project("p1", "A")], {("p1", None): transcript(sentences(10))}
    )
    syncer.initial_delay_s = 0
    await syncer.start()
    try:
        await asyncio.sleep(0.05)
        assert calls(client, "status") == []  # poll 0: only on request
        assert syncer.request_sync(full=True) is True
        deadline = time.monotonic() + 5
        while not syncer.manifest.last_sync and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
    finally:
        await syncer.stop()
    assert len(calls(client, "status")) == 1
    assert calls(client, "list_projects")[0]["updated_after"] is None
    assert syncer.manifest.last_full
    assert syncer.state == SYNC_IDLE and syncer.next_sync == ""


async def test_manifest_survives_load(settings: Settings) -> None:
    syncer, _, pipe = make(
        settings, [project("p1", "A")], {("p1", None): transcript(sentences(10))}
    )
    await syncer.sync(full=True)
    await syncer.set_watched(["01 Raw", "07 Full events/"])
    again = DescriptSyncer(settings, FakeDescriptClient(), pipe)
    again.load()
    assert again.manifest == syncer.manifest
    assert again.manifest.watched_folders == ["01 Raw", "07 Full events"]
    assert again.manifest.folders == {FULL: 1}
    assert again.manifest.folders_refreshed_at
    path = Path(settings.data_dir) / MANIFEST_FILE
    path.write_text("{not json", encoding="utf-8")
    again.load()
    assert again.manifest.projects == {}


async def test_snapshot_shape(settings: Settings) -> None:
    fixed = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
    client = FakeDescriptClient([project("p1", "A")], {("p1", None): transcript(sentences(10))})
    keyed = settings.model_copy(update={"descript_api_key": "dx_bearer_a:dx_secret_snapshot"})
    syncer = DescriptSyncer(keyed, client, FakePipeline(), now=lambda: fixed)
    await syncer.sync(full=True)
    snap = syncer.snapshot()
    assert set(snap) == {
        "configured",
        "state",
        "running",
        "drive",
        "last_sync",
        "last_full",
        "last_error",
        "next_sync",
        "rate_limit",
        "progress",
        "last_round",
        "poll_minutes",
        "folders",
        "selection_made",
        "waiting",
        "folders_refreshed_at",
        "projects",
        "counts",
        "entries",
    }
    assert snap["configured"] is True and snap["state"] == SYNC_IDLE and snap["running"] is False
    assert set(snap["rate_limit"]) == set(NOT_CONFIGURED_SNAPSHOT["rate_limit"])
    assert snap["rate_limit"]["limited"] is False
    assert snap["drive"] == "Fake Drive"
    assert snap["last_sync"] == "2026-03-10T12:00:00+00:00"
    assert snap["folders"] == FOLDERS
    assert snap["selection_made"] is False and snap["waiting"] is False
    assert snap["folders_refreshed_at"] == "2026-03-10T12:00:00+00:00"
    assert snap["projects"] == 1
    assert snap["counts"] == {
        "queued": 1,
        "synced": 0,
        "duplicate": 0,
        "skipped": 0,
        "failed": 0,
        "error": 0,
    }
    entry = snap["entries"][0]
    assert set(entry) == {
        "project_id",
        "project",
        "composition_id",
        "composition",
        "folder_path",
        "event",
        "title",
        "state",
        "reason",
        "duplicate_of",
        "score",
        "words",
        "job_id",
        "session_path",
        "synced_at",
        "shares_media_with",
    }
    assert entry["event"] == "UP Games Cork" and entry["state"] == STATE_QUEUED
    assert "dx_secret_snapshot" not in json.dumps(snap)


# ------------------------------------------------------------- end to end


async def _wait_done(runner: PipelineRunner, job_id: str, timeout: float = 30.0) -> Job:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = runner.get(job_id)
        if job is not None and job.state not in (JOB_QUEUED, JOB_RUNNING):
            return job
        await asyncio.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish")


async def test_end_to_end_with_real_steps(settings: Settings) -> None:
    store, _embedder, search = build_from_settings(settings)
    runner = PipelineRunner(settings, default_steps(store, search))
    p = project(
        "p1", "UP Games Cork", comps=[Composition(id="c1", name="UP Games Cork", duration=900)]
    )
    client = FakeDescriptClient([p], {("p1", "c1"): transcript(sentences(30))})
    syncer = DescriptSyncer(settings, client, runner)
    await runner.start()
    try:
        rnd = await syncer.sync(full=True)
        assert rnd is not None and len(rnd.jobs) == 1
        job = await _wait_done(runner, rnd.jobs[0])
        assert job.state == STATE_DONE, job.error
        session = Path(settings.knowledge_dir) / "sessions" / "up-games-cork" / "up-games-cork.md"
        text = session.read_text(encoding="utf-8")
        front, _ = parse_front_matter(text)
        assert front["source"] == "descript"
        assert front["original"] == "descript:p1:c1"
        assert front["speakers"] == ["Anna Weber", "Ben Hart"]
        assert front["descript_project"] == "UP Games Cork"
        assert syncer.reconcile() is True
        comp = syncer.manifest.projects["p1"].compositions["c1"]
        assert comp.state == STATE_SYNCED
        assert comp.session_path == "sessions/up-games-cork/up-games-cork.md"

        p.updated_at = "2026-03-06T10:00:00Z"
        client.transcripts[("p1", "c1")] = transcript(sentences(30, "changed"))
        rnd = await syncer.sync()
        assert rnd is not None and len(rnd.jobs) == 1
        job = await _wait_done(runner, rnd.jobs[0])
        assert job.state == STATE_DONE, job.error
        assert job.result["ingest"]["updated"] == 1
        assert "changed" in session.read_text(encoding="utf-8")
        assert sorted(session.parent.glob("*.md")) == [session]
        syncer.reconcile()
        assert comp.state == STATE_SYNCED and comp.session_path == (
            "sessions/up-games-cork/up-games-cork.md"
        )
    finally:
        await runner.stop()


async def test_text_turned_too_short_drops_session_and_reingests(settings: Settings) -> None:
    p = project("p1", "Cork")
    syncer, client, pipe = make(settings, [p], {("p1", None): transcript(sentences(10))})
    await syncer.sync(full=True)
    old = write_session(settings, "sessions/cork/cork.md", transcript(sentences(10)))
    comp = syncer.manifest.projects["p1"].compositions["p1-c"]
    comp.state, comp.session_path = STATE_SYNCED, "sessions/cork/cork.md"
    p.updated_at = "2026-03-05T10:00:00Z"
    client.transcripts[("p1", None)] = "**Anna:** almost nothing"
    rnd = await syncer.sync()
    assert rnd is not None and rnd.skipped == 1
    assert not old.exists()
    assert comp.state == STATE_SKIPPED and comp.session_path == ""
    assert pipe.ingest_only == ["job-2"] and rnd.jobs == ["job-2"]
    assert len(pipe.submitted) == 1  # no new batch
    rnd = await syncer.sync()
    assert rnd is not None and pipe.ingest_only == ["job-2"]  # nothing dropped this time


async def test_limit_inside_a_project_keeps_the_cursor(settings: Settings) -> None:
    limited = settings.model_copy(update={"descript_max_per_sync": 2})
    p = project(
        "p1",
        "Cork",
        comps=[
            Composition(id="a", name="A", duration=300),
            Composition(id="b", name="B", duration=200),
            Composition(id="c", name="C", duration=100),
        ],
    )
    later = project("p2", "Later", updated="2026-03-02T10:00:00Z")
    transcripts = {
        ("p1", "a"): transcript(sentences(10, "a")),
        ("p1", "b"): transcript(sentences(10, "b")),
        ("p1", "c"): transcript(sentences(10, "c")),
        ("p2", None): transcript(sentences(10, "l")),
    }
    syncer, client, pipe = make(limited, [p, later], transcripts)
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.exported == 2 and rnd.queued == 2
    entry = syncer.manifest.projects["p1"]
    assert set(entry.compositions) == {"a", "b"}
    assert entry.updated_at == ""
    assert syncer.manifest.cursor == ""
    assert "p2" not in syncer.manifest.projects
    rnd = await syncer.sync()
    assert rnd is not None and rnd.exported == 2  # c, then Later
    assert entry.compositions["c"].state == STATE_QUEUED
    assert entry.updated_at == "2026-03-01T10:00:00Z"
    assert syncer.manifest.cursor == "2026-03-02T10:00:00Z"


async def test_snapshot_writes_nothing(settings: Settings) -> None:
    syncer, _, pipe = make(
        settings, [project("p1", "A")], {("p1", None): transcript(sentences(10))}
    )
    await syncer.sync(full=True)
    path = Path(settings.data_dir) / MANIFEST_FILE
    before = path.read_text(encoding="utf-8")
    pipe.jobs["job-1"].state = STATE_DONE
    pipe.jobs["job-1"].files[0].output = "sessions/up-games-cork/a.md"
    snap = syncer.snapshot()
    assert snap["counts"]["synced"] == 1
    assert path.read_text(encoding="utf-8") == before


# ----------------------------------------------------------------- folders


def test_normalise_folders_and_ancestors() -> None:
    assert normalise_folders(["/a/b/", "a/b", "", "   ", "/", "a"]) == ["", "a", "a/b"]
    assert normalise_folders(["a/b ", "a/b /"]) == ["a/b "]  # a trailing space is part of the name
    assert watched_root("a/b /c", ["a/b "]) == "a/b "
    assert watched_root("a/b /c", normalise_folders(["a/b "])) == "a/b "
    assert ancestors("a/b/c") == ["", "a", "a/b"]
    assert ancestors("") == []


def test_folder_tree_aggregates_over_subfolders() -> None:
    index = {"": 1, "07 Full events/Cork": 2, "07 Full events/Cork/Day 2": 1, "08 Interviews": 1}
    projects = {
        "p1": ProjectEntry(
            project_id="p1",
            name="Cork",
            folder_path="07 Full events/Cork",
            compositions={
                "a": CompositionEntry(composition_id="a", state=STATE_SYNCED),
                "b": CompositionEntry(composition_id="b", state=STATE_DUPLICATE),
            },
        ),
        "p2": ProjectEntry(
            project_id="p2",
            name="Day 2",
            folder_path="07 Full events/Cork/Day 2",
            compositions={"c": CompositionEntry(composition_id="c", state=STATE_QUEUED)},
        ),
    }
    rows = folder_tree(index, projects, ["07 Full events"])
    assert [r["path"] for r in rows] == [
        "",
        "07 Full events",
        "07 Full events/Cork",
        "07 Full events/Cork/Day 2",
        "08 Interviews",
    ]
    by_path = {r["path"]: r for r in rows}
    root = by_path[""]
    assert set(root) == {
        "path",
        "name",
        "depth",
        "projects",
        "seen",
        "counts",
        "pending",
        "selected",
        "inherited",
        "watched",
    }
    assert (root["name"], root["depth"], root["projects"], root["seen"], root["pending"]) == (
        "(drive root)",
        0,
        5,
        2,
        3,
    )
    assert root["watched"] is False
    full = by_path["07 Full events"]
    assert (full["name"], full["depth"], full["projects"], full["seen"], full["pending"]) == (
        "07 Full events",
        1,
        3,
        2,
        1,
    )
    assert full["selected"] is True and full["inherited"] is False and full["watched"] is True
    assert full["counts"] == {
        "queued": 1,
        "synced": 1,
        "duplicate": 1,
        "skipped": 0,
        "failed": 0,
        "error": 0,
    }
    cork = by_path["07 Full events/Cork"]
    assert cork["inherited"] is True and cork["watched"] is True and cork["selected"] is False
    assert cork["projects"] == 3 and cork["depth"] == 2 and cork["name"] == "Cork"
    interviews = by_path["08 Interviews"]
    assert interviews["watched"] is False
    assert (interviews["projects"], interviews["seen"], interviews["pending"]) == (1, 0, 1)

    projects["p3"] = ProjectEntry(project_id="p3", name="Old", folder_path="99 Gone")
    gone = {r["path"]: r for r in folder_tree(index, projects, ["07 Full events"])}["99 Gone"]
    assert (gone["projects"], gone["seen"], gone["pending"]) == (0, 1, 0)


async def test_full_sync_indexes_folders(settings: Settings) -> None:
    projects = [
        project("p1", "Cork"),
        project("p2", "Raw", folder="01 Raw", updated="2026-03-02T10:00:00Z"),
    ]
    syncer, client, _ = make(settings, projects, {("p1", None): transcript(sentences(10))})
    await syncer.sync(full=True)
    assert syncer.manifest.folders == {"01 Raw": 1, FULL: 1}
    stamp = syncer.manifest.folders_refreshed_at
    assert stamp
    client.projects.append(project("p3", "New", folder="02 New", updated="2026-03-03T10:00:00Z"))
    await syncer.sync()
    assert calls(client, "list_projects")[-1]["updated_after"] is not None
    assert syncer.manifest.folders == {"01 Raw": 1, FULL: 1}
    assert syncer.manifest.folders_refreshed_at == stamp


async def test_watched_selection_overrides_env(settings: Settings) -> None:
    projects = [
        project("p1", "Cork"),
        project("p2", "Raw", folder="01 Raw", updated="2026-03-02T10:00:00Z"),
    ]
    transcripts = {
        ("p1", None): transcript(sentences(10, "a")),
        ("p2", None): transcript(sentences(10, "b")),
    }
    syncer, client, _ = make(settings, projects, transcripts)
    assert await syncer.set_watched(["01 Raw"]) == ["01 Raw"]
    assert syncer._full_requested is True
    await syncer.sync(full=True)
    assert calls(client, "get_project") == [{"project_id": "p2"}]
    snap = syncer.snapshot()
    assert snap["folders"] == ["01 Raw"]
    assert snap["selection_made"] is True


async def test_empty_selection_syncs_nothing(settings: Settings) -> None:
    syncer, client, _ = make(
        settings, [project("p1", "Cork")], {("p1", None): transcript(sentences(10))}
    )
    assert await syncer.set_watched([]) == []
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.seen == 0 and rnd.waiting is False
    assert calls(client, "get_project") == []
    assert syncer.manifest.folders == {FULL: 1}


async def test_require_selection_waits_but_indexes(settings: Settings) -> None:
    strict = settings.model_copy(update={"descript_require_selection": True})
    syncer, client, pipe = make(
        strict, [project("p1", "Cork")], {("p1", None): transcript(sentences(10))}
    )
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.waiting is True and rnd.seen == 0
    assert calls(client, "get_project") == [] and calls(client, "export_transcript") == []
    assert pipe.submitted == []
    assert syncer.manifest.folders == {FULL: 1}
    assert syncer.manifest.last_sync
    assert syncer.manifest.cursor == ""
    assert syncer.state == SYNC_IDLE
    assert syncer.snapshot()["waiting"] is True
    assert syncer.folder_snapshot()["waiting"] is True

    await syncer.set_watched(["07 Full events"])
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.waiting is False and rnd.queued == 1
    assert syncer.folder_snapshot()["waiting"] is False


async def test_refresh_folders_only_lists(settings: Settings) -> None:
    syncer, client, _ = make(settings, [project("p1", "Cork")], {})
    assert await syncer.refresh_folders() is True
    assert calls(client, "list_projects")[0]["updated_after"] is None
    assert calls(client, "status") == [] and calls(client, "export_transcript") == []
    assert syncer.manifest.folders == {FULL: 1}
    assert syncer.manifest.folders_refreshed_at

    client.fail = DescriptError("GET /projects answered 500: boom", status=500)
    with pytest.raises(DescriptError):
        await syncer.refresh_folders()
    assert "500" in syncer.manifest.last_error

    client.fail = DescriptRateLimited("slow down", status=429, retry_after_s=60)
    await syncer.sync(full=True)
    client.fail = None
    client.calls.clear()
    with pytest.raises(DescriptRateLimited, match="rate limited"):
        await syncer.refresh_folders()
    assert client.calls == []

    gated = GatedClient([project("p1", "A")], {("p1", None): transcript(sentences(10))})
    busy = DescriptSyncer(settings, gated, FakePipeline())
    first = asyncio.create_task(busy.sync(full=True))
    await asyncio.wait_for(gated.entered.wait(), 5)
    assert await busy.refresh_folders() is False
    gated.gate.set()
    await first


# ------------------------------------------------------- progress and last round


async def test_progress_while_reading_then_last_round(settings: Settings) -> None:
    comps = [Composition(id="c1", name="Keynote", duration=600.0)]
    client = ExportGatedClient(
        [project("p1", "Cork", comps=comps)], {("p1", "c1"): transcript(sentences(10))}
    )
    syncer = DescriptSyncer(settings, client, FakePipeline())
    task = asyncio.create_task(syncer.sync(full=True))
    try:
        await asyncio.wait_for(client.entered.wait(), 5)
        snap = syncer.snapshot()
        assert snap["state"] == "syncing"
        progress = snap["progress"]
        assert progress["phase"] == "reading"
        assert progress["project"] == "Cork" and progress["composition"] == "Keynote"
        assert progress["exported"] == 0 and progress["seen"] == 1
        assert progress["max"] == settings.descript_max_per_sync
        assert progress["started"]
        assert snap["last_round"] is None
    finally:
        client.gate.set()
    rnd = await task
    assert rnd is not None
    snap = syncer.snapshot()
    assert snap["progress"] is None
    last = snap["last_round"]
    assert last["exported"] == 1 and last["queued"] == 1
    assert last["jobs"] == rnd.jobs == ["job-1"]
    assert last["duration_s"] >= 0
    assert last["full"] is True and last["waiting"] is False and last["errors"] == []
    assert last["started"] and last["finished"]
    saved = json.loads((Path(settings.data_dir) / MANIFEST_FILE).read_text())
    assert saved["last_round"]["exported"] == 1


async def test_last_round_of_a_waiting_round(settings: Settings) -> None:
    strict = settings.model_copy(update={"descript_require_selection": True})
    syncer, _, _ = make(strict, [project("p1", "Cork")], {("p1", None): transcript(sentences(10))})
    await syncer.sync(full=True)
    last = syncer.manifest.last_round
    assert last is not None and last["waiting"] is True and last["exported"] == 0
    assert syncer.progress is None


async def test_last_round_of_a_failed_round(settings: Settings) -> None:
    syncer, client, _ = make(settings, [project("p1", "A")], {})
    client.fail = DescriptAuthError("refused", status=401)
    await syncer.sync()
    last = syncer.manifest.last_round
    assert last is not None and UNAUTHORIZED_ERROR in last["errors"]
    assert syncer.state == SYNC_ERROR and syncer.progress is None

    client.fail = DescriptRateLimited("slow down", status=429, retry_after_s=60)
    await syncer.sync()
    client.fail = None
    await syncer.sync()
    last = syncer.manifest.last_round
    assert last is not None and last["errors"] == [RATE_LIMITED_WAITING]
    assert syncer.state == SYNC_ERROR and syncer.progress is None


def test_round_summary() -> None:
    rnd = SyncRound(full=True, seen=3, exported=2, queued=2, jobs=["j"], errors=["e"])
    start, end = "2026-03-01T10:00:00+00:00", "2026-03-01T10:00:12+00:00"
    summary = round_summary(rnd, start, end)
    assert summary["duration_s"] == 12.0
    assert set(summary) == {
        "full",
        "seen",
        "unchanged",
        "exported",
        "queued",
        "skipped",
        "duplicates",
        "waiting",
        "calls",
        "errors",
        "jobs",
        "started",
        "finished",
        "duration_s",
    }
    summary["jobs"].append("x")
    assert rnd.jobs == ["j"]
    assert round_summary(rnd, end, start)["duration_s"] == 0.0
    assert round_summary(rnd, "", "")["duration_s"] == 0.0


async def test_manifest_without_last_round_loads(settings: Settings) -> None:
    path = Path(settings.data_dir) / MANIFEST_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "cursor": "c"}), encoding="utf-8")
    syncer, _, _ = make(settings, [], {})
    syncer.load()
    assert syncer.manifest.last_round is None and syncer.manifest.cursor == "c"


async def test_next_sync_after_a_direct_round(settings: Settings) -> None:
    polled = settings.model_copy(update={"descript_poll_minutes": 5})
    syncer = DescriptSyncer(
        polled,
        FakeDescriptClient([project("p1", "A")], {("p1", None): transcript(sentences(10))}),
        FakePipeline(),
        now=lambda: datetime(2026, 3, 1, 10, 0, tzinfo=UTC),
    )
    await syncer.sync(full=True)
    assert syncer.next_sync == "2026-03-01T10:05:00+00:00"

    plain, _, _ = make(settings, [project("p1", "A")], {("p1", None): transcript(sentences(10))})
    await plain.sync(full=True)
    assert plain.next_sync == ""


async def test_a_failed_save_still_ends_the_round(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    syncer, _, _ = make(settings, [project("p1", "A")], {("p1", None): transcript(sentences(10))})

    def broken(text: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(syncer, "_write", broken)
    with pytest.raises(OSError):
        await syncer.sync(full=True)
    assert syncer.progress is None and syncer.state != "syncing"

    syncer._retry_not_before = time.monotonic() + 60
    with pytest.raises(OSError):
        await syncer.sync()
    assert syncer.progress is None and syncer.state == SYNC_ERROR


async def test_next_sync_announces_the_first_round(settings: Settings) -> None:
    polled = settings.model_copy(update={"descript_poll_minutes": 5})
    syncer = DescriptSyncer(
        polled,
        FakeDescriptClient(),
        FakePipeline(),
        now=lambda: datetime(2026, 3, 1, 10, 0, tzinfo=UTC),
    )
    syncer.initial_delay_s = 20
    await syncer.start()
    try:
        assert syncer.next_sync == "2026-03-01T10:00:20+00:00"
    finally:
        await syncer.stop()


async def test_pacer_spaces_the_calls(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    paced = settings.model_copy(update={"descript_min_call_interval_s": 1.5})
    syncer, _, _ = make(paced, [], {})
    clock = [100.0]
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr("gaia.descript.sync.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("gaia.descript.sync.asyncio.sleep", fake_sleep)
    rnd = SyncRound(full=True)
    await syncer._pace(rnd)
    assert slept == []
    clock[0] += 0.5
    await syncer._pace(rnd)
    assert slept == [pytest.approx(1.0)]
    clock[0] += 2.0
    await syncer._pace(rnd)
    assert len(slept) == 1 and rnd.calls == 3


async def test_repeated_rate_limits_double_the_wait(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [1000.0]
    monkeypatch.setattr("gaia.descript.sync.time.monotonic", lambda: clock[0])
    syncer, client, _ = make(settings, [project("p1", "A")], {})
    client.fail = DescriptRateLimited("slow down", status=429, retry_after_s=5)
    await syncer.sync(full=True)
    assert "retrying in 5 s" in syncer.manifest.last_error
    assert syncer._retry_not_before - clock[0] == pytest.approx(5)
    # limited again within the window: doubled
    clock[0] += 6
    await syncer.sync(full=True)
    assert "retrying in 10 s" in syncer.manifest.last_error
    assert syncer._retry_not_before - clock[0] == pytest.approx(10)
    # a 429 long after the last one, with a header: exactly Retry-After again
    clock[0] += 600
    await syncer.sync(full=True)
    assert "retrying in 5 s" in syncer.manifest.last_error
    assert syncer._rate_limit_strikes == 1
    clock[0] += 600
    client.fail = None
    await syncer.sync(full=True)
    assert syncer._rate_limit_strikes == 0
    # without a header every 429 doubles, whenever it comes
    waits = []
    for _ in range(6):
        clock[0] += 600
        waits.append(syncer._rate_limit_wait(None))
    assert waits == [30, 60, 120, 240, 480, 480]


async def test_last_round_counts_the_calls(settings: Settings) -> None:
    syncer, _, _ = make(settings, [project("p1", "A")], {("p1", None): transcript(sentences(10))})
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.calls == 3  # list, get_project, export
    last = syncer.manifest.last_round
    assert last is not None and last["calls"] == 3


async def test_refresh_folders_backs_off_on_a_rate_limit(settings: Settings) -> None:
    syncer, client, _ = make(settings, [project("p1", "Cork")], {})
    client.fail = DescriptRateLimited("slow down", status=429, retry_after_s=5)
    with pytest.raises(DescriptRateLimited):
        await syncer.refresh_folders()
    assert "retrying in 5 s" in syncer.manifest.last_error
    assert 4 < syncer._retry_not_before - time.monotonic() <= 5
    assert syncer.snapshot()["rate_limit"]["limited"] is True
    client.fail = None
    client.calls.clear()
    with pytest.raises(DescriptRateLimited, match="rate limited"):
        await syncer.refresh_folders()
    assert client.calls == []


async def test_a_failed_submit_still_ends_the_round(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    syncer, _, _ = make(settings, [project("p1", "A")], {("p1", None): transcript(sentences(10))})

    def broken(rnd: SyncRound, batches: dict[str, Any]) -> None:
        raise RuntimeError("pipeline gone")

    monkeypatch.setattr(syncer, "_submit", broken)
    with pytest.raises(RuntimeError):
        await syncer.sync(full=True)
    assert syncer.progress is None and syncer.state != "syncing"
    assert syncer._current is None


async def test_the_real_client_is_paced_per_request(settings: Settings) -> None:
    import httpx

    from gaia.descript.client import DescriptClient

    answers = [
        {"drive_id": "d", "drive_name": "D", "api_version": "v1"},
        {"data": [], "pagination": {"next_cursor": "c2"}},
        {"data": [], "pagination": {}},
    ]

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=answers.pop(0))

    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    client = DescriptClient("k", client=http)
    syncer = DescriptSyncer(settings, client, FakePipeline())
    rnd = await syncer.sync(full=True)
    assert rnd is not None and rnd.calls == 3  # status and two listing pages
    assert client.before_request is not None
    await http.aclose()


async def test_a_rate_limit_waits_exactly_retry_after_and_shows(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [500.0]
    monkeypatch.setattr("gaia.descript.sync.time.monotonic", lambda: clock[0])
    syncer = DescriptSyncer(
        settings,
        FakeDescriptClient([project("p1", "A")], {}),
        FakePipeline(),
        now=lambda: datetime(2026, 3, 1, 10, 0, tzinfo=UTC),
    )
    syncer.client.fail = DescriptRateLimited(
        "slow down", status=429, retry_after_s=14, remaining=0, consumed=1000
    )
    await syncer.sync(full=True)
    assert syncer._retry_not_before - clock[0] == pytest.approx(14)  # no 60 s floor
    rate = syncer.snapshot()["rate_limit"]
    assert rate["limited"] is True
    assert rate["retry_at"] == "2026-03-01T10:00:14+00:00"
    assert rate["limited_at"] == "2026-03-01T10:00:00+00:00"
    assert rate["retry_after_s"] == 14 and rate["strikes"] == 1
    assert rate["remaining"] == 0 and rate["consumed"] == 1000
    assert rate["limit_per_hour"] == DESCRIPT_LIMIT_PER_HOUR == 1000
    assert rate["window_limit"] == 1000
    assert rate["calls_last_hour"] == 0  # the fake fails at status, before a paced call
    assert syncer.next_sync == rate["retry_at"]
    assert syncer.manifest.last_error == (
        "rate limited by Descript — retrying in 14 s, "
        "1000 used, 0 left in Descript's current window"
    )
    clock[0] += 14.5
    assert syncer.snapshot()["rate_limit"]["limited"] is False
    assert syncer.snapshot()["rate_limit"]["retry_at"] == ""


async def test_the_window_limit_is_what_the_last_429_showed(settings: Settings) -> None:
    syncer, client, _ = make(settings, [project("p1", "A")], {})
    assert syncer.snapshot()["rate_limit"]["window_limit"] is None
    client.fail = DescriptRateLimited(
        "slow down", status=429, retry_after_s=20, remaining=0, consumed=11
    )
    await syncer.sync(full=True)
    assert syncer.snapshot()["rate_limit"]["window_limit"] == 11
    assert syncer.manifest.last_error == (
        "rate limited by Descript — retrying in 20 s, 11 used, 0 left in Descript's current window"
    )
    syncer._retry_not_before = 0.0
    client.fail = DescriptRateLimited("slow down", status=429, retry_after_s=20)
    await syncer.sync(full=True)
    assert syncer.snapshot()["rate_limit"]["window_limit"] is None
    assert syncer.manifest.last_error.endswith("retrying in 40 s")  # limited again: doubled


async def test_a_429_without_header_doubles_from_the_default(settings: Settings) -> None:
    syncer, client, _ = make(settings, [project("p1", "A")], {})
    client.fail = DescriptRateLimited(
        "slow down", status=429, retry_after_s=DEFAULT_RETRY_AFTER_S, retry_after_given=False
    )
    await syncer.sync(full=True)
    assert "retrying in 30 s" in syncer.manifest.last_error
    syncer._retry_not_before = 0.0
    syncer._limited_mono = -1e9  # long ago: only the missing header doubles
    await syncer.sync(full=True)
    assert "retrying in 60 s" in syncer.manifest.last_error


class FirstExportLimitedClient(FakeDescriptClient):
    """The first ``export_transcript`` answers 429, every later one works."""

    def __init__(self, *args: Any, retry_after_s: float = 0.2, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.limited_once = False
        self.retry_after_s = retry_after_s

    async def export_transcript(
        self, project_id: str, composition_id: str | None = None, **kwargs: Any
    ) -> str:
        if not self.limited_once:
            self.limited_once = True
            self.calls.append(("export_transcript", {"composition_id": composition_id}))
            raise DescriptRateLimited("slow down", status=429, retry_after_s=self.retry_after_s)
        return await super().export_transcript(project_id, composition_id, **kwargs)


async def test_the_loop_goes_on_by_itself_after_a_rate_limit(settings: Settings) -> None:
    client = FirstExportLimitedClient(
        [project("p1", "A")], {("p1", None): transcript(sentences(10))}
    )
    syncer = DescriptSyncer(settings, client, FakePipeline())
    syncer.initial_delay_s = 0
    await syncer.start()
    try:
        assert syncer.request_sync(full=True) is True
        deadline = time.monotonic() + 5
        while not syncer._rate_limit["limited"] and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert syncer._rate_limit["limited"] is True
        assert syncer.next_sync == syncer._rate_limit["retry_at"]
        centry = syncer.manifest.projects["p1"].compositions["p1-c"]
        assert centry.job_id == ""  # not exported yet
        deadline = time.monotonic() + 2.0  # 0.2 s wait + 1 s slack, no request_sync
        while time.monotonic() < deadline:
            if centry.job_id and not syncer.running:
                break
            await asyncio.sleep(0.02)
    finally:
        await syncer.stop()
    assert centry.state == STATE_QUEUED and centry.job_id
    assert syncer._rate_limit["limited"] is False


async def test_a_resumed_round_exports_only_what_is_left(settings: Settings) -> None:
    comps = [
        Composition(id="c1", name="One", duration=300.0),
        Composition(id="c2", name="Two", duration=200.0),
        Composition(id="c3", name="Three", duration=100.0),
    ]
    texts = {("p1", c.id): transcript(sentences(10, tag=c.id)) for c in comps}

    class SecondExportLimited(FakeDescriptClient):
        exports = 0

        async def export_transcript(
            self, project_id: str, composition_id: str | None = None, **kwargs: Any
        ) -> str:
            self.exports += 1
            if self.exports == 2:
                self.calls.append(("export_transcript", {"composition_id": composition_id}))
                raise DescriptRateLimited("slow down", status=429, retry_after_s=0)
            return await super().export_transcript(project_id, composition_id, **kwargs)

    client = SecondExportLimited([project("p1", "Cork", comps=comps)], texts)
    syncer = DescriptSyncer(settings, client, FakePipeline())
    await syncer.sync(full=True)
    exported = [kw["composition_id"] for kw in calls(client, "export_transcript")]
    assert exported == ["c1", "c2"]
    assert syncer.manifest.projects["p1"].compositions["c1"].checked_for
    client.calls.clear()
    syncer._retry_not_before = 0.0
    rnd = await syncer.sync()
    assert rnd is not None and not rnd.errors
    exported = [kw["composition_id"] for kw in calls(client, "export_transcript")]
    assert exported == ["c2", "c3"]
    assert rnd.unchanged == 1
    states = {cid: c.state for cid, c in syncer.manifest.projects["p1"].compositions.items()}
    assert states == {"c1": STATE_QUEUED, "c2": STATE_QUEUED, "c3": STATE_QUEUED}


async def test_calls_last_hour_forgets_old_calls(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]
    monkeypatch.setattr("gaia.descript.sync.time.monotonic", lambda: clock[0])
    syncer, _, _ = make(settings, [], {})
    await syncer._pace()
    clock[0] += 1800
    await syncer._pace()
    assert syncer.calls_last_hour() == 2
    clock[0] += 1801
    assert syncer.calls_last_hour() == 1
    assert syncer.snapshot()["rate_limit"]["calls_last_hour"] == 1
    assert syncer.snapshot()["rate_limit"]["interval_s"] == 0.0


def _three_compositions() -> tuple[list[Composition], dict[tuple[str, str | None], str]]:
    comps = [
        Composition(id="c1", name="One", duration=300.0),
        Composition(id="c2", name="Two", duration=200.0),
        Composition(id="c3", name="Three", duration=100.0),
    ]
    return comps, {("p1", c.id): transcript(sentences(10, tag=c.id)) for c in comps}


class NthExportFails(FakeDescriptClient):
    """The ``nth`` ``export_transcript`` raises ``error``; every other one works."""

    def __init__(self, *args: Any, nth: int, error: Exception, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.nth, self.error, self.exports = nth, error, 0

    async def export_transcript(
        self, project_id: str, composition_id: str | None = None, **kwargs: Any
    ) -> str:
        self.exports += 1
        if self.exports == self.nth:
            self.calls.append(("export_transcript", {"composition_id": composition_id}))
            raise self.error
        return await super().export_transcript(project_id, composition_id, **kwargs)


def _exported(client: FakeDescriptClient) -> list[str | None]:
    return [kw["composition_id"] for kw in calls(client, "export_transcript")]


async def test_a_changed_project_after_an_abort_is_exported_again(settings: Settings) -> None:
    comps, texts = _three_compositions()
    limited = DescriptRateLimited("slow down", status=429, retry_after_s=0)
    client = NthExportFails([project("p1", "Cork", comps=comps)], texts, nth=2, error=limited)
    syncer = DescriptSyncer(settings, client, FakePipeline())
    await syncer.sync(full=True)
    assert _exported(client) == ["c1", "c2"]
    client.projects = [project("p1", "Cork", comps=comps, updated="2026-03-02T10:00:00Z")]
    client.calls.clear()
    syncer._retry_not_before = 0.0
    await syncer.sync()
    assert _exported(client) == ["c1", "c2", "c3"]


async def test_a_failed_entry_is_exported_despite_checked_for(settings: Settings) -> None:
    comps, texts = _three_compositions()
    syncer, client, _ = make(settings, [project("p1", "Cork", comps=comps)], texts)
    await syncer.sync(full=True)
    c1 = syncer.manifest.projects["p1"].compositions["c1"]
    assert c1.checked_for == "2026-03-01T10:00:00Z"
    c1.state = STATE_FAILED
    client.calls.clear()
    await syncer.sync()
    assert _exported(client) == ["c1"]  # c2 and c3 stay checked for this version


async def test_a_failed_export_leaves_checked_for_empty(settings: Settings) -> None:
    comps, texts = _three_compositions()
    boom = DescriptError("POST /export/transcript answered 500: boom", status=500)
    client = NthExportFails([project("p1", "Cork", comps=comps)], texts, nth=2, error=boom)
    syncer = DescriptSyncer(settings, client, FakePipeline())
    await syncer.sync(full=True)
    entries = syncer.manifest.projects["p1"].compositions
    assert entries["c2"].state == STATE_ERROR and entries["c2"].checked_for == ""
    assert entries["c1"].checked_for and entries["c3"].checked_for


async def test_an_unknown_updated_at_never_skips(settings: Settings) -> None:
    comps, texts = _three_compositions()
    syncer, client, _ = make(settings, [project("p1", "Cork", comps=comps, updated="")], texts)
    # an interrupted earlier look: the project not finished, its entries without a version
    entry = ProjectEntry(project_id="p1", name="Cork", updated_at="older")
    for comp in comps:
        entry.compositions[comp.id] = CompositionEntry(composition_id=comp.id, checked_for="")
    syncer.manifest.projects["p1"] = entry
    await syncer.sync(full=True)
    assert _exported(client) == ["c1", "c2", "c3"]


async def test_a_failed_submit_marks_the_compositions_failed(settings: Settings) -> None:
    syncer, _, pipe = make(
        settings, [project("p1", "A")], {("p1", None): transcript(sentences(10))}
    )

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("pipeline gone")

    pipe.submit = broken  # type: ignore[method-assign]
    rnd = await syncer.sync(full=True)
    assert rnd is not None and any("could not submit" in e for e in rnd.errors)
    centry = syncer.manifest.projects["p1"].compositions["p1-c"]
    assert centry.state == STATE_FAILED
    assert centry.reason == "could not queue the job: pipeline gone"


async def test_a_rate_limited_folder_refresh_only_retimes_the_loop(settings: Settings) -> None:
    syncer, client, _ = make(
        settings, [project("p1", "A")], {("p1", None): transcript(sentences(10))}
    )
    syncer.initial_delay_s = 0
    await syncer.start()
    try:
        await asyncio.sleep(0.05)
        client.fail = DescriptRateLimited("slow down", status=429, retry_after_s=0.3)
        with pytest.raises(DescriptRateLimited):
            await syncer.refresh_folders()
        client.fail = None
        assert syncer.next_sync == syncer._rate_limit["retry_at"]
        await asyncio.sleep(0.2)
        assert calls(client, "status") == []  # woken only to recompute its wait
        deadline = time.monotonic() + 3
        while not calls(client, "status") and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert len(calls(client, "status")) == 1  # the round after the wait
    finally:
        await syncer.stop()


def test_the_default_pace_stays_under_descripts_short_window() -> None:
    assert Settings.model_fields["descript_min_call_interval_s"].default == 6.0
