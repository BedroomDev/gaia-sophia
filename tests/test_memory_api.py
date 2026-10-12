"""The /memory API: upload, jobs, retry, status and the session overview."""

from __future__ import annotations

import asyncio
import shutil
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gaia.api.memory import MAX_NAME_CHARS, list_sessions, safe_filename
from gaia.config import Settings
from gaia.main import create_app
from gaia.rag.ingest import Ingestor, manifest_path_for
from gaia.rag.pipeline import Job, PipelineSteps

TALK = (
    "We gathered by the river in the early light and spoke about the water. "
    "The elders told of the old crossings and the songs that carried people over. "
    "Someone mentioned the whistles that the children made from reeds each summer. "
    "Then the circle turned to the fields, the harvest, and the long walk home. "
    "Every voice was heard before the fire was lit, and the night was quiet after."
)
META = {
    "event": "UP Games Cork",
    "date": "2025-07-10",
    "speakers": "Anna, Ben",
    "location": "Cork",
    "language": "en",
}
CROSS_SITE = {"Sec-Fetch-Site": "cross-site"}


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
        "query_translation": False,
        "tool_secret": "test",
        "upload_max_file_mb": 1,
        "upload_max_files": 3,
        **overrides,
    }
    return Settings(_env_file=None, **values)


class FakeSteps:
    """Records each step; can fail one of them."""

    def __init__(self, fail: str | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.fail = fail

    def _step(self, name: str) -> Callable[..., Any]:
        async def run(job: Job, *args: Any) -> dict[str, Any]:
            self.calls.append((job.id, name))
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


def build(tmp_path: Path, fake: FakeSteps | None = None, **overrides: Any) -> FastAPI:
    app = create_app(make_settings(tmp_path, **overrides))
    if fake is not None:
        app.state.pipeline.steps = fake.steps()
    return app


@pytest.fixture
def fake() -> FakeSteps:
    return FakeSteps()


@pytest.fixture
def app(tmp_path: Path, fake: FakeSteps) -> FastAPI:
    return build(tmp_path, fake)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def knowledge(tmp_path: Path) -> Path:
    return tmp_path / "knowledge"


def upload(
    client: TestClient,
    files: list[tuple[str, bytes]],
    meta: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
) -> Any:
    return client.post(
        "/memory/upload",
        data=META if meta is None else meta,
        files=[("files", (name, content)) for name, content in files],
        headers=headers,
    )


def wait_for(client: TestClient, job_id: str, state: str, timeout: float = 10) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    job: dict[str, Any] = {}
    while time.monotonic() < deadline:
        job = client.get(f"/memory/jobs/{job_id}").json()
        if job.get("state") == state:
            return job
        if job.get("state") in {"done", "failed", "aborted"} and state != job.get("state"):
            break
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not reach {state}: {job}")


# ------------------------------------------------------------- happy path


def test_upload_writes_the_batch_and_runs_the_job(
    client: TestClient, fake: FakeSteps, tmp_path: Path
) -> None:
    response = upload(client, [("a.txt", TALK.encode()), ("b.txt", b"second talk")])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["rejected"] == []
    job = body["job"]
    assert job["event"] == "UP Games Cork"
    batch = knowledge(tmp_path) / job["batch_dir"]
    assert batch.parent == knowledge(tmp_path) / "inbox" / "up-games-cork"
    assert (batch / "a.txt").read_text(encoding="utf-8") == TALK
    assert (batch / "b.txt").is_file()
    meta = yaml.safe_load((batch / "_meta.yaml").read_text(encoding="utf-8"))
    assert meta == {
        "event": "UP Games Cork",
        "date": "2025-07-10",
        "location": "Cork",
        "speakers": ["Anna", "Ben"],
        "language": "en",
    }
    assert [f["name"] for f in job["files"]] == ["a.txt", "b.txt"]
    assert all(f["kind"] == "text" for f in job["files"])
    listed = client.get("/memory/jobs").json()["jobs"]
    assert job["id"] in [j["id"] for j in listed]
    done = wait_for(client, job["id"], "done")
    assert fake.names(job["id"]) == ["prep", "ingest", "overview"]
    assert done["result"]["ingest"] == {"ran": "ingest"}


def test_meta_yaml_has_only_set_keys(client: TestClient, tmp_path: Path) -> None:
    response = upload(client, [("a.txt", b"hello")], meta={"event": "Solo", "date": ""})
    assert response.status_code == 200, response.text
    batch = knowledge(tmp_path) / response.json()["job"]["batch_dir"]
    assert yaml.safe_load((batch / "_meta.yaml").read_text(encoding="utf-8")) == {"event": "Solo"}


# ------------------------------------------------------------- validation


def test_bad_metadata_and_too_many_files(client: TestClient, tmp_path: Path) -> None:
    no_event = {k: v for k, v in META.items() if k != "event"}
    assert upload(client, [("a.txt", b"x")], meta=no_event).status_code in (400, 422)
    bad_date = upload(client, [("a.txt", b"x")], meta={**META, "date": "2025-13-40"})
    assert bad_date.status_code == 400
    assert isinstance(bad_date.json()["detail"], str)
    bad_language = upload(client, [("a.txt", b"x")], meta={**META, "language": "english!"})
    assert bad_language.status_code == 400
    many = upload(client, [(f"{i}.txt", b"x") for i in range(4)])
    assert many.status_code == 400
    assert not (knowledge(tmp_path) / "inbox").exists()


def test_oversize_file_is_rejected(client: TestClient, tmp_path: Path) -> None:
    big = b"a" * (1024 * 1024 + 1)
    mixed = upload(client, [("big.txt", big), ("ok.txt", b"fine")])
    assert mixed.status_code == 200, mixed.text
    rejected = mixed.json()["rejected"]
    assert len(rejected) == 1 and rejected[0]["name"] == "big.txt"
    assert "larger than" in rejected[0]["reason"]
    batch = knowledge(tmp_path) / mixed.json()["job"]["batch_dir"]
    assert sorted(p.name for p in batch.iterdir()) == ["_meta.yaml", "ok.txt"]

    alone = upload(client, [("big.txt", big)], meta={"event": "Only Big"})
    assert alone.status_code == 400
    detail = alone.json()["detail"]
    assert detail["detail"] == "no usable file"
    assert "larger than" in detail["rejected"][0]["reason"]
    assert not (knowledge(tmp_path) / "inbox" / "only-big").exists() or not any(
        (knowledge(tmp_path) / "inbox" / "only-big").iterdir()
    )


def test_a_declared_oversize_upload_is_refused_before_parsing(
    client: TestClient, tmp_path: Path
) -> None:
    # 3 files x 1 MiB + 1 MiB for the form is the most this server accepts.
    allowed = 4 * 1024 * 1024
    response = client.post(
        "/memory/upload",
        content=b"--x--\r\n",
        headers={
            "Content-Type": "multipart/form-data; boundary=x",
            "Content-Length": str(allowed + 1),
        },
    )
    assert response.status_code == 413
    assert response.json()["detail"] == "The upload is larger than the server accepts."
    assert not (knowledge(tmp_path) / "inbox").exists()
    at_limit = client.post(
        "/memory/upload",
        content=b"--x--\r\n",
        headers={
            "Content-Type": "multipart/form-data; boundary=x",
            "Content-Length": str(allowed),
        },
    )
    assert at_limit.status_code != 413


def test_file_names_are_made_safe(client: TestClient, tmp_path: Path) -> None:
    response = upload(
        client,
        [
            ("../../evil.txt", b"evil"),
            ("..", b"dots"),
            ("Vortrag Öl.TXT", b"oil"),
        ],
    )
    assert response.status_code == 200, response.text
    batch = knowledge(tmp_path) / response.json()["job"]["batch_dir"]
    assert sorted(p.name for p in batch.iterdir()) == ["Vortrag Öl.txt", "_meta.yaml", "evil.txt"]
    assert not (tmp_path / "evil.txt").exists()
    assert not (knowledge(tmp_path) / "evil.txt").exists()
    assert not (knowledge(tmp_path) / "inbox" / "evil.txt").exists()
    assert [r["name"] for r in response.json()["rejected"]] == [".."]

    refused = upload(
        client,
        [("_meta.yaml", b"event: x"), (".hidden.txt", b"x"), ("notes.exe", b"MZ")],
    )
    assert refused.status_code == 400
    assert len(refused.json()["detail"]["rejected"]) == 3

    twins = upload(client, [("talk.txt", b"one"), ("talk.txt", b"two")])
    assert twins.status_code == 200
    batch = knowledge(tmp_path) / twins.json()["job"]["batch_dir"]
    assert (batch / "talk.txt").read_bytes() == b"one"
    assert (batch / "talk-2.txt").read_bytes() == b"two"


def test_safe_filename_units() -> None:
    assert safe_filename("../../evil.txt") == "evil.txt"
    assert safe_filename("C:\\Users\\x\\talk.md") == "talk.md"
    assert safe_filename("..") is None
    assert safe_filename("") is None
    assert safe_filename(None) is None
    assert safe_filename(".hidden.txt") is None
    assert safe_filename("~$draft.docx") is None
    assert safe_filename("_meta.yaml") is None
    assert safe_filename("notes.exe") is None
    assert safe_filename("noext") is None
    assert safe_filename(".txt") is None
    assert safe_filename("Vortrag Öl.TXT") == "Vortrag Öl.txt"
    decomposed = "O\u0308l.txt"
    assert safe_filename(decomposed) == "\u00d6l.txt"
    assert safe_filename("a\x00b\tc\n.txt") == "abc.txt"
    assert safe_filename("  many    spaces  .txt") == "many spaces.txt"
    assert safe_filename("talk.MP3") == "talk.mp3"
    long = safe_filename("x" * 300 + ".docx")
    assert long is not None and len(long) == MAX_NAME_CHARS and long.endswith(".docx")


def test_content_must_match_the_extension(client: TestClient) -> None:
    response = upload(
        client,
        [("fake.docx", b"not a zip"), ("bad.txt", b"\xff\xfe\xfa broken"), ("ok.md", b"# Hi")],
    )
    assert response.status_code == 200, response.text
    reasons = {r["name"]: r["reason"] for r in response.json()["rejected"]}
    assert set(reasons) == {"fake.docx", "bad.txt"}
    assert reasons["bad.txt"] == "not a text file"
    assert [f["name"] for f in response.json()["job"]["files"]] == ["ok.md"]


def test_media_needs_a_transcription_key(client: TestClient) -> None:
    response = upload(client, [("talk.mp3", b"ID3fake")])
    assert response.status_code == 400
    assert "no transcription key" in response.json()["detail"]["rejected"][0]["reason"]


def test_media_with_a_key_is_accepted(tmp_path: Path, fake: FakeSteps) -> None:
    app = build(tmp_path, fake, elevenlabs_api_key="x")
    with TestClient(app) as client:
        response = upload(client, [("talk.mp3", b"ID3fake")])
        assert response.status_code == 200, response.text
        job = response.json()["job"]
        assert job["files"][0]["kind"] == "media"
        wait_for(client, job["id"], "done")
        assert fake.names(job["id"]) == ["transcribe", "prep", "ingest", "overview"]
        assert ".mp3" in client.get("/memory/status").json()["media_suffixes"]


# ---------------------------------------------------------------- guards


def test_cross_site_requests_are_refused(client: TestClient, tmp_path: Path) -> None:
    assert upload(client, [("a.txt", b"x")], headers=CROSS_SITE).status_code == 403
    assert not (knowledge(tmp_path) / "inbox").exists()
    assert client.post("/memory/jobs/whatever/retry", headers=CROSS_SITE).status_code == 403


def test_status_reports_the_page_settings(client: TestClient) -> None:
    status = client.get("/memory/status").json()
    assert status["enabled"] is True
    assert status["media"] is False
    assert status["distill"] is False
    assert ".txt" in status["text_suffixes"] and ".docx" in status["text_suffixes"]
    assert status["media_suffixes"] == []
    assert status["max_file_mb"] == 1
    assert status["max_files"] == 3
    assert status["running"] is None
    assert status["queued"] == 0
    assert status["knowledge"] == {"chunks": 0}


def test_without_a_pipeline_memory_is_off(app: FastAPI) -> None:
    app.state.pipeline = None
    with TestClient(app) as client:
        assert client.get("/memory/status").json()["enabled"] is False
        response = upload(client, [("a.txt", b"x")])
        assert response.status_code == 503
        assert response.json()["detail"] == "Her memory is not available on this server"
        assert client.get("/memory/jobs").json() == {"jobs": []}
        assert client.get("/memory/jobs/nope").status_code == 404


# ------------------------------------------------------------------ retry


def test_retry_a_failed_job(tmp_path: Path) -> None:
    fake = FakeSteps(fail="prep")
    app = build(tmp_path, fake)
    with TestClient(app) as client:
        first = upload(client, [("a.txt", b"hello")]).json()["job"]
        wait_for(client, first["id"], "failed")
        fake.fail = None
        retried = client.post(f"/memory/jobs/{first['id']}/retry")
        assert retried.status_code == 200, retried.text
        second = retried.json()["job"]
        assert second["id"] != first["id"]
        assert second["batch_dir"] == first["batch_dir"]
        wait_for(client, second["id"], "done")

        shutil.rmtree(knowledge(tmp_path) / first["batch_dir"])
        gone = client.post(f"/memory/jobs/{first['id']}/retry")
        assert gone.status_code == 409
        assert gone.json()["detail"] == "batch folder is gone"
        assert client.post("/memory/jobs/unknown/retry").status_code == 404


# --------------------------------------------------------------- sessions


SESSION = """---
title: Opening Circle
date: 2025-07-10
event: UP Games Cork
speakers: [Anna]
---

# Opening Circle

## Summary

They opened the games together.

## Transcript

{words}
"""


def test_sessions_overview(tmp_path: Path, fake: FakeSteps) -> None:
    app = build(tmp_path, fake)
    root = knowledge(tmp_path)
    folder = root / "sessions" / "up-games-cork"
    folder.mkdir(parents=True)
    words = " ".join(f"word{i}" for i in range(50))
    (folder / "opening.md").write_text(SESSION.format(words=words), encoding="utf-8")
    (folder / "_meta.yaml").write_text("location: Cork\n", encoding="utf-8")
    (folder / ".draft.md").write_text("# hidden", encoding="utf-8")
    inbox = root / "inbox" / "later" / "b1"
    inbox.mkdir(parents=True)
    (inbox / "waiting.txt").write_text("soon", encoding="utf-8")
    (inbox / "_meta.yaml").write_text("event: later\n", encoding="utf-8")

    settings = app.state.settings
    ingestor = Ingestor(
        app.state.store, app.state.search.embedder, root, manifest_path_for(settings)
    )
    asyncio.run(ingestor.ingest())

    with TestClient(app) as client:
        body = client.get("/memory/sessions").json()
    assert len(body["sessions"]) == 1
    session = body["sessions"][0]
    assert session["source"] == "sessions/up-games-cork/opening.md"
    assert session["title"] == "Opening Circle"
    assert session["event"] == "UP Games Cork"
    assert session["date"] == "2025-07-10"
    assert session["location"] == "Cork"
    assert session["speakers"] == ["Anna"]
    assert session["words"] == 50
    assert session["chunks"] > 0
    assert session["distilled"] is True
    assert body["events"][0] == {
        "event": "UP Games Cork",
        "sessions": 1,
        "words": 50,
        "chunks": session["chunks"],
    }
    assert body["pending"] == ["inbox/later/b1/waiting.txt"]
    assert body["totals"] == {"sessions": 1, "words": 50, "chunks": session["chunks"]}


def test_list_sessions_without_store_or_files(tmp_path: Path) -> None:
    empty = list_sessions(tmp_path / "nothing", None)
    assert empty == {
        "sessions": [],
        "events": [],
        "pending": [],
        "totals": {"sessions": 0, "words": 0, "chunks": 0},
    }
    folder = tmp_path / "sessions" / "b-event"
    folder.mkdir(parents=True)
    (folder / "plain.md").write_text("Just some words here", encoding="utf-8")
    other = tmp_path / "sessions" / "a-event"
    other.mkdir(parents=True)
    (other / "x.md").write_text("---\ndate: 2024-01-01\n---\nOne two", encoding="utf-8")
    body = list_sessions(tmp_path, None)
    plain = next(s for s in body["sessions"] if s["source"].endswith("plain.md"))
    assert plain["title"] == "plain"
    assert plain["event"] == "b-event"
    assert plain["words"] == 4
    assert plain["chunks"] == 0
    assert plain["distilled"] is False
    # The event with a dated session comes first, undated ones after.
    assert [e["event"] for e in body["events"]] == ["a-event", "b-event"]


# ------------------------------------------------------------ end to end


def test_end_to_end_offline_with_the_real_steps(tmp_path: Path) -> None:
    app = build(tmp_path)
    with TestClient(app) as client:
        response = upload(client, [("talk.txt", TALK.encode())])
        assert response.status_code == 200, response.text
        job = wait_for(client, response.json()["job"]["id"], "done", timeout=30)
        assert job["result"]["ingest"]["chunks"] > 0
        assert client.get("/health").json()["knowledge"]["chunks"] > 0
        sessions = client.get("/memory/sessions").json()
        assert sessions["totals"]["chunks"] > 0
        assert sessions["sessions"][0]["event"] == "UP Games Cork"
    assert (knowledge(tmp_path) / "INDEX.md").is_file()
