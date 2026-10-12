"""The /memory Descript routes and the sync's life inside the runtime."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from gaia.descript.client import Composition, DescriptError, FakeDescriptClient, ProjectDetail
from gaia.main import create_app
from tests.test_memory_api import CROSS_SITE, make_settings

FOLDER = "07 Full events/Test Event"
TALK = " ".join(f"Sentence {i} speaks of river stone{i} and the quiet{i} light." for i in range(6))
TRANSCRIPT = f"[00:00:01] **Anna:** {TALK}\n\n[00:00:20] **Ben:** {TALK}"


def fake_client() -> FakeDescriptClient:
    project = ProjectDetail(
        id="p1",
        name="Test Event",
        created_at="2026-02-20T09:00:00Z",
        updated_at="2026-03-01T10:00:00Z",
        folder_path=FOLDER,
        compositions=[Composition(id="c1", name="Test Event", duration=900.0)],
    )
    clips = ProjectDetail(
        id="p2",
        name="Raw Clips",
        created_at="2026-02-21T09:00:00Z",
        updated_at="2026-03-02T10:00:00Z",
        folder_path="01 Raw/Clips",
        compositions=[Composition(id="c2", name="Raw Clips", duration=900.0)],
    )
    loose = ProjectDetail(
        id="p3",
        name="Loose Talk",
        created_at="2026-02-22T09:00:00Z",
        updated_at="2026-03-03T10:00:00Z",
        folder_path="",
        compositions=[Composition(id="c3", name="Loose Talk", duration=900.0)],
    )
    transcripts: dict[tuple[str, str | None], str] = {
        ("p1", "c1"): TRANSCRIPT,
        ("p1", None): TRANSCRIPT,
        ("p2", "c2"): TRANSCRIPT,
        ("p2", None): TRANSCRIPT,
        ("p3", "c3"): TRANSCRIPT,
        ("p3", None): TRANSCRIPT,
    }
    return FakeDescriptClient([project, clips, loose], transcripts, drive_name="Lucian")


def descript_app(tmp_path: Path, **overrides: Any) -> Any:
    values: dict[str, Any] = {
        "descript_api_key": "x",
        "descript_poll_minutes": 0,
        "descript_require_selection": False,
        "descript_min_call_interval_s": 0,
        **overrides,
    }
    app = create_app(make_settings(tmp_path, **values))
    app.state.descript.client = fake_client()
    app.state.descript.initial_delay_s = 0
    return app


def _wait_for(check: Any, seconds: float = 5) -> Any:
    deadline = time.monotonic() + seconds
    value = check()
    while not value and time.monotonic() < deadline:
        time.sleep(0.05)
        value = check()
    return value


def test_not_configured(tmp_path: Path) -> None:
    with TestClient(create_app(make_settings(tmp_path))) as client:
        body = client.get("/memory/descript").json()
        assert body["configured"] is False
        assert body["progress"] is None and body["last_round"] is None
        assert client.post("/memory/descript/sync").status_code == 503
        forced = {"project_id": "p1", "composition_id": "c1"}
        assert client.post("/memory/descript/force", json=forced).status_code == 503
        assert body["waiting"] is False
        assert body["selection_made"] is False
        assert client.get("/memory/descript/folders").status_code == 503
        resp = client.put("/memory/descript/folders", json={"watched": ["07 Full events"]})
        assert resp.status_code == 503
        assert client.post("/memory/descript/folders/refresh").status_code == 503


def test_sync_feeds_the_pipeline(tmp_path: Path) -> None:
    with TestClient(descript_app(tmp_path)) as client:
        body = client.get("/memory/descript").json()
        assert body["configured"] is True
        assert body["drive"] in ("", "Lucian")
        assert isinstance(body["entries"], list)
        assert "progress" in body and "last_round" in body
        assert body["progress"] is None and body["last_round"] is None

        resp = client.post("/memory/descript/sync")
        assert resp.status_code == 200
        assert resp.json()["started"] is True

        deadline = time.monotonic() + 5
        jobs: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            jobs = client.get("/memory/jobs").json()["jobs"]
            if jobs:
                break
            time.sleep(0.05)
        assert jobs, "no job appeared"
        assert jobs[0]["event"] == "Test Event"
        assert len(jobs[0]["files"]) == 1

        def finished() -> dict[str, Any] | None:
            snap = client.get("/memory/descript").json()
            return snap if snap["last_round"] and snap["progress"] is None else None

        snap = _wait_for(finished)
        assert snap, "the round did not finish"
        last = snap["last_round"]
        assert last["exported"] == 1
        assert last["jobs"] == [jobs[0]["id"]]
        assert snap["progress"] is None


def test_cross_site_is_refused(tmp_path: Path) -> None:
    with TestClient(descript_app(tmp_path)) as client:
        assert client.post("/memory/descript/sync", headers=CROSS_SITE).status_code == 403
        forced = {"project_id": "p1", "composition_id": "c1"}
        resp = client.post("/memory/descript/force", json=forced, headers=CROSS_SITE)
        assert resp.status_code == 403


def test_force_unknown_composition_is_404(tmp_path: Path) -> None:
    with TestClient(descript_app(tmp_path)) as client:
        forced = {"project_id": "nope", "composition_id": "nope"}
        assert client.post("/memory/descript/force", json=forced).status_code == 404


def test_syncer_is_stopped_with_the_app(tmp_path: Path) -> None:
    app = descript_app(tmp_path)
    syncer = app.state.runtime.descript
    with TestClient(app):
        assert syncer._task is not None
        assert not syncer._task.done()
    assert syncer._task is None
    assert syncer.running is False


FOLDER_KEYS = {"folders", "watched", "selection_made", "waiting", "refreshed_at"}
DRIVE_FOLDERS = ["", "01 Raw", "01 Raw/Clips", "07 Full events", "07 Full events/Test Event"]
#: Default watched folders without a project on the fake drive.
DEFAULT_ONLY = ["08 Interviews", "09 Highlights"]


def test_folders_refresh_get_put(tmp_path: Path) -> None:
    with TestClient(descript_app(tmp_path)) as client:
        resp = client.post("/memory/descript/folders/refresh")
        assert resp.status_code == 200
        body = resp.json()
        assert set(body) == FOLDER_KEYS
        rows = {row["path"]: row for row in body["folders"]}
        # The tree also lists watched folders the drive does not have (yet).
        assert [row["path"] for row in body["folders"]] == [*DRIVE_FOLDERS, *DEFAULT_ONLY]
        assert all(rows[path]["projects"] == 0 for path in DEFAULT_ONLY)
        assert rows[""]["name"] == "(drive root)"
        assert rows[""]["depth"] == 0
        assert rows[""]["projects"] == 3
        assert rows["01 Raw"]["projects"] == 1
        assert rows["01 Raw"]["depth"] == 1
        assert body["watched"] == ["07 Full events", "08 Interviews", "09 Highlights"]
        assert body["selection_made"] is False

        watched = {"watched": ["01 Raw/", "01 Raw/Clips", " "]}
        resp = client.put("/memory/descript/folders", json=watched)
        assert resp.status_code == 200
        body = resp.json()
        assert body["watched"] == ["01 Raw", "01 Raw/Clips"]
        assert body["selection_made"] is True
        assert [row["path"] for row in body["folders"]] == DRIVE_FOLDERS
        clips = {row["path"]: row for row in body["folders"]}["01 Raw/Clips"]
        # Chosen itself, so selected rather than inherited from "01 Raw".
        assert clips["selected"] is True
        assert clips["inherited"] is False
        assert clips["watched"] is True
        # The PUT wakes a round that may change counts; compare only what it cannot.
        again = client.get("/memory/descript/folders").json()
        assert again["watched"] == body["watched"]
        assert again["selection_made"] is True
        again_clips = {row["path"]: row for row in again["folders"]}["01 Raw/Clips"]
        assert again_clips["selected"] is True and again_clips["watched"] is True

        manifest = json.loads((tmp_path / "data" / "descript_sync.json").read_text("utf-8"))
        assert manifest["watched_folders"] == ["01 Raw", "01 Raw/Clips"]

        many = {"watched": [f"folder {i}" for i in range(201)]}
        assert client.put("/memory/descript/folders", json=many).status_code == 400
        long = {"watched": ["x" * 501]}
        assert client.put("/memory/descript/folders", json=long).status_code == 400


def test_folders_cross_site_is_refused(tmp_path: Path) -> None:
    with TestClient(descript_app(tmp_path)) as client:
        assert client.get("/memory/descript/folders", headers=CROSS_SITE).status_code == 200
        watched = {"watched": ["07 Full events"]}
        resp = client.put("/memory/descript/folders", json=watched, headers=CROSS_SITE)
        assert resp.status_code == 403
        resp = client.post("/memory/descript/folders/refresh", headers=CROSS_SITE)
        assert resp.status_code == 403


def test_folders_refresh_409_while_syncing(tmp_path: Path, monkeypatch: Any) -> None:
    app = descript_app(tmp_path)

    async def busy() -> bool:
        return False

    monkeypatch.setattr(app.state.descript, "refresh_folders", busy)
    with TestClient(app) as client:
        resp = client.post("/memory/descript/folders/refresh")
        assert resp.status_code == 409
        assert resp.json()["detail"] == "A sync is already running."


def test_folders_refresh_502_on_descript_error(tmp_path: Path) -> None:
    app = descript_app(tmp_path)
    app.state.descript.client.fail = DescriptError("GET /projects answered 500: boom", status=500)
    with TestClient(app) as client:
        resp = client.post("/memory/descript/folders/refresh")
        assert resp.status_code == 502
        assert "500" in resp.json()["detail"]
        assert "500" in client.get("/memory/descript").json()["last_error"]


def test_waits_for_selection_then_runs(tmp_path: Path) -> None:
    with TestClient(descript_app(tmp_path, descript_require_selection=True)) as client:
        assert client.post("/memory/descript/sync").status_code == 200
        status = _wait_for(
            lambda: (body := client.get("/memory/descript").json())["last_sync"] and body
        )
        assert status, "no round finished"
        assert status["waiting"] is True
        assert status["selection_made"] is False
        assert client.get("/memory/jobs").json()["jobs"] == []

        folders = client.get("/memory/descript/folders").json()
        assert [row["path"] for row in folders["folders"]] == [*DRIVE_FOLDERS, *DEFAULT_ONLY]
        assert folders["waiting"] is True

        resp = client.put("/memory/descript/folders", json={"watched": ["07 Full events"]})
        assert resp.status_code == 200
        assert resp.json()["waiting"] is False

        jobs = _wait_for(lambda: client.get("/memory/jobs").json()["jobs"])
        assert jobs, "no job appeared"
        assert jobs[0]["event"] == "Test Event"
        assert len(jobs[0]["files"]) == 1
