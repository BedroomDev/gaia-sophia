"""The /memory Descript routes and the sync's life inside the runtime."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from gaia.descript.client import Composition, FakeDescriptClient, ProjectDetail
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
    return FakeDescriptClient(
        [project], {("p1", "c1"): TRANSCRIPT, ("p1", None): TRANSCRIPT}, drive_name="Lucian"
    )


def descript_app(tmp_path: Path) -> Any:
    app = create_app(make_settings(tmp_path, descript_api_key="x", descript_poll_minutes=0))
    app.state.descript.client = fake_client()
    app.state.descript.initial_delay_s = 0
    return app


def test_not_configured(tmp_path: Path) -> None:
    with TestClient(create_app(make_settings(tmp_path))) as client:
        body = client.get("/memory/descript").json()
        assert body["configured"] is False
        assert client.post("/memory/descript/sync").status_code == 503
        forced = {"project_id": "p1", "composition_id": "c1"}
        assert client.post("/memory/descript/force", json=forced).status_code == 503


def test_sync_feeds_the_pipeline(tmp_path: Path) -> None:
    with TestClient(descript_app(tmp_path)) as client:
        body = client.get("/memory/descript").json()
        assert body["configured"] is True
        assert body["drive"] in ("", "Lucian")
        assert isinstance(body["entries"], list)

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
