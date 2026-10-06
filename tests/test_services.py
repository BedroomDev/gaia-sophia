"""The service layer both the HTTP tools and Gaia's own mind call into."""

from __future__ import annotations

from pathlib import Path

import pytest

from gaia import services
from gaia.config import Settings
from gaia.runtime import Runtime, build_runtime
from gaia.services import Deps


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        sphere_driver="null",
        projection_driver="null",
        heartbeat_enabled=False,
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
        knowledge_dir=tmp_path / "knowledge",
        data_dir=tmp_path / "data",
        scenes_dir="scenes",
        query_translation=False,
    )


@pytest.fixture
async def runtime(settings: Settings) -> Runtime:
    built = build_runtime(settings)
    await built.devices.start()
    try:
        yield built
    finally:
        await built.devices.stop()


@pytest.fixture
def deps(runtime: Runtime) -> Deps:
    return runtime.deps()


async def test_set_scene_applies_to_the_sphere(deps: Deps) -> None:
    result = await services.set_scene(deps, "fire")

    assert result["ok"] is True
    assert result["scene"] == "fire"
    assert result["sphere"]["effect"] == "fire"
    assert deps.orchestrator.current_scene.name == "fire"
    assert deps.orchestrator.devices.sphere.last_state.color == result["sphere"]["color"]


async def test_set_scene_publishes_the_change(deps: Deps) -> None:
    await services.set_scene(deps, "ocean", transition_seconds=0)

    types = [event.type for event in deps.bus.history()]
    assert "scene_changed" in types


async def test_an_unknown_scene_raises_with_the_alternatives(deps: Deps) -> None:
    with pytest.raises(services.UnknownSceneError) as caught:
        await services.set_scene(deps, "volcano")

    assert caught.value.scene == "volcano"
    assert "fire" in caught.value.available


async def test_set_sphere_changes_only_the_given_fields(deps: Deps) -> None:
    await services.set_scene(deps, "fire")
    result = await services.set_sphere(deps, brightness=0.2, color=None)

    assert result["sphere"]["brightness"] == pytest.approx(0.2)
    assert result["sphere"]["effect"] == "fire"


async def test_list_scenes_names_the_builtins(deps: Deps) -> None:
    names = {scene["name"] for scene in (await services.list_scenes(deps))["scenes"]}

    assert names == {"idle", "fire", "ocean", "forest", "cosmos", "heart"}


async def test_current_state_reports_the_applied_scene(deps: Deps) -> None:
    await services.set_scene(deps, "cosmos")
    state = await services.current_state(deps)

    assert state["scene"] == "cosmos"
    # The engine tracks vitals even with the pulse switched off.
    assert state["vitals"]["mood"]


async def test_knowledge_search_returns_a_result_list(deps: Deps) -> None:
    result = await services.knowledge_search(deps, "what did we talk about", k=3)

    assert isinstance(result["results"], list)
    assert isinstance(result["spoken"], str)


async def test_knowledge_search_without_a_store_says_so() -> None:
    result = await services.knowledge_search(Deps(), "anything")

    assert result == {"results": [], "spoken": services.NO_KNOWLEDGE}


async def test_self_state_speaks_without_a_heartbeat(deps: Deps) -> None:
    result = await services.self_state(Deps(orchestrator=deps.orchestrator))

    assert result["spoken"] == services.NO_HEARTBEAT
    assert result["vitals"] is None
    assert "scene" in result


async def test_self_state_uses_the_heartbeat_when_there_is_one(deps: Deps) -> None:
    class Engine:
        def describe_for_speech(self) -> str:
            return "I'm resting."

        def snapshot(self) -> None:
            return None

    result = await services.self_state(Deps(orchestrator=deps.orchestrator, heartbeat=Engine()))

    assert result["spoken"] == "I'm resting."


async def test_deps_from_app_collects_the_state(settings: Settings) -> None:
    from gaia.main import create_app

    app = create_app(settings)
    collected = Deps.from_app(app)

    assert collected.settings is settings
    assert collected.orchestrator is app.state.orchestrator
    assert collected.registry is app.state.registry
    assert collected.bus is app.state.bus


async def test_notify_survives_a_broken_heartbeat() -> None:
    class Broken:
        def notify(self, event_type: str, **data: object) -> None:
            raise RuntimeError("no pulse")

    await services.notify(Deps(heartbeat=Broken()), "user_spoke")  # must not raise


async def test_knowledge_search_carries_when_where_and_who() -> None:
    from gaia.rag.store import Hit

    class Search:
        async def search(self, query: str, k: int = 5) -> list[Hit]:
            return [
                Hit(
                    text="We sang.",
                    source="s.md",
                    title="Night",
                    meta={"date": "2025-07-10", "event": "UP Games", "speakers": "Anna"},
                )
            ]

    result = await services.knowledge_search(Deps(search=Search()), "song")

    found = result["results"][0]
    assert found["date"] == "2025-07-10"
    assert found["event"] == "UP Games"
    assert found["speakers"] == "Anna"
    assert found["location"] == ""
    assert found["section"] == ""
    assert found["kind"] == ""


async def test_knowledge_search_filters_only_when_set_and_understood() -> None:
    from gaia.rag.search import SearchFilters

    class Filtered:
        seen: list[object] = []

        async def search(self, query: str, k: int = 5, *, filters: object = None) -> list:
            Filtered.seen.append(filters)
            return []

    class Plain:
        async def search(self, query: str, k: int = 5) -> list:
            return []

    await services.knowledge_search(Deps(search=Filtered()), "x")
    await services.knowledge_search(Deps(search=Filtered()), "x", speaker="Anna", event="UP")
    assert Filtered.seen[0] is None
    assert Filtered.seen[1] == SearchFilters(event="UP", speaker="Anna")
    # A search without filters still answers.
    assert (await services.knowledge_search(Deps(search=Plain()), "x", kind="session"))[
        "results"
    ] == []


async def test_display_publishes_text_and_allowed_images(deps: Deps) -> None:
    result = await services.display(deps, text="  Anna  ", image_url="/static/img/a.png", seconds=1)

    assert result["ok"] is True
    assert result["text"] == "Anna"
    assert result["image_url"] == "/static/img/a.png"
    assert result["seconds"] == 3.0  # clamped to 3..120
    shown = [e for e in deps.bus.history() if e.type == "display"]
    assert shown[-1].data == {
        "id": result["id"],
        "text": "Anna",
        "image_url": "/static/img/a.png",
        "seconds": 3.0,
        "clear": False,
    }


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example/x.png",
        "http://localhost/x.png",
        "/static/../secret.png",
        "javascript:alert(1)",
        "//evil.example/x.png",
        "/data/x.png",
    ],
)
async def test_display_drops_images_from_elsewhere(deps: Deps, url: str) -> None:
    result = await services.display(deps, text="Hi", image_url=url)

    assert result["ok"] is True
    assert result["image_url"] == ""
    assert result["image_dropped"] is True


async def test_display_allows_listed_hosts(tmp_path: Path) -> None:
    allowed = Settings(_env_file=None, display_image_hosts="images.example.org, cdn.example.org")
    deps = Deps(settings=allowed)

    ok = await services.display(deps, image_url="https://CDN.example.org/a.jpg", seconds=500)
    assert ok["image_url"] == "https://CDN.example.org/a.jpg"
    assert ok["seconds"] == 120.0
    assert (await services.display(deps, image_url="https://other.org/a.jpg"))["ok"] is False


async def test_display_needs_something_to_show(deps: Deps) -> None:
    assert (await services.display(deps))["ok"] is False
    assert (await services.display(deps, text="x" * 400))["text"] == "x" * 280
    cleared = await services.display(deps, clear=True)
    assert cleared["ok"] is True
    assert cleared["clear"] is True


def test_the_network_guard_blocks_foreign_hosts(network_violations: list[str]) -> None:
    import socket

    with pytest.raises(OSError):
        socket.getaddrinfo("example.org", 443)
    assert network_violations
    network_violations.clear()
