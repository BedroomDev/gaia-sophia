"""A text conversation, from hello to a transcript in the knowledge base."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from gaia.config import Settings
from gaia.conversation.brain import Brain
from gaia.conversation.session import SOURCE, TalkSession
from gaia.rag.store import CONVERSATIONS_COLLECTION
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
        openrouter_api_key="test-key",
        llm_model="test/model",
    )


@pytest.fixture
async def runtime(settings: Settings) -> Runtime:
    built = build_runtime(settings)
    await built.devices.start()
    try:
        yield built
    finally:
        await built.devices.stop()


def answering(*texts: str) -> httpx.AsyncClient:
    """A client that replies with each text in turn."""
    remaining = list(texts)

    def handle(request: httpx.Request) -> httpx.Response:
        content = remaining.pop(0) if remaining else "..."
        return httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": content}}]}
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handle))


def session_for(runtime: Runtime, settings: Settings, *texts: str) -> TalkSession:
    deps = runtime.deps()
    return TalkSession(Brain(deps, settings, client=answering(*texts)), deps, settings)


async def test_a_conversation_is_written_to_the_knowledge_base(
    runtime: Runtime, settings: Settings
) -> None:
    session = session_for(runtime, settings, "I am here.", "Rest well.")
    await session.start()
    await session.turn("hello")
    await session.turn("goodnight")
    path = await session.end()

    assert path is not None
    assert path.parent == settings.knowledge_dir / "conversations"
    assert path.name.endswith("-repl.md")

    text = path.read_text(encoding="utf-8")
    front_matter = yaml.safe_load(text.split("---")[1])
    assert front_matter["source"] == SOURCE
    assert front_matter["date"] == session.started_at.date().isoformat()
    assert front_matter["turns"] == 4
    assert front_matter["title"]

    assert "**Visitor:** hello" in text
    assert "**Gaia:** I am here." in text
    assert "**Gaia:** Rest well." in text


async def test_the_transcript_survives_the_chunker(runtime: Runtime, settings: Settings) -> None:
    from gaia.rag.chunker import chunk_text

    session = session_for(runtime, settings, "The water remembers.")
    await session.start()
    await session.turn("tell me about the ocean")
    path = await session.end()

    assert path is not None
    chunks = chunk_text(path.read_text(encoding="utf-8"), source="conversations/x.md")
    assert chunks
    assert chunks[0].title


async def test_what_was_said_is_kept_apart_from_what_gaia_remembers(
    runtime: Runtime, settings: Settings
) -> None:
    session = session_for(runtime, settings, "The kingfisher waits by the river.")
    await session.start()
    await session.turn("tell me something")
    await session.end()

    conversations = runtime.store.sibling(CONVERSATIONS_COLLECTION)
    assert any(source.startswith("conversations/") for source in conversations.sources())
    assert not any(source.startswith("conversations/") for source in runtime.store.sources())

    hits = await runtime.search.search("kingfisher", k=3)
    assert not any("kingfisher" in hit.text for hit in hits)


async def test_an_empty_conversation_leaves_nothing_behind(
    runtime: Runtime, settings: Settings
) -> None:
    session = session_for(runtime, settings)
    await session.start()

    assert await session.end() is None
    assert not (settings.knowledge_dir / "conversations").exists()


async def test_the_heartbeat_is_told_when_it_starts_and_ends(
    runtime: Runtime, settings: Settings
) -> None:
    heard: list[str] = []

    class Engine:
        def notify(self, event_type: str, **data: Any) -> None:
            heard.append(event_type)

        def describe_for_speech(self) -> str:
            return "I'm resting."

    deps = Deps(
        settings=settings,
        registry=runtime.registry,
        orchestrator=runtime.orchestrator,
        bus=runtime.bus,
        heartbeat=Engine(),
    )
    session = TalkSession(Brain(deps, settings, client=answering("Hello.")), deps, settings)
    await session.start()
    await session.turn("hello")
    await session.end()

    assert heard[0] == "conversation_started"
    assert heard[-1] == "conversation_ended"
    assert "user_spoke" in heard and "agent_spoke" in heard


async def test_the_transcript_is_announced_on_the_bus(runtime: Runtime, settings: Settings) -> None:
    session = session_for(runtime, settings, "Here.")
    await session.start()
    await session.turn("hello")
    path = await session.end()

    logged = next(e for e in runtime.bus.history() if e.type == "conversation_logged")
    assert logged.data["path"] == str(path)


def test_the_repl_refuses_to_run_without_a_key(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    from gaia.conversation import repl

    monkeypatch.setattr(
        repl, "get_settings", lambda: settings.model_copy(update={"openrouter_api_key": ""})
    )
    assert repl.main(["--text"]) == 2


def test_the_repl_holds_a_conversation(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    from gaia.conversation import brain as brain_module
    from gaia.conversation import repl

    scripted = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "set_scene",
                                    "arguments": json.dumps({"scene": "fire"}),
                                },
                            }
                        ],
                    }
                }
            ]
        },
        {"choices": [{"message": {"role": "assistant", "content": "Let me bring the fire in."}}]},
    ]

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=scripted.pop(0))

    monkeypatch.setattr(
        brain_module.Brain,
        "client",
        property(lambda self: httpx.AsyncClient(transport=httpx.MockTransport(handle))),
    )

    lines = iter(["I am angry", "/bye"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    monkeypatch.setattr(repl, "get_settings", lambda: settings)

    assert repl.main(["--text", "--no-heartbeat"]) == 0

    printed = capsys.readouterr().out
    assert "gaia> Let me bring the fire in." in printed
    assert "[tools: set_scene(fire)]" in printed
    assert "Kept at" in printed
    assert (settings.knowledge_dir / "conversations").is_dir()
