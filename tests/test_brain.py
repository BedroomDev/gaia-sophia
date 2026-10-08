"""Gaia's own mind, against a scripted OpenRouter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from gaia.config import Settings
from gaia.conversation.brain import FALLBACK_LINE, MEMORY_PREFIX, Brain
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


@pytest.fixture
def deps(runtime: Runtime) -> Deps:
    return runtime.deps()


def said(text: str) -> dict[str, Any]:
    """One assistant message with words in it."""
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def called(name: str, arguments: dict[str, Any], call_id: str = "call-1") -> dict[str, Any]:
    """One assistant message asking for a tool."""
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ],
                }
            }
        ]
    }


class Script:
    """Answers requests from a list of responses and records what it was sent."""

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        response = self.responses.pop(0) if self.responses else said("...")
        if isinstance(response, int):
            return httpx.Response(response, json={"error": "no"})
        return httpx.Response(200, json=response)

    @property
    def messages(self) -> list[dict[str, Any]]:
        """The messages of the last request."""
        return self.requests[-1]["messages"]


def brain_with(script: Script, deps: Deps, settings: Settings, **kwargs: Any) -> Brain:
    return Brain(deps, settings, client=script.client(), **kwargs)


# ------------------------------------------------------------ plain answers


async def test_a_plain_answer_comes_back(deps: Deps, settings: Settings) -> None:
    script = Script(said("I'm here with you."))
    brain = brain_with(script, deps, settings)

    reply = await brain.respond("hello")

    assert reply.text == "I'm here with you."
    assert reply.tools_used == []
    assert reply.elapsed_s >= 0


async def test_the_request_is_shaped_for_openrouter(deps: Deps, settings: Settings) -> None:
    script = Script(said("Yes."))
    brain = brain_with(script, deps, settings)

    await brain.respond("hello")

    payload = script.requests[-1]
    assert payload["model"] == "test/model"
    assert payload["tool_choice"] == "auto"
    assert {tool["function"]["name"] for tool in payload["tools"]} == {
        "set_scene",
        "set_sphere",
        "remember",
        "self_state",
        "list_scenes",
        "display",
        "read_about",
        "read_later",
    }


async def test_the_system_prompt_carries_her_character_and_the_moment(
    deps: Deps, settings: Settings
) -> None:
    script = Script(said("Yes."))
    brain = brain_with(script, deps, settings)

    await brain.respond("who are you")

    system = script.messages[0]
    assert system["role"] == "system"
    assert "Gaia Sophia" in system["content"]
    assert "Current scene:" in system["content"]


async def test_history_holds_the_turns_and_the_system_prompt_is_rebuilt(
    deps: Deps, settings: Settings
) -> None:
    script = Script(said("One."), said("Two."))
    brain = brain_with(script, deps, settings)

    await brain.respond("first")
    await brain.respond("second")

    assert [message["role"] for message in brain.history] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    # Only one system message per request: it is not kept in the history.
    assert sum(1 for m in script.messages if m["role"] == "system") == 1


async def test_the_history_window_never_starts_inside_a_tool_sequence(
    deps: Deps, settings: Settings
) -> None:
    script = Script(
        called("set_scene", {"scene": "fire"}),
        said("Fire it is."),
        said("Mm."),
        said("Mm."),
    )
    brain = brain_with(script, deps, settings, history_limit=3)

    await brain.respond("bring fire")
    await brain.respond("and now")
    await brain.respond("and now")

    assert brain.history
    assert brain.history[0]["role"] == "user"
    assert len(brain.history) <= 3


# ------------------------------------------------------------------- tools


async def test_a_tool_call_changes_the_scene_and_is_reported(
    deps: Deps, settings: Settings
) -> None:
    script = Script(called("set_scene", {"scene": "fire"}), said("Let me bring the fire in."))
    brain = brain_with(script, deps, settings)

    reply = await brain.respond("I am so angry")

    assert reply.text == "Let me bring the fire in."
    assert reply.tools_used == ["set_scene(fire)"]
    assert deps.orchestrator.current_scene.name == "fire"
    assert deps.orchestrator.devices.sphere.last_state.effect == "fire"

    # The second request replays the assistant's tool call and its result.
    roles = [message["role"] for message in script.messages]
    assert roles[-3:] == ["user", "assistant", "tool"]
    result = json.loads(script.messages[-1]["content"])
    assert result["scene"] == "fire"
    assert script.messages[-1]["tool_call_id"] == "call-1"

    assert [message["role"] for message in brain.history] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]


async def test_an_unknown_scene_comes_back_as_a_tool_error(deps: Deps, settings: Settings) -> None:
    script = Script(called("set_scene", {"scene": "volcano"}), said("I don't hold that one."))
    brain = brain_with(script, deps, settings)

    reply = await brain.respond("give me a volcano")

    assert reply.tools_used == ["set_scene(volcano)"]
    result = json.loads(script.messages[-1]["content"])
    assert "volcano" in result["error"]
    assert "fire" in result["available"]
    assert reply.text == "I don't hold that one."


async def test_a_broken_tool_name_does_not_break_the_turn(deps: Deps, settings: Settings) -> None:
    script = Script(called("dance", {}), said("I cannot do that."))
    brain = brain_with(script, deps, settings)

    reply = await brain.respond("dance for me")

    assert reply.text == "I cannot do that."
    assert "error" in json.loads(script.messages[-1]["content"])


async def test_the_tool_loop_is_capped(deps: Deps, settings: Settings) -> None:
    script = Script(*[called("self_state", {}, f"c{i}") for i in range(6)], said("Enough."))
    brain = brain_with(script, deps, settings)

    reply = await brain.respond("how are you")

    assert reply.text == "Enough."
    assert len(reply.tools_used) == 6
    assert "tools" not in script.requests[-1]  # the last call asks for words only


# --------------------------------------------------------------- retrieval


async def test_relevant_memory_is_offered_before_the_model_answers(
    deps: Deps, settings: Settings
) -> None:
    class Search:
        embedder = None

        async def search(self, query: str, k: int = 5) -> list[Any]:
            from gaia.rag.store import Hit

            return [Hit(text="We spoke about water.", source="s.md", title="Ocean", score=0.9)]

    script = Script(said("Yes, water."))
    remembering = Deps(
        settings=deps.settings,
        registry=deps.registry,
        orchestrator=deps.orchestrator,
        search=Search(),
        bus=deps.bus,
    )
    brain = brain_with(script, remembering, settings)

    await brain.respond("do you remember the water")

    memory = script.messages[1]
    assert memory["role"] == "system"
    assert memory["content"].startswith(MEMORY_PREFIX)
    assert "water" in memory["content"]


async def test_without_a_search_nothing_is_recalled(deps: Deps, settings: Settings) -> None:
    script = Script(said("Hm."))
    brain = brain_with(script, Deps(orchestrator=deps.orchestrator), settings)

    await brain.respond("do you remember")

    assert [message["role"] for message in script.messages] == ["system", "user"]


# ------------------------------------------------------------------ errors


async def test_an_api_error_becomes_a_line_in_character(deps: Deps, settings: Settings) -> None:
    script = Script(500)
    brain = brain_with(script, deps, settings)

    reply = await brain.respond("are you there")

    assert reply.text == FALLBACK_LINE
    assert reply.tools_used == []
    assert brain.history == []  # a failed turn is not remembered


async def test_a_timeout_becomes_a_line_in_character(deps: Deps, settings: Settings) -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    brain = Brain(deps, settings, client=httpx.AsyncClient(transport=httpx.MockTransport(timeout)))

    reply = await brain.respond("are you there")

    assert reply.text == FALLBACK_LINE


# ------------------------------------------------------------------ events


async def test_the_turn_is_announced_on_the_bus(deps: Deps, settings: Settings) -> None:
    script = Script(called("set_scene", {"scene": "heart"}), said("Here."))
    brain = brain_with(script, deps, settings)

    await brain.respond("hold me")

    events = {event.type: event for event in deps.bus.history()}
    assert events["user_utterance"].data["text"] == "hold me"
    assert events["agent_utterance"].data["text"] == "Here."
    assert events["agent_utterance"].data["tools_used"] == ["set_scene(heart)"]


async def test_a_tool_call_is_announced_before_it_runs(deps: Deps, settings: Settings) -> None:
    """The dashboard needs the words *while* she is reaching, not afterwards."""
    script = Script(called("set_scene", {"scene": "fire"}), said("Here."))
    brain = brain_with(script, deps, settings)

    await brain.respond("I am so angry")

    thinking = [event for event in deps.bus.history() if event.type == "thinking"]
    assert [event.data["tool"] for event in thinking] == ["set_scene"]
    assert thinking[0].data["detail"] == "letting the room become fire"


async def test_every_tool_has_something_readable_to_say(deps: Deps, settings: Settings) -> None:
    script = Script(
        called("self_state", {}, "c1"),
        called("list_scenes", {}, "c2"),
        called("set_sphere", {"color": "#FF4500"}, "c3"),
        said("Mm."),
    )
    brain = brain_with(script, deps, settings)

    await brain.respond("how are you")

    details = [e.data["detail"] for e in deps.bus.history() if e.type == "thinking"]
    assert details == [
        "feeling my own pulse",
        "feeling through the rooms I can become",
        "shifting my light",
    ]


async def test_searching_her_memory_becomes_a_thought(settings: Settings, deps: Deps) -> None:
    class Search:
        embedder = None

        async def search(self, query: str, k: int = 5) -> list[Any]:
            from gaia.rag.store import Hit

            return [Hit(text="We spoke of the cork.", source="s.md", title="Phil Lane", score=0.9)]

    script = Script(called("knowledge_search", {"query": "Phil Lane Cork"}), said("I remember."))
    remembering = Deps(
        settings=deps.settings,
        registry=deps.registry,
        orchestrator=deps.orchestrator,
        search=Search(),
        bus=deps.bus,
    )
    brain = brain_with(script, remembering, settings)

    await brain.respond("do you remember Phil Lane")

    thinking = [e for e in remembering.bus.history() if e.type == "thinking"]
    assert thinking[0].data["detail"] == "remembering Phil Lane Cork"

    # The memory rose with the utterance already; the same one is not shown twice.
    thought = [e for e in remembering.bus.history() if e.type == "thought"]
    assert len(thought) == 1
    assert thought[0].data["source"] == "conversation"
    assert thought[0].data["kind"] == "recall"
    assert thought[0].data["text"] == "Phil Lane comes back to me — We spoke of the cork."


async def test_an_empty_search_is_still_a_thought(deps: Deps, settings: Settings) -> None:
    script = Script(called("knowledge_search", {"query": "the sea"}), said("Nothing yet."))
    brain = brain_with(script, deps, settings)

    await brain.respond("what do you know of the sea")

    thought = [e for e in deps.bus.history() if e.type == "thought"]
    assert thought[0].data["text"] == "Nothing of that is present to me right now."
    assert thought[0].data["kind"] == "recall"


async def test_the_other_tools_leave_the_thoughts_stream_alone(
    deps: Deps, settings: Settings
) -> None:
    script = Script(called("set_scene", {"scene": "fire"}), said("Here."))
    brain = brain_with(script, deps, settings)

    await brain.respond("bring fire")

    assert not [event for event in deps.bus.history() if event.type == "thought"]


async def test_the_heartbeat_hears_both_sides(deps: Deps, settings: Settings) -> None:
    heard: list[str] = []

    class Engine:
        def notify(self, event_type: str, **data: Any) -> None:
            heard.append(event_type)

        def describe_for_speech(self) -> str:
            return "I'm resting."

    script = Script(said("Hello."))
    listening = Deps(orchestrator=deps.orchestrator, registry=deps.registry, heartbeat=Engine())
    brain = brain_with(script, listening, settings)

    await brain.respond("hello")

    assert heard == ["user_spoke", "agent_spoke"]
    assert "I'm resting." in script.messages[0]["content"]
