"""Gaia reading the wider world: ``read_about`` now, ``read_later`` in the background."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from gaia.config import Settings
from gaia.conversation.brain import (
    BUDGET_NOTE,
    LATER_NOTES,
    NOTHING_READ_NOTE,
    READ_NOTE,
    WEB_UNAVAILABLE_NOTE,
    Brain,
)
from gaia.conversation.memory import READING_BRIDGES
from gaia.conversation.research import RESEARCH_PREFIX, STILL_READING
from gaia.conversation.websearch import FakeWebSearch
from gaia.runtime import Runtime, build_runtime
from gaia.services import Deps


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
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


# ------------------------------------------------------------------ helpers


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
    """Answers requests from a list of responses and records what it was sent.

    Each response is SSE ``bytes``, a JSON ``dict`` or an ``int`` status.
    """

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
        if isinstance(response, bytes):
            return httpx.Response(
                200, content=response, headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json=response)

    @property
    def messages(self) -> list[dict[str, Any]]:
        """The messages of the last request."""
        return self.requests[-1]["messages"]


def brain_with(script: Script, deps: Deps, settings: Settings, **kwargs: Any) -> Brain:
    return Brain(deps, settings, client=script.client(), **kwargs)


def text(delta: str) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": {"content": delta}}]}


def tool(
    index: int, arguments: str = "", call_id: str | None = None, name: str | None = None
) -> dict[str, Any]:
    fragment: dict[str, Any] = {"index": index, "function": {"arguments": arguments}}
    if call_id is not None:
        fragment["id"] = call_id
        fragment["type"] = "function"
    if name is not None:
        fragment["function"]["name"] = name
    return {"choices": [{"index": 0, "delta": {"tool_calls": [fragment]}}]}


def finish(reason: str) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


def sse(*chunks: dict[str, Any]) -> bytes:
    body = b"".join(f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks)
    return body + b"data: [DONE]\n\n"


def tool_names(payload: dict[str, Any]) -> set[str]:
    return {entry["function"]["name"] for entry in payload["tools"]}


def tool_results(request: dict[str, Any]) -> list[dict[str, Any]]:
    return [json.loads(m["content"]) for m in request["messages"] if m["role"] == "tool"]


def events(deps: Deps, kind: str) -> list[Any]:
    return [event for event in deps.bus.history(500) if event.type == kind]


def research_messages(request: dict[str, Any]) -> list[str]:
    return [
        m["content"]
        for m in request["messages"]
        if m["role"] == "system" and m["content"].startswith(RESEARCH_PREFIX)
    ]


async def settle(brain: Brain) -> None:
    """Wait until the background reading has landed and been cleared away."""
    for _ in range(50):
        if brain.desk.readings and not brain.desk.pending():
            return
        await asyncio.sleep(0)
    raise AssertionError("the background reading never finished")


# -------------------------------------------------------------------- tools


async def test_the_reading_tools_are_offered_when_the_web_can_be_read(
    deps: Deps, settings: Settings
) -> None:
    script = Script(said("Yes."))
    brain = brain_with(script, deps, settings, web_search=FakeWebSearch())

    await brain.respond("hello")

    assert {"read_about", "read_later"} <= tool_names(script.requests[-1])


async def test_without_web_search_the_reading_tools_are_not_offered(
    deps: Deps, settings: Settings
) -> None:
    script = Script(said("Yes."))
    off = settings.model_copy(update={"web_search_enabled": False})
    brain = brain_with(script, deps, off)

    await brain.respond("hello")

    names = tool_names(script.requests[-1])
    assert "read_about" not in names
    assert "read_later" not in names
    assert "remember" in names


async def test_without_research_only_read_about_is_offered(deps: Deps, settings: Settings) -> None:
    script = Script(said("Yes."))
    off = settings.model_copy(update={"web_research_enabled": False})
    brain = brain_with(script, deps, off, web_search=FakeWebSearch())

    await brain.respond("hello")

    names = tool_names(script.requests[-1])
    assert "read_about" in names
    assert "read_later" not in names


# --------------------------------------------------------------- read_about


async def test_read_about_hands_her_reading_and_keeps_the_addresses_out(
    deps: Deps, settings: Settings
) -> None:
    script = Script(
        called("read_about", {"about": "Burning Man"}),
        said("I have read that it began on a beach."),
    )
    brain = brain_with(script, deps, settings, web_search=FakeWebSearch())

    reply = await brain.respond("how did Burning Man begin?")

    assert reply.text == "I have read that it began on a beach."
    assert reply.tools_used == ["web_search(Burning Man)"]
    assert reply.sources == ["https://example.org/page"]

    last_tool = [m for m in script.requests[1]["messages"] if m["role"] == "tool"][-1]
    assert "http" not in last_tool["content"]
    result = json.loads(last_tool["content"])
    assert list(result)[0] == "note"  # first, so trimming never cuts the instruction
    assert result["read"]
    assert result["sources"] == ["Example (example.org)"]
    assert result["note"] == READ_NOTE

    thinking = events(deps, "thinking")
    assert any(
        e.data.get("tool") == "web_search" and e.data.get("detail") == "reading about Burning Man"
        for e in thinking
    )
    thoughts = [e for e in events(deps, "thought") if e.data.get("kind") == "reading"]
    assert len(thoughts) == 1
    thought = thoughts[0].data
    assert thought["source"] == "web"
    assert thought["later"] is False
    assert thought["sources"] == ["https://example.org/page"]
    assert thought["text"].startswith("I have read about Burning Man — ")


async def test_a_failed_reading_becomes_a_gentle_note(deps: Deps, settings: Settings) -> None:
    script = Script(
        called("read_about", {"about": "Burning Man"}),
        said("I couldn't read into that just now."),
    )
    brain = brain_with(script, deps, settings, web_search=FakeWebSearch(fail=True))

    reply = await brain.respond("how did Burning Man begin?")

    assert reply.text == "I couldn't read into that just now."
    assert reply.sources == []
    assert tool_results(script.requests[1])[-1]["note"] == NOTHING_READ_NOTE
    thoughts = [e for e in events(deps, "thought") if e.data.get("kind") == "reading"]
    assert thoughts[-1].data["text"] == "Nothing came back when I read about Burning Man."
    assert thoughts[-1].data["sources"] == []


async def test_the_same_question_is_read_only_once(deps: Deps, settings: Settings) -> None:
    fake = FakeWebSearch()
    script = Script(
        called("read_about", {"about": "Burning Man"}),
        said("One."),
        called("read_about", {"about": "Burning Man"}, call_id="call-2"),
        said("Two."),
    )
    brain = brain_with(script, deps, settings, web_search=fake)

    await brain.respond("first")
    reply = await brain.respond("second")

    assert fake.calls == ["Burning Man"]
    assert tool_results(script.requests[-1])[-1]["note"] == READ_NOTE
    assert reply.sources == ["https://example.org/page"]


async def test_the_evening_has_a_reading_budget(deps: Deps, settings: Settings) -> None:
    fake = FakeWebSearch()
    script = Script(
        called("read_about", {"about": "Burning Man"}),
        said("One."),
        called("read_about", {"about": "Boom Festival"}, call_id="call-2"),
        said("Two."),
    )
    small = settings.model_copy(update={"web_search_max_per_session": 1})
    brain = brain_with(script, deps, small, web_search=fake)

    await brain.respond("first")
    await brain.respond("second")

    assert len(fake.calls) == 1
    assert tool_results(script.requests[-1])[-1]["note"] == BUDGET_NOTE


async def test_read_about_without_a_web_is_a_soft_note(deps: Deps, settings: Settings) -> None:
    script = Script(
        called("read_about", {"about": "Burning Man"}),
        said("I can only speak from what I carry."),
    )
    off = settings.model_copy(update={"web_search_enabled": False})
    brain = brain_with(script, deps, off)

    reply = await brain.respond("how did Burning Man begin?")

    assert reply.text == "I can only speak from what I carry."
    assert tool_results(script.requests[1])[-1] == {"read": "", "note": WEB_UNAVAILABLE_NOTE}


# --------------------------------------------------------------- read_later


async def test_read_later_reaches_her_from_the_next_turn_on(deps: Deps, settings: Settings) -> None:
    gate = asyncio.Event()
    script = Script(
        called("read_later", {"about": "Burning Man"}),
        said("It began small, I think."),
        said("Still with you."),
        said("I have since read about it."),
        said("Yes."),
    )
    brain = brain_with(script, deps, settings, web_search=FakeWebSearch(gate=gate))

    # Turn 1: the reading starts, the answer does not wait for it.
    reply = await asyncio.wait_for(brain.respond("how did Burning Man begin?"), timeout=5)
    assert reply.text == "It began small, I think."
    assert reply.tools_used == ["web_research(Burning Man)"]
    assert tool_results(script.requests[1])[-1] == {"note": LATER_NOTES["started"]}
    assert brain.desk.pending() == ["Burning Man"]

    # Turn 2: still reading.
    await brain.respond("and then?")
    research = research_messages(script.requests[-1])
    assert len(research) == 1
    assert STILL_READING.format(queries="Burning Man") in research[0]
    assert "[new] about" not in research[0]

    gate.set()
    await settle(brain)

    # Turn 3: what she read is there, marked new, between memory and history.
    await brain.respond("tell me more")
    request = script.requests[-1]
    roles = [m["role"] for m in request["messages"]]
    assert roles[:4] == ["system", "system", "user", "assistant"]
    assert request["messages"][1]["content"].startswith(RESEARCH_PREFIX)
    assert "[new] about Burning Man:" in request["messages"][1]["content"]
    later = [e for e in events(deps, "thought") if e.data.get("later") is True]
    assert len(later) == 1
    assert later[0].data["kind"] == "reading"

    # Turn 4: no longer new.
    await brain.respond("thank you")
    research = research_messages(script.requests[-1])
    assert len(research) == 1
    assert "[new] about" not in research[0]
    assert "about Burning Man:" in research[0]


async def test_reading_later_twice_is_one_reading(deps: Deps, settings: Settings) -> None:
    gate = asyncio.Event()
    script = Script(
        called("read_later", {"about": "Burning Man"}),
        said("One."),
        called("read_later", {"about": "Burning Man"}, call_id="call-2"),
        said("Two."),
    )
    fake = FakeWebSearch(gate=gate)
    brain = brain_with(script, deps, settings, web_search=fake)

    await brain.respond("first")
    await brain.respond("second")

    assert tool_results(script.requests[-1])[-1] == {"note": LATER_NOTES["pending"]}
    assert fake.calls == ["Burning Man"]
    await brain.aclose()


async def test_ending_the_conversation_stops_and_forgets_the_reading(
    deps: Deps, settings: Settings
) -> None:
    gate = asyncio.Event()
    script = Script(
        called("read_later", {"about": "Burning Man"}),
        said("One."),
        said("Hello, stranger."),
    )
    brain = brain_with(script, deps, settings, web_search=FakeWebSearch(gate=gate))

    await brain.respond("first")
    assert brain.desk.pending() == ["Burning Man"]

    await brain.end_conversation()

    assert brain.desk.pending() == []
    assert brain.history == []
    await brain.respond("hello")
    assert research_messages(script.requests[-1]) == []
    assert [m["role"] for m in script.messages] == ["system", "user"]


async def test_closing_the_brain_cancels_the_reading(deps: Deps, settings: Settings) -> None:
    gate = asyncio.Event()
    script = Script(called("read_later", {"about": "Burning Man"}), said("One."))
    brain = brain_with(script, deps, settings, web_search=FakeWebSearch(gate=gate))

    await brain.respond("first")
    assert brain.desk.pending() == ["Burning Man"]

    await brain.aclose()

    assert brain.desk.pending() == []


# ---------------------------------------------------------------- streaming


async def test_a_spoken_reading_turn_bridges_and_then_answers(
    deps: Deps, settings: Settings
) -> None:
    script = Script(
        sse(
            tool(0, call_id="call-1", name="read_about"),
            tool(0, '{"about": "Burning Man"}'),
            finish("tool_calls"),
        ),
        sse(text("I have read that it began on a beach."), finish("stop")),
    )
    brain = brain_with(script, deps, settings, web_search=FakeWebSearch())
    seen: list[str] = []

    reply = await brain.respond("how did Burning Man begin?", on_sentence=seen.append)

    assert seen[0] in READING_BRIDGES
    assert seen[-1] == "I have read that it began on a beach."
    assert reply.tools_used == ["web_search(Burning Man)"]
    assert reply.sources == ["https://example.org/page"]
    assert reply.streamed is True


async def test_a_spoken_read_later_turn_answers_without_a_bridge(
    deps: Deps, settings: Settings
) -> None:
    script = Script(
        sse(
            tool(0, call_id="call-1", name="read_later"),
            tool(0, '{"about": "Burning Man"}'),
            finish("tool_calls"),
        ),
        sse(text("I will read about it while we talk."), finish("stop")),
    )
    brain = brain_with(script, deps, settings, web_search=FakeWebSearch())
    seen: list[str] = []

    await brain.respond("tell me about Burning Man", on_sentence=seen.append)

    assert not any(line in READING_BRIDGES for line in seen)
    assert seen == ["I will read about it while we talk."]
    await brain.desk.cancel()
