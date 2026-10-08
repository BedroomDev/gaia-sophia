"""Gaia as living memory: recall in her own voice, bridges, round limit, room tools."""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
from collections import deque
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from gaia.config import Settings
from gaia.conversation.brain import (
    CURRENT_PREFIX,
    FALLBACK_LINE,
    MEMORY_PREFIX,
    SPOKEN_STYLE,
    THINKING_PHRASES,
    TOOLS,
    Brain,
    _trim_json,
)
from gaia.conversation.memory import (
    GESTURE_BRIDGES,
    MEMORY_BRIDGES,
    NOTHING_PRESENT,
    READING_BRIDGES,
    best_passage,
    memory_block,
    memory_label,
    memory_thought,
    pick_bridge,
)
from gaia.conversation.session import TalkSession
from gaia.rag.store import Hit
from gaia.runtime import Runtime, build_runtime
from gaia.services import Deps

FORBIDDEN = re.compile(
    r"search|archive|records?\b|what i hold|let me see|let me check|\bcheck|according to",
    re.IGNORECASE,
)


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "sphere_driver": "null",
        "projection_driver": "null",
        "heartbeat_enabled": False,
        "embedder": "hash",
        "chroma_dir": tmp_path / "chroma",
        "knowledge_dir": tmp_path / "knowledge",
        "data_dir": tmp_path / "data",
        "scenes_dir": "scenes",
        "openrouter_api_key": "test-key",
        "llm_model": "test/model",
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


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


# ------------------------------------------------------------- SSE helpers


def text(delta: str) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": {"content": delta}}]}


def tool(name: str, arguments: dict[str, Any], call_id: str = "call-1") -> dict[str, Any]:
    fragment = {
        "index": 0,
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }
    return {"choices": [{"index": 0, "delta": {"tool_calls": [fragment]}}]}


def finish(reason: str) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


def sse(*chunks: dict[str, Any]) -> bytes:
    body = b"".join(f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks)
    return body + b"data: [DONE]\n\n"


def said(content: str | None, calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {"choices": [{"message": message}]}


class Script:
    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200)
        self.requests.append(json.loads(request.content))
        response = self.responses.pop(0) if self.responses else sse(text("Mm."), finish("stop"))
        if callable(response):
            return response(request)
        if isinstance(response, int):
            return httpx.Response(response, json={"error": "no"})
        if isinstance(response, bytes):
            return httpx.Response(
                200, content=response, headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json=response)


def events(deps: Deps, kind: str) -> list[Any]:
    return [event for event in deps.bus.history() if event.type == kind]


class FakeSearch:
    """A search that remembers how it was asked."""

    embedder = None

    def __init__(self, hits: list[Hit] | None = None) -> None:
        self.hits = hits or []
        self.calls: list[dict[str, Any]] = []

    async def search(
        self,
        query: str,
        k: int = 5,
        where: Any = None,
        translation_budget_s: float | None = None,
        *,
        filters: Any = None,
        include_conversations: bool = False,
    ) -> list[Hit]:
        self.calls.append(
            {"query": query, "k": k, "budget": translation_budget_s, "filters": filters}
        )
        return list(self.hits)


def with_search(deps: Deps, search: Any) -> Deps:
    return Deps(
        settings=deps.settings,
        registry=deps.registry,
        orchestrator=deps.orchestrator,
        search=search,
        bus=deps.bus,
    )


CORK = Hit(
    text=(
        "The circle opened with a song. Anna spoke about the river at Cork and the "
        "fire that night. Then everyone was quiet for a long time."
    ),
    source="sessions/up-games/night.md",
    title="UP Games night",
    score=0.8,
    meta={
        "date": "2025-07-10",
        "location": "Cork",
        "event": "UP Games",
        "speakers": "Anna, Ben",
    },
)


# ------------------------------------------------------------------ persona


def test_nothing_she_is_given_speaks_of_searching() -> None:
    descriptions = [tool_def["function"]["description"] for tool_def in TOOLS] + [
        prop.get("description", "")
        for tool_def in TOOLS
        for prop in tool_def["function"]["parameters"].get("properties", {}).values()
    ]
    texts = [
        MEMORY_PREFIX,
        SPOKEN_STYLE,
        CURRENT_PREFIX,
        NOTHING_PRESENT,
        *descriptions,
        *MEMORY_BRIDGES,
        *GESTURE_BRIDGES,
        *READING_BRIDGES,
        *THINKING_PHRASES.values(),
    ]
    for line in texts:
        assert not FORBIDDEN.search(line), line


def test_the_prompt_forbids_the_search_frame_but_does_not_use_it() -> None:
    prompt = (Path(__file__).resolve().parents[1] / "agent" / "prompt.md").read_text()
    assert "You were there." in prompt
    assert "`remember` reaches deeper" in prompt
    assert "knowledge_search" not in prompt
    assert "dome" not in prompt
    assert "You always speak English" in prompt
    # The only mention of the forbidden words is the prohibition itself.
    allowed = prompt.replace(
        "Never speak of searching, checking, looking something up, an archive, records, "
        'data, a knowledge base or "what I hold"; never say "let me see", "let me check" '
        'or "according to".',
        "",
    )
    assert not FORBIDDEN.search(allowed)


def test_the_model_knows_the_memory_tool_as_remember() -> None:
    names = {tool_def["function"]["name"] for tool_def in TOOLS}
    assert "remember" in names
    assert "knowledge_search" not in names
    remember = next(t for t in TOOLS if t["function"]["name"] == "remember")["function"]
    assert remember["parameters"]["required"] == ["about"]
    assert set(remember["parameters"]["properties"]) == {"about", "who", "gathering", "k"}


# ------------------------------------------------------------------ memory.py


def test_best_passage_finds_the_sentences_with_the_query_terms() -> None:
    body = " ".join(f"Sentence number {i} is about nothing much." for i in range(20))
    body += " Phil Lane spoke of Cork and the river. The end came slowly."
    passage = best_passage(body, "Phil Lane in Cork", 80)
    assert "Phil Lane spoke of Cork" in passage
    assert len(passage) <= 80


def test_best_passage_falls_back_to_the_beginning() -> None:
    body = "First words here. " + "More filler text follows. " * 20
    assert best_passage(body, "zebra", 40).startswith("First words here.")


def test_best_passage_strips_timestamps_and_markdown() -> None:
    assert best_passage("[00:01:02] **Anna:** Hello there.", "anna", 200) == "Anna: Hello there."


def test_memory_block_labels_each_memory_with_when_where_and_who() -> None:
    block = memory_block([CORK.model_dump()], "the fire at Cork", 2000)
    assert block.startswith("[July 10, 2025 · Cork · UP Games · Anna, Ben] ")
    assert "fire that night" in block


def test_memory_block_leaves_missing_parts_out_and_falls_back_to_the_title() -> None:
    bare = {"text": "We sang.", "title": "Ocean night", "source": "s.md"}
    partial = {"text": "We danced.", "title": "T", "date": "2024-01-02", "event": ""}
    block = memory_block([bare, partial], "sang", 2000)
    assert block.splitlines() == ["[Ocean night] We sang.", "[January 2, 2024] We danced."]


def test_memory_block_is_empty_without_results_and_stays_in_budget() -> None:
    assert memory_block([], "anything", 2000) == ""
    many = [{"text": "word " * 200, "title": f"T{i}"} for i in range(4)]
    assert len(memory_block(many, "word", 500)) <= 500


def test_memory_thought_speaks_as_remembering() -> None:
    assert memory_thought([]) == NOTHING_PRESENT
    thought = memory_thought([CORK.model_dump()])
    assert thought.startswith("July 10, 2025 · Cork · UP Games · Anna, Ben comes back to me — ")
    assert len(thought.split(" — ", 1)[1]) <= 160
    assert memory_label({"title": "Phil Lane"}) == "Phil Lane"


def test_pick_bridge_never_repeats_within_the_last_four() -> None:
    recent: deque[str] = deque(maxlen=8)
    rng = random.Random(7)
    picked = [pick_bridge("remember", recent, rng) for _ in range(40)]
    for i, line in enumerate(picked):
        assert line in MEMORY_BRIDGES
        assert line not in picked[max(0, i - 4) : i]


def test_pick_bridge_reads_from_the_reading_pool() -> None:
    recent: deque[str] = deque(maxlen=8)
    for name in ("read_about", "read_later"):
        assert pick_bridge(name, recent) in READING_BRIDGES


def test_pick_bridge_uses_gesture_lines_for_the_room_tools() -> None:
    recent: deque[str] = deque(maxlen=8)
    for name in ("set_scene", "set_sphere", "display"):
        assert pick_bridge(name, recent) in GESTURE_BRIDGES
    # Four gesture lines only: when all are recent, the oldest comes back.
    picked = [pick_bridge("set_scene", recent) for _ in range(8)]
    for i, line in enumerate(picked):
        assert line not in picked[max(0, i - 3) : i]


# ------------------------------------------------------------------ recall


async def test_recall_rises_as_her_own_memory(deps: Deps, settings: Settings) -> None:
    search = FakeSearch([CORK])
    script = Script(said("I remember that night."))
    brain = Brain(with_search(deps, search), settings, client=script.client())

    await brain.respond("do you remember the fire at Cork")

    memory = script.requests[-1]["messages"][1]
    assert memory["role"] == "system"
    assert memory["content"].startswith(MEMORY_PREFIX + "\n[July 10, 2025 · Cork")
    assert search.calls[0]["k"] == settings.recall_k
    thoughts = events(deps, "thought")
    assert len(thoughts) == 1
    assert thoughts[0].data["kind"] == "recall"
    assert thoughts[0].data["source"] == "conversation"
    assert "comes back to me" in thoughts[0].data["text"]


async def test_an_empty_recall_gives_no_memory_and_no_thought(
    deps: Deps, settings: Settings
) -> None:
    script = Script(said("That isn't present to me right now."))
    brain = Brain(with_search(deps, FakeSearch([])), settings, client=script.client())

    await brain.respond("do you remember the moon")

    assert [m["role"] for m in script.requests[-1]["messages"]] == ["system", "user"]
    assert not events(deps, "thought")


async def test_remember_reaches_deeper_with_filters_and_a_budget(
    deps: Deps, settings: Settings
) -> None:
    search = FakeSearch([CORK])
    script = Script(
        said(
            None,
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "remember",
                        "arguments": json.dumps(
                            {"about": "the river", "who": "Anna", "gathering": "UP"}
                        ),
                    },
                }
            ],
        ),
        said("Anna spoke of the river."),
    )
    brain = Brain(with_search(deps, search), settings, client=script.client())

    reply = await brain.respond("what did Anna say")

    assert reply.tools_used == ["knowledge_search(the river)"]
    deeper = search.calls[1]
    assert deeper["query"] == "the river"
    assert deeper["budget"] == settings.remember_translation_budget_s
    assert deeper["filters"].speaker == "Anna"
    assert deeper["filters"].event == "UP"
    thinking = events(deps, "thinking")
    assert [(e.data["tool"], e.data["detail"]) for e in thinking] == [
        ("knowledge_search", "remembering the river")
    ]
    # Same top memory as the recall: no second thought.
    assert len(events(deps, "thought")) == 1
    utterance = events(deps, "agent_utterance")[-1]
    assert utterance.data["tools_used"] == ["knowledge_search(the river)"]


async def test_a_new_memory_from_remember_becomes_a_second_thought(
    deps: Deps, settings: Settings
) -> None:
    class Changing(FakeSearch):
        async def search(self, query: str, k: int = 5, **kwargs: Any) -> list[Hit]:
            self.calls.append({"query": query})
            if len(self.calls) == 1:
                return [CORK]
            return [Hit(text="The ocean was calm.", source="b.md", title="Ocean")]

    script = Script(
        said(
            None,
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "remember",
                        "arguments": json.dumps({"about": "the ocean"}),
                    },
                }
            ],
        ),
        said("The ocean was calm."),
    )
    brain = Brain(with_search(deps, Changing()), settings, client=script.client())

    await brain.respond("and the ocean")

    texts = [e.data["text"] for e in events(deps, "thought")]
    assert len(texts) == 2
    assert texts[1] == "Ocean comes back to me — The ocean was calm."


# ------------------------------------------------------------------ bridges


async def test_a_bridge_fills_the_silence_before_a_tool(deps: Deps, settings: Settings) -> None:
    search = FakeSearch([])
    script = Script(
        sse(tool("remember", {"about": "the fire night"}), finish("tool_calls")),
        sse(text("That night the fire spoke for all of us."), finish("stop")),
    )
    brain = Brain(with_search(deps, search), settings, client=script.client())
    session = TalkSession(brain, with_search(deps, search), settings)
    seen: list[str] = []

    reply = await session.turn("tell me about the fire night", on_sentence=seen.append)

    assert seen[0] in MEMORY_BRIDGES
    assert seen[1:] == ["That night the fire spoke for all of us."]
    assert reply.text == f"{seen[0]} That night the fire spoke for all of us."
    # In the history, the feed and the transcript.
    assert brain.history[1]["role"] == "assistant"
    assert brain.history[1]["content"] == seen[0]
    assert brain.history[1]["tool_calls"][0]["function"]["name"] == "remember"
    deltas = events(deps, "agent_utterance_delta")
    assert (deltas[0].data["text"], deltas[0].data["index"]) == (seen[0], 0)
    assert session.turns[-1][1] == reply.text
    assert reply.tools_used == ["knowledge_search(the fire night)"]
    assert events(deps, "thinking")[0].data["tool"] == "knowledge_search"


async def test_no_bridge_when_she_has_already_spoken(deps: Deps, settings: Settings) -> None:
    script = Script(
        sse(
            text("I remember that night"),  # no full stop: flushed at the tool call
            tool("set_scene", {"scene": "fire"}),
            finish("tool_calls"),
        ),
        sse(text("The fire is with us."), finish("stop")),
    )
    brain = Brain(deps, settings, client=script.client())
    seen: list[str] = []

    await brain.respond("the fire", on_sentence=seen.append)

    assert seen == ["I remember that night", "The fire is with us."]


async def test_a_gesture_gets_a_gesture_bridge(deps: Deps, settings: Settings) -> None:
    script = Script(
        sse(tool("set_scene", {"scene": "ocean"}), finish("tool_calls")),
        sse(text("Let it flow."), finish("stop")),
    )
    brain = Brain(deps, settings, client=script.client())
    seen: list[str] = []

    await brain.respond("I feel so sad", on_sentence=seen.append)

    assert seen[0] in GESTURE_BRIDGES
    assert seen[1] == "Let it flow."


async def test_the_bridge_can_be_switched_off(deps: Deps, tmp_path: Path) -> None:
    quiet = make_settings(tmp_path, voice_bridge=False)
    script = Script(
        sse(tool("self_state", {}), finish("tool_calls")),
        sse(text("I am calm."), finish("stop")),
    )
    brain = Brain(deps, quiet, client=script.client())
    seen: list[str] = []

    await brain.respond("how are you", on_sentence=seen.append)

    assert seen == ["I am calm."]


async def test_the_unstreamed_retry_bridges_too(deps: Deps, settings: Settings) -> None:
    call = {"id": "c1", "type": "function", "function": {"name": "self_state", "arguments": "{}"}}
    script = Script(500, said(None, [call]), sse(text("I feel calm."), finish("stop")))
    brain = Brain(deps, settings, client=script.client())
    seen: list[str] = []

    await brain.respond("how are you", on_sentence=seen.append)

    assert "stream" not in script.requests[1]
    assert seen[0] in MEMORY_BRIDGES
    assert seen[1] == "I feel calm."


async def test_a_cancel_after_the_bridge_books_it(deps: Deps, settings: Settings) -> None:
    second_round = asyncio.Event()

    async def stalled() -> AsyncIterator[bytes]:
        second_round.set()
        await asyncio.Event().wait()
        yield b""

    script = Script(
        sse(tool("set_scene", {"scene": "fire"}), finish("tool_calls")),
        lambda request: httpx.Response(
            200, content=stalled(), headers={"content-type": "text/event-stream"}
        ),
    )
    brain = Brain(deps, settings, client=script.client())

    task = asyncio.create_task(brain.respond("fire", on_sentence=lambda s: None))
    await asyncio.wait_for(second_round.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [m["role"] for m in brain.history] == ["user", "assistant", "tool", "assistant"]
    bridge = brain.history[1]["content"]
    assert bridge in GESTURE_BRIDGES
    assert brain.history[1]["tool_calls"][0]["id"] == "call-1"
    assert brain.history[-1] == {"role": "assistant", "content": "…"}
    utterance = events(deps, "agent_utterance")[-1]
    assert utterance.data["interrupted"] is True
    assert utterance.data["text"] == bridge


# ------------------------------------------------------------------ rounds


async def test_spoken_turns_get_two_tool_rounds_then_words(deps: Deps, settings: Settings) -> None:
    script = Script(
        sse(tool("self_state", {}, "c1"), finish("tool_calls")),
        sse(tool("list_scenes", {}, "c2"), finish("tool_calls")),
        sse(text("Here I am, whole."), finish("stop")),
    )
    brain = Brain(deps, settings, client=script.client())
    seen: list[str] = []

    reply = await brain.respond("how are you", on_sentence=seen.append)

    assert settings.voice_max_tool_rounds == 2
    assert len(script.requests) == 3
    assert "tools" in script.requests[0] and "tools" in script.requests[1]
    assert "tools" not in script.requests[2]
    assert len(reply.tools_used) == 2
    assert seen[0] in MEMORY_BRIDGES  # only one bridge per turn
    assert seen[1:] == ["Here I am, whole."]


async def test_the_round_limit_always_ends_in_words(deps: Deps, settings: Settings) -> None:
    script = Script(
        sse(tool("self_state", {}, "c1"), finish("tool_calls")),
        sse(tool("self_state", {}, "c2"), finish("tool_calls")),
        sse(finish("stop")),  # the forced round says nothing at all
    )
    brain = Brain(deps, settings, client=script.client())
    seen: list[str] = []

    reply = await brain.respond("how are you", on_sentence=seen.append)

    assert seen[-1] == FALLBACK_LINE
    assert reply.text.endswith(FALLBACK_LINE)
    assert brain.history[-1] == {"role": "assistant", "content": FALLBACK_LINE}


async def test_the_round_limit_is_a_setting(deps: Deps, tmp_path: Path) -> None:
    one = make_settings(tmp_path, voice_max_tool_rounds=0)
    script = Script(
        sse(tool("self_state", {}, "c1"), finish("tool_calls")),
        sse(text("Enough."), finish("stop")),
    )
    brain = Brain(deps, one, client=script.client())

    await brain.respond("how are you", on_sentence=lambda s: None)

    assert len(script.requests) == 2
    assert "tools" not in script.requests[1]


# ------------------------------------------------------------------ the room


async def test_an_effect_without_colour_takes_the_scene_colours(
    deps: Deps, settings: Settings
) -> None:
    await deps.orchestrator.set_sphere(color="#2E8B57", effect="solid")
    script = Script(
        said(
            None,
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "set_sphere",
                        "arguments": json.dumps({"effect": "fire"}),
                    },
                }
            ],
        ),
        said("Feel the fire."),
    )
    brain = Brain(deps, settings, client=script.client())

    await brain.respond("bring fire")

    fire = deps.registry.get("fire").sphere
    state = deps.orchestrator.devices.sphere.last_state
    assert state.effect == "fire"
    assert state.color == fire.color
    assert state.color2 == fire.color2


async def test_an_effect_with_colour_keeps_its_colour(deps: Deps, settings: Settings) -> None:
    script = Script(
        said(
            None,
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "set_sphere",
                        "arguments": json.dumps({"effect": "fire", "color": "#0000FF"}),
                    },
                }
            ],
        ),
        said("Blue fire."),
    )
    brain = Brain(deps, settings, client=script.client())

    await brain.respond("blue fire")

    assert deps.orchestrator.devices.sphere.last_state.color == "#0000FF"


async def test_display_lets_words_appear(deps: Deps, settings: Settings) -> None:
    script = Script(
        said(
            None,
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "display",
                        "arguments": json.dumps({"text": "Anna", "seconds": 5}),
                    },
                }
            ],
        ),
        said("There is her name."),
    )
    brain = Brain(deps, settings, client=script.client())

    reply = await brain.respond("show me her name")

    shown = events(deps, "display")
    assert len(shown) == 1
    assert shown[0].data["text"] == "Anna"
    assert shown[0].data["seconds"] == 5
    assert reply.tools_used == ["display(Anna)"]
    assert events(deps, "thinking")[0].data["detail"] == "letting words appear"


# ------------------------------------------------------------------ CURRENT.md


async def test_current_md_is_carried_in_the_system_prompt(deps: Deps, tmp_path: Path) -> None:
    capped = make_settings(tmp_path, current_md_chars=30)
    knowledge = Path(capped.knowledge_dir)
    knowledge.mkdir(parents=True, exist_ok=True)
    current = knowledge / "CURRENT.md"
    current.write_text("I was there at every gathering of the summer, " * 3)
    brain = Brain(deps, capped, client=Script().client())

    prompt = await brain._system_prompt()
    assert CURRENT_PREFIX + "I was there at every gathering" in prompt
    assert ("I was there at every gathering of the summer, " * 3).strip() not in prompt

    current.write_text("Now I remember the winter too.")
    stat = current.stat()
    os.utime(current, (stat.st_atime, stat.st_mtime + 10))
    assert CURRENT_PREFIX + "Now I remember the winter too." in await brain._system_prompt()


async def test_without_current_md_nothing_is_added(deps: Deps, tmp_path: Path) -> None:
    off = make_settings(tmp_path, current_md_chars=0)
    knowledge = Path(off.knowledge_dir)
    knowledge.mkdir(parents=True, exist_ok=True)
    (knowledge / "CURRENT.md").write_text("I was there.")

    assert CURRENT_PREFIX not in await Brain(deps, off, client=Script().client())._system_prompt()
    missing = make_settings(tmp_path / "other")
    brain = Brain(deps, missing, client=Script().client())
    assert CURRENT_PREFIX not in await brain._system_prompt()


# ------------------------------------------------------------------ QA round 1


def test_memory_bridges_promise_no_memory() -> None:
    for line in MEMORY_BRIDGES:
        lowered = line.lower()
        for word in ("rising", "stirring", "coming back", "reaches", "remember"):
            assert word not in lowered, line


def _remember_call(about: str) -> dict[str, Any]:
    return said(
        None,
        [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "remember", "arguments": json.dumps({"about": about})},
            }
        ],
    )


async def test_remember_hands_the_model_memories_not_findings(
    deps: Deps, settings: Settings
) -> None:
    script = Script(_remember_call("the fire"), said("I remember the fire."))
    brain = Brain(with_search(deps, FakeSearch([CORK])), settings, client=script.client())

    await brain.respond("the fire at Cork")

    result = script.requests[-1]["messages"][-1]
    assert result["role"] == "tool"
    assert "sessions/" not in result["content"]
    assert ".md" not in result["content"]
    assert "score" not in result["content"]
    assert "spoken" not in result["content"]
    body = json.loads(result["content"])
    assert set(body) == {"memories"}
    assert body["memories"].startswith("[July 10, 2025 · Cork")
    # The feed keeps its old shape.
    assert events(deps, "thinking")[0].data["tool"] == "knowledge_search"


async def test_an_empty_remember_tells_the_model_to_be_honest(
    deps: Deps, settings: Settings
) -> None:
    script = Script(_remember_call("the moon"), said("That isn't present to me right now."))
    brain = Brain(with_search(deps, FakeSearch([])), settings, client=script.client())

    await brain.respond("the moon")

    body = json.loads(script.requests[-1]["messages"][-1]["content"])
    assert body["memories"] == ""
    assert "do not invent" in body["note"]


async def test_recall_sees_the_whole_chunk(deps: Deps, settings: Settings) -> None:
    filler = "We sat in silence and the evening went on slowly. " * 25
    assert len(filler) > 800
    long_hit = Hit(
        text=filler + "Then Marguerite spoke of the lighthouse at Kinsale.",
        source="sessions/x/long.md",
        title="Long night",
    )
    script = Script(said("Yes."))
    brain = Brain(with_search(deps, FakeSearch([long_hit])), settings, client=script.client())

    await brain.respond("Marguerite lighthouse Kinsale")

    memory = script.requests[-1]["messages"][1]["content"]
    assert "Marguerite spoke of the lighthouse at Kinsale" in memory
    assert len(memory) <= len(MEMORY_PREFIX) + 1 + settings.recall_max_chars


def _bridge_then(second: Any) -> Script:
    return Script(
        sse(tool("remember", {"about": "fire"}), finish("tool_calls")),
        second,
        said("The fire night was wild and warm."),
    )


def _assert_valid_history(brain: Brain) -> None:
    roles = [m["role"] for m in brain.history]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert brain.history[1]["tool_calls"][0]["id"] == "call-1"
    assert brain.history[2]["tool_call_id"] == "call-1"


async def test_an_error_after_a_bridge_is_still_retried(deps: Deps, settings: Settings) -> None:
    script = _bridge_then(500)
    brain = Brain(with_search(deps, FakeSearch([])), settings, client=script.client())
    seen: list[str] = []

    reply = await brain.respond("tell me about the fire night", on_sentence=seen.append)

    assert seen[0] in MEMORY_BRIDGES
    assert seen[1:] == ["The fire night was wild and warm."]
    assert "stream" not in script.requests[2]
    _assert_valid_history(brain)
    assert brain.history[-1]["content"] == "The fire night was wild and warm."
    assert len(events(deps, "agent_utterance")) == 1
    assert reply.text == " ".join(seen)


async def test_a_timeout_after_a_bridge_ends_in_the_fallback(
    deps: Deps, settings: Settings
) -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    script = _bridge_then(slow)
    brain = Brain(with_search(deps, FakeSearch([])), settings, client=script.client())
    seen: list[str] = []

    reply = await brain.respond("tell me about the fire night", on_sentence=seen.append)

    assert seen[0] in MEMORY_BRIDGES
    assert seen[1:] == [FALLBACK_LINE]
    assert len(script.requests) == 2  # a timeout is not retried
    _assert_valid_history(brain)
    assert brain.history[-1] == {"role": "assistant", "content": FALLBACK_LINE}
    utterances = events(deps, "agent_utterance")
    assert len(utterances) == 1
    assert utterances[0].data["text"] == reply.text == " ".join(seen)


def test_recall_result_is_always_valid_json_with_whole_passages(
    deps: Deps, settings: Settings
) -> None:
    brain = Brain(with_search(deps, FakeSearch()), settings)
    long = ('She said "the fire\nkept us warm" and we all "sang". ' * 30).strip()
    found = [{"text": long, "title": f"Night {i}", "source": f"s{i}.md"} for i in range(4)]

    memories = brain._as_memories({"results": found}, "the fire")
    parsed = json.loads(_trim_json(memories))

    assert parsed["memories"] == memories["memories"]
    block = memory_block(found, "the fire", len(parsed["memories"]))
    assert parsed["memories"]
    for line in parsed["memories"].splitlines():
        assert line in block.splitlines()
