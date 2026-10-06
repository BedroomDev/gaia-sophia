"""Gaia's mind, streamed: sentences handed on while OpenRouter is still writing."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from gaia.config import Settings
from gaia.conversation.brain import FALLBACK_LINE, SPOKEN_STYLE, Brain
from gaia.conversation.session import GAIA, VISITOR, TalkSession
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


# ------------------------------------------------------------- SSE helpers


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


def line(chunk: dict[str, Any] | str) -> bytes:
    if isinstance(chunk, str):
        return f"{chunk}\n\n".encode()
    return f"data: {json.dumps(chunk)}\n\n".encode()


def sse(*chunks: dict[str, Any] | str, done: bool = True) -> bytes:
    """A whole SSE body; strings are passed through as raw lines (comments)."""
    body = b"".join(line(chunk) for chunk in chunks)
    return body + (b"data: [DONE]\n\n" if done else b"")


def said(content: str) -> dict[str, Any]:
    """A non-streamed answer."""
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


class Script:
    """Answers requests in order and records what it was sent.

    Each response is SSE ``bytes``, a JSON ``dict`` (non-streamed), an ``int``
    status, or a callable producing an :class:`httpx.Response`.
    """

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        response = self.responses.pop(0) if self.responses else said("...")
        if callable(response):
            return response(request)
        if isinstance(response, int):
            return httpx.Response(response, json={"error": "no"})
        if isinstance(response, bytes):
            return httpx.Response(
                200, content=response, headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json=response)


def streaming(body: Callable[[], AsyncIterator[bytes]]) -> Callable[[httpx.Request], Any]:
    """A response whose SSE body is produced lazily by ``body``."""

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body(), headers={"content-type": "text/event-stream"})

    return respond


def brain_with(script: Script, deps: Deps, settings: Settings) -> Brain:
    return Brain(deps, settings, client=script.client())


def events(deps: Deps, kind: str) -> list[Any]:
    return [event for event in deps.bus.history() if event.type == kind]


# ------------------------------------------------------------------ tests


async def test_sentences_arrive_in_order_before_the_stream_ends(
    deps: Deps, settings: Settings
) -> None:
    state = {"ended": False}
    seen: list[tuple[str, bool]] = []

    async def body() -> AsyncIterator[bytes]:
        yield line(text("I am here with you. "))
        await asyncio.sleep(0)
        yield line(text("The room is warm "))
        yield line(text("tonight. And quiet."))
        await asyncio.sleep(0)
        state["ended"] = True
        yield line(finish("stop"))
        yield b"data: [DONE]\n\n"

    script = Script(streaming(body))
    brain = brain_with(script, deps, settings)

    reply = await brain.respond("hello", on_sentence=lambda s: seen.append((s, state["ended"])))

    assert [sentence for sentence, _ in seen] == [
        "I am here with you.",
        "The room is warm tonight.",
        "And quiet.",
    ]
    assert seen[0][1] is False
    assert seen[1][1] is False
    assert reply.text == "I am here with you. The room is warm tonight. And quiet."
    assert reply.streamed is True


async def test_comment_lines_are_ignored(deps: Deps, settings: Settings) -> None:
    script = Script(
        sse(
            ": OPENROUTER PROCESSING",
            text("Still here with you. "),
            ": OPENROUTER PROCESSING",
            text("Always."),
            finish("stop"),
        )
    )
    brain = brain_with(script, deps, settings)
    seen: list[str] = []

    reply = await brain.respond("hello", on_sentence=seen.append)

    assert seen == ["Still here with you.", "Always."]
    assert reply.text == "Still here with you. Always."


async def test_a_tool_call_in_fragments_runs_and_the_preamble_is_spoken(
    deps: Deps, settings: Settings
) -> None:
    script = Script(
        sse(
            text("Let me bring the fire in. "),
            tool(0, call_id="call-1", name="set_scene"),
            tool(0, '{"sce'),
            tool(0, 'ne": "fi'),
            tool(0, 're"}'),
            finish("tool_calls"),
        ),
        sse(text("There, the fire is with us."), finish("stop")),
    )
    brain = brain_with(script, deps, settings)
    seen: list[str] = []

    reply = await brain.respond("I am so angry", on_sentence=seen.append)

    assert seen == ["Let me bring the fire in.", "There, the fire is with us."]
    assert reply.text == "Let me bring the fire in. There, the fire is with us."
    assert reply.tools_used == ["set_scene(fire)"]
    assert deps.orchestrator.current_scene.name == "fire"
    assert all("tools" in request for request in script.requests)
    assert len(script.requests) == 2

    second = script.requests[1]["messages"]
    assert second[-1]["role"] == "tool"
    assert second[-1]["tool_call_id"] == "call-1"
    assert second[-2]["tool_calls"][0]["function"]["arguments"] == '{"scene": "fire"}'
    assert [m["role"] for m in brain.history] == ["user", "assistant", "tool", "assistant"]


async def test_deltas_carry_an_index_and_there_is_one_utterance(
    deps: Deps, settings: Settings
) -> None:
    script = Script(sse(text("First thing I say. "), text("Second thing I say."), finish("stop")))
    brain = brain_with(script, deps, settings)

    await brain.respond("hello", on_sentence=lambda s: None)

    deltas = events(deps, "agent_utterance_delta")
    assert [(e.data["text"], e.data["index"]) for e in deltas] == [
        ("First thing I say.", 0),
        ("Second thing I say.", 1),
    ]
    utterances = events(deps, "agent_utterance")
    assert len(utterances) == 1
    assert utterances[0].data["text"] == "First thing I say. Second thing I say."
    assert "interrupted" not in utterances[0].data


async def test_an_error_chunk_after_two_sentences_ends_the_answer(
    deps: Deps, settings: Settings
) -> None:
    script = Script(
        sse(
            text("First sentence here. "),
            text("Second sentence here. "),
            text("A third that never "),
            {"error": {"message": "Provider overloaded", "code": 502}},
            done=False,
        )
    )
    brain = brain_with(script, deps, settings)
    seen: list[str] = []

    reply = await brain.respond("tell me", on_sentence=seen.append)

    assert reply.text == "First sentence here. Second sentence here."
    assert seen == ["First sentence here.", "Second sentence here."]
    assert len(script.requests) == 1  # no retry once she has spoken
    assert brain.history == [
        {"role": "user", "content": "tell me"},
        {"role": "assistant", "content": "First sentence here. Second sentence here."},
    ]


async def test_an_http_error_before_the_first_token_is_retried_unstreamed(
    deps: Deps, settings: Settings
) -> None:
    script = Script(500, said("Here I am again. Ready."))
    brain = brain_with(script, deps, settings)
    seen: list[str] = []

    reply = await brain.respond("are you there", on_sentence=seen.append)

    assert script.requests[0]["stream"] is True
    assert "stream" not in script.requests[1]
    assert seen == ["Here I am again.", "Ready."]
    assert reply.text == "Here I am again. Ready."
    assert [m["role"] for m in brain.history] == ["user", "assistant"]


async def test_a_failed_retry_becomes_the_fallback_line(deps: Deps, settings: Settings) -> None:
    script = Script(500, 500)
    brain = brain_with(script, deps, settings)
    seen: list[str] = []

    reply = await brain.respond("are you there", on_sentence=seen.append)

    assert seen == [FALLBACK_LINE]
    assert reply.text == FALLBACK_LINE
    assert brain.history == []


async def test_a_timeout_is_not_retried(deps: Deps, settings: Settings) -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    script = Script(slow)
    brain = brain_with(script, deps, settings)
    seen: list[str] = []

    reply = await brain.respond("are you there", on_sentence=seen.append)

    assert len(script.requests) == 1
    assert seen == [FALLBACK_LINE]
    assert reply.text == FALLBACK_LINE
    assert brain.history == []


async def test_a_length_cut_drops_the_unfinished_rest(deps: Deps, settings: Settings) -> None:
    script = Script(
        sse(text("Short first sentence. "), text("And then the unfinished"), finish("length"))
    )
    brain = brain_with(script, deps, settings)
    seen: list[str] = []

    reply = await brain.respond("go on", on_sentence=seen.append)

    assert seen == ["Short first sentence."]
    assert reply.text == "Short first sentence."


async def test_a_failing_callback_does_not_break_the_turn(deps: Deps, settings: Settings) -> None:
    script = Script(sse(text("One whole sentence. "), text("Another one."), finish("stop")))
    brain = brain_with(script, deps, settings)

    def broken(sentence: str) -> None:
        raise RuntimeError("speaker gone")

    reply = await brain.respond("hello", on_sentence=broken)

    assert reply.text == "One whole sentence. Another one."


async def test_cancel_mid_stream_keeps_a_valid_history(deps: Deps, settings: Settings) -> None:
    first = asyncio.Event()

    async def body() -> AsyncIterator[bytes]:
        yield line(text("The first thing I say. "))
        yield line(text("And then I keep"))
        await asyncio.Event().wait()  # the model stalls until the cancel arrives
        yield b""

    script = Script(streaming(body))
    brain = brain_with(script, deps, settings)
    session = TalkSession(brain, deps, settings)

    def heard(sentence: str) -> None:
        first.set()

    task = asyncio.create_task(session.turn("tell me everything", on_sentence=heard))
    await asyncio.wait_for(first.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert brain.history == [
        {"role": "user", "content": "tell me everything"},
        {"role": "assistant", "content": "The first thing I say."},
    ]
    utterance = events(deps, "agent_utterance")
    assert len(utterance) == 1
    assert utterance[0].data["interrupted"] is True
    assert utterance[0].data["text"] == "The first thing I say."
    assert session.turns == [
        (VISITOR, "tell me everything"),
        (GAIA, "The first thing I say."),
    ]


async def test_cancel_after_a_tool_round_leaves_no_dangling_tool_calls(
    deps: Deps, settings: Settings
) -> None:
    second_round = asyncio.Event()

    async def stalled() -> AsyncIterator[bytes]:
        second_round.set()
        await asyncio.Event().wait()
        yield b""

    script = Script(
        sse(
            text("Let me bring the fire in. "),
            tool(0, '{"scene": "fire"}', call_id="call-1", name="set_scene"),
            finish("tool_calls"),
        ),
        streaming(stalled),
    )
    brain = brain_with(script, deps, settings)

    task = asyncio.create_task(brain.respond("fire please", on_sentence=lambda s: None))
    await asyncio.wait_for(second_round.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    roles = [m["role"] for m in brain.history]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert brain.history[1]["tool_calls"][0]["id"] == "call-1"
    assert brain.history[2]["tool_call_id"] == "call-1"
    assert brain.history[-1] == {"role": "assistant", "content": "…"}


async def test_the_streamed_payload_is_shaped_for_speed(deps: Deps, tmp_path: Path) -> None:
    fast = Settings(
        _env_file=None,
        sphere_driver="null",
        projection_driver="null",
        heartbeat_enabled=False,
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
        knowledge_dir=tmp_path / "knowledge",
        data_dir=tmp_path / "data",
        scenes_dir="scenes",
        openrouter_api_key="test-key",
        llm_model="test/model",
        voice_llm_model="fast/model",
    )
    script = Script(sse(text("Yes."), finish("stop")), said("Yes."))
    brain = brain_with(script, deps, fast)

    await brain.respond("hello", on_sentence=lambda s: None)
    await brain.respond("hello again")

    streamed, plain = script.requests
    assert streamed["stream"] is True
    assert streamed["model"] == "fast/model"
    assert streamed["max_tokens"] == fast.llm_max_tokens
    assert streamed["provider"] == {"sort": fast.llm_provider_sort}
    assert SPOKEN_STYLE in streamed["messages"][0]["content"]

    assert "stream" not in plain
    assert plain["model"] == "test/model"
    assert plain["max_tokens"] == fast.llm_max_tokens
    assert SPOKEN_STYLE not in plain["messages"][0]["content"]


async def test_without_a_callback_nothing_streams(deps: Deps, settings: Settings) -> None:
    script = Script(said("Plainly."))
    brain = brain_with(script, deps, settings)

    reply = await brain.respond("hello")

    assert "stream" not in script.requests[0]
    assert reply.text == "Plainly."
    assert reply.streamed is False
    assert not events(deps, "agent_utterance_delta")
