"""Map-reduce distillation: sections, quote guard, failure handling (no network)."""

from __future__ import annotations

import httpx
import pytest

from gaia.rag import llm
from gaia.rag.distill import distill_long, split_sections


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "BACKOFF_BASE_S", 0.0)


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _reply(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


ANSWER = """## Summary
Anna and Ben talk about the fire.

## Themes
fire, trust

## Key statements
- "We gathered around the fire"
- "This sentence was never said"

## People and places
Anna, Ben, Cork
"""

SOURCE = "Anna: We gathered   around the FIRE tonight.\n\nBen: Yes."


def test_single_request_and_quote_guard() -> None:
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        calls.append(json.loads(request.content))
        assert request.headers["authorization"] == "Bearer k"
        return _reply(ANSWER)

    out = distill_long(SOURCE, "T", _client(handler), api_key="k", model="m")
    assert len(calls) == 1
    assert out is not None
    assert out.index("## Summary") < out.index("## Themes") < out.index("## Key statements")
    assert out.index("## Key statements") < out.index("## People and places")
    assert "We gathered around the fire" in out
    assert "never said" not in out
    assert "Anna, Ben, Cork" in out


def test_no_key_returns_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    assert distill_long(SOURCE, "T", _client(handler), api_key="", model="m") is None


def test_split_sections_at_line_boundaries() -> None:
    text = "\n".join((f"Anna: line {i} " + "word " * 9).strip() for i in range(10))  # 12 words each
    sections = split_sections(text, words=30)
    assert len(sections) > 1
    assert "\n".join(sections).split("\n") == text.split("\n")
    assert all(section.startswith("Anna:") for section in sections)


def test_split_sections_cuts_a_giant_line() -> None:
    sections = split_sections("word " * 25, words=10)
    assert [len(s.split()) for s in sections] == [10, 10, 5]


def _long_source(parts: int = 4) -> str:
    return "\n\n".join(f"Anna: part{i} " + "filler " * 20 for i in range(parts))


def test_map_reduce_runs_map_per_section_then_reduce() -> None:
    prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        prompt = json.loads(request.content)["messages"][-1]["content"]
        prompts.append(prompt)
        if "section " in prompt and "of a long spoken transcript" in prompt:
            return _reply("Note: n\nThemes: t\nQuotes:\n- part1 filler\nPeople and places: p")
        return _reply(ANSWER.replace("We gathered around the fire", "part2 filler"))

    out = distill_long(
        _long_source(),
        "T",
        _client(handler),
        api_key="k",
        model="m",
        section_words=22,
        single_max_words=10,
        concurrency=2,
    )
    map_calls = [p for p in prompts if "of a long spoken transcript" in p and "section " in p]
    assert len(map_calls) == 4
    assert len(prompts) == 5
    assert out is not None and "part2 filler" in out


def test_too_many_failed_sections_gives_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        import json

        prompt = json.loads(request.content)["messages"][-1]["content"]
        if "Note: about 80 words" in prompt and "part0" in prompt:
            return _reply("Note: n")
        return httpx.Response(400, json={"error": "bad"})

    out = distill_long(
        _long_source(),
        "T",
        _client(handler),
        api_key="k",
        model="m",
        section_words=22,
        single_max_words=10,
    )
    assert out is None


def test_retries_on_429_then_succeeds() -> None:
    state = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["n"] += 1
        return httpx.Response(429) if state["n"] == 1 else _reply(ANSWER)

    out = distill_long(SOURCE, "T", _client(handler), api_key="k", model="m")
    assert state["n"] == 2 and out is not None


def test_chat_never_raises() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    assert llm.chat(_client(boom), "k", "m", "hi", retries=1) is None
    assert llm.chat(_client(lambda r: httpx.Response(200, text="not json")), "k", "m", "hi") is None
    assert llm.chat(_client(lambda r: _reply("  ")), "k", "m", "hi") is None


def test_unusable_answer_gives_none() -> None:
    out = distill_long(SOURCE, "T", _client(lambda r: _reply("just prose")), api_key="k", model="m")
    assert out is None
