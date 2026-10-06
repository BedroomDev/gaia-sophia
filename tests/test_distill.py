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


NEW_ANSWER = ANSWER.split("## People and places")[0] + "## People\nAnna, Ben\n\n## Places\nCork\n"


def _map_handler(prompts: list[str], *, fail_reduce: bool = False):
    import json

    def handler(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(request.content)["messages"][-1]["content"]
        prompts.append(prompt)
        if "of a long spoken transcript" in prompt and "section " in prompt:
            return _reply("Note: n\nThemes: t\nQuotes:\n- part1 filler\nPeople: p\nPlaces: q")
        if fail_reduce:
            return httpx.Response(400, json={"error": "bad"})
        return _reply(NEW_ANSWER.replace("We gathered around the fire", "part2 filler"))

    return handler


def _run_long(handler, cache_dir):
    return distill_long(
        _long_source(),
        "T",
        _client(handler),
        api_key="k",
        model="m",
        section_words=22,
        single_max_words=10,
        concurrency=2,
        cache_dir=cache_dir,
    )


def _map_count(prompts: list[str]) -> int:
    return len([p for p in prompts if "of a long spoken transcript" in p and "section " in p])


def test_second_run_uses_the_section_cache(tmp_path) -> None:
    first: list[str] = []
    assert _run_long(_map_handler(first), tmp_path / "distill") is not None
    assert _map_count(first) == 4
    second: list[str] = []
    assert _run_long(_map_handler(second), tmp_path / "distill") is not None
    assert _map_count(second) == 0
    assert len(second) == 1  # only the reduce call


def test_aborted_run_keeps_the_notes(tmp_path) -> None:
    cache = tmp_path / "distill"
    prompts: list[str] = []
    assert _run_long(_map_handler(prompts, fail_reduce=True), cache) is None
    assert len(list(cache.glob("*.txt"))) == 4
    assert not list(cache.glob("*.tmp"))
    again: list[str] = []
    assert _run_long(_map_handler(again), cache) is not None
    assert _map_count(again) == 0


def test_cache_dir_as_string_and_unwritable_cache(tmp_path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    prompts: list[str] = []
    out = _run_long(_map_handler(prompts), str(blocker / "sub"))  # cannot be created
    assert out is not None and _map_count(prompts) == 4


def test_new_format_has_five_sections() -> None:
    out = distill_long(SOURCE, "T", _client(lambda r: _reply(NEW_ANSWER)), api_key="k", model="m")
    assert out is not None
    heads = [line for line in out.splitlines() if line.startswith("## ")]
    assert heads == ["## Summary", "## Themes", "## Key statements", "## People", "## Places"]
    assert "Anna, Ben" in out and "Cork" in out
    assert "People and places" not in out


def test_empty_places_still_gets_both_headings() -> None:
    answer = NEW_ANSWER.replace("Cork", "")
    out = distill_long(SOURCE, "T", _client(lambda r: _reply(answer)), api_key="k", model="m")
    assert out is not None and "## People\nAnna, Ben" in out and out.rstrip().endswith("## Places")


def test_people_and_summary_rules_are_in_the_prompts() -> None:
    from gaia.rag import distill

    for prompt in (distill.FINAL_FORMAT, distill.MAP_PROMPT, distill.GROUP_PROMPT):
        assert "only the people taking part in the gathering" in prompt
        assert "historical, religious or public figures" in prompt
        assert "When in doubt, leave a name out" in prompt
    assert "in the past tense" in distill.FINAL_FORMAT
    assert '"this transcript"' in distill.FINAL_FORMAT


def test_assemble_cleans_the_people_line() -> None:
    from gaia.rag.distill import _assemble

    answer = NEW_ANSWER.replace(
        "Anna, Ben", "Greta (Thunberg implied), Anna, greta, , Ben [host], anna"
    )
    out = _assemble(answer, SOURCE)
    assert out is not None
    assert "## People\nGreta, Anna, Ben\n" in out


def test_map_cache_version_2_ignores_old_notes(tmp_path) -> None:
    import hashlib

    from gaia.rag import distill

    assert distill.MAP_CACHE_VERSION == "2"
    cache = tmp_path / "distill"
    cache.mkdir()
    sections = distill.split_sections(_long_source(), 22)
    for i, section in enumerate(sections):
        raw = f"1|m|T|{i + 1}/{len(sections)}\n{section}"
        (cache / f"{hashlib.sha256(raw.encode()).hexdigest()}.txt").write_text("old note")
    prompts: list[str] = []
    assert _run_long(_map_handler(prompts), cache) is not None
    assert _map_count(prompts) == 4
