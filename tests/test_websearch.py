"""Reading the web, against a scripted OpenRouter."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from gaia.conversation.websearch import (
    NOTHING_FOUND,
    FakeWebSearch,
    OpenRouterWebSearch,
    SessionWebSearch,
    WebResult,
    WebSearchBudgetExceeded,
    WebSearchError,
    build_web_search,
    host_of,
    normalize_query,
    reading_thought,
    tidy_summary,
    web_search_available,
)


def make_settings(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "openrouter_api_key": "test-key",
        "web_search_enabled": True,
        "web_search_provider": "openrouter",
        "web_search_model": "anthropic/claude-haiku-4.5",
        "web_search_engine": "",
        "web_search_context_size": "low",
        "web_search_max_per_session": 6,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def answered(content: Any, annotations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if annotations is not None:
        message["annotations"] = annotations
    return {"choices": [{"message": message}]}


def cited(url: str, title: str = "", content: str = "") -> dict[str, Any]:
    return {
        "type": "url_citation",
        "url_citation": {
            "url": url,
            "title": title,
            "content": content,
            "start_index": 0,
            "end_index": 10,
        },
    }


class Script:
    """Answers requests from a list of responses and records what it was sent."""

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        response = self.responses.pop(0) if self.responses else answered("...")
        if isinstance(response, Exception):
            raise response
        if isinstance(response, int):
            return httpx.Response(response, json={"error": "no"})
        if isinstance(response, bytes):
            return httpx.Response(200, content=response)
        return httpx.Response(200, json=response)

    @property
    def payload(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].content)


def provider_with(script: Script, **overrides: Any) -> OpenRouterWebSearch:
    client = script.client()
    return OpenRouterWebSearch(make_settings(**overrides), lambda: client)


async def run(provider: Any, query: str = "who built Stonehenge", **kwargs: Any) -> WebResult:
    options = {"max_results": 3, "max_chars": 400, "timeout_s": 5.0}
    options.update(kwargs)
    return await provider.search(query, **options)


# ------------------------------------------------------------------ payload


async def test_the_request_is_shaped_for_the_web_plugin() -> None:
    script = Script(answered("Neolithic people built it."))

    await run(provider_with(script), max_results=4, max_chars=300)

    payload = script.payload
    assert payload["model"] == "anthropic/claude-haiku-4.5"
    assert payload["plugins"][0]["id"] == "web"
    assert payload["plugins"][0]["max_results"] == 4
    assert "engine" not in payload["plugins"][0]
    assert payload["web_search_options"] == {"search_context_size": "low"}
    assert "300" in payload["messages"][0]["content"]
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1] == {"role": "user", "content": "who built Stonehenge"}
    assert payload["max_tokens"] == max(120, 300 // 3 + 80)
    headers = script.requests[-1].headers
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["X-Title"] == "Gaia Sophia"


async def test_engine_and_context_size_follow_the_settings() -> None:
    script = Script(answered("Yes."))

    await run(provider_with(script, web_search_engine="exa", web_search_context_size=""))

    payload = script.payload
    assert payload["plugins"][0]["engine"] == "exa"
    assert "web_search_options" not in payload


# ------------------------------------------------------------------ parsing


async def test_summary_and_findings_come_back() -> None:
    script = Script(
        answered(
            "Stonehenge was built in stages from about 3000 BC.",
            [
                cited("https://en.wikipedia.org/wiki/Stonehenge", "Stonehenge", "A monument."),
                {"type": "other", "url_citation": {"url": "https://skip.example"}},
                cited("https://en.wikipedia.org/wiki/Stonehenge", "Duplicate"),
                cited("https://www.english-heritage.org.uk/visit", ""),
                cited("", "No url"),
                cited("https://third.example/a", "Third"),
                cited("https://fourth.example/b", "Fourth"),
            ],
        )
    )

    result = await run(provider_with(script), max_results=3)

    assert result.summary == "Stonehenge was built in stages from about 3000 BC."
    assert result.provider == "openrouter"
    assert result.cached is False
    assert result.elapsed_s >= 0
    assert [finding.url for finding in result.findings] == [
        "https://en.wikipedia.org/wiki/Stonehenge",
        "https://www.english-heritage.org.uk/visit",
        "https://third.example/a",
    ]
    assert result.findings[0].title == "Stonehenge"
    assert result.findings[0].snippet == "A monument."
    assert result.findings[1].title == "english-heritage.org.uk"


async def test_nothing_found_leaves_the_summary_empty() -> None:
    script = Script(answered(NOTHING_FOUND))

    result = await run(provider_with(script))

    assert result.summary == ""
    assert result.findings == []


async def test_missing_content_is_an_empty_summary() -> None:
    script = Script(answered(None))

    result = await run(provider_with(script))

    assert result.summary == ""


async def test_multi_part_content_is_joined_into_the_summary() -> None:
    script = Script(
        answered(
            [
                {"type": "text", "text": "Stonehenge was built "},
                {"type": "text", "text": "in stages."},
                "not a part",
            ]
        )
    )

    result = await run(provider_with(script))

    assert result.summary == "Stonehenge was built in stages."


async def test_content_of_another_shape_is_an_empty_summary() -> None:
    script = Script(answered({"text": "odd"}))

    result = await run(provider_with(script))

    assert result.summary == ""


async def test_a_citation_title_is_tidied_and_capped() -> None:
    title = "**Stonehenge** [guide](https://example.org/x) " + "word " * 40
    script = Script(answered("Yes.", [cited("https://example.org/a", title)]))

    result = await run(provider_with(script))

    finding_title = result.findings[0].title
    assert finding_title.startswith("Stonehenge guide")
    assert "*" not in finding_title
    assert "http" not in finding_title
    assert len(finding_title) <= 100


# ------------------------------------------------------------------ failures


async def test_a_server_error_is_a_web_search_error() -> None:
    script = Script(500)

    with pytest.raises(WebSearchError):
        await run(provider_with(script))


async def test_a_timeout_is_a_web_search_error() -> None:
    script = Script(httpx.ReadTimeout("slow"))

    with pytest.raises(WebSearchError):
        await run(provider_with(script))


async def test_broken_json_is_a_web_search_error() -> None:
    script = Script(b"{not json")

    with pytest.raises(WebSearchError):
        await run(provider_with(script))


async def test_an_odd_shape_is_a_web_search_error() -> None:
    script = Script({"choices": []})

    with pytest.raises(WebSearchError):
        await run(provider_with(script))


# ------------------------------------------------------------------ helpers


def test_tidy_summary_strips_markdown_and_links() -> None:
    text = "## **Stonehenge**  is `old` > see https://example.org/x for\n more"

    assert tidy_summary(text, 400) == "Stonehenge is old see for more"


def test_tidy_summary_keeps_only_the_text_of_markdown_links() -> None:
    text = "Built by [Neolithic people](https://en.wikipedia.org/wiki/Neolithic) in stages."

    assert tidy_summary(text, 400) == "Built by Neolithic people in stages."


def test_tidy_summary_cuts_on_a_word() -> None:
    text = "one two three four five six seven eight nine ten"

    cut = tidy_summary(text, 20)

    assert len(cut) <= 20
    assert cut.endswith("…")
    assert cut.removesuffix("…").split()[-1] in text.split()


def test_tidy_summary_empty_and_nothing_found() -> None:
    assert tidy_summary("", 100) == ""
    assert tidy_summary("  NOTHING_FOUND.", 100) == ""


def test_normalize_query() -> None:
    assert normalize_query("  Who  BUILT\tStonehenge?! ") == "who built stonehenge"
    assert normalize_query("...why?") == "why"


def test_host_of() -> None:
    assert host_of("https://en.wikipedia.org/wiki/X") == "en.wikipedia.org"
    assert host_of("https://www.example.org/page?q=1") == "example.org"
    assert host_of("not a url") == ""


def test_reading_thought() -> None:
    assert reading_thought("bees", "Bees dance.") == "I have read about bees — Bees dance."
    assert reading_thought("bees", "") == "Nothing came back when I read about bees."


# ------------------------------------------------------------------ session


async def test_the_session_answers_a_repeat_from_its_cache() -> None:
    inner = FakeWebSearch()
    session = SessionWebSearch(inner, budget=3)

    first = await run(session, "Who built Stonehenge?")
    second = await run(session, "who BUILT stonehenge")

    assert inner.calls == ["Who built Stonehenge?"]
    assert session.calls == 1
    assert first.cached is False
    assert second.cached is True
    assert second.summary == first.summary
    assert session.name == "fake"


async def test_the_session_caches_empty_answers_but_not_failures() -> None:
    inner = FakeWebSearch(default=WebResult(query="x", summary=""))
    session = SessionWebSearch(inner, budget=0)
    await run(session, "nothing")
    again = await run(session, "nothing")
    assert again.cached is True
    assert len(inner.calls) == 1

    failing = FakeWebSearch(fail=True)
    session = SessionWebSearch(failing, budget=0)
    for _ in range(2):
        with pytest.raises(WebSearchError):
            await run(session, "broken")
    assert len(failing.calls) == 2


async def test_the_budget_runs_out_and_reset_refills_it() -> None:
    inner = FakeWebSearch()
    session = SessionWebSearch(inner, budget=1)

    await run(session, "first question")
    with pytest.raises(WebSearchBudgetExceeded):
        await run(session, "second question")
    cached = await run(session, "first question")
    assert cached.cached is True

    session.reset()
    assert session.calls == 0
    await run(session, "second question")
    assert inner.calls == ["first question", "second question"]


async def test_the_fake_returns_canned_results() -> None:
    canned = WebResult(query="bees", summary="Bees dance.", provider="fake")
    fake = FakeWebSearch({"Bees?": canned})

    assert (await run(fake, "bees")).summary == "Bees dance."
    assert (await run(fake, "ants")).summary == "Read about ants."


# ------------------------------------------------------------------ building


def test_build_web_search_without_a_key_is_none() -> None:
    settings = make_settings(openrouter_api_key="")
    assert web_search_available(settings) is False
    assert build_web_search(settings, httpx.AsyncClient) is None


def test_build_web_search_disabled_or_none_is_none() -> None:
    assert build_web_search(make_settings(web_search_enabled=False), httpx.AsyncClient) is None
    assert build_web_search(make_settings(web_search_provider="None"), httpx.AsyncClient) is None


def test_build_web_search_unknown_provider_warns(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        built = build_web_search(make_settings(web_search_provider="altavista"), httpx.AsyncClient)

    assert built is None
    assert "altavista" in caplog.text


def test_build_web_search_openrouter() -> None:
    built = build_web_search(make_settings(), httpx.AsyncClient)

    assert isinstance(built, OpenRouterWebSearch)
    assert built.name == "openrouter"
