"""Reading in the background: start, dedupe, cap, offer as context, cancel."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest

from gaia.config import Settings
from gaia.conversation.research import (
    RESEARCH_PREFIX,
    THOUGHT_SOURCE_WEB,
    ResearchDesk,
)
from gaia.conversation.websearch import FakeWebSearch, Finding, WebResult
from gaia.events import EventBus
from gaia.services import Deps


def make_settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, openrouter_api_key="test-key", **overrides)


@pytest.fixture
def deps() -> Deps:
    return Deps(bus=EventBus())


def thoughts(deps: Deps) -> list[Any]:
    return [event for event in deps.bus.history() if event.type == "thought"]


async def settle(predicate: Any, rounds: int = 200) -> None:
    for _ in range(rounds):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition never became true")


async def test_a_reading_is_started_once_and_lands_in_the_feed(deps: Deps) -> None:
    gate = asyncio.Event()
    desk = ResearchDesk(deps, make_settings(), FakeWebSearch(gate=gate))

    assert desk.start("Who built Stonehenge?") == "started"
    assert desk.start("who built stonehenge") == "pending"
    assert desk.pending() == ["Who built Stonehenge?"]

    gate.set()
    await settle(lambda: bool(desk.readings) and not desk.pending())

    assert desk.pending() == []
    [thought] = thoughts(deps)
    assert thought.data["kind"] == "reading"
    assert thought.data["source"] == THOUGHT_SOURCE_WEB
    assert thought.data["later"] is True
    assert thought.data["sources"] == ["https://example.org/page"]
    assert "Who built Stonehenge?" in thought.data["text"]


async def test_the_context_marks_new_readings_once(deps: Deps) -> None:
    desk = ResearchDesk(deps, make_settings(), FakeWebSearch())
    assert desk.context_message() is None

    assert desk.start("tides") == "started"
    await settle(lambda: bool(desk.readings) and not desk.pending())

    first = desk.context_message()
    assert first is not None
    assert first["role"] == "system"
    assert first["content"].startswith(RESEARCH_PREFIX)
    assert "[new] about tides: Read about tides." in first["content"]
    assert "example.org" not in first["content"]

    second = desk.context_message()
    assert second is not None
    assert "[new] about" not in second["content"]
    assert "about tides: Read about tides." in second["content"]

    assert desk.start("Tides?") == "known"


async def test_parallel_readings_are_capped(deps: Deps) -> None:
    gate = asyncio.Event()
    desk = ResearchDesk(deps, make_settings(web_research_max_parallel=1), FakeWebSearch(gate=gate))

    assert desk.start("moss") == "started"
    assert desk.start("lichen") == "busy"
    await desk.cancel()


async def test_switched_off_or_without_a_provider_nothing_starts(deps: Deps) -> None:
    off = ResearchDesk(deps, make_settings(web_research_enabled=False), FakeWebSearch())
    assert off.enabled is False
    assert off.start("moss") == "disabled"

    without = ResearchDesk(deps, make_settings(), None)
    assert without.enabled is False
    assert without.start("moss") == "disabled"

    assert ResearchDesk(deps, make_settings(), FakeWebSearch()).start("  ?! ") == "empty"


async def test_a_failed_reading_leaves_nothing_behind(
    deps: Deps, caplog: pytest.LogCaptureFixture
) -> None:
    search = FakeWebSearch(fail=True)
    desk = ResearchDesk(deps, make_settings(), search)

    with caplog.at_level(logging.INFO, logger="gaia.conversation.research"):
        assert desk.start("moss") == "started"
        await settle(lambda: not desk.pending())

    assert search.calls == ["moss"]
    assert desk.readings == []
    assert thoughts(deps) == []
    assert desk.context_message() is None
    assert any("Could not read about" in record.message for record in caplog.records)
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)
    assert desk.start("moss") == "started"
    await settle(lambda: not desk.pending())


async def test_an_empty_summary_is_not_a_reading(deps: Deps) -> None:
    desk = ResearchDesk(
        deps, make_settings(), FakeWebSearch(default=WebResult(query="moss", summary=""))
    )
    assert desk.start("moss") == "started"
    await settle(lambda: not desk.pending())

    assert desk.readings == []
    assert thoughts(deps) == []


async def test_unfinished_readings_show_as_still_reading(deps: Deps) -> None:
    gate = asyncio.Event()
    desk = ResearchDesk(deps, make_settings(), FakeWebSearch(gate=gate))
    desk.start("the oldest tree")

    message = desk.context_message()
    assert message is not None
    assert message["content"].startswith(RESEARCH_PREFIX)
    assert "Still reading about: the oldest tree." in message["content"]
    await desk.cancel()


async def test_cancel_stops_everything_quietly(deps: Deps) -> None:
    gate = asyncio.Event()
    desk = ResearchDesk(deps, make_settings(), FakeWebSearch(gate=gate))
    desk.start("first")
    await asyncio.sleep(0)
    gate.set()
    await settle(lambda: bool(desk.readings) and not desk.pending())
    gate.clear()
    desk.start("second")
    await asyncio.sleep(0)

    await desk.cancel()

    assert desk.pending() == []
    assert desk.readings == []
    assert desk.context_message() is None
    assert desk.start("first") == "started"
    await desk.cancel()


async def test_the_context_keeps_the_newest_reading_within_budget(deps: Deps) -> None:
    long_a = "Alpha " * 60
    long_b = "Beta " * 70
    search = FakeWebSearch(
        {
            "alpha": WebResult(query="alpha", summary=long_a.strip(), findings=[]),
            "beta": WebResult(
                query="beta",
                summary=long_b.strip(),
                findings=[Finding(title="B", url="https://b.example/")],
            ),
        }
    )
    desk = ResearchDesk(deps, make_settings(web_research_context_chars=300), search)
    desk.start("alpha")
    await settle(lambda: len(desk.readings) == 1 and not desk.pending())
    desk.start("beta")
    await settle(lambda: len(desk.readings) == 2 and not desk.pending())

    message = desk.context_message()
    assert message is not None
    body = message["content"].removeprefix(RESEARCH_PREFIX + "\n")
    assert "about beta:" in body
    assert "about alpha:" not in body
    assert len(body) <= 300
    assert desk.readings[1].announced is True
    assert desk.readings[0].announced is False
