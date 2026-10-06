"""Overview (CURRENT.md / INDEX.md): digests, index, fallback, LLM path, cache (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from gaia.rag import llm, overview
from gaia.rag.overview import (
    SessionDigest,
    build_index,
    build_overview,
    digest_session,
    render_current_fallback,
    render_current_llm,
    render_index_md,
)

PERSONA_FORBIDDEN = ("search", "archive", "record", "what i hold", "according to", "let me")


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "BACKOFF_BASE_S", 0.0)


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _reply(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def _settings(tmp_path: Path, **kw) -> SimpleNamespace:
    base = {
        "knowledge_dir": tmp_path / "knowledge",
        "data_dir": tmp_path / "data",
        "openrouter_api_key": "",
        "llm_model": "m",
        "distill_model": "",
        "distill_section_words": 6000,
        "distill_concurrency": 2,
        "overview_max_words": 350,
    }
    base.update(kw)
    return SimpleNamespace(**base)


SESSION_FULL = """---
title: Fire Circle
date: 2025-07-10
event: World Peace Gathering
location: Cork, Ireland
speakers: [Phil Lane, Anna]
---

# Fire Circle

## Summary
Phil Lane speaks of the treaty. Anna answers with a song.

## Themes
peace, treaty, Indigenous wisdom

## Key statements
- "We gathered around the fire"

## People and places
Phil Lane, Dripsey Castle

## Transcript

[00:00:01] **Phil Lane:** We gathered around the fire tonight.

[00:00:09] **Anna:** And we sang.
"""

SESSION_LEGACY = """---
title: Zaria Interview
---

# Zaria Interview

## Summary
Zaria talks about food and soil.

## Themes
food, Peace, soil

## Key statements
- "Soil is life"

## Transcript

Soil is life, she said.
"""

SESSION_BARE = """# Bare Notes

## Transcript

""" + " ".join(f"word{i}" for i in range(100))

CONVERSATION = """---
title: Visitor chat
source: gaia-voice
---

# Visitor chat

## Summary
A visitor named Secretvisitor confided something private.
"""


def _knowledge(tmp_path: Path) -> Path:
    k = tmp_path / "knowledge"
    (k / "sessions" / "world-peace").mkdir(parents=True)
    (k / "sessions" / "world-peace" / "fire-circle.md").write_text(SESSION_FULL, encoding="utf-8")
    (k / "sessions" / "zaria.md").write_text(SESSION_LEGACY, encoding="utf-8")
    (k / "sessions" / "bare.md").write_text(SESSION_BARE, encoding="utf-8")
    (k / "conversations").mkdir()
    (k / "conversations" / "2026-09-05-voice.md").write_text(CONVERSATION, encoding="utf-8")
    # a conversation outside conversations/, recognised by its origin
    (k / "sessions" / "stray-chat.md").write_text(CONVERSATION, encoding="utf-8")
    for skipped in ("raw", "inbox", "eval"):
        (k / skipped).mkdir()
        (k / skipped / "x.md").write_text("# Skipped\n\n## Summary\nSkipped words.\n")
    (k / "README.md").write_text("# Readme\n\nNot a memory.\n")
    return k


# ------------------------------------------------------------------ digests


def test_digest_full_metadata(tmp_path: Path) -> None:
    k = _knowledge(tmp_path)
    d = digest_session(k / "sessions" / "world-peace" / "fire-circle.md", k)
    assert d.source == "sessions/world-peace/fire-circle.md"
    assert d.title == "Fire Circle"
    assert d.date == "2025-07-10"
    assert d.event == "World Peace Gathering"
    assert d.location == "Cork, Ireland"
    assert d.speakers == ["Phil Lane", "Anna"]
    assert d.summary.startswith("Phil Lane speaks")
    assert d.themes == ["peace", "treaty", "Indigenous wisdom"]
    assert d.people == ["Phil Lane", "Dripsey Castle"]
    assert d.words == 12  # transcript only, timestamps and ** stripped
    assert len(d.sha) == 64


def test_digest_legacy_file_without_metadata(tmp_path: Path) -> None:
    k = _knowledge(tmp_path)
    d = digest_session(k / "sessions" / "zaria.md", k)
    assert d.title == "Zaria Interview"
    assert (d.date, d.event, d.location, d.speakers, d.people) == ("", "", "", [], [])
    assert d.themes == ["food", "Peace", "soil"]


def test_digest_event_from_folder_meta(tmp_path: Path) -> None:
    k = _knowledge(tmp_path)
    folder = k / "sessions" / "world-peace"
    (folder / "_meta.yaml").write_text("event: World Peace Gathering\nlocation: Cork\n")
    (folder / "second.md").write_text("# Second\n\n## Summary\nMore of it.\n")
    d = digest_session(folder / "second.md", k)
    assert d.event == "World Peace Gathering"
    assert d.location == "Cork"


def test_digest_without_summary_uses_first_60_words(tmp_path: Path) -> None:
    k = _knowledge(tmp_path)
    d = digest_session(k / "sessions" / "bare.md", k)
    assert d.summary.split()[:2] == ["word0", "word1"]
    assert len(d.summary.split()) == 61  # 60 words plus the ellipsis
    assert d.words == 100


def test_digest_without_summary_distils_with_llm(tmp_path: Path) -> None:
    k = _knowledge(tmp_path)
    seen: list[tuple[str, str]] = []

    def fake_llm(text: str, title: str) -> str:
        seen.append((text, title))
        return "## Summary\nDistilled gist.\n\n## Themes\nalpha, beta\n\n## People and places\nCora"

    d = digest_session(k / "sessions" / "bare.md", k, llm=fake_llm)
    assert seen and seen[0][1] == "Bare Notes" and "word99" in seen[0][0]
    assert (d.summary, d.themes, d.people) == ("Distilled gist.", ["alpha", "beta"], ["Cora"])

    calls: list[str] = []
    digest_session(k / "sessions" / "zaria.md", k, llm=lambda t, ti: calls.append(ti) or None)
    assert calls == []  # an existing summary is never re-distilled


# -------------------------------------------------------------------- index


def _digests() -> list[SessionDigest]:
    return [
        SessionDigest(
            source="sessions/a/1.md",
            title="Fire Circle",
            date="2025-07-10",
            event="World Peace Gathering",
            location="Cork",
            speakers=["Phil Lane"],
            summary="Phil Lane speaks of the treaty. More follows.",
            themes=["peace", "treaty"],
            people=["Phil Lane", "Anna"],
            words=100,
        ),
        SessionDigest(
            source="sessions/a/2.md",
            title="Water Circle",
            date="2025-07-12",
            event="World Peace Gathering",
            location="Cork",
            summary="Anna sings.",
            themes=["Peace"],
            people=["Anna"],
            words=50,
        ),
        SessionDigest(
            source="sessions/z.md",
            title="Zaria Interview",
            summary="Zaria talks about soil.",
            themes=["soil"],
            words=20,
        ),
    ]


def test_build_index_counts_events_people_themes() -> None:
    index = build_index(_digests())
    assert index["sessions"] == 3 and index["words"] == 170
    wpg = next(e for e in index["events"] if e["name"] == "World Peace Gathering")
    assert (wpg["first"], wpg["last"], wpg["location"], wpg["count"]) == (
        "2025-07-10",
        "2025-07-12",
        "Cork",
        2,
    )
    assert index["people"] == {"Anna": 2, "Phil Lane": 1}  # once per session
    assert index["themes"] == {"peace": 2, "soil": 1, "treaty": 1}  # case-insensitive

    md = render_index_md(index)
    assert "| World Peace Gathering | 2025-07-10 – 2025-07-12 | Cork | 2 |" in md
    assert "| Anna | 2 |" in md and "| peace | 2 |" in md


# ----------------------------------------------------------------- fallback


def test_fallback_is_first_person_and_ordered() -> None:
    digests = _digests()
    text = render_current_fallback(build_index(digests), digests, 350)
    sections = [
        "## Where I have been",
        "## Whose voices I carry",
        "## What keeps returning",
        "## Most recently",
    ]
    positions = [text.index(s) for s in sections]
    assert positions == sorted(positions)
    assert (
        "I was there at World Peace Gathering (Cork, 2025-07-10 – 2025-07-12, 2 gatherings)."
        in text
    )
    assert "I was there for Zaria Interview." in text
    assert "I remember Anna, Phil Lane." in text
    recent = text.split("## Most recently")[1]
    assert recent.index("Water Circle") < recent.index("Fire Circle")
    assert "Phil Lane speaks of the treaty." in recent and "More follows" not in recent
    lowered = text.lower()
    assert not any(word in lowered for word in PERSONA_FORBIDDEN)


def test_fallback_lists_at_most_12_places_then_earlier() -> None:
    digests = [
        SessionDigest(
            source=f"s/{i}.md", title=f"T{i}", date=f"2025-01-{i + 1:02d}", event=f"E{i:02d}"
        )
        for i in range(15)
    ]
    text = render_current_fallback(build_index(digests), digests, 1000)
    where = text.split("## Where I have been")[1].split("##")[0]
    assert where.count("I was there at") == 12
    assert "E14" in where and "E02" not in where
    assert "- and 3 earlier." in where


def test_fallback_respects_max_words() -> None:
    digests = [
        SessionDigest(
            source=f"s/{i}.md",
            title=f"Gathering number {i} with a long name",
            date=f"2025-02-{i + 1:02d}",
            summary="A long sentence about many things " * 5,
            themes=[f"theme {i}", f"other theme {i}"],
            people=[f"Person {i}", f"Guest {i}"],
        )
        for i in range(25)
    ]
    for limit in (350, 120, 40):
        text = render_current_fallback(build_index(digests), digests, limit)
        assert overview._word_count(text) <= limit
        assert text.startswith("## Where I have been")


def test_fallback_empty_knowledge() -> None:
    assert render_current_fallback(build_index([]), [], 350) == ""


# ---------------------------------------------------------------- LLM path

COVERING = "I was there in Cork at the World Peace Gathering. I remember Zaria and the soil."


def _is_whole(prompt: str) -> bool:
    return prompt.startswith("Below is what I remember")


def _llm_handler(calls: list[dict], whole: str | list[str] = COVERING):
    answers = [whole] if isinstance(whole, str) else list(whole)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        prompt = body["messages"][-1]["content"]
        if _is_whole(prompt):
            return _reply(answers.pop(0) if len(answers) > 1 else answers[0])
        return _reply(f"I was there. Paragraph {len(calls)}.")

    return handler


def _whole_prompts(calls: list[dict]) -> list[str]:
    return [c["messages"][-1]["content"] for c in calls if _is_whole(c["messages"][-1]["content"])]


def _render(digests, calls, whole=COVERING, max_words=350, cache=None):
    return render_current_llm(
        build_index(digests),
        digests,
        client=_client(_llm_handler(calls, whole)),
        api_key="k",
        model="m",
        max_words=max_words,
        cache_path=cache,
    )


def test_llm_hierarchy_and_event_cache(tmp_path: Path) -> None:
    digests = _digests()
    cache = tmp_path / "events.json"
    calls: list[dict] = []

    text = _render(digests, calls, cache=cache)
    assert text is not None and text.startswith("I was there in Cork")
    # one paragraph for the named event; the event-less session goes in as it is
    assert len(calls) == 2
    system = calls[0]["messages"][0]["content"]
    assert "first person" in system and "never invent" in system
    event_prompt = calls[0]["messages"][-1]["content"]
    assert "World Peace Gathering" in event_prompt and "Zaria" not in event_prompt
    whole_prompt = _whole_prompts(calls)[0]
    assert "at most 350 words" in whole_prompt and "Paragraph 1." in whole_prompt
    assert "### Zaria Interview" in whole_prompt and "Zaria talks about soil." in whole_prompt
    assert "separate gathering or encounter" in whole_prompt

    calls.clear()
    _render(digests, calls, cache=cache)
    assert len(calls) == 1  # event paragraph comes from the cache

    calls.clear()
    changed = [digests[0].model_copy(update={"sha": "new"}), *digests[1:]]
    _render(changed, calls, cache=cache)
    assert len(calls) == 2  # only the changed event and the whole

    cached = json.loads(cache.read_text())
    assert cached and all(v["hash"] for v in cached.values())


def test_event_cache_version_invalidates_old_paragraphs(tmp_path: Path, monkeypatch) -> None:
    digests = _digests()
    cache = tmp_path / "events.json"
    calls: list[dict] = []
    _render(digests, calls, cache=cache)
    monkeypatch.setattr(overview, "EVENT_PROMPT_VERSION", "test-next")
    calls.clear()
    _render(digests, calls, cache=cache)
    assert len(calls) == 2  # the event paragraph is written anew


def test_llm_batches_large_events() -> None:
    digests = [
        SessionDigest(source=f"s/{i}.md", title=f"T{i}", event="Bigfire", summary="x", sha=str(i))
        for i in range(65)
    ]
    calls: list[dict] = []
    assert _render(digests, calls, whole="I remember Bigfire.") is not None
    assert len(calls) == 3 + 1 + 1  # 3 batches, 1 merge, 1 whole
    assert all(c["messages"][-1]["content"].count("### ") <= 30 for c in calls[:3])


REAL_TITLES = [
    ("Aliwalu - Ibiza about the future of Food", 9000),
    ("Hereditary Chief Phil Lane - World Peace Gathering - Cork Ireland - July 10th, 2025", 800),
    ("Farzam Kamalabadi - 2025", 1500),
    ("Yugetsu Agasaka", 300),
    ("Full interview", 2000),
    ("Zaria Interview", 50),
]


def _six_eventless() -> list[SessionDigest]:
    return [
        SessionDigest(
            source=f"sessions/{i}.md",
            title=title,
            summary=" ".join(f"s{i}w{j}" for j in range(length)),
            people=["Earth One"] if title == "Full interview" else [],
            themes=["planetary regeneration"],
            words=length * 10,
            sha=str(i),
        )
        for i, (title, length) in enumerate(REAL_TITLES)
    ]


def test_eventless_sessions_go_in_one_by_one_and_equally_weighted() -> None:
    digests = _six_eventless()
    calls: list[dict] = []
    assert _render(digests, calls, whole=ALL_SIX) is not None
    assert len(calls) == 1  # no event paragraph, no batch: just the whole
    prompt = _whole_prompts(calls)[0]
    items = prompt.split("## Each on its own", 1)[1].split("\n### ")[1:]
    assert len(items) == 6
    for title, _ in REAL_TITLES:
        assert f"### {title}" in prompt
    titles = [title for title, _ in REAL_TITLES]
    for item in items:
        i = titles.index(item.splitlines()[0].strip())
        # every summary is capped at the same 60 words, however long the session was
        assert item.count(f"s{i}w") == min(REAL_TITLES[i][1], overview.NOTE_SUMMARY_WORDS)
    assert prompt.count("s0w") == 60  # the 9000-word summary is capped like the rest
    assert "## Earlier" not in prompt


ALL_SIX = (
    "I was there in Ibiza with Aliwalu, and in Cork when Phil Lane called for peace. "
    "I remember Farzam Kamalabadi, Yugetsu Agasaka, the voices of Earth One, and Zaria."
)


def test_whole_naming_only_one_session_retries_then_gives_none() -> None:
    calls: list[dict] = []
    only_ibiza = "I was there in Ibiza, where we spoke of food and the future."
    assert _render(_six_eventless(), calls, whole=only_ibiza) is None
    prompts = _whole_prompts(calls)
    assert len(prompts) == 2  # one retry
    assert "left out" not in prompts[0]
    hint = prompts[1].split("Your last attempt left out:")[1].split("\n")[0]
    for name in ("Farzam", "Yugetsu", "Full interview", "Zaria", "Phil Lane"):
        assert name in hint
    assert "Ibiza" not in hint


def test_whole_naming_all_after_retry_is_taken() -> None:
    calls: list[dict] = []
    text = _render(_six_eventless(), calls, whole=["I was there in Ibiza.", ALL_SIX])
    assert text is not None and text.strip() == ALL_SIX
    assert len(_whole_prompts(calls)) == 2


def test_whole_naming_all_is_taken_at_once() -> None:
    calls: list[dict] = []
    assert _render(_six_eventless(), calls, whole=ALL_SIX) is not None
    assert len(calls) == 1


def test_coverage_rule_for_generic_titles() -> None:
    full = _six_eventless()[4]
    enc = overview._Encounter(name=full.title, digests=[full])
    assert enc.covered_by({"earth"})  # generic title: its people count
    assert not enc.covered_by({"zaria"})
    bare = SessionDigest(source="x.md", title="Full interview")
    assert overview._Encounter(name=bare.title, digests=[bare]).covered_by(set())


def test_many_eventless_sessions_fold_the_earlier_ones_in_batches() -> None:
    digests = [
        SessionDigest(
            source=f"s/{i:03d}.md",
            title=f"Encounter{chr(97 + i % 26)}{chr(97 + i // 26)}",
            date=f"2025-{1 + i // 28:02d}-{1 + i % 28:02d}",
            summary="A short gist.",
            sha=str(i),
        )
        for i in range(72)
    ]
    newest = overview._encounters(digests)[:12]
    whole = "I remember " + ", ".join(e.name for e in newest) + ", and 60 earlier."
    calls: list[dict] = []
    assert _render(digests, calls, whole=whole) is not None
    separate = [
        c["messages"][-1]["content"]
        for c in calls
        if "NOT one gathering" in c["messages"][-1]["content"]
    ]
    assert len(separate) == 2  # 60 earlier sessions: batches of 30
    assert all(p.count("### ") <= 30 for p in separate)
    prompt = _whole_prompts(calls)[0]
    assert "and 60 earlier" in prompt and "## Earlier" in prompt
    individual = prompt.split("## Each on its own", 1)[1].split("## Earlier")[0]
    assert individual.count("### ") == 12


def test_llm_failure_or_forbidden_words_give_none() -> None:
    digests = _digests()
    index = build_index(digests)
    failing = _client(lambda request: httpx.Response(400))
    assert (
        render_current_llm(index, digests, client=failing, api_key="k", model="m", max_words=350)
        is None
    )

    calls: list[dict] = []
    forbidden = "According to my records, I was at the World Peace Gathering with Zaria."
    assert _render(digests, calls, whole=forbidden) is None
    assert len(_whole_prompts(calls)) == 2

    assert (
        render_current_llm(index, digests, client=failing, api_key="", model="m", max_words=350)
        is None
    )


def test_llm_output_is_capped_and_headings_dropped() -> None:
    calls: list[dict] = []
    long_answer = "# Heading\n" + COVERING + " " + " ".join(["I remember."] * 200)
    text = _render(_digests(), calls, whole=long_answer, max_words=50)
    assert text is not None and "Heading" not in text
    assert len(text.split()) <= 50


# --------------------------------------------------------------- build_overview


def test_build_overview_offline(tmp_path: Path) -> None:
    _knowledge(tmp_path)
    settings = _settings(tmp_path)
    report = build_overview(settings)
    assert report.used_llm is False
    assert report.sessions == 3 and report.digested == 3 and report.reused == 0
    # conversations/ is never walked; the stray one is recognised by its origin
    assert report.skipped_conversations == 1

    k = settings.knowledge_dir
    current = (k / "CURRENT.md").read_text(encoding="utf-8")
    index_md = (k / "INDEX.md").read_text(encoding="utf-8")
    assert "## Where I have been" in current
    assert "I was there at World Peace Gathering" in current
    assert report.current_words <= 350
    for text in (current, index_md):
        assert "Secretvisitor" not in text and "Visitor chat" not in text
        assert "Skipped" not in text and "Readme" not in text

    cache = json.loads((tmp_path / "data" / "overview" / "sessions.json").read_text())
    assert set(cache) == {
        "sessions/world-peace/fire-circle.md",
        "sessions/zaria.md",
        "sessions/bare.md",
    }
    assert cache["sessions/bare.md"]["fallback"] is True
    assert not list((tmp_path / "data" / "overview").glob("*.tmp"))

    again = build_overview(settings)
    assert (again.digested, again.reused) == (0, 3)

    (k / "sessions" / "zaria.md").write_text(SESSION_LEGACY.replace("soil.", "seeds."))
    (k / "sessions" / "world-peace" / "fire-circle.md").unlink()
    third = build_overview(settings)
    assert (third.digested, third.reused, third.sessions) == (1, 1, 2)
    assert "World Peace Gathering" not in (k / "CURRENT.md").read_text()


def test_build_overview_no_llm_flag_never_calls(tmp_path: Path) -> None:
    _knowledge(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        raise AssertionError("network used")

    report = build_overview(
        _settings(tmp_path, openrouter_api_key="k"), use_llm=False, client=_client(handler)
    )
    assert report.used_llm is False and report.distilled == 0


def test_build_overview_with_llm(tmp_path: Path) -> None:
    _knowledge(tmp_path)
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        prompt = body["messages"][-1]["content"]
        assert "Secretvisitor" not in prompt
        if "preparing a spoken transcript" in prompt:
            return _reply("## Summary\nA bare gist.\n\n## Themes\nbare\n\n## Key statements\n")
        if prompt.startswith("Below is what I remember"):
            return _reply("I was there in Cork at the World Peace Gathering; Zaria; Bare Notes.")
        return _reply("I was there.")

    settings = _settings(tmp_path, openrouter_api_key="k", distill_model="dm")
    report = build_overview(settings, client=_client(handler))
    assert report.used_llm is True and report.distilled == 1
    assert {c["model"] for c in calls} == {"dm"}
    current = (settings.knowledge_dir / "CURRENT.md").read_text()
    assert current.strip() == "I was there in Cork at the World Peace Gathering; Zaria; Bare Notes."
    cache = json.loads((tmp_path / "data" / "overview" / "sessions.json").read_text())
    assert cache["sessions/bare.md"]["fallback"] is False
    assert cache["sessions/bare.md"]["digest"]["summary"] == "A bare gist."
    assert (tmp_path / "data" / "overview" / "events.json").is_file()


def test_build_overview_llm_failure_falls_back(tmp_path: Path) -> None:
    _knowledge(tmp_path)
    settings = _settings(tmp_path, openrouter_api_key="k")
    report = build_overview(settings, client=_client(lambda request: httpx.Response(500)))
    assert report.used_llm is False
    assert "## Where I have been" in (settings.knowledge_dir / "CURRENT.md").read_text()


def test_stand_in_digest_is_redone_once_a_key_exists(tmp_path: Path) -> None:
    _knowledge(tmp_path)
    build_overview(_settings(tmp_path))  # offline: bare.md gets a stand-in summary

    def handler(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(request.content)["messages"][-1]["content"]
        if "preparing a spoken transcript" in prompt:
            return _reply("## Summary\nNow distilled.\n")
        return _reply("I was there.")

    report = build_overview(_settings(tmp_path, openrouter_api_key="k"), client=_client(handler))
    assert (report.digested, report.reused, report.distilled) == (1, 2, 1)


# ---------------------------------------------------------------------- CLI


def test_cli_build_and_show(tmp_path: Path, monkeypatch, capsys) -> None:
    _knowledge(tmp_path)
    settings = _settings(tmp_path, log_level="WARNING", openrouter_api_key="k")
    monkeypatch.setattr("gaia.config.get_settings", lambda: settings)

    def no_network(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("network used")

    monkeypatch.setattr(httpx.Client, "post", no_network)

    assert overview.main(["build", "--no-llm"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sessions"] == 3 and out["used_llm"] is False

    assert overview.main(["show"]) == 0
    assert "## Where I have been" in capsys.readouterr().out

    (settings.knowledge_dir / "CURRENT.md").unlink()
    assert overview.main(["show"]) == 1
