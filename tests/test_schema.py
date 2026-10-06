"""Tests for the shared metadata schema and the session-file writer."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pytest

from gaia.rag.chunker import chunk_text, parse_front_matter
from gaia.rag.schema import (
    CONVERSATION_ORIGINS,
    DISTILLED_SECTIONS,
    KIND_CONVERSATION,
    KIND_DOCUMENT,
    KIND_SESSION,
    SessionMeta,
    folder_defaults,
    format_timestamp,
    kind_of,
    normalise_meta,
    parse_timestamp,
    render_session,
    session_path,
    slugify,
    turns_to_markdown,
    write_session,
)


@dataclass
class _Turn:
    text: str
    speaker: str | None = None
    start_s: float | None = None


def test_constants() -> None:
    assert (KIND_SESSION, KIND_CONVERSATION, KIND_DOCUMENT) == (
        "session",
        "conversation",
        "document",
    )
    assert CONVERSATION_ORIGINS == {"gaia-talk", "gaia-voice", "elevenlabs"}
    assert DISTILLED_SECTIONS == ("Summary", "Themes", "Key statements")


def test_session_meta_defaults_and_coercion() -> None:
    meta = SessionMeta(title="T", date=date(2025, 7, 10), speakers="A, B ,", extra_key=1)
    assert meta.date == "2025-07-10"
    assert meta.speakers == ["A", "B"]
    assert meta.kind == KIND_SESSION
    assert meta.tags == [] and meta.duration_s == 0
    assert meta.model_dump()["extra_key"] == 1


@pytest.mark.parametrize(
    ("meta", "path", "expected"),
    [
        ({"kind": "document"}, "conversations/x.md", KIND_DOCUMENT),
        ({}, "conversations/2026-09-03_0408-repl.md", KIND_CONVERSATION),
        ({"source": "gaia-voice"}, "elsewhere/x.md", KIND_CONVERSATION),
        ({"origin": "elevenlabs"}, "x.md", KIND_CONVERSATION),
        ({}, "sessions/cork/phil.md", KIND_SESSION),
        ({"source": "docx-import"}, "sessions/phil.md", KIND_SESSION),
        ({}, "notes/about.md", KIND_DOCUMENT),
        ({"kind": "bogus"}, "notes/about.md", KIND_DOCUMENT),
        ({}, "sessions.md", KIND_DOCUMENT),
    ],
)
def test_kind_of(meta: dict, path: str, expected: str) -> None:
    assert kind_of(meta, path) == expected


def test_normalise_meta() -> None:
    front = {
        "title": "T",
        "date": datetime(2025, 7, 10, 18, 30),
        "speakers": ["Phil Lane", 7, ""],
        "source": "gaia-voice",
        "turns": 4,
    }
    meta = normalise_meta(front, "conversations/x.md")
    assert meta == {
        "title": "T",
        "date": "2025-07-10",
        "speakers": ["Phil Lane", "7"],
        "origin": "gaia-voice",
        "turns": 4,
        "kind": KIND_CONVERSATION,
    }
    assert "source" in front  # input untouched
    assert normalise_meta({}, "a.md") == {"kind": KIND_DOCUMENT}
    assert normalise_meta({"speakers": "A, B"}, "a.md")["speakers"] == ["A", "B"]


def test_folder_defaults_merge_downwards(tmp_path: Path) -> None:
    root = tmp_path / "inbox"
    deep = root / "up-games-ibiza" / "day-2"
    deep.mkdir(parents=True)
    (root / "_meta.yaml").write_text("language: en\nlocation: Nowhere\n", encoding="utf-8")
    (root / "up-games-ibiza" / "_meta.yaml").write_text("location: Ibiza\n", encoding="utf-8")
    (deep / "_meta.yaml").write_text("session: Day 2\n", encoding="utf-8")
    audio = deep / "talk.mp3"
    audio.write_bytes(b"")
    assert folder_defaults(audio, root) == {
        "event": "up-games-ibiza",
        "language": "en",
        "location": "Ibiza",
        "session": "Day 2",
    }


def test_folder_defaults_event_override_and_bad_yaml(tmp_path: Path) -> None:
    root = tmp_path / "inbox"
    folder = root / "cork"
    folder.mkdir(parents=True)
    (folder / "_meta.yaml").write_text("event: World Peace Gathering\n", encoding="utf-8")
    assert folder_defaults(folder / "a.md", root)["event"] == "World Peace Gathering"
    (folder / "_meta.yaml").write_text("event: [unclosed\n", encoding="utf-8")
    assert folder_defaults(folder / "a.md", root) == {"event": "cork"}
    (root / "top.md").write_text("x", encoding="utf-8")
    assert folder_defaults(root / "top.md", root) == {}
    assert folder_defaults(tmp_path / "outside.md", root) == {}


def test_timestamps_round_trip() -> None:
    assert format_timestamp(0) == "00:00:00"
    assert format_timestamp(3723.9) == "01:02:03"
    assert format_timestamp(-5) == "00:00:00"
    assert format_timestamp(None) == "00:00:00"
    assert parse_timestamp("01:02:03") == 3723
    assert parse_timestamp("[01:05]") == 65
    assert parse_timestamp("75:30") == 4530
    assert parse_timestamp("00:00:01.5") == 1.5
    assert parse_timestamp("nope") is None
    assert parse_timestamp("00:61") is None
    assert parse_timestamp(format_timestamp(4000)) == 4000


def test_turns_to_markdown() -> None:
    turns = [
        _Turn("We walk together.", "Phil Lane", 65.2),
        _Turn("  And   the land remembers. ", "Mira", None),
        _Turn("(laughter)", None, 70.0),
        _Turn("   ", "Nobody", 80.0),
    ]
    assert turns_to_markdown(turns) == (
        "[00:01:05] **Phil Lane:** We walk together.\n\n"
        "**Mira:** And the land remembers.\n\n"
        "[00:01:10] (laughter)"
    )
    assert turns_to_markdown(turns[:1], timestamps=False) == "**Phil Lane:** We walk together."
    assert turns_to_markdown([]) == ""


def test_slugify() -> None:
    assert slugify("Hereditary Chief Phil Lane, Jr.") == "hereditary-chief-phil-lane-jr"
    assert slugify("Über Feuer & Wasser") == "uber-feuer-wasser"
    assert slugify("!!!") == "session"


def test_render_session_layout() -> None:
    meta = SessionMeta(
        title="Phil Lane in Cork",
        date="2025-07-10",
        event="World Peace Gathering",
        speakers=["Phil Lane"],
        source="transcribe:scribe",
        duration_s=3600.0,
    )
    text = render_session(meta, "[00:00:01] **Phil Lane:** Hello all.", "## Summary\n\nPeace.")
    front, body = parse_front_matter(text)
    assert front["title"] == "Phil Lane in Cork"
    assert str(front["date"]) == "2025-07-10"
    assert front["speakers"] == ["Phil Lane"]
    assert front["kind"] == KIND_SESSION
    assert front["source"] == "transcribe:scribe"
    assert front["duration_s"] == 3600
    assert "location" not in front and "tags" not in front
    assert list(front)[:3] == ["title", "date", "event"]
    assert (
        body.index("# Phil Lane in Cork") < body.index("## Summary") < body.index("## Transcript")
    )
    assert body.rstrip().endswith("**Phil Lane:** Hello all.")


def test_render_session_accepts_dict_without_distillation() -> None:
    text = render_session({"title": "Plain", "imported": "2026-09-03"}, "Body words.")
    front, body = parse_front_matter(text)
    assert front["imported"] == "2026-09-03"
    assert "## Summary" not in body
    assert "## Transcript" in body


def test_session_path_and_numbering(tmp_path: Path) -> None:
    meta = {"title": "Phil Lane", "event": "World Peace Gathering"}
    first = write_session(tmp_path, meta, "Body words here.")
    assert first == tmp_path / "sessions" / "world-peace-gathering" / "phil-lane.md"
    second = write_session(tmp_path, meta, "Other words here.")
    assert second.name == "phil-lane-2.md"
    assert session_path(tmp_path, meta).name == "phil-lane-3.md"
    misc = session_path(tmp_path, {"title": "Loose"})
    assert misc == tmp_path / "sessions" / "misc" / "loose.md"


def test_written_session_chunks_cleanly(tmp_path: Path) -> None:
    meta = SessionMeta(title="Cork", date="2025-07-10", event="WPG", source="docx-import")
    body = turns_to_markdown(
        [_Turn("We walk together or we do not walk at all.", "Phil Lane", 5.0)]
    )
    path = write_session(tmp_path, meta, body)
    source = path.relative_to(tmp_path).as_posix()
    chunks = chunk_text(path.read_text(encoding="utf-8"), source=source)
    assert len(chunks) == 1  # the bare "# Cork" title is no chunk of its own
    chunk = chunks[0]
    assert chunk.meta["kind"] == KIND_SESSION
    assert chunk.meta["origin"] == "docx-import"
    assert chunk.meta["chunk_speakers"] == "Phil Lane"
    assert chunk.meta["t_start"] == 5.0
    assert chunk.embedding_text().startswith("Cork — 2025-07-10 — WPG — Transcript\n")
