"""Tests for the markdown chunker and front-matter parsing."""

from __future__ import annotations

import pytest

from gaia.rag.chunker import Chunk, chunk_text, parse_front_matter

DOC = """---
title: Water Carries
date: 2025-07-19
speakers: [Mira, Jonas]
tags: [water, fire]
---

# Water Carries

Intro paragraph about the tide.

## The Two Elements

Mira: Water carries what happened onward.
Jonas: And fire remembers it.

### Deeper

Amara: Grief is water when it moves through you.
"""


def test_parse_front_matter_returns_mapping_and_body() -> None:
    meta, body = parse_front_matter(DOC)
    assert meta["title"] == "Water Carries"
    assert meta["speakers"] == ["Mira", "Jonas"]
    assert body.startswith("# Water Carries")
    assert "---" not in body


def test_parse_front_matter_without_block_is_untouched() -> None:
    text = "# Just a heading\n\nBody."
    assert parse_front_matter(text) == ({}, text)


def test_parse_front_matter_tolerates_broken_yaml() -> None:
    text = "---\ntitle: [unclosed\n---\n\nBody."
    meta, body = parse_front_matter(text)
    assert meta == {}
    assert body == text


def test_parse_front_matter_tolerates_unterminated_block() -> None:
    text = "---\ntitle: Nope\n\nBody without a closing fence."
    meta, body = parse_front_matter(text)
    assert meta == {}
    assert body == text


def test_chunk_text_keeps_heading_path_in_section_meta() -> None:
    chunks = chunk_text(DOC, source="samples/water.md")
    sections = [chunk.meta["section"] for chunk in chunks]
    assert "Water Carries" in sections
    assert "Water Carries > The Two Elements" in sections
    assert "Water Carries > The Two Elements > Deeper" in sections


def test_chunk_text_carries_front_matter_and_title() -> None:
    chunks = chunk_text(DOC, source="samples/water.md")
    assert chunks
    assert all(isinstance(chunk, Chunk) for chunk in chunks)
    assert all(chunk.title == "Water Carries" for chunk in chunks)
    assert all(chunk.source == "samples/water.md" for chunk in chunks)
    assert all(str(chunk.meta["date"]) == "2025-07-19" for chunk in chunks)
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))


def test_title_falls_back_to_first_heading_then_stem() -> None:
    # Bodies need at least five words now — shorter sections are title stubs.
    body = "Body text long enough to count."
    assert chunk_text(f"# From Heading\n\n{body}", source="a/b.md")[0].title == "From Heading"
    assert chunk_text(body, source="a/plain_notes.txt")[0].title == "plain_notes"


def test_chunk_text_never_yields_empty_chunks() -> None:
    assert chunk_text("", source="empty.md") == []
    assert chunk_text("\n\n   \n", source="blank.md") == []
    assert all(chunk.text.strip() for chunk in chunk_text(DOC, source="d.md"))


def test_long_section_is_windowed_with_overlap() -> None:
    body = "# Long\n\n" + " ".join(f"word{i}" for i in range(300))
    chunks = chunk_text(body, source="long.md", max_words=100, overlap_words=20)
    assert len(chunks) > 1
    assert all(len(chunk.text.split()) <= 100 for chunk in chunks)
    tail = chunks[0].text.split()[-20:]
    assert tail == chunks[1].text.split()[:20]


def test_speaker_lines_stay_intact_when_splitting() -> None:
    lines = [f"Speaker{i % 3}: " + " ".join(f"t{i}w{j}" for j in range(20)) for i in range(12)]
    body = "# Transcript\n\n" + "\n".join(lines)
    chunks = chunk_text(body, source="talk.md", max_words=60, overlap_words=20)
    assert len(chunks) > 1
    for line in lines:
        assert any(line in chunk.text for chunk in chunks)
    for chunk in chunks:
        for line in chunk.text.splitlines():
            assert line.startswith("Speaker") or line.startswith("#")


SESSION = """---
title: Phil Lane in Cork
date: 2025-07-10
event: World Peace Gathering
source: transcribe:scribe
speakers: Phil Lane, Mira
---

# Phil Lane in Cork

## Summary

A gathering in Cork about peace, the elders and the future of the land.

## Transcript

[00:01:05] **Phil Lane:** We walk together or we do not walk at all.

[00:01:12] **Mira:** And the land remembers every step we take on it.

[01:02:03] **Phil Lane**: The elders told us this long ago, in many tongues.
"""


def test_title_stub_sections_produce_no_chunk() -> None:
    chunks = chunk_text(SESSION, source="sessions/world-peace-gathering/phil.md")
    sections = [chunk.meta["section"] for chunk in chunks]
    assert "Phil Lane in Cork" not in sections
    assert all(chunk.text.strip() != "# Phil Lane in Cork" for chunk in chunks)
    stub = "# Only A Title\n\n## Empty\n\nfour words only here\n"
    assert chunk_text(stub, source="stub.md") == []


def test_chunk_meta_is_normalised() -> None:
    chunks = chunk_text(SESSION, source="sessions/world-peace-gathering/phil.md")
    meta = chunks[0].meta
    assert meta["kind"] == "session"
    assert meta["origin"] == "transcribe:scribe"
    assert "source" not in meta
    assert meta["date"] == "2025-07-10"
    assert meta["speakers"] == ["Phil Lane", "Mira"]


def test_distilled_sections_are_flagged() -> None:
    chunks = chunk_text(SESSION, source="sessions/world-peace-gathering/phil.md")
    by_leaf = {chunk.meta["section"].rsplit(" > ", 1)[-1]: chunk for chunk in chunks}
    assert by_leaf["Summary"].meta["distilled"] is True
    assert by_leaf["Transcript"].meta["distilled"] is False


def test_transcript_chunk_has_speakers_and_start_time() -> None:
    chunks = chunk_text(SESSION, source="sessions/world-peace-gathering/phil.md")
    transcript = next(c for c in chunks if c.meta["section"].endswith("Transcript"))
    assert transcript.meta["chunk_speakers"] == "Phil Lane, Mira"
    assert transcript.meta["t_start"] == pytest.approx(65.0)
    summary = next(c for c in chunks if c.meta["section"].endswith("Summary"))
    assert summary.meta["chunk_speakers"] == ""
    assert "t_start" not in summary.meta


@pytest.mark.parametrize(
    "line",
    [
        "Mira: hello there",
        "**Mira:** hello there",
        "**Mira**: hello there",
        "[01:05] **Mira:** hello there",
        "[00:01:05] Mira: hello there",
        "[1:00:05] **Mira**: hello there",
    ],
)
def test_speaker_line_formats_are_recognised(line: str) -> None:
    chunks = chunk_text(f"# T\n\n{line} and some more words", source="t.md")
    assert chunks[0].meta["chunk_speakers"] == "Mira"


def test_chunk_speakers_are_capped_at_eight() -> None:
    body = "\n".join(f"Person{chr(65 + i)}: says a few words here" for i in range(12))
    chunk = chunk_text(f"# Many\n\n{body}", source="many.md")[0]
    assert chunk.meta["chunk_speakers"].split(", ") == [f"Person{chr(65 + i)}" for i in range(8)]


def test_timestamped_lines_are_kept_whole_when_splitting() -> None:
    lines = [f"[00:{i:02d}:00] " + " ".join(f"t{i}w{j}" for j in range(20)) for i in range(12)]
    chunks = chunk_text("# T\n\n" + "\n".join(lines), source="t.md", max_words=60, overlap_words=0)
    assert len(chunks) > 1
    for line in lines:
        assert any(line in chunk.text for chunk in chunks)
    assert chunks[0].meta["t_start"] == 0.0
    assert chunks[1].meta["t_start"] == 120.0


def test_tiny_tail_window_is_folded_into_previous() -> None:
    body = "# Long\n\n" + " ".join(f"word{i}" for i in range(110))
    chunks = chunk_text(body, source="long.md", max_words=100, overlap_words=20)
    assert len(chunks) == 1
    assert chunks[0].text.split()[-1] == "word109"


def test_embedding_text_prefixes_context_header() -> None:
    chunks = chunk_text(SESSION, source="sessions/world-peace-gathering/phil.md")
    transcript = next(c for c in chunks if c.meta["section"].endswith("Transcript"))
    header, text = transcript.embedding_text().split("\n", 1)
    assert header == "Phil Lane in Cork — 2025-07-10 — World Peace Gathering — Transcript"
    assert text == transcript.text


def test_embedding_text_drops_empty_parts() -> None:
    chunk = Chunk(text="Body.", index=0, source="x.md", title="X", meta={"section": ""})
    assert chunk.embedding_text() == "X\nBody."
    assert Chunk(text="Body.", index=0, source="x.md").embedding_text() == "Body."


def _monologue(words: int) -> str:
    sentences = []
    for i in range(0, words, 10):
        sentences.append(" ".join(f"m{j}" for j in range(i, min(i + 10, words))) + ".")
    return " ".join(sentences)


def test_overlong_speaker_line_is_split_and_keeps_its_speaker() -> None:
    text = "# Talk\n\n## Transcript\n\n[00:00:05] **Phil Lane:** " + _monologue(2000) + "\n"
    chunks = chunk_text(text, source="sessions/x/talk.md", max_words=400, overlap_words=60)
    transcript = [c for c in chunks if c.meta["section"].endswith("Transcript")]
    assert len(transcript) >= 5
    for chunk in chunks:
        assert len(chunk.text.split()) < 400 + 60 + 25
        body = [line for line in chunk.text.splitlines() if not line.startswith("#")]
        assert " ".join(body).strip(), "a chunk made of a heading only"
        assert chunk.meta["chunk_speakers"] == "Phil Lane"
    words = " ".join(c.text for c in transcript).split()
    assert all(f"m{j}." in words or f"m{j}" in words for j in range(2000))
    assert transcript[0].text.startswith("## Transcript\n[00:00:05] **Phil Lane:** m0")
    assert sum(c.text.count("**Phil Lane:**") for c in transcript) == 1
    assert transcript[0].meta["t_start"] == 5.0
    assert "t_start" not in transcript[1].meta
    # cut at sentence ends: every piece ends with a full stop
    assert all(c.text.endswith(".") for c in transcript)


def test_mixed_section_with_one_overlong_line_stays_in_order() -> None:
    lines = [
        "[00:00:01] **Mira:** a short opening line from Mira.",
        "[00:00:09] **Phil Lane:** " + _monologue(900),
        "[00:10:00] **Mira:** a short closing line from Mira.",
    ]
    text = "## Transcript\n\n" + "\n".join(lines)
    chunks = chunk_text(text, source="t.md", max_words=200, overlap_words=0)
    joined = " ".join(c.text for c in chunks)
    order = [joined.index(m) for m in ("opening", "m0 ", "m450 ", "m899.", "closing")]
    assert order == sorted(order)
    assert chunks[0].meta["chunk_speakers"] == "Mira"
    assert chunks[0].meta["t_start"] == 1.0
    assert chunks[1].meta["chunk_speakers"] == "Phil Lane"
    assert chunks[1].meta["t_start"] == 9.0
    assert chunks[-1].meta["chunk_speakers"] == "Phil Lane, Mira"
    assert chunks[-1].meta["t_start"] == 600.0
    assert all(len(c.text.split()) <= 200 + 25 for c in chunks)


def test_defaults_fill_only_missing_or_empty_front_matter() -> None:
    text = "---\ntitle: Own Title\nevent: ''\nlocation: Forest\nspeakers: []\n---\n\n" + (
        "# Heading\n\nBody text long enough to count here."
    )
    defaults = {
        "title": "Folder Title",
        "event": "up-games",
        "location": "Lake",
        "speakers": ["Mira"],
        "language": "en",
    }
    chunk = chunk_text(text, source="sessions/up-games/a.md", defaults=defaults)[0]
    assert chunk.title == "Own Title"
    assert chunk.meta["event"] == "up-games"
    assert chunk.meta["location"] == "Forest"
    assert chunk.meta["speakers"] == ["Mira"]
    assert chunk.meta["language"] == "en"
    assert "title" not in chunk.meta or chunk.meta["title"] == "Own Title"

    bare = chunk_text("Body text long enough to count.", source="x/plain.md", defaults=defaults)
    assert bare[0].title == "plain"
