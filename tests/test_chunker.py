"""Tests for the markdown chunker and front-matter parsing."""

from __future__ import annotations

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
    assert chunk_text("# From Heading\n\nBody.", source="a/b.md")[0].title == "From Heading"
    assert chunk_text("Just body text.", source="a/plain_notes.txt")[0].title == "plain_notes"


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
