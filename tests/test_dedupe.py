"""Tests for the shared transcript dedupe helpers."""

from __future__ import annotations

import os
from pathlib import Path

from gaia.rag.dedupe import (
    MIN_SHINGLES,
    SessionTexts,
    comparable,
    containment,
    shingles,
    transcript_text,
)


def _sentences(count: int, tag: str = "s") -> list[str]:
    return [
        f"Sentence {tag}{i} speaks of river stone{i} and the quiet{i} morning light."
        for i in range(count)
    ]


def _session(knowledge: Path, relative: str, transcript: str) -> Path:
    path = knowledge / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\ntitle: T\n---\n\n# T\n\n## Summary\nnot transcript\n\n"
        f"## Transcript\n\n{transcript}\n",
        encoding="utf-8",
    )
    return path


def test_comparable_drops_timestamps_speakers_and_punctuation() -> None:
    text = "[00:01:02] **Anna:** Hello, World! [1:02:03] **Ben Bo:** Yes."
    assert comparable(text) == "hello world yes"


def test_transcript_text_takes_what_follows_the_transcript_heading() -> None:
    markdown = "---\ntitle: X\n---\n\n# X\n\n## Summary\nshort\n\n## Transcript\n\nthe words\n"
    assert transcript_text(markdown).strip() == "the words"


def test_transcript_text_without_heading_is_the_body_after_front_matter() -> None:
    markdown = "---\ntitle: X\n---\n\n# X\n\nthe words\n"
    body = transcript_text(markdown)
    assert "title" not in body
    assert body.strip() == "# X\n\nthe words"


def test_shingles_counts_runs_of_words() -> None:
    ten = " ".join(f"w{i}" for i in range(10))
    grams = shingles(ten, 8)
    assert len(grams) == 3
    assert "w0 w1 w2 w3 w4 w5 w6 w7" in grams
    assert shingles("only three words", 8) == set()


def test_containment_numbers() -> None:
    text = " ".join(f"w{i}" for i in range(20))
    other = " ".join(f"x{i}" for i in range(20))
    assert containment(shingles(text), shingles(text)) == 1.0
    assert containment(shingles(text), shingles(other)) == 0.0
    short = shingles(" ".join(f"w{i}" for i in range(8 + MIN_SHINGLES - 2)))
    assert len(short) == MIN_SHINGLES - 1
    assert containment(short, shingles(text)) == 0.0


def test_find_duplicate_exact_excerpt_scores_one(tmp_path: Path) -> None:
    full = " ".join(_sentences(50))
    _session(tmp_path, "sessions/ev/full.md", full)
    texts = SessionTexts(tmp_path)
    texts.refresh()
    excerpt = comparable(" ".join(_sentences(50)[10:30]))
    assert texts.find_duplicate(excerpt, 0.8) == ("sessions/ev/full.md", 1.0)


def test_find_duplicate_near_duplicate_by_threshold(tmp_path: Path) -> None:
    original = _sentences(50)
    _session(tmp_path, "sessions/ev/talk.md", " ".join(original))
    changed = list(original)
    for i in range(0, 50, 5):  # replace every fifth sentence: 10 of 50
        changed[i] = f"Something else entirely number {i} about clouds and wind over hills."
    needle = comparable(" ".join(changed))
    texts = SessionTexts(tmp_path)
    texts.refresh()
    hit = texts.find_duplicate(needle, 0.6)
    assert hit is not None
    key, score = hit
    assert key == "sessions/ev/talk.md"
    assert 0.6 <= score < 0.95
    assert texts.find_duplicate(needle, 0.95) is None


def test_find_duplicate_80_percent_overlap(tmp_path: Path) -> None:
    original = _sentences(50)
    _session(tmp_path, "sessions/ev/talk.md", " ".join(original))
    # replace the last 10 sentences: no exact excerpt (the tail differs), 80 % overlap
    changed = original[:40] + _sentences(10, "z")
    needle = comparable(" ".join(changed))
    texts = SessionTexts(tmp_path)
    texts.refresh()
    hit = texts.find_duplicate(needle, 0.8)
    assert hit is not None and hit[0] == "sessions/ev/talk.md"
    assert hit[1] >= 0.8
    assert texts.find_duplicate(needle, 0.95) is None


def test_find_duplicate_honours_exclude(tmp_path: Path) -> None:
    full = " ".join(_sentences(30))
    _session(tmp_path, "sessions/ev/one.md", full)
    texts = SessionTexts(tmp_path)
    texts.refresh()
    needle = comparable(full)
    assert texts.find_duplicate(needle, 0.8) == ("sessions/ev/one.md", 1.0)
    assert texts.find_duplicate(needle, 0.8, exclude="sessions/ev/one.md") is None


def test_added_text_is_found(tmp_path: Path) -> None:
    texts = SessionTexts(tmp_path)
    texts.refresh()
    text = comparable(" ".join(_sentences(30)))
    assert texts.find_duplicate(text, 0.8) is None
    texts.add("sessions/ev/new.md", text)
    assert texts.find_duplicate(text, 0.8) == ("sessions/ev/new.md", 1.0)


def test_refresh_sees_new_and_changed_files(tmp_path: Path) -> None:
    first = " ".join(_sentences(30, "a"))
    second = " ".join(_sentences(30, "b"))
    third = " ".join(_sentences(30, "c"))
    path = _session(tmp_path, "sessions/ev/a.md", first)
    texts = SessionTexts(tmp_path)
    texts.refresh()
    assert texts.find_duplicate(comparable(second), 0.8) is None

    _session(tmp_path, "sessions/other/b.md", second)
    texts.refresh()
    assert texts.find_duplicate(comparable(second), 0.8) == ("sessions/other/b.md", 1.0)

    stamp = path.stat().st_mtime
    _session(tmp_path, "sessions/ev/a.md", third)
    os.utime(path, (stamp + 10, stamp + 10))
    texts.refresh()
    assert texts.find_duplicate(comparable(third), 0.8) == ("sessions/ev/a.md", 1.0)
    assert texts.find_duplicate(comparable(first), 0.8) is None


def test_refresh_skips_dot_paths_and_forgets_deleted_files(tmp_path: Path) -> None:
    text = " ".join(_sentences(30))
    _session(tmp_path, "sessions/.trash/old.md", text)
    path = _session(tmp_path, "sessions/ev/x.md", " ".join(_sentences(30, "x")))
    texts = SessionTexts(tmp_path)
    texts.refresh()
    assert texts.find_duplicate(comparable(text), 0.8) is None
    path.unlink()
    texts.refresh()
    assert texts.find_duplicate(comparable(" ".join(_sentences(30, "x"))), 0.8) is None
