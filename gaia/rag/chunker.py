"""Markdown-aware chunking of knowledge documents.

Documents may carry a YAML front-matter block (see :mod:`gaia.rag.schema`).
The body is split on markdown headings first — the heading path is kept in
``Chunk.meta["section"]`` — and each section is then windowed by words with an
overlap.  Speaker-labelled lines (``Name: text``, ``**Name:** text``, optionally
preceded by a ``[hh:mm:ss]`` timestamp), as produced by transcript exports, are
never split mid-line.  Sections whose body is only a few words (title stubs)
produce no chunk, and a tiny trailing window is folded into the one before.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from gaia.rag.schema import DISTILLED_SECTIONS, normalise_meta, parse_timestamp

logger = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_TS = r"\[(?P<ts>(?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d+)?)\]"
_NAME = r"[^\W\d_][\w .'’-]{0,40}"
#: ``Name:``, ``**Name:**`` or ``**Name**:``, optionally after ``[mm:ss]``/``[hh:mm:ss]``.
_SPEAKER_RE = re.compile(
    rf"^\s{{0,3}}(?:{_TS}\s*)?"
    rf"(?:\*\*(?P<bold>{_NAME})(?::\*\*|\*\*:)|(?P<plain>{_NAME}):)\s+\S"
)
#: A line that starts with a ``[mm:ss]``/``[hh:mm:ss]`` timestamp.
_TIMESTAMP_LINE_RE = re.compile(rf"^\s{{0,3}}{_TS}")
#: Sections with fewer body words than this (headings not counted) are stubs.
MIN_SECTION_WORDS = 5
#: A trailing window with fewer new words than this joins the previous one.
MIN_TAIL_WORDS = 25
#: At most this many distinct speakers are listed per chunk.
MAX_CHUNK_SPEAKERS = 8
_FRONT_MATTER_END = {"---", "..."}


class Chunk(BaseModel):
    """A single embeddable slice of a knowledge document."""

    text: str
    index: int
    source: str
    title: str = ""
    meta: dict[str, Any] = Field(default_factory=dict)

    def embedding_text(self) -> str:
        """Text to embed: a ``title — date — event — section`` header plus the text."""
        section = str(self.meta.get("section") or "")
        leaf = section.rsplit(" > ", 1)[-1] if section else ""
        parts = [self.title, self.meta.get("date"), self.meta.get("event"), leaf]
        header = " — ".join(str(part).strip() for part in parts if part and str(part).strip())
        return f"{header}\n{self.text}" if header else self.text


def parse_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Split a leading YAML ``---`` block off ``text``.

    Tolerant: a missing, unterminated, malformed or non-mapping block simply
    yields an empty mapping and the untouched text.
    """
    if not text:
        return {}, text
    stripped = text.lstrip("﻿")
    lines = stripped.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    for i in range(1, len(lines)):
        if lines[i].strip() not in _FRONT_MATTER_END:
            continue
        try:
            meta = yaml.safe_load("\n".join(lines[1:i]))
        except yaml.YAMLError:
            logger.warning("malformed front matter, ignoring it")
            return {}, text
        if not isinstance(meta, dict):
            return {}, text
        return meta, "\n".join(lines[i + 1 :]).lstrip("\n")
    logger.debug("unterminated front matter, treating document as plain text")
    return {}, text


def with_defaults(front: Mapping[str, Any], defaults: Mapping[str, Any] | None) -> dict[str, Any]:
    """Fill ``front``'s missing or empty values from ``defaults`` (never ``title``).

    A front-matter value counts as empty when it is ``None``, ``""`` or ``[]``;
    every other value, including ``False`` and ``0``, wins over the default.
    """
    merged = dict(front or {})
    for key, value in dict(defaults or {}).items():
        if key == "title":
            continue
        current = merged.get(key)
        if current is None or current == "" or current == []:
            merged[key] = value
    return merged


def chunk_text(
    text: str,
    source: str,
    max_words: int = 400,
    overlap_words: int = 60,
    *,
    defaults: Mapping[str, Any] | None = None,
) -> list[Chunk]:
    """Chunk ``text`` into overlapping, heading-scoped :class:`Chunk` objects.

    ``source`` is the document identifier (usually a path relative to the
    knowledge directory).  ``defaults`` (folder ``_meta.yaml`` values) fill
    front-matter keys that are missing or empty; the title still comes from
    the file alone.  Empty chunks are never produced; an empty document
    yields an empty list.
    """
    front, body = parse_front_matter(text)
    title = _resolve_title(front, body, source)
    meta = normalise_meta(with_defaults(front, defaults), source)
    chunks: list[Chunk] = []
    for section, section_text in _split_sections(body):
        if _body_words(section_text) < MIN_SECTION_WORDS:
            continue
        leaf = section.rsplit(" > ", 1)[-1].strip().casefold()
        distilled = any(leaf.startswith(name.casefold()) for name in DISTILLED_SECTIONS)
        for piece, speakers, t_start in _split_section(section_text, max_words, overlap_words):
            piece = piece.strip()
            if not piece:
                continue
            chunk_meta = dict(meta)
            chunk_meta["section"] = section
            chunk_meta["distilled"] = distilled
            chunk_meta["chunk_speakers"] = ", ".join(speakers)
            if t_start is not None:
                chunk_meta["t_start"] = t_start
            chunks.append(
                Chunk(
                    text=piece,
                    index=len(chunks),
                    source=source,
                    title=title,
                    meta=chunk_meta,
                )
            )
    return chunks


def _resolve_title(meta: dict[str, Any], body: str, source: str) -> str:
    """Front-matter title, else the first heading, else the file stem."""
    raw = meta.get("title")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    for line in body.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            return match.group(2).strip()
    return Path(source).stem


def _body_words(section_text: str) -> int:
    """Count the words of a section, ignoring its heading lines."""
    return sum(
        len(line.split()) for line in section_text.splitlines() if not _HEADING_RE.match(line)
    )


def _speakers(text: str) -> list[str]:
    """Distinct speaker names of ``text`` in order of appearance (at most 8)."""
    names: list[str] = []
    for line in text.splitlines():
        match = _SPEAKER_RE.match(line)
        if not match:
            continue
        name = (match.group("bold") or match.group("plain") or "").strip()
        if name and name not in names:
            names.append(name)
            if len(names) >= MAX_CHUNK_SPEAKERS:
                break
    return names


def _first_timestamp(text: str) -> float | None:
    """Seconds of the first ``[mm:ss]``/``[hh:mm:ss]`` line timestamp in ``text``."""
    for line in text.splitlines():
        match = _TIMESTAMP_LINE_RE.match(line)
        if match:
            seconds = parse_timestamp(match.group("ts"))
            if seconds is not None:
                return seconds
    return None


def _is_line_unit(line: str) -> bool:
    """Speaker-labelled or timestamped lines are packed whole (unless overlong)."""
    return bool(_SPEAKER_RE.match(line) or _TIMESTAMP_LINE_RE.match(line))


def _split_sections(body: str) -> list[tuple[str, str]]:
    """Return ``(heading path, section text)`` pairs, in document order."""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    path = ""
    current: list[str] = []

    def flush() -> None:
        text = "\n".join(current).strip()
        if text:
            sections.append((path, text))

    for line in body.splitlines():
        match = _HEADING_RE.match(line)
        if not match:
            current.append(line)
            continue
        flush()
        level = len(match.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, match.group(2).strip()))
        path = " > ".join(heading for _, heading in stack)
        current = [line]
    flush()
    return sections


@dataclass(slots=True)
class _Unit:
    """One unsplittable packing unit: a word, a (piece of a) line or a heading."""

    text: str
    speaker: str = ""
    t_start: float | None = None
    heading: bool = False

    @property
    def words(self) -> int:
        return max(len(self.text.split()), 1)


#: ``(text, speakers, t_start)`` of one chunk-to-be.
_Window = tuple[str, list[str], float | None]

_SENTENCE_END_RE = re.compile(r"[.?!…][\"'”’)\]]*$")


def _split_section(section_text: str, max_words: int, overlap_words: int) -> list[_Window]:
    """Window one section, keeping speaker-labelled lines intact where possible.

    A line longer than ``max_words`` (a long monologue) is cut into pieces at
    sentence ends, else hard; its ``[hh:mm:ss] **Name:**`` prefix stays on the
    first piece only.  Every piece keeps the line's speaker for
    ``chunk_speakers``; ``t_start`` is only known where the timestamp itself
    lands, so a window made solely of continuation pieces carries none.
    """
    lines = section_text.splitlines()
    if len(section_text.split()) <= max_words:
        return [(section_text, _speakers(section_text), _first_timestamp(section_text))]
    if any(_is_line_unit(line) for line in lines):
        units: list[_Unit] = []
        for line in lines:
            if not line.strip():
                continue
            if _HEADING_RE.match(line):
                units.append(_Unit(line, heading=True))
                continue
            names = _speakers(line)
            t_start = _first_timestamp(line)
            for number, piece in enumerate(_split_long(line, max_words)):
                units.append(
                    _Unit(
                        piece,
                        speaker=names[0] if names else "",
                        t_start=t_start if number == 0 else None,
                    )
                )
        joiner = "\n"
    else:
        units = [_Unit(word) for word in section_text.split()]
        joiner = " "
    windows: list[_Window] = []
    for first, last in _pack(units, max_words, overlap_words):
        chosen = units[first:last]
        speakers: list[str] = []
        for unit in chosen:
            if unit.speaker and unit.speaker not in speakers:
                speakers.append(unit.speaker)
        t_start = next((unit.t_start for unit in chosen if unit.t_start is not None), None)
        text = joiner.join(unit.text for unit in chosen)
        windows.append((text, speakers[:MAX_CHUNK_SPEAKERS], t_start))
    return windows


def _split_long(line: str, max_words: int) -> list[str]:
    """Cut ``line`` into pieces of at most ``max_words`` words, at sentence ends if possible."""
    words = line.split()
    if len(words) <= max_words:
        return [line]
    pieces: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        if end < len(words):
            floor = start + max(max_words // 2, 1)
            for cut in range(end, floor - 1, -1):
                if _SENTENCE_END_RE.search(words[cut - 1]):
                    end = cut
                    break
        pieces.append(" ".join(words[start:end]))
        start = end
    return pieces


def _pack(units: list[_Unit], max_words: int, overlap_words: int) -> list[tuple[int, int]]:
    """Greedily pack ``units`` into ``(start, end)`` windows of ``max_words`` with an overlap.

    A window never consists of headings alone: the unit after a heading always
    joins it, even when that overshoots ``max_words`` by the heading's words.
    A final window that adds fewer than :data:`MIN_TAIL_WORDS` new words is
    folded into the window before it instead of standing alone.
    """
    if not units:
        return []
    counts = [unit.words for unit in units]
    ranges: list[tuple[int, int]] = []
    start = 0
    total_units = len(units)
    while start < total_units:
        end = start
        words = 0
        while end < total_units and (
            end == start
            or words + counts[end] <= max_words
            or all(unit.heading for unit in units[start:end])
        ):
            words += counts[end]
            end += 1
        ranges.append((start, end))
        if end >= total_units:
            break
        back = 0
        cursor = end
        while cursor > start + 1 and back + counts[cursor - 1] <= overlap_words:
            cursor -= 1
            back += counts[cursor]
        start = cursor
    if len(ranges) > 1:
        previous_start, previous_end = ranges[-2]
        _, last_end = ranges[-1]
        if sum(counts[previous_end:last_end]) < MIN_TAIL_WORDS:
            ranges[-2:] = [(previous_start, last_end)]
    return ranges
