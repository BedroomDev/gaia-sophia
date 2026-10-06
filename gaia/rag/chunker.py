"""Markdown-aware chunking of knowledge documents.

Documents may carry a YAML front-matter block (``title``, ``date``, ``event``,
``speakers``, ``tags``).  The body is split on markdown headings first — the
heading path is kept in ``Chunk.meta["section"]`` — and each section is then
windowed by words with an overlap.  Speaker-labelled lines (``Name: text``),
as produced by transcript exports, are never split mid-line.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_SPEAKER_RE = re.compile(r"^\s{0,3}(?:\*\*)?([^\W\d_][\w .'’-]{0,40})(?:\*\*)?:\s+\S")
_FRONT_MATTER_END = {"---", "..."}


class Chunk(BaseModel):
    """A single embeddable slice of a knowledge document."""

    text: str
    index: int
    source: str
    title: str = ""
    meta: dict[str, Any] = Field(default_factory=dict)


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


def chunk_text(
    text: str,
    source: str,
    max_words: int = 400,
    overlap_words: int = 60,
) -> list[Chunk]:
    """Chunk ``text`` into overlapping, heading-scoped :class:`Chunk` objects.

    ``source`` is the document identifier (usually a path relative to the
    knowledge directory).  Empty chunks are never produced; an empty document
    yields an empty list.
    """
    meta, body = parse_front_matter(text)
    title = _resolve_title(meta, body, source)
    chunks: list[Chunk] = []
    for section, section_text in _split_sections(body):
        for piece in _split_section(section_text, max_words, overlap_words):
            piece = piece.strip()
            if not piece:
                continue
            chunk_meta = dict(meta)
            chunk_meta["section"] = section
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


def _split_section(section_text: str, max_words: int, overlap_words: int) -> list[str]:
    """Window one section, keeping speaker-labelled lines intact."""
    lines = section_text.splitlines()
    if len(section_text.split()) <= max_words:
        return [section_text]
    if any(_SPEAKER_RE.match(line) for line in lines):
        units = [line for line in lines if line.strip()]
        return _pack(units, max_words, overlap_words, "\n")
    return _pack(section_text.split(), max_words, overlap_words, " ")


def _pack(units: list[str], max_words: int, overlap_words: int, joiner: str) -> list[str]:
    """Greedily pack ``units`` into windows of ``max_words`` with an overlap."""
    if not units:
        return []
    counts = [max(len(unit.split()), 1) for unit in units]
    windows: list[str] = []
    start = 0
    total_units = len(units)
    while start < total_units:
        end = start
        words = 0
        while end < total_units and (end == start or words + counts[end] <= max_words):
            words += counts[end]
            end += 1
        windows.append(joiner.join(units[start:end]))
        if end >= total_units:
            break
        back = 0
        cursor = end
        while cursor > start + 1 and back + counts[cursor - 1] <= overlap_words:
            cursor -= 1
            back += counts[cursor]
        start = cursor
    return windows
