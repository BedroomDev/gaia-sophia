"""Content comparison for transcripts: exact excerpts and near-duplicates.

Two transcripts of one recording rarely match byte for byte: one carries
timestamps and speaker labels, the other is a cleaned export, a third is a
re-cut with a few sentences changed.  :func:`comparable` reduces a transcript
to its lowercased words, :func:`is_contained` recognises an excerpt by its head
and tail, and :func:`shingles`/:func:`containment` measure how much of one
transcript reappears in another.  :class:`SessionTexts` keeps the comparable
text of every session file below ``knowledge/sessions`` at hand.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path

from gaia.rag.chunker import parse_front_matter

logger = logging.getLogger(__name__)

#: How much of a transcript's head and tail decides containment in another one.
EDGE_CHARS = 500

#: Words per shingle for the near-duplicate comparison.
SHINGLE_WORDS = 8

#: A needle with fewer shingles than this is too short to call a near-duplicate.
MIN_SHINGLES = 5

#: Folder below the knowledge dir that holds the session files.
SESSIONS_DIR = "sessions"

_ZERO_WIDTH = re.compile("[​‌‍⁠﻿]")
_WHITESPACE = re.compile(r"\s+")
_TIMESTAMP = re.compile(r"\[\d{1,2}:\d{2}:\d{2}\]")
_SPEAKER_PREFIX = re.compile(r"\*\*[^*\n]+?:\*\*")
_WORD = re.compile(r"\w+")
_TRANSCRIPT_LINE = re.compile(r"^## Transcript[ \t\r]*$", re.MULTILINE)


def normalise(text: str) -> str:
    """Collapse unicode whitespace quirks without touching any word."""
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH.sub("", text)
    return _WHITESPACE.sub(" ", text).strip()


def is_contained(needle_text: str, hay_text: str, edge_chars: int = EDGE_CHARS) -> bool:
    """Whether ``needle_text`` looks like an excerpt of ``hay_text``.

    Comparing the first and last ``edge_chars`` of the normalised, lowercased
    needle is enough to recognise a re-export of the same recording without
    paying for a full diff of tens of thousands of words.
    """
    needle = normalise(needle_text).lower()
    hay = normalise(hay_text).lower()
    if not needle or not hay:
        return False
    return needle[:edge_chars] in hay and needle[-edge_chars:] in hay


def comparable(text: str) -> str:
    """Reduce a transcript to its words: no timestamps, no speaker labels, no punctuation."""
    text = _SPEAKER_PREFIX.sub(" ", _TIMESTAMP.sub(" ", text))
    return " ".join(word.lower() for word in _WORD.findall(text))


def transcript_text(markdown: str) -> str:
    """The transcript of a session file: what follows ``## Transcript``, else the body."""
    match = _TRANSCRIPT_LINE.search(markdown)
    if match:
        return markdown[match.end() :]
    return parse_front_matter(markdown)[1]


def shingles(comparable_text: str, size: int = SHINGLE_WORDS) -> set[str]:
    """Every run of ``size`` consecutive words; empty when there are fewer words."""
    words = comparable_text.split()
    if len(words) < size:
        return set()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def containment(needle: set[str], hay: set[str]) -> float:
    """Share of ``needle``'s shingles found in ``hay`` (0.0 for a too short needle)."""
    if len(needle) < MIN_SHINGLES:
        return 0.0
    return len(needle & hay) / len(needle)


class SessionTexts:
    """Comparable transcripts of every session file below knowledge/sessions.

    Cached by (mtime, size): :meth:`refresh` only re-reads new and changed files.
    Call it before the first :meth:`find_duplicate`.
    """

    def __init__(self, knowledge_dir: Path | str) -> None:
        self.knowledge_dir = Path(knowledge_dir)
        self._files: dict[str, tuple[tuple[float, int], str, set[str]]] = {}
        self._added: dict[str, tuple[str, set[str]]] = {}

    def refresh(self) -> None:
        """Re-read new and changed session files, forget deleted ones."""
        sessions = self.knowledge_dir / SESSIONS_DIR
        seen: set[str] = set()
        if sessions.is_dir():
            for path in sorted(sessions.rglob("*.md")):
                relative = path.relative_to(sessions)
                if any(part.startswith(".") for part in relative.parts) or not path.is_file():
                    continue
                key = path.relative_to(self.knowledge_dir).as_posix()
                try:
                    stat = path.stat()
                    stamp = (stat.st_mtime, stat.st_size)
                    cached = self._files.get(key)
                    if cached is None or cached[0] != stamp:
                        text = comparable(transcript_text(path.read_text(encoding="utf-8")))
                        self._files[key] = (stamp, text, shingles(text))
                except (OSError, UnicodeDecodeError):
                    logger.warning("could not read session file %s", path, exc_info=True)
                    self._files.pop(key, None)
                    continue
                seen.add(key)
        for key in list(self._files):
            if key not in seen:
                del self._files[key]

    def add(self, key: str, comparable_text: str) -> None:
        """Remember a text that is only about to be written in this round."""
        self._added[key] = (comparable_text, shingles(comparable_text))

    def _entries(self) -> list[tuple[str, str, set[str]]]:
        entries = [(key, text, grams) for key, (_, text, grams) in self._files.items()]
        entries += [
            (key, text, grams)
            for key, (text, grams) in self._added.items()
            if key not in self._files
        ]
        return entries

    def find_duplicate(
        self, comparable_text: str, threshold: float, *, exclude: str = ""
    ) -> tuple[str, float] | None:
        """``(key, score)`` of the session that already holds ``comparable_text``, or ``None``.

        An exact excerpt (:func:`is_contained`) wins with ``1.0``; otherwise the
        highest shingle :func:`containment` of at least ``threshold`` is returned.
        """
        entries = [entry for entry in self._entries() if entry[0] != exclude]
        for key, text, _ in entries:
            if is_contained(comparable_text, text):
                return key, 1.0
        needle = shingles(comparable_text)
        best: tuple[str, float] | None = None
        for key, _, grams in entries:
            score = containment(needle, grams)
            if score >= threshold and (best is None or score > best[1]):
                best = (key, score)
        return best
