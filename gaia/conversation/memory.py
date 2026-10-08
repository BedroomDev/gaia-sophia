"""How remembered fragments become Gaia's own memory, in her own voice.

Pure helpers, no I/O. The brain hands search results in and gets back what
she carries into a turn (:func:`memory_block`), the line the Thoughts stream
shows (:func:`memory_thought`) and the few words that keep her from falling
silent while a tool runs (:func:`pick_bridge`), whether she reaches into memory,
changes the room or reads beyond herself.

Results are the dicts :func:`gaia.services.knowledge_search` returns (``text``,
``title``, ``source`` plus ``date``, ``event``, ``location``, ``speakers`` …);
objects with the same attributes work too. Missing details are simply left out.
"""

from __future__ import annotations

import random
import re
from collections import deque
from collections.abc import Iterable
from datetime import date, datetime
from typing import Any

#: What she says while she reaches into her memory. Neutral holding lines: they
#: never promise that a memory is coming, since nothing may come.
MEMORY_BRIDGES: tuple[str, ...] = (
    "Mm - stay with me a moment.",
    "Give me a breath with that.",
    "Mm - let me sit with that a moment.",
    "Stay with me - I am listening inward.",
    "Mm - that asks for a breath.",
    "Give me a moment with that -",
    "Mm - I want to feel into that.",
)

#: What she says while the room changes.
GESTURE_BRIDGES: tuple[str, ...] = (
    "Let the room move with us -",
    "Feel the light change -",
    "Mm - let me meet that with light.",
    "The room wants to shift -",
)

#: Tools that change the room rather than reach into memory.
GESTURE_TOOLS = frozenset({"set_scene", "set_sphere", "display"})

#: What she says while she reads beyond her own memory.
READING_BRIDGES: tuple[str, ...] = (
    "Mm - let me look out into the wider world a moment.",
    "Give me a breath - there is more to this than I carry.",
    "Stay with me - I am reaching beyond my own memory.",
    "Mm - let me take that in from further away.",
)

#: Tools that read the wider world rather than her own memory.
READING_TOOLS = frozenset({"read_about", "read_later", "web_search", "web_research"})

#: A bridge line is not repeated within this many of the last ones.
BRIDGE_WINDOW = 4

#: The Thoughts line when nothing came back.
NOTHING_PRESENT = "Nothing of that is present to me right now."

#: Longest excerpt in a Thoughts line.
THOUGHT_EXCERPT_CHARS = 160

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+")
_TIMESTAMP = re.compile(r"\[\d{1,2}:\d{2}(?::\d{2})?\]\s*")
_DECORATION = re.compile(r"[*#>`]+")
_WORD = re.compile(r"\w+", re.UNICODE)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "you", "your", "was", "were", "what", "who", "when", "where",
        "how", "that", "this", "with", "about", "from", "have", "has", "had", "did", "does",
        "are", "can", "remember", "tell", "der", "die", "das", "und", "ich", "ein",
        "eine", "wer", "wie", "mit", "von", "erinnerst", "dich",
    }
)  # fmt: skip


# ------------------------------------------------------------------ passages


def _clean(text: str) -> str:
    """Strip timestamps and markdown decoration, collapse whitespace."""
    text = _TIMESTAMP.sub("", text or "")
    text = _DECORATION.sub("", text)
    return " ".join(text.split())


def _terms(text: str) -> set[str]:
    return {
        token
        for token in _WORD.findall(text.lower())
        if len(token) >= 3 and token not in _STOPWORDS
    }


def _cut(text: str, max_chars: int) -> str:
    """Cap ``text`` at ``max_chars`` on a word boundary, marking the cut."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    cut = text[: max(1, max_chars - 1)]
    space = cut.rfind(" ")
    if space > max_chars // 2:
        cut = cut[:space]
    return cut.rstrip(" ,;:-–—") + "…"


def best_passage(text: str, query: str, max_chars: int) -> str:
    """The run of sentences that touches the most distinct query terms.

    Windows of consecutive sentences no longer than ``max_chars`` are scored by
    how many distinct query terms they contain; ties go to the earlier one. If
    no term appears at all, the passage is the beginning of the text.
    """
    clean = _clean(text)
    if not clean or max_chars <= 0:
        return ""
    if len(clean) <= max_chars:
        return clean
    sentences = [s for s in _SENTENCE_SPLIT.split(clean) if s]
    wanted = _terms(query)
    best_start, best_score = 0, 0
    if wanted:
        for start in range(len(sentences)):
            found: set[str] = set()
            used = 0
            for sentence in sentences[start:]:
                extra = len(sentence) + (1 if used else 0)
                if used and used + extra > max_chars:
                    break
                used += extra
                found |= _terms(sentence) & wanted
            if len(found) > best_score:
                best_start, best_score = start, len(found)
    window: list[str] = []
    used = 0
    for sentence in sentences[best_start:]:
        extra = len(sentence) + (1 if used else 0)
        if used and used + extra > max_chars:
            break
        window.append(sentence)
        used += extra
    return _cut(" ".join(window), max_chars)


# ------------------------------------------------------------------ labels


def _field(result: Any, name: str) -> Any:
    if isinstance(result, dict):
        value = result.get(name)
        if value in (None, "") and isinstance(result.get("meta"), dict):
            value = result["meta"].get(name)
        return value
    value = getattr(result, name, None)
    if value in (None, ""):
        meta = getattr(result, "meta", None)
        if isinstance(meta, dict):
            value = meta.get(name)
    return value


def _text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _when(value: Any) -> str:
    """``2025-07-10`` → ``July 10, 2025``; anything unparsable stays as it is."""
    if isinstance(value, datetime):
        value = value.date()
    if isinstance(value, date):
        day = value
    else:
        raw = _text(value)
        if not raw:
            return ""
        try:
            day = date.fromisoformat(raw[:10])
        except ValueError:
            return raw
    return f"{day:%B} {day.day}, {day.year}"


def _names(value: Any, limit: int = 4) -> str:
    if isinstance(value, list | tuple | set):
        names = [_text(item) for item in value]
    else:
        names = [_text(item) for item in str(value or "").split(",")]
    names = [name for name in names if name]
    if len(names) > limit:
        names = names[:limit]
    return ", ".join(names)


def memory_label(result: Any) -> str:
    """``July 10, 2025 · Cork · UP Games · Anna, Ben`` — or the title, if that is all."""
    parts = [
        _when(_field(result, "date")),
        _text(_field(result, "location")),
        _text(_field(result, "event")),
        _names(_field(result, "speakers")),
    ]
    label = " · ".join(part for part in parts if part)
    if label:
        return label
    return _text(_field(result, "title")) or _text(_field(result, "source"))


# ------------------------------------------------------------------ public


def memory_block(results: Iterable[Any], query: str, max_chars: int) -> str:
    """What rises in her for ``query``: one labelled passage per result.

    Each line reads ``[July 10, 2025 · Cork · UP Games · Anna] passage``; the
    whole block stays within ``max_chars``. No results, no block.
    """
    found = [result for result in results if _clean(_text(_field(result, "text")))]
    if not found or max_chars <= 0:
        return ""
    share = max_chars // len(found)
    lines: list[str] = []
    used = 0
    for result in found:
        label = memory_label(result)
        prefix = f"[{label}] " if label else ""
        passage = best_passage(
            str(_field(result, "text") or ""), query, max(60, share - len(prefix))
        )
        if not passage:
            continue
        line = prefix + passage
        extra = len(line) + (1 if lines else 0)
        if lines and used + extra > max_chars:
            break
        lines.append(line)
        used += extra
    return "\n".join(lines)


def memory_thought(results: Iterable[Any]) -> str:
    """The Thoughts-stream line for what came back to her."""
    found = [result for result in results if result]
    if not found:
        return NOTHING_PRESENT
    top = found[0]
    label = memory_label(top) or "Something"
    excerpt = _cut(_clean(str(_field(top, "text") or "")), THOUGHT_EXCERPT_CHARS)
    if not excerpt:
        return f"{label} comes back to me."
    return f"{label} comes back to me — {excerpt}"


def pick_bridge(tool_name: str, recent: deque[str], rng: random.Random | None = None) -> str:
    """A few words for while ``tool_name`` runs, not one of the last four said.

    The chosen line is appended to ``recent``. When every line of the pool was
    said lately, the one said longest ago comes back first.
    """
    pool = (
        GESTURE_BRIDGES
        if tool_name in GESTURE_TOOLS
        else READING_BRIDGES
        if tool_name in READING_TOOLS
        else MEMORY_BRIDGES
    )
    last = list(recent)[-BRIDGE_WINDOW:]
    fresh = [line for line in pool if line not in last]
    if fresh:
        line = (rng or random).choice(fresh)
    else:
        line = min(pool, key=last.index)
    recent.append(line)
    return line
