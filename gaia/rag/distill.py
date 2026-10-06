"""Map-reduce distillation of long transcripts.

A transcript of several hours is far beyond one prompt.  ``distill_long`` cuts
it into sections, asks the LLM for a short note per section (map), then folds
the notes into one distillation (reduce) — recursively, if the notes are
themselves too long.  The result is the markdown block that ``gaia-prep`` and
``gaia-transcribe`` write above the transcript.

Quotes are checked against the source: a "key statement" the model could not
have taken verbatim from the text is dropped.  Everything is best effort: no
key, too many failed sections or an unusable answer give ``None``, never an
exception.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from gaia.rag.llm import chat

logger = logging.getLogger(__name__)

#: Reduce works on at most this many words of notes at once.
REDUCE_MAX_WORDS = 6000

_QUOTES = "\"'`«»„“”‘’"
_WHITESPACE = re.compile(r"\s+")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_HEADING = re.compile(r"^\s*#{1,6}\s*(.*?)\s*$")

SYSTEM_PROMPT = (
    "You prepare spoken transcripts for a knowledge base. Be faithful to the text: "
    "never invent people, places or words that are not in it."
)

FINAL_FORMAT = """Answer with exactly these four markdown sections and nothing else:

## Summary
Roughly 150 words describing what is said and by whom.

## Themes
One line: 5 to 10 themes, comma separated.

## Key statements
5 to 10 short verbatim quotes from the transcript, one markdown list item each.

## People and places
One line: the people and places named, comma separated."""

SINGLE_PROMPT = """You are preparing a spoken transcript for a knowledge base.

Read the transcript. {format}

Transcript title: {title}

Transcript:
{text}
"""

MAP_PROMPT = """You are reading section {index} of {total} of a long spoken transcript.

Answer with exactly these four labelled parts and nothing else:

Note: about 80 words on what happens in this section and who speaks.
Themes: one line, comma separated.
Quotes: 3 to 5 short verbatim quotes from this section, one markdown list item each.
People and places: one line, the people and places named.

Transcript title: {title}

Section:
{text}
"""

REDUCE_PROMPT = """You are preparing a long spoken transcript for a knowledge base. \
Below are notes on its consecutive sections.

Merge them into one distillation. {format}

Only use quotes that appear in the notes, exactly as written there.

Transcript title: {title}

Notes:
{text}
"""

GROUP_PROMPT = """Below are notes on consecutive sections of a long spoken transcript.

Condense them into one shorter set of notes with the same four labelled parts and \
nothing else:

Note: about 150 words.
Themes: one line, comma separated.
Quotes: up to 8 of the best verbatim quotes from the notes, one markdown list item each.
People and places: one line.

Transcript title: {title}

Notes:
{text}
"""


# ------------------------------------------------------------------- sections


def split_sections(text: str, words: int = 6000) -> list[str]:
    """Cut ``text`` into sections of about ``words`` words, at line boundaries.

    Paragraph breaks and speaker lines are both line breaks, so a section
    never ends mid-line unless a single line is longer than ``words``.
    """
    limit = max(1, words)
    sections: list[str] = []
    current: list[str] = []
    count = 0

    def flush() -> None:
        nonlocal current, count
        block = "\n".join(current).strip()
        if block:
            sections.append(block)
        current, count = [], 0

    for line in text.split("\n"):
        size = len(line.split())
        if size > limit:  # one giant line: cut it by words
            flush()
            tokens = line.split()
            for start in range(0, len(tokens), limit):
                sections.append(" ".join(tokens[start : start + limit]))
            continue
        if count and count + size > limit:
            flush()
        current.append(line)
        count += size
    flush()
    return sections


# -------------------------------------------------------------- distillation


def distill_long(
    text: str,
    title: str,
    client: Any,
    *,
    api_key: str,
    model: str,
    section_words: int = 6000,
    concurrency: int = 4,
    single_max_words: int = 8000,
) -> str | None:
    """Distil a transcript into summary, themes, quotes, people and places.

    Returns the four-section markdown block, or ``None`` when no key is set,
    the model fails, or fewer than half of the map sections succeed.
    """
    if not api_key:
        logger.warning("no OPENROUTER key, skipping distillation")
        return None
    if not text.strip():
        return None

    def ask(prompt: str, max_tokens: int = 1500) -> str | None:
        return chat(client, api_key, model, prompt, system=SYSTEM_PROMPT, max_tokens=max_tokens)

    try:
        if len(text.split()) <= single_max_words:
            answer = ask(SINGLE_PROMPT.format(format=FINAL_FORMAT, title=title, text=text))
        else:
            answer = _map_reduce(text, title, ask, section_words, concurrency)
        if not answer:
            logger.warning("distillation failed for %r — writing it without", title)
            return None
        result = _assemble(answer, text)
        if result is None:
            logger.warning("unusable distillation for %r — writing it without", title)
        return result
    except Exception:
        logger.warning("distillation failed for %r — writing it without", title, exc_info=True)
        return None


def _map_reduce(
    text: str, title: str, ask: Any, section_words: int, concurrency: int
) -> str | None:
    sections = split_sections(text, section_words)
    total = len(sections)

    def map_one(item: tuple[int, str]) -> str | None:
        index, section = item
        return ask(
            MAP_PROMPT.format(index=index + 1, total=total, title=title, text=section),
            max_tokens=700,
        )

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        results = list(pool.map(map_one, enumerate(sections)))
    notes = [note for note in results if note]
    if len(notes) * 2 < total:
        logger.warning(
            "only %d of %d sections of %r could be summarised — giving up", len(notes), total, title
        )
        return None
    return _reduce(notes, title, ask)


def _reduce(notes: list[str], title: str, ask: Any) -> str | None:
    """Fold ``notes`` into the final answer, grouping first while they are too long."""
    while sum(len(note.split()) for note in notes) > REDUCE_MAX_WORDS and len(notes) > 1:
        groups = _group(notes, REDUCE_MAX_WORDS)
        if len(groups) >= len(notes):  # nothing to merge: avoid looping forever
            break
        condensed = [
            ask(GROUP_PROMPT.format(title=title, text="\n\n".join(group)), max_tokens=900)
            for group in groups
        ]
        # a failed group keeps its raw notes, so nothing is lost
        notes = [c or "\n\n".join(g) for c, g in zip(condensed, groups, strict=True)]
    return ask(
        REDUCE_PROMPT.format(format=FINAL_FORMAT, title=title, text="\n\n".join(notes)),
        max_tokens=1800,
    )


def _group(notes: list[str], max_words: int) -> list[list[str]]:
    """Pack consecutive notes into groups of at most ``max_words`` words (min. 2 each)."""
    groups: list[list[str]] = []
    current: list[str] = []
    count = 0
    for note in notes:
        size = len(note.split())
        if len(current) >= 2 and count + size > max_words:
            groups.append(current)
            current, count = [], 0
        current.append(note)
        count += size
    if current:
        groups.append(current)
    return groups


# -------------------------------------------------------------------- output


def _strip_quotes(text: str) -> str:
    return _WHITESPACE.sub(" ", text.translate({ord(c): None for c in _QUOTES})).lower().strip()


def _sections_of(answer: str) -> dict[str, list[str]]:
    """Split an answer into ``{lower-cased heading: lines}``."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in answer.splitlines():
        match = _HEADING.match(line)
        if match:
            current = match.group(1).strip().lower()
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line)
    return sections


def _assemble(answer: str, source: str) -> str | None:
    """Rebuild the four sections, keeping only quotes found verbatim in ``source``."""
    sections = _sections_of(answer)
    summary = " ".join(line.strip() for line in sections.get("summary", []) if line.strip())
    if not summary:
        return None
    themes = " ".join(line.strip() for line in sections.get("themes", []) if line.strip())
    people = " ".join(
        line.strip() for line in sections.get("people and places", []) if line.strip()
    )

    haystack = _strip_quotes(source)
    quotes: list[str] = []
    for line in sections.get("key statements", []):
        quote = _BULLET.sub("", line).strip()
        needle = _strip_quotes(quote)
        if needle and needle in haystack:
            quotes.append(quote.strip(_QUOTES + " "))
    if not quotes:
        logger.warning("no verbatim key statements survived the quote check")

    lines = ["## Summary", summary, "", "## Themes", themes, "", "## Key statements"]
    lines += [f'- "{quote}"' for quote in quotes]
    lines += ["", "## People and places", people]
    return "\n".join(lines).strip()
