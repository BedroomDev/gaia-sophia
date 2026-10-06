"""The overview: what Gaia carries, in brief (``knowledge/CURRENT.md``).

Three layers, each cheap to rebuild:

1. **Session digests** — one :class:`SessionDigest` per knowledge document,
   taken from its ``## Summary`` / ``## Themes`` / ``## People`` /
   ``## Places`` sections (older files: ``## People and places``, read as
   people).  The overview never distils: without a summary the first words
   stand in, and the run reports how many (``gaia-prep --distill-missing``
   or ``gaia-overview build --distill-missing`` fills them in the file).
   Cached in ``data/overview/sessions.json`` keyed by source and a hash of
   content plus folder defaults, so only changed files are read again.
2. **Index** — a deterministic count of events, speakers, people named,
   places and themes, written to ``knowledge/INDEX.md``.  Speakers (from
   front matter / ``_meta.yaml``) spoke; people from ``## People`` were only
   named and are never presented as present.
3. **CURRENT.md** — the whole in first person, at most ``overview_max_words``
   words.  With an OpenRouter key it is written hierarchically by the LLM (one
   paragraph per event, cached in ``data/overview/events.json`` as soon as
   it is paid for, then the whole); without one, or if that fails, a
   deterministic text is rendered.

Visitor conversations never enter the overview: they are skipped by kind and
by path.  The brain appends ``CURRENT.md`` to its system prompt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from gaia.rag.chunker import parse_front_matter
from gaia.rag.schema import (
    CONVERSATIONS_DIR,
    KIND_CONVERSATION,
    MISC_EVENT,
    SESSIONS_DIR,
    folder_defaults,
    normalise_meta,
)

logger = logging.getLogger(__name__)

CURRENT_FILE = "CURRENT.md"
INDEX_FILE = "INDEX.md"
#: Below ``data_dir``.
CACHE_DIR = "overview"
SESSIONS_CACHE = "sessions.json"
EVENTS_CACHE = "events.json"

#: Folders below the knowledge dir that never feed the overview.
SKIP_DIRS = {"raw", "inbox", "eval", CONVERSATIONS_DIR}
#: Top-level files that are not memories.
SKIP_FILES = {"README.md", CURRENT_FILE, INDEX_FILE}

#: Bump to invalidate the digest cache when digesting changes.
DIGEST_VERSION = "2"
#: Bump to invalidate the per-event paragraph cache when the prompt changes.
EVENT_PROMPT_VERSION = "4"

FALLBACK_SUMMARY_WORDS = 60
EVENT_BATCH = 30
#: More batches of older event-less sessions than this → one deterministic line.
EARLIER_LLM_BATCHES = 3
#: Label for documents that carry no event.
NO_EVENT = ""

MAX_PLACES = 12
MAX_VOICES = 15
MAX_THEMES = 12
MAX_RECENT = 3

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_TIMESTAMP = re.compile(r"^\s*\[\d{1,2}(?::\d{1,2}){1,2}(?:[.,]\d+)?\]\s*")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_SPLIT_LIST = re.compile(r"[,;]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
#: A summary sentence that talks about the document, not the gathering.
_META_GIST = re.compile(
    r"^\W*(?:this transcript|the transcript|this conversation|this recording|this interview|"
    r"this session|this document|the recording)\b",
    re.IGNORECASE,
)

#: Words the persona must never use about its own memory (QA guard on LLM text).
_FORBIDDEN = re.compile(
    r"\b(search(?:ed|ing)?|archives?|records?|database|knowledge base|digests?|transcripts?|"
    r"what i hold|according to|let me (?:see|check))\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------- model


class SessionDigest(BaseModel):
    """What one document contributes to the overview."""

    source: str
    title: str
    date: str = ""
    event: str = ""
    location: str = ""
    speakers: list[str] = Field(default_factory=list)
    summary: str = ""
    themes: list[str] = Field(default_factory=list)
    people: list[str] = Field(default_factory=list)
    places: list[str] = Field(default_factory=list)
    words: int = 0
    sha: str = ""


class OverviewReport(BaseModel):
    """Outcome of :func:`build_overview`."""

    sessions: int = 0
    reused: int = 0
    digested: int = 0
    #: Files distilled by ``--distill-missing`` in this run.
    distilled: int = 0
    #: Digests whose summary is only a stand-in (no ``## Summary`` in the file).
    without_summary: int = 0
    skipped_conversations: int = 0
    failed: list[str] = Field(default_factory=list)
    used_llm: bool = False
    current_words: int = 0
    current_path: str = ""
    index_path: str = ""


# ------------------------------------------------------------------- digests


def _effective_defaults(path: str | Path, knowledge_dir: str | Path) -> dict[str, str]:
    """``event``/``location`` the folder (and its ``_meta.yaml``) gives ``path``.

    Only for documents below ``sessions/``; empty values are dropped and the
    ``misc`` folder (event-less sessions) is no event.
    """
    path = Path(path)
    sessions_root = Path(knowledge_dir) / SESSIONS_DIR
    if sessions_root not in path.parents:
        return {}
    found = folder_defaults(path, sessions_root)
    defaults: dict[str, str] = {}
    for key in ("event", "location"):
        value = str(found.get(key) or "").strip()
        if value:
            defaults[key] = value
    if defaults.get("event") == MISC_EVENT:
        del defaults["event"]
    return defaults


def _sha(raw: bytes, defaults: Mapping[str, str] | None = None) -> str:
    """Hash of the file plus the folder defaults it is read with."""
    salt = json.dumps(dict(defaults or {}), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(DIGEST_VERSION.encode() + salt.encode() + raw).hexdigest()


def _sections(body: str) -> tuple[str, dict[str, list[str]]]:
    """Return the first H1 and ``{lower-cased heading: lines}`` of ``body``."""
    h1 = ""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in body.splitlines():
        match = _HEADING.match(line)
        if match:
            level, text = len(match.group(1)), match.group(2).strip()
            if level == 1:
                h1 = h1 or text
                current = None
            else:
                current = text.lower()
                sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line)
    return h1, sections


def _joined(lines: Iterable[str]) -> str:
    return " ".join(line.strip() for line in lines if line.strip())


def _split_items(lines: Iterable[str]) -> list[str]:
    """Comma/semicolon lists or bullets → distinct, trimmed items (order kept)."""
    items: list[str] = []
    seen: set[str] = set()
    for line in lines:
        line = _BULLET.sub("", line).strip()
        if not line:
            continue
        for part in _SPLIT_LIST.split(line):
            item = part.strip().strip(".").strip()
            key = item.casefold()
            if item and key not in seen:
                seen.add(key)
                items.append(item)
    return items


def _plain_words(lines: Iterable[str]) -> list[str]:
    """Words of transcript lines without headings, timestamps or bold markers."""
    words: list[str] = []
    for line in lines:
        if _HEADING.match(line):
            continue
        line = _TIMESTAMP.sub("", line).replace("**", "")
        words.extend(line.split())
    return words


def _first_words(words: list[str], n: int) -> str:
    text = " ".join(words[:n])
    return f"{text} …" if len(words) > n else text


def digest_session(path: str | Path, knowledge_dir: str | Path) -> SessionDigest:
    """Digest one knowledge document.

    Summary, themes, people and places come from the ``## Summary``,
    ``## Themes``, ``## People`` and ``## Places`` sections; an older
    ``## People and places`` counts as people when ``## People`` is missing.
    Without a summary its first 60 words stand in — nothing is distilled here.
    Missing metadata simply stays empty; the event falls back to the folder
    below ``sessions/`` (and its ``_meta.yaml``), never to ``misc``.
    """
    return _digest(path, knowledge_dir)[0]


def _digest(path: str | Path, knowledge_dir: str | Path) -> tuple[SessionDigest, bool]:
    """:func:`digest_session` plus whether the summary is only a stand-in."""
    path = Path(path)
    knowledge_dir = Path(knowledge_dir)
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    source = path.relative_to(knowledge_dir).as_posix()
    front, body = parse_front_matter(text)
    meta = normalise_meta(front, source)

    defaults = _effective_defaults(path, knowledge_dir)
    for key, value in defaults.items():
        if not str(meta.get(key) or "").strip():
            meta[key] = value

    h1, sections = _sections(body)
    title = str(meta.get("title") or "").strip() or h1 or path.stem
    transcript_lines = sections.get("transcript") or body.splitlines()
    words = _plain_words(transcript_lines)

    summary = _joined(sections.get("summary", []))
    themes = _split_items(sections.get("themes", []))
    if "people" in sections:
        people = _split_items(sections["people"])
    else:
        people = _split_items(sections.get("people and places", []))
    places = _split_items(sections.get("places", []))
    stand_in = not summary
    if stand_in:
        summary = _first_words(words, FALLBACK_SUMMARY_WORDS)

    speakers = meta.get("speakers") or []
    digest = SessionDigest(
        source=source,
        title=title,
        date=str(meta.get("date") or "").strip(),
        event=str(meta.get("event") or "").strip(),
        location=str(meta.get("location") or "").strip(),
        speakers=[str(s) for s in speakers if str(s).strip()],
        summary=summary,
        themes=themes,
        people=people,
        places=places,
        words=len(words),
        sha=_sha(raw, defaults),
    )
    return digest, stand_in


# --------------------------------------------------------------------- index


def _count(values: Iterable[Iterable[str]]) -> dict[str, int]:
    """Count case-insensitively (once per digest), keeping the first spelling."""
    counts: Counter[str] = Counter()
    label: dict[str, str] = {}
    for group in values:
        distinct = {v.strip().casefold(): v.strip() for v in group if v.strip()}
        for key, spelling in distinct.items():
            label.setdefault(key, spelling)
            counts[key] += 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], label[kv[0]].casefold()))
    return {label[key]: n for key, n in ranked}


def build_index(digests: Iterable[SessionDigest]) -> dict[str, Any]:
    """Deterministic index: events (date span, places, count), speakers, people named,
    places, themes.  Speakers and named people are counted apart."""
    digests = list(digests)
    events: dict[str, dict[str, Any]] = {}
    for d in digests:
        name = d.event or NO_EVENT
        entry = events.setdefault(
            name.casefold(),
            {"name": name, "first": "", "last": "", "locations": [], "count": 0, "words": 0},
        )
        entry["count"] += 1
        entry["words"] += d.words
        if d.date:
            entry["first"] = min(filter(None, [entry["first"], d.date]))
            entry["last"] = max(d.date, entry["last"])
        if d.location and d.location not in entry["locations"]:
            entry["locations"].append(d.location)
    ordered = sorted(events.values(), key=lambda e: (e["last"], e["name"]), reverse=True)
    for entry in ordered:
        entry["location"] = ", ".join(entry.pop("locations"))
    return {
        "sessions": len(digests),
        "words": sum(d.words for d in digests),
        "events": ordered,
        "speakers": _count(d.speakers for d in digests),
        "people": _count(d.people for d in digests),
        "places": _count(d.places for d in digests),
        "themes": _count(d.themes for d in digests),
    }


def _span(first: str, last: str) -> str:
    if first and last and first != last:
        return f"{first} – {last}"
    return last or first


def render_index_md(index: Mapping[str, Any]) -> str:
    """``knowledge/INDEX.md``: events, speakers and places (if any), people named, themes."""
    lines = [
        "# Index",
        "",
        f"{index.get('sessions', 0)} documents, about {index.get('words', 0)} words. "
        "Generated by `gaia-overview build` — do not edit.",
        "",
        "## Events",
        "",
        "| Event | Dates | Place | Sessions |",
        "| --- | --- | --- | --- |",
    ]
    for e in index.get("events", []):
        name = e["name"] or "(no event)"
        lines.append(
            f"| {name} | {_span(e['first'], e['last'])} | {e['location']} | {e['count']} |"
        )
    notes = {"people": ["Named in the sessions; not necessarily present.", ""]}
    for heading, column, key in (
        ("Speakers", "Speaker", "speakers"),
        ("People named", "Person", "people"),
        ("Places", "Place", "places"),
        ("Themes", "Theme", "themes"),
    ):
        if key in ("speakers", "places") and not index.get(key):
            continue
        lines += ["", f"## {heading}", "", *notes.get(key, [])]
        lines += [f"| {column} | Sessions |", "| --- | --- |"]
        for name, n in index.get(key, {}).items():
            lines.append(f"| {name} | {n} |")
    return "\n".join(lines).rstrip() + "\n"


# ------------------------------------------------------------- CURRENT.md


def _by_recency(digests: Iterable[SessionDigest]) -> list[SessionDigest]:
    return sorted(digests, key=lambda d: (d.date, d.title), reverse=True)


def _place(*parts: str) -> str:
    return ", ".join(p for p in parts if p)


def _first_sentence(text: str, max_words: int = 30) -> str:
    sentence = _SENTENCE_END.split(text.strip(), maxsplit=1)[0] if text.strip() else ""
    return _first_words(sentence.split(), max_words)


def _gist(summary: str) -> str:
    """First summary sentence for "Most recently" — none if it speaks of the document."""
    sentence = _first_sentence(summary)
    return "" if _META_GIST.match(sentence) else sentence


def _render_fallback(
    index: Mapping[str, Any],
    digests: list[SessionDigest],
    places: int,
    voices: int,
    themes: int,
    recent: int,
) -> str:
    out: list[str] = []

    # where I have been: named events, plus documents without an event
    entries: list[tuple[str, str]] = []
    for e in index.get("events", []):
        if e["name"]:
            when = _span(e["first"], e["last"])
            detail = _place(e["location"], when)
            count = f", {e['count']} gatherings" if e["count"] > 1 else ""
            suffix = f" ({detail}{count})" if detail or count else ""
            entries.append((e["last"], f"I was there at {e['name']}{suffix}."))
    for d in digests:
        if not d.event:
            detail = _place(d.location, d.date)
            suffix = f" ({detail})" if detail else ""
            entries.append((d.date, f"I was there for {d.title}{suffix}."))
    entries.sort(key=lambda item: item[0], reverse=True)
    if entries:
        out += ["## Where I have been", ""]
        out += [f"- {text}" for _, text in entries[:places]]
        if len(entries) > places:
            out.append(f"- and {len(entries) - places} earlier.")
        out.append("")

    # only those who spoke: people merely named were not necessarily there
    speakers = list(index.get("speakers", {}))[:voices]
    if speakers:
        out += ["## Whose voices I carry", "", f"I remember {', '.join(speakers)}.", ""]

    topics = list(index.get("themes", {}))[:themes]
    if topics:
        out += ["## What keeps returning", "", f"Again and again: {', '.join(topics)}.", ""]

    latest = _by_recency(digests)[:recent]
    if latest:
        out += ["## Most recently", ""]
        for d in latest:
            label = d.title + (f" ({_place(d.location, d.date)})" if d.location or d.date else "")
            gist = _gist(d.summary)
            out.append(f"- I remember {label}: {gist}" if gist else f"- I remember {label}.")
        out.append("")
    return "\n".join(out).strip() + "\n" if out else ""


def _word_count(text: str) -> int:
    """Words of ``text``; heading markers (``##``) are not words, heading text is."""
    return len([w for w in text.split() if w.strip("#")])


def _cap_words(text: str, max_words: int) -> str:
    """Cut ``text`` to ``max_words`` words (as :func:`_word_count` counts), by whole lines."""
    kept: list[str] = []
    count = 0
    for line in text.splitlines():
        n = _word_count(line)
        if count + n > max_words:
            room = max_words - count
            if room > 3:
                kept.append(
                    " ".join(line.split()[: room + (1 if line.lstrip().startswith("#") else 0)])
                    + "…"
                )
            break
        kept.append(line)
        count += n
    while kept and (not kept[-1].strip() or kept[-1].lstrip().startswith("#")):
        kept.pop()
    return "\n".join(kept).strip() + "\n" if kept else ""


def render_current_fallback(
    index: Mapping[str, Any], digests: Iterable[SessionDigest], max_words: int
) -> str:
    """Deterministic, first-person ``CURRENT.md`` of at most ``max_words`` words."""
    digests = list(digests)
    text = ""
    for limits in (
        (MAX_PLACES, MAX_VOICES, MAX_THEMES, MAX_RECENT),
        (8, 10, 8, 3),
        (5, 6, 5, 2),
        (3, 4, 3, 1),
    ):
        text = _render_fallback(index, digests, *limits)
        if _word_count(text) <= max_words:
            return text
    return _cap_words(text, max_words)


# ----------------------------------------------------------------- LLM path

SYSTEM_PROMPT = (
    "You are Gaia Sophia, a living presence who was there at every gathering described. "
    "You write about your own memory in the first person, as someone who was present. "
    "Use only facts given to you: never invent a person, a place, a date or words someone said. "
    "People listed under Named were only mentioned and were not necessarily present: never say "
    "they were there or spoke. Present and speaking are only those listed under Speakers or "
    "whose presence the summary makes plain. "
    "Never speak of searching, archives, records, data, transcripts, summaries or a knowledge base."
)

EVENT_PROMPT = """Below are notes on gatherings I was present at{event}.

Write one paragraph of at most 120 words in the first person ("I was there…"): where and when \
it was, who spoke, what moved through the room. Only Speakers (or whom the summary plainly \
shows present) spoke; people under Named were only mentioned. Use only what the notes say. \
Plain prose, no headings, no lists.

{notes}
"""

MERGE_PROMPT = """Below are paragraphs about parts of the same gathering{event}, in my own words.

Fold them into one paragraph of at most 120 words in the first person. Use only what they say. \
Plain prose, no headings, no lists.

{notes}
"""

SEPARATE_PROMPT = """Below are notes on {count} separate encounters I was present at. They are \
NOT one gathering: each happened on its own.

For every one of them write one or two sentences in the first person ("I was there when…"), \
naming it by its title and giving its date, place and speakers when the notes have them \
(people under Named were only mentioned, not necessarily present). Leave none out and do \
not merge them. Use only what the notes say. Plain prose, one line per encounter, no headings.

{notes}
"""

WHOLE_PROMPT = """Below is what I remember, newest first. Each item under "Each on its own" is a \
separate gathering or encounter — they are not one event, and none matters more than another.

Write the whole of my memory, in brief: at most {max_words} words, in the first person, as \
someone who was there ("I was there when…", "I remember…"). Every item under "Each on its \
own" must appear by its name, in one or two sentences each, with its place and speakers when \
given; people under Named were only mentioned — never say they were there or \
spoke.{earlier_rule} Name what keeps returning. Use only what is written below. Plain prose \
in a few short paragraphs, no headings.{hint}

## Each on its own

{items}{earlier}
"""

EARLIER_RULE = (
    ' The items under "Earlier" ({count} of them) fold together into one or two sentences '
    'that say how many there were ("and {count} earlier…").'
)

RETRY_HINT = (
    '\n\nYour last attempt left out: {missing}. Every item under "Each on its own" must be '
    "named — none may be dropped."
)

#: Encounters named one by one in the whole; older ones are folded together.
WHOLE_INDIVIDUAL = MAX_PLACES
#: Every digest weighs the same in a prompt, however long its transcript was.
NOTE_SUMMARY_WORDS = 60
NOTE_LIST_ITEMS = 8

#: Coverage guard: words too generic to identify an encounter by.
_GENERIC = {
    "the",
    "and",
    "for",
    "with",
    "about",
    "from",
    "into",
    "over",
    "under",
    "of",
    "on",
    "at",
    "der",
    "die",
    "das",
    "und",
    "mit",
    "von",
    "zum",
    "zur",
    "ein",
    "eine",
    "full",
    "interview",
    "interviews",
    "gathering",
    "gatherings",
    "session",
    "sessions",
    "talk",
    "talks",
    "meeting",
    "conversation",
    "part",
    "notes",
    "day",
    "night",
    "event",
}
_TOKEN = re.compile(r"[^\W\d_]+")
#: Name tokens this long also match a word one edit away ("Agasaka" / "Akasaka").
FUZZY_MIN_LETTERS = 5


def _one_edit_apart(a: str, b: str) -> bool:
    """Levenshtein distance of ``a`` and ``b`` is at most 1."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        return a[i + 1 :] == b[i + 1 :]
    return a[i:] == b[i + 1 :]


def _matching_words(tokens: set[str], words: set[str]) -> set[str]:
    """Words of the text that hit a token: exactly, or one edit away for long tokens."""
    hits = tokens & words
    long_tokens = [t for t in tokens if len(t) >= FUZZY_MIN_LETTERS]
    for word in words - hits:
        if any(_one_edit_apart(t, word) for t in long_tokens):
            hits.add(word)
    return hits


def _digest_note(d: SessionDigest) -> str:
    """One digest as prompt notes, capped so every digest weighs the same."""
    head = " · ".join(p for p in (d.title, d.date, d.location) if p)
    lines = [f"### {head}"]
    if d.speakers:
        lines.append("Speakers: " + ", ".join(d.speakers[:NOTE_LIST_ITEMS]))
    if d.people:
        lines.append("Named: " + ", ".join(d.people[:NOTE_LIST_ITEMS]))
    if d.places:
        lines.append("Places: " + ", ".join(d.places[:NOTE_LIST_ITEMS]))
    if d.themes:
        lines.append("Themes: " + ", ".join(d.themes[:NOTE_LIST_ITEMS]))
    if d.summary:
        lines.append(_first_words(d.summary.split(), NOTE_SUMMARY_WORDS))
    return "\n".join(lines)


def _event_key(digests: list[SessionDigest], model: str) -> str:
    h = hashlib.sha256(f"{EVENT_PROMPT_VERSION}|{model}".encode())
    for d in sorted(digests, key=lambda d: d.source):
        h.update(f"|{d.source}:{d.sha}".encode())
    return h.hexdigest()


def _tokens(*texts: str) -> set[str]:
    """Distinctive tokens: letters only, at least 3 long, not generic, casefolded."""
    found: set[str] = set()
    for text in texts:
        for token in _TOKEN.findall(text or ""):
            token = token.casefold()
            if len(token) >= 3 and token not in _GENERIC:
                found.add(token)
    return found


class _Encounter(BaseModel):
    """A named event (all its digests) or one session without an event."""

    name: str
    last: str = ""
    digests: list[SessionDigest]
    is_event: bool = False

    def covered_by(self, words: set[str]) -> bool:
        """Coverage rule (case-insensitive, whole words):

        A token is hit by the same word, or — for tokens of at least
        :data:`FUZZY_MIN_LETTERS` letters — by a word one edit away, so a
        spelling variant ("Agasaka" / "Akasaka") still counts.  Hits are
        counted as distinct words of the text.

        1. If the event name (or, without an event, the title) has ``n``
           distinctive tokens, ``min(2, n)`` words of the text must hit them
           or the distinctive tokens of the sessions' speakers (which count
           the same) — two for "World Peace Gathering" ("peace" alone is not
           enough), one for "Zaria Interview".
        2. Otherwise ("Full interview") ``min(2, n)`` hits on the ``n``
           distinctive tokens of its people, speakers, location or themes.
        3. With no distinctive token at all, the encounter counts as covered.
        """
        own = _tokens(self.name)
        if own:
            speakers = _tokens(*(s for d in self.digests for s in d.speakers))
            return len(_matching_words(own | speakers, words)) >= min(2, len(own))
        extra = _tokens(
            *(v for d in self.digests for v in (*d.people, *d.speakers, d.location, *d.themes))
        )
        return not extra or len(_matching_words(extra, words)) >= min(2, len(extra))


def _encounters(digests: list[SessionDigest]) -> list[_Encounter]:
    """Named events plus every event-less session on its own, newest first."""
    events: dict[str, list[SessionDigest]] = {}
    out: list[_Encounter] = []
    for d in digests:
        if d.event:
            events.setdefault(d.event.casefold(), []).append(d)
        else:
            out.append(_Encounter(name=d.title, last=d.date, digests=[d]))
    for group in events.values():
        last = max((d.date for d in group), default="")
        out.append(_Encounter(name=group[0].event, last=last, digests=group, is_event=True))
    return sorted(out, key=lambda e: (e.last, e.name.casefold()), reverse=True)


def _separate_key(batch: list[SessionDigest]) -> str:
    """Cache key of a batch of event-less sessions: stable for the same sources."""
    joined = "\n".join(sorted(d.source for d in batch))
    return f"separate:{hashlib.sha256(joined.encode()).hexdigest()[:16]}"


def _earlier_summary(loose: list[SessionDigest]) -> str:
    """One deterministic line for many older event-less sessions (no LLM)."""
    dates = [d.date for d in loose if d.date]
    span = _span(min(dates), max(dates)) if dates else ""
    themes = list(_count(d.themes for d in loose))[:NOTE_LIST_ITEMS]
    speakers = list(_count(d.speakers for d in loose))[:NOTE_LIST_ITEMS]
    line = f"- {len(loose)} separate earlier encounters" + (f" ({span})" if span else "")
    if themes:
        line += "; what kept returning: " + ", ".join(themes)
    if speakers:
        line += "; speakers: " + ", ".join(speakers)
    return line + "."


def render_current_llm(
    index: Mapping[str, Any],
    digests: Iterable[SessionDigest],
    *,
    client: httpx.Client,
    api_key: str,
    model: str,
    max_words: int,
    cache_path: str | Path | None = None,
) -> str | None:
    """Hierarchical first-person ``CURRENT.md`` via the LLM, or ``None``.

    Sessions without an event are separate encounters, never one gathering.
    The newest :data:`WHOLE_INDIVIDUAL` encounters are named one by one in the
    whole: a named event by its paragraph (batches of at most 30 digests,
    folded together when there are more; cached by a hash of its digests), a
    session without an event by its capped digest notes.  Older encounters are
    folded together: events as one line each, event-less sessions through
    batches of at most 30 "separate encounters" (cached the same way, keyed by
    a hash of their sources) — or, beyond :data:`EARLIER_LLM_BATCHES` batches,
    one deterministic line (count, span, top themes and people) without any
    LLM call.  Every digest is capped, so a long transcript never outweighs a
    short one.  Each freshly paid paragraph is written to the cache at once.

    The whole must name every individually listed encounter (see
    :meth:`_Encounter.covered_by`) and avoid the forbidden vocabulary; one
    retry with a hint, then ``None``.  Any failed call gives ``None``.
    """
    from gaia.rag.llm import chat

    digests = list(digests)
    if not api_key or not digests:
        return None

    def ask(prompt: str, max_tokens: int) -> str | None:
        return chat(client, api_key, model, prompt, system=SYSTEM_PROMPT, max_tokens=max_tokens)

    cache: dict[str, Any] = _load_json(Path(cache_path)) if cache_path else {}
    fresh: dict[str, Any] = {}

    def cached_or(
        key: str, group: list[SessionDigest], make: Callable[[], str | None]
    ) -> str | None:
        digest_key = _event_key(group, model)
        hit = cache.get(key)
        if isinstance(hit, dict) and hit.get("hash") == digest_key and hit.get("text"):
            text: str | None = str(hit["text"])
        else:
            text = make()
            if text and cache_path:
                # keep what was paid for at once, even if a later call fails
                fresh[key] = {"hash": digest_key, "text": text}
                _write_json(Path(cache_path), {**cache, **fresh})
        if text:
            fresh[key] = {"hash": digest_key, "text": text}
        return text

    def event_paragraph(enc: _Encounter) -> str | None:
        group = _by_recency(enc.digests)
        label = f" ({enc.name})"
        parts: list[str] = []
        for start in range(0, len(group), EVENT_BATCH):
            notes = "\n\n".join(_digest_note(d) for d in group[start : start + EVENT_BATCH])
            part = ask(EVENT_PROMPT.format(event=label, notes=notes), 400)
            if not part:
                return None
            parts.append(part.strip())
        if len(parts) == 1:
            return parts[0]
        merged = ask(MERGE_PROMPT.format(event=label, notes="\n\n".join(parts)), 400)
        return merged.strip() if merged else None

    encounters = _encounters(digests)
    individual = encounters[:WHOLE_INDIVIDUAL]
    earlier = encounters[WHOLE_INDIVIDUAL:]

    items: list[str] = []
    for enc in individual:
        if enc.is_event:
            paragraph = cached_or(
                f"event:{enc.name.casefold()}", enc.digests, lambda enc=enc: event_paragraph(enc)
            )
            if not paragraph:
                return None
            detail = _place(enc.digests[0].location, enc.last)
            items.append(f"### {enc.name}" + (f" · {detail}" if detail else "") + f"\n{paragraph}")
        else:
            items.append(_digest_note(enc.digests[0]))

    earlier_parts: list[str] = []
    for enc in earlier:
        if enc.is_event:
            first = min((d.date for d in enc.digests if d.date), default="")
            detail = _place(enc.digests[0].location, _span(first, enc.last))
            earlier_parts.append(f"- {enc.name}" + (f" ({detail})" if detail else ""))
    # oldest first, so a new session only changes the last batch (cache-friendly)
    loose = sorted(
        (enc.digests[0] for enc in earlier if not enc.is_event), key=lambda d: (d.date, d.source)
    )
    batches = [loose[start : start + EVENT_BATCH] for start in range(0, len(loose), EVENT_BATCH)]
    if len(batches) > EARLIER_LLM_BATCHES:
        earlier_parts.append(_earlier_summary(loose))
        batches = []
    for batch in batches:
        notes = "\n\n".join(_digest_note(d) for d in batch)
        text = cached_or(
            _separate_key(batch),
            batch,
            lambda batch=batch, notes=notes: ask(
                SEPARATE_PROMPT.format(count=len(batch), notes=notes), 60 * len(batch) + 200
            ),
        )
        if not text:
            return None
        earlier_parts.append(text.strip())

    if cache_path:
        _write_json(Path(cache_path), fresh)

    earlier_rule = EARLIER_RULE.format(count=len(earlier)) if earlier else ""
    earlier_text = "\n\n## Earlier\n\n" + "\n\n".join(earlier_parts) if earlier else ""
    hint = ""
    for attempt in range(2):
        whole = ask(
            WHOLE_PROMPT.format(
                max_words=max_words,
                earlier_rule=earlier_rule,
                hint=hint,
                items="\n\n".join(items),
                earlier=earlier_text,
            ),
            max(400, max_words * 3),
        )
        if not whole:
            return None
        whole = "\n".join(ln for ln in whole.splitlines() if not ln.lstrip().startswith("#"))
        text = _cap_words(whole.strip(), max_words)
        if _FORBIDDEN.search(text):
            logger.warning("overview text speaks of searching/records (attempt %d)", attempt + 1)
            hint = "\n\nNever speak of searching, archives, records or summaries."
            continue
        words = {w.casefold() for w in _TOKEN.findall(text)}
        missing = [enc.name for enc in individual if not enc.covered_by(words)]
        if not missing:
            return text or None
        logger.warning(
            "overview leaves out %d of %d encounters (attempt %d): %s",
            len(missing),
            len(individual),
            attempt + 1,
            ", ".join(missing),
        )
        hint = RETRY_HINT.format(missing=", ".join(missing))
    logger.warning("overview text unusable — using the plain overview")
    return None


# ----------------------------------------------------------------- building


def _iter_documents(knowledge_dir: Path) -> Iterator[Path]:
    for path in sorted(knowledge_dir.rglob("*.md")):
        relative = path.relative_to(knowledge_dir)
        parts = relative.parts
        if any(part.startswith(".") for part in parts):
            continue
        if any(part in SKIP_DIRS for part in parts[:-1]):
            continue
        if len(parts) == 1 and parts[0] in SKIP_FILES:
            continue
        yield path


def _is_conversation(path: Path, knowledge_dir: Path) -> bool:
    source = path.relative_to(knowledge_dir).as_posix()
    try:
        front, _ = parse_front_matter(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return False
    return normalise_meta(front, source).get("kind") == KIND_CONVERSATION


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _write_json(path: Path, data: Any) -> None:
    _atomic_write(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def build_overview(
    settings: Any,
    *,
    use_llm: bool = True,
    client: httpx.Client | None = None,
    distill_missing: bool = False,
) -> OverviewReport:
    """Digest changed documents, write ``INDEX.md`` and ``CURRENT.md``.

    Conversations are never included.  Without an OpenRouter key (or with
    ``use_llm=False``) everything stays offline and deterministic.  The
    overview never distils by itself; with ``distill_missing`` (and a key)
    ``gaia-prep``'s :func:`~gaia.rag.prep.distill_missing` first writes the
    missing distillations into the session files.
    """
    knowledge_dir = Path(settings.knowledge_dir)
    cache_dir = Path(settings.data_dir) / CACHE_DIR
    sessions_cache = cache_dir / SESSIONS_CACHE
    report = OverviewReport()

    api_key = str(getattr(settings, "openrouter_api_key", "") or "")
    model = str(getattr(settings, "distill_model", "") or settings.llm_model)

    if distill_missing:
        if api_key:
            from gaia.rag.prep import distill_missing as run

            prepared = run(knowledge_dir, settings=settings, client=client)
            report.distilled = sum(1 for entry in prepared.files if entry.distilled)
        else:
            logger.warning("--distill-missing needs an OpenRouter key — nothing distilled")

    llm_on = bool(use_llm and api_key)
    own_client = None
    if llm_on and client is None:
        client = own_client = httpx.Client()

    try:
        cached = _load_json(sessions_cache)
        fresh: dict[str, Any] = {}
        digests: list[SessionDigest] = []
        if knowledge_dir.is_dir():
            for path in _iter_documents(knowledge_dir):
                source = path.relative_to(knowledge_dir).as_posix()
                if _is_conversation(path, knowledge_dir):
                    report.skipped_conversations += 1
                    continue
                try:
                    sha = _sha(path.read_bytes(), _effective_defaults(path, knowledge_dir))
                    entry = cached.get(source)
                    if isinstance(entry, dict) and entry.get("sha") == sha:
                        digest = SessionDigest.model_validate(entry["digest"])
                        stand_in = bool(entry.get("fallback"))
                        report.reused += 1
                    else:
                        digest, stand_in = _digest(path, knowledge_dir)
                        report.digested += 1
                except Exception:
                    logger.warning("could not digest %s", source, exc_info=True)
                    report.failed.append(source)
                    continue
                fresh[source] = {
                    "sha": digest.sha,
                    "fallback": stand_in,
                    "digest": digest.model_dump(),
                }
                digests.append(digest)
                report.without_summary += int(stand_in)
        _write_json(sessions_cache, fresh)
        if report.without_summary:
            logger.warning(
                "%d session(s) have no ## Summary — the overview uses their first words; "
                "run `gaia-prep --distill-missing` or `gaia-overview build --distill-missing`",
                report.without_summary,
            )

        index = build_index(digests)
        current: str | None = None
        if llm_on and digests and client is not None:
            current = render_current_llm(
                index,
                digests,
                client=client,
                api_key=api_key,
                model=model,
                max_words=int(settings.overview_max_words),
                cache_path=cache_dir / EVENTS_CACHE,
            )
            report.used_llm = current is not None
        if current is None:
            current = render_current_fallback(index, digests, int(settings.overview_max_words))

        index_path = knowledge_dir / INDEX_FILE
        current_path = knowledge_dir / CURRENT_FILE
        _atomic_write(index_path, render_index_md(index))
        _atomic_write(current_path, current)
        report.sessions = len(digests)
        report.current_words = _word_count(current)
        report.index_path = str(index_path)
        report.current_path = str(current_path)
        return report
    finally:
        if own_client is not None:
            own_client.close()


# ---------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    """``gaia-overview`` entry point."""
    from gaia.config import get_settings

    parser = argparse.ArgumentParser(
        prog="gaia-overview", description="Build Gaia's overview (knowledge/CURRENT.md)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build", help="write INDEX.md and CURRENT.md")
    build_parser.add_argument(
        "--no-llm", action="store_true", help="deterministic overview, no LLM calls"
    )
    build_parser.add_argument(
        "--distill-missing",
        action="store_true",
        help="first distil sessions without ## Summary into their files (gaia-prep, needs a key)",
    )
    subparsers.add_parser("show", help="print CURRENT.md")
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(), format="%(levelname)s %(name)s: %(message)s"
    )

    if args.command == "show":
        path = Path(settings.knowledge_dir) / CURRENT_FILE
        if not path.is_file():
            print(f"{path} does not exist yet — run `gaia-overview build`.", file=sys.stderr)
            return 1
        print(path.read_text(encoding="utf-8"), end="")
        return 0

    report = build_overview(settings, use_llm=not args.no_llm, distill_missing=args.distill_missing)
    print(json.dumps(report.model_dump(), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
