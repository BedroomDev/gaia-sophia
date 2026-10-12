"""Normalise Descript Markdown transcript exports into canonical transcript lines.

Descript's Markdown export layout is not pinned down (speaker label on the same line
or its own line, various timecode spellings), so this accepts every plausible form
and renders paragraphs as ``[hh:mm:ss] **Name:** Text`` (see knowledge/README.md,
"Transcript lines"). Timestamp and speaker are optional per paragraph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel

from gaia.rag.schema import format_timestamp, parse_timestamp

__all__ = ["NormalisedTranscript", "normalise_transcript"]


class NormalisedTranscript(BaseModel):
    """A transcript in canonical form plus its real speakers and word count."""

    body: str
    speakers: list[str]
    words: int


#: Descript's placeholder labels (``Speaker``, ``Speaker 2``, ``Unknown Speaker``) are not
#: names: such a paragraph keeps its text but loses the label.
_GENERIC_SPEAKER = re.compile(r"^(?:unknown\s+)?speaker(?:[\s_-]*\d+)?$", re.IGNORECASE)

_TS = r"\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?"
#: A timestamp at the start of a line: ``[01:23]``, ``[00:01:23]``, ``(00:01:23)``, ``00:01:23``.
_LEADING_TS = re.compile(rf"^(?:\[\s*({_TS})\s*\]|\(\s*({_TS})\s*\)|({_TS})(?=\s|$))\s*")
#: A timestamp alone (used for the remainder after a label or a name).
_ONLY_TS = re.compile(rf"^(?:\[\s*({_TS})\s*\]|\(\s*({_TS})\s*\)|({_TS}))$")
#: A timestamp trailing a name, e.g. ``Phil Lane [00:01:23]``.
_TRAILING_TS = re.compile(rf"^(.*?)\s*(?:\[\s*({_TS})\s*\]|\(\s*({_TS})\s*\)|({_TS}))$")

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_BOLD_COLON_IN = re.compile(r"^\*\*([^*]+?):\*\*\s*(.*)$")  # **Name:** text
_BOLD_COLON_OUT = re.compile(r"^\*\*([^*]+?)\*\*\s*:\s*(.*)$")  # **Name**: text
_TS_BRACKETED = rf"(?:\[\s*{_TS}\s*\]|\(\s*{_TS}\s*\))"
# **Name** / **Name** [00:01:23]
_BOLD_ALONE = re.compile(rf"^\*\*([^*]+?)\*\*(?:\s+({_TS_BRACKETED}|{_TS}))?$")
# Name: text / Name: / Name (00:01:23): text
_PLAIN = re.compile(rf"^([^:*\[\]()]+?(?:\s*{_TS_BRACKETED})?)\s*:(?:\s+(.*))?$")

_HTML_TAG = re.compile(r"<[^>]+>")
_INVISIBLE = re.compile(r"[​﻿]")
_WORD = re.compile(r"\w+")


@dataclass
class _Paragraph:
    timestamp: str | None
    speaker: str | None
    lines: list[str] = field(default_factory=list)


def _first_group(match: re.Match[str]) -> str | None:
    return next((group for group in match.groups() if group), None)


def _format_ts(raw: str | None) -> str | None:
    if not raw:
        return None
    seconds = parse_timestamp(raw)
    return format_timestamp(seconds) if seconds is not None else None


def _valid_name(name: str) -> bool:
    """Speaker-name rule: short, no sentence end, no leading digit, no URL."""
    if not name or len(name) > 40 or len(name.split()) > 4:
        return False
    if name[-1] in ".?!" or name[0].isdigit() or "://" in name:
        return False
    return True


def _split_name(raw: str) -> tuple[str, str | None] | None:
    """Clean a label's name (with an optional trailing timestamp); None if no name."""
    name = " ".join(raw.split())
    timestamp = None
    trailing = _TRAILING_TS.match(name)
    if trailing and trailing.group(1):
        name = trailing.group(1).strip()
        timestamp = _format_ts(next((g for g in trailing.groups()[1:] if g), None))
    return (name, timestamp) if _valid_name(name) else None


def _match_label(line: str) -> tuple[str, str | None, str] | None:
    """Detect a speaker label: ``(name, timestamp, text)`` or None."""
    for pattern in (_BOLD_COLON_IN, _BOLD_COLON_OUT, _BOLD_ALONE, _PLAIN):
        match = pattern.match(line)
        if not match:
            continue
        text = (match.group(2) or "").strip()
        if pattern is _PLAIN and text.startswith("//"):
            return None  # "https://..." is not a label
        parsed = _split_name(match.group(1))
        if parsed is None:
            return None
        name, timestamp = parsed
        only_ts = _ONLY_TS.match(text)
        if only_ts:  # "**Name** [00:01:23]" — the timestamp belongs to the label
            timestamp = timestamp or _format_ts(_first_group(only_ts))
            text = ""
        return name, timestamp, text
    return None


def _real_speaker(name: str) -> str | None:
    """``None`` for a placeholder label such as ``Speaker`` or ``Speaker 2``."""
    return None if _GENERIC_SPEAKER.match(name) else name


def _clean_line(line: str) -> str:
    return _HTML_TAG.sub("", _INVISIBLE.sub("", line)).strip()


def normalise_transcript(text: str) -> NormalisedTranscript:
    """Bring a Descript Markdown export into canonical ``[hh:mm:ss] **Name:** Text`` form."""
    paragraphs: list[_Paragraph] = []
    current: _Paragraph | None = None
    speaker: str | None = None
    pending_ts: str | None = None

    def flush() -> None:
        nonlocal current
        if current is not None and current.lines:
            paragraphs.append(current)
        current = None

    def start(timestamp: str | None, body: str) -> None:
        nonlocal current, pending_ts
        flush()
        current = _Paragraph(timestamp or pending_ts, speaker, [body])
        pending_ts = None

    normalised = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    for raw_line in normalised.split("\n"):
        line = _clean_line(raw_line)
        if not line:
            flush()
            continue

        heading = _HEADING.match(line)
        if heading:
            flush()
            parsed = _split_name(heading.group(2)) if len(heading.group(1)) > 1 else None
            if parsed is not None:  # "## Name" — label for the following paragraphs
                speaker = _real_speaker(parsed[0])
                pending_ts = parsed[1] or pending_ts
            continue  # any other heading is dropped

        timestamp = None
        leading = _LEADING_TS.match(line)
        if leading:
            timestamp = _format_ts(_first_group(leading))
            line = line[leading.end() :].strip()
            if not line:  # timestamp on its own line: applies to the next paragraph
                flush()
                pending_ts = timestamp
                continue

        label = _match_label(line)
        if label is not None:
            name, label_ts, body = label
            flush()
            speaker = _real_speaker(name)
            timestamp = timestamp or label_ts
            if body:
                start(timestamp, body)
            elif timestamp:
                pending_ts = timestamp
            continue

        if timestamp is not None or current is None:
            start(timestamp, line)
        else:
            current.lines.append(line)
    flush()

    rendered: list[str] = []
    speakers: list[str] = []
    words = 0
    for paragraph in paragraphs:
        body = " ".join(" ".join(paragraph.lines).split())
        if not body:
            continue
        words += len(_WORD.findall(body))
        prefix = f"[{paragraph.timestamp}] " if paragraph.timestamp else ""
        if paragraph.speaker:
            prefix += f"**{paragraph.speaker}:** "
            if not _GENERIC_SPEAKER.match(paragraph.speaker) and paragraph.speaker not in speakers:
                speakers.append(paragraph.speaker)
        rendered.append(prefix + body)
    return NormalisedTranscript(body="\n\n".join(rendered), speakers=speakers, words=words)
