"""Format parsers: turn transcript files into speaker/time-stamped turns.

Supported inputs are ``.txt``, ``.md``, ``.docx``, ``.srt``, ``.vtt`` and
``.json`` (ElevenLabs Scribe output, segment lists and plain turn lists).
Everything funnels into :class:`Turn` objects wrapped in :class:`Parsed`.
Broken or unreadable input raises :class:`ValueError` with a clear message.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gaia.rag.chunker import parse_front_matter

SUPPORTED = {".txt", ".md", ".docx", ".srt", ".vtt", ".json"}

# Scribe: start a new turn on a long pause once the current turn is this long.
_SCRIBE_PAUSE_S = 1.5
_SCRIBE_PAUSE_MIN_WORDS = 80
# Long monologues: split at a sentence end once soft is reached, hard otherwise.
TURN_SOFT_WORDS = 120
TURN_HARD_WORDS = 200
# Rough speaking rate used to estimate when a turn ended (Turn has no end).
_WORDS_PER_SECOND = 2.5


@dataclass(slots=True)
class Turn:
    text: str
    speaker: str | None = None
    start_s: float | None = None


@dataclass(slots=True)
class Parsed:
    turns: list[Turn]
    title: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

_TS_PART = r"(?:(\d+):)?(\d{1,2}):(\d{2})(?:[.,](\d{1,3}))?"
_TS_RE = re.compile(_TS_PART)
_CUE_RE = re.compile(rf"({_TS_PART})\s*-->\s*({_TS_PART})")
_TAG_RE = re.compile(r"<[^>]+>")
_VOICE_RE = re.compile(r"<v(?:\.[^\s>]*)?\s+([^>]+)>")
_NAME_PREFIX_RE = re.compile(r"^(?:>>\s*)?([^\W\d_][\w .'\-]{0,29}?):\s+(\S.*)$")
_BOLD_NAME_RE = re.compile(r"^\*\*([^*\n]{1,40}?)(?::\*\*|\*\*:)\s*(.*)$")
_LEADING_TS_RE = re.compile(rf"^\[({_TS_PART})\]\s*")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.*\S)\s*$")


def _ts_to_seconds(match: re.Match[str], offset: int = 0) -> float:
    h, m, s, ms = (match.group(offset + i) for i in range(1, 5))
    frac = float(f"0.{ms}") if ms else 0.0
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + frac


def _words(text: str) -> int:
    return len(text.split())


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        value = value.strip()
        try:
            return float(value)
        except ValueError:
            m = _TS_RE.fullmatch(value)
            if m:
                return _ts_to_seconds(m, 0)
    return None


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------
# merging
# --------------------------------------------------------------------------


_SENTENCE_END_RE = re.compile(r"[.?!…][\"'”’»)\]]*$")


def _ends_sentence(word: str) -> bool:
    return bool(_SENTENCE_END_RE.search(word))


def split_long_turn(turn: Turn) -> list[Turn]:
    """Split a turn above ``TURN_HARD_WORDS`` into same-speaker turns.

    Cuts happen at a sentence end once ``TURN_SOFT_WORDS`` is reached, or hard
    at ``TURN_HARD_WORDS``.  Only the first part keeps ``start_s``.
    """
    words = turn.text.split()
    if len(words) <= TURN_HARD_WORDS:
        return [turn]
    out: list[Turn] = []
    buf: list[str] = []
    for word in words:
        buf.append(word)
        if len(buf) >= TURN_HARD_WORDS or (len(buf) >= TURN_SOFT_WORDS and _ends_sentence(word)):
            out.append(Turn(" ".join(buf), turn.speaker, turn.start_s if not out else None))
            buf = []
    if buf:
        out.append(Turn(" ".join(buf), turn.speaker, turn.start_s if not out else None))
    return out


def merge_turns(turns: list[Turn], max_words: int = 120, max_gap_s: float = 2.0) -> list[Turn]:
    """Join consecutive turns of the same speaker into longer turns.

    Merging stops at ``max_words`` or when the silence between the estimated
    end of the previous turn and the next start exceeds ``max_gap_s``.
    """
    merged: list[Turn] = []
    for turn in turns:
        prev = merged[-1] if merged else None
        if (
            prev is not None
            and prev.speaker == turn.speaker
            and _words(prev.text) + _words(turn.text) <= max_words
            and not _gap_too_large(prev, turn, max_gap_s)
        ):
            prev.text = f"{prev.text} {turn.text}".strip()
            continue
        merged.append(Turn(turn.text, turn.speaker, turn.start_s))
    return merged


def _gap_too_large(prev: Turn, nxt: Turn, max_gap_s: float) -> bool:
    if prev.start_s is None or nxt.start_s is None:
        return False
    est_end = prev.start_s + _words(prev.text) / _WORDS_PER_SECOND
    return nxt.start_s - est_end > max_gap_s


# --------------------------------------------------------------------------
# SRT / VTT
# --------------------------------------------------------------------------


def _parse_cues(text: str, kind: str) -> list[Turn]:
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿"))
    turns: list[Turn] = []
    prev_lines: list[str] = []
    for block in blocks:
        lines = [ln for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        if kind == "vtt" and re.match(r"(WEBVTT|NOTE|STYLE|REGION)\b", lines[0]):
            continue
        idx = next((i for i, ln in enumerate(lines) if _CUE_RE.search(ln)), None)
        if idx is None:
            continue
        cue = _CUE_RE.search(lines[idx])
        assert cue is not None
        start = _ts_to_seconds(_TS_RE.match(cue.group(1)))  # type: ignore[arg-type]
        speaker: str | None = None
        kept: list[tuple[str | None, str]] = []
        raw_lines: list[str] = []
        cue_voice: str | None = None
        for raw in lines[idx + 1 :]:
            voice = _VOICE_RE.search(raw)
            if voice:
                cue_voice = voice.group(1).strip()
            line_speaker = cue_voice
            line = _clean(_TAG_RE.sub("", raw))
            if not line:
                continue
            raw_lines.append(line)
            # rolling captions repeat the previous cue's lines
            if line in prev_lines:
                continue
            kept.append((line_speaker, line))
        prev_lines = raw_lines
        parts: list[str] = []
        for line_speaker, line in kept:
            if line_speaker:
                speaker = line_speaker
            else:
                named = _NAME_PREFIX_RE.match(line)
                if named and _words(named.group(1)) <= 3:
                    speaker = named.group(1).strip()
                    line = named.group(2).strip()
            parts.append(line)
        body = _clean(" ".join(parts))
        if body:
            turns.append(Turn(body, speaker, start))
    return turns


def parse_srt(text: str) -> list[Turn]:
    """Parse SubRip text into turns (one per cue, rolling duplicates removed)."""
    return _parse_cues(text, "srt")


def parse_vtt(text: str) -> list[Turn]:
    """Parse WebVTT text into turns (``<v Name>`` voices, rolling duplicates removed)."""
    return _parse_cues(text, "vtt")


# --------------------------------------------------------------------------
# plain text / markdown
# --------------------------------------------------------------------------


def _speaker_line(line: str) -> tuple[str, str | None, float | None] | None:
    """Return ``(text, speaker, start_s)`` for a speaker line, else ``None``."""
    stripped = line.strip()
    start: float | None = None
    ts = _LEADING_TS_RE.match(stripped)
    rest = stripped
    if ts:
        start = _ts_to_seconds(_TS_RE.match(ts.group(1)))  # type: ignore[arg-type]
        rest = stripped[ts.end() :]
    bold = _BOLD_NAME_RE.match(rest)
    if bold:
        return bold.group(2).strip(), bold.group(1).strip(), start
    named = _NAME_PREFIX_RE.match(rest)
    if named and _words(named.group(1)) <= 4 and "://" not in rest[: named.end(1) + 3]:
        return named.group(2).strip(), named.group(1).strip(), start
    if ts:
        return rest.strip(), None, start
    return None


def parse_text(text: str) -> Parsed:
    """Parse ``.txt``/``.md`` content: front matter, speaker lines, paragraphs."""
    meta, body = parse_front_matter(text.replace("\r\n", "\n").replace("\r", "\n"))
    title = str(meta.get("title") or "")
    turns: list[Turn] = []
    current: Turn | None = None
    continuing = False  # current turn may take following non-blank lines

    def flush() -> None:
        nonlocal current
        if current is not None and current.text.strip():
            current.text = _clean(current.text)
            turns.extend(split_long_turn(current))
        current = None

    for line in body.split("\n"):
        if not line.strip():
            flush()
            continuing = False
            continue
        heading = _HEADING_RE.match(line.strip())
        if heading:
            flush()
            if not title and line.lstrip().startswith("# "):
                title = heading.group(1).strip()
            else:
                turns.append(Turn(heading.group(1).strip()))
            continuing = False
            continue
        parsed = _speaker_line(line)
        if parsed is not None:
            flush()
            txt, speaker, start = parsed
            current = Turn(txt, speaker, start)
            continuing = True
            continue
        if current is not None and continuing:
            current.text += " " + line.strip()
        else:
            current = Turn(line.strip())
            continuing = True
    flush()
    return Parsed(turns=turns, title=title, meta=meta)


# --------------------------------------------------------------------------
# Scribe / JSON
# --------------------------------------------------------------------------


def _speaker_label(speaker_id: Any, names: dict[str, str] | None) -> str | None:
    if speaker_id in (None, ""):
        return None
    sid = str(speaker_id)
    if names and sid in names:
        return names[sid]
    m = re.fullmatch(r"speaker_(\d+)", sid)
    if m:
        return f"Speaker {int(m.group(1)) + 1}"
    return sid


def parse_scribe(
    payload: dict[str, Any],
    offset_s: float = 0.0,
    speaker_names: dict[str, str] | None = None,
) -> list[Turn]:
    """Group Scribe word entries into turns by speaker and long pauses."""
    words = payload.get("words") if isinstance(payload, dict) else None
    if not isinstance(words, list):
        raise ValueError("Scribe payload has no 'words' list")
    turns: list[Turn] = []
    parts: list[str] = []
    speaker: str | None = None
    start: float | None = None
    last_end: float | None = None
    count = 0

    def flush() -> None:
        nonlocal parts, count, start
        text = _clean(" ".join(parts))
        if text:
            turns.append(Turn(text, speaker, start))
        parts, count, start = [], 0, None

    for w in words:
        if not isinstance(w, dict):
            raise ValueError("Scribe 'words' entries must be objects")
        kind = w.get("type", "word")
        text = str(w.get("text", ""))
        if kind == "spacing" or not text.strip():
            continue
        if kind == "audio_event":
            text = text.strip()
            if not text.startswith("("):
                text = f"({text.strip('()[]')})"
            if parts:
                parts.append(text)
            else:
                parts.append(text)
                start = (_num(w.get("start")) or 0.0) + offset_s
            last_end = _num(w.get("end")) or last_end
            continue
        w_speaker = _speaker_label(w.get("speaker_id"), speaker_names)
        w_start = _num(w.get("start"))
        changed = parts and w_speaker != speaker
        paused = (
            parts
            and count >= _SCRIBE_PAUSE_MIN_WORDS
            and w_start is not None
            and last_end is not None
            and w_start - last_end > _SCRIBE_PAUSE_S
        )
        if changed or paused:
            flush()
        if not parts:
            speaker = w_speaker
            start = (w_start if w_start is not None else 0.0) + offset_s
        parts.append(text.strip())
        count += 1
        if count >= TURN_HARD_WORDS or (count >= TURN_SOFT_WORDS and _ends_sentence(text.strip())):
            flush()
            continue
        end = _num(w.get("end"))
        if end is not None:
            last_end = end
    flush()
    return turns


def _turn_from_item(item: Any) -> Turn | None:
    if not isinstance(item, dict):
        raise ValueError("transcript entries must be JSON objects")
    text = _clean(str(item.get("text") or ""))
    if not text:
        return None
    speaker = item.get("speaker", item.get("speaker_name"))
    if isinstance(speaker, dict):
        speaker = speaker.get("name")
    start = next(
        (
            n
            for k in ("start", "start_s", "start_time", "t_start")
            if (n := _num(item.get(k))) is not None
        ),
        None,
    )
    return Turn(text, str(speaker).strip() or None if speaker not in (None, "") else None, start)


def parse_json(data: Any) -> Parsed:
    """Detect and parse Scribe, segment/utterance or plain turn-list JSON."""
    meta: dict[str, Any] = {}
    title = ""
    if isinstance(data, dict):
        title = str(data.get("title") or "")
        if data.get("language_code"):
            meta["language"] = data["language_code"]
        elif data.get("language"):
            meta["language"] = data["language"]
        if isinstance(data.get("words"), list):
            return Parsed(parse_scribe(data), title, meta)
        for key in ("segments", "utterances"):
            if isinstance(data.get(key), list):
                items = data[key]
                break
        else:
            raise ValueError(
                "unrecognised JSON transcript: expected 'words', 'segments' or 'utterances'"
            )
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("unrecognised JSON transcript: expected an object or a list")
    turns = [
        part for i in items if (t := _turn_from_item(i)) is not None for part in split_long_turn(t)
    ]
    return Parsed(turns, title, meta)


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def parse_file(path: Path | str) -> Parsed:
    """Parse any supported file into :class:`Parsed`; ``ValueError`` on failure."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"unsupported file type {suffix!r}: {p.name}")
    try:
        if suffix == ".docx":
            from gaia.rag.prep import extract_docx_text

            paragraphs = extract_docx_text(p)
            return parse_text("\n\n".join(paragraphs))
        raw = p.read_bytes()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"cannot read {p.name}: {exc}") from exc
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{p.name} is not valid UTF-8 text: {exc}") from exc

    if suffix in (".srt", ".vtt"):
        cues = parse_srt(text) if suffix == ".srt" else parse_vtt(text)
        if not cues:
            raise ValueError(f"no subtitle cues found in {p.name}")
        return Parsed(merge_turns(cues))
    if suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in {p.name}: {exc}") from exc
        try:
            parsed = parse_json(data)
        except ValueError as exc:
            raise ValueError(f"{p.name}: {exc}") from exc
        if not parsed.turns:
            raise ValueError(f"no transcript turns found in {p.name}")
        return parsed
    return parse_text(text)
