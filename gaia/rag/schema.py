"""The one metadata schema shared by every knowledge document.

Session files live at ``knowledge/sessions/<event-slug>/<slug>.md`` and carry
a YAML front matter with ``title, date, event, location, speakers, session,
language, kind, source, original, duration_s, tags``.  Transcript lines use the
canonical form ``[hh:mm:ss] **Name:** Text`` (the timestamp is optional).

Because the vector store overwrites ``source`` with the document path, the
front-matter ``source`` (the import type) travels in chunk metadata as
``origin`` — see :func:`normalise_meta`.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger(__name__)

KIND_SESSION = "session"
KIND_CONVERSATION = "conversation"
KIND_DOCUMENT = "document"
KINDS = (KIND_SESSION, KIND_CONVERSATION, KIND_DOCUMENT)

#: Front-matter ``source`` values written by Gaia's own conversation loggers.
CONVERSATION_ORIGINS = {"gaia-talk", "gaia-voice", "elevenlabs"}

#: Headings of the distillation sections a session file may carry.
DISTILLED_SECTIONS = ("Summary", "Themes", "Key statements")

SESSIONS_DIR = "sessions"
CONVERSATIONS_DIR = "conversations"
META_FILE = "_meta.yaml"
MISC_EVENT = "misc"

_SLUG_UNSAFE = re.compile(r"[^a-z0-9]+")
_TIMESTAMP_RE = re.compile(r"^\s*\[?\s*(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:[.,]\d+)?)\s*\]?\s*$")

#: Front-matter key order when rendering a session file.
_FIELD_ORDER = (
    "title",
    "date",
    "event",
    "location",
    "speakers",
    "session",
    "language",
    "kind",
    "source",
    "original",
    "duration_s",
    "tags",
)


def _iso_date(value: Any) -> str:
    """Render a YAML date/datetime (or anything else) as an ISO date string."""
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value).strip()


def _str_list(value: Any) -> list[str]:
    """Coerce a comma string or an iterable into a clean ``list[str]``."""
    if value is None:
        return []
    if isinstance(value, str):
        items: Iterable[Any] = value.split(",")
    elif isinstance(value, Iterable) and not isinstance(value, Mapping | bytes):
        items = value
    else:
        items = [value]
    return [str(item).strip() for item in items if item is not None and str(item).strip()]


class SessionMeta(BaseModel):
    """Front matter of one knowledge document (extra keys are kept)."""

    model_config = ConfigDict(extra="allow")

    title: str
    date: str = ""
    event: str = ""
    location: str = ""
    speakers: list[str] = Field(default_factory=list)
    session: str = ""
    language: str = ""
    kind: str = KIND_SESSION
    source: str = ""
    original: str = ""
    duration_s: float = 0
    tags: list[str] = Field(default_factory=list)

    @field_validator("date", mode="before")
    @classmethod
    def _date_iso(cls, value: Any) -> str:
        return _iso_date(value)

    @field_validator("speakers", "tags", mode="before")
    @classmethod
    def _lists(cls, value: Any) -> list[str]:
        return _str_list(value)


def _path_parts(source_path: str | Path) -> tuple[str, ...]:
    return PurePosixPath(str(source_path).replace("\\", "/")).parts


def kind_of(meta: Mapping[str, Any], source_path: str | Path) -> str:
    """Classify a document as session, conversation or document.

    An explicit, known ``kind`` wins.  Otherwise a ``conversations/`` path or an
    origin/source written by Gaia's conversation loggers means conversation, a
    ``sessions/`` path means session, and everything else is a document.
    """
    explicit = str(meta.get("kind") or "").strip().lower()
    if explicit in KINDS:
        return explicit
    parts = _path_parts(source_path)[:-1]
    origins = {str(meta.get(key) or "").strip().lower() for key in ("origin", "source")}
    if CONVERSATIONS_DIR in parts or origins & CONVERSATION_ORIGINS:
        return KIND_CONVERSATION
    if SESSIONS_DIR in parts:
        return KIND_SESSION
    return KIND_DOCUMENT


def normalise_meta(front: Mapping[str, Any], source_path: str | Path) -> dict[str, Any]:
    """Turn raw front matter into chunk metadata.

    Unknown keys survive; ``source`` becomes ``origin``; ``date`` becomes an ISO
    string; ``speakers`` becomes ``list[str]``; ``kind`` is always set.
    """
    meta: dict[str, Any] = {str(key): value for key, value in dict(front or {}).items()}
    if "source" in meta:
        origin = meta.pop("source")
        if origin is not None and "origin" not in meta:
            meta["origin"] = str(origin)
    if "date" in meta:
        meta["date"] = _iso_date(meta["date"])
    if "speakers" in meta:
        meta["speakers"] = _str_list(meta["speakers"])
    meta["kind"] = kind_of({**dict(front or {}), **meta}, source_path)
    return meta


def folder_defaults(path: str | Path, root: str | Path) -> dict[str, Any]:
    """Merge ``_meta.yaml`` files from ``root`` down to ``path``'s folder.

    The first folder below ``root`` is the default ``event``; any
    ``_meta.yaml`` may override it.  Deeper files win.  Unreadable or
    non-mapping files are ignored with a warning.
    """
    root = Path(root)
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    try:
        relative = folder.resolve().relative_to(root.resolve())
    except ValueError:
        return {}
    merged: dict[str, Any] = {}
    if relative.parts:
        merged["event"] = relative.parts[0]
    directories = [root]
    for part in relative.parts:
        directories.append(directories[-1] / part)
    for directory in directories:
        meta_file = directory / META_FILE
        if not meta_file.is_file():
            continue
        try:
            data = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            logger.warning("unreadable %s, ignoring it", meta_file)
            continue
        if data is None:
            continue
        if not isinstance(data, dict):
            logger.warning("%s is not a mapping, ignoring it", meta_file)
            continue
        merged.update({str(key): value for key, value in data.items()})
    return merged


def format_timestamp(seconds: float | int | None) -> str:
    """Render seconds as ``hh:mm:ss`` (floored, never negative)."""
    total = max(int(seconds or 0), 0)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_timestamp(text: str) -> float | None:
    """Parse ``hh:mm:ss`` / ``mm:ss`` (optionally bracketed) into seconds."""
    if not isinstance(text, str):
        return None
    match = _TIMESTAMP_RE.match(text)
    if not match:
        return None
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2))
    seconds = float(match.group(3).replace(",", "."))
    if minutes >= 60 and match.group(1) is not None:
        return None
    if seconds >= 60:
        return None
    return hours * 3600 + minutes * 60 + seconds


def turns_to_markdown(turns: Iterable[Any], timestamps: bool = True) -> str:
    """Render turns (duck-typed ``.speaker/.start_s/.text``) as transcript lines."""
    lines: list[str] = []
    for turn in turns:
        text = " ".join(str(getattr(turn, "text", "") or "").split())
        if not text:
            continue
        start_s = getattr(turn, "start_s", None)
        prefix = f"[{format_timestamp(start_s)}] " if timestamps and start_s is not None else ""
        speaker = str(getattr(turn, "speaker", "") or "").strip()
        lines.append(f"{prefix}**{speaker}:** {text}" if speaker else f"{prefix}{text}")
    return "\n\n".join(lines)


def slugify(text: str) -> str:
    """Reduce a title to a lowercase ascii filename slug."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = _SLUG_UNSAFE.sub("-", ascii_text.lower()).strip("-")
    return slug[:80].strip("-") or "session"


def _as_meta(meta: SessionMeta | Mapping[str, Any]) -> SessionMeta:
    return meta if isinstance(meta, SessionMeta) else SessionMeta.model_validate(dict(meta))


def _front_matter(meta: SessionMeta) -> dict[str, Any]:
    data = meta.model_dump()
    front: dict[str, Any] = {"title": meta.title}
    for key in _FIELD_ORDER[1:]:
        value = data.get(key)
        if key == "kind":
            front[key] = value or KIND_SESSION
        elif key == "duration_s":
            if value:
                front[key] = int(value) if float(value).is_integer() else round(float(value), 1)
        elif value not in ("", None, [], 0):
            front[key] = value
    for key, value in data.items():
        if key not in front and key not in _FIELD_ORDER and value is not None:
            front[key] = value
    return front


def render_session(
    meta: SessionMeta | Mapping[str, Any], body: str, distilled: str | None = None
) -> str:
    """Render front matter, ``# Title``, an optional distillation and the transcript."""
    model = _as_meta(meta)
    parts = [
        "---",
        yaml.safe_dump(_front_matter(model), sort_keys=False, allow_unicode=True, width=200).rstrip(
            "\n"
        ),
        "---",
        "",
        f"# {model.title}",
        "",
    ]
    if distilled and distilled.strip():
        parts += [distilled.strip(), ""]
    parts += ["## Transcript", "", body.strip(), ""]
    return "\n".join(parts)


def session_path(knowledge_dir: str | Path, meta: SessionMeta | Mapping[str, Any]) -> Path:
    """Return a free ``sessions/<event-slug|misc>/<slug>.md`` path (numbered up)."""
    model = _as_meta(meta)
    event_slug = slugify(model.event) if model.event.strip() else MISC_EVENT
    directory = Path(knowledge_dir) / SESSIONS_DIR / event_slug
    stem = slugify(model.title)
    path = directory / f"{stem}.md"
    counter = 2
    while path.exists():
        path = directory / f"{stem}-{counter}.md"
        counter += 1
    return path


def write_session(
    knowledge_dir: str | Path,
    meta: SessionMeta | Mapping[str, Any],
    body: str,
    distilled: str | None = None,
) -> Path:
    """Write one session file below ``knowledge_dir`` and return its path."""
    model = _as_meta(meta)
    path = session_path(knowledge_dir, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_session(model, body, distilled), encoding="utf-8")
    return path
