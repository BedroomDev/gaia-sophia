"""Transcribe audio and video recordings into session markdown.

Every recording is converted with ffmpeg to Opus mono at 24 kbit/s and cut
into pieces of ``transcribe_piece_minutes`` (default 240 min).  Each piece goes
to ElevenLabs Scribe (diarised, word timestamps) or, without a key, to a local
faster-whisper model.  The raw answer of every finished piece is cached under
``data/transcribe/<sha1(path|size|mtime)>/piece_NNN.json``, so an interrupted
run resumes where it stopped and never pays for a piece twice.  A written
session is recorded in ``data/transcribe/manifest.json`` and skipped next time.

Speaker ids are only consistent within one piece, so from piece 2 onwards the
transcript carries a ``## Part n (hh:mm:ss)`` heading, and ``--speakers`` names
are only applied to single-piece recordings.

Exposed as the ``gaia-transcribe`` CLI.  ``--dry-run`` lists durations and the
Scribe cost estimate (0.22 $/h) without extracting or uploading anything.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from gaia.config import Settings, get_settings
from gaia.rag.formats import Turn, merge_turns, parse_scribe
from gaia.rag.schema import (
    KIND_SESSION,
    SessionMeta,
    folder_defaults,
    format_timestamp,
    turns_to_markdown,
    write_session,
)

logger = logging.getLogger(__name__)

SCRIBE_URL = "https://api.elevenlabs.io/v1/speech-to-text"
SCRIBE_TIMEOUT_S = 1800.0
SCRIBE_RETRIES = 2
#: Seconds before the first retry; doubled for each further one.
RETRY_BACKOFF_S = 5.0
SCRIBE_MAX_SPEAKERS = 32
SCRIBE_MAX_KEYTERMS = 1000
SCRIBE_KEYTERM_MAX_CHARS = 50
#: ElevenLabs Scribe price per hour of audio.
COST_PER_HOUR_USD = 0.22

#: Bytes hashed from the head and from the tail of a recording for its cache key.
KEY_EDGE_BYTES = 4 * 1024 * 1024

#: A trailing piece shorter than this is folded into the previous one.
MIN_TAIL_S = 60.0

ENGINE_AUTO = "auto"
ENGINE_SCRIBE = "scribe"
ENGINE_WHISPER = "whisper"
ENGINES = (ENGINE_AUTO, ENGINE_SCRIBE, ENGINE_WHISPER)

ACTION_TRANSCRIBED = "transcribed"
ACTION_SKIPPED = "skipped"
ACTION_DRY_RUN = "dry-run"
ACTION_FAILED = "failed"

CACHE_DIR = "transcribe"
MANIFEST = "manifest.json"
PIECE_AUDIO_SUFFIX = ".ogg"
INBOX_DIR = "inbox"

MEDIA_SUFFIXES = frozenset(
    {
        ".aac",
        ".aif",
        ".aiff",
        ".amr",
        ".avi",
        ".flac",
        ".m4a",
        ".m4v",
        ".mkv",
        ".mov",
        ".mp3",
        ".mp4",
        ".mpeg",
        ".mpg",
        ".mts",
        ".oga",
        ".ogg",
        ".opus",
        ".wav",
        ".webm",
        ".wma",
        ".wmv",
    }
)

#: Meta keys that steer the engine instead of landing in the front matter.
_ENGINE_KEYS = ("num_speakers", "keyterms")

_DATE_IN_NAME = re.compile(r"(?<!\d)(\d{4})[-_.](\d{2})[-_.](\d{2})(?!\d)")

MISSING_FASTER_WHISPER = (
    "faster-whisper is not installed: run `uv sync --extra stt` "
    "or use --engine scribe with GAIA_ELEVENLABS_API_KEY set"
)

Run = Callable[..., Any]


class FileResult(BaseModel):
    """What happened to one recording."""

    source: str
    action: str
    output: str = ""
    engine: str = ""
    duration_s: float = 0.0
    pieces: int = 0
    cached_pieces: int = 0
    cost_usd: float = 0.0
    distilled: bool = False
    error: str = ""


# ------------------------------------------------------------------ ffmpeg


def probe_duration(path: str | Path, run: Run = subprocess.run) -> float:
    """Return a media file's duration in seconds (via ffprobe)."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        proc = run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError("ffprobe not found — install ffmpeg") from exc
    if proc.returncode != 0:
        raise ValueError(f"ffprobe failed for {path}: {_tail(proc.stderr)}")
    try:
        duration = float(str(proc.stdout).strip().splitlines()[0])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"ffprobe reported no duration for {path}") from exc
    if duration != duration or duration < 0:  # NaN or negative
        raise ValueError(f"ffprobe reported no duration for {path}")
    return duration


def extract_audio(
    src: str | Path,
    dst: str | Path,
    start_s: float | None = None,
    duration_s: float | None = None,
    run: Run = subprocess.run,
) -> Path:
    """Write (a slice of) ``src`` as Opus mono 16 kHz 24 kbit/s to ``dst``."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error"]
    if start_s:
        cmd += ["-ss", f"{start_s:.3f}"]
    cmd += ["-i", str(src)]
    if duration_s:
        cmd += ["-t", f"{duration_s:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "24k", str(dst)]
    try:
        proc = run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg not found — install ffmpeg") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {src}: {_tail(proc.stderr)}")
    return dst


def plan_pieces(duration_s: float, piece_s: float) -> list[tuple[float, float]]:
    """Cut ``duration_s`` into ``(start, length)`` pieces of at most ``piece_s``.

    A tail shorter than :data:`MIN_TAIL_S` is folded into the previous piece.
    """
    duration_s = max(float(duration_s or 0.0), 0.0)
    if piece_s <= 0 or duration_s <= piece_s:
        return [(0.0, duration_s)]
    pieces: list[tuple[float, float]] = []
    start = 0.0
    while start < duration_s:
        length = min(piece_s, duration_s - start)
        pieces.append((start, length))
        start += length
    if len(pieces) > 1 and pieces[-1][1] < MIN_TAIL_S:
        tail = pieces.pop()
        prev_start, prev_len = pieces.pop()
        pieces.append((prev_start, prev_len + tail[1]))
    return pieces


def estimate_cost(duration_s: float, engine: str) -> float:
    """Scribe cost in USD for ``duration_s`` seconds (local Whisper is free)."""
    if engine != ENGINE_SCRIBE:
        return 0.0
    return round(max(duration_s, 0.0) / 3600.0 * COST_PER_HOUR_USD, 4)


# ------------------------------------------------------------------ engines


async def scribe_piece(
    client: httpx.AsyncClient,
    api_key: str,
    audio: bytes | str | Path,
    *,
    model: str,
    diarize: bool,
    num_speakers: int | None,
    language: str | None,
    tag_audio_events: bool,
    keyterms: Iterable[str] | None,
) -> dict[str, Any]:
    """Send one audio piece to ElevenLabs Scribe and return its JSON answer.

    Retries twice on 429/5xx and transport errors; raises ``RuntimeError``
    when the piece cannot be transcribed.
    """
    data_bytes = audio if isinstance(audio, bytes) else Path(audio).read_bytes()
    filename = "audio.ogg" if isinstance(audio, bytes) else Path(audio).name
    form: dict[str, Any] = {
        "model_id": model,
        "diarize": _flag(diarize),
        "timestamps_granularity": "word",
        "tag_audio_events": _flag(tag_audio_events),
    }
    if num_speakers:
        form["num_speakers"] = str(max(1, min(int(num_speakers), SCRIBE_MAX_SPEAKERS)))
    if language:
        form["language_code"] = language
    terms = clean_keyterms(keyterms or [])
    if terms:
        form["keyterms"] = terms
    headers = {"xi-api-key": api_key}
    last_error = ""
    for attempt in range(SCRIBE_RETRIES + 1):
        if attempt:
            await asyncio.sleep(RETRY_BACKOFF_S * 2 ** (attempt - 1))
        try:
            response = await client.post(
                SCRIBE_URL,
                headers=headers,
                data=form,
                files={"file": (filename, data_bytes, "audio/ogg")},
                timeout=SCRIBE_TIMEOUT_S,
            )
        except httpx.TransportError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Scribe request failed (%s), attempt %d", last_error, attempt + 1)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            last_error = f"HTTP {response.status_code}"
            logger.warning("Scribe answered %s, attempt %d", last_error, attempt + 1)
            continue
        if response.status_code >= 400:
            raise RuntimeError(f"Scribe HTTP {response.status_code}: {_tail(response.text)}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError("Scribe returned no JSON") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("words"), list):
            raise RuntimeError("Scribe answer has no 'words' list")
        return payload
    raise RuntimeError(f"Scribe gave up after {SCRIBE_RETRIES + 1} attempts ({last_error})")


@lru_cache(maxsize=2)
def _whisper_model(model_name: str) -> Any:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(MISSING_FASTER_WHISPER) from exc
    logger.info("loading faster-whisper %r", model_name)
    return WhisperModel(model_name, device="auto", compute_type="int8")


def _whisper_blocking(audio: str, model_name: str, language: str | None) -> dict[str, Any]:
    model = _whisper_model(model_name)
    segments, info = model.transcribe(audio, language=language or None, vad_filter=True)
    return {
        "language_code": getattr(info, "language", "") or (language or ""),
        "segments": [
            {"start": float(s.start), "end": float(s.end), "text": str(s.text).strip()}
            for s in segments
        ],
    }


async def whisper_piece(audio: str | Path, model_name: str, language: str | None) -> dict[str, Any]:
    """Transcribe one audio piece locally: ``{segments: [{start, end, text}], language_code}``."""
    return await asyncio.to_thread(_whisper_blocking, str(audio), model_name, language)


def resolve_engine(engine: str | None, settings: Settings) -> str:
    """``auto`` means Scribe with an ElevenLabs key, local Whisper without."""
    choice = (engine or settings.transcribe_engine or ENGINE_AUTO).strip().lower()
    if choice not in ENGINES:
        raise ValueError(f"unknown engine {choice!r} (auto|scribe|whisper)")
    if choice == ENGINE_AUTO:
        return ENGINE_SCRIBE if settings.elevenlabs_api_key else ENGINE_WHISPER
    return choice


# ------------------------------------------------------------------ helpers


def clean_keyterms(terms: Iterable[str]) -> list[str]:
    """Deduplicate key terms and keep Scribe's limits (≤1000, each <50 chars)."""
    seen: set[str] = set()
    kept: list[str] = []
    for raw in terms:
        term = " ".join(str(raw).split())
        if not term or term.lower() in seen:
            continue
        if len(term) >= SCRIBE_KEYTERM_MAX_CHARS:
            logger.warning("key term too long for Scribe, dropped: %r", term)
            continue
        seen.add(term.lower())
        kept.append(term)
    if len(kept) > SCRIBE_MAX_KEYTERMS:
        logger.warning("%d key terms, Scribe takes %d", len(kept), SCRIBE_MAX_KEYTERMS)
        kept = kept[:SCRIBE_MAX_KEYTERMS]
    return kept


def load_keyterms(path: str | Path) -> list[str]:
    """Read key terms, one per line; blank lines and ``#`` comments are skipped."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return clean_keyterms(
        line for line in lines if line.strip() and not line.lstrip().startswith("#")
    )


def cache_key(path: str | Path) -> str:
    """Content key: ``sha1(size| + first 4 MiB + last 4 MiB)``.

    Independent of path and mtime, so a copied, moved or re-checked-out
    archive keeps its cache and is never paid for twice.  Files up to 8 MiB
    are hashed whole.
    """
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as handle:
        if size <= 2 * KEY_EDGE_BYTES:
            content = handle.read()
        else:
            head = handle.read(KEY_EDGE_BYTES)
            handle.seek(size - KEY_EDGE_BYTES)
            content = head + handle.read(KEY_EDGE_BYTES)
    return hashlib.sha1(f"{size}|".encode() + content).hexdigest()


def legacy_cache_key(path: str | Path) -> str:
    """The former ``sha1(path|size|mtime)`` key, still honoured for old caches."""
    path = Path(path)
    stat = path.stat()
    raw = f"{path.resolve()}|{stat.st_size}|{int(stat.st_mtime)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def resolve_cache_key(path: str | Path, cache_root: Path, manifest: dict[str, Any]) -> str:
    """Content key, unless only the legacy key has a cache dir or manifest entry."""
    key = cache_key(path)
    if key in manifest or (cache_root / key).is_dir():
        return key
    legacy = legacy_cache_key(path)
    if legacy in manifest or (cache_root / legacy).is_dir():
        return legacy
    return key


def _flag(value: bool) -> str:
    return "true" if value else "false"


def _tail(text: Any, limit: int = 300) -> str:
    return " ".join(str(text or "").split())[-limit:]


def _str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.split(",")
    return [str(item).strip() for item in value if str(item).strip()]


def _title_of(path: Path) -> str:
    stem = _DATE_IN_NAME.sub(" ", path.stem)
    title = " ".join(re.sub(r"[_\-]+", " ", stem).split())
    return title[:1].upper() + title[1:] if title else path.stem


def _date_of(path: Path) -> str:
    match = _DATE_IN_NAME.search(path.stem)
    return "-".join(match.groups()) if match else ""


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(path: Path, data: Any) -> None:
    """Write JSON atomically (tmp + ``os.replace``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _load_manifest(cache_root: Path) -> dict[str, Any]:
    data = _read_json(cache_root / MANIFEST)
    return data if isinstance(data, dict) else {}


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def default_root(path: Path, knowledge_dir: Path, fallback: Path | None = None) -> Path:
    """Folder whose ``_meta.yaml`` chain applies to ``path``.

    Files below ``knowledge/inbox`` use the inbox (so its first sub-folder is
    the event); everything else uses ``fallback`` (the folder given on the
    command line) or the file's own folder.
    """
    inbox = Path(knowledge_dir) / INBOX_DIR
    try:
        path.resolve().relative_to(inbox.resolve())
        return inbox
    except ValueError:
        return Path(fallback) if fallback is not None else path.parent


def build_meta(
    path: Path, root: Path, overrides: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge CLI overrides > ``_meta.yaml`` defaults > guesses from the filename.

    Returns ``(meta, engine_options)``; ``num_speakers`` and ``keyterms`` are
    engine options and never land in the front matter.
    """
    merged: dict[str, Any] = {"title": _title_of(path), "date": _date_of(path)}
    for layer in (folder_defaults(path, root), overrides):
        for key, value in layer.items():
            if value not in (None, "", []):
                merged[key] = value
    options = {key: merged.pop(key) for key in _ENGINE_KEYS if key in merged}
    merged["speakers"] = _str_list(merged.get("speakers"))
    merged["kind"] = KIND_SESSION
    return merged, options


def piece_turns(
    payload: dict[str, Any], offset_s: float, names: dict[str, str] | None
) -> list[Turn]:
    """Turns of one cached piece (Scribe words or Whisper segments)."""
    if isinstance(payload.get("words"), list):
        return parse_scribe(payload, offset_s=offset_s, speaker_names=names)
    turns = [
        Turn(str(seg.get("text") or "").strip(), None, float(seg.get("start") or 0.0) + offset_s)
        for seg in payload.get("segments") or []
        if isinstance(seg, dict) and str(seg.get("text") or "").strip()
    ]
    return merge_turns(turns)


def render_body(payloads: list[tuple[float, dict[str, Any]]], names: dict[str, str] | None) -> str:
    """Join the pieces; from piece 2 on each starts with ``## Part n (hh:mm:ss)``."""
    blocks: list[str] = []
    for index, (offset, payload) in enumerate(payloads):
        text = turns_to_markdown(piece_turns(payload, offset, names))
        if index:
            blocks.append(f"## Part {index + 1} ({format_timestamp(offset)})")
        if text:
            blocks.append(text)
    return "\n\n".join(blocks)


# ------------------------------------------------------------------ one file


async def transcribe_file(
    path: str | Path,
    settings: Settings,
    *,
    overrides: dict[str, Any] | None = None,
    engine: str | None = None,
    client: httpx.AsyncClient | None = None,
    run: Run | None = None,
    dry_run: bool = False,
    distill: bool = False,
    root: str | Path | None = None,
) -> FileResult:
    """Transcribe one recording into ``knowledge/sessions/…`` (never raises)."""
    path = Path(path)
    result = FileResult(source=str(path), action=ACTION_FAILED)
    try:
        return await _transcribe(
            path, settings, overrides or {}, engine, client, run, dry_run, distill, root, result
        )
    except Exception as exc:  # one broken file must not stop a folder run
        logger.warning("transcription failed for %s", path, exc_info=True)
        result.action = ACTION_FAILED
        result.error = str(exc) or type(exc).__name__
        return result


async def _transcribe(
    path: Path,
    settings: Settings,
    overrides: dict[str, Any],
    engine: str | None,
    client: httpx.AsyncClient | None,
    run: Run | None,
    dry_run: bool,
    distill: bool,
    root: str | Path | None,
    result: FileResult,
) -> FileResult:
    run = run or subprocess.run
    chosen = resolve_engine(engine, settings)
    result.engine = chosen
    if chosen == ENGINE_SCRIBE and not settings.elevenlabs_api_key and not dry_run:
        raise RuntimeError("engine scribe needs GAIA_ELEVENLABS_API_KEY")
    cache_root = Path(settings.data_dir) / CACHE_DIR
    manifest = _load_manifest(cache_root)
    key = resolve_cache_key(path, cache_root, manifest)
    done = manifest.get(key)
    if isinstance(done, dict) and done.get("output"):
        output = Path(settings.knowledge_dir) / str(done["output"])
        if output.is_file():
            result.action = ACTION_SKIPPED
            result.output = str(output)
            result.duration_s = float(done.get("duration_s") or 0.0)
            return result

    duration = probe_duration(path, run=run)
    pieces = plan_pieces(duration, max(int(settings.transcribe_piece_minutes), 1) * 60.0)
    result.duration_s = duration
    result.pieces = len(pieces)
    result.cost_usd = estimate_cost(duration, chosen)
    piece_dir = cache_root / key
    cached = [piece_dir / f"piece_{i:03d}.json" for i in range(len(pieces))]
    result.cached_pieces = sum(1 for file in cached if _read_json(file) is not None)
    if dry_run:
        result.action = ACTION_DRY_RUN
        return result

    root_dir = default_root(path, Path(settings.knowledge_dir), Path(root) if root else None)
    meta, options = build_meta(path, root_dir, overrides)
    language = str(meta.get("language") or "") or None
    names: dict[str, str] | None = None
    if meta["speakers"]:
        if len(pieces) == 1:
            names = {f"speaker_{i}": name for i, name in enumerate(meta["speakers"])}
        else:
            logger.warning(
                "%s has %d pieces — speaker ids differ per piece, names are not mapped",
                path.name,
                len(pieces),
            )
    keyterms = options.get("keyterms")
    if isinstance(keyterms, str):
        keyterms = _str_list(keyterms)
    num_speakers = options.get("num_speakers")

    owned: httpx.AsyncClient | None = None
    if chosen == ENGINE_SCRIBE and client is None:
        owned = client = httpx.AsyncClient(timeout=SCRIBE_TIMEOUT_S)
    payloads: list[tuple[float, dict[str, Any]]] = []
    try:
        for index, (start, length) in enumerate(pieces):
            label = f"{path.name} piece {index + 1}/{len(pieces)}"
            payload = _read_json(cached[index])
            if isinstance(payload, dict):
                _progress(f"[{label}] cached")
                payloads.append((start, payload))
                continue
            _progress(f"[{label}] {format_timestamp(start)} +{format_timestamp(length)} → {chosen}")
            audio = piece_dir / f"piece_{index:03d}{PIECE_AUDIO_SUFFIX}"
            single = len(pieces) == 1
            await asyncio.to_thread(
                extract_audio,
                path,
                audio,
                None if single else start,
                None if single else length,
                run,
            )
            try:
                if chosen == ENGINE_SCRIBE:
                    assert client is not None
                    payload = await scribe_piece(
                        client,
                        settings.elevenlabs_api_key,
                        audio,
                        model=settings.scribe_model,
                        diarize=settings.transcribe_diarize,
                        num_speakers=int(num_speakers) if num_speakers else None,
                        language=language,
                        tag_audio_events=settings.transcribe_tag_audio_events,
                        keyterms=keyterms,
                    )
                else:
                    payload = await whisper_piece(
                        audio, settings.transcribe_whisper_model, language
                    )
            finally:
                audio.unlink(missing_ok=True)
            _write_json(cached[index], payload)
            payloads.append((start, payload))
            _progress(f"[{label}] done")
    finally:
        if owned is not None:
            await owned.aclose()

    body = render_body(payloads, names)
    if not body.strip():
        raise ValueError("no speech recognised")
    if not meta.get("language"):
        detected = next(
            (str(p.get("language_code") or "") for _, p in payloads if p.get("language_code")), ""
        )
        meta["language"] = detected
    meta["source"] = f"transcribe:{chosen}"
    meta["duration_s"] = round(duration, 1)
    meta.setdefault("original", _original_of(path, root_dir))

    distilled: str | None = None
    if distill:
        distilled = await asyncio.to_thread(_distill, body, str(meta["title"]), settings)
    session = SessionMeta.model_validate(meta)
    output = write_session(settings.knowledge_dir, session, body, distilled)

    manifest = _load_manifest(cache_root)
    manifest[key] = {
        "source": str(path),
        "output": _relative(output, Path(settings.knowledge_dir)),
        "engine": chosen,
        "duration_s": round(duration, 1),
    }
    _write_json(cache_root / MANIFEST, manifest)
    result.action = ACTION_TRANSCRIBED
    result.output = str(output)
    result.distilled = distilled is not None
    return result


def _original_of(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve().parent).as_posix()
    except ValueError:
        return path.name


def _relative(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return str(path)


def _distill(body: str, title: str, settings: Settings) -> str | None:
    from gaia.rag.distill import DISTILL_CACHE_DIR, distill_long

    with httpx.Client() as client:
        return distill_long(
            body,
            title,
            client,
            api_key=settings.openrouter_api_key,
            model=settings.distill_model or settings.llm_model,
            section_words=settings.distill_section_words,
            concurrency=settings.distill_concurrency,
            cache_dir=Path(settings.data_dir) / DISTILL_CACHE_DIR,
        )


# ------------------------------------------------------------------ CLI


def collect_media(
    paths: Iterable[str | Path], recursive: bool = False
) -> list[tuple[Path, Path | None]]:
    """Expand paths into ``(file, root)`` pairs; directories give their media files.

    A directory argument is the ``_meta.yaml`` root of its files; a single file
    gets ``None`` (see :func:`default_root`).
    """
    found: list[tuple[Path, Path | None]] = []
    for raw in paths:
        path = Path(raw)
        if path.is_file():
            found.append((path, None))
            continue
        if not path.is_dir():
            logger.warning("not found: %s", path)
            continue
        candidates = path.rglob("*") if recursive else path.iterdir()
        for file in sorted(candidates):
            relative = file.relative_to(path).parts
            if any(part.startswith(".") for part in relative):
                continue
            if file.is_file() and file.suffix.lower() in MEDIA_SUFFIXES:
                found.append((file, path))
    return found


def format_result(result: FileResult) -> str:
    duration = format_timestamp(result.duration_s)
    line = f"{result.action:<11} {result.source}  [{duration}, {result.pieces} piece(s)"
    if result.engine:
        line += f", {result.engine}"
    if result.cost_usd:
        line += f", ~${result.cost_usd:.2f}"
    if result.cached_pieces:
        line += f", {result.cached_pieces} cached"
    line += "]"
    if result.output:
        line += f" -> {result.output}"
    if result.distilled:
        line += "  +distilled"
    if result.error:
        line += f"  ({result.error})"
    return line


def _overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for key in ("event", "date", "location", "language", "session", "title"):
        value = getattr(args, key, None)
        if value:
            overrides[key] = value
    if args.speakers:
        overrides["speakers"] = _str_list(args.speakers)
    if args.num_speakers:
        overrides["num_speakers"] = args.num_speakers
    if args.keyterms:
        overrides["keyterms"] = load_keyterms(args.keyterms)
    return overrides


async def _run(args: argparse.Namespace, settings: Settings, overrides: dict[str, Any]) -> int:
    files = collect_media(args.paths, recursive=args.recursive)
    if not files:
        print("no audio or video files found")
        return 1
    results: list[FileResult] = []
    client: httpx.AsyncClient | None = None
    try:
        if not args.dry_run and resolve_engine(args.engine, settings) == ENGINE_SCRIBE:
            client = httpx.AsyncClient(timeout=SCRIBE_TIMEOUT_S)
        for index, (file, root) in enumerate(files, 1):
            _progress(f"[{index}/{len(files)}] {file}")
            result = await transcribe_file(
                file,
                settings,
                overrides=overrides,
                engine=args.engine,
                client=client,
                dry_run=args.dry_run,
                distill=args.distill,
                root=root,
            )
            results.append(result)
            print(format_result(result), flush=True)
    finally:
        if client is not None:
            await client.aclose()
    total_s = sum(r.duration_s for r in results if r.action in (ACTION_DRY_RUN, ACTION_TRANSCRIBED))
    total_cost = sum(
        r.cost_usd for r in results if r.action in (ACTION_DRY_RUN, ACTION_TRANSCRIBED)
    )
    counts: dict[str, int] = {}
    for r in results:
        counts[r.action] = counts.get(r.action, 0) + 1
    summary = ", ".join(f"{n} {action}" for action, n in sorted(counts.items()))
    print(f"total: {summary}; {format_timestamp(total_s)} of audio, ~${total_cost:.2f}")
    return 1 if counts.get(ACTION_FAILED) else 0


def main(argv: list[str] | None = None) -> int:
    """``gaia-transcribe`` entry point."""
    parser = argparse.ArgumentParser(
        prog="gaia-transcribe",
        description="Transcribe audio/video recordings into knowledge/sessions/ markdown.",
    )
    parser.add_argument("paths", nargs="+", help="audio/video files or folders")
    parser.add_argument("--recursive", action="store_true", help="descend into sub-folders")
    parser.add_argument("--event", help="event name (default: first folder below the root)")
    parser.add_argument("--date", help="session date, YYYY-MM-DD")
    parser.add_argument("--location", help="where the session took place")
    parser.add_argument("--language", help="language code passed to the engine (default: detect)")
    parser.add_argument("--session", help="session label")
    parser.add_argument("--title", help="session title (default: from the filename)")
    parser.add_argument("--num-speakers", type=int, help="expected number of speakers (≤32)")
    parser.add_argument(
        "--speakers", help='names for Speaker 1..n, e.g. "Anna,Ben" (single-piece files only)'
    )
    parser.add_argument("--engine", choices=ENGINES, help="override GAIA_TRANSCRIBE_ENGINE")
    parser.add_argument("--keyterms", type=Path, help="file with one key term per line (Scribe)")
    parser.add_argument("--distill", action="store_true", help="add an LLM summary (OpenRouter)")
    parser.add_argument(
        "--dry-run", action="store_true", help="list durations and cost estimate, upload nothing"
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(), format="%(levelname)s %(name)s: %(message)s"
    )
    try:
        overrides = _overrides(args)
        return asyncio.run(_run(args, settings, overrides))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
