"""Webhooks ElevenLabs calls when something happened outside our process.

Right now that is the post-call transcription: when a conversation ends,
ElevenLabs posts the whole transcript here.  We keep the raw payload for the
record and render a markdown transcript into the knowledge directory, so that
what was said in the dome becomes part of Gaia's collective memory on the next
ingest — optionally straight away, in a background task.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException, Request, status

from gaia.api import state as app_state

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/webhooks", tags=["webhooks"])

#: Header ElevenLabs signs its webhook bodies with: ``t=<unix>,v0=<hex digest>``.
SIGNATURE_HEADER = "ElevenLabs-Signature"

#: Signatures older than this are refused, so a captured request cannot be replayed.
MAX_SIGNATURE_AGE_S = 30 * 60

#: The only event type we act on; everything else is acknowledged and dropped.
POST_CALL_TYPE = "post_call_transcription"

#: How the two sides of the conversation are named in the rendered transcript.
SPEAKERS = {"user": "Visitor", "agent": "Gaia"}

_UNSAFE_ID = re.compile(r"[^A-Za-z0-9._-]")


# ----------------------------------------------------------------- signature


def verify_signature(secret: str, header: str | None, body: bytes, now: float) -> bool:
    """Return whether ``header`` is a valid, fresh signature of ``body``.

    The header is ``t=<unix seconds>,v0=<hex>`` where the digest is
    ``HMAC-SHA256(secret, f"{t}.{body}")``.  A missing, malformed, stale or
    mismatching signature is simply ``False`` — the caller decides the status
    code.
    """
    if not secret or not header:
        return False
    parts = dict(piece.strip().split("=", 1) for piece in header.split(",") if "=" in piece)
    timestamp, digest = parts.get("t"), parts.get("v0")
    if not timestamp or not digest:
        return False
    try:
        issued_at = int(timestamp)
    except ValueError:
        return False
    if now - issued_at > MAX_SIGNATURE_AGE_S:
        return False
    expected = hmac.new(
        secret.encode("utf-8"), f"{timestamp}.".encode() + body, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, digest.strip())


def _authenticate(request: Request, body: bytes) -> None:
    """Raise unless the request is signed.

    Without a secret the endpoint does not exist (404), unless
    ``webhook_allow_unsigned`` opts into the unverified dev mode.
    """
    settings = request.app.state.settings
    secret = settings.elevenlabs_webhook_secret
    if not secret:
        if not settings.webhook_allow_unsigned:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Webhook disabled")
        logger.warning("GAIA_ELEVENLABS_WEBHOOK_SECRET is empty — accepting an unverified webhook")
        return
    if not verify_signature(secret, request.headers.get(SIGNATURE_HEADER), body, time.time()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing webhook signature",
        )


# -------------------------------------------------------------------- routes


@router.post("/elevenlabs/post-call")
async def post_call(request: Request) -> dict[str, Any]:
    """Persist a finished conversation and fold it into the knowledge base."""
    raw = await request.body()
    _authenticate(request, raw)

    try:
        payload = json.loads(raw or b"{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Body is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Body must be a JSON object")

    event_type = payload.get("type")
    if event_type != POST_CALL_TYPE:
        logger.info("Ignoring ElevenLabs webhook of type %r", event_type)
        return {"ok": True, "ignored": event_type}

    data = payload.get("data") or {}
    conversation_id = _safe_id(str(data.get("conversation_id") or ""))
    if not conversation_id:
        raise HTTPException(status_code=400, detail="Payload has no conversation_id")

    settings = request.app.state.settings
    raw_path = _write_raw(settings.data_dir, conversation_id, raw)
    transcript_path = _write_transcript(settings.knowledge_dir, conversation_id, data)
    logger.info("Logged conversation %s to %s", conversation_id, transcript_path)

    await app_state.notify(
        request,
        "conversation_ended",
        conversation_id=conversation_id,
        turns=len(data.get("transcript") or []),
    )
    bus = app_state.get(request, "bus")
    if bus is not None:
        bus.publish(
            "conversation_logged",
            conversation_id=conversation_id,
            path=str(transcript_path),
        )

    ingesting = _schedule_ingest(request)
    return {
        "ok": True,
        "conversation_id": conversation_id,
        "raw_path": str(raw_path),
        "path": str(transcript_path),
        "ingesting": ingesting,
    }


# ------------------------------------------------------------------ writing


def _safe_id(conversation_id: str) -> str:
    """Reduce an id from the payload to something safe to put in a filename."""
    cleaned = _UNSAFE_ID.sub("_", conversation_id.strip()).lstrip(".")
    return cleaned[:128]


def _write_raw(data_dir: Path, conversation_id: str, raw: bytes) -> Path:
    """Keep the untouched payload under ``data/conversations`` for the record."""
    path = Path(data_dir) / "conversations" / f"{conversation_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return path


def _write_transcript(knowledge_dir: Path, conversation_id: str, data: dict[str, Any]) -> Path:
    """Render the conversation as an ingestable markdown document."""
    metadata = data.get("metadata") or {}
    analysis = data.get("analysis") or {}
    date = _date_of(metadata.get("start_time_unix_secs"))
    front_matter = {
        "title": f"Conversation {date} {conversation_id[:8]}",
        "date": date,
        "source": "elevenlabs",
        "conversation_id": conversation_id,
        "duration_secs": _int_or_zero(metadata.get("call_duration_secs")),
        "summary": str(analysis.get("transcript_summary") or "").strip(),
    }
    document = "\n".join(
        [
            "---",
            yaml.safe_dump(front_matter, sort_keys=False, allow_unicode=True).rstrip("\n"),
            "---",
            "",
            "## Summary",
            "",
            front_matter["summary"] or "No summary was provided for this conversation.",
            "",
            "## Transcript",
            "",
            _render_transcript(data.get("transcript")),
            "",
        ]
    )
    path = Path(knowledge_dir) / "conversations" / f"{date}_{conversation_id}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
    return path


def _render_transcript(turns: Any) -> str:
    """Turn the ElevenLabs turn list into ``**Speaker:** text`` paragraphs."""
    if not isinstance(turns, list):
        return ""
    lines: list[str] = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        message = str(turn.get("message") or "").strip()
        if not message:
            continue  # tool calls and interruptions carry no spoken words
        role = str(turn.get("role") or "").lower()
        speaker = SPEAKERS.get(role, role.title() or "Unknown")
        lines.append(f"**{speaker}:** {message}")
    return "\n\n".join(lines)


def _date_of(unix_secs: Any) -> str:
    """Format a unix timestamp as ``YYYY-MM-DD``, falling back to today."""
    try:
        moment = datetime.fromtimestamp(int(unix_secs), tz=UTC)
    except (TypeError, ValueError, OSError, OverflowError):
        moment = datetime.now(UTC)
    return moment.date().isoformat()


def _int_or_zero(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


# ------------------------------------------------------------------ ingest


def _schedule_ingest(request: Request) -> bool:
    """Kick off an incremental ingest in the background; report whether we did."""
    settings = request.app.state.settings
    store = app_state.get(request, "store")
    search = app_state.get(request, "search")
    embedder = getattr(search, "embedder", None)
    if not settings.ingest_on_webhook or store is None or embedder is None:
        return False
    asyncio.create_task(_ingest(store, embedder, settings))
    return True


async def _ingest(store: Any, embedder: Any, settings: Any) -> None:
    """Run one incremental ingest so the new transcript becomes searchable."""
    from gaia.rag.ingest import incremental_ingest

    await incremental_ingest(store, embedder, settings)
