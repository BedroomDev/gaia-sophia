"""Read-only views on the installation's inner life.

These are GETs without the tool secret: they expose nothing that can change the
installation, and a dashboard in the tent should be able to just open them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse

from gaia.api import state as app_state

logger = logging.getLogger(__name__)

router = APIRouter(tags=["heartbeat"])

#: How often the SSE stream emits an unsolicited ``vitals`` event.
VITALS_INTERVAL_S = 2.0

#: Longest the SSE loop waits before checking for a disconnect or a shutdown.
POLL_S = 0.5


@router.get("/heartbeat")
async def heartbeat(request: Request) -> dict[str, Any] | None:
    """Current vitals, or ``null`` when no heartbeat engine is running."""
    return await app_state.vitals(request)


@router.get("/heartbeat/stream")
async def heartbeat_stream(request: Request) -> StreamingResponse:
    """Server-sent events: every bus event, plus vitals on a fixed interval."""
    return StreamingResponse(
        _events(request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/events")
async def events(request: Request, n: int = Query(default=100, ge=1, le=1000)) -> dict[str, Any]:
    """The last ``n`` events the bus saw, oldest first."""
    bus = app_state.get(request, "bus")
    history = bus.history(n) if bus is not None else []
    return {"events": [event.model_dump(mode="json") for event in history]}


async def _events(request: Request) -> AsyncIterator[str]:
    bus = app_state.get(request, "bus")
    if bus is None:
        yield _frame("error", {"detail": "No event bus available"})
        return
    queue = bus.subscribe()
    last_vitals = 0.0
    try:
        while True:
            if _stopping(request) or await request.is_disconnected():
                break
            now = time.monotonic()
            if now - last_vitals >= VITALS_INTERVAL_S:
                last_vitals = now
                yield _frame("vitals", await app_state.vitals(request))
            # Never wait longer than POLL_S, so a stopping server is noticed quickly.
            remaining = VITALS_INTERVAL_S - (time.monotonic() - last_vitals)
            timeout = min(POLL_S, max(0.05, remaining))
            try:
                event = await asyncio.wait_for(queue.get(), timeout=timeout)
            except TimeoutError:
                continue
            yield _frame(event.type, {**event.data, "ts": event.ts.isoformat()})
    except asyncio.CancelledError:  # pragma: no cover - client went away mid-await
        raise
    finally:
        bus.unsubscribe(queue)


def _stopping(request: Request) -> bool:
    """Whether the server is shutting down (set by ``GaiaServer.handle_exit``)."""
    return bool(getattr(request.app.state, "stopping", False))


def _frame(event_type: str, payload: Any) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload, default=str)}\n\n"
