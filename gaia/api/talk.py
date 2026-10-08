"""Talking to Gaia from a browser: the ``/talk`` page and its WebSocket.

``GET /talk`` serves the page, ``GET /talk/status`` reports whether a browser
may talk right now, and ``/talk/ws`` carries one conversation — the protocol
lives in :mod:`gaia.conversation.web`.  The Basic Auth middleware guards the
handshake like every page; the socket additionally refuses handshakes a browser
marks as cross-site (the same policy as ``verify_same_site``, deliberately no
Origin/Host comparison because of the reverse proxy in front).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Any

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from starlette.websockets import WebSocketState

from gaia.api import dashboard as dashboard_api
from gaia.conversation.web import (
    CLOSE_DISABLED,
    CLOSE_ERROR,
    DISABLED_MESSAGE,
    WebVoiceUnavailable,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["talk"])

#: How often the socket loop looks up from ``receive`` to notice a stopping server.
POLL_S = 0.5

#: ``/talk/status`` when the server could not build the browser voice at all.
OFF_STATUS: dict[str, Any] = {
    "enabled": False,
    "tts": "none",
    "sessions": 0,
    "capacity": 0,
    "busy": False,
    "dome_voice_active": False,
    "states": [],
}


@router.get("/talk", include_in_schema=False)
async def talk_page() -> FileResponse:
    """Serve the page to talk to Gaia from a browser."""
    return dashboard_api.page_response("talk")


@router.get("/talk/status")
async def talk_status(request: Request) -> dict[str, Any]:
    """Whether a browser may talk to her right now, and who already does."""
    manager = getattr(request.app.state, "web_voice", None)
    if manager is None:
        return {**OFF_STATUS, "states": []}
    return manager.status()


@router.websocket("/talk/ws")
async def talk_socket(websocket: WebSocket) -> None:
    """One browser conversation over one socket."""
    if (websocket.headers.get("sec-fetch-site") or "").strip().lower() == "cross-site":
        await websocket.close(code=1008)
        return
    manager = getattr(websocket.app.state, "web_voice", None)
    await websocket.accept()
    if manager is None or not manager.enabled:
        await _refuse(websocket, "disabled", DISABLED_MESSAGE, CLOSE_DISABLED)
        return
    try:
        session = await manager.open(websocket.send_json, websocket.send_bytes, _closer(websocket))
    except WebVoiceUnavailable as exc:
        await _refuse(websocket, exc.reason, exc.message, exc.close_code)
        return
    except Exception:
        logger.exception("Could not open a browser conversation")
        await _refuse(
            websocket,
            "error",
            "Gaia cannot talk right now. Please try again in a moment.",
            CLOSE_ERROR,
        )
        return
    reason = "disconnected"
    try:
        await websocket.send_json(session.hello())
        while True:
            if getattr(websocket.app.state, "stopping", False):
                reason = "server_shutdown"
                break
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=POLL_S)
            except TimeoutError:
                continue
            if message["type"] == "websocket.disconnect":
                break
            if (data := message.get("bytes")) is not None:
                session.feed_audio(data)
            elif (text := message.get("text")) is not None:
                if (reply := await session.handle_text(text)) is not None:
                    await websocket.send_json(reply)
                if session.stop_requested:
                    reason = "stopped"
                    break
    except WebSocketDisconnect:
        pass
    finally:
        await manager.close(session, reason=reason)


async def _refuse(websocket: WebSocket, reason: str, message: str, code: int) -> None:
    """Tell the browser why it cannot talk, then close with ``code``."""
    with suppress(Exception):
        await websocket.send_json({"type": "busy", "reason": reason, "message": message})
    with suppress(Exception):
        await websocket.close(code=code)


def _closer(websocket: WebSocket) -> Callable[[], Awaitable[None]]:
    """A coroutine function that closes ``websocket`` normally, if it is still open."""

    async def close() -> None:
        if websocket.client_state == WebSocketState.CONNECTED:
            with suppress(Exception):
                await websocket.close(code=1000)

    return close
