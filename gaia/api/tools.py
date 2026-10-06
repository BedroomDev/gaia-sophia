"""Server tools the ElevenLabs agent calls over HTTPS.

Every endpoint is POST + JSON and guarded by the shared tool secret, because
that is the only shape ElevenLabs webhook tools can take. Responses stay small
and speakable — the LLM reads them out loud.

The handlers themselves are thin: authentication, request models and the
heartbeat notification live here, the actual work in :mod:`gaia.services`, so
that Gaia's own mind can take exactly the same actions in-process.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from gaia import services
from gaia.api import state as app_state
from gaia.api.deps import verify_tool_secret
from gaia.services import MAX_RESULT_CHARS, NO_HEARTBEAT, NO_KNOWLEDGE, Deps

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tools", tags=["tools"], dependencies=[Depends(verify_tool_secret)])

__all__ = ["MAX_RESULT_CHARS", "NO_HEARTBEAT", "NO_KNOWLEDGE", "router"]

HEX_COLOR = r"^#[0-9A-Fa-f]{6}$"


class _ToolRequest(BaseModel):
    """Base for tool payloads: unknown keys from the agent are ignored."""

    model_config = ConfigDict(extra="ignore")


class SetSceneRequest(_ToolRequest):
    """Ask for a named scene."""

    scene: str
    transition_seconds: float = Field(default=2.0, ge=0.0, le=60.0)


class SetSphereRequest(_ToolRequest):
    """Nudge single aspects of the sphere without changing the scene."""

    color: str | None = Field(default=None, pattern=HEX_COLOR)
    color2: str | None = Field(default=None, pattern=HEX_COLOR)
    effect: str | None = None
    brightness: float | None = Field(default=None, ge=0.0, le=1.0)
    speed: float | None = Field(default=None, ge=0.0, le=1.0)
    transition_seconds: float = Field(default=1.0, ge=0.0, le=60.0)


class KnowledgeSearchRequest(_ToolRequest):
    """Semantic query against the ingested transcripts."""

    query: str = ""
    k: int = Field(default=5, ge=1, le=20)


class DisplayRequest(_ToolRequest):
    """Let a name, a line or an image appear in the room."""

    text: str = ""
    image_url: str = ""
    seconds: float = Field(default=12.0, ge=0.0, le=120.0)
    clear: bool = False


class VoiceRequest(_ToolRequest):
    """Control Gaia's ears while the server is running."""

    action: Literal["start", "stop", "status", "set_barge_in"] = "status"
    #: Only read by ``set_barge_in``: whether talking over her cuts her off.
    enabled: bool = True


class ConversationEventRequest(_ToolRequest):
    """Lifecycle signal from the voice client."""

    type: Literal[
        "conversation_started",
        "user_spoke",
        "agent_spoke",
        "conversation_ended",
    ]
    conversation_id: str | None = None


def _deps(request: Request) -> Deps:
    """Bundle the objects ``create_app`` attached to ``app.state``."""
    return Deps.from_app(request.app)


@router.post("/set_scene")
async def set_scene(request: Request, body: SetSceneRequest) -> Any:
    """Render a named scene on the sphere and the projection."""
    try:
        result = await services.set_scene(_deps(request), body.scene, body.transition_seconds)
    except services.UnknownSceneError as exc:
        return JSONResponse(
            status_code=404,
            content={"detail": f"Unknown scene {exc.scene!r}", "available": exc.available},
        )
    await _used(request, "set_scene", scene=result["scene"])
    return result


@router.post("/list_scenes")
async def list_scenes(request: Request) -> dict[str, Any]:
    """Name every scene the installation knows, so the agent can pick one."""
    result = await services.list_scenes(_deps(request))
    await _used(request, "list_scenes")
    return result


@router.post("/set_sphere")
async def set_sphere(request: Request, body: SetSphereRequest) -> dict[str, Any]:
    """Change individual sphere properties, leaving the others as they are."""
    partial = body.model_dump(exclude_none=True, exclude={"transition_seconds"})
    result = await services.set_sphere(
        _deps(request), transition_seconds=body.transition_seconds, **partial
    )
    await _used(request, "set_sphere", fields=sorted(partial))
    return result


@router.post("/current_state")
async def current_state(request: Request) -> dict[str, Any]:
    """Report what is showing right now, plus the current vitals."""
    await _used(request, "current_state")
    return await services.current_state(_deps(request))


@router.post("/knowledge_search")
async def knowledge_search(request: Request, body: KnowledgeSearchRequest) -> dict[str, Any]:
    """Search the collective memory of past sessions."""
    await _used(request, "knowledge_search")
    return await services.knowledge_search(_deps(request), body.query, k=body.k)


@router.post("/self_state")
async def self_state(request: Request) -> dict[str, Any]:
    """Answer "how are you?" — the heartbeat in the agent's own words."""
    await _used(request, "self_state")
    return await services.self_state(_deps(request))


@router.post("/display")
async def display(request: Request, body: DisplayRequest) -> dict[str, Any]:
    """Show text and/or an allowed image in the room for a few seconds."""
    result = await services.display(
        _deps(request),
        text=body.text,
        image_url=body.image_url,
        seconds=body.seconds,
        clear=body.clear,
    )
    if result.get("ok"):
        await _used(request, "display", clear=result["clear"], image=bool(result["image_url"]))
    return result


@router.post("/voice")
async def voice(request: Request, body: VoiceRequest) -> dict[str, Any]:
    """Start or stop the in-process voice loop, or ask what it is doing.

    ``set_barge_in`` takes an ``enabled`` flag and turns interruption on or off
    without a restart; it is remembered for the loop that has not started yet.
    """
    runtime = app_state.get(request, "runtime")
    if runtime is None:
        return {
            "running": False,
            "state": "idle",
            "stt": "",
            "tts": "",
            "barge_in": False,
            "error": "no runtime",
        }
    try:
        if body.action == "start":
            return await runtime.start_voice()
        if body.action == "stop":
            return await runtime.stop_voice()
        if body.action == "set_barge_in":
            return runtime.set_barge_in(body.enabled)
    except Exception as exc:
        logger.exception("Could not %s the voice loop", body.action)
        return {**runtime.voice_status(), "error": str(exc)}
    return runtime.voice_status()


@router.post("/conversation_event")
async def conversation_event(request: Request, body: ConversationEventRequest) -> dict[str, Any]:
    """Forward a conversation lifecycle signal to the heartbeat."""
    await app_state.notify(request, body.type, conversation_id=body.conversation_id)
    return {"ok": True}


async def _used(request: Request, tool: str, **data: Any) -> None:
    """Record that a tool ran, for the heartbeat and the event stream."""
    # HeartbeatEngine.notify() also publishes the event on the bus.
    await app_state.notify(request, "tool_used", tool=tool, **data)
