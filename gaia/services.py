"""What Gaia can *do*, independent of who asks.

The same handful of actions is reached from two sides: over HTTP by the
ElevenLabs server tools (:mod:`gaia.api.tools`) and in-process by her own mind
(:mod:`gaia.conversation.brain`).  The logic therefore lives here, as plain
async functions over an explicit :class:`Deps` bundle, and both callers stay
thin.

Everything degrades instead of raising: a missing registry, an unreachable
knowledge base or an absent heartbeat produce a small, speakable answer rather
than an exception.  The one deliberate exception is
:class:`UnknownSceneError`, which the HTTP layer turns into a 404.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from fastapi import FastAPI

#: Longest snippet of a knowledge chunk we hand back to a caller.
MAX_RESULT_CHARS = 800

NO_KNOWLEDGE = "My memory is not connected yet."
NO_HEARTBEAT = "I don't have a heartbeat yet."

#: The parts of ``app.state`` a service call may need.
DEPS_FIELDS = ("settings", "registry", "orchestrator", "search", "store", "heartbeat", "bus")


class UnknownSceneError(LookupError):
    """Raised when a scene name is not in the registry."""

    def __init__(self, scene: str, available: list[str]) -> None:
        super().__init__(f"Unknown scene {scene!r}")
        self.scene = scene
        self.available = available


@dataclass(slots=True)
class Deps:
    """The collaborators a service function operates on.

    All of them are optional: the installation must keep talking when the
    knowledge base or the heartbeat could not be built.
    """

    settings: Any = None
    registry: Any = None
    orchestrator: Any = None
    search: Any = None
    store: Any = None
    heartbeat: Any = None
    bus: Any = None

    @classmethod
    def from_app(cls, app: FastAPI) -> Deps:
        """Collect the dependencies ``create_app`` attached to ``app.state``."""
        state = app.state
        return cls(**{name: getattr(state, name, None) for name in DEPS_FIELDS})


# ------------------------------------------------------------------ helpers


async def call(target: Any, *args: Any, **kwargs: Any) -> Any:
    """Call ``target``, awaiting it when it turns out to be a coroutine."""
    result = target(*args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


async def notify(deps: Deps, event_type: str, **data: Any) -> None:
    """Tell the heartbeat that something happened; never raises."""
    engine = deps.heartbeat
    if engine is None:
        return
    try:
        await call(engine.notify, event_type, **data)
    except Exception:
        logger.exception("Heartbeat could not process %s", event_type)


async def vitals(deps: Deps) -> dict[str, Any] | None:
    """Return the current vitals as a plain dict, or ``None`` without a heartbeat."""
    engine = deps.heartbeat
    if engine is None:
        return None
    try:
        snapshot = await call(engine.snapshot)
    except Exception:
        logger.exception("Could not read heartbeat vitals")
        return None
    if snapshot is None:
        return None
    dump = getattr(snapshot, "model_dump", None)
    if dump is not None:
        return dump(mode="json")
    return dict(snapshot)


def publish(deps: Deps, type: str, **data: Any) -> None:
    """Announce something on the event bus, if there is one."""
    if deps.bus is None:
        return
    try:
        deps.bus.publish(type, **data)
    except Exception:  # pragma: no cover - the bus never raises in practice
        logger.exception("Could not publish %s", type)


# ------------------------------------------------------------------ services


async def set_scene(deps: Deps, scene: str, transition_seconds: float = 2.0) -> dict[str, Any]:
    """Render a named scene on the sphere and the projection.

    Raises:
        UnknownSceneError: if no scene of that name is registered.
    """
    registry = deps.registry
    found = registry.get(scene) if registry else None
    if found is None:
        raise UnknownSceneError(scene, registry.names() if registry else [])
    applied = await deps.orchestrator.apply(found, transition_s=transition_seconds)
    return {
        "ok": True,
        "scene": applied.name,
        "description": applied.description,
        "sphere": applied.sphere.model_dump(),
        "projection": applied.projection.model_dump(),
    }


async def list_scenes(deps: Deps) -> dict[str, Any]:
    """Name every scene the installation knows, so the caller can pick one."""
    scenes = deps.registry.list() if deps.registry else []
    return {
        "scenes": [
            {"name": s.name, "description": s.description, "tags": list(s.tags)} for s in scenes
        ]
    }


async def set_sphere(deps: Deps, transition_seconds: float = 1.0, **partial: Any) -> dict[str, Any]:
    """Change individual sphere properties, leaving the others as they are."""
    fields = {name: value for name, value in partial.items() if value is not None}
    sphere = await deps.orchestrator.set_sphere(transition_s=transition_seconds, **fields)
    return {"ok": True, "sphere": sphere.model_dump()}


async def current_state(deps: Deps) -> dict[str, Any]:
    """Report what is showing right now, plus the current vitals."""
    state = deps.orchestrator.state() if deps.orchestrator else {}
    return {**state, "vitals": await vitals(deps)}


def _accepts_budget(method: Any) -> bool:
    """Whether a search method takes ``translation_budget_s`` (by name or ``**kwargs``)."""
    try:
        parameters = inspect.signature(method).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.name == "translation_budget_s" or p.kind is inspect.Parameter.VAR_KEYWORD
        for p in parameters
    )


async def knowledge_search(
    deps: Deps,
    query: str = "",
    k: int = 5,
    translation_budget_s: float | None = None,
) -> dict[str, Any]:
    """Search the collective memory of past sessions."""
    search = deps.search
    if search is None:
        return {"results": [], "spoken": NO_KNOWLEDGE}
    try:
        if translation_budget_s is None or not _accepts_budget(search.search):
            hits = await search.search(query, k=k)
        else:
            hits = await search.search(query, k=k, translation_budget_s=translation_budget_s)
    except Exception:
        logger.exception("Knowledge search failed for %r", query)
        return {"results": [], "spoken": NO_KNOWLEDGE}
    return {
        "results": [
            {
                "text": hit.text[:MAX_RESULT_CHARS],
                "source": hit.source,
                "title": hit.title,
                "score": hit.score,
            }
            for hit in hits
        ],
        "spoken": format_hits(hits),
    }


async def self_state(deps: Deps) -> dict[str, Any]:
    """Answer "how are you?" — the heartbeat in Gaia's own words."""
    engine = deps.heartbeat
    spoken = NO_HEARTBEAT
    if engine is not None:
        try:
            spoken = await call(engine.describe_for_speech)
        except Exception:
            logger.exception("Heartbeat could not describe itself")
    return {
        "spoken": spoken,
        "vitals": await vitals(deps),
        "scene": deps.orchestrator.state() if deps.orchestrator else None,
    }


def format_hits(hits: list[Any]) -> str:
    """Render hits for text-to-speech, degrading gracefully without the RAG package."""
    if not hits:
        return ""
    try:
        from gaia.rag.search import format_for_speech
    except ImportError:  # pragma: no cover - rag is a hard dependency in practice
        return " ".join(hit.text[:MAX_RESULT_CHARS] for hit in hits)
    return format_for_speech(hits, max_chars=MAX_RESULT_CHARS)
