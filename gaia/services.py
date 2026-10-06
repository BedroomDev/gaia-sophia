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
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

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


def _accepts(method: Any, name: str) -> bool:
    """Whether ``method`` takes a keyword ``name`` (by name or through ``**kwargs``)."""
    try:
        parameters = inspect.signature(method).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)


#: Chunk metadata handed back with every result (empty when the chunk lacks it).
RESULT_META = ("date", "event", "location", "speakers", "section", "kind")


async def knowledge_search(
    deps: Deps,
    query: str = "",
    k: int = 5,
    translation_budget_s: float | None = None,
    *,
    event: str | None = None,
    speaker: str | None = None,
    kind: str | None = None,
    max_chars: int | None = MAX_RESULT_CHARS,
) -> dict[str, Any]:
    """Search the collective memory of past sessions.

    ``event``, ``speaker`` and ``kind`` narrow the search when the search
    implementation understands filters; otherwise they are ignored.
    ``max_chars`` caps each result's text (``None``: the whole chunk).
    """
    search = deps.search
    if search is None:
        return {"results": [], "spoken": NO_KNOWLEDGE}
    options: dict[str, Any] = {}
    if translation_budget_s is not None and _accepts(search.search, "translation_budget_s"):
        options["translation_budget_s"] = translation_budget_s
    if (event or speaker or kind) and _accepts(search.search, "filters"):
        try:
            from gaia.rag.search import SearchFilters
        except ImportError:  # pragma: no cover - rag is a hard dependency in practice
            pass
        else:
            options["filters"] = SearchFilters(
                event=event or None, speaker=speaker or None, kind=kind or None
            )
    try:
        hits = await search.search(query, k=k, **options)
    except Exception:
        logger.exception("Knowledge search failed for %r", query)
        return {"results": [], "spoken": NO_KNOWLEDGE}
    return {
        "results": [_result(hit, max_chars) for hit in hits],
        "spoken": format_hits(hits),
    }


def _result(hit: Any, max_chars: int | None = MAX_RESULT_CHARS) -> dict[str, Any]:
    """One hit as a small dict: text, where it came from, and when and who."""
    meta = getattr(hit, "meta", None) or {}
    result: dict[str, Any] = {
        "text": hit.text if max_chars is None else hit.text[:max_chars],
        "source": hit.source,
        "title": hit.title,
        "score": hit.score,
    }
    for name in RESULT_META:
        value = meta.get(name)
        result[name] = "" if value is None else value
    return result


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


#: Longest text :func:`display` puts into the room.
DISPLAY_MAX_CHARS = 280
DISPLAY_MIN_S = 3.0
DISPLAY_MAX_S = 120.0
NOTHING_TO_DISPLAY = "Nothing to display: give text, an allowed image_url, or clear."


def allowed_image_url(deps: Deps, url: str) -> str:
    """``url`` if it may be shown in the room, else ``""``.

    Only images served from ``/static/…`` or from a host listed in
    ``settings.display_image_hosts`` (comma-separated) pass, so words a visitor
    says can never make the room load an arbitrary address.
    """
    url = str(url or "").strip()
    if not url or any(ch.isspace() or ch == "\\" for ch in url):
        return ""
    if url.startswith("/static/"):
        path = url.split("?", 1)[0].split("#", 1)[0]
        return "" if ".." in path.split("/") else url
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return ""
    raw = str(getattr(deps.settings, "display_image_hosts", "") or "")
    hosts = {host.strip().lower() for host in raw.split(",") if host.strip()}
    return url if parsed.hostname.lower() in hosts else ""


async def display(
    deps: Deps,
    text: str = "",
    image_url: str = "",
    seconds: float = 12.0,
    clear: bool = False,
) -> dict[str, Any]:
    """Let a name, a line or an image appear in the room for a while.

    Publishes ``display {id, text, image_url, seconds, clear}``. An image from
    outside the allow-list is dropped; with nothing left to show (and no
    ``clear``) nothing is published.
    """
    shown = " ".join(str(text or "").split())[:DISPLAY_MAX_CHARS]
    url = allowed_image_url(deps, image_url)
    try:
        duration = float(seconds)
    except (TypeError, ValueError):
        duration = 12.0
    if duration != duration:  # NaN
        duration = 12.0
    duration = min(DISPLAY_MAX_S, max(DISPLAY_MIN_S, duration))
    clear = bool(clear)
    if not shown and not url and not clear:
        return {"ok": False, "error": NOTHING_TO_DISPLAY}
    shown_id = uuid.uuid4().hex[:12]
    publish(deps, "display", id=shown_id, text=shown, image_url=url, seconds=duration, clear=clear)
    result: dict[str, Any] = {
        "ok": True,
        "id": shown_id,
        "text": shown,
        "image_url": url,
        "seconds": duration,
        "clear": clear,
    }
    if image_url and not url:
        result["image_dropped"] = True
    return result


def format_hits(hits: list[Any]) -> str:
    """Render hits for text-to-speech, degrading gracefully without the RAG package."""
    if not hits:
        return ""
    try:
        from gaia.rag.search import format_for_speech
    except ImportError:  # pragma: no cover - rag is a hard dependency in practice
        return " ".join(hit.text[:MAX_RESULT_CHARS] for hit in hits)
    return format_for_speech(hits, max_chars=MAX_RESULT_CHARS)
