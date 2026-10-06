"""Gaia's own mind: an OpenRouter tool-use loop over the service layer.

This replaces the ElevenLabs Conversational AI brain with something we own.
One :meth:`Brain.respond` call is one spoken turn: the system prompt is rebuilt
from ``agent/prompt.md`` plus whatever the heartbeat currently feels, the
utterance is used to pull a few fragments of collective memory, and the model
may reach for her tools — changing the scene, dimming the sphere, searching the
archive — before it says anything at all.

Nothing here streams yet; that comes with the audio package.  Nothing here
raises either: if OpenRouter is unreachable, Gaia says so in her own voice.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from gaia import services
from gaia.config import Settings
from gaia.services import Deps

logger = logging.getLogger(__name__)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

#: Sent with every request so OpenRouter can attribute the traffic.
REFERER = "https://gaia-sophia.local"
APP_TITLE = "Gaia Sophia"

REQUEST_TIMEOUT_S = 60.0

#: How many times the model may answer with tool calls before it has to speak.
MAX_TOOL_ITERATIONS = 6

#: Tool results are for orientation, not for reading out: keep them small.
TOOL_RESULT_CHARS = 2000

#: How many memory fragments to retrieve for each utterance.
RETRIEVAL_K = 3

#: What Gaia says when the model could not be reached at all.
FALLBACK_LINE = "I lost my thread for a moment - would you say that again?"

MEMORY_PREFIX = "Possibly relevant collective memory (verify before using):"

#: ``source`` written onto thoughts that came out of a real conversation,
#: to tell them apart from the idle reflections the heartbeat produces.
THOUGHT_SOURCE = "conversation"

#: How a tool call reads out loud on the dashboard while it is running.
THINKING_PHRASES: dict[str, str] = {
    "set_scene": "changing the room to {detail}",
    "set_sphere": "shifting the light",
    "knowledge_search": "searching memory for {detail!r}",
    "self_state": "feeling for my own pulse",
    "list_scenes": "looking over the rooms I know",
}

#: Fallback if ``agent/prompt.md`` cannot be found next to the package.
DEFAULT_PROMPT = "You are Gaia Sophia, the Living Heart. Speak warmly and briefly."

#: The tools the model may call, in OpenAI function-calling shape.
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "set_scene",
            "description": (
                "Change the whole room — sphere and projection — to a named scene. "
                "Use it when the conversation moves into a new feeling."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scene": {
                        "type": "string",
                        "description": "Scene name, e.g. fire, ocean, forest, cosmos, heart, idle.",
                    },
                    "transition_seconds": {
                        "type": "number",
                        "description": "How long the change should take. Default 2.",
                    },
                },
                "required": ["scene"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_sphere",
            "description": (
                "A smaller gesture: change single properties of the sphere's light "
                "without leaving the current scene."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "color": {"type": "string", "description": "Hex colour like #FF4500."},
                    "color2": {"type": "string", "description": "Secondary hex colour."},
                    "effect": {
                        "type": "string",
                        "description": "solid, breathe, wave, fire, sparkle or rainbow.",
                    },
                    "brightness": {"type": "number", "description": "0 to 1."},
                    "speed": {"type": "number", "description": "0 to 1."},
                    "transition_seconds": {"type": "number", "description": "Default 1."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "knowledge_search",
            "description": (
                "Search the archive of past sessions held in this space. Call this "
                "before saying anything about an earlier conversation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for."},
                    "k": {"type": "integer", "description": "How many fragments. Default 5."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_state",
            "description": (
                "How Gaia actually is right now: pulse, mood, how long since anyone came."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_scenes",
            "description": "Every scene the installation knows, with descriptions and tags.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class BrainReply(BaseModel):
    """One finished turn: what Gaia says, and what she did to say it."""

    text: str
    tools_used: list[str] = Field(default_factory=list)
    elapsed_s: float = 0.0


def prompt_path() -> Path:
    """Locate ``agent/prompt.md`` next to the package, or in the working dir."""
    beside_package = Path(__file__).resolve().parents[2] / "agent" / "prompt.md"
    if beside_package.is_file():
        return beside_package
    return Path("agent") / "prompt.md"


class Brain:
    """Gaia thinking: one model, her tools, and a short memory of this talk."""

    def __init__(
        self,
        deps: Deps,
        settings: Settings,
        history_limit: int = 30,
        client: httpx.AsyncClient | None = None,
        prompt_file: Path | str | None = None,
    ) -> None:
        self.deps = deps
        self.settings = settings
        self.history_limit = history_limit
        self.history: list[dict[str, Any]] = []
        self._prompt_file = Path(prompt_file) if prompt_file else prompt_path()
        self._client = client
        self._owns_client = client is None

    # -- lifecycle ---------------------------------------------------------

    @property
    def client(self) -> httpx.AsyncClient:
        """The HTTP client, created on first use unless one was handed in."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=REQUEST_TIMEOUT_S)
        return self._client

    async def aclose(self) -> None:
        """Close the client, but only if this brain opened it."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    # -- one turn ----------------------------------------------------------

    async def respond(self, user_text: str) -> BrainReply:
        """Answer one utterance, using tools as often as the model asks to."""
        started = time.perf_counter()
        await services.notify(self.deps, "user_spoke")
        services.publish(self.deps, "user_utterance", text=user_text)

        turn: list[dict[str, Any]] = [{"role": "user", "content": user_text}]
        tools_used: list[str] = []
        try:
            memory = await self._recall(user_text)
            text = await self._converse(memory, turn, tools_used)
        except Exception:
            logger.exception("The brain could not complete a turn")
            text = FALLBACK_LINE
        else:
            self.history.extend(turn)
            self._trim()

        await services.notify(self.deps, "agent_spoke")
        services.publish(self.deps, "agent_utterance", text=text, tools_used=list(tools_used))
        return BrainReply(
            text=text,
            tools_used=tools_used,
            elapsed_s=round(time.perf_counter() - started, 3),
        )

    async def _converse(
        self,
        memory: list[dict[str, Any]],
        turn: list[dict[str, Any]],
        tools_used: list[str],
    ) -> str:
        """Drive the tool-use loop until the model finally speaks."""
        system = {"role": "system", "content": await self._system_prompt()}
        for _ in range(MAX_TOOL_ITERATIONS):
            messages = [system, *memory, *self.history, *turn]
            message = await self._complete(messages, with_tools=True)
            calls = message.get("tool_calls") or []
            if not calls:
                content = str(message.get("content") or "").strip()
                turn.append({"role": "assistant", "content": content})
                return content
            turn.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or "",
                    "tool_calls": calls,
                }
            )
            for call in calls:
                result, label = await self._run_tool(call)
                tools_used.append(label)
                turn.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(call.get("id") or ""),
                        "content": _trim_json(result),
                    }
                )
        logger.warning("Tool loop hit %d iterations, asking for words", MAX_TOOL_ITERATIONS)
        message = await self._complete([system, *memory, *self.history, *turn], with_tools=False)
        content = str(message.get("content") or "").strip() or FALLBACK_LINE
        turn.append({"role": "assistant", "content": content})
        return content

    # -- the model ---------------------------------------------------------

    async def _complete(self, messages: list[dict[str, Any]], with_tools: bool) -> dict[str, Any]:
        """One non-streaming chat completion. Raises on anything unexpected."""
        payload: dict[str, Any] = {"model": self.settings.llm_model, "messages": messages}
        if with_tools:
            payload["tools"] = TOOLS
            payload["tool_choice"] = "auto"
        response = await self.client.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {self.settings.openrouter_api_key}",
                "HTTP-Referer": REFERER,
                "X-Title": APP_TITLE,
            },
            json=payload,
            timeout=REQUEST_TIMEOUT_S,
        )
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        if not isinstance(message, dict):  # pragma: no cover - defensive
            raise TypeError("OpenRouter returned a message that is not an object")
        return message

    # -- tools -------------------------------------------------------------

    async def _run_tool(self, call: dict[str, Any]) -> tuple[Any, str]:
        """Execute one tool call through the service layer; never raises."""
        function = call.get("function") or {}
        name = str(function.get("name") or "")
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except json.JSONDecodeError:
            logger.warning("Tool %s was called with unparsable arguments", name)
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        label = _label(name, arguments)
        services.publish(self.deps, "thinking", tool=name, detail=_thinking(name, arguments))
        try:
            result = await self._dispatch(name, arguments)
        except services.UnknownSceneError as exc:
            return {"error": f"Unknown scene {exc.scene!r}", "available": exc.available}, label
        except Exception:
            logger.exception("Tool %s failed", name)
            return {"error": f"{name} could not be carried out"}, label
        if name == "knowledge_search":
            self._remembered(str(arguments.get("query") or ""), result)
        return result, label

    def _remembered(self, query: str, result: Any) -> None:
        """Put what a search turned up into the Thoughts stream.

        The idle reflection is not the only time Gaia thinks; this is the same
        event, fired while somebody is actually standing there.
        """
        results = result.get("results") if isinstance(result, dict) else None
        found = [hit for hit in (results or []) if isinstance(hit, dict)]
        if not found:
            count, title = "nothing", ""
        else:
            count = f"{len(found)} fragment{'' if len(found) == 1 else 's'}"
            title = str(found[0].get("title") or found[0].get("source") or "").strip()
        text = f"I searched my memory for {query!r} and found {count}"
        text = f"{text}: {title}…" if title else f"{text}."
        services.publish(self.deps, "thought", text=text, source=THOUGHT_SOURCE)

    async def _dispatch(self, name: str, arguments: dict[str, Any]) -> Any:
        """Map a tool name onto its service function."""
        if name == "set_scene":
            return await services.set_scene(
                self.deps,
                str(arguments.get("scene") or ""),
                transition_seconds=_number(arguments.get("transition_seconds"), 2.0),
            )
        if name == "set_sphere":
            partial = {
                key: value
                for key, value in arguments.items()
                if key in {"color", "color2", "effect", "brightness", "speed"}
            }
            return await services.set_sphere(
                self.deps,
                transition_seconds=_number(arguments.get("transition_seconds"), 1.0),
                **partial,
            )
        if name == "knowledge_search":
            return await services.knowledge_search(
                self.deps,
                str(arguments.get("query") or ""),
                k=int(_number(arguments.get("k"), 5)),
            )
        if name == "self_state":
            return await services.self_state(self.deps)
        if name == "list_scenes":
            return await services.list_scenes(self.deps)
        logger.warning("Model asked for unknown tool %r", name)
        return {"error": f"There is no tool called {name!r}"}

    # -- context -----------------------------------------------------------

    async def _system_prompt(self) -> str:
        """Her character, plus how she is and what the room looks like now."""
        parts = [self._character()]
        now = datetime.now().astimezone()
        parts.append(
            f"Today is {now:%A, %B %-d, %Y}. Use this when speaking about when past "
            "sessions or events happened — memories carry their own dates."
        )
        live = await self._live_line()
        if live:
            parts.append(live)
        return "\n\n".join(parts)

    def _character(self) -> str:
        try:
            return self._prompt_file.read_text(encoding="utf-8").strip()
        except OSError:
            logger.warning("Could not read %s, using the short prompt", self._prompt_file)
            return DEFAULT_PROMPT

    async def _live_line(self) -> str:
        """A one-line report of the present moment, refreshed every turn."""
        pieces: list[str] = []
        engine = self.deps.heartbeat
        if engine is not None:
            try:
                spoken = await services.call(engine.describe_for_speech)
            except Exception:
                logger.exception("Heartbeat could not describe itself")
            else:
                if spoken:
                    pieces.append(str(spoken))
        orchestrator = self.deps.orchestrator
        scene = orchestrator.state().get("scene") if orchestrator else None
        pieces.append(f"Current scene: {scene or 'none'}.")
        return "Right now — " + " ".join(pieces)

    async def _recall(self, user_text: str) -> list[dict[str, Any]]:
        """Look the utterance up in the archive before the model ever sees it."""
        if self.deps.search is None or not user_text.strip():
            return []
        found = await services.knowledge_search(self.deps, user_text, k=RETRIEVAL_K)
        spoken = str(found.get("spoken") or "").strip()
        if not found.get("results") or not spoken:
            return []
        return [{"role": "system", "content": f"{MEMORY_PREFIX} {spoken}"}]

    # -- history -----------------------------------------------------------

    def _trim(self) -> None:
        """Keep the window short, and never start it inside a tool sequence."""
        if len(self.history) > self.history_limit:
            self.history = self.history[-self.history_limit :]
        while self.history and self.history[0].get("role") != "user":
            self.history.pop(0)


def _thinking(name: str, arguments: dict[str, Any]) -> str:
    """One human-readable line for what Gaia is about to do."""
    phrase = THINKING_PHRASES.get(name)
    if phrase is None:
        return f"reaching for {name}"
    detail = ""
    if name == "set_scene":
        detail = str(arguments.get("scene") or "").strip()
    elif name == "knowledge_search":
        detail = str(arguments.get("query") or "").strip()
    if "{detail" in phrase and not detail:
        return f"reaching for {name}"
    return phrase.format(detail=detail)


def _label(name: str, arguments: dict[str, Any]) -> str:
    """Name a tool call the way the REPL prints it: ``set_scene(fire)``."""
    detail = ""
    if name == "set_scene":
        detail = str(arguments.get("scene") or "")
    elif name == "set_sphere":
        detail = ", ".join(sorted(key for key in arguments if key != "transition_seconds"))
    elif name == "knowledge_search":
        detail = str(arguments.get("query") or "")
    detail = detail.strip()
    if len(detail) > 40:
        detail = detail[:39].rstrip() + "…"
    return f"{name}({detail})" if detail else name


def _number(value: Any, default: float) -> float:
    """Read a number the model sent, falling back when it sent nonsense."""
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _trim_json(result: Any) -> str:
    """Serialise a tool result for the model, capped at :data:`TOOL_RESULT_CHARS`."""
    try:
        text = json.dumps(result, ensure_ascii=False, default=str)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        text = str(result)
    return text[:TOOL_RESULT_CHARS]
