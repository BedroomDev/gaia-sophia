"""``gaia-talk``: a conversation with Gaia in your terminal, typed or spoken.

Everything the server assembles — scenes, devices, the event bus, the knowledge
base, the heartbeat — is built in this process too, so talking at the prompt
really does move the sphere.

Three modes: ``--text`` (the default) reads lines, ``--voice`` opens the
microphone and runs the same loop the server runs, and ``--list-devices`` just
tells you what your machine can hear and speak through.

Logging is kept at WARNING unless ``GAIA_LOG_LEVEL=DEBUG``, because a beating
heart writes a line per second and the prompt has to stay readable.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from gaia.config import Settings, get_settings
from gaia.conversation.brain import Brain
from gaia.conversation.session import TalkSession
from gaia.events import Event, EventBus
from gaia.main import configure_logging
from gaia.runtime import build_runtime

logger = logging.getLogger(__name__)

YOU_PROMPT = "you> "
GAIA_PROMPT = "gaia> "

DIM = "\033[2m"
RESET = "\033[0m"

#: Typing one of these ends the conversation, as does Ctrl-D.
GOODBYES = frozenset({"/bye", "/quit", "/exit"})

BANNER = "Gaia is listening. Ctrl-D or /bye to end the conversation."

VOICE_BANNER = "Gaia has her ears open. Speak, or Ctrl-C to stop."

MISSING_KEY = (
    "No OpenRouter API key. Gaia cannot think without one — "
    "set GAIA_OPENROUTER_API_KEY in your environment or .env."
)


def main(argv: list[str] | None = None) -> int:
    """``gaia-talk`` entry point."""
    parser = argparse.ArgumentParser(
        prog="gaia-talk", description="Talk to Gaia Sophia in the terminal"
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="typed conversation (the default)",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="spoken conversation: open the microphone and answer out loud",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="print the audio devices this machine has, and exit",
    )
    parser.add_argument(
        "--no-heartbeat",
        action="store_true",
        help="run without the pulse, for quiet testing",
    )
    args = parser.parse_args(argv)

    if args.list_devices:
        from gaia.conversation.audio import format_devices, list_devices

        print(format_devices(list_devices()))
        return 0

    settings = get_settings()
    if args.no_heartbeat:
        settings = settings.model_copy(update={"heartbeat_enabled": False})
    configure_logging("DEBUG" if settings.log_level.strip().upper() == "DEBUG" else "WARNING")

    if not settings.openrouter_api_key:
        print(MISSING_KEY, file=sys.stderr)
        return 2
    if args.voice:
        return asyncio.run(listen(settings.model_copy(update={"voice_enabled": True})))
    return asyncio.run(talk(settings))


async def talk(settings: Settings) -> int:
    """Build the installation, hold one conversation, write it down."""
    runtime = build_runtime(settings)
    await runtime.start()
    deps = runtime.deps()
    session = TalkSession(Brain(deps, settings), deps, settings)
    await session.start()
    print(BANNER)
    try:
        await _loop(session)
    finally:
        path = await session.end()
        if path is not None:
            print(f"Kept at {path}")
        await runtime.stop()
    return 0


async def listen(settings: Settings) -> int:
    """Build the installation and hold a spoken conversation until Ctrl-C."""
    runtime = build_runtime(settings)
    await runtime.start()
    try:
        await runtime.start_voice()
    except Exception as exc:
        print(f"Gaia cannot hear: {exc}", file=sys.stderr)
        await runtime.stop()
        return 2
    print(VOICE_BANNER)
    try:
        await _follow(runtime.bus)
    except (KeyboardInterrupt, asyncio.CancelledError):
        print()
    finally:
        await runtime.stop()
    return 0


async def _follow(bus: EventBus) -> None:
    """Print the conversation as it happens, straight off the event bus."""
    queue = bus.subscribe()
    try:
        while True:
            line = _describe(await queue.get())
            if line:
                print(line)
    finally:
        bus.unsubscribe(queue)


def _describe(event: Event) -> str:
    """Render one bus event the way the text REPL renders a turn."""
    if event.type == "user_utterance":
        return f"{YOU_PROMPT}{event.data.get('text', '')}"
    if event.type == "agent_utterance":
        line = f"{GAIA_PROMPT}{event.data.get('text', '')}"
        tools = event.data.get("tools_used") or []
        if not tools:
            return line
        return line + "\n" + _dim("[tools: " + ", ".join(tools) + "]")
    if event.type == "session_state":
        return _dim(f"[{event.data.get('state', '')}]")
    return ""


async def _loop(session: TalkSession) -> None:
    """Read, answer, print — until end of input or a goodbye."""
    while True:
        try:
            line = (await asyncio.to_thread(input, YOU_PROMPT)).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line.lower() in GOODBYES:
            return
        try:
            reply = await session.turn(line)
        except KeyboardInterrupt:
            print()
            return
        print(f"{GAIA_PROMPT}{reply.text}")
        if reply.tools_used:
            print(_dim(f"[tools: {', '.join(reply.tools_used)}]"))
        if reply.sources:
            print(_dim("[read: " + ", ".join(reply.sources) + "]"))


def _dim(text: str) -> str:
    """Dim ``text`` when we are writing to a terminal that can show it."""
    if not sys.stdout.isatty():
        return text
    return f"{DIM}{text}{RESET}"


if __name__ == "__main__":  # pragma: no cover - manual invocation
    raise SystemExit(main())
