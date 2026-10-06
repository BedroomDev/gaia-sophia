"""``gaia-agent``: keep the ElevenLabs agent and the files in ``agent/`` in step.

Four commands:

``pull``
    Download the agent configuration into ``agent/elevenlabs_agent.json``.
``push``
    Upload only what this repository owns — the system prompt, the tool ids,
    the LLM, the temperature and the first message.  Everything else (voice,
    ASR, turn taking, widget) stays as configured in the dashboard.
``diff``
    Show what ``push`` would change, prompt first.
``sync-tools``
    Create or update the server tools from ``agent/tools.json`` and attach
    their ids to the agent.

The functions doing the actual reshaping (:func:`build_push_payload`,
:func:`render_tools`, :func:`plan_tool_sync`, :func:`merge_tool_ids`) are pure,
so they can be tested without touching the network.
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import logging
import sys
from pathlib import Path
from typing import Any

from gaia.config import Settings, get_settings
from gaia.elevenlabs.client import ElevenLabsClient, ElevenLabsError

logger = logging.getLogger(__name__)

DEFAULT_AGENT_DIR = Path("agent")
AGENT_FILE = "elevenlabs_agent.json"
PROMPT_FILE = "prompt.md"
TOOLS_FILE = "tools.json"
TOOL_IDS_FILE = "tool_ids.json"

#: The only prompt fields this repository owns; the rest belongs to the dashboard.
PROMPT_FIELDS = ("prompt", "tool_ids", "llm", "temperature")

PUBLIC_URL_PLACEHOLDER = "{{GAIA_PUBLIC_URL}}"
TOOL_SECRET_PLACEHOLDER = "{{GAIA_TOOL_SECRET}}"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = 2


class SyncError(RuntimeError):
    """Something on disk is missing or malformed; the message is for the user."""


# ---------------------------------------------------------------- pure parts


def build_push_payload(
    agent_json: dict[str, Any], prompt_text: str | None = None
) -> dict[str, Any]:
    """Reduce a full agent configuration to the fields ``push`` is allowed to send.

    ``prompt_text`` — the contents of ``agent/prompt.md`` — wins over the prompt
    stored in the JSON when it is given and not empty.
    """
    agent = _agent_section(agent_json)
    stored = agent.get("prompt") or {}
    prompt: dict[str, Any] = {key: stored[key] for key in PROMPT_FIELDS if key in stored}
    if prompt_text and prompt_text.strip():
        prompt["prompt"] = prompt_text.strip()
    payload: dict[str, Any] = {"conversation_config": {"agent": {"prompt": prompt}}}
    if "first_message" in agent:
        payload["conversation_config"]["agent"]["first_message"] = agent["first_message"]
    return payload


def render_tools(
    tools_json: list[dict[str, Any]], public_url: str, secret: str
) -> list[dict[str, Any]]:
    """Substitute the deployment placeholders in every tool definition."""
    replacements = {
        PUBLIC_URL_PLACEHOLDER: (public_url or "").rstrip("/"),
        TOOL_SECRET_PLACEHOLDER: secret or "",
    }
    return [_substitute(tool, replacements) for tool in tools_json]


def plan_tool_sync(
    local_tools: list[dict[str, Any]], remote_tools: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[tuple[str, dict[str, Any]]]]:
    """Split local tools into those to create and those to update.

    Matching is by tool name.  The update half carries the remote id alongside
    the local definition, so the caller can PATCH it straight away.
    """
    remote_ids = {
        name: tool_id
        for name, tool_id in ((tool_name(tool), tool_id_of(tool)) for tool in remote_tools)
        if name and tool_id
    }
    to_create: list[dict[str, Any]] = []
    to_update: list[tuple[str, dict[str, Any]]] = []
    for tool in local_tools:
        existing = remote_ids.get(tool_name(tool))
        if existing:
            to_update.append((existing, tool))
        else:
            to_create.append(tool)
    return to_create, to_update


def merge_tool_ids(
    attached: list[str], gaia_ids: list[str], previous_ids: list[str] | None = None
) -> list[str]:
    """Union the agent's foreign tool ids with the ids Gaia just synchronised.

    Ids this repository handed out on an earlier run but no longer owns are
    dropped, so renaming a tool does not leave a dead id attached.
    """
    ours = set(gaia_ids) | set(previous_ids or [])
    merged = [tool_id for tool_id in attached if tool_id not in ours]
    for tool_id in gaia_ids:
        if tool_id and tool_id not in merged:
            merged.append(tool_id)
    return merged


def tool_name(tool: dict[str, Any]) -> str:
    """Name of a tool, whether it is bare or wrapped in ``tool_config``."""
    config = tool.get("tool_config") if isinstance(tool.get("tool_config"), dict) else {}
    return str(tool.get("name") or config.get("name") or "")


def tool_id_of(tool: dict[str, Any]) -> str:
    """Id of a remote tool, across the spellings the API has used."""
    return str(tool.get("id") or tool.get("tool_id") or "")


def _agent_section(agent_json: dict[str, Any]) -> dict[str, Any]:
    conversation_config = agent_json.get("conversation_config") or {}
    agent = conversation_config.get("agent") or {}
    return agent if isinstance(agent, dict) else {}


def _substitute(value: Any, replacements: dict[str, str]) -> Any:
    """Recursively replace placeholder strings anywhere inside ``value``."""
    if isinstance(value, str):
        for placeholder, actual in replacements.items():
            value = value.replace(placeholder, actual)
        return value
    if isinstance(value, dict):
        return {key: _substitute(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [_substitute(item, replacements) for item in value]
    return value


# --------------------------------------------------------------------- files


def read_json(path: Path) -> Any:
    """Read a JSON file, raising :class:`SyncError` with a readable message."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SyncError(f"{path} does not exist — run `gaia-agent pull` first") from None
    except (OSError, json.JSONDecodeError) as exc:
        raise SyncError(f"cannot read {path}: {exc}") from None


def write_json(path: Path, data: Any) -> None:
    """Write pretty, newline-terminated JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_prompt(path: Path) -> str | None:
    """Return the local prompt, or ``None`` when there is no ``prompt.md``."""
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


# ------------------------------------------------------------------ commands


async def cmd_pull(client: ElevenLabsClient, settings: Settings, args: argparse.Namespace) -> int:
    """Download the agent configuration into ``agent/elevenlabs_agent.json``."""
    agent = await client.get_agent(settings.elevenlabs_agent_id)
    path = args.agent_dir / AGENT_FILE
    write_json(path, agent)
    print(f"pulled agent {settings.elevenlabs_agent_id} -> {path}")
    return EXIT_OK


async def cmd_push(client: ElevenLabsClient, settings: Settings, args: argparse.Namespace) -> int:
    """Upload prompt, tool ids, llm, temperature and first message."""
    agent_json = read_json(args.agent_dir / AGENT_FILE)
    payload = build_push_payload(agent_json, read_prompt(args.agent_dir / PROMPT_FILE))
    if args.dry_run:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return EXIT_OK
    await client.patch_agent(settings.elevenlabs_agent_id, payload)
    print(f"pushed prompt and settings to agent {settings.elevenlabs_agent_id}")
    return EXIT_OK


async def cmd_diff(client: ElevenLabsClient, settings: Settings, args: argparse.Namespace) -> int:
    """Report what ``push`` would change, prompt first."""
    agent_json = read_json(args.agent_dir / AGENT_FILE)
    local = build_push_payload(agent_json, read_prompt(args.agent_dir / PROMPT_FILE))
    remote = build_push_payload(await client.get_agent(settings.elevenlabs_agent_id))
    changed = _print_diff(local, remote)
    print("no differences" if not changed else f"{changed} field(s) differ")
    return EXIT_OK


async def cmd_sync_tools(
    client: ElevenLabsClient, settings: Settings, args: argparse.Namespace
) -> int:
    """Create or update the server tools and attach their ids to the agent."""
    tools = read_json(args.agent_dir / TOOLS_FILE)
    if not isinstance(tools, list):
        raise SyncError(f"{args.agent_dir / TOOLS_FILE} must contain a list of tools")
    local = render_tools(tools, settings.public_url, settings.tool_secret)
    remote = await client.list_tools()
    to_create, to_update = plan_tool_sync(local, remote)

    if args.dry_run:
        for tool in to_create:
            print(f"create {tool_name(tool)}")
        for tool_id, tool in to_update:
            print(f"update {tool_name(tool)} ({tool_id})")
        return EXIT_OK

    ids: dict[str, str] = {}
    for tool in to_create:
        created = await client.create_tool(_tool_body(tool))
        ids[tool_name(tool)] = tool_id_of(created)
        print(f"created {tool_name(tool)} -> {ids[tool_name(tool)]}")
    for tool_id, tool in to_update:
        await client.update_tool(tool_id, _tool_body(tool))
        ids[tool_name(tool)] = tool_id
        print(f"updated {tool_name(tool)} ({tool_id})")

    ids_path = args.agent_dir / TOOL_IDS_FILE
    previous = read_json(ids_path) if ids_path.is_file() else {}
    previous_ids = list(previous.values()) if isinstance(previous, dict) else []
    write_json(ids_path, ids)

    if args.no_attach:
        print(f"wrote {ids_path}; not attaching to the agent")
        return EXIT_OK

    agent = await client.get_agent(settings.elevenlabs_agent_id)
    attached = list((_agent_section(agent).get("prompt") or {}).get("tool_ids") or [])
    merged = merge_tool_ids(attached, list(ids.values()), previous_ids)
    await client.patch_agent(
        settings.elevenlabs_agent_id,
        {"conversation_config": {"agent": {"prompt": {"tool_ids": merged}}}},
    )
    print(f"attached {len(merged)} tool id(s) to agent {settings.elevenlabs_agent_id}")
    return EXIT_OK


COMMANDS = {
    "pull": cmd_pull,
    "push": cmd_push,
    "diff": cmd_diff,
    "sync-tools": cmd_sync_tools,
}


def _tool_body(tool: dict[str, Any]) -> dict[str, Any]:
    """Wrap a bare tool definition the way the tools API expects it."""
    return tool if "tool_config" in tool else {"tool_config": tool}


def _print_diff(local: dict[str, Any], remote: dict[str, Any]) -> int:
    """Print prompt and field differences; return how many fields differ."""
    local_agent, remote_agent = _agent_section(local), _agent_section(remote)
    local_prompt = local_agent.get("prompt") or {}
    remote_prompt = remote_agent.get("prompt") or {}
    changed = 0

    lines = list(
        difflib.unified_diff(
            str(remote_prompt.get("prompt", "")).splitlines(),
            str(local_prompt.get("prompt", "")).splitlines(),
            fromfile="remote prompt",
            tofile="local prompt",
            lineterm="",
        )
    )
    if lines:
        changed += 1
        print("\n".join(lines))
    else:
        print("prompt: unchanged")

    fields = [(key, local_prompt.get(key), remote_prompt.get(key)) for key in PROMPT_FIELDS[1:]]
    fields.append(
        ("first_message", local_agent.get("first_message"), remote_agent.get("first_message"))
    )
    for name, mine, theirs in fields:
        if mine == theirs:
            print(f"{name}: unchanged ({theirs!r})")
            continue
        changed += 1
        print(f"{name}: remote {theirs!r} -> local {mine!r}")
    return changed


# ----------------------------------------------------------------- entry point


def build_parser() -> argparse.ArgumentParser:
    """Build the ``gaia-agent`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="gaia-agent", description="Synchronise the ElevenLabs agent with this repository"
    )
    parser.add_argument(
        "--agent-dir",
        type=Path,
        default=DEFAULT_AGENT_DIR,
        help="directory holding elevenlabs_agent.json, prompt.md and tools.json",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("pull", help="write the remote agent config to elevenlabs_agent.json")
    push = subparsers.add_parser("push", help="upload prompt, tool ids, llm, temperature")
    push.add_argument("--dry-run", action="store_true", help="print the payload instead of sending")
    subparsers.add_parser("diff", help="show what push would change")
    sync_tools = subparsers.add_parser("sync-tools", help="create or update the server tools")
    sync_tools.add_argument(
        "--dry-run", action="store_true", help="print the plan instead of changing anything"
    )
    sync_tools.add_argument(
        "--no-attach", action="store_true", help="do not touch the agent's tool_ids"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """``gaia-agent`` entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.strip().upper(), format="%(levelname)s %(name)s: %(message)s"
    )
    if not settings.elevenlabs_api_key:
        print("GAIA_ELEVENLABS_API_KEY is not set — cannot talk to ElevenLabs", file=sys.stderr)
        return EXIT_CONFIG
    if not settings.elevenlabs_agent_id:
        print("GAIA_ELEVENLABS_AGENT_ID is not set", file=sys.stderr)
        return EXIT_CONFIG
    try:
        return asyncio.run(_run(COMMANDS[args.command], settings, args))
    except (SyncError, ElevenLabsError) as exc:
        print(exc, file=sys.stderr)
        return EXIT_ERROR


async def _run(command: Any, settings: Settings, args: argparse.Namespace) -> int:
    async with ElevenLabsClient(settings.elevenlabs_api_key) as client:
        return await command(client, settings, args)


if __name__ == "__main__":  # pragma: no cover - manual invocation
    raise SystemExit(main())
