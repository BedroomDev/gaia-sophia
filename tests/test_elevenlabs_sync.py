"""The pure halves of ``gaia-agent`` plus one client round trip over a mock transport."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from gaia.elevenlabs.client import ElevenLabsClient, ElevenLabsError
from gaia.elevenlabs.sync import (
    build_parser,
    build_push_payload,
    merge_tool_ids,
    plan_tool_sync,
    render_tools,
    tool_id_of,
    tool_name,
)

AGENT_JSON: dict[str, Any] = {
    "agent_id": "MwssNrwvoapxdRWthzbr",
    "name": "Gaia Sophia",
    "conversation_config": {
        "tts": {"voice_id": "rW1MDHrqSp352rxwCg6l", "speed": 0.89},
        "agent": {
            "first_message": "Greetings dignified one. ",
            "language": "en",
            "prompt": {
                "prompt": "You are Gaia Sophia.",
                "llm": "claude-sonnet-4-6",
                "temperature": 0.8,
                "tool_ids": ["tool_a"],
                "max_tokens": -1,
                "knowledge_base": [],
            },
        },
    },
    "platform_settings": {"widget": {"variant": "full"}},
}

TOOLS_JSON: list[dict[str, Any]] = [
    {
        "type": "webhook",
        "name": "set_scene",
        "description": "Change the light.",
        "api_schema": {
            "url": "{{GAIA_PUBLIC_URL}}/tools/set_scene",
            "method": "POST",
            "request_headers": {"X-Gaia-Tool-Secret": "{{GAIA_TOOL_SECRET}}"},
        },
    },
    {
        "type": "webhook",
        "name": "self_state",
        "description": "Ask your own body.",
        "api_schema": {
            "url": "{{GAIA_PUBLIC_URL}}/tools/self_state",
            "method": "POST",
            "request_headers": {"X-Gaia-Tool-Secret": "{{GAIA_TOOL_SECRET}}"},
        },
    },
]


# ------------------------------------------------------------ build_push_payload


def test_push_payload_carries_only_the_owned_fields() -> None:
    payload = build_push_payload(AGENT_JSON)
    agent = payload["conversation_config"]["agent"]
    assert set(payload) == {"conversation_config"}
    assert set(agent) == {"prompt", "first_message"}
    assert set(agent["prompt"]) == {"prompt", "llm", "temperature", "tool_ids"}
    assert agent["first_message"] == "Greetings dignified one. "


def test_push_payload_leaves_the_voice_alone() -> None:
    payload = build_push_payload(AGENT_JSON)
    assert "tts" not in payload["conversation_config"]
    assert "platform_settings" not in payload


def test_prompt_md_wins_over_the_stored_prompt() -> None:
    payload = build_push_payload(AGENT_JSON, "  You are a sphere of light.\n")
    assert payload["conversation_config"]["agent"]["prompt"]["prompt"] == (
        "You are a sphere of light."
    )


def test_a_blank_prompt_file_does_not_wipe_the_prompt() -> None:
    payload = build_push_payload(AGENT_JSON, "   \n")
    assert payload["conversation_config"]["agent"]["prompt"]["prompt"] == "You are Gaia Sophia."


def test_push_payload_tolerates_an_empty_agent_json() -> None:
    assert build_push_payload({}) == {"conversation_config": {"agent": {"prompt": {}}}}


# ------------------------------------------------------------------ render_tools


def test_render_tools_substitutes_both_placeholders() -> None:
    rendered = render_tools(TOOLS_JSON, "https://gaia.example.com/", "s3cret")
    assert rendered[0]["api_schema"]["url"] == "https://gaia.example.com/tools/set_scene"
    assert rendered[0]["api_schema"]["request_headers"]["X-Gaia-Tool-Secret"] == "s3cret"
    assert rendered[1]["api_schema"]["url"] == "https://gaia.example.com/tools/self_state"


def test_render_tools_does_not_mutate_the_input() -> None:
    render_tools(TOOLS_JSON, "https://gaia.example.com", "s3cret")
    assert TOOLS_JSON[0]["api_schema"]["url"] == "{{GAIA_PUBLIC_URL}}/tools/set_scene"


# ---------------------------------------------------------------- plan_tool_sync


def test_plan_creates_everything_against_an_empty_account() -> None:
    to_create, to_update = plan_tool_sync(TOOLS_JSON, [])
    assert [tool_name(t) for t in to_create] == ["set_scene", "self_state"]
    assert to_update == []


def test_plan_updates_tools_that_already_exist_by_name() -> None:
    remote = [{"id": "t1", "name": "set_scene"}, {"id": "t9", "name": "something_else"}]
    to_create, to_update = plan_tool_sync(TOOLS_JSON, remote)
    assert [tool_name(t) for t in to_create] == ["self_state"]
    assert [(tool_id, tool_name(tool)) for tool_id, tool in to_update] == [("t1", "set_scene")]


def test_plan_reads_the_wrapped_remote_shape() -> None:
    remote = [{"id": "t1", "tool_config": {"name": "set_scene"}}]
    _, to_update = plan_tool_sync(TOOLS_JSON, remote)
    assert to_update[0][0] == "t1"


def test_tool_id_of_accepts_either_spelling() -> None:
    assert tool_id_of({"id": "a"}) == "a"
    assert tool_id_of({"tool_id": "b"}) == "b"
    assert tool_id_of({}) == ""


# --------------------------------------------------------------- merge_tool_ids


def test_merge_keeps_foreign_ids_and_appends_ours() -> None:
    assert merge_tool_ids(["foreign"], ["t1", "t2"]) == ["foreign", "t1", "t2"]


def test_merge_does_not_duplicate_already_attached_ids() -> None:
    assert merge_tool_ids(["t1", "foreign"], ["t1", "t2"]) == ["foreign", "t1", "t2"]


def test_merge_drops_ids_we_no_longer_own() -> None:
    merged = merge_tool_ids(["old", "foreign"], ["t1"], previous_ids=["old"])
    assert merged == ["foreign", "t1"]


# ----------------------------------------------------------------------- parser


def test_parser_requires_a_command() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_parser_understands_sync_tools_flags(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["--agent-dir", str(tmp_path), "sync-tools", "--dry-run", "--no-attach"]
    )
    assert args.command == "sync-tools"
    assert args.dry_run is True
    assert args.no_attach is True
    assert args.agent_dir == tmp_path


def test_the_console_script_target_resolves() -> None:
    from importlib import import_module

    module = import_module("gaia.elevenlabs.sync")
    assert callable(module.main)


# ----------------------------------------------------------------------- client


def make_client(handler) -> ElevenLabsClient:
    return ElevenLabsClient(
        "test-key", base_url="https://api.test", transport=httpx.MockTransport(handler)
    )


async def test_client_sends_the_api_key_and_parses_the_agent() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("xi-api-key")
        seen["method"] = request.method
        return httpx.Response(200, json=AGENT_JSON)

    async with make_client(handler) as client:
        agent = await client.get_agent("abc")

    assert agent["name"] == "Gaia Sophia"
    assert seen == {
        "url": "https://api.test/v1/convai/agents/abc",
        "key": "test-key",
        "method": "GET",
    }


async def test_client_patches_the_agent_with_the_payload() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True})

    async with make_client(handler) as client:
        await client.patch_agent("abc", {"conversation_config": {"agent": {"prompt": {}}}})

    assert seen["method"] == "PATCH"
    assert seen["body"] == {"conversation_config": {"agent": {"prompt": {}}}}


async def test_list_tools_unwraps_the_tools_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"tools": [{"id": "t1", "name": "set_scene"}]})

    async with make_client(handler) as client:
        assert await client.list_tools() == [{"id": "t1", "name": "set_scene"}]


async def test_list_tools_accepts_a_bare_list() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[{"id": "t1", "name": "set_scene"}])

    async with make_client(handler) as client:
        assert await client.list_tools() == [{"id": "t1", "name": "set_scene"}]


async def test_create_and_update_tool_hit_the_right_urls() -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return httpx.Response(200, json={"id": "t1"})

    async with make_client(handler) as client:
        assert (await client.create_tool({"tool_config": {}}))["id"] == "t1"
        await client.update_tool("t1", {"tool_config": {}})

    assert seen == [("POST", "/v1/convai/tools"), ("PATCH", "/v1/convai/tools/t1")]


async def test_a_non_2xx_response_raises_with_status_and_body() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, text='{"detail":"bad prompt"}')

    async with make_client(handler) as client:
        with pytest.raises(ElevenLabsError) as excinfo:
            await client.get_agent("abc")

    assert excinfo.value.status_code == 422
    assert "bad prompt" in excinfo.value.body
    assert "422" in str(excinfo.value)
