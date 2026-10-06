"""The ElevenLabs post-call webhook: signature, storage and transcript rendering."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from gaia.api.webhooks import MAX_SIGNATURE_AGE_S, SIGNATURE_HEADER, verify_signature
from gaia.config import Settings
from gaia.main import create_app
from gaia.rag.chunker import parse_front_matter
from gaia.rag.store import CONVERSATIONS_COLLECTION

SECRET = "webhook-secret"
CONVERSATION_ID = "conv_0123456789abcdef"
START = 1_755_000_000  # 2025-08-12 in UTC


def payload(conversation_id: str = CONVERSATION_ID) -> dict:
    return {
        "type": "post_call_transcription",
        "event_timestamp": START + 120,
        "data": {
            "conversation_id": conversation_id,
            "agent_id": "MwssNrwvoapxdRWthzbr",
            "transcript": [
                {"role": "agent", "message": "Greetings dignified one.", "time_in_call_secs": 0},
                {
                    "role": "user",
                    "message": "I came to ask about the fire.",
                    "time_in_call_secs": 4,
                },
                {"role": "agent", "message": None, "time_in_call_secs": 5},
                {"role": "agent", "message": "Then let us sit in it.", "time_in_call_secs": 7},
            ],
            "metadata": {"start_time_unix_secs": START, "call_duration_secs": 137},
            "analysis": {"transcript_summary": "A visitor asked about fire and grief."},
        },
    }


def sign(body: bytes, secret: str = SECRET, timestamp: int | None = None) -> str:
    stamp = int(time.time()) if timestamp is None else timestamp
    digest = hmac.new(secret.encode(), f"{stamp}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={stamp},v0={digest}"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        sphere_driver="null",
        projection_driver="null",
        heartbeat_enabled=False,
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
        knowledge_dir=tmp_path / "knowledge",
        data_dir=tmp_path / "data",
        scenes_dir="scenes",
        query_translation=False,
        elevenlabs_webhook_secret=SECRET,
        ingest_on_webhook=False,
    )


@pytest.fixture
def client(settings: Settings):
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def post(client: TestClient, body: dict, signature: str | None = None):
    raw = json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if signature is not None:
        headers[SIGNATURE_HEADER] = signature
    return client.post("/webhooks/elevenlabs/post-call", content=raw, headers=headers)


# ------------------------------------------------------------------ signature


def test_verify_signature_accepts_a_fresh_signature() -> None:
    body = b'{"hello":"world"}'
    assert verify_signature(SECRET, sign(body, timestamp=1000), body, now=1000) is True


def test_verify_signature_rejects_a_tampered_body() -> None:
    header = sign(b'{"hello":"world"}', timestamp=1000)
    assert verify_signature(SECRET, header, b'{"hello":"moon"}', now=1000) is False


def test_verify_signature_rejects_the_wrong_secret() -> None:
    body = b"{}"
    assert verify_signature("other", sign(body, timestamp=1000), body, now=1000) is False


def test_verify_signature_rejects_a_stale_signature() -> None:
    body = b"{}"
    header = sign(body, timestamp=1000)
    assert verify_signature(SECRET, header, body, now=1000 + MAX_SIGNATURE_AGE_S + 1) is False


@pytest.mark.parametrize("header", [None, "", "nonsense", "t=1000", "v0=abcd", "t=abc,v0=abcd"])
def test_verify_signature_rejects_malformed_headers(header: str | None) -> None:
    assert verify_signature(SECRET, header, b"{}", now=1000) is False


def test_verify_signature_rejects_an_empty_secret() -> None:
    body = b"{}"
    assert verify_signature("", sign(body, timestamp=1000), body, now=1000) is False


# --------------------------------------------------------------------- route


def test_bad_signature_is_unauthorized(client: TestClient) -> None:
    assert post(client, payload(), signature="t=1,v0=deadbeef").status_code == 401


def test_missing_signature_is_unauthorized(client: TestClient) -> None:
    assert post(client, payload()).status_code == 401


def test_other_event_types_are_ignored(client: TestClient) -> None:
    body = {"type": "post_call_audio", "data": {"conversation_id": CONVERSATION_ID}}
    response = post(client, body, signature=sign(json.dumps(body).encode()))
    assert response.status_code == 200
    assert response.json() == {"ok": True, "ignored": "post_call_audio"}


def test_missing_conversation_id_is_rejected(client: TestClient) -> None:
    body = {"type": "post_call_transcription", "data": {}}
    response = post(client, body, signature=sign(json.dumps(body).encode()))
    assert response.status_code == 400


def test_a_signed_call_writes_both_files(client: TestClient, settings: Settings) -> None:
    raw = json.dumps(payload()).encode()
    response = client.post(
        "/webhooks/elevenlabs/post-call",
        content=raw,
        headers={SIGNATURE_HEADER: sign(raw), "Content-Type": "application/json"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["conversation_id"] == CONVERSATION_ID

    stored = settings.data_dir / "conversations" / f"{CONVERSATION_ID}.json"
    assert json.loads(stored.read_text()) == payload()

    transcript = settings.knowledge_dir / "conversations" / f"2025-08-12_{CONVERSATION_ID}.md"
    assert transcript.is_file()
    assert Path(body["path"]) == transcript


def test_front_matter_and_sections_are_correct(client: TestClient, settings: Settings) -> None:
    raw = json.dumps(payload()).encode()
    client.post(
        "/webhooks/elevenlabs/post-call",
        content=raw,
        headers={SIGNATURE_HEADER: sign(raw), "Content-Type": "application/json"},
    )
    text = (
        settings.knowledge_dir / "conversations" / f"2025-08-12_{CONVERSATION_ID}.md"
    ).read_text()
    meta, rest = parse_front_matter(text)

    assert meta["title"] == f"Conversation 2025-08-12 {CONVERSATION_ID[:8]}"
    assert str(meta["date"]) == "2025-08-12"
    assert meta["source"] == "elevenlabs"
    assert meta["conversation_id"] == CONVERSATION_ID
    assert meta["duration_secs"] == 137
    assert meta["summary"] == "A visitor asked about fire and grief."

    assert "## Summary" in rest
    assert "## Transcript" in rest
    assert "**Gaia:** Greetings dignified one." in rest
    assert "**Visitor:** I came to ask about the fire." in rest
    assert rest.count("**Gaia:**") == 2  # the empty turn is dropped


def test_a_conversation_logged_event_is_published(client: TestClient) -> None:
    raw = json.dumps(payload()).encode()
    client.post(
        "/webhooks/elevenlabs/post-call",
        content=raw,
        headers={SIGNATURE_HEADER: sign(raw), "Content-Type": "application/json"},
    )
    types = [event.type for event in client.app.state.bus.history()]
    assert "conversation_logged" in types
    logged = next(e for e in client.app.state.bus.history() if e.type == "conversation_logged")
    assert logged.data["conversation_id"] == CONVERSATION_ID
    assert logged.data["path"].endswith(".md")


def test_a_nasty_conversation_id_cannot_escape_the_directory(
    client: TestClient, settings: Settings
) -> None:
    body = payload("../../etc/passwd")
    raw = json.dumps(body).encode()
    response = client.post(
        "/webhooks/elevenlabs/post-call",
        content=raw,
        headers={SIGNATURE_HEADER: sign(raw), "Content-Type": "application/json"},
    )
    assert response.status_code == 200
    written = Path(response.json()["raw_path"]).resolve()
    assert written.parent == (settings.data_dir / "conversations").resolve()


def test_without_a_secret_the_webhook_is_open_when_unsigned_is_allowed(tmp_path: Path) -> None:
    settings = Settings(
        sphere_driver="null",
        projection_driver="null",
        heartbeat_enabled=False,
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
        knowledge_dir=tmp_path / "knowledge",
        data_dir=tmp_path / "data",
        scenes_dir="scenes",
        elevenlabs_webhook_secret="",
        webhook_allow_unsigned=True,
        ingest_on_webhook=False,
    )
    with TestClient(create_app(settings)) as client:
        assert post(client, payload()).status_code == 200


def test_without_a_secret_the_webhook_is_disabled_by_default(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        sphere_driver="null",
        projection_driver="null",
        heartbeat_enabled=False,
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
        knowledge_dir=tmp_path / "knowledge",
        data_dir=tmp_path / "data",
        scenes_dir="scenes",
        elevenlabs_webhook_secret="",
        ingest_on_webhook=False,
    )
    with TestClient(create_app(settings)) as client:
        response = post(client, payload())
    assert response.status_code == 404
    assert response.json()["detail"] == "Webhook disabled"
    assert not (settings.knowledge_dir / "conversations").exists()
    assert not (settings.data_dir / "conversations").exists()


def test_the_transcript_is_ingestable(client: TestClient, settings: Settings) -> None:
    """The rendered document must survive the chunker the ingest uses."""
    raw = json.dumps(payload()).encode()
    client.post(
        "/webhooks/elevenlabs/post-call",
        content=raw,
        headers={SIGNATURE_HEADER: sign(raw), "Content-Type": "application/json"},
    )
    text = (
        settings.knowledge_dir / "conversations" / f"2025-08-12_{CONVERSATION_ID}.md"
    ).read_text()
    assert yaml.safe_load(text.split("---")[1])  # front matter is valid YAML

    from gaia.rag.chunker import chunk_text

    chunks = chunk_text(text, source="conversations/x.md")
    assert chunks
    assert chunks[0].title == f"Conversation 2025-08-12 {CONVERSATION_ID[:8]}"


def test_the_transcript_is_ingested_apart_from_the_knowledge(tmp_path: Path) -> None:
    """With ``ingest_on_webhook`` on, the conversation is indexed in its own
    collection — and never surfaces in the knowledge search."""
    settings = Settings(
        sphere_driver="null",
        projection_driver="null",
        heartbeat_enabled=False,
        embedder="hash",
        chroma_dir=tmp_path / "chroma",
        knowledge_dir=tmp_path / "knowledge",
        data_dir=tmp_path / "data",
        scenes_dir="scenes",
        tool_secret=SECRET,
        elevenlabs_webhook_secret=SECRET,
        ingest_on_webhook=True,
    )
    with TestClient(create_app(settings)) as client:
        raw = json.dumps(payload()).encode()
        response = client.post(
            "/webhooks/elevenlabs/post-call",
            content=raw,
            headers={SIGNATURE_HEADER: sign(raw), "Content-Type": "application/json"},
        )
        assert response.json()["ingesting"] is True

        store = client.app.state.store
        conversations = store.sibling(CONVERSATIONS_COLLECTION)
        indexed: set[str] = set()
        deadline = time.monotonic() + 10
        while not indexed and time.monotonic() < deadline:
            time.sleep(0.05)
            indexed = {s for s in conversations.sources() if s.startswith("conversations/")}

        hits = client.post(
            "/tools/knowledge_search",
            json={"query": "fire"},
            headers={"X-Gaia-Tool-Secret": SECRET},
        )
        results = hits.json()["results"]

    assert indexed, "the background ingest never indexed the transcript"
    assert not any(source.startswith("conversations/") for source in store.sources())
    assert not any(
        str(result.get("source", "")).startswith("conversations/")
        or result.get("title") == f"Conversation 2025-08-12 {CONVERSATION_ID[:8]}"
        for result in results
    )
