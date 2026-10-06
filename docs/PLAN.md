# Gaia Sophia — Architecture Plan (binding for all implementers)

Python 3.12+, `uv`, single package `gaia/` at repo root (no src layout). Async everywhere (FastAPI + httpx).
Pydantic v2 for models, `pydantic-settings` for config. Type hints, `ruff` clean, `pytest` + `pytest-asyncio`.

## Layout
```
pyproject.toml            # deps + scripts: gaia-server, gaia-agent, gaia-ingest
.env.example
agent/elevenlabs_agent.json   # pulled agent config (already present, DO NOT modify content)
agent/tools.json          # server-tool definitions to push to ElevenLabs
scenes/*.yaml             # scene definitions (fire, ocean, forest, cosmos, heart, idle)
knowledge/                # transcripts (.md/.txt) to ingest; contains README.md + .gitkeep
data/                     # runtime: chroma db, conversation logs (gitignored)
docs/PLAN.md
gaia/
  __init__.py
  config.py               # Settings (pydantic-settings, env prefix GAIA_, reads .env)
  main.py                 # create_app(), lifespan: start/stop scheduler + device manager; `gaia-server` = uvicorn runner
  api/
    deps.py               # verify_tool_secret(header X-Gaia-Tool-Secret == settings.tool_secret)
    tools.py              # router prefix /tools  (ElevenLabs server tools call these)
    webhooks.py           # router prefix /webhooks (post-call transcript; HMAC verify)
    health.py             # GET /health
  scenes/
    models.py             # SphereState, ProjectionState, Scene
    registry.py           # SceneRegistry: builtin defaults + load YAML dir; get/list/search by tag
    orchestrator.py       # SceneOrchestrator: apply(scene_name|Scene, transition_s) -> fans out to devices; tracks current scene
  devices/
    base.py               # Protocol SphereDevice(apply(SphereState), health()), ProjectionDevice(apply(ProjectionState), health())
    manager.py            # DeviceManager: builds devices from settings (driver name -> class); startup/shutdown
    sphere/null.py        # logs only
    sphere/wled.py        # httpx POST {host}/json/state ; maps SphereState -> WLED JSON (seg col, fx, bri)
    sphere/mqtt.py        # publishes JSON to topic; uses aiomqtt if installed, else logs (stub)
    projection/null.py
    projection/osc.py     # python-osc UDP client; sends /gaia/scene <name>, /gaia/param/<k> <v>
  rag/
    chunker.py            # chunk_text(text, max_tokens≈400 words, overlap≈60) -> list[Chunk]; markdown-heading aware; front-matter (title, date, event, speakers) parsed
    embedder.py           # Embedder Protocol; OpenAIEmbedder (text-embedding-3-small), LocalEmbedder (sentence-transformers, optional import), HashEmbedder (deterministic, for tests)
    store.py              # ChromaStore(persist_dir, collection) upsert/query/delete_by_source
    ingest.py             # walk knowledge/, hash-skip unchanged files (manifest json in data/), chunk, embed, upsert; `gaia-ingest` CLI (argparse): ingest [--reset], status
    search.py             # KnowledgeSearch.search(query, k, filters) -> list[Hit{text, source, title, score, meta}]
  heartbeat/
    scheduler.py          # create_scheduler(app_state) -> AsyncIOScheduler; registers behaviours
    behaviours.py         # Behaviour base (name, interval, run(ctx)); AmbientBreath (slow brightness pulse on sphere), IdleReturn (after N min without scene change -> idle scene)
  elevenlabs/
    client.py             # httpx client: get_agent, patch_agent, list/create/update tools (xi-api-key)
    sync.py               # pull -> agent/elevenlabs_agent.json ; push (only conversation_config.agent.prompt.{prompt,tool_ids,llm,temperature} + first_message) ; diff ; sync-tools (agent/tools.json -> create/update webhook tools, attach ids) ; `gaia-agent` CLI
tests/
  test_chunker.py, test_scene_registry.py, test_orchestrator.py (null devices), test_tools_api.py (TestClient, HashEmbedder, tmp chroma)
```

## Key models (scenes/models.py)
```python
class SphereState(BaseModel):
    color: str = "#2E8B57"            # hex primary
    color2: str | None = None
    effect: str = "solid"             # solid|breathe|wave|fire|sparkle|rainbow
    brightness: float = 0.7           # 0..1
    speed: float = 0.5                # 0..1
class ProjectionState(BaseModel):
    cue: str = "idle"                 # name of projection cue/clip
    intensity: float = 1.0
    params: dict[str, float | str] = {}
class Scene(BaseModel):
    name: str; description: str = ""; tags: list[str] = []
    sphere: SphereState = SphereState(); projection: ProjectionState = ProjectionState()
```
Registry: builtin scenes `idle, fire, ocean, forest, cosmos, heart` (also exported as YAML in scenes/). YAML files override builtins with same name. Names are lowercase, lookup case-insensitive.

## Settings (config.py, env prefix GAIA_)
host, port, tool_secret, elevenlabs_api_key, elevenlabs_agent_id (default MwssNrwvoapxdRWthzbr), elevenlabs_webhook_secret,
sphere_driver (null|wled|mqtt), wled_host, mqtt_host, mqtt_port, mqtt_topic,
projection_driver (null|osc), osc_host, osc_port,
embedder (hash|openai|local), openai_api_key, embedding_model, chroma_dir (data/chroma), knowledge_dir (knowledge), scenes_dir (scenes),
heartbeat_enabled (bool), idle_scene ("idle"), idle_after_minutes (10), log_level.

## Tool endpoints (api/tools.py) — all POST, JSON, require X-Gaia-Tool-Secret
- `/tools/set_scene` {scene: str, transition_seconds?: float} -> {ok, scene, description}
- `/tools/list_scenes` {} -> {scenes: [{name, description, tags}]}
- `/tools/set_sphere` {color?, effect?, brightness?, speed?} -> partial update of current sphere state
- `/tools/knowledge_search` {query: str, k?: int=5} -> {results: [{text, source, title, score}]}  (text trimmed to ~800 chars each; formatted for spoken use)
- `/tools/current_state` {} -> {scene, sphere, projection}
agent/tools.json mirrors these as ElevenLabs "webhook" tool definitions (url uses `{{GAIA_PUBLIC_URL}}` placeholder replaced by settings.public_url at sync time; header X-Gaia-Tool-Secret).

## Webhook (api/webhooks.py)
POST /webhooks/elevenlabs/post-call : verify `ElevenLabs-Signature` header (t=...,v0=hmac_sha256(secret, f"{t}.{body}")), store payload to data/conversations/{conversation_id}.json, and if transcript present, also write a markdown transcript to knowledge/conversations/{date}_{id}.md (front-matter: title, date, source: elevenlabs) so it becomes RAG-ingestable.

## Heartbeat
APScheduler AsyncIOScheduler started in lifespan when heartbeat_enabled. Behaviours receive a `Context(orchestrator, registry, settings, store?)`. Keep it a skeleton with 2 working behaviours; make adding one = subclass + register in a list.

## Conventions
- All device calls wrapped in try/except with logging; devices must never raise into the API.
- Use `logging` (module loggers), not print. CLIs via argparse.
- Tests must not need network, API keys, or a real Chroma (use tmp_path persist dir; chromadb is a real dep and works locally).
