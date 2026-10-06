# Gaia Sophia

Voice-driven scene orchestration for an installation: an LED sphere and a
projection-mapped dome tent, spoken to through an ElevenLabs conversational
agent that reaches back into the transcripts of every past session.

The agent talks to this server through HTTP **server tools** — when the
conversation turns to fire, the room turns to fire; when a visitor asks what
was said here before, the server searches the collective memory and hands back
a passage written to be spoken aloud.

## What is in here

| Path | What it does |
| --- | --- |
| `gaia/main.py` | `create_app()` and the `gaia-server` entry point |
| `gaia/api/` | `/health`, `/tools/*` (agent server tools), `/heartbeat`, `/events` |
| `gaia/scenes/` | Scene models, the registry and the orchestrator |
| `gaia/devices/` | Sphere (null, WLED, MQTT) and projection (null, OSC) drivers |
| `gaia/rag/` | Chunking, embedding, Chroma storage and semantic search |
| `gaia/heartbeat/` | Vitals and the background behaviours that give it a pulse |
| `gaia/conversation/` | Gaia's own mind, plus her ears and voice (`gaia-talk`) |
| `scenes/*.yaml` | Scene definitions; a file overrides the builtin of the same name |
| `knowledge/` | Transcripts to ingest (`.md` / `.txt`) |
| `agent/tools.json` | Webhook tool definitions to push to ElevenLabs |

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # create .venv and install everything
cp .env.example .env    # then edit: at minimum set GAIA_TOOL_SECRET
```

Optional extras:

```bash
uv sync --extra local   # sentence-transformers, for offline embeddings
uv sync --extra mqtt    # aiomqtt, for the MQTT sphere driver
uv sync --extra stt     # faster-whisper, for transcribing on this machine
```

## Run the server

```bash
uv run gaia-server
```

It serves on `GAIA_HOST:GAIA_PORT` (default `0.0.0.0:8000`), applies the idle
scene on startup and shuts the devices down again on exit.

Check it is alive:

```bash
curl -s localhost:8000/health | jq
```

With the default `GAIA_SPHERE_DRIVER=null` and `GAIA_PROJECTION_DRIVER=null`
nothing is sent to real hardware — the drivers only log what they would do, so
the whole system can be developed and demoed on a laptop.

## Ingest the knowledge base

Drop transcripts as `.md` or `.txt` into `knowledge/` (front matter with
`title`, `date`, `event`, `speakers` is picked up), then:

```bash
uv run gaia-ingest ingest          # chunk, embed and upsert changed files
uv run gaia-ingest ingest --reset  # wipe the collection and start over
uv run gaia-ingest status          # how many chunks are stored
```

Unchanged files are skipped by content hash, so re-running is cheap. With
`GAIA_EMBEDDER=hash` this works entirely offline; switch to `openai` (and set
`GAIA_OPENAI_API_KEY`) for embeddings good enough to search with.

## The tool endpoints

Every `/tools/*` endpoint is `POST` with a JSON body and requires the shared
secret in the `X-Gaia-Tool-Secret` header. Without it you get `401`.

```bash
SECRET=$(grep GAIA_TOOL_SECRET .env | cut -d= -f2)
H="X-Gaia-Tool-Secret: $SECRET"

# Which scenes exist?
curl -s -X POST localhost:8000/tools/list_scenes -H "$H" | jq

# Set the room on fire, over three seconds
curl -s -X POST localhost:8000/tools/set_scene -H "$H" \
  -H "Content-Type: application/json" \
  -d '{"scene": "fire", "transition_seconds": 3}' | jq

# Nudge a single property without leaving the scene
curl -s -X POST localhost:8000/tools/set_sphere -H "$H" \
  -H "Content-Type: application/json" \
  -d '{"brightness": 0.25, "speed": 0.1}' | jq

# What is showing right now?
curl -s -X POST localhost:8000/tools/current_state -H "$H" | jq

# Search everything that was ever said here
curl -s -X POST localhost:8000/tools/knowledge_search -H "$H" \
  -H "Content-Type: application/json" \
  -d '{"query": "what did people say about grief", "k": 5}' | jq

# How are you?
curl -s -X POST localhost:8000/tools/self_state -H "$H" | jq

# Are your ears open?
curl -s -X POST localhost:8000/tools/voice -H "$H" \
  -H "Content-Type: application/json" -d '{"action": "status"}' | jq
```

Read-only endpoints need no secret:

```bash
curl -s localhost:8000/health | jq
curl -s localhost:8000/heartbeat | jq
curl -s "localhost:8000/events?n=20" | jq
curl -N localhost:8000/heartbeat/stream       # server-sent events, live
```

Interactive API docs are at `http://localhost:8000/docs`.

## Connecting the ElevenLabs agent

`agent/tools.json` holds the six webhook tool definitions the agent needs. The
URLs contain `{{GAIA_PUBLIC_URL}}` and `{{GAIA_TOOL_SECRET}}`, which are
substituted from the settings when the tools are pushed:

```bash
uv run gaia-agent pull        # refresh agent/elevenlabs_agent.json
uv run gaia-agent sync-tools  # create/update the webhook tools and attach them
uv run gaia-agent push        # push prompt, llm, temperature, first message
```

`GAIA_PUBLIC_URL` must be an address ElevenLabs can actually reach, so during
development put a tunnel in front of the server (`cloudflared tunnel --url
http://localhost:8000` or `ngrok http 8000`) and set `GAIA_PUBLIC_URL` to the
public https URL it prints.

## Voice

Gaia listens and answers out loud in the same process that runs everything
else, so a spoken conversation moves the sphere and lands on the event stream
(`user_utterance`, `agent_utterance`, `session_state`) the projection system is
already watching — see `docs/FEED.md`.

```bash
GAIA_VOICE_ENABLED=true
```

With that set, the server opens the microphone on startup. If there is no
microphone, no API key or no transcriber, it logs a warning and carries on
without a voice rather than refusing to start. Ears can also be opened and
closed while it runs:

```bash
curl -s -X POST localhost:8000/tools/voice -H "$H" \
  -H "Content-Type: application/json" -d '{"action": "start"}' | jq
curl -s -X POST localhost:8000/tools/voice -H "$H" \
  -H "Content-Type: application/json" -d '{"action": "status"}' | jq
# {"running": true, "state": "listening", "stt": "auto", "tts": "auto",
#  "barge_in": true}
```

### Being interrupted

Talking over her cuts her off mid-sentence. In a dome the speakers stand next
to the microphone, so she hears herself: `GAIA_BARGE_IN_GRACE_S` ignores the
opening seconds of a reply and `GAIA_BARGE_IN_MIN_SPEECH_S` waits for an
unbroken run of voice before believing anybody is really there. If she still
interrupts herself, take interruption away — from `.env` with
`GAIA_BARGE_IN_ENABLED=false`, or while she runs:

```bash
curl -s -X POST localhost:8000/tools/voice -H "$H" \
  -H "Content-Type: application/json" \
  -d '{"action": "set_barge_in", "enabled": false}' | jq
```

### Talking to her in the terminal

```bash
uv run gaia-talk --list-devices   # what this machine can hear and speak through
uv run gaia-talk --voice          # spoken conversation, Ctrl-C to end
uv run gaia-talk --text           # typed conversation (the default)
```

`--voice` builds the whole installation in the terminal process, so it behaves
exactly like the server does — it just prints the turns as they happen.

### Choosing devices

Both settings take a device index or any part of a device name, and default to
whatever the system has chosen:

```bash
GAIA_MIC_DEVICE=scarlett       # or: GAIA_MIC_DEVICE=1
GAIA_SPEAKER_DEVICE=
```

### Providers

`GAIA_STT` and `GAIA_TTS` default to `auto`, which picks the best thing
available. **Nothing has to be configured** — with no keys at all she
transcribes locally and answers in the macOS system voice.

| | needs | set with |
| --- | --- | --- |
| **STT — ElevenLabs Scribe** | `GAIA_ELEVENLABS_API_KEY` | `GAIA_STT=elevenlabs` |
| **STT — faster-whisper** | `uv sync --extra stt` (first run downloads the model) | `GAIA_STT=whisper` |
| **TTS — ElevenLabs** | `GAIA_ELEVENLABS_API_KEY` **and** `GAIA_ELEVENLABS_VOICE_ID` | `GAIA_TTS=elevenlabs` |
| **TTS — macOS `say`** | macOS | `GAIA_TTS=say` |
| **TTS — silent** | nothing; she prints instead of speaking | `GAIA_TTS=none` |

`auto` reaches for ElevenLabs when the key (and, for speech, the voice id) is
there, and otherwise stays on this machine. One `INFO` line at startup says
which it chose and why.

For `say`, pick a voice with `GAIA_SAY_VOICE`; `say -v '?'` lists what is
installed, and better German and English voices can be added under
System Settings → Accessibility → Spoken Content → System Voice → Manage Voices.

The ElevenLabs voice settings default to the ones the conversational agent was
tuned with (stability 0.55, similarity 0.8, speed 0.89) on `eleven_flash_v2_5`,
the low-latency model (`eleven_turbo_v2_5` is deprecated);
`GAIA_ELEVENLABS_TTS_MODEL=eleven_v3` or `eleven_v4_turbo` are worth trying if your account has them.

### Latency

The spoken path, end to end:

1. The visitor stops talking; after `GAIA_MIN_SILENCE_S` of quiet the turn ends. Silence longer than `GAIA_STT_EARLY_SILENCE_S` is already transcribed in the background.
2. Scribe returns the transcript while knowledge recall runs against the cache, never waiting on a translation.
3. The LLM streams its answer; each finished sentence is handed on at once.
4. ElevenLabs speaks sentence by sentence (HTTP streaming), so the first words play while the rest is still being written.
5. Playback is one continuous output stream per reply; she stays in `speaking` until it has really finished.

Every turn logs one line, and publishes the same numbers as a `turn_latency` event (see `docs/FEED.md`):

```
turn latency: first_audio=1850ms response=1050ms | endpoint=800ms stt=210ms recall=40ms llm_ttft=420ms first_sentence=610ms llm=1400ms tts=260ms | rounds=0 streamed=True
```

`first_audio` counts from the visitor's real end of speech, `response` from
the endpoint. To compare before and after in the same room, run once with
`GAIA_VOICE_STREAMING=false` (the old, unstreamed path) and once with the default.

| setting | effect |
| --- | --- |
| `GAIA_VOICE_LLM_MODEL` | a faster model for the spoken loop only (empty = `GAIA_LLM_MODEL`) |
| `GAIA_LLM_MAX_TOKENS` | cap on a spoken answer (220); keeps replies short |
| `GAIA_LLM_PROVIDER_SORT` | OpenRouter provider routing, `latency` by default |
| `GAIA_ELEVENLABS_TTS_MODEL` | `eleven_flash_v2_5` by default; trade speed against quality |
| `GAIA_STT_SPECULATIVE` | transcribe during the silence window and keep the result if the visitor stays quiet |
| `GAIA_STT_EARLY_SILENCE_S` | how much silence (0.3 s) before that speculative transcription starts |
| `GAIA_RECALL_TRANSLATION_BUDGET_S` | how long recall may wait for a translation (0 = never) |
| `GAIA_MIN_SILENCE_S` | end-of-turn silence (0.8 s); shorter cuts off people who pause to think and changes how music blips merge into segments, so retune the music filters if you lower it |

### Voice reflections

Left alone, Gaia can say one of her idle reflections out loud. It is off by
default, because unasked sound on the dome speakers and the TTS cost should be a
deliberate choice:

```bash
GAIA_REFLECTION_VOICE=true
```

Only her own musings are spoken, never raw excerpts, and only whole sentences up
to 320 characters. At most one is spoken every
`GAIA_REFLECTION_VOICE_MIN_INTERVAL_MINUTES` (10), and only after
`GAIA_REFLECTION_VOICE_QUIET_AFTER_S` (120) seconds without any interaction. It
never starts while a visitor is being heard or answered, and she does not
wake herself with it: the microphone treats a reflection like her own speech.
The feed shows `reflection_voice` events and `spoken: true` on the `thought`.

### Hearing

A visitor's turn ends after `GAIA_MIN_SILENCE_S` of quiet (0.8 s) or
`GAIA_MAX_UTTERANCE_S` (30 s), whichever comes first, and anything holding less
than `GAIA_MIN_SPEECH_S` (0.5 s) of voice is ignored as noise. Speaking while
Gaia is talking cuts her off. After `GAIA_VOICE_SESSION_TIMEOUT_S` (90 s)
without a word the conversation is closed and written into
`knowledge/conversations/`, where the next ingest turns it into memory.

Voice activity detection uses `webrtcvad` by default and falls back to a
loudness threshold with an adaptive noise floor; in a room with constant
machine noise, `GAIA_VAD=energy` is sometimes the calmer of the two.

### Not listening to the music

A room with a PA in it is the hard case: music trips any voice detector, and a
transcriber handed two seconds of a song will invent words for it rather than
admit it heard nothing. Three filters stand between the microphone and the
brain, and all three are worth turning up if she keeps waking to a playlist:

- `GAIA_VAD_AGGRESSIVENESS` (0–3, default 3) — how strict `webrtcvad` is
  about what counts as a voice at all.
- The segmenter also wants the voice to be *dense*: music trips the detector in
  blips, and blips scattered over ten seconds are not somebody talking, however
  much they add up to.
- `GAIA_STT_MIN_WORDS` (2) and `GAIA_STT_MIN_CONFIDENCE` (0.4) throw the
  transcript away afterwards — a single word, or words the provider itself is
  unsure of, never reach her. Dropped segments are logged at INFO with the
  reason (`dropped: confidence 0.21`), so a live room can be tuned by watching
  the log.

## Hardware

### Sphere — WLED

```bash
GAIA_SPHERE_DRIVER=wled
GAIA_WLED_HOST=192.168.1.42     # IP or hostname of the WLED controller
```

Scene and sphere states are mapped to WLED's JSON API (`POST /json/state`):
colours become segment colours, `effect` maps to a WLED effect, `brightness`
to `bri` and `transition_seconds` to a crossfade. If `GAIA_WLED_HOST` is empty
the server logs a warning and falls back to the null sphere instead of failing
to start.

### Sphere — MQTT

```bash
GAIA_SPHERE_DRIVER=mqtt
GAIA_MQTT_HOST=localhost
GAIA_MQTT_PORT=1883
GAIA_MQTT_TOPIC=gaia/sphere
```

Publishes the sphere state as JSON to the topic. Needs `uv sync --extra mqtt`.

### Projection — OSC

```bash
GAIA_PROJECTION_DRIVER=osc
GAIA_OSC_HOST=127.0.0.1         # machine running Resolume / TouchDesigner
GAIA_OSC_PORT=9000
```

Sends `/gaia/scene <name>` on every scene change and `/gaia/param/<key> <value>`
for each projection parameter.

## Development

```bash
uv run pytest              # the whole suite; no network or API keys needed
uv run ruff check gaia tests
uv run ruff format gaia tests
```

Tests run against the null drivers, the hash embedder and a temporary Chroma
directory, so nothing touches real hardware or the persisted knowledge base.

All configuration lives in `gaia/config.py` and is documented field by field in
`.env.example`.
