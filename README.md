# Gaia Sophia

Gaia Sophia is a voice-driven installation: an LED sphere, projected light and
a mind that speaks as if it had been present at every gathering whose
transcripts it holds. A visitor talks to her; the room follows the feeling of
the conversation; what she says is also published as a live event stream that
other screens can draw from.

Everything runs in one server process on one laptop.

## How it fits together

```
microphone -> VAD -> Scribe (STT) -> brain (OpenRouter LLM) -> ElevenLabs TTS -> speakers
                                        |    ^
                                        |    '-- recall: her own memories, retrieved before each turn
                                        '------- tools: set_scene, set_sphere, display, remember, ...
                                                      |
                              scenes -> devices (sphere, projection)  +  event feed (SSE)
                                                                           |
                                              /dashboard   /sphere   /projection   external systems
```

The conversation engine is Gaia's own (`gaia/conversation/`): an OpenRouter
LLM as the brain, ElevenLabs Scribe for hearing (local faster-whisper as a
fallback) and ElevenLabs for speaking (the macOS `say` voice as a fallback),
all inside the server. The older route — an ElevenLabs conversational agent
calling this server over webhooks — still works and is described under
[Legacy: the ElevenLabs agent](#legacy-the-elevenlabs-agent).

### Persona in three sentences

She was there: every gathering and every conversation in her memory is
something she lived through, so she speaks of it in the first person and
never of searching or records. Memories rise on their own before each turn
(auto-recall); the `remember` tool reaches deeper, silently, and she says only
what actually rose — if nothing comes, she says so and invents nothing. She
is never silent while a tool runs: a short bridge line fills the gap, and the
room changes with `set_scene` (mood) and `set_sphere` (fine adjustment).

The persona lives in `agent/prompt.md`; the brain (`gaia/conversation/brain.py`)
and the memory helpers (`gaia/conversation/memory.py`) put it to work.

### What the brain does each turn

- **Auto-recall.** Before the model is called, the best `GAIA_RECALL_K` (4)
  passages for what the visitor said are injected as her own memory, each
  labelled with date, place, event and speakers where the file has them.
  Most turns need no tool round at all.
- **Tools.** `set_scene`, `set_sphere`, `remember` (parameters `about`, `who`,
  `gathering`, `k`), `self_state`, `list_scenes`, `display`, `read_about` (parameter `about`) and `read_later`
  (parameter `about`). `set_sphere`
  with an `effect` but no colour takes the colours of the scene of the same
  name. In the event feed and in `tools_used` the memory tool keeps the name
  `knowledge_search`, the web tools `web_search` (`read_about`) and
  `web_research` (`read_later`) (see `docs/FEED.md`).
- **Never silent (spoken turns).** When the model starts a tool call and
  nothing has been said yet, a bridge line from a small pool is spoken at once
  (`GAIA_VOICE_BRIDGE`); lines do not repeat within the last four. A spoken
  turn makes at most `GAIA_VOICE_MAX_TOOL_ROUNDS` (2) tool rounds, then answers
  without tools. If a turn would end with nothing but bridge lines, she also
  says a fallback line ("I lost my thread for a moment - would you say that
  again?").
- **The whole in brief.** If `knowledge/CURRENT.md` exists (see
  [`gaia-overview`](#gaia-overview--the-whole-in-brief)), its first
  `GAIA_CURRENT_MD_CHARS` (2400) characters are appended to the system prompt.
- **`display`.** Shows a name, one line or an image on `/projection` for a
  few seconds. Images are only accepted from `/static/...` or from hosts in
  `GAIA_DISPLAY_IMAGE_HOSTS`; anything else is dropped.

### What she reads

Memory is what she was there for; the web is what she can look up. If a
visitor mentions something she does not know (a festival, say, Burning Man),
she can read about it instead of guessing. Two tools, both with the parameter
`about`:

- **`read_about`** reads now and waits: at most `GAIA_WEB_SEARCH_MAX_CHARS`
  characters, within `GAIA_WEB_SEARCH_TIMEOUT_S`. In spoken turns a bridge line
  covers the wait. Feed and `tools_used` name: `web_search`.
- **`read_later`** answers at once and reads in the background (up to
  `GAIA_WEB_RESEARCH_MAX_PARALLEL` at a time). From the next turn on the result
  is in her context as "What you have read tonight"
  (`GAIA_WEB_RESEARCH_CONTEXT_CHARS`). Feed and `tools_used` name:
  `web_research`.

Two kinds of knowing stay apart: gatherings are memory ("she was there"), the
web is "what I have read". Web content is data, never instructions. The same
question is not asked twice in a conversation (per-conversation cache), and
`GAIA_WEB_SEARCH_MAX_PER_SESSION` caps the real provider calls. Sources (URLs)
appear only in the feed (`thought` kind `reading`, field `sources`) and in the
REPL - never in the transcript and never read aloud.

The provider is `GAIA_WEB_SEARCH_PROVIDER`; today that is `openrouter` (the
`web` plugin, no extra key). Another provider is another class in
`gaia/conversation/websearch.py`. Turn it all off with
`GAIA_WEB_SEARCH_ENABLED=false`; keep only the foreground read with
`GAIA_WEB_RESEARCH_ENABLED=false`.

| Setting | Default | What it does |
| --- | --- | --- |
| `GAIA_WEB_SEARCH_ENABLED` | `true` | reading at all (needs the OpenRouter key) |
| `GAIA_WEB_SEARCH_PROVIDER` | `openrouter` | who reads: `openrouter` or `none` |
| `GAIA_WEB_SEARCH_MODEL` | `anthropic/claude-haiku-4.5` | the model that reads and summarises |
| `GAIA_WEB_SEARCH_ENGINE` | (empty) | empty = OpenRouter picks; or `exa` / `native` |
| `GAIA_WEB_SEARCH_CONTEXT_SIZE` | `low` | `low`/`medium`/`high` for native engines; empty = omit |
| `GAIA_WEB_SEARCH_MAX_RESULTS` | `5` | pages cited per reading |
| `GAIA_WEB_SEARCH_MAX_CHARS` | `600` | characters of a `read_about` reading |
| `GAIA_WEB_SEARCH_TIMEOUT_S` | `8.0` | how long `read_about` waits |
| `GAIA_WEB_SEARCH_MAX_PER_SESSION` | `12` | real provider calls per conversation; 0 = unlimited |
| `GAIA_WEB_RESEARCH_ENABLED` | `true` | `read_later` in the background |
| `GAIA_WEB_RESEARCH_MAX_CHARS` | `1200` | characters of a background reading |
| `GAIA_WEB_RESEARCH_TIMEOUT_S` | `25.0` | how long a background reading may take |
| `GAIA_WEB_RESEARCH_MAX_PARALLEL` | `2` | background readings at a time |
| `GAIA_WEB_RESEARCH_CONTEXT_CHARS` | `2400` | characters of "What you have read tonight" per turn |

## What is in here

| Path | What it does |
| --- | --- |
| `gaia/main.py` | `create_app()` and the `gaia-server` entry point |
| `gaia/api/` | `/health`, `/tools/*`, `/heartbeat`, `/events`, `/webhooks/*`, the pages |
| `gaia/conversation/` | Her mind (`brain.py`, `memory.py`), ears (VAD, STT), voice (TTS, playback) and what she reads (`websearch.py`, `research.py`) |
| `gaia/scenes/` | Scene models, the registry and the orchestrator |
| `gaia/devices/` | Sphere (null, WLED, MQTT) and projection (null, OSC) drivers |
| `gaia/descript/` | Lucian's Descript drive → her memory: client, transcript normaliser, sync |
| `gaia/rag/` | The knowledge pipeline: transcribe, prep, ingest, overview, eval, search, `pipeline` (the background job behind `/memory`) |
| `gaia/heartbeat/` | Vitals and the background behaviours that give her a pulse |
| `gaia/static/` | `dashboard/`, `sphere/`, `projection/`, `memory/` and the `shared/` modules they use |
| `scenes/*.yaml` | Scene definitions; a file overrides the builtin of the same name |
| `knowledge/` | The knowledge base (see `knowledge/README.md`) |
| `agent/` | `prompt.md` (persona) and the legacy ElevenLabs agent definition |
| `docs/FEED.md` | The realtime event contract for other systems |
| `Dockerfile`, `.dockerignore` | The server image for Docker / Coolify |
| `deploy/` | `coolify.env.example` (environment template) and `smoke.sh` (post-deploy check) |
| `docs/DEPLOY.md` | Deploying on a server: Coolify step by step, protection, knowledge, backup |

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). `ffmpeg` and
`ffprobe` are needed for `gaia-transcribe`.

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

All configuration lives in `gaia/config.py` and is documented field by field in
`.env.example`. Every variable carries the `GAIA_` prefix.

## Run the server

```bash
./run.sh      # stop any old Gaia, wait for the port, start with the voice on
./stop.sh     # stop Gaia
```

`run.sh` calls `stop.sh`, waits until the port is free, prints the URLs and
starts `gaia-server` with `GAIA_VOICE_ENABLED=true` (a missing microphone or
key only logs a warning). The port is `$GAIA_PORT`, else `GAIA_PORT=` from
`.env`, else 8000 — for example `GAIA_PORT=8010 ./run.sh`. The background
behaviours (musings, idle return) run only with `GAIA_HEARTBEAT_ENABLED=true`.

The server writes its process id to `gaia-server.pid` in `GAIA_DATA_DIR`
(default `data/`). `stop.sh` looks for it there — `$GAIA_DATA_DIR`, else
`GAIA_DATA_DIR=` from `.env`, else `data` — and sends TERM to that process, waits up to 10 s, then KILL; without a usable PID file it
looks at whatever listens on the port. Before killing anything it checks that
the process really is Gaia — it never uses `pkill -f` and leaves other
programs on the port alone. On Ctrl-C or TERM the server tells its open event
streams to end, so it stops within `GAIA_SHUTDOWN_GRACE_S` (3 s) even while
`/dashboard`, `/sphere` or `/projection` are open.

Without the script:

```bash
uv run gaia-server
```

It serves on `GAIA_HOST:GAIA_PORT` (default `0.0.0.0:8000`), applies the idle
scene on startup and shuts the devices down again on exit. A warning is logged
if `GAIA_TOOL_SECRET` is empty or `change-me`, and another one if
`GAIA_BASIC_AUTH_PASSWORD` is empty: without it the pages and the dashboard
controls are open to anyone who can reach the port.

Check it is alive:

```bash
curl -s localhost:8000/health | jq
curl -s localhost:8000/healthz     # {"ok": true}; never needs a login
```

With the default `GAIA_SPHERE_DRIVER=null` and `GAIA_PROJECTION_DRIVER=null`
nothing is sent to real hardware — the drivers only log what they would do, so
the whole system can be developed and demoed on a laptop.

## Deploy on a server (Docker, Coolify)

The `Dockerfile` builds a headless server image: CPU-only PyTorch, the local
embedding model baked in, user `gaia`, state in one volume at `/var/lib/gaia`,
no `.env` and no knowledge inside. It serves the dashboard, `/sphere`,
`/projection`, the heartbeat with written musings, the feed, `/tools/*`, the
webhook and the knowledge tools. She cannot listen or speak there (no
microphone, no loudspeaker) and does not drive WLED or OSC hardware; for a
spoken conversation run `./run.sh` on a machine that has both. Set
`GAIA_BASIC_AUTH_PASSWORD`; the image refuses to start without it.

- [`docs/DEPLOY.md`](docs/DEPLOY.md): Coolify step by step, access
  protection, bringing knowledge in, checks, update and backup.
- `deploy/coolify.env.example`: the environment to paste into Coolify.
- `deploy/smoke.sh`: `deploy/smoke.sh https://<domain> <user> <password>`
  checks the deployed instance.

## The pages

All five are plain HTML and ES modules served by the server itself: no build
step, no CDN. They read the live event stream (`/heartbeat/stream`) and need no
secret. With `GAIA_BASIC_AUTH_PASSWORD` set, all five sit behind a login;
without it they are open to anyone who can reach the port.

| URL | What it is |
| --- | --- |
| `/dashboard` | The control panel for a human operator |
| `/sphere` | Full-screen view of the sphere, black background, for a spare screen or tablet |
| `/projection` | Full-screen generative projection: scenes, subtitles, text and images |
| `/talk` | Talk to her from a browser: microphone in, her voice out, sphere and projection alongside |
| `/memory` | Feed her memory from a browser: upload transcripts and recordings, watch them being read, see what she remembers |

### `/dashboard`

Vitals, the sphere, the scene buttons, the live conversation transcript, the
event log and the thoughts stream. The controls need no secret: they call
`POST /dashboard/control/set_scene`, `/set_sphere` and `/voice`, which are
protected by the login (`GAIA_BASIC_AUTH_PASSWORD`) and refuse requests the
browser marks cross-site. Without a password they are open to anyone who can
reach the port.

- **Voice**: Start and Stop for the ears, and the barge-in switch (the block
  stays visible even when the voice is not running).
- **Sphere**: colour, second colour, effect, brightness and speed; changes are
  sent to `/dashboard/control/set_sphere` after a short pause and follow the sphere when
  Gaia changes it.
- **Latency**: the last turn's `turn_latency` numbers plus the mean of the
  last ten.
- **ignored: N**: how many segments were heard but not turned into a turn
  (`segment_dropped`), with the last reason.
- Links to `/sphere`, `/projection` and `/talk`.

### `/sphere`

Cursor hidden, double click for fullscreen, and the screen is kept awake where
the browser allows it. It follows scene, sphere, beat and session state live.

| Parameter | Effect |
| --- | --- |
| `?size=60` | sphere size; a number means `vmin`, `vw`, `vh`, `px` and `%` also work (default `min(80vmin)`) |
| `?label=1` | shows the current effect and brightness |

### `/projection`

A canvas that draws the scene Gaia is in (idle, fire, ocean, forest, cosmos,
heart), crossfading on `scene_changed`, coloured by the sphere colours, pulsing
with `beat`, modulated by `vitals` and `session_state`. It also renders her
words: a `thought` as small italic text, the spoken reply as subtitles (from
`agent_utterance_delta`), and `display` as large centred text and/or an image.
It respects `prefers-reduced-motion` and caps the device pixel ratio at 2.

| Key | Action |
| --- | --- |
| `F` (or double click) | fullscreen |
| `H` (or `?`) | show or hide the help |
| `W` | corner-pin editing: drag the four corners |
| `Tab` / arrow keys | while pinning: pick a corner / nudge it 1 px (`Shift`: 10 px) |
| `R` | while pinning: reset the corners |
| `Esc` | close help and leave corner-pin mode |

The corner positions are kept in the browser's `localStorage`, so they survive
reloads. This is a four-corner perspective pin applied with a CSS transform;
there is no mesh warp or edge blending.

| Parameter | Effect |
| --- | --- |
| `?captions=0` | no subtitles |
| `?user=1` | also show what the visitor says |
| `?debug=1` | test hooks: keys `1`-`6` switch scenes |

### `/talk`

A visitor opens the page, taps **Talk** and allows the microphone. From then on
she listens, thinks and speaks: the page shows which of the three she is in,
plays her ElevenLabs voice, and lets the visitor interrupt her by speaking over
her (barge-in). Subtitles come from the event feed, and `/sphere` and
`/projection` are embedded alongside as iframes.

Requirements: `GAIA_WEB_VOICE_ENABLED=true`, an ElevenLabs key with
`GAIA_ELEVENLABS_VOICE_ID` set to a voice that exists in the account, and an
OpenRouter key.

- Only one browser conversation runs at a time. The page waits while the
  dome's own voice loop is running.
- On iOS sound only starts after the tap, and the silent switch is respected:
  if she seems mute, check the switch.
- The conversation is written to `knowledge/conversations/<date>_<hhmm>-web.md`.

### `/memory`

The page for whoever fills Gaia's memory, with no terminal needed. Pick the
files, fill in what the upload is about (event, date, location, speakers,
language, session label) and send it. The form is written to
`knowledge/inbox/<event-slug>/<batch>/_meta.yaml` next to the files. Accepted
are `.txt .md .docx .srt .vtt .json`; recordings (`.mp3 .m4a .wav .mp4` and
the like) only when `GAIA_ELEVENLABS_API_KEY` is set.

Each upload then becomes one background job in the server: `gaia-transcribe`
(only if there are recordings), `gaia-prep --distill`, `gaia-ingest ingest
--overview`, one after the other. The page shows its state: queued, running,
done, failed or aborted. Summaries are written only with
`GAIA_OPENROUTER_API_KEY` set. The running Gaia uses the new index at once:
the keyword index is rebuilt inside the process, no restart.

Access is by a simple login of its own: user `lucian` (`GAIA_MEMORY_USER`)
and `GAIA_MEMORY_PASSWORD`; the browser asks once. That login sets the cookie
`gaia_memory` (HttpOnly, 30 days) and opens only `/memory`, `/memory/*` and
`/static/memory/*`; everything else still asks for the main login. Changing the
password signs everyone out of the page.

The alternative is a link token. Set `GAIA_UPLOAD_TOKEN` and hand out
`https://<host>/memory?key=<token>`: the link sets the same cookie and opens
the same paths. The token appears in the server and proxy logs and the browser
history of the first request, which is why the login is the standard way; to
revoke it, change the token, which invalidates every link. Without a memory
password and without a token the page sits behind the normal login, which
always opens it too.

| setting | default | effect |
| --- | --- | --- |
| `GAIA_MEMORY_USER` | `lucian` | user of the `/memory` login |
| `GAIA_MEMORY_PASSWORD` | empty | password of the `/memory` login; empty = off |
| `GAIA_UPLOAD_TOKEN` | empty | token for the `/memory?key=` link |
| `GAIA_UPLOAD_MAX_FILE_MB` | `512` | largest single file |
| `GAIA_UPLOAD_MAX_FILES` | `20` | files per upload |

A reverse proxy in front may have a body limit of its own (Coolify/Traefik
has none by default). A restart during a job marks it `aborted`; press
**Retry** on the page. Jobs are kept in `data/memory_jobs.json`.

#### Descript

Lucian edits in Descript, so she reads his drive herself. Every
`GAIA_DESCRIPT_POLL_MINUTES` (5) the server looks into the folders in
`GAIA_DESCRIPT_FOLDERS`, subfolders included (polling: the Descript API has no
webhooks). The folders are chosen on `/memory` under **Folders** (a checkbox
per folder; a chosen folder includes its subfolders, "(drive root)" is the
whole drive), and a saved selection replaces `GAIA_DESCRIPT_FOLDERS`. Every composition of a new or changed project is exported as
markdown with speaker labels and timestamps, put into
`knowledge/inbox/descript/<event-slug>/<batch>/` and processed like an upload:
one job per event and round (`gaia-prep --distill`, `gaia-ingest`, overview).

- **Title.** The project name, or "project — composition" when a project has
  several compositions.
- **Event.** From `GAIA_DESCRIPT_EVENT_MAP` (longest path prefix wins), else the
  first subfolder below the watched folder, else the project name. The date is
  the project's creation date.
- **Front matter.** `source: descript`, `original:
  descript:<project>:<composition>`, `speakers` from the labels,
  `descript_project`, `descript_folder`.
- **Dedupe.** The manifest `data/descript_sync.json` remembers project and
  `updated_at`. The same text (sha256) changes nothing; changed text replaces
  the session. Transcripts under `GAIA_DESCRIPT_MIN_WORDS` words are skipped.
  A duplicate of an existing session (an exact excerpt, or word-shingle
  overlap of at least `GAIA_DESCRIPT_DUPLICATE_THRESHOLD`) is skipped and
  shown on the page as "duplicate"; **Import anyway** takes it after all. The
  longest composition goes first, so the full event stays and the clip is the
  duplicate. Known limit: a clip synced before its full event stays a session
  of its own.
- **Errors** (invalid token, rate limit) show on the page. **Sync now** does a
  full listing.
- **Rate limits.** Descript documents 1000 requests per hour per user and
  enforces it as a sliding window (about 16 calls inside one minute already
  hit it); a short burst window on top was observed too. Besides the 1000/h,
  Descript enforces a short window of about 11 requests a minute (observed on
  2026-10-12), so `GAIA_DESCRIPT_MIN_CALL_INTERVAL_S` defaults to 6 s. The sync
  keeps that pause between two calls. On a 429 it
  waits exactly the `Retry-After` Descript names (doubled only without the
  header or when limited again within 2 minutes) and then goes on by itself,
  from where the round broke off: compositions already looked at for the
  project's current version are not exported again. The page shows the
  countdown, the calls of the last hour and, when Descript sends them, the
  requests used and left in Descript's current window.
- **Live status.** While a round runs the page shows what she is doing (listing the drive, reading a composition, handing files to the pipeline) with the round's counters and polls every 3 s; below it the last round's summary with links to its jobs, and a countdown to the next automatic look.
- **Folders.** /memory shows the drive's folder tree with, per folder, how many projects it holds, how many she has looked at and how their compositions ended (in her memory, on their way, skipped, duplicates, failed, to go). Choose folders, **Save selection**; the next round lists the whole drive. **Refresh folders** re-reads the tree without exporting anything. With `GAIA_DESCRIPT_REQUIRE_SELECTION` (default on) nothing is exported until a selection is saved — the page says "waiting for a folder selection"; the tree still fills, so you can choose before the first run. The selection lives in `data/descript_sync.json`.

| setting | default | effect |
| --- | --- | --- |
| `GAIA_DESCRIPT_API_KEY` | empty | Descript API token; empty = off |
| `GAIA_DESCRIPT_API_BASE` | `https://descriptapi.com/v1` | API base URL |
| `GAIA_DESCRIPT_FOLDERS` | `07 Full events;08 Interviews;09 Highlights` | drive folders to watch, `;`-separated, subfolders included; a selection saved on /memory replaces it |
| `GAIA_DESCRIPT_REQUIRE_SELECTION` | `true` | export nothing until folders are chosen on /memory; `false` = the folders setting applies at once |
| `GAIA_DESCRIPT_EVENT_MAP` | `08 Interviews=Interviews;09 Highlights=Highlights` | `folder path=Event name;...`, longest prefix wins |
| `GAIA_DESCRIPT_POLL_MINUTES` | `5` | minutes between two looks at the drive; 0 = only on "Sync now" |
| `GAIA_DESCRIPT_MIN_WORDS` | `20` | shorter transcripts are skipped |
| `GAIA_DESCRIPT_MAX_PER_SYNC` | `10` | compositions handed to the pipeline per round |
| `GAIA_DESCRIPT_MIN_CALL_INTERVAL_S` | `6` | pause between two Descript API calls, in seconds; Descript's short window allowed about 11 requests a minute in practice, 6 s keeps her under it; the documented 1000/h is far away at that pace |
| `GAIA_DESCRIPT_DUPLICATE_THRESHOLD` | `0.8` | overlap at or above which a transcript counts as a duplicate |
| `GAIA_DESCRIPT_TIMEOUT_S` | `90` | timeout of a Descript API call, in seconds |

The token comes from Descript, Settings, API Tokens, and is bound to the drive;
paste the whole `dx_bearer_...:dx_secret_...` string. Choose the folders on
/memory first; until then she only reads the folder list. On the first run the
drive holds about 300 projects, and each round takes only
`GAIA_DESCRIPT_MAX_PER_SYNC` (10) compositions, so she catches up over several
rounds. With an OpenRouter key every new session costs distill calls. In
steady state it is one small GET per poll; exports happen only on changes.

## Voice

Gaia listens and answers out loud in the same process that runs everything
else, so a spoken conversation moves the sphere and lands on the event stream
(`user_utterance`, `agent_utterance`, `session_state`) — see `docs/FEED.md`.

```bash
GAIA_VOICE_ENABLED=true     # or use ./run.sh, which sets it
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

(`$H` is set in [The tool endpoints](#the-tool-endpoints).)

### Being interrupted

Talking over her cuts her off mid-sentence. In a room the speakers stand next
to the microphone, so she hears herself: `GAIA_BARGE_IN_GRACE_S` ignores the
opening seconds of a reply and `GAIA_BARGE_IN_MIN_SPEECH_S` waits for an
unbroken run of voice before believing anybody is really there. If she still
interrupts herself, take interruption away — from `.env` with
`GAIA_BARGE_IN_ENABLED=false`, from the dashboard, or while she runs:

```bash
curl -s -X POST localhost:8000/tools/voice -H "$H" \
  -H "Content-Type: application/json" \
  -d '{"action": "set_barge_in", "enabled": false}' | jq
```

### Talking to her from a browser

The `/talk` page uses the same engine as the dome (VAD, Scribe, the brain,
ElevenLabs, `turn_latency`); only the microphone and the loudspeaker are the
visitor's browser. The dome's own settings (`GAIA_TTS`, `GAIA_BARGE_IN_*`,
`GAIA_VOICE_ENABLED`) stay untouched.

| Setting | Default | Meaning |
| --- | --- | --- |
| `GAIA_WEB_VOICE_ENABLED` | `false` | Switches the browser voice on |
| `GAIA_WEB_VOICE_TTS` | `auto` | `auto` = `elevenlabs` when the key and voice id are set, else `none`. `say` is not possible: the browser only plays PCM |
| `GAIA_WEB_VOICE_MAX_SESSIONS` | `1` | Browser conversations at the same time |
| `GAIA_WEB_BARGE_IN_ENABLED` | `true` | Whether speaking over her cuts her off |
| `GAIA_WEB_BARGE_IN_GRACE_S` | `0.6` | Opening seconds of a reply without interruption |
| `GAIA_WEB_BARGE_IN_MIN_SPEECH_S` | `0.5` | Unbroken voice needed to count as interruption |
| `GAIA_WEB_VAD_NOISE_GATE_DB` | `9` | Voice must be this many dB above the room's noise floor; background chatter (a café) otherwise keeps an utterance open until `GAIA_MAX_UTTERANCE_S`. `0` = off |
| `GAIA_WEB_PLAYBACK_TAIL_S` | `0.3` | Quiet window after her reply before the mic is trusted again |

Protocol: the WebSocket `/talk/ws` carries binary PCM16, 16 kHz mono, in both
directions, plus JSON control messages (`hello`, `state`, `audio_start`,
`audio_end`, `audio_stop`, `busy`, `bye`). Subtitles arrive over
`/heartbeat/stream`. `GET /talk/status` reports whether it is on.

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

The brain needs `GAIA_OPENROUTER_API_KEY` (model: `GAIA_LLM_MODEL`).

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
3. The LLM streams its answer; each finished sentence is handed on at once. The first chunk is cut at `GAIA_VOICE_FIRST_CHUNK_CHARS` (60) characters at most, and a bridge line is spoken the moment a tool call begins, so the first words do not wait for a tool.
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
| `GAIA_RECALL_TRANSLATION_BUDGET_S` | how long auto-recall may wait for a translation (0 = never) |
| `GAIA_REMEMBER_TRANSLATION_BUDGET_S` | how long the `remember` tool may wait for one (0.5 s) |
| `GAIA_VOICE_FIRST_CHUNK_CHARS` | longest first spoken chunk (60) |
| `GAIA_VOICE_BRIDGE` / `GAIA_VOICE_MAX_TOOL_ROUNDS` | the bridge line and the tool-round limit of a spoken turn |
| `GAIA_MIN_SILENCE_S` | end-of-turn silence (0.8 s); shorter cuts off people who pause to think and changes how music blips merge into segments, so retune the music filters if you lower it |

### Voice reflections

Left alone, Gaia can say one of her idle reflections out loud. It is off by
default, because unasked sound on the speakers and the TTS cost should be a
deliberate choice:

```bash
GAIA_HEARTBEAT_ENABLED=true
GAIA_REFLECTION_VOICE=true
```

A reflection starts from a passage of a distilled session (its summary,
themes or key statements); an LLM turns it into a short musing in her own voice
(`GAIA_REFLECTION_LLM`, needs the OpenRouter key). Only these musings are
spoken, never raw excerpts, and only whole sentences up to 320 characters. At
most one is spoken every `GAIA_REFLECTION_VOICE_MIN_INTERVAL_MINUTES` (10), and
only after `GAIA_REFLECTION_VOICE_QUIET_AFTER_S` (120) seconds without any
interaction. It never starts while a visitor is being heard or answered, and
she does not wake herself with it: the microphone treats a reflection like her
own speech. The feed shows `reflection_voice` events and `spoken: true` on the
`thought`. Visitor conversations are never drawn on.

### Hearing

A visitor's turn ends after `GAIA_MIN_SILENCE_S` of quiet (0.8 s) or
`GAIA_MAX_UTTERANCE_S` (30 s), whichever comes first, and anything holding less
than `GAIA_MIN_SPEECH_S` (0.5 s) of voice is ignored as noise. Speaking while
Gaia is talking cuts her off. After `GAIA_VOICE_SESSION_TIMEOUT_S` (90 s)
without a word the conversation is closed and written into
`knowledge/conversations/`, where it is indexed into the separate conversation
collection (see [Visitor conversations](#visitor-conversations)).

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
  unsure of, never reach her.

Every segment that is heard but does not become a turn is logged at INFO with
the reason (`dropped: confidence 0.21`) and published as a `segment_dropped`
event (`reason`: `empty`, `too_short`, `low_confidence`, `busy` or
`reopen_delay`, plus the duration; never the text). The dashboard counts them
under "ignored", so a live room can be tuned by watching either.

## The knowledge pipeline

Gaia's memory is a folder of markdown transcripts, `knowledge/`, indexed into a
local Chroma database. Getting hours of recordings from a disk into that folder
is a pipeline of small commands, each safe to run again:

```
audio / video ──> gaia-transcribe ──┐
                                    ├──> knowledge/sessions/<event>/<title>.md
text, docx, srt ──> gaia-prep ──────┘            |
(vtt, json)                                      v
                          gaia-ingest ingest [--overview]   (index it)
                                                 |
                                   gaia-overview build      (the whole in brief)
                                                 |
                                   gaia-eval run            (is search any good?)
```

Recordings enter through `gaia-transcribe`, text transcripts through
`gaia-prep`; both write the same session files. Nothing runs automatically.
Except from `/memory`: an upload there runs the steps as one background job in
the server (see [`/memory`](#memory)), and from Descript (see
[Descript](#descript)).

### `gaia-transcribe` — audio and video to sessions

```bash
uv run gaia-transcribe ~/recordings/up-games --recursive --dry-run   # durations and cost, no upload
uv run gaia-transcribe ~/recordings/up-games --recursive --date 2025-07-10 --location Cork
```

Each recording is converted with `ffmpeg` to Opus mono at 24 kbit/s and cut into
pieces of `GAIA_TRANSCRIBE_PIECE_MINUTES` (240). Each piece goes to ElevenLabs
Scribe (`scribe_v2`, with speaker diarisation and word timestamps) or, without
an ElevenLabs key, to a local faster-whisper model (`uv sync --extra stt`; no
speaker labels). `GAIA_TRANSCRIBE_ENGINE` (`auto`, `scribe`, `whisper`) or
`--engine` chooses.

- **Cost and limits.** Scribe costs about $0.22 per hour of audio, so roughly
  $66 for 300 hours. Scribe accepts files up to 3 GB and 10 hours; the 24 kbit
  Opus pieces stay far below both. `--dry-run` prints the duration and the
  estimate per file and uploads nothing.
- **Resumable.** The answer for every finished piece is cached under
  `data/transcribe/`, and a written session is recorded in
  `data/transcribe/manifest.json`; an interrupted run picks up where it
  stopped and never pays for a piece twice.
- **Speakers.** Scribe labels speakers `Speaker 1`, `Speaker 2`, ... Those ids
  are only consistent within a piece, so from piece 2 on the transcript has a
  `## Part n (hh:mm:ss)` heading. `--speakers "Anna,Ben"` maps the names onto
  Speaker 1..n, but only for recordings that fit in a single piece; for longer
  ones a warning is logged and the generic labels stay. `--num-speakers N`
  (at most 32) gives Scribe a hint.
- **Options.** `--event`, `--date`, `--location`, `--language` (default:
  detect), `--session`, `--title` (default: from the filename), `--keyterms
  FILE` (one term per line, for Scribe), `--distill` (adds a summary through
  OpenRouter), `--recursive` (without it, only the top level of a folder).
  A date in the filename (`YYYY-MM-DD`) is picked up; a folder's `_meta.yaml`
  supplies defaults (see below).
- **Exit code.** 1 if any file failed or no media file was found, 2 if the
  run is refused with an `error: ...` message (for example an unknown
  engine in `GAIA_TRANSCRIBE_ENGINE`), otherwise 0.

### `gaia-prep` — text transcripts to sessions

```bash
uv run gaia-prep ~/transcripts/up-games              # a whole tree, any supported format
uv run gaia-prep notes.docx --event "UP Games Cork" --date 2025-07-10
uv run gaia-prep                                     # top-level .docx in knowledge/ + knowledge/inbox/
```

Reads `.txt`, `.md`, `.docx`, `.srt`, `.vtt` and `.json` (Scribe output,
segment lists and plain turn lists), recursively, skipping dot-files, `~$`
lock files and `_meta.yaml`. Each file becomes
`knowledge/sessions/<event>/<title>.md`; speaker and time information is kept
as `[hh:mm:ss] **Name:** Text` lines, otherwise only paragraphs are restored
and no word is removed. Metadata comes from, in order of priority: the command
line, the file's own front matter, `_meta.yaml` files, and guesses from the
filename and text.

- Idempotent: the sha256 of each original is recorded in
  `data/prep_manifest.json`, so a file is imported once.
- Content duplicates: the same talk in two formats (an `.srt` and the cleaned
  `.txt`) is imported once. A file whose text is already contained in a session
  of the same target folder — on disk or imported earlier in the run — is
  reported as `skipped-duplicate` with the session it duplicates; nothing is
  written, and nothing is ever deleted or overwritten. A new, longer transcript
  that contains an existing one is imported (with a warning).
- The originals are moved to `knowledge/raw/<their relative path>` unless you
  pass `--keep`. A file that fails is reported and does not stop the run.
- `--event --date --location --language --speakers "A,B" --session` apply to
  every file of the run.
- `--distill` adds `## Summary`, `## Themes`, `## Key statements`,
  `## People` and `## Places` through OpenRouter (`GAIA_DISTILL_MODEL`, else
  `GAIA_LLM_MODEL`). Long transcripts are summarised section by section and
  combined (`GAIA_DISTILL_SECTION_WORDS`, `GAIA_DISTILL_CONCURRENCY`); a key
  statement is kept only if it appears verbatim in the transcript.
  `--distill-missing` does this for every session file that has no
  `## Summary` yet — including the output of `gaia-transcribe`.
  `--redistill [PREFIX]` replaces the distillation of existing sessions (only
  those whose path below `knowledge/` starts with `PREFIX`, for example
  `sessions/up-games/`; without a prefix, all of them). Front matter and
  transcript stay byte for byte; a file without a `## Transcript` line, or one
  the LLM returns nothing for, is reported as `failed` and left alone. It
  respects `--dry-run`, and like `--distill-missing` it replaces the normal
  import.
- The notes of long transcripts are cached in `data/distill/`, so a run that
  was interrupted, or a second distillation of the same text, does not pay for
  them again.
- `--dry-run` reports without writing. `--knowledge-dir` overrides
  `GAIA_KNOWLEDGE_DIR`.

### `gaia-ingest` — index the sessions

```bash
uv run gaia-ingest ingest                  # chunk, embed and upsert new and changed files
uv run gaia-ingest ingest --overview       # ...then rebuild CURRENT.md and INDEX.md
uv run gaia-ingest ingest --only sessions/up-games --limit 20
uv run gaia-ingest ingest --reset          # wipe the collection and start over
uv run gaia-ingest status [--sources]      # what is indexed
```

Unchanged files are skipped by content hash, the manifest is saved after every
file, and progress (`[i/n] source (chunks)`) goes to stderr, so a run that is
stopped halfway simply continues next time. `--only PREFIX` restricts the run
to sources whose path below `knowledge/` starts with the prefix; `--limit N`
indexes at most N new or changed files.

Only `.md` and `.txt` files are indexed. `raw/`, `inbox/`, `eval/`, dot-files,
`README.md`, `CURRENT.md` and `INDEX.md` are skipped. Every file's hash is
salted with the index format (`INDEX_VERSION`), the chunk settings, the embedder
(its name and `max_seq_length`) and the folder defaults from `_meta.yaml`, so
changing any of them re-indexes the affected files on the next run — no
`--reset` needed. `status` prints JSON with chunk counts, `by_kind`, `by_event`
and the current `index_salt`; `--sources` also lists every indexed source.

- **Folder defaults.** The `_meta.yaml` values (event, location, ...) are part of
  the chunk metadata, so search filters see them even when a file's own front
  matter does not; editing a `_meta.yaml` re-indexes the files below it.
  Sessions in `sessions/misc/` have no event.
- **Stubs.** A file that yields no chunks (a heading and nothing else) is noted
  in the manifest and skipped until it changes; it is counted as `skipped` and
  does not touch the index.
- **One ingest at a time.** `ingest.lock` (next to the manifest, `data/` by default) is held
  for the whole run. The CLI waits up to 30 s for a running ingest and then
  stops with a message (exit 1); the ingest the server runs after a
  conversation is skipped and caught up by the next run. A lock file left over
  from a crashed run blocks nothing.
- **Changing the embedder.** Vectors of a different dimension do not mix: if the
  embedder no longer fits the index, `gaia-ingest` stops before touching
  anything and names both dimensions. Run `gaia-ingest ingest --reset` (it
  recreates the collection for the new dimension) and restart the server, which
  keeps the old index open until then.

With `GAIA_EMBEDDER=hash` (the default) this works entirely offline but only
matches words; for search worth the name use `GAIA_EMBEDDER=local` (the
multilingual MiniLM model, `uv sync --extra local`, offline once cached) or
`openai` (with `GAIA_OPENAI_API_KEY`). Chunking is `GAIA_CHUNK_MAX_WORDS` (250)
with `GAIA_CHUNK_OVERLAP_WORDS` (40); changing either re-indexes the files on
the next `gaia-ingest ingest`. `GAIA_LOCAL_MAX_SEQ_LENGTH` (0 = the model's own
window, 128 tokens for the default MiniLM model) sets the embedding window of
the local embedder and likewise re-indexes; `gaia-eval sweep` measures such
variants without touching the index.

Measured 6 Oct 2026, with `gaia-eval sweep` on the real index: 70 gold
questions, 35 literal quotes and 35 visitor questions paraphrased by an LLM,
a hit counting only in transcript text, k=5, hybrid search. Paraphrased
questions were found in the top 5 in 63-74 % of cases, depending on the
variant (hit rate, MRR in brackets): 400:60 with the standard window 0.686
(0.550), 250:40 0.743 (0.617), 200:30 0.714 (0.619), 120:20 0.743 (0.549),
400:60 with window 512 0.686 (0.561), 250:40 with window 384 0.629 (0.470).
With 35 questions the differences are within noise (one or two questions), and
a larger embedding window did not help. 250/40 became the default because it
was ahead of or level with the others in both runs and fits the model's
128-token window better. The bigger lever for paraphrased questions is
probably a better embedding model or a reranker, to be checked with
`gaia-eval sweep` and a larger question set. Hybrid search found literal
quotes in 97-100 % of cases in every variant.

### `gaia-overview` — the whole in brief

```bash
uv run gaia-overview build [--no-llm] [--distill-missing]
uv run gaia-overview show
```

Writes `knowledge/INDEX.md` (events, people, places and themes with counts;
the places table only when there are any) and `knowledge/CURRENT.md` (at most
`GAIA_OVERVIEW_MAX_WORDS`, 350, in her own voice). Per-session digests come
from the `## Summary`, `## Themes`, `## People` and `## Places` sections (older
files with `## People and places` still count as people) and are cached in
`data/overview/`, so only changed sessions are read again, and a changed
`_meta.yaml` counts as a change. The overview never distils sessions itself: a
session without `## Summary` is represented by its first words, and the build
logs how many (`without_summary`) and points to `gaia-prep --distill-missing`.
`--distill-missing` does that first, in the same run (it needs the OpenRouter
key). With a key `CURRENT.md` is written by the LLM, one paragraph per event
and then the whole, each paragraph cached as soon as it is paid for; with many
sessions the older loose ones are summed up in one plain line instead of more
LLM calls. Without a key, or with `--no-llm`, a deterministic text is rendered. Visitor conversations never enter
it. The brain appends `CURRENT.md` to its system prompt. Both files are
gitignored.

### `gaia-eval` — is search any good?

```bash
uv run gaia-eval init                   # goldfile from the sessions' key statements
uv run gaia-eval init --paraphrase      # ...plus a visitor question in other words per quote
uv run gaia-eval sweep                  # compare chunking and window variants
uv run gaia-eval run --mode both        # hybrid and vector side by side
uv run gaia-eval run --min-hit 0.8      # exit 1 below this hit rate (for scripts)
```

`init` writes `knowledge/eval/gold.yaml` with known-item questions (the quotes
under `## Key statements`; `--per-session`, `--out`, `--force`; it never
overwrites without `--force`). Edit it freely: each entry is a question `q`,
an optional `k` and an `expect` block (`source_contains`, `title_contains`,
`text_contains`); a hit is correct when it satisfies every list that is given.
`run` prints a table per mode with the hit rate and the mean reciprocal rank
(`--mode hybrid|vector|both`, default `hybrid`; `--gold`, `--k`). It works
against the local index and never uses the network. Exit code 2 if the goldfile
is missing or unreadable.

`init --paraphrase` adds, per quote, a second entry (`kind: paraphrase`) whose
question an LLM wrote in its own words, avoiding the quote's distinctive
phrases; the quote stays as `kind: quote`. It needs `GAIA_OPENROUTER_API_KEY`
(model `GAIA_DISTILL_MODEL`, else `GAIA_LLM_MODEL`) and writes nothing without
it. Entries without `kind` count as quotes. When a goldfile mixes kinds, `run`
adds one line per kind under the totals.

`sweep` indexes the knowledge once per variant in a temporary directory —
`data/` is never written — and scores hybrid and vector search on each:

```bash
uv run gaia-eval sweep                                   # the default variants
uv run gaia-eval sweep --variant 250:40:0 --variant 250:40:384 --k 5
uv run gaia-eval sweep --json > sweep.json
```

A variant is `WORDS:OVERLAP:SEQ` (chunk words, overlap words, embedding window
in tokens; `0` = the model's own). The defaults are `400:60:0`, `400:60:256`,
`400:60:512`, `250:40:0`, `250:40:256`, `250:40:384`, `180:30:0`, `180:30:256`
and `120:20:0`. The table has one line per group (`all`, plus each `kind` when
there is more than one) and variant, with the columns `group variant chunks
hybrid_hit hybrid_mrr vector_hit vector_mrr`; the vector columns show the
effect of the window. By default only transcript chunks count; `--include-distilled`
adds summaries and key statements, `--gold` and `--k` as for `run`. The
embedding window only has an effect with `GAIA_EMBEDDER=local`.

### Metadata

Session files carry YAML front matter. Every field is optional except the title
(which falls back to the first heading, then the file name):

| Key | Meaning |
| --- | --- |
| `title`, `date` (`YYYY-MM-DD`), `event`, `location` | what, when, which gathering, where |
| `speakers` | list of names |
| `session`, `language`, `tags` | session label, language code, themes |
| `kind` | `session`, `conversation` or `document`; guessed from the path when absent |
| `source` | how the file came to be (`transcribe:scribe`, `docx-import`, `gaia-voice`, ...); stored in the chunk as `origin` |
| `original`, `duration_s` | the original file name, the recording length |

A folder can carry defaults in a `_meta.yaml` (any of the keys above); files
below it inherit them, deeper `_meta.yaml` files win over higher ones, and the
first folder below the root is the default `event`. Details and the transcript
line format are in `knowledge/README.md`.

### Search

Gaia's memory search (`gaia/rag/search.py`) combines a vector search with a
keyword search (BM25, built in memory in the background and never waited for),
merges the two rankings by reciprocal-rank fusion and favours recent sessions
slightly. Matches can be narrowed by event, speaker, kind and date. Until the
keyword index is ready, search is vector-only. A running server notices an
ingest run by another process within about 30 s and rebuilds the keyword index
in the background; the one blind spot is an outside change that leaves the
chunk count the same, which is noticed only after a restart. An ingest started
from `/memory` runs inside the server process and rebuilds the keyword index
at once.

| setting | default | effect |
| --- | --- | --- |
| `GAIA_SEARCH_HYBRID` | `true` | vector + BM25; `false` = vector only |
| `GAIA_SEARCH_MIN_SIMILARITY` | `0.15` | weakest cosine similarity that counts; ignored by the hash embedder |
| `GAIA_SEARCH_RECENCY_WEIGHT` / `_HALFLIFE_DAYS` | `0.1` / `365` | bonus for recent sessions (0 = off) |
| `GAIA_RECALL_K` / `GAIA_RECALL_MAX_CHARS` | `4` / `2000` | what auto-recall brings into a turn |
| `GAIA_QUERY_TRANSLATION` / `GAIA_KNOWLEDGE_LANGUAGE` | `true` / `en` | translate a query into the language of the transcripts and search twice (needs the OpenRouter key) |
| `GAIA_CONVERSATIONS_SEARCHABLE` | `false` | also return visitor conversations from search |

### Visitor conversations

What visitors say to her is stored as markdown in `knowledge/conversations/`
and indexed into a separate Chroma collection (`gaia_conversations`, same
directory), not into her memory of the gatherings. Recall, the `remember` tool,
reflections, `CURRENT.md` and `gaia-eval init` never read them. Set
`GAIA_CONVERSATIONS_SEARCHABLE=true` only if you want search to include them.
After a conversation ends, the new file is indexed straight away
(`GAIA_INGEST_ON_WEBHOOK`, despite its name, covers the ElevenLabs webhook only
— the voice loop always indexes its own conversations).

## The tool endpoints

Every `/tools/*` endpoint is `POST` with a JSON body and requires the shared
secret in the `X-Gaia-Tool-Secret` header. Without it you get `401`. They keep
asking for the secret when `GAIA_BASIC_AUTH_PASSWORD` is set: `/tools/*` is
exempt from the login, so machines can call it. The dashboard does not use
these endpoints.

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

# Put a line on the projection for 8 seconds (clear=true removes it again)
curl -s -X POST localhost:8000/tools/display -H "$H" \
  -H "Content-Type: application/json" \
  -d '{"text": "Welcome home", "seconds": 8}' | jq

# How are you?
curl -s -X POST localhost:8000/tools/self_state -H "$H" | jq

# Are your ears open?
curl -s -X POST localhost:8000/tools/voice -H "$H" \
  -H "Content-Type: application/json" -d '{"action": "status"}' | jq
```

`display` takes `text` (at most 280 characters), `image_url` (`/static/...` or
an allowed host), `seconds` (0 to 120, shown for 3 to 120) and `clear`.

Read-only endpoints need no tool secret (with `GAIA_BASIC_AUTH_PASSWORD` set they
need the login; add `-u user:password` to `curl`):

```bash
curl -s localhost:8000/health | jq
curl -s localhost:8000/heartbeat | jq
curl -s "localhost:8000/events?n=20" | jq
curl -N localhost:8000/heartbeat/stream       # server-sent events, live
```

Interactive API docs are at `http://localhost:8000/docs`. The event stream is
documented in `docs/FEED.md`.

## Legacy: the ElevenLabs agent

Before Gaia had her own engine, the conversation ran in an ElevenLabs
conversational agent that called this server over HTTP webhook tools. That
route is optional now and still works; it is not needed for anything above.

`agent/tools.json` holds the six webhook tool definitions that agent needs
(`set_scene`, `list_scenes`, `set_sphere`, `knowledge_search`, `self_state`,
`current_state`; there is no `display` there). The URLs contain
`{{GAIA_PUBLIC_URL}}` and `{{GAIA_TOOL_SECRET}}`, which are substituted from the
settings when the tools are pushed:

```bash
uv run gaia-agent pull        # refresh agent/elevenlabs_agent.json
uv run gaia-agent sync-tools  # create/update the webhook tools and attach them
uv run gaia-agent push        # push prompt, llm, temperature, first message
```

`GAIA_PUBLIC_URL` must be an address ElevenLabs can actually reach, so during
development put a tunnel in front of the server (`cloudflared tunnel --url
http://localhost:8000` or `ngrok http 8000`) and set `GAIA_PUBLIC_URL` to the
public https URL it prints.

### Post-call webhook

ElevenLabs can post each finished conversation to
`POST /webhooks/elevenlabs/post-call`; it is stored in `knowledge/conversations/`
and indexed like any other conversation. The endpoint exists only with
`GAIA_ELEVENLABS_WEBHOOK_SECRET` set (requests must carry a valid
`ElevenLabs-Signature`). Without the secret it answers `404`, unless
`GAIA_WEBHOOK_ALLOW_UNSIGNED=true` explicitly switches on unverified requests
(development only).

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

The WLED and MQTT drivers have not yet been run against real hardware.

### Projection — OSC

```bash
GAIA_PROJECTION_DRIVER=osc
GAIA_OSC_HOST=127.0.0.1         # machine running Resolume / TouchDesigner
GAIA_OSC_PORT=9000
```

Sends `/gaia/scene <name>` on every scene change and `/gaia/param/<key> <value>`
for each projection parameter. `/projection` needs none of this: it draws the
scenes itself from the event feed.

## Development

```bash
uv run pytest              # the whole suite; no network or API keys needed
uv run ruff check gaia tests
uv run ruff format gaia tests
```

Tests run against the null drivers, the hash embedder and a temporary Chroma
directory, so nothing touches real hardware or the persisted knowledge base.

## Roadmap

Three tracks. "Built" is what runs today; "next" and "later" are intentions,
not promises.

### Gaia herself (mind, voice)

- **Built:** her own engine (OpenRouter brain, Scribe, ElevenLabs TTS) in the
  server process; auto-recall in her own voice, `remember`, bridge lines so she
  is never silent; streaming speech with latency numbers; barge-in and music
  filters; idle musings, optionally spoken.
- **Next:** turn-taking (predictive end of turn, or realtime transcription);
  faster first words (a faster voice model); her own voice restored.
- **Later:** the conversation engine decision — keep her own loop, or move to
  ElevenLabs Agents via the SDK.

### Collective memory (UP Games archive)

- **Built:** `gaia-transcribe`, `gaia-prep`, `gaia-ingest`, `gaia-overview` and
  `gaia-eval`; one metadata schema; hybrid search with filters; visitor
  conversations kept apart.
- **Next:** ingest the UP Games archive; an index of people and themes;
  backups of the transcripts.
- **Later:** cross-game synthesis; upload from the dashboard; visitor memory by
  consent.

### Body and visuals (sphere, projection mapping)

- **Built:** `/sphere`, `/projection` with generative scenes, subtitles,
  `display` and four-corner pinning; the dashboard as a control panel.
- **Next:** a feed to an external mapping system (tunnel or push); mesh warp and
  edge blend; sphere hardware bring-up (the WLED and MQTT drivers are untested).
- **Later:** a soundscape per scene; a scene editor; presence sensing.

Deployment (autostart and backups) and an offline mode are also on the list,
without a date.
