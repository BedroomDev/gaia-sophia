# Deploying Gaia Sophia on Coolify

This is the way to run Gaia on a server, for example on a Coolify instance:
one Docker image, built from the `Dockerfile` in this repository, one
persistent volume, one password. The hosted pages (dashboard, `/sphere`,
`/projection`) work from any browser. The installation itself — microphone,
loudspeaker, the LED sphere in the tent — does not run on the server; see the
first section.

Everything below uses the Dockerfile build pack. There is no
`docker-compose.yml`: volumes, environment and domain live in the Coolify UI,
and the health check comes from the Dockerfile.

## 1. What runs on a server and what does not

| Works on the server | Does not work on the server |
| --- | --- |
| `/dashboard` with the scene and sphere controls | Listening and speaking through the server's own hardware (there is none). Talking to her **in the browser** works: see section 11 |
| `/sphere` and `/projection` as live views | Spoken reflections (`GAIA_REFLECTION_VOICE=false`, `GAIA_TTS=none` are fixed in the image) |
| Heartbeat and written musings (thoughts on the feed) | WLED / MQTT / OSC hardware. The sphere and projection drivers are `null`: a server cannot reach a tent network, so the hosted pages are views, not outputs |
| The live feed (`/heartbeat/stream`, `/events`, see `docs/FEED.md`) | |
| `/tools/*` with the tool secret | |
| The ElevenLabs post-call webhook (only with `GAIA_ELEVENLABS_WEBHOOK_SECRET` set) | |
| The knowledge tools: `gaia-ingest`, `gaia-prep`, `gaia-overview`, `gaia-eval`, `gaia-transcribe` (with ElevenLabs Scribe only; there is no local Whisper in the image) | |

The Voice Start/Stop buttons are visible but cannot start anything on the server: a click shows `Voice: <reason>` under the scenes; nothing breaks.

`gaia-talk --text` in the container terminal answers and writes the
conversation to `knowledge/conversations`, but it runs in its own process: the
hosted pages do not move with it.

Not built yet: a text box in the dashboard.

## 2. What is in the image

- Python 3.12 (`python:3.12-slim-bookworm`), user `gaia` (uid/gid 1000), no
  root entrypoint.
- CPU-only PyTorch. The lock file resolves PyTorch on Linux together with
  about 17 `nvidia-*` / `cuda-*` packages and `triton`, which are of no use
  without a GPU. The build installs everything else from the lock and takes
  exactly the locked `torch` version from the PyTorch CPU index.
- The embedding model `paraphrase-multilingual-MiniLM-L12-v2`, downloaded at
  build time into `/opt/hf`. The container then starts without network access
  or a model download (`HF_HUB_OFFLINE=1`).
- `ffmpeg` / `ffprobe` (needed by `gaia-transcribe`), `curl` and `tzdata`.
- No `uv`. In the container the commands are called directly, without a
  `uv run` prefix: `gaia-ingest ...`, `gaia-prep ...`, `gaia-overview ...`,
  `gaia-eval ...`, `gaia-transcribe ...` and `gaia-talk --text`.
- No `.env`, no transcripts, no vector index, no keys. The build context is an
  allowlist (`.dockerignore`): only `pyproject.toml`, `uv.lock`, `gaia/`,
  `agent/` and `scenes/` can enter the image.

Fixed environment in the image: `GAIA_HOST=0.0.0.0`, `GAIA_PORT=8000`,
`GAIA_DATA_DIR=/var/lib/gaia/data`, `GAIA_CHROMA_DIR=/var/lib/gaia/data/chroma`,
`GAIA_KNOWLEDGE_DIR=/var/lib/gaia/knowledge`, `GAIA_EMBEDDER=local`,
`GAIA_VOICE_ENABLED=false`, `GAIA_REFLECTION_VOICE=false`, `GAIA_TTS=none`,
`GAIA_REQUIRE_BASIC_AUTH=true`, `TZ=Europe/Berlin`. The image exposes port
8000 and has a `HEALTHCHECK` on `/healthz`; the command is `gaia-server`.

Build arguments:

| Argument | Default | Effect |
| --- | --- | --- |
| `EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | The sentence-transformers model baked into the image. Another model means a rebuild with `--build-arg EMBEDDING_MODEL=...` and a re-index |
| `INSTALL_FFMPEG` | `1` | `0` leaves out ffmpeg and with it `gaia-transcribe` |

What the server needs:

- Enough disk for the build (PyTorch and the model are part of it) and for the
  volume, which grows with the knowledge base.
- Roughly 2 GB of RAM for the running process with the model loaded. This is
  an estimate, not a measurement.
- amd64 or arm64.

Image size and build time have not been measured.

## 3. Deploy on Coolify, step by step

1. **New resource.** `+ New` > private repository. Connect
   `BedroomDev/gaia-sophia` through the Coolify GitHub App (a deploy key also
   works), branch `main`.
2. **Build pack.** `Dockerfile` (not Nixpacks), Base Directory `/`, Dockerfile
   Location `/Dockerfile`.
3. **Port and domain.** Ports Exposes `8000`. Set the https domain Coolify
   should serve her on.
4. **Environment variables.** Open the application's Environment Variables,
   switch to **Developer view** and paste the contents of
   `deploy/coolify.env.example`. If your Coolify version rejects comment
   lines, paste the output of `grep -v '^#' deploy/coolify.env.example`
   instead. Then:
   - Fill block 1 of the template (the secrets): at least
     `GAIA_BASIC_AUTH_PASSWORD` and `GAIA_TOOL_SECRET`. Generate the tool
     secret with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
     `GAIA_OPENROUTER_API_KEY` is needed for her own musings, `gaia-prep` and
     `gaia-overview`; `GAIA_ELEVENLABS_API_KEY` only for `gaia-transcribe`.
     Optional: `GAIA_DESCRIPT_API_KEY` to pull Lucian's Descript drive in
     (see step 5).
   - Set `GAIA_PUBLIC_URL` to the https domain from step 3.
   - Switch off **Build Variable** for every entry, or disable
     Configuration > Advanced > "Inject Build Args to Dockerfile". Nothing is
     needed at build time, and secrets must not become build arguments.
5. **Persistent storage.** Configuration > Persistent Storage > Add > Volume
   Mount. Name `gaia-state`, destination `/var/lib/gaia`, no source path. The
   volume holds `data/` (vector index, manifest) and `knowledge/`. A Directory
   Mount (a host path) also works, but that path must be owned by `1000:1000`
   on the server.
6. **Health check.** Nothing to configure; it comes from the Dockerfile and
   calls `/healthz`.
7. **Deploy.** The first build takes several minutes.
8. **Open** `https://<domain>/dashboard` and sign in with
   `GAIA_BASIC_AUTH_USER` (default `gaia`) and the password you set.

## 4. Access protection

`GAIA_BASIC_AUTH_PASSWORD` switches on a small Basic Auth in the app itself;
the user is `GAIA_BASIC_AUTH_USER` (default `gaia`).

- **Protected:** every page, `/dashboard/*` including the controls
  (`POST /dashboard/control/set_scene`, `/set_sphere`, `/voice`), `/health`,
  `/heartbeat`, `/heartbeat/stream`, `/events`, `/docs`, `/static/*`, `/talk`,
  `/talk/status`, `/memory*` and the WebSocket `/talk/ws`. The WebSocket handshake carries
  the session cookie, so the login on the page is enough; without it the
  upgrade is refused with 403.
- **Not behind the login, on purpose:**
  - `/healthz` returns `{"ok": true}` so the health check and monitors work
    without credentials.
  - `/tools/*` has its own secret (`GAIA_TOOL_SECRET`, header
    `X-Gaia-Tool-Secret`) because machines call it, not people with a browser.
  - `/webhooks/*` is verified by the ElevenLabs HMAC signature.
- **No secret input in the dashboard.** The dashboard changes scenes, sphere
  and voice through `/dashboard/control/*`, which sits behind the login. It
  does not need the tool secret. A request that the browser marks
  `Sec-Fetch-Site: cross-site` gets `403`.
- **Session cookie.** After a successful login the server sets the cookie
  `gaia_session` (HttpOnly, SameSite=Lax, 30 days, `Secure` when the request
  came over https) so that the live feed and the control calls authenticate in
  every browser, iPad Safari included. Changing the password invalidates all
  cookies: everyone has to sign in again.
- **Memory login.** `GAIA_MEMORY_PASSWORD` switches on a second Basic login,
  user `GAIA_MEMORY_USER` (default `lucian`), for the person who fills her
  memory. It opens only `/memory`, `/memory/*` and `/static/memory/*` and sets
  the cookie `gaia_memory` (HttpOnly, 30 days); `/dashboard` and everything else
  still answer 401 to it. The `gaia` login keeps opening everything, `/memory`
  included. Changing the password invalidates the cookie.
- **Upload link.** `GAIA_UPLOAD_TOKEN` is the alternative to that login.
  `https://<domain>/memory?key=<token>` sets the same cookie and opens the same
  paths. The token shows up in the proxy and app access logs (Traefik, uvicorn)
  and the browser history of the first request, which is why the memory login
  is the standard way. Changing the token makes every link invalid.
- **Fail closed.** The image sets `GAIA_REQUIRE_BASIC_AUTH=true`. Without
  `GAIA_BASIC_AUTH_PASSWORD` the server logs
  `refusing to start` and exits with code 2, so a deployment is never open to
  the internet by accident.
- Do **not** also switch on Coolify's own "HTTP Basic Authentication" for the
  application: it would lock out `/tools/*` and the webhook.
- Do not use `https://user:pass@host/` URLs. Chrome refuses `fetch` requests
  to URLs with embedded credentials; open the plain URL and use the login
  prompt.

## 5. Bring her knowledge in

The repository contains no transcripts and no index. A fresh volume is fine:
she starts without memories and `/health` shows `"chunks": 0`. To give her
memories, copy the knowledge files into the volume and index them.

**From the browser (no SSH).** Set `GAIA_MEMORY_PASSWORD` and open
`https://<domain>/memory` with the user `lucian` (or set `GAIA_UPLOAD_TOKEN`
and open `https://<domain>/memory?key=<token>`). Upload transcripts (and, with
`GAIA_ELEVENLABS_API_KEY`, recordings) with their event, date and speakers; the
server transcribes, prepares and indexes them as one background job and the
page shows its progress. No restart is needed. Large recordings need a reverse
proxy without a small body limit (Coolify/Traefik has none by default), and the
limits `GAIA_UPLOAD_MAX_FILE_MB` (512) and `GAIA_UPLOAD_MAX_FILES` (20) apply.

**From Descript (a few clicks once).** Set `GAIA_DESCRIPT_API_KEY` (Descript,
Settings, API Tokens; the whole `dx_bearer_...:dx_secret_...` string) and
restart. `/memory` then shows "Descript: connected to <drive> · waiting for a
folder selection". Open **Folders** in the Descript panel, tick the folders she
should read (subfolders included), **Save selection** — the first full round
starts right away, then every 5 minutes. Nothing is exported before that
(`GAIA_DESCRIPT_REQUIRE_SELECTION=true`); set it to `false` to let
`GAIA_DESCRIPT_FOLDERS` apply without a click. The drive holds about 300
projects, so throttle the first run with `GAIA_DESCRIPT_MAX_PER_SYNC` (20
compositions per round).

**With SSH access to the server.** On the machine that has the knowledge:

```bash
tar czf gaia-knowledge.tgz -C knowledge sessions conversations CURRENT.md INDEX.md
```

Copy the archive to the server, find the container name (Coolify names it
after the application's UUID, which is part of the application's URL) and
unpack it into the volume:

```bash
docker ps --filter name=<coolify-uuid>
docker exec -i <container> tar xzf - -C /var/lib/gaia/knowledge < gaia-knowledge.tgz
```

`docker exec` runs as `gaia`, so the file ownership is right. If you use
`docker cp` instead, the files belong to root; fix that with
`docker exec -u root <container> chown -R gaia:gaia /var/lib/gaia`.

**Without SSH.** Put the archive behind a private, short-lived download link
and, in the Coolify terminal of the application:

```bash
curl -fsSL "<url>" | tar xz -C /var/lib/gaia/knowledge
```

**Then index it** in the Coolify terminal (or `docker exec -it <container> ...`):

```bash
gaia-ingest ingest
gaia-ingest status
```

`gaia-ingest ingest --overview` additionally rebuilds `CURRENT.md` and
`INDEX.md`; use it only with `GAIA_OPENROUTER_API_KEY` set and when those two
files should be regenerated. After an ingest from the terminal, press
**Restart** in Coolify: it is another process, so the running server sees the
new vectors at once but rebuilds its keyword index only within 30 s and only
if the chunk count changed; a restart is the safe way. Uploads through
`/memory` do not need this.

New recordings or transcripts can be processed on the server as well, with
`gaia-transcribe` (needs `GAIA_ELEVENLABS_API_KEY`) and `gaia-prep` (needs
`GAIA_OPENROUTER_API_KEY`); see the README for their options.

## 6. Smoke test after deploy

In the browser:

1. Open `/dashboard`, sign in. The connection indicator shows "live".
2. Open `/sphere` and `/projection` in two more tabs.
3. Click a scene. The scene name appears in the panel and both tabs change
   within about 2 seconds.
4. Change the colour or the effect. The sphere follows.
5. Open `/memory?key=<token>` in a private window: the page opens without the
   login prompt; `/dashboard` in the same window still asks for it.

With the script (needs `curl`, `grep`, `sed`; runs under macOS bash 3.2 and
Linux):

```bash
deploy/smoke.sh https://<domain> <user> <password>
```

Credentials can also come from `GAIA_SMOKE_USER` / `GAIA_SMOKE_PASSWORD`; set
`GAIA_SMOKE_TOOL_SECRET` to check `/tools/set_scene` with the secret as well.
The script prints one `ok` or `FAIL` line per step and a total, and exits
non-zero if anything failed. It checks:

1. `GET /healthz` without login returns 200.
2. With credentials given: `GET /dashboard` and `POST /dashboard/control/set_scene`
   without login return 401.
3. `GET /dashboard` with login returns 200, and `/dashboard/config` lists at
   least one scene.
4. The `/heartbeat/stream` opens and delivers a first `vitals` event
   (waits up to 10 s).
5. For every scene: `POST /dashboard/control/set_scene` with exactly the headers
   the dashboard uses returns 200, and a matching `scene_changed` event
   arrives on the stream within 5 s.
6. `POST /dashboard/control/set_sphere` with a colour, an effect and a
   brightness returns 200 each time and each produces a `sphere_changed` event.
7. `POST /tools/set_scene` without the secret returns 401 (and 200 with
   `GAIA_SMOKE_TOOL_SECRET`, if set).
8. `GET /health` shows the current scene and `knowledge.chunks`; the script
   ends by setting the scene back to `idle`.

### If nothing changes

- **Read the red error line under the scenes in the dashboard.** `Not signed
  in — reload the page.` means the login or cookie is missing: reload and sign
  in. `This browser was refused (cross-site request).` means the call came
  from another site.
- **The indicator is not "live".** The event stream is stuck at a proxy. In
  Coolify's Advanced settings turn off gzip compression for this application.
  Behind a Cloudflare proxy check that `/heartbeat/stream` is passed through
  unbuffered.
- **Container logs** must show `Scene <name> applied ...` after a click. If
  they do not, the request never reached the server.
- `curl -u <user>:<password> https://<domain>/health` shows the scene the
  server currently has.
- **Container exits right away or keeps restarting** (exit code 2, log line
  `refusing to start`): `GAIA_BASIC_AUTH_PASSWORD` is missing.

## 7. Costs while idle

With `GAIA_HEARTBEAT_ENABLED=true` and a `GAIA_OPENROUTER_API_KEY`, every
`GAIA_REFLECTION_INTERVAL_MINUTES` she makes one small LLM call for a musing,
around the clock, whether or not anyone is watching. `GAIA_REFLECTION_LLM=false`
makes her quote the memory instead of calling the model;
`GAIA_HEARTBEAT_ENABLED=false` switches the musings off entirely. Either
stops the cost.

With `GAIA_DESCRIPT_API_KEY` set, the Descript sync costs one small GET every
5 minutes; exports happen only when a project changed, and distill calls only
for new sessions.

## 8. Update, rollback, backup

- **Update.** Push to `main` and redeploy in Coolify (or let the GitHub App
  deploy automatically). Do not run an ingest during a deploy: for a short
  time the old and the new container run on the same volume.
- **Rollback.** Use the application's deployments / rollback view in Coolify
  to start the previous image.
- **Backup.** Everything that matters is in the volume `gaia-state`. Use
  Coolify's scheduled storage backups, or on the server:

  ```bash
  docker volume ls | grep gaia-state
  docker run --rm -v <volume>:/v:ro -v "$PWD":/b alpine tar czf /b/gaia-state.tgz -C /v .
  ```

- **Restore.** Unpack the archive into an empty volume, then restart the
  application.

## 9. Try the image locally

```bash
docker build -t gaia-sophia:local .
docker run -d --name gaia-local -p 127.0.0.1:18000:8000 \
  -v gaia-local-state:/var/lib/gaia \
  -e GAIA_TOOL_SECRET=choose-a-tool-secret \
  -e GAIA_BASIC_AUTH_PASSWORD=choose-a-password \
  -e GAIA_HEARTBEAT_ENABLED=true -e GAIA_REFLECTION_LLM=false \
  gaia-sophia:local
```

Then open `http://127.0.0.1:18000/dashboard`, or run
`deploy/smoke.sh http://127.0.0.1:18000 gaia choose-a-password`. Clean up with
`docker rm -f gaia-local && docker volume rm gaia-local-state`. The image never
contains a `.env`; pass settings with `-e`.

## 10. Variants and next steps

- **Cheaper embedder.** `GAIA_EMBEDDER=hash` needs no embedding model but
  searches worse. Rebuild the index after switching:
  `gaia-ingest ingest --reset`.
- **Another embedding model.** Rebuild the image with
  `--build-arg EMBEDDING_MODEL=...`, then set `GAIA_LOCAL_EMBEDDING_MODEL` in
  Coolify to the same name (or delete it from the environment) and run
  `gaia-ingest ingest --reset`. The template sets `GAIA_LOCAL_EMBEDDING_MODEL`
  explicitly and thereby overrides the image's value.
- **Without ffmpeg.** `--build-arg INSTALL_FFMPEG=0`; `gaia-transcribe` then
  does not work.
- **Next step for the build.** The CPU-only PyTorch is installed by a step in
  the Dockerfile and is the one dependency not checked against the lock's
  hashes. A permanent fix is a `[tool.uv.sources]` entry for the PyTorch CPU
  index in `pyproject.toml` and a re-lock.

## 11. Voice in the browser

Visitors can talk to her at `/talk` with their own microphone. Change in
Coolify:

- `GAIA_WEB_VOICE_ENABLED=true`
- `GAIA_WEB_VOICE_TTS=elevenlabs` (or `auto`)
- `GAIA_ELEVENLABS_VOICE_ID=<a voice that exists in the account>`. The id in
  the template does not, according to its comment.
- `GAIA_OPENROUTER_API_KEY` set.
- `GAIA_STT=auto` is enough (Scribe through the existing key).
- `GAIA_VOICE_ENABLED=false` and `GAIA_TTS=none` stay: they only concern the
  dome.

Traefik/Coolify: WebSockets run over the same host and port, no extra
configuration.

Check: `curl -u gaia:... https://<host>/talk/status` answers with
`"enabled": true`. Then open `https://<host>/talk` in a browser.

Costs: every conversation uses Scribe, OpenRouter and ElevenLabs TTS.

Only one conversation runs at a time (`GAIA_WEB_VOICE_MAX_SESSIONS=1`).
