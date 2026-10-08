# Gaia Sophia — Realtime Feed (SSE contract)

The external projection system consumes Gaia's live event stream and turns the
conversation into imagery. One endpoint, standard Server-Sent Events, no auth:

    GET http://<gaia-laptop>:8000/heartbeat/stream
    Accept: text/event-stream

Reconnect: standard EventSource semantics — reconnect on drop with backoff.
The stream also replays nothing; on connect you start receiving live events
(`GET /events?n=100` returns recent history, `GET /heartbeat` the current vitals,
`GET /health` current scene + sphere colours, if you need initial state).

Frame format (per event):

    event: <type>
    data: {"ts": "2026-09-03T12:34:56.789+00:00", ...fields}

## Event catalogue

| event | fields | fires |
|---|---|---|
| `user_utterance` | `text` | a visitor finished speaking / typed a turn |
| `agent_utterance` | `text`, `tools_used: [str]`, `interrupted?: true` | **Gaia's reply — the main signal to visualise**; `tools_used` may contain `web_search(<query>)` / `web_research(<query>)`; `interrupted: true` when a visitor cut her off mid-answer (`text` is then what she had said so far) |
| `agent_utterance_delta` | `text`, `index` | one spoken chunk (a sentence) of the reply in progress; fires as it is handed to the voice, just before it is heard; streaming mode only. The full `agent_utterance` still follows once per reply — do not render both |
| `scene_changed` | `scene`, `transition_s` | Gaia (or dashboard) switched the room scene: idle, fire, ocean, forest, cosmos, heart |
| `sphere_changed` | `sphere: {color, color2, effect, brightness, speed}` | fine-grained sphere tweak |
| `thought` | `text`, `source`, `scene`, `spoken: bool`, `kind` | Gaia "remembering": an idle reflection (`source` = a document title), or what a search during a conversation turned up (`source: "conversation"`); `spoken` is true when Gaia is also saying it aloud (see `reflection_voice`). `kind` is `musing` (an idle reflection she put into her own words), `memory` (an idle reflection quoted as it is, because there was no LLM or it failed) or `recall` (what rose in her during a conversation turn; `text` is then "<label> comes back to me — <excerpt>", or "Nothing of that is present to me right now."). `reading` (what she read on the web, `source: "web"`; `text` is "I have read about <query> — <excerpt>" or "Nothing came back when I read about <query>."; extra fields `sources: [url]` and `later: bool`, true when it finished in the background between turns). Older consumers can ignore `kind` |
| `thinking` | `tool`, `detail` | fired the moment Gaia reaches for a tool, before it runs; `tool` is `knowledge_search` for her memory tool (the model calls it `remember`; the same name appears in `tools_used`) — `detail` is a human-readable line ("remembering Phil Lane Cork", "letting the room become fire"); also `web_search` (the model calls it `read_about`; detail "reading about <query>") and `web_research` (the model calls it `read_later`; detail "noting to read about <query> later"); good for a "she is working on it" beat |
| `beat` | `bpm`, `beats` | every heartbeat (~42–88 bpm) — sync pulsing effects to this |
| `vitals` | `mood`, `energy`, `attention`, `bpm`, `phase`, `in_conversation`, `current_thought`, … | every 2 s — mood/energy as color/intensity drivers |
| `session_state` | `state` | voice loop moved between `idle`, `listening`, `thinking`, `speaking` — drive "she is listening / she is answering" imagery from this |
| `conversation_started` / `conversation_ended` | `conversation_id?` | session boundaries |
| `tool_used` | `tool` | Gaia used one of her tools |
| `behaviour` | `name`, … | autonomous behaviour fired (idle return, attention nudge, …) |
| `reflection_voice` | `state: started\|ended`, `text`, `source`, `interrupted?` | Gaia speaks an idle reflection aloud (opt-in, `GAIA_REFLECTION_VOICE`); `started` and `ended` both carry `text` and `source`, `ended` adds `interrupted` (true if cut off); `session_state` does not change during it |
| `turn_latency` | see below | once per voice turn: where the time went, in whole milliseconds |
| `display` | `id`, `text?`, `image_url?`, `seconds`, `clear?` | Gaia (or `POST /tools/display`) puts a name, a line or an image into the room: show `text` and/or the image at `image_url` for `seconds`. `clear: true` takes down whatever is showing. `image_url` is a path below `/static/` on the Gaia server or a URL on an allowed host; `text` is at most 280 characters. Treat the text as plain text |
| `segment_dropped` | `reason`, `duration_s`, `words?`, `confidence?` | the ears heard a segment that did not become a turn. `reason` is `empty`, `too_short`, `low_confidence`, `busy` or `reopen_delay`; `words` and `confidence` appear where they are known. Never carries the text. Useful for seeing that she is listening to noise |

### `turn_latency` fields

Times are integers in milliseconds, or `null` when a stage did not happen.

| field | meaning |
|---|---|
| `first_audio_ms` | from the visitor's real end of speech (silence detection included) to the first audio out |
| `response_ms` | from the endpoint (silence detected) to the first audio out |
| `endpoint_ms` | real end of speech to endpoint, i.e. the silence window |
| `stt_ms` | endpoint to transcript ready (0 when a speculative transcript was already there) |
| `recall_ms` | knowledge recall |
| `llm_ttft_ms` | LLM request to first token |
| `first_sentence_ms` | LLM request to the first complete sentence |
| `llm_ms` | LLM request to the finished reply |
| `tts_ttfa_ms` | speech request to the first audio |
| `tool_rounds` | number of LLM rounds that called tools (0 if none) |
| `streamed` | whether the streaming path was used (`GAIA_VOICE_STREAMING`) |
| `speculative_stt` | whether the transcript came from the speculative early transcription (`GAIA_STT_SPECULATIVE`) |

Unknown event types may appear over time — ignore what you don't handle.

## Minimal consumers

JavaScript:
```js
const es = new EventSource("http://gaia.local:8000/heartbeat/stream");
es.addEventListener("agent_utterance", (e) => {
  const { text } = JSON.parse(e.data);
  renderImageryFor(text);
});
es.addEventListener("vitals", (e) => tintByMood(JSON.parse(e.data).mood));
```

curl (debug):
```sh
curl -N http://gaia.local:8000/heartbeat/stream
```

Python:
```python
import httpx, json
with httpx.stream("GET", "http://gaia.local:8000/heartbeat/stream", timeout=None) as r:
    event = None
    for line in r.iter_lines():
        if line.startswith("event: "): event = line[7:]
        elif line.startswith("data: ") and event == "agent_utterance":
            print(json.loads(line[6:])["text"])
```

Notes
- The projection machine must reach the Gaia laptop on port 8000 (same LAN or tunnel).
- URLs appear only in `thought.sources`, never in spoken text.
- A conversation held in the browser (`/talk`) produces exactly the same events as one in the dome — `session_state`, `user_utterance`, `agent_utterance(_delta)`, `thinking`, `turn_latency`, `segment_dropped`, `conversation_started/ended/logged`; its transcript is written with `source: gaia-web` and the `-web.md` suffix.
- `agent_utterance` arrives once per completed reply. In streaming mode
  (`GAIA_VOICE_STREAMING=true`, the default) `agent_utterance_delta` additionally
  fires once per spoken sentence while she answers — not per token. Use the deltas
  to start imagery early and `agent_utterance` for the final text; never render both.
