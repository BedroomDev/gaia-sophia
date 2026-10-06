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
| `agent_utterance` | `text`, `tools_used: [str]` | **Gaia's reply — the main signal to visualise** |
| `scene_changed` | `scene`, `transition_s` | Gaia (or dashboard) switched the room scene: idle, fire, ocean, forest, cosmos, heart |
| `sphere_changed` | `sphere: {color, color2, effect, brightness, speed}` | fine-grained sphere tweak |
| `thought` | `text`, `source`, `scene` | Gaia "remembering": an idle reflection (`source` = a document title), or what a search during a conversation turned up (`source: "conversation"`) |
| `thinking` | `tool`, `detail` | fired the moment Gaia reaches for a tool, before it runs — `detail` is a human-readable line ("searching memory for 'Phil Lane Cork'", "changing the room to fire"); good for a "she is working on it" beat |
| `beat` | `bpm`, `beats` | every heartbeat (~42–88 bpm) — sync pulsing effects to this |
| `vitals` | `mood`, `energy`, `attention`, `bpm`, `phase`, `in_conversation`, `current_thought`, … | every 2 s — mood/energy as color/intensity drivers |
| `session_state` | `state` | voice loop moved between `idle`, `listening`, `thinking`, `speaking` — drive "she is listening / she is answering" imagery from this |
| `conversation_started` / `conversation_ended` | `conversation_id?` | session boundaries |
| `tool_used` | `tool` | Gaia used one of her tools |
| `behaviour` | `name`, … | autonomous behaviour fired (idle return, attention nudge, …) |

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
- `agent_utterance` arrives once per completed reply (not token-streamed) in v1;
  token-level streaming can be added later as `agent_utterance_delta` if needed.
