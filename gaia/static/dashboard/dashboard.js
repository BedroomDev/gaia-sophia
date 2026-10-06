/* Gaia Sophia dashboard — reads /heartbeat/stream and paints what it hears. */
import { connectFeed } from '/static/shared/feed.js';
import { createSphere } from '/static/shared/sphere.js';

const MAX_THOUGHTS = 20;
const MAX_EVENTS = 50;
/* How long a "searching memory for …" line stays under the sphere. */
const THINKING_LINGER_MS = 6000;
/* Which session states are worth a line under the sphere, and what it reads. */
const SESSION_LABELS = { listening: 'Listening', thinking: 'Thinking', speaking: 'Speaking' };
const SECRET_KEY = 'gaia.tool_secret';
const MAX_LINES = 40;
const LATENCY_WINDOW = 10;
const SPHERE_DEBOUNCE_MS = 150;
/* The turn_latency fields worth a row, in the order a turn spends them. */
const LATENCY_FIELDS = ['first_audio_ms', 'endpoint_ms', 'stt_ms', 'recall_ms', 'llm_ttft_ms',
  'first_sentence_ms', 'tts_ttfa_ms', 'tool_rounds'];

const $ = (id) => document.getElementById(id);
const el = {
  conn: $('conn'), connText: $('conn-text'),
  sphereMount: $('sphere'), sphereState: $('sphere-state'),
  bpm: $('bpm'), mood: $('mood'), phase: $('phase'),
  energyBar: $('energy-bar'), energyValue: $('energy-value'),
  attentionBar: $('attention-bar'), attentionValue: $('attention-value'),
  uptime: $('uptime'), lastVisitor: $('last-visitor'), beats: $('beats'),
  conversation: $('conversation'),
  sceneName: $('scene-name'), sceneDescription: $('scene-description'),
  sceneGrid: $('scene-grid'), sceneError: $('scene-error'),
  secretForm: $('secret-form'), secret: $('secret'),
  thoughts: $('thoughts'), events: $('events'),
  status: $('status'), statusText: $('status-text'), statusThinking: $('status-thinking'),
  voiceControl: $('voice-control'), bargeToggle: $('barge-toggle'), voiceState: $('voice-state'),
  voiceStart: $('voice-start'), voiceStop: $('voice-stop'), voiceStatus: $('voice-status'),
  ctlColor: $('ctl-color'), ctlColor2: $('ctl-color2'), ctlEffect: $('ctl-effect'),
  ctlBrightness: $('ctl-brightness'), ctlSpeed: $('ctl-speed'),
  transcript: $('transcript'), latencyBody: $('latency-body'),
  ignoredCount: $('ignored-count'), ignoredLast: $('ignored-last'),
};

let scenes = [];          // [{name, description, tags}]
let currentScene = null;
let thinkingTimer = null;
let seededThought = false;
let liveLine = null;      // the Gaia line still being spoken
let ignored = 0;
const latencyHistory = [];

/* ---------- formatting ---------- */

const pct = (v) => Math.round(Math.max(0, Math.min(1, v || 0)) * 100);

function clock(iso) {
  const d = iso ? new Date(iso) : new Date();
  return isNaN(d) ? '' : d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function duration(seconds) {
  if (seconds == null) return '–';
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return s + 's';
  if (s < 3600) return Math.floor(s / 60) + 'm ' + (s % 60) + 's';
  const h = Math.floor(s / 3600);
  return h + 'h ' + Math.floor((s % 3600) / 60) + 'm';
}

function ago(seconds) {
  if (seconds == null) return 'nobody yet';
  const s = Math.round(seconds);
  if (s < 45) return 'just now';
  if (s < 3600) return Math.round(s / 60) + ' min ago';
  if (s < 86400) return Math.round(s / 3600) + ' h ago';
  return Math.round(s / 86400) + ' d ago';
}

/* ---------- the sphere ---------- */

/* The drawing lives in /static/shared/sphere.js; these are thin wrappers. */
const sphere = createSphere(el.sphereMount);
el.sphereSurface = sphere.el.querySelector('.sphere-surface');
el.sphereSurface.id = 'sphere-surface';

/** How long the next colour/brightness change takes to fade in (transition_s). */
function setFade(seconds) {
  sphere.setFade(seconds);
}

/** The full sphere state: colours, effect, tempo and brightness. */
function paintSphere(state) {
  const drawn = sphere.paint(state);
  if (!drawn) return;
  el.sphereState.textContent = drawn.effect + ' · ' + pct(drawn.level) + '%';
  syncControls(state);
}

/* ---------- sphere controls ---------- */

const HEX = /^#[0-9a-f]{6}$/i;
const controlKeys = [
  ['color', () => el.ctlColor], ['color2', () => el.ctlColor2], ['effect', () => el.ctlEffect],
  ['brightness', () => el.ctlBrightness], ['speed', () => el.ctlSpeed],
];

/** The controls follow the sphere, except the one being dragged right now. */
function syncControls(state) {
  if (!state) return;
  controlKeys.forEach(([key, get]) => {
    const input = get();
    const value = state[key];
    if (value == null || document.activeElement === input) return;
    if (input.type === 'color' && !HEX.test(String(value))) return;
    input.value = String(value);
  });
}

let pendingSphere = {};
let sphereTimer = null;

/** Collect changed fields for 150 ms, then send them in one set_sphere call. */
function queueSphere(key, value) {
  pendingSphere[key] = value;
  clearTimeout(sphereTimer);
  sphereTimer = setTimeout(sendSphere, SPHERE_DEBOUNCE_MS);
}

async function sendSphere() {
  const body = pendingSphere;
  pendingSphere = {};
  const secret = localStorage.getItem(SECRET_KEY) || '';
  if (!secret) return showError('Enter the tool secret first.');
  try {
    const response = await fetch('/tools/set_sphere', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Gaia-Tool-Secret': secret },
      body: JSON.stringify(body),
    });
    if (response.status === 401) showError('Wrong tool secret.');
    else if (!response.ok) showError('Could not set the sphere (' + response.status + ').');
    else showError('');
  } catch (err) {
    showError('Could not reach Gaia.');
  }
}

controlKeys.forEach(([key, get]) => {
  const input = get();
  input.addEventListener('input', () => {
    queueSphere(key, input.type === 'range' ? Number(input.value) : input.value);
  });
});

/** One heartbeat. */
function pulse() {
  sphere.pulse();
}

/* ---------- what she is doing right now ---------- */

/** The status line only exists while the voice loop does; idle hides it again. */
function renderSessionState(state) {
  const label = SESSION_LABELS[state];
  el.status.dataset.state = label ? state : 'idle';
  el.status.hidden = !label;
  if (label) el.statusText.textContent = label;
  else clearThinking();
}

/** A `thinking` event: what she is reaching for, in her own words, briefly. */
function showThinking(d) {
  const detail = d.detail || d.tool || '';
  clearTimeout(thinkingTimer);
  if (!detail) return clearThinking();
  el.statusThinking.textContent = detail;
  el.statusThinking.hidden = false;
  el.statusThinking.dataset.fading = 'false';
  thinkingTimer = setTimeout(fadeThinking, THINKING_LINGER_MS);
}

function fadeThinking() {
  el.statusThinking.dataset.fading = 'true';
  thinkingTimer = setTimeout(clearThinking, 700);
}

function clearThinking() {
  clearTimeout(thinkingTimer);
  el.statusThinking.hidden = true;
  el.statusThinking.textContent = '';
  el.statusThinking.dataset.fading = 'false';
}

/* ---------- panels ---------- */

function renderVitals(v) {
  if (!v) {
    el.mood.textContent = 'no heartbeat';
    return;
  }
  el.bpm.textContent = Math.round(v.bpm);
  el.mood.textContent = v.mood;
  el.phase.textContent = v.phase;
  el.energyBar.style.width = pct(v.energy) + '%';
  el.energyValue.textContent = pct(v.energy) + '%';
  el.attentionBar.style.width = pct(v.attention) + '%';
  el.attentionValue.textContent = pct(v.attention) + '%';
  el.uptime.textContent = duration(v.uptime_s);
  el.lastVisitor.textContent = ago(v.seconds_since_interaction);
  el.beats.textContent = v.beats;
  el.conversation.dataset.on = String(!!v.in_conversation);
  el.conversation.textContent = v.in_conversation ? 'in conversation' : 'alone';
  sphere.setBpm(v.bpm);
}

function renderScene(name) {
  currentScene = name;
  const scene = scenes.find((s) => s.name === name);
  el.sceneName.textContent = name || '–';
  el.sceneDescription.textContent = scene ? scene.description : '';
  el.sceneGrid.querySelectorAll('button').forEach((b) => {
    b.setAttribute('aria-pressed', String(b.dataset.scene === name));
  });
}

function trim(list, max) {
  while (list.children.length > max) list.removeChild(list.lastChild);
}

function prepend(list, node, max) {
  const empty = list.querySelector('.empty');
  if (empty) empty.remove();
  list.insertBefore(node, list.firstChild);
  trim(list, max);
}

function addThought(d) {
  const li = document.createElement('li');
  const text = document.createElement('span');
  text.className = 'text';
  text.textContent = d.text || '';
  const meta = document.createElement('span');
  meta.className = 'meta';
  meta.textContent = [d.source, d.scene].filter(Boolean).join(' · ');
  const time = document.createElement('time');
  time.textContent = clock(d.ts);
  li.append(time, text, meta);
  prepend(el.thoughts, li, MAX_THOUGHTS);
}

/** On a fresh page the stream has no history, so show the last thought she had. */
function seedThought(v) {
  if (seededThought || !v || !v.current_thought) return;
  seededThought = true;
  addThought({ text: v.current_thought, source: v.thought_source, ts: v.thought_at });
}

/** One compact line per event; the payload keys differ per type. */
function summarise(type, d) {
  if (type === 'scene_changed') return d.scene + ' over ' + (d.transition_s ?? 0) + 's';
  if (type === 'sphere_changed') return (d.sphere && d.sphere.effect) + ' ' + (d.sphere && d.sphere.color);
  if (type === 'behaviour') return [d.name, d.scene].filter(Boolean).join(' → ');
  if (type === 'tool_used') return d.tool || '';
  if (type === 'thinking') return d.detail || d.tool || '';
  if (type === 'session_state') return d.state || '';
  if (type === 'error') return d.detail || '';
  if (type === 'display') return d.clear ? 'clear' : (d.text || d.image_url || '') + (d.seconds != null ? ' · ' + d.seconds + 's' : '');
  const keys = Object.keys(d).filter((k) => k !== 'ts');
  return keys.map((k) => k + '=' + d[k]).join(' ');
}

function addEvent(type, d) {
  const li = document.createElement('li');
  const time = document.createElement('time');
  time.textContent = clock(d.ts);
  const kind = document.createElement('span');
  kind.className = 'type';
  kind.textContent = type;
  const detail = document.createElement('span');
  detail.className = 'detail';
  detail.textContent = summarise(type, d);
  li.append(time, kind, detail);
  prepend(el.events, li, MAX_EVENTS);
}

/* ---------- conversation ---------- */

function transcriptLine(who) {
  const empty = el.transcript.querySelector('.empty');
  if (empty) empty.remove();
  const li = document.createElement('li');
  li.dataset.who = who;
  const label = document.createElement('span');
  label.className = 'who';
  label.textContent = who === 'gaia' ? 'Gaia' : 'Visitor';
  const text = document.createElement('span');
  text.className = 'text';
  li.append(label, text);
  el.transcript.append(li);
  while (el.transcript.children.length > MAX_LINES) el.transcript.removeChild(el.transcript.firstChild);
  el.transcript.scrollTop = el.transcript.scrollHeight;
  return li;
}

function lineText(li) { return li.querySelector('.text'); }

function onUserUtterance(d) {
  if (liveLine) { liveLine.dataset.live = 'false'; liveLine = null; }
  lineText(transcriptLine('visitor')).textContent = d.text || '';
}

/** Deltas pile onto the line she is speaking. */
function onAgentDelta(d) {
  if (!liveLine) { liveLine = transcriptLine('gaia'); liveLine.dataset.live = 'true'; }
  const text = lineText(liveLine);
  text.textContent = (text.textContent ? text.textContent + ' ' : '') + (d.text || '');
  el.transcript.scrollTop = el.transcript.scrollHeight;
}

/** The final text replaces whatever the deltas built; `interrupted` is marked. */
function onAgentUtterance(d) {
  const li = liveLine || transcriptLine('gaia');
  liveLine = null;
  li.dataset.live = 'false';
  lineText(li).textContent = d.text || '';
  li.querySelectorAll('.flag').forEach((f) => f.remove());
  if (d.interrupted) {
    const flag = document.createElement('span');
    flag.className = 'flag';
    flag.textContent = 'interrupted';
    li.append(flag);
  }
  el.transcript.scrollTop = el.transcript.scrollHeight;
}

/* ---------- latency and ignored segments ---------- */

const ms = (v) => (typeof v === 'number' ? String(Math.round(v)) : '–');

function renderLatency() {
  el.latencyBody.replaceChildren();
  const last = latencyHistory[latencyHistory.length - 1];
  LATENCY_FIELDS.forEach((field) => {
    const values = latencyHistory.map((t) => t[field]).filter((v) => typeof v === 'number');
    const avg = values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
    const tr = document.createElement('tr');
    [field.replace(/_ms$/, ''), ms(last[field]), ms(avg)].forEach((cell) => {
      const td = document.createElement('td');
      td.textContent = cell;
      tr.append(td);
    });
    el.latencyBody.append(tr);
  });
}

function onTurnLatency(d) {
  latencyHistory.push(d);
  if (latencyHistory.length > LATENCY_WINDOW) latencyHistory.shift();
  renderLatency();
}

function onSegmentDropped(d) {
  ignored += 1;
  el.ignoredCount.textContent = 'ignored: ' + ignored;
  const secs = typeof d.duration_s === 'number' ? d.duration_s.toFixed(1) + 's' : '–';
  el.ignoredLast.textContent = 'last: ' + (d.reason || '?') + ' · ' + secs;
}

/* ---------- scene buttons ---------- */

function showError(message) {
  el.sceneError.textContent = message || '';
  el.sceneError.hidden = !message;
}

async function setScene(name, button) {
  const secret = localStorage.getItem(SECRET_KEY) || '';
  if (!secret) return showError('Enter the tool secret first.');
  button.disabled = true;
  showError('');
  try {
    const response = await fetch('/tools/set_scene', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Gaia-Tool-Secret': secret },
      body: JSON.stringify({ scene: name, transition_seconds: 2 }),
    });
    if (response.status === 401) showError('Wrong tool secret.');
    else if (!response.ok) showError('Could not set the scene (' + response.status + ').');
  } catch (err) {
    showError('Could not reach Gaia.');
  } finally {
    button.disabled = false;
  }
}

function renderSceneButtons() {
  el.sceneGrid.replaceChildren();
  scenes.forEach((scene) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = scene.name;
    button.title = scene.description;
    button.dataset.scene = scene.name;
    button.setAttribute('aria-pressed', String(scene.name === currentScene));
    button.addEventListener('click', () => setScene(scene.name, button));
    el.sceneGrid.append(button);
  });
}

/* ---------- the stream ---------- */

function setConnection(state, text) {
  el.conn.dataset.state = state;
  el.connText.textContent = text;
}

/** The feed hands handlers parsed payloads; this keeps the addEventListener spelling. */
const stream = {
  addEventListener(type, fn) { feed.on(type, fn); },
};
let feed = null;

function connect() {
  feed = connectFeed({ onStatus: setConnection });

  stream.addEventListener('beat', (d) => {
    if (d.bpm) { el.bpm.textContent = Math.round(d.bpm); sphere.setBpm(d.bpm); }
    if (d.beats != null) el.beats.textContent = d.beats;
    pulse();
  });
  stream.addEventListener('vitals', (d) => renderVitals(d));
  stream.addEventListener('session_state', (d) => {
    renderSessionState(d.state);
    addEvent('session_state', d);
    if (!el.voiceStatus.textContent.startsWith('running')) refreshVoice();
  });
  stream.addEventListener('thinking', (d) => {
    showThinking(d);
    addEvent('thinking', d);
  });
  stream.addEventListener('thought', (d) => {
    addThought(d);
    addEvent('thought', d);
  });
  stream.addEventListener('scene_changed', (d) => {
    renderScene(d.scene);
    addEvent('scene_changed', d);
    refreshSphere(d.transition_s);
  });
  stream.addEventListener('sphere_changed', (d) => {
    setFade(d.transition_s);
    paintSphere(d.sphere);
    addEvent('sphere_changed', d);
  });
  stream.addEventListener('user_utterance', onUserUtterance);
  stream.addEventListener('agent_utterance_delta', onAgentDelta);
  stream.addEventListener('agent_utterance', onAgentUtterance);
  stream.addEventListener('turn_latency', onTurnLatency);
  stream.addEventListener('segment_dropped', onSegmentDropped);
  stream.addEventListener('display', (d) => addEvent('display', d));
  ['behaviour', 'tool_used', 'conversation_started', 'conversation_ended', 'error'].forEach((type) => {
    stream.addEventListener(type, (d) => addEvent(type, d));
  });
}

/* ---------- boot ---------- */

/** /health carries the scene's full sphere state, which the events do not. */
async function refreshSphere(fadeS) {
  try {
    const health = await (await fetch('/health')).json();
    if (health.scene) {
      if (fadeS !== undefined) setFade(fadeS);
      paintSphere(health.scene.sphere);
      renderScene(health.scene.scene);
    }
    renderVitals(health.heartbeat);
    seedThought(health.heartbeat);
  } catch (err) {
    /* the stream is the source of truth; a failed refresh is not worth shouting about */
  }
}

async function loadConfig() {
  try {
    const config = await (await fetch('/dashboard/config')).json();
    scenes = config.scenes || [];
    renderSceneButtons();
  } catch (err) {
    showError('Could not load the scene list.');
  }
}

/* ---------- voice / interruption control ---------- */
async function callVoice(body) {
  const secret = localStorage.getItem(SECRET_KEY) || '';
  const res = await fetch('/tools/voice', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Gaia-Tool-Secret': secret },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(String(res.status));
  return res.json();
}

function paintVoice(status) {
  /* The block stays visible; only its words change. */
  const running = !!status && status.running === true;
  el.voiceStatus.textContent = !status ? 'unknown'
    : (running ? 'running' : 'stopped') + (status.state ? ' · ' + status.state : '');
  el.voiceStart.disabled = running;
  el.voiceStop.disabled = !!status && !running;
  el.bargeToggle.disabled = !running;
  if (status && typeof status.barge_in === 'boolean') el.bargeToggle.checked = status.barge_in;
  el.voiceState.textContent = !running ? ''
    : status.barge_in ? 'on — talking over her stops her' : 'off — she always finishes';
}

function voiceError(err, fallback) {
  showError(err.message === '401' ? 'Enter the tool secret first.' : fallback);
}

async function refreshVoice() {
  try { paintVoice(await callVoice({ action: 'status' })); }
  catch { paintVoice(null); }
}

async function voiceAction(action) {
  showError('');
  try { paintVoice(await callVoice({ action })); }
  catch (err) { voiceError(err, 'Could not ' + action + ' the voice.'); }
}

el.voiceStart.addEventListener('click', () => voiceAction('start'));
el.voiceStop.addEventListener('click', () => voiceAction('stop'));

el.bargeToggle.addEventListener('change', async () => {
  const enabled = el.bargeToggle.checked;
  try {
    paintVoice(await callVoice({ action: 'set_barge_in', enabled }));
  } catch (err) {
    el.bargeToggle.checked = !enabled;
    voiceError(err, 'Could not change interruption.');
  }
});

el.secret.value = localStorage.getItem(SECRET_KEY) || '';
el.secretForm.addEventListener('submit', (e) => {
  e.preventDefault();
  localStorage.setItem(SECRET_KEY, el.secret.value.trim());
  showError('');
  refreshVoice();
});

loadConfig().then(refreshSphere).then(connect).then(refreshVoice);
