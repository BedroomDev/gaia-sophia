/* Gaia Sophia dashboard — reads /heartbeat/stream and paints what it hears. */
'use strict';

const MAX_THOUGHTS = 20;
const MAX_EVENTS = 50;
/* How long a "searching memory for …" line stays under the sphere. */
const THINKING_LINGER_MS = 6000;
/* Which session states are worth a line under the sphere, and what it reads. */
const SESSION_LABELS = { listening: 'Listening', thinking: 'Thinking', speaking: 'Speaking' };
const SECRET_KEY = 'gaia.tool_secret';
const RECONNECT_MIN_MS = 1000;
const RECONNECT_MAX_MS = 30000;
/* Sphere effects the dashboard can draw; anything else is shown as solid. */
const EFFECTS = ['solid', 'breathe', 'fire', 'wave', 'sparkle', 'rainbow'];
const FADE_DEFAULT_S = 1;
const FADE_MAX_S = 20;

const $ = (id) => document.getElementById(id);
const el = {
  conn: $('conn'), connText: $('conn-text'),
  sphere: $('sphere'), sphereSurface: $('sphere-surface'), sphereState: $('sphere-state'),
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
};

let scenes = [];          // [{name, description, tags}]
let currentScene = null;
let breathBpm = 48;       // drives the ambient glow between beats
let breathPhase = 0;
let source = null;
let retryMs = RECONNECT_MIN_MS;
let thinkingTimer = null;
let seededThought = false;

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

/** [r, g, b] from '#rrggbb' or a computed 'rgb(r, g, b)'; null if neither. */
function rgbOf(color) {
  const hex = /^#?([0-9a-f]{6})$/i.exec(color || '');
  if (hex) {
    const n = parseInt(hex[1], 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  const rgb = /^rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i.exec(color || '');
  return rgb ? rgb.slice(1, 4).map(Number) : null;
}

function darken(color, factor) {
  const rgb = rgbOf(color);
  if (!rgb) return '#101418';
  return 'rgb(' + rgb.map((v) => Math.round(Math.min(255, v * factor))).join(',') + ')';
}

/** A 0..1 number, or the fallback when the field is missing. */
const unit = (v, fallback) => (typeof v === 'number' && isFinite(v) ? Math.max(0, Math.min(1, v)) : fallback);

/** How long the next colour/brightness change takes to fade in (transition_s). */
function setFade(seconds) {
  const s = Number(seconds);
  const fade = seconds == null || !isFinite(s) ? FADE_DEFAULT_S : Math.max(0, Math.min(FADE_MAX_S, s));
  el.sphereSurface.style.setProperty('--sphere-fade', fade + 's');
}

/** The full sphere state: colours, effect, tempo and brightness — CSS does the drawing. */
function paintSphere(sphere) {
  if (!sphere || !sphere.color) return;
  const outer = sphere.color2 || darken(sphere.color, 0.35);
  const effect = EFFECTS.includes(sphere.effect) ? sphere.effect : 'solid';
  const level = unit(sphere.brightness, 0.7);
  const surface = el.sphereSurface.style;
  surface.setProperty('--sphere-c1', sphere.color);
  surface.setProperty('--sphere-c2', outer);
  surface.setProperty('--sphere-level', String(level));
  surface.setProperty('--sphere-speed', String(unit(sphere.speed, 0.5)));
  el.sphereSurface.dataset.effect = effect;
  el.sphere.dataset.color = sphere.color;
  el.sphereState.textContent = effect + ' · ' + pct(level) + '%';
}

/** One heartbeat: scale up fast, ease back down (CSS owns the timing). */
function pulse() {
  el.sphere.classList.add('beat');
  setTimeout(() => el.sphere.classList.remove('beat'), 80);
}

/** Ambient breathing glow — roughly one breath per four beats. */
let lastFrame = performance.now();
function breathe(now) {
  const dt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  breathPhase = (breathPhase + dt * (breathBpm / 240)) % 1;
  const wave = (Math.sin(breathPhase * Math.PI * 2) + 1) / 2;
  // Follow the colour and brightness mid-fade; the default brightness (0.7) keeps the old glow.
  const surface = getComputedStyle(el.sphereSurface);
  const color = surface.getPropertyValue('--sphere-c1').trim() || el.sphere.dataset.color || '#2E8B57';
  const level = parseFloat(surface.getPropertyValue('--sphere-level'));
  const gain = 0.25 + (isNaN(level) ? 0.7 : level) * 1.07;
  el.sphere.style.boxShadow =
    '0 0 ' + ((34 + wave * 62) * gain).toFixed(0) + 'px ' + ((2 + wave * 16) * gain).toFixed(0) + 'px ' +
    darken(color, Math.min(1, (0.28 + wave * 0.42) * gain));
  requestAnimationFrame(breathe);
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
  breathBpm = v.bpm || breathBpm;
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

function connect() {
  setConnection('connecting', 'connecting…');
  source = new EventSource('/heartbeat/stream');

  source.addEventListener('open', () => {
    retryMs = RECONNECT_MIN_MS;
    setConnection('live', 'live');
  });
  source.addEventListener('error', () => {
    source.close();
    setConnection('down', 'reconnecting in ' + Math.round(retryMs / 1000) + 's');
    setTimeout(connect, retryMs);
    retryMs = Math.min(RECONNECT_MAX_MS, retryMs * 2);
  });

  source.addEventListener('beat', (e) => {
    const d = JSON.parse(e.data) || {};
    if (d.bpm) { el.bpm.textContent = Math.round(d.bpm); breathBpm = d.bpm; }
    if (d.beats != null) el.beats.textContent = d.beats;
    pulse();
  });
  source.addEventListener('vitals', (e) => renderVitals(JSON.parse(e.data)));
  source.addEventListener('session_state', (e) => {
    const d = JSON.parse(e.data) || {};
    renderSessionState(d.state);
    addEvent('session_state', d);
    if (el.voiceControl.hidden) refreshVoice();
  });
  source.addEventListener('thinking', (e) => {
    const d = JSON.parse(e.data) || {};
    showThinking(d);
    addEvent('thinking', d);
  });
  source.addEventListener('thought', (e) => {
    const d = JSON.parse(e.data) || {};
    addThought(d);
    addEvent('thought', d);
  });
  source.addEventListener('scene_changed', (e) => {
    const d = JSON.parse(e.data) || {};
    renderScene(d.scene);
    addEvent('scene_changed', d);
    setFade(d.transition_s);
    refreshSphere();
  });
  source.addEventListener('sphere_changed', (e) => {
    const d = JSON.parse(e.data) || {};
    setFade(d.transition_s);
    paintSphere(d.sphere);
    addEvent('sphere_changed', d);
  });
  ['behaviour', 'tool_used', 'conversation_started', 'conversation_ended', 'error'].forEach((type) => {
    source.addEventListener(type, (e) => addEvent(type, e.data ? JSON.parse(e.data) : {}));
  });
}

/* ---------- boot ---------- */

/** /health carries the scene's full sphere state, which the events do not. */
async function refreshSphere() {
  try {
    const health = await (await fetch('/health')).json();
    if (health.scene) {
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
  if (!status || status.running !== true) {
    el.voiceControl.hidden = true;
    return;
  }
  el.voiceControl.hidden = false;
  if (typeof status.barge_in === 'boolean') el.bargeToggle.checked = status.barge_in;
  el.voiceState.textContent = status.barge_in
    ? 'on — talking over her stops her'
    : 'off — she always finishes';
}

async function refreshVoice() {
  try { paintVoice(await callVoice({ action: 'status' })); }
  catch { el.voiceControl.hidden = true; }
}

el.bargeToggle.addEventListener('change', async () => {
  const enabled = el.bargeToggle.checked;
  try {
    paintVoice(await callVoice({ action: 'set_barge_in', enabled }));
  } catch (err) {
    el.bargeToggle.checked = !enabled;
    showError(err.message === '401' ? 'Enter the tool secret first.' : 'Could not change interruption.');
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
requestAnimationFrame(breathe);
