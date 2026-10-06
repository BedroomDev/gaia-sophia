/* Gaia Sophia — /projection: generative scenes for the dome, driven by the feed.
 *
 * Query parameters:
 *   ?captions=0  no subtitles        ?user=1   also show what visitors say
 *   ?debug=1     window.__gaia.emit(type, data) and keys 1–6 drive the page without a feed
 * Keys: F fullscreen, H help, W corner-pin edit (drag corners, Tab/arrows to fine tune,
 *       R reset while editing), Esc closes help / edit mode.
 */
import { connectFeed } from '/static/shared/feed.js';
import { SCENES, sceneFor } from './scenes.js';
import { attachOverlay } from './overlay.js';
import { createWarp } from './warp.js';

const params = new URLSearchParams(location.search);
const DEBUG = params.get('debug') === '1';
const reducedMotion = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;

const canvas = document.getElementById('scene');
const ctx = canvas.getContext('2d', { alpha: false });
const buffer = document.createElement('canvas'); // the incoming scene during a crossfade
const bctx = buffer.getContext('2d', { alpha: false });

/* ------------------------------------------------------------- colours */
function rgbOf(color, fallback) {
  const hex = /^#?([0-9a-f]{6})$/i.exec(color || '');
  if (hex) {
    const n = parseInt(hex[1], 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  const short = /^#?([0-9a-f]{3})$/i.exec(color || '');
  if (short) return short[1].split('').map((c) => parseInt(c + c, 16));
  const rgb = /^rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i.exec(color || '');
  if (rgb) return [Number(rgb[1]), Number(rgb[2]), Number(rgb[3])];
  return fallback;
}
const lerp = (a, b, k) => a + (b - a) * k;
const lerp3 = (a, b, k) => [lerp(a[0], b[0], k), lerp(a[1], b[1], k), lerp(a[2], b[2], k)];
const smooth = (k) => k * k * (3 - 2 * k);

/** Colour pairs ease from where they are to the new target over `transition_s`. */
const palette = {
  from: [[46, 139, 87], [120, 200, 150]],
  to: [[46, 139, 87], [120, 200, 150]],
  start: 0,
  dur: 1,
  now: [[46, 139, 87], [120, 200, 150]],
  set(sphere, seconds) {
    if (!sphere || !sphere.color) return;
    const c1 = rgbOf(sphere.color, null);
    if (!c1) return;
    const c2 = rgbOf(sphere.color2, null) || lerp3(c1, [255, 255, 255], 0.4);
    this.from = this.now.map((c) => c.slice());
    this.to = [c1, c2];
    this.start = performance.now() / 1000;
    this.dur = Math.max(0.3, Number(seconds) || 1.5);
  },
  tick(now) {
    const k = smooth(Math.min(1, Math.max(0, (now - this.start) / this.dur)));
    this.now = [lerp3(this.from[0], this.to[0], k), lerp3(this.from[1], this.to[1], k)];
    return this.now;
  },
};

/* ------------------------------------------------------------- live state */
const live = {
  energy: 0.6, attention: 0, targetEnergy: 0.6, targetAttention: 0,
  bpm: 60, beat: 0, lastBeatAt: 0, lastFeedBeatAt: -1e9, pulse: 0,
  state: 'idle', gain: 0.95,
};
const STATE_GAIN = { idle: 0.92, listening: 1.02, thinking: 0.97, speaking: 1.06 };

let current = { name: 'idle', scene: SCENES.idle };
let previous = null; // { name, scene } fading out
let fade = { start: 0, dur: 0 };
let width = 0;
let height = 0;
let dpr = 1;

function setScene(name, seconds) {
  const key = Object.prototype.hasOwnProperty.call(SCENES, name) ? name : 'idle';
  if (key === current.name) return;
  const next = { name: key, scene: sceneFor(key) };
  if (!previous || previous.name !== key) next.scene.init(ctx, width, height);
  previous = current;
  current = next;
  fade = { start: performance.now() / 1000, dur: Math.max(0, Number(seconds) || 0) };
  if (fade.dur <= 0) previous = null;
  document.body.dataset.scene = key;
}

function beat(bpm, fromFeed) {
  if (bpm) live.bpm = bpm;
  live.beat += 1;
  live.lastBeatAt = performance.now() / 1000;
  if (fromFeed) live.lastFeedBeatAt = live.lastBeatAt;
  live.pulse = 1;
}

/* ------------------------------------------------------------- canvas */
function resize() {
  dpr = Math.min(2, window.devicePixelRatio || 1);
  width = window.innerWidth;
  height = window.innerHeight;
  for (const c of [canvas, buffer]) {
    c.width = Math.round(width * dpr);
    c.height = Math.round(height * dpr);
  }
  canvas.style.width = width + 'px';
  canvas.style.height = height + 'px';
  current.scene.init(ctx, width, height);
  if (previous) previous.scene.init(ctx, width, height);
  vignette = null;
}

let vignette = null;
function drawVignette(c) {
  if (!vignette) {
    const r = Math.hypot(width, height) / 2;
    vignette = c.createRadialGradient(width / 2, height / 2, r * 0.45, width / 2, height / 2, r);
    vignette.addColorStop(0, 'rgba(0,0,0,0)');
    vignette.addColorStop(1, 'rgba(0,0,0,0.55)');
  }
  c.globalCompositeOperation = 'source-over';
  c.globalAlpha = 1;
  c.fillStyle = vignette;
  c.fillRect(0, 0, width, height);
}

let last = performance.now() / 1000;
let sceneTime = 0; // scene clock: slowed down when the viewer prefers reduced motion
function frame(ms) {
  const now = ms / 1000;
  const realDt = Math.min(0.1, Math.max(0, now - last));
  last = now;

  // Without a live heartbeat (feed down, debug) keep a gentle beat at the last bpm.
  const period = 60 / Math.max(30, Math.min(180, live.bpm || 60));
  if (now - live.lastFeedBeatAt > 3 && now - live.lastBeatAt >= period) beat(0, false);

  const ease = 1 - Math.exp(-realDt * 0.8);
  live.energy = lerp(live.energy, live.targetEnergy, ease);
  live.attention = lerp(live.attention, live.targetAttention, ease);
  live.pulse *= Math.exp(-realDt * 4.5);
  const targetGain = (STATE_GAIN[live.state] || 0.95) * (0.94 + 0.12 * live.attention);
  live.gain = lerp(live.gain, targetGain, 1 - Math.exp(-realDt * 1.5));

  const motion = reducedMotion && reducedMotion.matches ? 0.3 : 1;
  const dt = realDt * motion;
  sceneTime += dt;
  const [color, color2] = palette.tick(now);
  const env = {
    color, color2,
    energy: live.energy,
    attention: live.attention,
    beatPhase: Math.min(1, (now - live.lastBeatAt) / period),
    pulse: motion < 1 ? live.pulse * 0.4 : live.pulse,
    beat: live.beat,
    state: live.state,
    gain: live.gain,
    motion,
  };
  const t = sceneTime;

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (previous) {
    const k = fade.dur > 0 ? (now - fade.start) / fade.dur : 1;
    if (k >= 1) {
      previous = null;
    } else {
      previous.scene.draw(ctx, t, dt, env);
      bctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      current.scene.draw(bctx, t, dt, env);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = smooth(Math.max(0, k));
      ctx.drawImage(buffer, 0, 0);
      ctx.globalAlpha = 1;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
  }
  if (!previous) current.scene.draw(ctx, t, dt, env);
  drawVignette(ctx);
  requestAnimationFrame(frame);
}

/* ------------------------------------------------------------- feed */
const handlers = new Map();
const feed = connectFeed({
  onStatus: (state, text) => {
    const el = document.getElementById('feed-status');
    if (el) { el.textContent = text; el.dataset.state = state; }
  },
});
/** Subscribe to the feed — and, with ?debug=1, to locally emitted events too. */
function on(type, fn) {
  feed.on(type, fn);
  if (!handlers.has(type)) handlers.set(type, []);
  handlers.get(type).push(fn);
}
function emit(type, data) {
  (handlers.get(type) || []).forEach((fn) => {
    try { fn(data || {}); } catch (err) { console.error('handler failed for', type, err); }
  });
}

async function refreshFromHealth(withScene) {
  try {
    const health = await (await fetch('/health', { cache: 'no-store' })).json();
    const scene = health && health.scene;
    if (!scene) return;
    if (scene.sphere) palette.set(scene.sphere, 1.5);
    if (withScene && scene.scene) setScene(scene.scene, 2);
    if (health.heartbeat && health.heartbeat.bpm) live.bpm = health.heartbeat.bpm;
  } catch (err) { /* the stream stays the source of truth */ }
}

on('scene_changed', (d) => {
  setScene(d.scene, d.transition_s);
  refreshFromHealth(false); // the event has no colours; /health has the scene's sphere
});
on('sphere_changed', (d) => palette.set(d.sphere, d.transition_s));
on('beat', (d) => beat(Number(d.bpm) || 0, true));
on('vitals', (d) => {
  if (Number.isFinite(d.energy)) live.targetEnergy = d.energy;
  if (Number.isFinite(d.attention)) live.targetAttention = d.attention;
  if (d.bpm) live.bpm = d.bpm;
});
on('session_state', (d) => {
  live.state = d.state || 'idle';
  document.body.dataset.state = live.state;
});

attachOverlay(on, document.getElementById('overlay'), {
  captions: params.get('captions') !== '0',
  user: params.get('user') === '1',
});

/* ------------------------------------------------------------- warp + keys */
const warp = createWarp(document.getElementById('stage'), document.getElementById('warp-layer'));
const help = document.getElementById('help');

function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  else if (document.documentElement.requestFullscreen) document.documentElement.requestFullscreen().catch(() => {});
}

const debugScenes = Object.keys(SCENES);
document.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const key = e.key.toLowerCase();
  if (key === 'f') toggleFullscreen();
  else if (key === 'h' || key === '?') help.hidden = !help.hidden;
  else if (key === 'w') warp.toggle();
  else if (key === 'r' && warp.editing) warp.reset();
  else if (key === 'escape') { help.hidden = true; warp.setEditing(false); }
  else if (warp.editing && key === 'tab') { e.preventDefault(); warp.selectNext(); }
  else if (warp.editing && key.startsWith('arrow')) {
    e.preventDefault();
    const step = e.shiftKey ? 10 : 1;
    warp.nudge(key === 'arrowleft' ? -step : key === 'arrowright' ? step : 0,
      key === 'arrowup' ? -step : key === 'arrowdown' ? step : 0);
  } else if (DEBUG && /^[1-6]$/.test(key)) setScene(debugScenes[Number(key) - 1], 2.5);
});
document.addEventListener('dblclick', toggleFullscreen);

/* The pointer disappears when idle — this runs on a projector. */
let cursorTimer = null;
document.addEventListener('pointermove', () => {
  document.body.classList.remove('cursor-hidden');
  clearTimeout(cursorTimer);
  cursorTimer = setTimeout(() => document.body.classList.add('cursor-hidden'), 2500);
});

/* Keep the screen awake where the browser allows it. */
async function keepAwake() {
  if (!('wakeLock' in navigator) || document.visibilityState !== 'visible') return;
  try { await navigator.wakeLock.request('screen'); } catch (err) { /* ignore */ }
}
document.addEventListener('visibilitychange', keepAwake);
keepAwake();

if (DEBUG) {
  window.__gaia = {
    emit,
    scene: (name, seconds = 2.5) => setScene(name, seconds),
    colors: (color, color2, seconds = 1.5) => palette.set({ color, color2 }, seconds),
    scenes: debugScenes.slice(),
  };
}

window.addEventListener('resize', resize);
resize();
document.body.dataset.scene = current.name;
refreshFromHealth(true);
requestAnimationFrame((ms) => { last = ms / 1000; requestAnimationFrame(frame); });
