/* /sphere — full-screen kiosk view of the sphere, fed by the heartbeat stream. */
import { connectFeed } from '/static/shared/feed.js';
import { createSphere } from '/static/shared/sphere.js';

const params = new URLSearchParams(location.search);
const sizeParam = params.get('size');
if (sizeParam && /^[0-9.]+(vmin|vw|vh|px|%)?$/.test(sizeParam)) {
  const size = /[a-z%]$/.test(sizeParam) ? sizeParam : sizeParam + 'vmin';
  document.getElementById('sphere').style.setProperty('--sphere-size', size);
}

const sphere = createSphere(document.getElementById('sphere'));
const label = document.getElementById('sphere-label');
label.hidden = params.get('label') !== '1';

function paint(state) {
  const drawn = sphere.paint(state);
  if (drawn) label.textContent = drawn.effect + ' · ' + Math.round(drawn.level * 100) + '%';
}

function setState(state) {
  document.body.dataset.state = state || 'idle';
  sphere.setSessionState(state);
}

/** /health carries the scene's full sphere state, which the events do not. */
async function refreshSphere(fadeS) {
  try {
    const health = await (await fetch('/health')).json();
    if (health.scene) {
      if (fadeS !== undefined) sphere.setFade(fadeS);
      paint(health.scene.sphere);
    }
    if (health.heartbeat) sphere.setBpm(health.heartbeat.bpm);
  } catch (err) { /* the stream stays the source of truth */ }
}

async function loadVitals() {
  try {
    const vitals = await (await fetch('/heartbeat')).json();
    if (vitals) sphere.setBpm(vitals.bpm);
  } catch (err) { /* ignore */ }
}

const feed = connectFeed({ onStatus: () => {} });
feed.on('sphere_changed', (d) => {
  sphere.setFade(d.transition_s);
  paint(d.sphere);
});
feed.on('scene_changed', (d) => {
  refreshSphere(d.transition_s);
});
feed.on('beat', (d) => {
  if (d.bpm) sphere.setBpm(d.bpm);
  sphere.pulse();
});
feed.on('vitals', (d) => { if (d.bpm) sphere.setBpm(d.bpm); });
feed.on('session_state', (d) => setState(d.state));

refreshSphere().then(loadVitals);

/* Double click toggles fullscreen. */
document.addEventListener('dblclick', () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else if (document.documentElement.requestFullscreen) document.documentElement.requestFullscreen().catch(() => {});
});

/* Keep the screen awake where the browser allows it (needs a visible page). */
let wakeLock = null;
async function keepAwake() {
  if (!('wakeLock' in navigator) || document.visibilityState !== 'visible') return;
  try { wakeLock = await navigator.wakeLock.request('screen'); } catch (err) { wakeLock = null; }
}
document.addEventListener('visibilitychange', keepAwake);
keepAwake();
