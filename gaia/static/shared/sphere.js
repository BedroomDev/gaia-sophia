/* Gaia Sophia — the sphere, drawn once for /dashboard, /sphere and /projection.
   CSS (shared/sphere.css) does the effects; this file sets the variables. */

/* Sphere effects that can be drawn; anything else is shown as solid. */
const EFFECTS = ['solid', 'breathe', 'fire', 'wave', 'sparkle', 'rainbow'];
const FADE_DEFAULT_S = 1;
const FADE_MAX_S = 20;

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

/** A string the browser accepts as a CSS colour (anything goes where CSS.supports is missing). */
function validColor(c) {
  return typeof c === 'string' && (typeof CSS === 'undefined' || !CSS.supports || CSS.supports('color', c));
}

/** A 0..1 number (numeric strings too), or the fallback when missing or not finite. */
function unit(v, fallback) {
  if (v == null || v === '') return fallback;
  const n = Number(v);
  return isFinite(n) ? Math.max(0, Math.min(1, n)) : fallback;
}

/**
 * Build the sphere inside `root` and start its ambient breathing glow.
 * Returns {paint(sphere), setFade(s), pulse(), setBpm(bpm), setSessionState(state), el}
 * where `el` is the outer `.sphere` disc. `paint` returns {effect, level} (what was
 * drawn) or null when the state has no colour.
 */
export function createSphere(root) {
  const el = document.createElement('div');
  el.className = 'sphere';
  const surface = document.createElement('div');
  surface.className = 'sphere-surface';
  surface.dataset.effect = 'solid';
  surface.setAttribute('aria-hidden', 'true');
  ['sphere-paint', 'sphere-flare', 'sphere-motes'].forEach((cls) => {
    const layer = document.createElement('i');
    layer.className = cls;
    surface.append(layer);
  });
  el.append(surface);
  root.append(el);

  let breathBpm = 48; // drives the ambient glow between beats
  let breathPhase = 0;
  let lastFrame = performance.now();
  let fadeS = FADE_DEFAULT_S;
  let fadeUntil = 0; // performance.now() time until which the CSS fade may still be running
  let settle = true; // read the computed style once more after a paint
  let glowColor = '#2E8B57';
  let glowLevel = 0.7;

  /** How long the next colour/brightness change takes to fade in (transition_s). */
  function setFade(seconds) {
    const s = Number(seconds);
    const fade = seconds == null || !isFinite(s) ? FADE_DEFAULT_S : Math.max(0, Math.min(FADE_MAX_S, s));
    fadeS = fade;
    surface.style.setProperty('--sphere-fade', fade + 's');
  }

  /** The full sphere state: colours, effect, tempo and brightness — CSS does the drawing. */
  function paint(sphere) {
    if (!sphere || !validColor(sphere.color)) return null;
    const outer = validColor(sphere.color2) ? sphere.color2 : darken(sphere.color, 0.35);
    const effect = EFFECTS.includes(sphere.effect) ? sphere.effect : 'solid';
    const level = unit(sphere.brightness, 0.7);
    surface.style.setProperty('--sphere-c1', sphere.color);
    surface.style.setProperty('--sphere-c2', outer);
    surface.style.setProperty('--sphere-level', String(level));
    surface.style.setProperty('--sphere-speed', String(unit(sphere.speed, 0.5)));
    surface.dataset.effect = effect;
    el.dataset.color = sphere.color;
    fadeUntil = performance.now() + fadeS * 1000 + 100;
    settle = true;
    return { effect, level };
  }

  /** One heartbeat: scale up fast, ease back down (CSS owns the timing). */
  function pulse() {
    el.classList.add('beat');
    setTimeout(() => el.classList.remove('beat'), 80);
  }

  function setBpm(bpm) {
    const n = Number(bpm);
    if (isFinite(n) && n > 0) breathBpm = n;
  }

  /** listening | thinking | speaking | idle — exposed as data-state for pages to style. */
  function setSessionState(state) {
    el.dataset.state = state || 'idle';
  }

  /** Ambient breathing glow — roughly one breath per four beats. */
  function breathe(now) {
    const dt = Math.min(0.1, (now - lastFrame) / 1000);
    lastFrame = now;
    breathPhase = (breathPhase + dt * (breathBpm / 240)) % 1;
    const wave = (Math.sin(breathPhase * Math.PI * 2) + 1) / 2;
    // Follow the colour and brightness mid-fade; the default brightness (0.7) keeps the old glow.
    // The computed style is only read while a fade can still be running (plus once after it).
    if (now <= fadeUntil || settle) {
      const computed = getComputedStyle(surface);
      glowColor = computed.getPropertyValue('--sphere-c1').trim() || el.dataset.color || '#2E8B57';
      const level = parseFloat(computed.getPropertyValue('--sphere-level'));
      glowLevel = isNaN(level) ? 0.7 : level;
      if (now > fadeUntil) settle = false;
    }
    const color = glowColor;
    const gain = 0.25 + glowLevel * 1.07;
    el.style.boxShadow =
      '0 0 ' + ((34 + wave * 62) * gain).toFixed(0) + 'px ' + ((2 + wave * 16) * gain).toFixed(0) + 'px ' +
      darken(color, Math.min(1, (0.28 + wave * 0.42) * gain));
    requestAnimationFrame(breathe);
  }
  requestAnimationFrame(breathe);

  return { paint, setFade, pulse, setBpm, setSessionState, el };
}
