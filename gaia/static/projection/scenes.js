/* Gaia Sophia — the six generative projection scenes (Canvas 2D).
 *
 * Every scene is `{ init(ctx, w, h), draw(ctx, t, dt, env) }`. `w`/`h` are CSS
 * pixels (the caller has already scaled the context for devicePixelRatio), `t`
 * and `dt` are seconds. `env` carries
 *   color, color2  [r, g, b] (0-255), already eased by the caller
 *   energy, attention  0..1 (vitals, smoothed)
 *   beatPhase  0..1 position inside the current heartbeat (0 = on the beat)
 *   pulse      0..1 beat envelope (1 on the beat, decays quickly)
 *   beat       monotonically increasing beat counter
 *   state      session state: idle | listening | thinking | speaking
 *   gain       overall intensity (session state + attention), ~0.85..1.1
 *   motion     1, or 0.3 when the viewer prefers reduced motion (t and dt are
 *              already slowed by it; scenes need not apply it again)
 * Black is the ground tone: every scene clears to black and adds light on top.
 */

const TAU = Math.PI * 2;

const clamp = (v, lo = 0, hi = 1) => (v < lo ? lo : v > hi ? hi : v);
const mix = (a, b, k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
const shade = (c, k) => [c[0] * k, c[1] * k, c[2] * k];
const rgba = (c, a) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${clamp(a)})`;
const rand = (lo, hi) => lo + Math.random() * (hi - lo);
const WHITE = [255, 255, 255];

/* Soft round glow sprites, cached per (quantised) colour. drawImage of a small
 * pre-rendered gradient is far cheaper than a gradient per particle. */
const SPRITE_SIZE = 64;
const sprites = new Map();
function glow(color) {
  const q = color.map((v) => Math.round(clamp(v, 0, 255) / 12) * 12);
  const key = q.join(',');
  let sprite = sprites.get(key);
  if (sprite) return sprite;
  if (sprites.size > 96) sprites.clear();
  sprite = document.createElement('canvas');
  sprite.width = sprite.height = SPRITE_SIZE;
  const g = sprite.getContext('2d');
  const r = SPRITE_SIZE / 2;
  const grad = g.createRadialGradient(r, r, 0, r, r, r);
  grad.addColorStop(0, rgba(mix(q, WHITE, 0.35), 1));
  grad.addColorStop(0.18, rgba(q, 0.85));
  grad.addColorStop(0.45, rgba(q, 0.22));
  grad.addColorStop(1, rgba(q, 0));
  g.fillStyle = grad;
  g.fillRect(0, 0, SPRITE_SIZE, SPRITE_SIZE);
  sprites.set(key, sprite);
  return sprite;
}

function dot(ctx, color, x, y, radius, alpha) {
  if (alpha <= 0.004 || radius <= 0.2) return;
  ctx.globalAlpha = clamp(alpha);
  ctx.drawImage(glow(color), x - radius, y - radius, radius * 2, radius * 2);
}

function clear(ctx, w, h) {
  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = 1;
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, w, h);
}

/** Particle budget, scaled to the surface (fewer on small screens). */
function budget(w, h, base) {
  return Math.round(base * clamp((w * h) / (1920 * 1080), 0.45, 1.25));
}

/* ------------------------------------------------------------------ idle */
/* A breathing gradient: two soft light pools that swell on a slow breath. */
const idle = {
  init(ctx, w, h) {
    this.w = w; this.h = h;
    this.motes = Array.from({ length: budget(w, h, 26) }, () => ({
      x: Math.random() * w, y: Math.random() * h, s: rand(0.3, 1), p: Math.random() * TAU,
    }));
  },
  draw(ctx, t, dt, env) {
    const { w, h } = this;
    clear(ctx, w, h);
    const breath = 0.5 + 0.5 * Math.sin((t * TAU) / 9);
    const m = Math.min(w, h);
    ctx.globalCompositeOperation = 'lighter';

    const cx = w * 0.5 + Math.sin(t * 0.031) * w * 0.05;
    const cy = h * 0.56 + Math.cos(t * 0.027) * h * 0.03;
    const r = m * (0.62 + 0.14 * breath + 0.03 * env.pulse);
    let g = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
    g.addColorStop(0, rgba(env.color, (0.3 + 0.2 * breath) * env.gain));
    g.addColorStop(0.45, rgba(shade(env.color, 0.6), (0.1 + 0.07 * breath) * env.gain));
    g.addColorStop(1, rgba(env.color, 0));
    ctx.globalAlpha = 1;
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);

    const bx = w * (0.5 + 0.22 * Math.sin(t * 0.043 + 1.3));
    const by = h * (0.42 + 0.12 * Math.cos(t * 0.037));
    const br = m * (0.45 + 0.1 * (1 - breath));
    g = ctx.createRadialGradient(bx, by, 0, bx, by, br);
    g.addColorStop(0, rgba(env.color2, 0.14 * env.gain));
    g.addColorStop(1, rgba(env.color2, 0));
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);

    for (const p of this.motes) {
      p.y -= dt * 6 * p.s;
      p.x += Math.sin(t * 0.2 + p.p) * dt * 3;
      if (p.y < -10) { p.y = h + 10; p.x = Math.random() * w; }
      const tw = 0.5 + 0.5 * Math.sin(t * 0.6 + p.p);
      dot(ctx, mix(env.color, env.color2, 0.5), p.x, p.y, 5 + 8 * p.s, (0.15 + 0.25 * tw) * p.s * env.gain);
    }
    ctx.globalAlpha = 1;
  },
};

/* ------------------------------------------------------------------ fire */
/* Rising embers over a flickering bed of glow at the bottom edge. */
const fire = {
  init(ctx, w, h) {
    this.w = w; this.h = h;
    this.embers = Array.from({ length: budget(w, h, 150) }, () => this.spawn(true));
  },
  spawn(anywhere) {
    const { w, h } = this;
    const spread = (Math.random() + Math.random() + Math.random() - 1.5) / 1.5; // ~bell curve
    return {
      x: w * (0.5 + spread * 0.42),
      y: anywhere ? h * rand(0.25, 1.05) : h + rand(0, 30),
      vy: rand(45, 140),
      sway: rand(8, 26),
      f: rand(0.4, 1.4),
      p: Math.random() * TAU,
      life: anywhere ? Math.random() : 0,
      span: rand(4, 9),
      size: rand(4, 12),
    };
  },
  draw(ctx, t, dt, env) {
    const { w, h } = this;
    clear(ctx, w, h);
    const unit = h / 1080;
    const flicker = 0.82 + 0.1 * Math.sin(t * 7.3) + 0.08 * Math.sin(t * 13.1 + 1.7);
    const heat = (0.75 + 0.5 * env.energy) * env.gain;
    ctx.globalCompositeOperation = 'lighter';

    // the bed: a wide flattened glow, plus a hotter, smaller core
    ctx.save();
    ctx.translate(w / 2, h * 1.02);
    ctx.scale(1, 0.42);
    let r = w * 0.62;
    let g = ctx.createRadialGradient(0, 0, 0, 0, 0, r);
    g.addColorStop(0, rgba(env.color, 0.55 * flicker * heat * (1 + 0.2 * env.pulse)));
    g.addColorStop(0.5, rgba(shade(env.color, 0.5), 0.18 * flicker * heat));
    g.addColorStop(1, rgba(env.color, 0));
    ctx.fillStyle = g;
    ctx.fillRect(-r, -r, r * 2, r * 2);
    r = w * 0.3;
    g = ctx.createRadialGradient(0, 0, 0, 0, 0, r);
    g.addColorStop(0, rgba(env.color2, 0.4 * flicker * heat));
    g.addColorStop(1, rgba(env.color2, 0));
    ctx.fillStyle = g;
    ctx.fillRect(-r, -r, r * 2, r * 2);
    ctx.restore();

    const cool = shade(mix(env.color, [120, 10, 0], 0.5), 0.7);
    const lift = (0.7 + 0.6 * env.energy) * unit;
    for (let i = 0; i < this.embers.length; i++) {
      let e = this.embers[i];
      e.life += dt / e.span;
      if (e.life >= 1) { e = this.embers[i] = this.spawn(false); }
      e.y -= e.vy * lift * dt;
      const x = e.x + Math.sin(t * e.f + e.p) * e.sway * unit * (0.4 + e.life);
      const k = e.life;
      const color = k < 0.25 ? mix(env.color2, env.color, k / 0.25) : mix(env.color, cool, (k - 0.25) / 0.75);
      const blink = 0.75 + 0.25 * Math.sin(t * 9 + e.p * 3);
      const alpha = (1 - k) * blink * heat;
      dot(ctx, color, x, e.y, e.size * unit * (1.6 - k), alpha);
    }
    ctx.globalAlpha = 1;
  },
};

/* ------------------------------------------------------------------ ocean */
/* Layered sine swells under a faint moon glow, with glints on the horizon. */
const ocean = {
  init(ctx, w, h) {
    this.w = w; this.h = h;
    this.layers = Array.from({ length: 7 }, (_, i) => ({
      k1: rand(0.0035, 0.0055) * (1 - i * 0.06), k2: rand(0.008, 0.012), k3: rand(0.016, 0.024),
      s1: rand(0.18, 0.3) * (1 + i * 0.1), s2: rand(0.25, 0.45), s3: rand(0.5, 0.8),
      p: Math.random() * TAU,
    }));
    this.glints = Array.from({ length: 34 }, () => ({ d: Math.random(), p: Math.random() * TAU, f: rand(0.6, 2.2) }));
  },
  draw(ctx, t, dt, env) {
    const { w, h } = this;
    clear(ctx, w, h);
    const horizon = h * 0.48;
    const tm = t;
    const unit = h / 1080;

    ctx.globalCompositeOperation = 'lighter';
    const moon = ctx.createRadialGradient(w / 2, horizon, 0, w / 2, horizon, Math.max(w, h) * 0.55);
    moon.addColorStop(0, rgba(env.color2, 0.16 * env.gain));
    moon.addColorStop(0.4, rgba(env.color2, 0.04 * env.gain));
    moon.addColorStop(1, rgba(env.color2, 0));
    ctx.fillStyle = moon;
    ctx.fillRect(0, 0, w, h);

    ctx.globalCompositeOperation = 'source-over';

    const n = this.layers.length;
    const step = Math.max(8, w / 160);
    const swell = (0.85 + 0.45 * env.energy) * (1 + 0.08 * env.pulse);
    for (let i = 0; i < n; i++) {
      const L = this.layers[i];
      const depth = i / (n - 1); // 0 = far, 1 = near
      const base = horizon + h * (0.02 + Math.pow(depth, 1.25) * 0.5);
      const amp = h * (0.01 + 0.045 * depth) * swell;
      const crest = [];
      ctx.beginPath();
      ctx.moveTo(0, h);
      for (let x = 0; x <= w + step; x += step) {
        const y = base + amp * (
          0.62 * Math.sin(x * L.k1 + tm * L.s1 + L.p) +
          0.28 * Math.sin(x * L.k2 - tm * L.s2 + L.p * 2) +
          0.1 * Math.sin(x * L.k3 + tm * L.s3));
        ctx.lineTo(x, y);
        crest.push(x, y);
      }
      ctx.lineTo(w, h);
      ctx.closePath();
      const body = shade(mix(env.color2, env.color, 0.3 + depth * 0.7), (0.3 - depth * 0.2) * env.gain);
      const fill = ctx.createLinearGradient(0, base - amp, 0, h);
      fill.addColorStop(0, rgba(body, 1));
      fill.addColorStop(0.12, rgba(shade(body, 0.45), 1));
      fill.addColorStop(0.55, rgba(shade(body, 0.15), 1));
      fill.addColorStop(1, '#000');
      ctx.fillStyle = fill;
      ctx.fill();

      // a thin light line along the crest, brightest on far swells
      ctx.beginPath();
      for (let j = 0; j < crest.length; j += 2) {
        if (j === 0) ctx.moveTo(crest[j], crest[j + 1]); else ctx.lineTo(crest[j], crest[j + 1]);
      }
      ctx.strokeStyle = rgba(mix(env.color2, WHITE, 0.3), (0.38 - depth * 0.28) * env.gain);
      ctx.lineWidth = 1.2 + depth * 1.2;
      ctx.stroke();
    }

    ctx.globalCompositeOperation = 'lighter';
    // glints: a loose column of sparkles below the horizon, under the moon
    for (const g of this.glints) {
      const y = horizon + g.d * g.d * h * 0.3 + 6;
      const spread = 20 + g.d * w * 0.12;
      const x = w / 2 + Math.sin(tm * 0.3 + g.p * 5) * spread;
      const a = Math.max(0, Math.sin(tm * g.f + g.p)) ** 3 * 0.75 * (1 - g.d * 0.6) * env.gain;
      dot(ctx, env.color2, x, y, (5 + 6 * (1 - g.d)) * unit, a);
    }
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
  },
};

/* ------------------------------------------------------------------ forest */
/* Slanted shafts of light through a canopy, fireflies drifting below. */
const forest = {
  init(ctx, w, h) {
    this.w = w; this.h = h;
    this.shafts = Array.from({ length: 6 }, (_, i) => ({
      x: w * (0.08 + (i + rand(-0.25, 0.25)) / 6 * 0.9),
      top: rand(0.03, 0.07) * w,
      bottom: rand(0.12, 0.22) * w,
      skew: rand(0.1, 0.22) * w,
      p: Math.random() * TAU,
      f: rand(0.08, 0.18),
    }));
    this.flies = Array.from({ length: budget(w, h, 38) }, () => ({
      x: Math.random() * w, y: h * rand(0.35, 0.95), a: Math.random() * TAU,
      v: rand(10, 26), p: Math.random() * TAU, f: rand(0.35, 0.9), s: rand(0.6, 1.2),
    }));
  },
  draw(ctx, t, dt, env) {
    const { w, h } = this;
    clear(ctx, w, h);
    const unit = h / 1080;

    const floor = ctx.createLinearGradient(0, 0, 0, h);
    floor.addColorStop(0, 'rgba(0,0,0,0)');
    floor.addColorStop(0.6, rgba(shade(env.color, 0.1), 0.5 * env.gain));
    floor.addColorStop(1, rgba(shade(env.color, 0.22), 0.9 * env.gain));
    ctx.fillStyle = floor;
    ctx.fillRect(0, 0, w, h);

    ctx.globalCompositeOperation = 'lighter';
    const light = mix(env.color2, WHITE, 0.25);
    for (const s of this.shafts) {
      const a = (0.032 + 0.022 * Math.sin(t * s.f + s.p)) * env.gain * (0.9 + 0.3 * env.attention);
      const grad = ctx.createLinearGradient(0, 0, 0, h);
      grad.addColorStop(0, rgba(light, a));
      grad.addColorStop(0.7, rgba(light, a * 0.35));
      grad.addColorStop(1, rgba(light, 0));
      ctx.fillStyle = grad;
      // nested quads give the shaft a soft edge
      for (const k of [1, 0.8, 0.6, 0.4, 0.2]) {
        const tw = s.top * k, bw = s.bottom * k;
        ctx.beginPath();
        ctx.moveTo(s.x - tw / 2, 0);
        ctx.lineTo(s.x + tw / 2, 0);
        ctx.lineTo(s.x + s.skew + bw / 2, h);
        ctx.lineTo(s.x + s.skew - bw / 2, h);
        ctx.closePath();
        ctx.fill();
      }
    }

    for (const f of this.flies) {
      f.a += (Math.sin(t * 0.7 + f.p) * 0.9) * dt;
      f.x += Math.cos(f.a) * f.v * unit * dt;
      f.y += Math.sin(f.a) * f.v * 0.6 * unit * dt;
      if (f.x < -20) f.x = w + 20; else if (f.x > w + 20) f.x = -20;
      if (f.y < h * 0.3) f.a = Math.abs(f.a) % Math.PI; // turn back down
      if (f.y > h * 0.98) f.a = -Math.abs(f.a) % Math.PI;
      const blink = Math.pow(Math.max(0, Math.sin(t * f.f + f.p)), 3);
      const a = (0.08 + 0.85 * blink) * env.gain;
      dot(ctx, env.color2, f.x, f.y, 36 * f.s * unit, a * 0.5);
      dot(ctx, mix(env.color2, WHITE, 0.6), f.x, f.y, 8 * f.s * unit, a);
    }
    ctx.globalAlpha = 1;
  },
};

/* ------------------------------------------------------------------ cosmos */
/* A slowly turning star field over drifting nebula clouds. */
const cosmos = {
  init(ctx, w, h) {
    this.w = w; this.h = h;
    const reach = Math.hypot(w, h) * 0.55;
    this.stars = Array.from({ length: budget(w, h, 420) }, () => {
      const r = Math.sqrt(Math.random()) * reach;
      return { r, a: Math.random() * TAU, s: Math.pow(Math.random(), 3), p: Math.random() * TAU, f: rand(0.4, 1.8) };
    });
    this.nebulaKey = '';
    // clouds cluster along a diagonal band (a galactic arm), leaving black sky around it
    this.blobs = Array.from({ length: 16 }, () => {
      const along = Math.random();
      const off = (Math.random() - 0.5) * 0.28;
      return {
        x: 0.05 + along * 0.9 + off * 0.3, y: 0.78 - along * 0.56 + off,
        r: rand(0.06, 0.2), mix: Math.random(), a: rand(0.35, 0.9),
      };
    });
  },
  /** Render the clouds once at low resolution; scaled up they are naturally soft. */
  nebula(env) {
    const key = env.color.concat(env.color2).map((v) => Math.round(v / 16)).join(',');
    if (key === this.nebulaKey && this.cloud) return this.cloud;
    this.nebulaKey = key;
    const cw = 256, ch = Math.max(64, Math.round(256 * this.h / this.w));
    const c = this.cloud || document.createElement('canvas');
    c.width = cw; c.height = ch;
    const g = c.getContext('2d');
    g.clearRect(0, 0, cw, ch);
    g.globalCompositeOperation = 'lighter';
    for (const b of this.blobs) {
      const x = b.x * cw, y = b.y * ch, r = b.r * cw;
      const grad = g.createRadialGradient(x, y, 0, x, y, r);
      const col = mix(mix(env.color, WHITE, 0.15), env.color2, b.mix * 0.45);
      grad.addColorStop(0, rgba(col, b.a * 0.6));
      grad.addColorStop(0.5, rgba(shade(col, 0.6), b.a * 0.18));
      grad.addColorStop(1, rgba(col, 0));
      g.fillStyle = grad;
      g.fillRect(0, 0, cw, ch);
    }
    // fade the clouds out towards the canvas border so no edge shows when it turns
    const mask = g.createRadialGradient(cw / 2, ch / 2, 0, cw / 2, ch / 2, Math.max(cw, ch) / 2);
    mask.addColorStop(0, 'rgba(0,0,0,1)');
    mask.addColorStop(0.6, 'rgba(0,0,0,0.85)');
    mask.addColorStop(1, 'rgba(0,0,0,0)');
    g.globalCompositeOperation = 'destination-in';
    g.fillStyle = mask;
    g.fillRect(0, 0, cw, ch);
    this.cloud = c;
    return c;
  },
  draw(ctx, t, dt, env) {
    const { w, h } = this;
    clear(ctx, w, h);
    const tm = t;
    const cloud = this.nebula(env);
    ctx.globalCompositeOperation = 'lighter';
    ctx.imageSmoothingEnabled = true;
    const breath = 0.8 + 0.2 * Math.sin(tm * 0.12);
    for (let layer = 0; layer < 2; layer++) {
      const drift = layer ? -1 : 1;
      const scale = 1.5 + layer * 0.25;
      ctx.save();
      ctx.translate(w / 2 + Math.sin(tm * 0.013 * drift) * w * 0.06, h / 2 + Math.cos(tm * 0.011) * h * 0.05);
      ctx.rotate(tm * 0.004 * drift + layer * 2.1);
      ctx.globalAlpha = (layer ? 0.45 : 0.75) * breath * env.gain;
      ctx.drawImage(cloud, -w * scale / 2, -h * scale / 2, w * scale, h * scale);
      ctx.restore();
    }

    const cx = w * 0.5, cy = h * 0.5;
    const turn = tm * 0.006;
    const tint = mix(WHITE, env.color2, 0.25);
    ctx.globalCompositeOperation = 'source-over';
    for (const s of this.stars) {
      const x = cx + Math.cos(s.a + turn) * s.r;
      const y = cy + Math.sin(s.a + turn) * s.r * 0.8;
      if (x < -4 || x > w + 4 || y < -4 || y > h + 4) continue;
      const tw = 0.6 + 0.4 * Math.sin(t * s.f + s.p);
      const a = (0.25 + 0.75 * s.s) * tw * env.gain;
      const size = 1 + s.s * 1.8;
      ctx.globalAlpha = clamp(a);
      ctx.fillStyle = rgba(tint, 1);
      ctx.fillRect(x - size / 2, y - size / 2, size, size);
      if (s.s > 0.55) {
        ctx.globalCompositeOperation = 'lighter';
        dot(ctx, tint, x, y, 6 + 8 * s.s, a * 0.5);
        ctx.globalCompositeOperation = 'source-over';
      }
    }
    ctx.globalAlpha = 1;
  },
};

/* ------------------------------------------------------------------ heart */
/* Rings that ripple outward on every heartbeat (lub-dub) from a warm core. */
const heart = {
  init(ctx, w, h) {
    this.w = w; this.h = h;
    this.rings = [];
    this.lastBeat = null;
    this.pending = [];
  },
  draw(ctx, t, dt, env) {
    const { w, h } = this;
    clear(ctx, w, h);
    const m = Math.min(w, h);
    const cx = w / 2, cy = h / 2;

    if (this.lastBeat === null) this.lastBeat = env.beat;
    if (env.beat !== this.lastBeat) {
      this.lastBeat = env.beat;
      this.rings.push({ born: t, strength: 1 });
      this.pending.push(t + 0.2); // the softer second sound
    }
    while (this.pending.length && this.pending[0] <= t) {
      this.pending.shift();
      this.rings.push({ born: t, strength: 0.5 });
    }
    if (this.rings.length > 14) this.rings.splice(0, this.rings.length - 14);

    ctx.globalCompositeOperation = 'lighter';
    const core = m * (0.16 + 0.05 * env.pulse);
    const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, core * 2.6);
    g.addColorStop(0, rgba(mix(env.color, env.color2, 0.3), (0.45 + 0.35 * env.pulse) * env.gain));
    g.addColorStop(0.35, rgba(env.color, (0.16 + 0.14 * env.pulse) * env.gain));
    g.addColorStop(1, rgba(env.color, 0));
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);

    const life = 4.2;
    const speed = m * 0.16 * (0.8 + 0.4 * env.energy);
    this.rings = this.rings.filter((r) => t - r.born < life);
    for (const r of this.rings) {
      const age = (t - r.born) / life;
      const radius = core * 0.8 + (t - r.born) * speed;
      const fade = Math.pow(1 - age, 2) * r.strength * env.gain;
      const color = mix(env.color2, env.color, Math.min(1, age * 1.5));
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, TAU);
      ctx.strokeStyle = rgba(color, 0.16 * fade);
      ctx.lineWidth = m * 0.04 * (1 - age * 0.5);
      ctx.stroke();
      ctx.strokeStyle = rgba(mix(color, WHITE, 0.2), 0.65 * fade);
      ctx.lineWidth = Math.max(1.5, m * 0.006 * (1 - age));
      ctx.stroke();
    }
  },
};

export const SCENES = { idle, fire, ocean, forest, cosmos, heart };

/** The scene for `name`; anything unknown falls back to idle. */
export function sceneFor(name) {
  return Object.prototype.hasOwnProperty.call(SCENES, name) ? SCENES[name] : SCENES.idle;
}
