/* Gaia Sophia — corner-pin for the projection stage.
 *
 * Four draggable corners define where the stage's corners land on screen; the
 * homography between the plain rectangle and those corners becomes a CSS
 * `matrix3d` on the stage container. The corners are stored as fractions of
 * the viewport in localStorage, so they survive reloads and resolution changes.
 */

const DEFAULT_CORNERS = [[0, 0], [1, 0], [1, 1], [0, 1]];
const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** Solve A·x = b (n×n) by Gaussian elimination with partial pivoting; null if singular. */
function solve(A, b) {
  const n = b.length;
  const M = A.map((row, i) => row.concat([b[i]]));
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    if (Math.abs(M[pivot][col]) < 1e-12) return null;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col] / M[col][col];
      if (f === 0) continue;
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  return M.map((row, i) => row[n] / row[i]);
}

/**
 * The projective transform mapping the four `src` points onto the four `dst`
 * points (each `[[x, y], …]`, same order), as a column-major 4×4 matrix ready
 * for CSS `matrix3d(...)`. Degenerate input yields the identity.
 */
export function homography(src, dst) {
  const A = [];
  const b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i];
    const [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
  }
  const h = solve(A, b);
  if (!h || h.some((v) => !Number.isFinite(v))) return IDENTITY.slice();
  const [a, bb, c, d, e, f, g, k] = h;
  return [a, d, 0, g, bb, e, 0, k, 0, 0, 1, 0, c, f, 0, 1].map((v) => (Object.is(v, -0) ? 0 : v));
}

function loadCorners(key) {
  try {
    const raw = JSON.parse(localStorage.getItem(key) || 'null');
    if (Array.isArray(raw) && raw.length === 4 && raw.every((p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite))) {
      return raw;
    }
  } catch (err) { /* storage blocked or garbage: fall back to the plain rectangle */ }
  return DEFAULT_CORNERS.map((p) => p.slice());
}

function saveCorners(key, corners) {
  try { localStorage.setItem(key, JSON.stringify(corners)); } catch (err) { /* ignore */ }
}

/**
 * Attach the corner-pin to `stage`; `layer` holds the drag handles (it must
 * not be inside the stage, or the handles would be warped too).
 */
export function createWarp(stage, layer, { storageKey = 'gaia.projection.warp' } = {}) {
  let corners = loadCorners(storageKey);
  let editing = false;
  let selected = 0;

  const handles = corners.map((_, i) => {
    const el = document.createElement('div');
    el.className = 'warp-handle';
    el.dataset.corner = String(i);
    layer.appendChild(el);
    el.addEventListener('pointerdown', (e) => {
      if (!editing) return;
      e.preventDefault();
      selected = i;
      el.setPointerCapture(e.pointerId);
      mark();
      const move = (ev) => {
        corners[i] = [
          Math.min(1.5, Math.max(-0.5, ev.clientX / window.innerWidth)),
          Math.min(1.5, Math.max(-0.5, ev.clientY / window.innerHeight)),
        ];
        apply();
      };
      const up = () => {
        el.removeEventListener('pointermove', move);
        el.removeEventListener('pointerup', up);
        el.removeEventListener('pointercancel', up);
        saveCorners(storageKey, corners);
      };
      el.addEventListener('pointermove', move);
      el.addEventListener('pointerup', up);
      el.addEventListener('pointercancel', up);
    });
    return el;
  });

  function mark() {
    handles.forEach((el, i) => el.classList.toggle('selected', i === selected));
  }

  function apply() {
    const w = window.innerWidth;
    const h = window.innerHeight;
    const src = [[0, 0], [w, 0], [w, h], [0, h]];
    const dst = corners.map(([x, y]) => [x * w, y * h]);
    const m = homography(src, dst);
    const plain = m.every((v, i) => Math.abs(v - IDENTITY[i]) < 1e-9);
    stage.style.transform = plain ? '' : `matrix3d(${m.join(',')})`;
    handles.forEach((el, i) => {
      el.style.left = dst[i][0] + 'px';
      el.style.top = dst[i][1] + 'px';
    });
  }

  function setEditing(on) {
    editing = Boolean(on);
    document.body.classList.toggle('warp-editing', editing);
    layer.hidden = !editing;
    mark();
  }

  function reset() {
    corners = DEFAULT_CORNERS.map((p) => p.slice());
    saveCorners(storageKey, corners);
    apply();
  }

  /** Arrow-key fine tuning of the selected corner (pixels). */
  function nudge(dx, dy) {
    if (!editing) return;
    const [x, y] = corners[selected];
    corners[selected] = [x + dx / window.innerWidth, y + dy / window.innerHeight];
    saveCorners(storageKey, corners);
    apply();
  }

  function select(i) {
    selected = ((i % 4) + 4) % 4;
    mark();
  }

  window.addEventListener('resize', apply);
  setEditing(false);
  apply();

  return {
    get editing() { return editing; },
    toggle() { setEditing(!editing); },
    setEditing,
    reset,
    nudge,
    select,
    selectNext() { select(selected + 1); },
    apply,
  };
}
