/* Gaia Sophia — text and image overlay for the projection.
 *
 * Everything that reaches the page from the feed is shown with `textContent`
 * (or as an <img> src); nothing is ever parsed as HTML.
 */

const THOUGHT_MS = 8000;      // a thought is on screen this long, fades included
const CAPTION_LINGER_MS = 4000; // captions stay this long after the reply ends
const CAPTION_LINES = 2;
const USER_MS = 6000;
const FADE_MS = 1200;          // keep in step with --fade in projection.css

/** Only same-origin static files or plain http(s) URLs (the server enforces its allowlist). */
function safeImageUrl(url) {
  if (typeof url !== 'string' || !url) return null;
  if (url.startsWith('/static/')) return url;
  try {
    const parsed = new URL(url, location.href);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:' ? parsed.href : null;
  } catch (err) {
    return null;
  }
}

const text = (v) => (typeof v === 'string' ? v.trim() : '');

/** Show `el` (fade in), then fade it out after `ms` unless shown again. */
function timedShow(el, ms, state) {
  clearTimeout(state.timer);
  el.classList.add('visible');
  if (ms > 0) state.timer = setTimeout(() => el.classList.remove('visible'), ms);
}

/**
 * Wire the overlay to the feed. `on(type, fn)` subscribes to an event type;
 * `root` holds the overlay elements (see index.html).
 */
export function attachOverlay(on, root, { captions = true, user = false } = {}) {
  const thoughtEl = root.querySelector('#thought');
  const captionsEl = root.querySelector('#captions');
  const userEl = root.querySelector('#user-line');
  const displayEl = root.querySelector('#display');
  const displayText = root.querySelector('#display-text');
  const displayImg = root.querySelector('#display-img');

  /* ---- thought: small, italic, fades away after 8 s */
  const thoughtState = {};
  on('thought', (d) => {
    const t = text(d.text);
    if (!t) return;
    const swap = () => {
      thoughtEl.textContent = t;
      timedShow(thoughtEl, THOUGHT_MS - FADE_MS, thoughtState);
    };
    if (thoughtEl.classList.contains('visible')) {
      thoughtEl.classList.remove('visible');
      clearTimeout(thoughtState.timer);
      thoughtState.timer = setTimeout(swap, FADE_MS);
    } else {
      swap();
    }
  });

  /* ---- captions: one line per spoken chunk, the last two stay readable */
  let captionTimer = null;
  let replyHasDeltas = false;

  function clearCaptions() {
    for (const line of Array.from(captionsEl.children)) retire(line);
  }

  function retire(line) {
    if (line.dataset.leaving) return;
    line.dataset.leaving = '1';
    line.classList.remove('visible');
    setTimeout(() => line.remove(), FADE_MS);
  }

  function addCaption(t) {
    clearTimeout(captionTimer);
    const line = document.createElement('div');
    line.className = 'caption-line';
    line.textContent = t;
    captionsEl.appendChild(line);
    const live = Array.from(captionsEl.children).filter((el) => !el.dataset.leaving);
    live.slice(0, Math.max(0, live.length - CAPTION_LINES)).forEach(retire);
    void line.offsetWidth; // commit the hidden state so the fade-in transition runs
    line.classList.add('visible');
    // a reply that stalls (or never sends its final event) still clears eventually
    captionTimer = setTimeout(clearCaptions, 20000);
  }

  if (captions) {
    on('agent_utterance_delta', (d) => {
      const t = text(d.text);
      if (!t) return;
      if (Number(d.index) === 0 || !replyHasDeltas) clearCaptions();
      replyHasDeltas = true;
      addCaption(t);
    });
    on('agent_utterance', (d) => {
      // Streaming replies were already captioned chunk by chunk; only a reply
      // that came without deltas (non-streaming mode) is shown here, once.
      if (!replyHasDeltas) {
        const t = text(d.text);
        if (t) { clearCaptions(); addCaption(t); }
      }
      replyHasDeltas = false;
      clearTimeout(captionTimer);
      captionTimer = setTimeout(clearCaptions, CAPTION_LINGER_MS);
    });
  }

  /* ---- what the visitor said (opt-in with ?user=1) */
  const userState = {};
  if (user) {
    on('user_utterance', (d) => {
      const t = text(d.text);
      if (!t) return;
      userEl.textContent = t;
      timedShow(userEl, USER_MS, userState);
    });
  }

  /* ---- display: Gaia shows a word, a line or an image, centred and large */
  const displayState = { id: null };
  function hideDisplay() {
    clearTimeout(displayState.timer);
    displayState.id = null;
    displayEl.classList.remove('visible');
    displayState.cleanup = setTimeout(() => {
      displayText.textContent = '';
      displayImg.hidden = true;
      displayImg.removeAttribute('src');
    }, FADE_MS);
  }

  on('display', (d) => {
    if (d.clear) {
      if (d.id == null || displayState.id == null || d.id === displayState.id) hideDisplay();
      return;
    }
    const t = text(d.text);
    const url = safeImageUrl(d.image_url);
    if (!t && !url) return;
    clearTimeout(displayState.cleanup);
    displayState.id = d.id == null ? null : d.id;
    displayText.textContent = t;
    displayText.hidden = !t;
    displayEl.classList.toggle('has-image', Boolean(url));
    if (url) {
      displayImg.hidden = false;
      displayImg.src = url;
    } else {
      displayImg.hidden = true;
      displayImg.removeAttribute('src');
    }
    const seconds = Number(d.seconds);
    const ms = Number.isFinite(seconds) && seconds > 0 ? seconds * 1000 : 8000;
    clearTimeout(displayState.timer);
    displayEl.classList.add('visible');
    displayState.timer = setTimeout(hideDisplay, ms);
  });
  displayImg.addEventListener('error', () => { displayImg.hidden = true; });

  return { clearCaptions, hideDisplay };
}
