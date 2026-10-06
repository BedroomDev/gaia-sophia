/* Gaia Sophia — the live event feed (/heartbeat/stream), shared by every page. */

const RECONNECT_MIN_MS = 1000;
const RECONNECT_MAX_MS = 30000;

/**
 * Connect to the heartbeat stream and keep it alive (backoff 1-30 s).
 *
 * `onStatus(state, text)` hears 'connecting' | 'live' | 'down'. `on(type, fn)`
 * registers a handler for one event type; `fn` gets the parsed JSON payload
 * ({} when the event carries none). Handlers survive reconnects.
 */
export function connectFeed({ onStatus } = {}) {
  const handlers = new Map(); // type -> [fn]
  let source = null;
  let retryMs = RECONNECT_MIN_MS;
  let timer = null;
  let closed = false;

  const status = (state, text) => {
    if (typeof onStatus === 'function') onStatus(state, text);
  };

  function attach(type) {
    if (!source) return;
    source.addEventListener(type, (e) => {
      let data = {};
      try { data = (e.data ? JSON.parse(e.data) : {}) || {}; } catch (err) { return; }
      (handlers.get(type) || []).forEach((fn) => {
        try { fn(data); } catch (err) { console.error('feed handler failed for', type, err); }
      });
    });
  }

  function connect() {
    if (closed) return;
    status('connecting', 'connecting…');
    source = new EventSource('/heartbeat/stream');
    const current = source;

    current.addEventListener('open', () => {
      retryMs = RECONNECT_MIN_MS;
      status('live', 'live');
    });
    current.addEventListener('error', () => {
      current.close();
      if (closed) return;
      status('down', 'reconnecting in ' + Math.round(retryMs / 1000) + 's');
      timer = setTimeout(connect, retryMs);
      retryMs = Math.min(RECONNECT_MAX_MS, retryMs * 2);
    });
    handlers.forEach((_, type) => attach(type));
  }

  function on(type, fn) {
    if (!handlers.has(type)) {
      handlers.set(type, []);
      attach(type);
    }
    handlers.get(type).push(fn);
  }

  function close() {
    closed = true;
    clearTimeout(timer);
    if (source) source.close();
  }

  connect();
  return { on, close };
}
