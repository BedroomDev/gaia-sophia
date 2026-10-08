/* /talk — speak with Gaia from a browser: microphone -> the talk WebSocket as PCM16, her voice back the same way. */
import { connectFeed } from '/static/shared/feed.js';

const WS_PATH = '/talk/ws';
const STATUS_PATH = '/talk/status';
const WORKLET_URL = '/static/talk/mic-worklet.js';
const OUT_RATE = 16000; // PCM rate on the wire, both directions
const PLAY_LEAD_S = 0.12; // head start for the first chunk of a reply, absorbs network jitter
const PING_MS = 20000;
const STATUS_POLL_MS = 5000;
const CLEAR_AFTER_END_MS = 4000;

const STATE_TEXT = {
  off: 'tap to talk',
  connecting: 'connecting…',
  idle: 'ready',
  listening: 'listening',
  thinking: 'thinking…',
  speaking: 'speaking',
  busy: 'busy',
  error: 'not connected',
};

const button = document.getElementById('talk-button');
const stateText = document.getElementById('state-text');
const levelBar = document.getElementById('level-bar');
const messageEl = document.getElementById('message');
const youEl = document.getElementById('you');
const herEl = document.getElementById('her');
const thinkingEl = document.getElementById('thinking');

/* ------------------------------------------------------------- session state */
let ctx = null;
let stream = null;
let micSource = null;
let micNode = null;
let micSink = null;
let ws = null;
let pingTimer = null;
let statusTimer = null;
let live = false; // a session is running (connecting or connected)
let ending = null; // why the current session ends: 'stopped' | 'bye' | 'busy' | 'error'
let endState = 'off'; // body state to show once the session is torn down

/* Playback of her reply. */
const playing = new Set();
let accepting = false;
let playhead = 0;

/* ------------------------------------------------------------- ui helpers */
function setState(state) {
  document.body.dataset.state = state;
  stateText.textContent = STATE_TEXT[state] || state;
}

function showMessage(text) {
  messageEl.textContent = text || '';
  messageEl.hidden = !text;
}

function setButton(label, disabled) {
  button.textContent = label;
  button.disabled = Boolean(disabled);
}

function setLevel(level) {
  // Speech RMS rarely exceeds ~0.2, so the bar is scaled up to be readable.
  levelBar.style.setProperty('--level', String(Math.min(1, level * 5)));
}

/* ------------------------------------------------------------- server status */
/** Ask whether a browser conversation is possible now; poll while Gaia is occupied. */
async function checkStatus() {
  clearTimeout(statusTimer);
  if (live) return;
  let status;
  try {
    const res = await fetch(STATUS_PATH, { cache: 'no-store' });
    if (!res.ok) return; // the WebSocket will tell us what is wrong
    status = await res.json();
  } catch (err) {
    return;
  }
  if (live || !status) return;
  if (!status.enabled) {
    showMessage('Talking in the browser is switched off on this server.');
    setButton('Talk', true);
    return;
  }
  if (status.busy || status.dome_voice_active) {
    showMessage(status.dome_voice_active
      ? 'Gaia is listening in the room right now.'
      : 'Gaia is in a conversation right now.');
    setButton('Talk', true);
    statusTimer = setTimeout(checkStatus, STATUS_POLL_MS);
    return;
  }
  if (button.disabled) showMessage('');
  setButton('Talk', false);
}

/* ------------------------------------------------------------- audio */
/** Open the audio context and microphone; must start inside the click (iOS). */
async function openAudio() {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) throw Object.assign(new Error('no audio context'), { code: 'no-worklet' });
  ctx = new Ctx();
  unlockOutput(); // synchronously inside the click, before the first await (iOS)
  await ctx.resume();

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw Object.assign(new Error('no getUserMedia'), { code: 'no-worklet' });
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      video: false,
    });
  } catch (err) {
    throw Object.assign(err, { code: 'mic-refused' });
  }

  if (!ctx.audioWorklet || typeof AudioWorkletNode === 'undefined') {
    throw Object.assign(new Error('no AudioWorklet'), { code: 'no-worklet' });
  }
  try {
    await ctx.audioWorklet.addModule(WORKLET_URL);
  } catch (err) {
    throw Object.assign(err, { code: 'no-worklet' });
  }

  micNode = new AudioWorkletNode(ctx, 'gaia-mic', {
    numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
  });
  micNode.port.onmessage = (e) => {
    const { pcm, level } = e.data || {};
    setLevel(level || 0);
    if (ws && ws.readyState === WebSocket.OPEN && pcm) ws.send(pcm);
  };
  // Safari only runs worklets reliably when they reach the destination, so route through silence.
  micSink = ctx.createGain();
  micSink.gain.value = 0;
  micSource = ctx.createMediaStreamSource(stream);
  micSource.connect(micNode);
  micNode.connect(micSink);
  micSink.connect(ctx.destination);
}

/** Play one silent frame so iOS lets the context make sound later. */
function unlockOutput() {
  try {
    const src = ctx.createBufferSource();
    src.buffer = ctx.createBuffer(1, 1, ctx.sampleRate);
    src.connect(ctx.destination);
    src.start(0);
  } catch (err) { /* nothing to unlock */ }
}

function closeAudio() {
  stopPlayback();
  if (micNode) {
    micNode.port.onmessage = null;
    try { micNode.disconnect(); } catch (err) { /* already gone */ }
  }
  if (micSource) try { micSource.disconnect(); } catch (err) { /* already gone */ }
  if (micSink) try { micSink.disconnect(); } catch (err) { /* already gone */ }
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (ctx) ctx.close().catch(() => {});
  ctx = null;
  stream = null;
  micSource = null;
  micNode = null;
  micSink = null;
  setLevel(0);
}

/* ------------------------------------------------------------- playback */
/** Turn one PCM16 16 kHz chunk into a buffer at the context's rate and queue it gaplessly. */
function playChunk(data) {
  if (!accepting || !ctx) return;
  const pcm = new Int16Array(data, 0, data.byteLength >> 1);
  if (pcm.length === 0) return;
  const rate = ctx.sampleRate;
  const step = OUT_RATE / rate;
  const outLen = Math.max(1, Math.round(pcm.length * rate / OUT_RATE));
  const buffer = ctx.createBuffer(1, outLen, rate);
  const out = buffer.getChannelData(0);
  const last = pcm.length - 1;
  for (let j = 0; j < outLen; j++) {
    const pos = j * step;
    const i = Math.floor(pos);
    const a = pcm[Math.min(i, last)];
    const b = pcm[Math.min(i + 1, last)];
    out[j] = (a + (b - a) * (pos - i)) / 32768;
  }

  const node = ctx.createBufferSource();
  node.buffer = buffer;
  node.connect(ctx.destination);
  const at = Math.max(playhead, ctx.currentTime + 0.02);
  node.start(at);
  playhead = at + buffer.duration;
  playing.add(node);
  node.addEventListener('ended', () => playing.delete(node));
}

function stopPlayback() {
  accepting = false;
  playing.forEach((node) => {
    try { node.stop(); } catch (err) { /* never started */ }
  });
  playing.clear();
}

/* ------------------------------------------------------------- websocket */
function openSocket() {
  const url = (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + WS_PATH;
  ws = new WebSocket(url);
  ws.binaryType = 'arraybuffer';
  const socket = ws;

  socket.addEventListener('open', () => {
    pingTimer = setInterval(() => {
      if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'ping' }));
    }, PING_MS);
  });
  socket.addEventListener('message', (e) => {
    if (socket !== ws) return;
    if (typeof e.data === 'string') onControl(e.data);
    else playChunk(e.data);
  });
  socket.addEventListener('error', () => {
    if (socket === ws && !ending) ending = 'error';
  });
  socket.addEventListener('close', () => {
    if (socket !== ws) return;
    if (ending === 'error' || !ending) {
      showMessage('Connection lost.');
      endState = 'error';
    }
    teardown();
  });
}

function onControl(raw) {
  let msg;
  try { msg = JSON.parse(raw); } catch (err) { return; }
  if (!msg || typeof msg.type !== 'string') return;
  switch (msg.type) {
    case 'hello':
      setState(msg.state || 'idle');
      if (msg.tts === 'none') showMessage('She answers in text only on this server (no voice configured).');
      break;
    case 'state':
      if (msg.state) setState(msg.state);
      break;
    case 'audio_start':
      accepting = true;
      if (ctx) playhead = ctx.currentTime + PLAY_LEAD_S;
      break;
    case 'audio_end':
      accepting = false;
      break;
    case 'audio_stop':
      stopPlayback();
      break;
    case 'busy':
      ending = 'busy';
      endState = 'busy';
      showMessage(msg.message || 'Gaia cannot talk right now.');
      setButton('Talk', false);
      closeAudio();
      break;
    case 'bye':
      ending = ending || 'bye';
      if (msg.reason === 'stopped') showMessage('Conversation ended.');
      else if (msg.reason === 'server_shutdown') showMessage('Gaia is restarting.');
      else if (ending !== 'busy') showMessage('The conversation is over.');
      break;
    case 'error':
      showMessage(msg.message || 'Something went wrong.');
      break;
    case 'pong':
    default:
      break;
  }
}

/* ------------------------------------------------------------- session */
async function start() {
  live = true;
  ending = null;
  endState = 'off';
  clearTimeout(statusTimer);
  showMessage('');
  setState('connecting');
  setButton('Stop', true);
  try {
    await openAudio();
  } catch (err) {
    const code = err && err.code;
    showMessage(code === 'mic-refused'
      ? 'Microphone access was refused.'
      : 'This browser cannot capture audio here.');
    endState = 'error';
    teardown();
    return;
  }
  if (!live) return; // stopped while the microphone prompt was open
  openSocket();
  setButton('Stop', false);
}

function stop() {
  ending = 'stopped';
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'stop' }));
  showMessage('Conversation ended.');
  teardown();
}

/** Release everything this session holds; safe to call more than once. */
function teardown() {
  clearInterval(pingTimer);
  pingTimer = null;
  const socket = ws;
  ws = null;
  if (socket && socket.readyState <= WebSocket.OPEN) {
    try { socket.close(); } catch (err) { /* already closing */ }
  }
  closeAudio();
  live = false;
  setState(endState);
  setButton('Talk', false);
  if (endState === 'busy') checkStatus();
}

button.addEventListener('click', () => {
  if (live) stop();
  else start();
});

/* ------------------------------------------------------------- subtitles from the feed */
let clearTimer = null;

function holdSubtitles() {
  clearTimeout(clearTimer);
  clearTimer = null;
}

const feed = connectFeed({});
feed.on('user_utterance', (d) => {
  holdSubtitles();
  youEl.textContent = d.text || '';
});
feed.on('agent_utterance_delta', (d) => {
  holdSubtitles();
  const t = (d.text || '').trim();
  if (Number(d.index) === 0) herEl.textContent = '';
  if (t) herEl.textContent = herEl.textContent ? herEl.textContent + ' ' + t : t;
});
feed.on('agent_utterance', (d) => {
  holdSubtitles();
  herEl.textContent = (d.text || '') + (d.interrupted ? ' —' : '');
  thinkingEl.hidden = true;
});
feed.on('thinking', (d) => {
  thinkingEl.textContent = d.detail || '';
  thinkingEl.hidden = !d.detail;
});
feed.on('conversation_ended', () => {
  holdSubtitles();
  thinkingEl.hidden = true;
  clearTimer = setTimeout(() => {
    youEl.textContent = '';
    herEl.textContent = '';
  }, CLEAR_AFTER_END_MS);
});

/* ------------------------------------------------------------- iOS robustness */
/* Safari suspends the context on interruptions (calls, tab switches); a touch or return revives it. */
function reviveAudio() {
  if (ctx && ctx.state !== 'running') ctx.resume().catch(() => {});
}
document.addEventListener('visibilitychange', reviveAudio);
document.addEventListener('touchend', reviveAudio, { passive: true });

/* Keep the screen awake where the browser allows it (needs a visible page). */
let wakeLock = null;
async function keepAwake() {
  if (!('wakeLock' in navigator) || document.visibilityState !== 'visible') return;
  try { wakeLock = await navigator.wakeLock.request('screen'); } catch (err) { wakeLock = null; }
}
document.addEventListener('visibilitychange', keepAwake);
keepAwake();

setState('off');
checkStatus();
