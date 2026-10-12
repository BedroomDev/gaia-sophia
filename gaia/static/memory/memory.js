/* /memory — upload transcripts into Gaia's memory, watch the jobs, see what she remembers. */

const STATUS_URL = '/memory/status';
const UPLOAD_URL = '/memory/upload';
const JOBS_URL = '/memory/jobs';
const SESSIONS_URL = '/memory/sessions';
const DESCRIPT_URL = '/memory/descript';
const FOLDERS_URL = '/memory/descript/folders';
const RATE_LIMIT_PER_HOUR = 1000;
const POLL_ACTIVE_MS = 3000;
const POLL_IDLE_MS = 30000;
const MIB = 1024 * 1024;

const $ = (id) => document.getElementById(id);
const statusLine = $('status-line');
const uploadPanel = $('upload-panel');
const form = $('upload-form');
const dropzone = $('dropzone');
const fileInput = $('file-input');
const fileList = $('file-list');
const acceptedTypes = $('accepted-types');
const uploadButton = $('upload-button');
const progress = $('upload-progress');
const message = $('upload-message');
const jobsEl = $('jobs');
const memorySummary = $('memory-summary');
const inboxNote = $('inbox-note');
const memoryEl = $('memory');
const dashboardLink = $('dashboard-link');
const descriptStatus = $('descript-status');
const descriptSync = $('descript-sync');
const descriptMessage = $('descript-message');
const descriptEntries = $('descript-entries');
const descriptFolders = $('descript-folders');
const descriptFoldersHint = $('descript-folders-hint');
const descriptFolderTree = $('descript-folder-tree');
const descriptFoldersSave = $('descript-folders-save');
const descriptFoldersRefresh = $('descript-folders-refresh');
const descriptFoldersWhen = $('descript-folders-when');
const descriptProgress = $('descript-progress');
const descriptPhase = $('descript-phase');
const descriptCounts = $('descript-counts');
const descriptLastRound = $('descript-last-round');
const descriptNext = $('descript-next');
const descriptRate = $('descript-rate');

let status = null;
let files = [];
let uploading = false;
let folderRows = [];
let folderSelection = new Set();
let foldersLoaded = false;
let lastDescriptState = '';
let descriptPollTimer = null;
let descriptNextSync = '';
let descriptPollMinutes = 0;
let lastDescriptPollAt = 0;
let descriptRateLimit = null;
let jobStates = new Map();
let pollTimer = null;

// The key only gets us in; do not leave it in the address bar.
try {
  if (new URL(location.href).searchParams.has('key')) history.replaceState(null, '', '/memory');
} catch (_) { /* ignore */ }

/* ---------- helpers ---------- */

function formatBytes(n) {
  if (!Number.isFinite(n)) return '';
  if (n < 1024) return `${n} B`;
  if (n < MIB) return `${(n / 1024).toFixed(1)} KiB`;
  return `${(n / MIB).toFixed(1)} MiB`;
}

function formatWhen(iso) {
  if (!iso) return '';
  const d = new Date(typeof iso === 'number' ? iso * 1000 : iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
}

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

function setMessage(text, isError = false) {
  message.textContent = text || '';
  message.classList.toggle('is-error', Boolean(isError));
}

function suffixOf(name) {
  const i = name.lastIndexOf('.');
  return i < 0 ? '' : name.slice(i).toLowerCase();
}

async function getJson(url) {
  const res = await fetch(url, { credentials: 'same-origin' });
  if (res.status === 401) throw new Error('Your link has expired — ask for a new one.');
  if (!res.ok) throw new Error(`${url} answered ${res.status}`);
  return res.json();
}

/* ---------- status ---------- */

function allowedSuffixes() {
  if (!status) return [];
  const list = [...(status.text_suffixes || [])];
  if (status.media) list.push(...(status.media_suffixes || []));
  return list.map((s) => s.toLowerCase());
}

function renderStatus() {
  if (!status) return;
  const passages = (status.knowledge && status.knowledge.chunks) || 0;
  const on = (v) => (v ? 'on' : 'off');
  statusLine.textContent = `She remembers ${passages} passages. Transcription: ${on(status.media)}. Summaries: ${on(status.distill)}.`;
  const types = allowedSuffixes().join(' ');
  acceptedTypes.textContent = `Accepted: ${types || 'none'} · up to ${status.max_file_mb} MiB each · up to ${status.max_files} files at a time.`;
  const off = status.enabled === false;
  uploadPanel.classList.toggle('is-disabled', off);
  if (off) {
    setMessage('Her memory is not available on this server.', true);
    uploadButton.disabled = true;
  } else {
    uploadButton.disabled = uploading || files.length === 0;
  }
}

async function loadStatus() {
  try {
    status = await getJson(STATUS_URL);
    renderStatus();
  } catch (err) {
    statusLine.textContent = err.message;
  }
}

/* ---------- files ---------- */

function renderFiles() {
  fileList.replaceChildren();
  files.forEach((file, i) => {
    const li = el('li');
    li.append(el('span', file.name, 'name'), el('span', formatBytes(file.size), 'size'));
    const remove = el('button', 'Remove', 'small');
    remove.type = 'button';
    remove.addEventListener('click', () => {
      files.splice(i, 1);
      renderFiles();
    });
    li.append(remove);
    fileList.append(li);
  });
  uploadButton.disabled = uploading || files.length === 0 || (status && status.enabled === false);
}

function addFiles(incoming) {
  const rejected = [];
  const allowed = allowedSuffixes();
  const maxBytes = status ? status.max_file_mb * MIB : Infinity;
  const maxFiles = status ? status.max_files : Infinity;
  for (const file of incoming) {
    if (status && !allowed.includes(suffixOf(file.name))) {
      rejected.push(`${file.name}: file type not accepted`);
    } else if (file.size > maxBytes) {
      rejected.push(`${file.name}: larger than ${status.max_file_mb} MiB`);
    } else if (files.length >= maxFiles) {
      rejected.push(`${file.name}: no more than ${maxFiles} files at a time`);
    } else if (files.some((f) => f.name === file.name && f.size === file.size)) {
      rejected.push(`${file.name}: already in the list`);
    } else {
      files.push(file);
    }
  }
  renderFiles();
  setMessage(rejected.length ? `Not added:\n${rejected.join('\n')}` : '', rejected.length > 0);
}

dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener('change', () => {
  addFiles([...fileInput.files]);
  fileInput.value = '';
});
dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropzone.classList.add('is-over');
});
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('is-over'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('is-over');
  if (e.dataTransfer && e.dataTransfer.files) addFiles([...e.dataTransfer.files]);
});
// A file dropped beside the zone should not navigate away from the page.
window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('drop', (e) => e.preventDefault());

/* ---------- upload ---------- */

function setUploading(on) {
  uploading = on;
  progress.hidden = !on;
  if (!on) progress.value = 0;
  uploadButton.disabled = on || files.length === 0 || (status && status.enabled === false);
}

function detailOf(xhr) {
  try {
    const body = JSON.parse(xhr.responseText);
    const d = body && body.detail;
    if (typeof d === 'string') return d;
    if (Array.isArray(d)) return d.map((x) => (x && x.msg) || String(x)).join('; ');
  } catch (_) { /* not JSON */ }
  return `The server answered ${xhr.status}.`;
}

form.addEventListener('submit', (e) => {
  e.preventDefault();
  if (uploading || files.length === 0) return;
  if (!form.reportValidity()) return;

  const data = new FormData();
  for (const key of ['event', 'date', 'location', 'speakers', 'language', 'session']) {
    data.append(key, form.elements[key].value);
  }
  for (const file of files) data.append('files', file, file.name);

  const xhr = new XMLHttpRequest();
  xhr.open('POST', UPLOAD_URL);
  xhr.withCredentials = true;
  xhr.upload.onprogress = (ev) => {
    if (ev.lengthComputable) progress.value = Math.round((ev.loaded / ev.total) * 100);
  };
  xhr.onload = () => {
    setUploading(false);
    if (xhr.status === 200) {
      let body = {};
      try { body = JSON.parse(xhr.responseText); } catch (_) { /* ignore */ }
      const rejected = Array.isArray(body.rejected) ? body.rejected : [];
      let text = 'Sent. She is reading…';
      if (rejected.length) {
        text += `\nNot accepted:\n${rejected.map((r) => `${r.name}: ${r.reason}`).join('\n')}`;
      }
      setMessage(text, false);
      files = [];
      renderFiles();
      loadJobs();
    } else if (xhr.status === 401) {
      setMessage('Your link has expired — ask for a new one.', true);
    } else {
      setMessage(detailOf(xhr), true);
    }
  };
  xhr.onerror = () => {
    setUploading(false);
    setMessage('The upload did not go through. Check your connection and try again.', true);
  };
  xhr.onabort = xhr.onerror;
  setMessage('');
  setUploading(true);
  xhr.send(data);
});

/* ---------- jobs ---------- */

function resultText(job) {
  const parts = [];
  const r = job.result || {};
  if (r.ingest) {
    const i = r.ingest;
    parts.push(`added ${i.added ?? 0}, updated ${i.updated ?? 0}, ${i.chunks ?? i.passages ?? 0} passages`);
  }
  if (r.prep) {
    const p = r.prep;
    parts.push(`converted ${p.converted ?? 0}, duplicates ${p.duplicates ?? 0}, failed ${p.failed ?? 0}`);
  }
  return parts.join(' · ');
}

function renderJob(job) {
  const li = el('li', null, 'job');
  li.id = 'job-' + job.id;
  li.dataset.state = job.state || '';

  const head = el('div', null, 'job-head');
  head.append(
    el('span', (job.event || (job.meta && job.meta.event)) || 'Untitled', 'job-event'),
    el('span', formatWhen(job.created), 'job-when'),
    el('span', job.state || '', 'badge'),
  );
  li.append(head);

  if (job.step) li.append(el('p', job.step, 'job-step'));

  if (Array.isArray(job.files) && job.files.length) {
    const ul = el('ul', null, 'job-files');
    let dupCount = 0;
    for (const f of job.files) {
      const parts = [f.name];
      if (f.size !== undefined) parts.push(formatBytes(f.size));
      if (f.action) parts.push(f.action);
      const item = el('li', parts.join(' · '));
      if (f.error) item.append(el('span', ` — ${f.error}`, 'err'));
      if (f.action === 'skipped-duplicate') {
        dupCount += 1;
        item.append(el('span', ' — already in her memory as ' + f.output + ', not imported again', 'dup'));
      }
      ul.append(item);
    }
    li.append(ul);
    if (dupCount) {
      li.append(el('p', `${dupCount} file(s) were already in her memory and were not imported again.`, 'job-warning'));
    }
  }

  const res = resultText(job);
  if (res) li.append(el('p', res, 'job-result'));
  if (job.error) li.append(el('p', job.error, 'job-error'));

  if (job.state === 'failed' || job.state === 'aborted') {
    const retry = el('button', 'Retry', 'small retry');
    retry.type = 'button';
    retry.addEventListener('click', () => retryJob(job.id, retry));
    li.append(retry);
  }

  if (Array.isArray(job.log) && job.log.length) {
    const details = el('details');
    details.append(el('summary', 'Log'), el('pre', job.log.join('\n')));
    li.append(details);
  }
  return li;
}

async function retryJob(id, button) {
  button.disabled = true;
  try {
    const res = await fetch(`${JOBS_URL}/${encodeURIComponent(id)}/retry`, {
      method: 'POST',
      credentials: 'same-origin',
    });
    if (res.status === 401) throw new Error('Your link has expired — ask for a new one.');
    if (!res.ok) throw new Error(`Retry did not work (${res.status}).`);
    setMessage('Trying again. She is reading…');
    await loadJobs();
  } catch (err) {
    setMessage(err.message, true);
    button.disabled = false;
  }
}

function schedulePoll(active) {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(loadJobs, active ? POLL_ACTIVE_MS : POLL_IDLE_MS);
}

async function loadJobs() {
  let active = false;
  try {
    const body = await getJson(JOBS_URL);
    const jobs = Array.isArray(body.jobs) ? body.jobs : [];
    jobsEl.replaceChildren(...jobs.map(renderJob));
    let finished = false;
    const next = new Map();
    for (const job of jobs) {
      next.set(job.id, job.state);
      if (job.state === 'queued' || job.state === 'running') active = true;
      if (job.state === 'done' && jobStates.has(job.id) && jobStates.get(job.id) !== 'done') finished = true;
    }
    jobStates = next;
    if (finished) {
      loadSessions();
      loadStatus();
    }
  } catch (err) {
    jobsEl.replaceChildren(el('li', err.message, 'job-error'));
  }
  loadDescript();
  schedulePoll(active);
}

/* ---------- descript ---------- */

function setDescriptMessage(text, isError = false) {
  descriptMessage.textContent = text || '';
  descriptMessage.classList.toggle('is-error', Boolean(isError));
}

function renderDescriptEntry(entry) {
  const li = el('li', null, 'entry');
  li.dataset.state = entry.state || '';

  const name = `${entry.project}${entry.composition && entry.composition !== entry.project ? ' — ' + entry.composition : ''}`;
  const head = el('div', null, 'job-head');
  head.append(
    el('span', name, 'job-event'),
    el('span', entry.folder_path || '', 'job-when'),
    el('span', entry.state || '', 'badge'),
  );
  li.append(head);

  li.append(el('p', `${entry.event || ''} · ${entry.words ?? 0} words`, 'job-step'));
  if (entry.reason) li.append(el('p', entry.reason, 'job-result'));
  if (entry.duplicate_of) {
    li.append(el('p', `duplicate of ${entry.duplicate_of} (${Math.round((entry.score || 0) * 100)} %) — not imported`, 'job-result'));
  }
  const shared = Array.isArray(entry.shares_media_with) ? entry.shares_media_with : [];
  if (shared.length) li.append(el('p', `shares media with ${shared.length} other project(s)`, 'job-step'));

  if (entry.job_id) {
    const link = el('a', 'job');
    link.href = '#job-' + entry.job_id;
    li.append(link);
  }

  if (entry.state === 'duplicate' || entry.state === 'skipped') {
    const force = el('button', 'Import anyway', 'small');
    force.type = 'button';
    force.addEventListener('click', () => forceEntry(entry, force));
    li.append(force);
  }
  return li;
}

async function forceEntry(entry, button) {
  button.disabled = true;
  try {
    const res = await fetch(`${DESCRIPT_URL}/force`, {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_id: entry.project_id, composition_id: entry.composition_id }),
    });
    if (res.status === 401) throw new Error('Your link has expired — ask for a new one.');
    if (!res.ok) throw new Error(await descriptDetail(res, `Import did not work (${res.status}).`));
    setDescriptMessage('Importing anyway…');
    await loadJobs();
  } catch (err) {
    setDescriptMessage(err.message, true);
    button.disabled = false;
  }
}

async function descriptDetail(res, fallback) {
  try {
    const body = await res.json();
    if (body && typeof body.detail === 'string') return body.detail;
  } catch (_) { /* not JSON */ }
  return fallback;
}

function phaseText(p) {
  switch (p.phase) {
    case 'listing': return 'listing the drive';
    case 'scanning': return 'checking what changed';
    case 'reading':
      return `reading ${p.project}${p.composition && p.composition !== p.project ? ' — ' + p.composition : ''}`;
    case 'submitting': return `handing ${p.files} file${p.files === 1 ? '' : 's'} to the pipeline`;
    default: return p.phase || '';
  }
}

function renderProgress(d) {
  const p = d.state === 'syncing' ? d.progress : null;
  descriptProgress.hidden = !p;
  if (!p) return;
  descriptPhase.textContent = phaseText(p);
  descriptCounts.textContent =
    `${p.exported ?? 0} of ${p.max ?? 0} exported this round · seen ${p.seen ?? 0} · unchanged ${p.unchanged ?? 0} · ` +
    `skipped ${p.skipped ?? 0} · duplicates ${p.duplicates ?? 0} · errors ${p.errors ?? 0} · ` +
    `${p.calls ?? 0} calls (limit ${descriptRateLimit?.window_limit ?? '~11'}/min, ${RATE_LIMIT_PER_HOUR}/h)`;
}

function renderLastRound(r) {
  descriptLastRound.hidden = !r;
  if (!r) return;
  descriptLastRound.replaceChildren();
  const text =
    `Last round ${formatWhen(r.finished) || formatWhen(r.started)} (${Number(r.duration_s ?? 0).toFixed(1)} s): ` +
    `seen ${r.seen ?? 0}, exported ${r.exported ?? 0}, queued ${r.queued ?? 0}, skipped ${r.skipped ?? 0}, ` +
    `duplicates ${r.duplicates ?? 0}, errors ${(r.errors || []).length}` +
    (r.waiting ? ' — waiting for a folder selection' : '');
  descriptLastRound.append(text);
  for (const id of r.jobs || []) {
    const a = el('a', 'job');
    a.href = '#job-' + id;
    descriptLastRound.append(' ', a);
  }
  if (r.errors && r.errors.length) {
    descriptLastRound.append(el('span', ' — ' + r.errors.join('; '), 'err'));
  }
}

function mmss(ms) {
  const m = Math.floor(ms / 60000);
  const s = Math.floor((ms % 60000) / 1000);
  return `${m}:${String(s).padStart(2, '0')}`;
}

function rateLimited() {
  return Boolean(descriptRateLimit && descriptRateLimit.limited);
}

// The rate line: while Descript makes her wait, the countdown to the retry
// (it replaces "next look in"); otherwise only the calls of the last hour.
function renderRate() {
  const r = descriptRateLimit;
  const limit = (r && r.limit_per_hour) || RATE_LIMIT_PER_HOUR;
  const parts = [];
  if (rateLimited()) {
    const ms = r.retry_at ? Date.parse(r.retry_at) - Date.now() : NaN;
    if (!Number.isNaN(ms) && ms <= 0 && Date.now() - lastDescriptPollAt >= POLL_ACTIVE_MS) loadDescript();
    parts.push(
      Number.isNaN(ms) || ms <= 0
        ? 'Descript asked us to slow down · retrying any moment'
        : `Descript asked us to slow down · retrying in ${mmss(ms)}`,
    );
    if (r.consumed != null && r.remaining != null) {
      parts.push(`${r.consumed} used, ${r.remaining} left in this window (limit ${r.window_limit ?? '~11'}/min, ${limit}/h)`);
    } else if (r.remaining != null) {
      parts.push(`${r.remaining} left in this window (limit ${r.window_limit ?? '~11'}/min, ${limit}/h)`);
    }
  }
  if (r && r.calls_last_hour > 0) parts.push(`${r.calls_last_hour} calls in the last hour (limit ${limit})`);
  descriptRate.hidden = parts.length === 0;
  descriptRate.classList.toggle('is-limited', rateLimited());
  descriptRate.textContent = parts.join(' · ');
}

function renderCountdown() {
  renderRate();
  if (lastDescriptState === 'syncing' || rateLimited() || !(descriptPollMinutes > 0)) {
    descriptNext.textContent = '';
    return;
  }
  const ms = descriptNextSync ? Date.parse(descriptNextSync) - Date.now() : NaN;
  if (!descriptNextSync || ms <= 0) {
    // A round is due or about to start: look every 3 s until it shows up.
    if (Date.now() - lastDescriptPollAt >= POLL_ACTIVE_MS) loadDescript();
  }
  if (Number.isNaN(ms)) {
    descriptNext.textContent = '';
  } else if (ms <= 0) {
    descriptNext.textContent = 'next look any moment';
  } else {
    descriptNext.textContent = `next look in ${mmss(ms)}`;
  }
}

async function loadDescript() {
  clearTimeout(descriptPollTimer);
  lastDescriptPollAt = Date.now();
  try {
    const d = await getJson(DESCRIPT_URL);
    if (!d.configured) {
      descriptStatus.textContent = 'Descript: not configured (set GAIA_DESCRIPT_API_KEY on the server).';
      descriptSync.hidden = true;
      descriptFolders.hidden = true;
      descriptProgress.hidden = true;
      descriptLastRound.hidden = true;
      descriptRateLimit = null;
      descriptRate.hidden = true;
      descriptNext.textContent = '';
      descriptEntries.replaceChildren();
      return;
    }
    descriptFolders.hidden = false;
    const c = d.counts || {};
    descriptStatus.textContent =
      `Descript: connected to ${d.drive} · ${d.state} · last sync ${formatWhen(d.last_sync) || 'never'} · ` +
      `${c.synced ?? 0} compositions in her memory, ${c.queued ?? 0} on their way, ${c.duplicate ?? 0} duplicates skipped` +
      (d.waiting ? ' · waiting for a folder selection' : '');
    if (d.selection_made === false && !descriptFolders.open) descriptFolders.open = true;
    const wasSyncing = lastDescriptState === 'syncing';
    lastDescriptState = d.state;
    descriptNextSync = d.next_sync || '';
    descriptPollMinutes = Number(d.poll_minutes) || 0;
    descriptRateLimit = d.rate_limit || null;
    renderProgress(d);
    renderLastRound(d.last_round);
    renderCountdown();
    descriptSync.hidden = false;
    descriptSync.disabled = d.state === 'syncing';
    descriptSync.textContent = d.state === 'syncing' ? 'Syncing…' : 'Sync now';
    if (wasSyncing && d.state !== 'syncing') {
      loadJobs();
      if (descriptFolders.open) loadFolders();
    }
    if (d.last_error) setDescriptMessage(d.last_error, true);
    const entries = Array.isArray(d.entries) ? d.entries.slice(0, 20) : [];
    descriptEntries.replaceChildren(...entries.map(renderDescriptEntry));
    if (d.state === 'syncing') descriptPollTimer = setTimeout(loadDescript, POLL_ACTIVE_MS);
  } catch (err) {
    descriptProgress.hidden = true;
    descriptStatus.textContent = err.message;
  }
}

descriptSync.addEventListener('click', async () => {
  descriptSync.disabled = true;
  try {
    const res = await fetch(`${DESCRIPT_URL}/sync`, { method: 'POST', credentials: 'same-origin' });
    if (res.status === 409) {
      setDescriptMessage('A sync is already running.', true);
    } else if (res.status === 401) {
      setDescriptMessage('Your link has expired — ask for a new one.', true);
    } else if (!res.ok) {
      setDescriptMessage(await descriptDetail(res, `Sync did not start (${res.status}).`), true);
    } else {
      setDescriptMessage('Looking at the drive…');
      await loadDescript();
      await loadJobs();
    }
  } catch (err) {
    setDescriptMessage(err.message, true);
  }
  descriptSync.disabled = lastDescriptState === 'syncing';
});

/* ---------- descript folders ---------- */

function ancestorsOf(path) {
  if (!path) return [];
  const parts = path.split('/');
  const out = [''];
  for (let i = 1; i < parts.length; i += 1) out.push(parts.slice(0, i).join('/'));
  return out;
}

function isInherited(path) {
  return ancestorsOf(path).some((a) => folderSelection.has(a));
}

function folderCountsText(row) {
  const c = row.counts || {};
  const parts = [`${row.projects} projects`];
  if (c.synced > 0) parts.push(`${c.synced} in her memory`);
  if (c.queued > 0) parts.push(`${c.queued} on their way`);
  if (c.skipped > 0) parts.push(`${c.skipped} skipped`);
  if (c.duplicate > 0) parts.push(`${c.duplicate} duplicates`);
  const failed = (c.failed || 0) + (c.error || 0);
  if (failed > 0) parts.push(`${failed} failed`);
  if (row.pending > 0) parts.push(`${row.pending} to go`);
  return parts.join(' \u00b7 ');
}

function renderFolderTree() {
  descriptFolderTree.replaceChildren(...folderRows.map((row) => {
    const inherited = isInherited(row.path);
    const li = el('li', null, 'folder-row');
    li.style.setProperty('--depth', row.depth);
    li.classList.toggle('is-inherited', inherited);

    const label = el('label');
    label.title = row.path || '(drive root)';
    const box = el('input');
    box.type = 'checkbox';
    box.checked = folderSelection.has(row.path) || inherited;
    box.disabled = inherited;
    box.dataset.path = row.path;
    box.addEventListener('change', () => {
      if (box.checked) folderSelection.add(row.path);
      else folderSelection.delete(row.path);
      renderFolderTree();
    });
    label.append(box, el('span', row.name, 'folder-name'));
    li.append(label, el('span', folderCountsText(row), 'folder-counts'));
    return li;
  }));
}

function applyFolders(body) {
  folderRows = body.folders || [];
  folderSelection = new Set(body.watched || []);
  if (body.selection_made === false) {
    descriptFoldersHint.textContent = 'Choose the folders she should read, then save.' +
      (body.waiting === false ? ' Until then she reads the folders from the server setting.' : '');
    descriptFoldersHint.hidden = false;
  } else {
    descriptFoldersHint.hidden = true;
  }
  descriptFoldersWhen.textContent = `Folders as of ${formatWhen(body.refreshed_at) || 'never'}`;
  renderFolderTree();
  foldersLoaded = true;
}

async function loadFolders() {
  try {
    applyFolders(await getJson(FOLDERS_URL));
  } catch (err) {
    setDescriptMessage(err.message, true);
  }
}

async function saveFolders() {
  descriptFoldersSave.disabled = true;
  try {
    const res = await fetch(FOLDERS_URL, {
      method: 'PUT',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ watched: [...folderSelection] }),
    });
    if (res.status === 401) throw new Error('Your link has expired \u2014 ask for a new one.');
    if (!res.ok) throw new Error(await descriptDetail(res, `Saving did not work (${res.status}).`));
    applyFolders(await res.json());
    setDescriptMessage('Saved. She reads these folders from now on \u2014 looking at the drive\u2026');
    loadJobs();
  } catch (err) {
    setDescriptMessage(err.message, true);
  } finally {
    descriptFoldersSave.disabled = false;
  }
}

async function refreshFolders() {
  descriptFoldersRefresh.disabled = true;
  try {
    const res = await fetch(`${FOLDERS_URL}/refresh`, { method: 'POST', credentials: 'same-origin' });
    if (res.status === 409) throw new Error('A sync is already running.');
    if (res.status === 401) throw new Error('Your link has expired \u2014 ask for a new one.');
    if (!res.ok) throw new Error(await descriptDetail(res, `Refresh did not work (${res.status}).`));
    applyFolders(await res.json());
    setDescriptMessage('Folders refreshed.');
  } catch (err) {
    setDescriptMessage(err.message, true);
  } finally {
    descriptFoldersRefresh.disabled = false;
  }
}

descriptFoldersSave.addEventListener('click', saveFolders);
descriptFoldersRefresh.addEventListener('click', refreshFolders);
descriptFolders.addEventListener('toggle', () => {
  if (descriptFolders.open && !foldersLoaded) loadFolders();
});

/* ---------- memory ---------- */

function renderSessions(body) {
  const sessions = Array.isArray(body.sessions) ? body.sessions : [];
  const events = Array.isArray(body.events) ? body.events : [];
  const t = body.totals || {};
  memorySummary.textContent =
    `${t.sessions ?? sessions.length} sessions in ${events.length} events, ${t.words ?? 0} words, ${t.chunks ?? 0} passages`;

  const pending = Array.isArray(body.pending) ? body.pending : [];
  inboxNote.hidden = pending.length === 0;
  inboxNote.textContent = `${pending.length} files waiting in the inbox`;

  const groups = new Map();
  for (const s of sessions) {
    const key = s.event || 'Unsorted';
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(s);
  }

  const blocks = [];
  for (const [name, list] of groups) {
    const block = el('div');
    const h3 = el('h3', name);
    h3.append(el('span', ` · ${list.length}`, 'count'));
    block.append(h3);

    const table = el('table');
    const headRow = el('tr');
    [['Title', ''], ['Date', ''], ['Words', 'num'], ['Chunks', 'num'], ['Summary', '']].forEach(([label, cls]) => {
      headRow.append(el('th', label, cls));
    });
    table.append(el('thead')).append(headRow);
    const tbody = el('tbody');
    for (const s of list) {
      const tr = el('tr');
      tr.append(
        el('td', s.title || s.source, 'title'),
        el('td', s.date || ''),
        el('td', s.words ?? '', 'num'),
        el('td', s.chunks ?? '', 'num'),
        el('td', s.distilled ? '✓' : ''),
      );
      tbody.append(tr);
    }
    table.append(tbody);
    const wrap = el('div', null, 'table-wrap');
    wrap.append(table);
    block.append(wrap);
    blocks.push(block);
  }
  memoryEl.replaceChildren(...blocks);
}

async function loadSessions() {
  try {
    renderSessions(await getJson(SESSIONS_URL));
  } catch (err) {
    memorySummary.textContent = err.message;
  }
}

/* ---------- dashboard link ---------- */

async function checkDashboard() {
  try {
    const res = await fetch('/dashboard/config', { credentials: 'same-origin' });
    if (res.status === 200) dashboardLink.hidden = false;
  } catch (_) { /* stay hidden */ }
}

/* ---------- start ---------- */

setInterval(renderCountdown, 1000);
renderFiles();
loadStatus().then(renderFiles);
loadJobs();
loadSessions();
checkDashboard();
