import { inspectBrowserFile, processBrowserFile, applyManualRemovalToBuffer } from './engine.js?v=18';
import { TRANSLATIONS } from './i18n.js?v=18';
import { buildZipBlob } from './zip.js?v=18';
import { createHalftone3DSession, playHalftone3DReveal } from './halftone3d.js?v=18';

const isDesktop = () => Boolean(window.pywebview && window.pywebview.api);
const webSessionId = 's_' + Math.random().toString(36).slice(2, 10);

// Adaptive Multi-Core Web Worker Pool (Desktop up to 4 parallel cores, Mobile memory-safe 1-2 cores)
let workerPool = [];
let workerFailed = false;
let workerReqId = 1;
let idleCleanupTimer = null;
const workerPending = new Map();

function canUseWorker() {
  return !workerFailed && typeof Worker !== 'undefined' && typeof OffscreenCanvas !== 'undefined';
}

function isMobileDevice() {
  return /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '');
}

function computePoolSize(todoItems) {
  if (!canUseWorker() || todoItems.length <= 1) return 1;
  const cores = Math.max(2, Number(navigator.hardwareConcurrency || 4));
  const memGb = Number(navigator.deviceMemory || (isMobileDevice() ? 4 : 8));
  let maxMp = 0;
  for (const it of todoItems) {
    if (it.inspection && it.inspection.width && it.inspection.height) {
      const mp = (it.inspection.width * it.inspection.height) / 1e6;
      if (mp > maxMp) maxMp = mp;
    }
  }
  if (isMobileDevice() || memGb <= 3) {
    if (maxMp > 10 || memGb <= 2) return 1;
    return Math.min(2, todoItems.length);
  }
  if (maxMp > 16) return Math.min(2, todoItems.length);
  return Math.min(4, Math.max(2, Math.min(cores - 1, Math.ceil(cores * 0.75))), todoItems.length);
}

function terminateWorkerPool() {
  if (idleCleanupTimer) { clearTimeout(idleCleanupTimer); idleCleanupTimer = null; }
  for (const w of workerPool) {
    try { w.terminate(); } catch { /* ignore */ }
  }
  workerPool = [];
}

function schedulePoolIdleCleanup() {
  if (idleCleanupTimer) clearTimeout(idleCleanupTimer);
  idleCleanupTimer = setTimeout(() => {
    if (workerPending.size === 0 && !state.running) terminateWorkerPool();
  }, 15000);
}

function createPoolWorker() {
  const w = new Worker('./worker.js?v=18', { type: 'module' });
  w.onmessage = (e) => {
    const data = e.data || {};
    const job = workerPending.get(data.id);
    if (!job) return;
    if (data.kind === 'progress') {
      if (job.onProgress) job.onProgress(data.pct, data.stage);
      return;
    }
    workerPending.delete(data.id);
    if (data.ok) {
      const outputBlob = new Blob([data.outputBuffer], { type: data.outputMime });
      const afterThumbBlob = data.afterThumbBuffer ? new Blob([data.afterThumbBuffer], { type: 'image/jpeg' }) : null;
      job.resolve({ outputBlob, afterThumbBlob, report: data.report, manualResult: data.manualResult });
    } else {
      job.reject(new Error(data.error || 'Worker processing error'));
    }
    schedulePoolIdleCleanup();
  };
  w.onerror = () => {
    workerFailed = true;
    terminateWorkerPool();
    for (const [, job] of workerPending) job.reject(new Error('WORKER_UNAVAILABLE'));
    workerPending.clear();
  };
  return w;
}

function ensureWorkerPool(size) {
  if (!canUseWorker()) return [];
  if (idleCleanupTimer) { clearTimeout(idleCleanupTimer); idleCleanupTimer = null; }
  const target = Math.max(1, Math.min(4, size));
  while (workerPool.length < target) {
    try {
      workerPool.push(createPoolWorker());
    } catch {
      workerFailed = true;
      terminateWorkerPool();
      return [];
    }
  }
  return workerPool;
}

async function runOnWorker(worker, msg, transfer, onProgress = null) {
  const id = workerReqId++;
  return new Promise((resolve, reject) => {
    workerPending.set(id, { resolve, reject, onProgress });
    worker.postMessage({ id, ...msg }, transfer);
  });
}

async function processInBrowserOptimized(file, presetKey, options = {}, workerOverride = null, onProgress = null) {
  const worker = workerOverride || ensureWorkerPool(1)[0] || null;
  if (worker) {
    try {
      const buf = await file.arrayBuffer();
      return await runOnWorker(
        worker,
        { type: 'process', buffer: buf, filename: file.name, mimeType: file.type, presetKey, options },
        [buf],
        onProgress
      );
    } catch (err) {
      if (String(err && err.message) !== 'WORKER_UNAVAILABLE') throw err;
    }
  }
  return processBrowserFile(file, presetKey, options, onProgress);
}

async function manualRemoveInBrowser(blob, filename, clickX, clickY) {
  const mimeType = blob.type || 'image/png';
  const buf = await blob.arrayBuffer();
  const worker = ensureWorkerPool(1)[0] || null;
  if (worker) {
    try {
      return await runOnWorker(
        worker,
        { type: 'manual_remove', buffer: buf, filename, mimeType, clickX, clickY },
        [buf]
      );
    } catch (err) {
      if (String(err && err.message) !== 'WORKER_UNAVAILABLE') throw err;
    }
  }
  const raw = new Uint8Array(await blob.arrayBuffer());
  const { outputBytes, outputMime, manualResult } = await applyManualRemovalToBuffer(raw, filename, mimeType, clickX, clickY);
  return { outputBlob: new Blob([outputBytes], { type: outputMime }), manualResult };
}

function detectInitialLang() {
  const urlLang = new URLSearchParams(location.search).get('lang');
  if (urlLang === 'en' || urlLang === 'vi') return urlLang;
  try {
    const saved = localStorage.getItem('removelayer_lang');
    if (saved === 'en' || saved === 'vi') return saved;
  } catch { /* ignore */ }
  return 'vi';
}

const state = {
  lang: detectInitialLang(),
  runtime: 'browser',
  preset: 'deep', // Automatically uses strongest detail-preserving pipeline
  defaultOutputDir: '',
  outputDir: '',
  lastBatchDir: '',
  items: [],
  running: false,
  hasUnsavedDownloads: false,
  compareUrlsToRevoke: [],
  activeReveals: new Map(),
  undoSnapshot: null,
  undoTimer: null,
};

function cancelReveal(key) {
  const entry = state.activeReveals.get(key);
  if (entry) {
    if (typeof entry === 'function') entry();
    else if (typeof entry.destroy === 'function') entry.destroy();
    state.activeReveals.delete(key);
  }
}

function cancelAllReveals() {
  for (const entry of state.activeReveals.values()) {
    if (typeof entry === 'function') entry();
    else if (typeof entry.destroy === 'function') entry.destroy();
  }
  state.activeReveals.clear();
}

function t(key, ...args) {
  const dict = TRANSLATIONS[state.lang] || TRANSLATIONS.vi;
  const val = dict[key];
  return typeof val === 'function' ? val(...args) : (val ?? key);
}

function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function revokeItemUrls(items) {
  for (const it of items) {
    if (it.thumbUrl) URL.revokeObjectURL(it.thumbUrl);
    if (it.afterThumbUrl) URL.revokeObjectURL(it.afterThumbUrl);
  }
}

function clearUndoState(revokeSnapshot = true) {
  if (state.undoTimer) {
    clearTimeout(state.undoTimer);
    state.undoTimer = null;
  }
  if (revokeSnapshot && state.undoSnapshot) {
    revokeItemUrls(state.undoSnapshot);
    if (state.items.length === 0) terminateWorkerPool();
  }
  state.undoSnapshot = null;
  const bar = document.getElementById('undoBar');
  if (bar) bar.classList.remove('visible');
}

function applyLanguage() {
  document.documentElement.lang = state.lang;
  document.title = t('pageTitle');
  document.querySelectorAll('[data-i18n]').forEach(el => {
    const key = el.dataset.i18n;
    const dict = TRANSLATIONS[state.lang] || TRANSLATIONS.vi;
    if (typeof dict[key] === 'string') el.textContent = dict[key];
  });
  document.getElementById('headerLangLabel').textContent = state.lang === 'vi' ? 'VI' : 'EN';
  document.getElementById('footerLangLabel').textContent = t('langButton');
  document.querySelectorAll('a[data-legal-hash]').forEach(a => {
    const hash = a.dataset.legalHash || '';
    a.href = `./legal.html?lang=${state.lang}${hash ? '#' + hash : ''}`;
  });
  if (state.undoSnapshot) {
    document.getElementById('undoText').textContent = t('clearedUndoText', state.undoSnapshot.length);
  }
  renderWorkspace();
}

function toggleLanguage() {
  state.lang = state.lang === 'vi' ? 'en' : 'vi';
  try { localStorage.setItem('removelayer_lang', state.lang); } catch { /* ignore */ }
  applyLanguage();
}

document.getElementById('headerLangBtn').addEventListener('click', toggleLanguage);
document.getElementById('footerLangBtn').addEventListener('click', toggleLanguage);

// Runtime detection
async function detectRuntime() {
  const outBar = document.getElementById('localOutputBar');
  const outInput = document.getElementById('outputPath');
  const pickOutBtn = document.getElementById('pickOutBtn');
  const coreNotice = document.getElementById('coreNotice');

  if (isDesktop()) {
    state.runtime = 'desktop';
    const info = await window.pywebview.api.get_app_info();
    outBar.classList.add('visible');
    outInput.readOnly = true;
    pickOutBtn.style.display = 'inline-flex';
    if (info.capabilities && info.capabilities.tier === 'core') {
      coreNotice.textContent = info.capabilities.tier_label;
      coreNotice.classList.add('visible');
    }
    return;
  }

  const isLocalHost = location.hostname === '127.0.0.1' || location.hostname === 'localhost';
  if (isLocalHost) {
    try {
      const res = await fetch('/api/info', { cache: 'no-store' });
      if (res.ok && (res.headers.get('content-type') || '').includes('application/json')) {
        const info = await res.json();
        if (info && info.capabilities) {
          state.runtime = 'localhost';
          state.defaultOutputDir = info.default_output_dir || '';
          outBar.classList.add('visible');
          outInput.value = state.defaultOutputDir;
          if (info.capabilities.tier === 'core') {
            coreNotice.textContent = info.capabilities.tier_label;
            coreNotice.classList.add('visible');
          }
          return;
        }
      }
    } catch { /* static browser fallback */ }
  }

  state.runtime = 'browser';
}

// FAQ Accordion
document.querySelectorAll('.faq-q').forEach(btn => {
  const item = btn.closest('.faq-item');
  btn.setAttribute('aria-expanded', item.classList.contains('open') ? 'true' : 'false');
  btn.addEventListener('click', () => {
    const isOpen = item.classList.toggle('open');
    btn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
  });
});

// Compare Modal (full-res preview URLs live ONLY while open -> zero memory leak)
const compareModal = document.getElementById('compareModal');
function closeCompareModal() {
  cancelReveal('compare');
  compareModal.classList.remove('open');
  document.getElementById('compareBody').innerHTML = '';
  for (const u of state.compareUrlsToRevoke) URL.revokeObjectURL(u);
  state.compareUrlsToRevoke = [];
}
document.getElementById('closeCompareBtn').addEventListener('click', closeCompareModal);
compareModal.addEventListener('click', (e) => { if (e.target === compareModal) closeCompareModal(); });
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && compareModal.classList.contains('open')) closeCompareModal();
});

function openCompareModal(item) {
  let beforeSrc = null;
  let afterSrc = null;
  state.compareUrlsToRevoke = [];

  if (item.file) {
    beforeSrc = URL.createObjectURL(item.file);
    state.compareUrlsToRevoke.push(beforeSrc);
  }
  if (item.outputBlob) {
    afterSrc = URL.createObjectURL(item.outputBlob);
    state.compareUrlsToRevoke.push(afterSrc);
  } else if (item.afterServerUrl) {
    afterSrc = item.afterServerUrl;
  }

  if (!beforeSrc || !afterSrc) return;
  const canSpotRemove = Boolean(item.outputBlob);
  document.getElementById('compareTitle').textContent = `${t('compareTitle')} — ${item.report ? item.report.filename : item.path}`;
  document.getElementById('compareBody').innerHTML = `
    ${canSpotRemove ? `
      <div class="compare-tools">
        <button id="spotModeBtn" class="btn btn-secondary btn-sm" type="button">${esc(t('btnManualSpot'))}</button>
        <p id="spotHint" class="compare-tool-hint">${esc(t('manualSpotHint'))}</p>
      </div>
    ` : ''}
    <div id="compareStage" class="compare-stage">
      <img id="compareBeforeImg" src="${beforeSrc}" alt="${esc(t('compareLeft'))}" draggable="false" />
      <div id="compareAfterLayer" class="compare-after-layer" style="clip-path: inset(0 0 0 50%);">
        <img id="compareAfterImg" src="${afterSrc}" alt="${esc(t('compareRight'))}" draggable="false" />
      </div>
      <div id="compareLine" class="compare-line" style="left: 50%;">
        <div class="compare-knob">↔</div>
      </div>
    </div>
    <div class="compare-caption-row">
      <span>${esc(t('compareLeft'))}</span>
      <span>${esc(t('compareRight'))}</span>
    </div>
  `;
  compareModal.classList.add('open');

  const stage = document.getElementById('compareStage');
  const layer = document.getElementById('compareAfterLayer');
  const line = document.getElementById('compareLine');
  const afterImg = document.getElementById('compareAfterImg');
  const spotBtn = document.getElementById('spotModeBtn');
  const spotHint = document.getElementById('spotHint');
  let dragging = false;
  let spotMode = false;
  let spotBusy = false;

  cancelReveal('compare');
  state.activeReveals.set('compare', playHalftone3DReveal(layer, afterImg, {
    fit: 'contain',
    tiltCamera: false,
    durationMs: 1200,
    onComplete: () => state.activeReveals.delete('compare'),
  }));

  if (spotBtn) {
    spotBtn.addEventListener('click', () => {
      if (spotBusy) return;
      cancelReveal('compare');
      spotMode = !spotMode;
      stage.classList.toggle('spot-mode', spotMode);
      spotBtn.classList.toggle('btn-spot-active', spotMode);
      spotBtn.textContent = spotMode ? t('btnManualSpotActive') : t('btnManualSpot');
    });
  }

  const move = (clientX) => {
    cancelReveal('compare');
    const rect = stage.getBoundingClientRect();
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    layer.style.clipPath = `inset(0 0 0 ${pct}%)`;
    line.style.left = `${pct}%`;
  };

  stage.addEventListener('pointerdown', async (e) => {
    if (spotMode && canSpotRemove) {
      if (spotBusy) return;
      const rect = afterImg.getBoundingClientRect();
      const natW = afterImg.naturalWidth || 0;
      const natH = afterImg.naturalHeight || 0;
      if (!natW || !natH) return;
      const scale = Math.min(rect.width / natW, rect.height / natH);
      const dispW = natW * scale;
      const dispH = natH * scale;
      const offX = rect.left + (rect.width - dispW) * 0.5;
      const offY = rect.top + (rect.height - dispH) * 0.5;
      const ix = (e.clientX - offX) / scale;
      const iy = (e.clientY - offY) / scale;
      if (ix < 0 || iy < 0 || ix >= natW || iy >= natH) return;

      spotBusy = true;
      if (spotHint) spotHint.textContent = t('manualSpotWorking');
      try {
        const fname = item.report ? item.report.filename : (item.file ? item.file.name : 'image.png');
        const res = await manualRemoveInBrowser(item.outputBlob, fname, ix, iy);
        if (res && res.outputBlob) {
          item.outputBlob = res.outputBlob;
          state.hasUnsavedDownloads = true;
          const nextUrl = URL.createObjectURL(res.outputBlob);
          state.compareUrlsToRevoke.push(nextUrl);
          afterImg.src = nextUrl;
          cancelReveal('compare');
          state.activeReveals.set('compare', playHalftone3DReveal(layer, afterImg, {
            fit: 'contain',
            tiltCamera: false,
            durationMs: 900,
            onComplete: () => state.activeReveals.delete('compare'),
          }));
          if (spotHint) spotHint.textContent = t('manualSpotDone');
        }
      } catch (err) {
        if (spotHint) spotHint.textContent = String(err && err.message ? err.message : err);
      } finally {
        spotBusy = false;
      }
      return;
    }
    dragging = true;
    stage.setPointerCapture(e.pointerId);
    move(e.clientX);
  });
  stage.addEventListener('pointermove', (e) => { if (dragging && !spotMode) move(e.clientX); });
  stage.addEventListener('pointerup', () => { dragging = false; });
}

// File & Folder Ingestion
async function collectEntryFiles(entry, prefix = '') {
  if (entry.isFile) {
    return new Promise(resolve => {
      entry.file(
        file => resolve([{ file, relPath: prefix ? `${prefix}/${file.name}` : file.name }]),
        () => resolve([])
      );
    });
  }
  if (entry.isDirectory) {
    const reader = entry.createReader();
    const all = [];
    const readBatch = () => new Promise(resolve => reader.readEntries(resolve, () => resolve([])));
    while (true) {
      const batch = await readBatch();
      if (!batch || !batch.length) break;
      all.push(...batch);
    }
    const out = [];
    const next = prefix ? `${prefix}/${entry.name}` : entry.name;
    for (const child of all) out.push(...(await collectEntryFiles(child, next)));
    return out;
  }
  return [];
}

function makeItemRecord(fields) {
  return {
    id: fields.id,
    path: fields.path,
    file: fields.file || null,
    thumbUrl: fields.thumbUrl || null,
    afterThumbUrl: null,
    afterServerUrl: null,
    outputBlob: null,
    inspection: fields.inspection || null,
    report: null,
    error: fields.error || null,
    working: false,
    progress: 0,
    stage: '',
    justFinished: false,
    metaOpen: false,
  };
}

async function ingestBrowserFiles(fileEntries) {
  if (!fileEntries.length) return;
  const supported = /\.(jpe?g|png|webp|tiff?|bmp)$/i;
  const validEntries = fileEntries.filter(({ file }) => supported.test(file.name) || (file.type && file.type.startsWith('image/')));
  if (!validEntries.length) return;

  clearUndoState(true);

  const added = new Array(validEntries.length).fill(null);
  let cursor = 0;
  const concurrency = Math.min(4, validEntries.length);

  const ingestOne = async (idx) => {
    const { file, relPath } = validEntries[idx];
    if (state.runtime === 'localhost') {
      try {
        const [{ thumbBlob }, resp] = await Promise.all([
          inspectBrowserFile(file).catch(() => ({ thumbBlob: null })),
          fetch('/api/inspect-upload', {
            method: 'POST',
            headers: {
              'X-Filename': encodeURIComponent(file.name),
              'X-Relative-Path': encodeURIComponent(relPath || file.name),
              'X-Session-Id': encodeURIComponent(webSessionId),
            },
            body: file,
          }),
        ]);
        const data = await resp.json();
        if (data.skipped) return;
        added[idx] = makeItemRecord({
          id: data.path || `${file.name}_${Date.now()}_${Math.random()}`,
          path: data.path,
          file,
          thumbUrl: thumbBlob ? URL.createObjectURL(thumbBlob) : null,
          inspection: data.inspection,
          error: data.error || null,
        });
      } catch (err) {
        added[idx] = makeItemRecord({
          id: `${file.name}_${Date.now()}_${idx}`,
          path: file.name,
          file,
          error: String(err),
        });
      }
    } else {
      try {
        const { inspection, thumbBlob } = await inspectBrowserFile(file);
        added[idx] = makeItemRecord({
          id: `${relPath || file.name}_${file.size}_${file.lastModified}`,
          path: relPath || file.name,
          file,
          thumbUrl: thumbBlob ? URL.createObjectURL(thumbBlob) : null,
          inspection,
        });
      } catch (err) {
        added[idx] = makeItemRecord({
          id: `${file.name}_${Date.now()}_${idx}`,
          path: file.name,
          file,
          error: String(err),
        });
      }
    }
  };

  await Promise.all(
    Array.from({ length: concurrency }, async () => {
      while (cursor < validEntries.length) {
        const idx = cursor++;
        await ingestOne(idx);
      }
    })
  );
  mergeItems(added.filter(Boolean));
}

function mergeItems(newItems) {
  const existing = new Set(state.items.map(i => i.id));
  for (const it of newItems) {
    if (!existing.has(it.id)) {
      state.items.push(it);
      existing.add(it.id);
    }
  }
  renderWorkspace();
  if (state.items.length > 0) {
    document.getElementById('workspaceWrap').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

window.onNativeFilesDropped = function (items) {
  if (state.running) return;
  clearUndoState(true);
  mergeItems(items.map(it => makeItemRecord({
    id: it.path,
    path: it.path,
    inspection: it.inspection,
    error: it.error || null,
  })));
};

function openFilePicker() {
  if (state.running) return;
  if (state.runtime === 'desktop') {
    window.pywebview.api.pick_files().then(res => { if (res && res.items) window.onNativeFilesDropped(res.items); });
  } else {
    document.getElementById('webFileInput').click();
  }
}

function openFolderPicker() {
  if (state.running) return;
  if (state.runtime === 'desktop') {
    window.pywebview.api.pick_folder().then(res => { if (res && res.items) window.onNativeFilesDropped(res.items); });
  } else {
    document.getElementById('webFolderInput').click();
  }
}

document.getElementById('pickFilesBtn').addEventListener('click', (e) => { e.stopPropagation(); openFilePicker(); });
document.getElementById('pickFolderBtn').addEventListener('click', (e) => { e.stopPropagation(); openFolderPicker(); });
document.getElementById('addMoreBtn').addEventListener('click', openFilePicker);
document.getElementById('dropzone').addEventListener('click', openFilePicker);

document.getElementById('webFileInput').addEventListener('change', async (e) => {
  const entries = Array.from(e.target.files || []).map(f => ({ file: f, relPath: f.name }));
  e.target.value = '';
  await ingestBrowserFiles(entries);
});

document.getElementById('webFolderInput').addEventListener('change', async (e) => {
  const entries = Array.from(e.target.files || []).map(f => ({ file: f, relPath: f.webkitRelativePath || f.name }));
  e.target.value = '';
  await ingestBrowserFiles(entries);
});

const dropzone = document.getElementById('dropzone');
let dragDepth = 0;
document.addEventListener('dragenter', e => { e.preventDefault(); dragDepth++; dropzone.classList.add('dragover'); });
document.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('dragover'); });
document.addEventListener('dragleave', e => {
  e.preventDefault();
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dropzone.classList.remove('dragover');
});
document.addEventListener('drop', async e => {
  e.preventDefault();
  dragDepth = 0;
  dropzone.classList.remove('dragover');
  if (state.runtime === 'desktop' || state.running) return;
  const dt = e.dataTransfer;
  if (!dt) return;
  const collected = [];
  if (dt.items && dt.items.length) {
    const entries = [];
    for (const item of dt.items) {
      if (item.webkitGetAsEntry) {
        const entry = item.webkitGetAsEntry();
        if (entry) entries.push(entry);
      }
    }
    for (const entry of entries) collected.push(...(await collectEntryFiles(entry)));
  }
  if (!collected.length && dt.files && dt.files.length) {
    for (const f of dt.files) collected.push({ file: f, relPath: f.name });
  }
  await ingestBrowserFiles(collected);
});

document.getElementById('pickOutBtn').addEventListener('click', async () => {
  if (state.running || state.runtime !== 'desktop') return;
  const dir = await window.pywebview.api.pick_output_dir();
  if (dir) {
    state.outputDir = dir;
    document.getElementById('outputPath').value = dir;
  }
});

document.getElementById('openOutBtn').addEventListener('click', async () => {
  const outInput = document.getElementById('outputPath');
  outInput.value = outInput.value.trim();
  const target = state.lastBatchDir || outInput.value || state.outputDir || state.defaultOutputDir;
  if (!target) return;
  if (state.runtime === 'desktop') await window.pywebview.api.open_directory(target);
  else if (state.runtime === 'localhost') {
    await fetch('/api/open-output', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: target }),
    });
  }
});

// Clear List with 6-second Undo recovery
document.getElementById('clearBtn').addEventListener('click', () => {
  if (state.running || !state.items.length) return;
  clearUndoState(true);
  state.undoSnapshot = state.items.slice();
  state.items = [];
  state.hasUnsavedDownloads = false;
  document.getElementById('undoText').textContent = t('clearedUndoText', state.undoSnapshot.length);
  document.getElementById('undoBar').classList.add('visible');
  state.undoTimer = setTimeout(() => { clearUndoState(true); }, 6000);
  renderWorkspace();
});

document.getElementById('undoBtn').addEventListener('click', () => {
  if (!state.undoSnapshot || state.running) return;
  state.items = state.undoSnapshot;
  clearUndoState(false);
  renderWorkspace();
});

window.addEventListener('beforeunload', (e) => {
  if (state.running || (state.runtime === 'browser' && state.hasUnsavedDownloads)) {
    e.preventDefault();
    e.returnValue = '';
  }
});

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadItemOutput(it) {
  if (!it.report) return;
  if (it.outputBlob) {
    downloadBlob(it.outputBlob, it.report.filename);
    state.hasUnsavedDownloads = false;
  } else if (state.runtime === 'localhost' && it.report.output_path) {
    const a = document.createElement('a');
    a.href = `/api/file?download=1&path=${encodeURIComponent(it.report.output_path)}`;
    a.download = it.report.filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }
}

document.getElementById('downloadAllBtn').addEventListener('click', async () => {
  const done = state.items.filter(it => it.report);
  if (done.length < 2) return;
  const btn = document.getElementById('downloadAllBtn');
  const prevWidth = `${Math.ceil(btn.getBoundingClientRect().width)}px`;
  btn.style.minWidth = prevWidth;
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner" aria-hidden="true"></span><span>${esc(t('btnZipping'))}</span>`;
  try {
    if (state.runtime === 'localhost') {
      const paths = done.map(it => it.report.output_path).filter(Boolean);
      const resp = await fetch('/api/download-zip', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ paths }),
      });
      if (resp.ok) {
        const zipBlob = await resp.blob();
        downloadBlob(zipBlob, 'removelayer_cleaned.zip');
      }
    } else {
      const entries = [];
      for (const it of done) {
        if (!it.outputBlob) continue;
        const buf = new Uint8Array(await it.outputBlob.arrayBuffer());
        entries.push({ name: it.report.filename, data: buf });
      }
      if (entries.length >= 2) {
        const zipBlob = buildZipBlob(entries);
        downloadBlob(zipBlob, 'removelayer_cleaned.zip');
        state.hasUnsavedDownloads = false;
      }
    }
  } finally {
    btn.disabled = false;
    btn.style.minWidth = '';
    btn.textContent = t('btnDownloadAll');
  }
});

// Responsive Metadata Drawer: Fixed Desktop Table + Stacked Mobile Cards (zero clipping!)
function renderMetaDrawerHtml(it) {
  if (!it.metaOpen || !it.inspection) return '';
  const items = it.inspection.items || [];
  if (!items.length) {
    return `<div class="item-drawer"><p class="meta-empty">${esc(t('metaEmpty'))}</p></div>`;
  }

  const isCleaned = Boolean(it.report && it.report.passed);
  const actionMeta = (row) => {
    if (row.action === 'preserve') return { cls: 'act-kp', label: t('actPreserve') };
    return isCleaned
      ? { cls: 'act-kp', label: t('actRemoved') }
      : { cls: 'act-rm', label: t('actRemove') };
  };

  const tableRows = items.map(row => {
    const act = actionMeta(row);
    return `
      <tr>
        <td>${esc(row.category)}</td>
        <td class="mono">${esc(row.key)}</td>
        <td class="mono">${esc(row.value)}</td>
        <td class="${act.cls}">${esc(act.label)}</td>
      </tr>`;
  }).join('');

  const mobileCards = items.map(row => {
    const act = actionMeta(row);
    return `
      <div class="meta-card-row">
        <div class="meta-card-top">
          <div class="meta-card-left">
            <span class="meta-cat-tag">${esc(row.category)}</span>
            <span class="meta-card-key">${esc(row.key)}</span>
          </div>
          <span class="${act.cls}">${esc(act.label)}</span>
        </div>
        <div class="meta-card-val">${esc(row.value)}</div>
      </div>`;
  }).join('');

  return `
    <div class="item-drawer">
      <div class="table-scroll">
        <table>
          <colgroup>
            <col class="col-cat" />
            <col class="col-key" />
            <col class="col-val" />
            <col class="col-act" />
          </colgroup>
          <thead>
            <tr>
              <th>${esc(t('metaColGroup'))}</th>
              <th>${esc(t('metaColKey'))}</th>
              <th>${esc(t('metaColVal'))}</th>
              <th>${esc(t('metaColAct'))}</th>
            </tr>
          </thead>
          <tbody>${tableRows}</tbody>
        </table>
      </div>
      <div class="meta-cards">${mobileCards}</div>
    </div>`;
}

function buildItemCardHtml(it, idx) {
  const ins = it.inspection;
  const rep = it.report;
  const name = rep ? rep.filename : (ins ? ins.filename : (it.path.split(/[\\/]/).pop() || 'image'));
  const dims = ins ? `${ins.width}×${ins.height}` : '';

  let badgeCls = '';
  let badgeTxt = t('statusPending');
  let lineTxt = ins ? t('hiddenTagsFound', ins.removable_count) : (it.error || t('statusError'));

  if (it.working) {
    badgeTxt = `${Math.max(1, Math.min(99, Math.round(it.progress || 1)))}%`;
    lineTxt = it.stage ? t('stageLabel', it.stage) : t('btnProcessing');
  } else if (it.error) {
    badgeCls = 'fail';
    badgeTxt = t('statusError');
    lineTxt = it.error;
  } else if (rep) {
    if (rep.passed) {
      badgeCls = 'pass';
      badgeTxt = t('statusDone');
      const markRemoved = Boolean(rep.corner_mark && rep.corner_mark.removed);
      lineTxt = t('cleanedSummary', rep.metadata_summary.found_removable_count, markRemoved);
    } else {
      badgeCls = 'fail';
      badgeTxt = t('statusKept');
      lineTxt = rep.browser_444_hint ? t('kept444Hint') : t('keptSummary');
    }
  }

  const allowLargeStage = state.items.length <= 4;
  const previewSrc = it.afterThumbUrl || it.afterServerUrl || it.thumbUrl || '';
  const hasPreview = Boolean(previewSrc);
  const showSingleLargePreview = allowLargeStage && hasPreview;
  const showCompactThumb = !showSingleLargePreview && hasPreview;
  const isFinished = Boolean(rep && !it.working);

  const compactThumbHtml = showCompactThumb
    ? `<div class="thumb-frame${it.working ? ' is-working' : ''}">
         <img class="item-thumb" src="${esc(previewSrc)}" alt="" />
         <span class="thumb-scan-line" aria-hidden="true"></span>
       </div>`
    : '';

  const singlePreviewHtml = showSingleLargePreview
    ? `<div class="item-preview-wrap">
         <div class="item-preview-box${isFinished ? ' is-clickable js-compare' : ''}" data-idx="${idx}"${isFinished ? ` role="button" tabindex="0" aria-label="${esc(t('btnCompare'))}"` : ''}>
           <img class="item-preview-img" src="${esc(previewSrc)}" alt="${esc(name)}" />
           ${isFinished ? `
             <button class="ht3d-replay-btn js-replay-ht3d" data-idx="${idx}" type="button" title="${esc(t('btnReplay3d'))}" aria-label="${esc(t('btnReplay3d'))}">
               <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                 <polyline points="1 4 1 10 7 10"></polyline>
                 <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"></path>
               </svg>
             </button>` : ''}
         </div>
       </div>`
    : '';

  const cardClasses = ['item-card'];
  if (it.working) cardClasses.push('is-working');
  if (it.justFinished) cardClasses.push('just-done');

  let primaryActions = '';
  if (rep && !it.working) {
    const canDl = Boolean(it.outputBlob) || (state.runtime === 'localhost' && rep.output_path);
    if (rep.browser_444_hint && state.runtime === 'browser') {
      primaryActions += `<button class="btn btn-primary btn-sm js-retry-png" data-idx="${idx}" type="button">${esc(t('btnRetryPng'))}</button>`;
    } else if (canDl) {
      primaryActions += `<button class="btn btn-primary btn-sm js-dl-one" data-idx="${idx}" type="button">${esc(t('btnDownload'))}</button>`;
    }
    if (it.file && (it.outputBlob || it.afterServerUrl)) {
      primaryActions += `<button class="btn btn-secondary btn-sm js-compare" data-idx="${idx}" type="button">${esc(t('btnCompare'))}</button>`;
    }
  }

  const metaToggle = ins
    ? `<button class="text-toggle js-toggle-meta" data-idx="${idx}" type="button" aria-expanded="${it.metaOpen ? 'true' : 'false'}">${esc(it.metaOpen ? t('btnHideDetails') : t('btnViewMeta'))}</button>`
    : '';

  return `
    <div class="${cardClasses.join(' ')}" data-idx="${idx}">
      <div class="item-main">
        ${compactThumbHtml}
        <div class="item-info">
          <div class="item-head-row">
            <span class="item-name" title="${esc(name)}">${esc(name)}</span>
            ${dims ? `<span style="font-size:12px;color:var(--ink-muted)">${dims}</span>` : ''}
            <span class="pill-status ${badgeCls}">${esc(badgeTxt)}</span>
            ${rep && rep.elapsed_ms ? `<span class="item-time-tag">${(rep.elapsed_ms / 1000).toFixed(1)}s</span>` : ''}
          </div>
          <div class="item-meta-line">${esc(lineTxt)}</div>
          ${it.working ? `<div class="item-mini-bar"><div class="item-mini-fill" style="width:${Math.max(4, it.progress || 0)}%"></div></div>` : ''}
        </div>
        ${primaryActions ? `<div class="item-actions">${primaryActions}</div>` : ''}
      </div>
      ${singlePreviewHtml}
      ${metaToggle ? `<div class="item-sub-actions${showSingleLargePreview ? ' no-thumb-pad' : ''}">${metaToggle}</div>` : ''}
      ${renderMetaDrawerHtml(it)}
    </div>`;
}

function bindCardEvents(rootEl) {
  rootEl.querySelectorAll('.js-dl-one').forEach(b => b.addEventListener('click', () => downloadItemOutput(state.items[Number(b.dataset.idx)])));
  rootEl.querySelectorAll('.js-compare').forEach(b => {
    b.addEventListener('click', () => openCompareModal(state.items[Number(b.dataset.idx)]));
    if (b.tagName !== 'BUTTON') {
      b.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          openCompareModal(state.items[Number(b.dataset.idx)]);
        }
      });
    }
  });
  rootEl.querySelectorAll('.js-replay-ht3d').forEach(b => b.addEventListener('click', (e) => {
    e.stopPropagation();
    const idx = Number(b.dataset.idx);
    const it = state.items[idx];
    const cardEl = document.querySelector(`#itemList .item-card[data-idx="${idx}"]`);
    if (it && cardEl) triggerCardReveal(cardEl, it, idx, true);
  }));
  rootEl.querySelectorAll('.js-toggle-meta').forEach(b => b.addEventListener('click', () => {
    const idx = Number(b.dataset.idx);
    const it = state.items[idx];
    if (!it) return;
    it.metaOpen = !it.metaOpen;
    replaceCardInPlace(idx);
  }));
  rootEl.querySelectorAll('.js-retry-png').forEach(b => b.addEventListener('click', async () => {
    if (state.running) return;
    const idx = Number(b.dataset.idx);
    const it = state.items[idx];
    if (!it || !it.file) return;
    state.running = true;
    it.working = true;
    it.progress = 4;
    it.stage = 'decode';
    it.justFinished = false;
    syncToolbarControls();
    replaceCardInPlace(idx);
    setProgress(false);
    try {
      const { outputBlob, afterThumbBlob, report } = await processInBrowserOptimized(
        it.file,
        state.preset,
        { forcePng: true },
        null,
        (pct, stage) => {
          it.progress = Math.max(it.progress, pct);
          it.stage = stage;
          patchCardProgressDOM(idx, it);
        }
      );
      it.outputBlob = outputBlob;
      const retryPreviewBlob = afterThumbBlob || outputBlob;
      if (retryPreviewBlob) {
        if (it.afterThumbUrl) URL.revokeObjectURL(it.afterThumbUrl);
        it.afterThumbUrl = URL.createObjectURL(retryPreviewBlob);
      }
      it.report = report;
      it.error = null;
      it.justFinished = true;
      state.hasUnsavedDownloads = true;
    } catch (err) {
      it.error = String(err && err.message ? err.message : err);
    }
    it.working = false;
    it.progress = 100;
    state.running = false;
    setProgress(false);
    syncToolbarControls();
    finishCardInPlace(idx);
    it.justFinished = false;
  }));
}

function patchCardProgressDOM(idx, it) {
  const card = document.querySelector(`#itemList .item-card[data-idx="${idx}"]`);
  if (!card) return;
  const pct = Math.max(1, Math.min(99, Math.round(it.progress || 1)));
  const fill = card.querySelector('.item-mini-fill');
  if (fill) fill.style.width = `${Math.max(4, pct)}%`;
  const pill = card.querySelector('.pill-status');
  if (pill && it.working) pill.textContent = `${pct}%`;
  const line = card.querySelector('.item-meta-line');
  if (line && it.stage) line.textContent = t('stageLabel', it.stage);
}

function startCardLoadingEffect(cardEl, it, idx) {
  if (!cardEl || !it || !it.working) return;
  const previewBox = cardEl.querySelector('.item-preview-box');
  const previewImg = previewBox ? previewBox.querySelector('.item-preview-img') : null;
  if (!previewBox || !previewImg) return;
  const key = `card_${idx}`;
  cancelReveal(key);
  const session = createHalftone3DSession(previewBox, previewImg, { fit: 'contain', durationMs: 1250 });
  state.activeReveals.set(key, session);
  session.startLoading(previewImg);
}

function triggerCardReveal(cardEl, it, idx, force = false) {
  if (!cardEl || !it || (!it.justFinished && !force)) return;
  const key = `card_${idx}`;
  const previewBox = cardEl.querySelector('.item-preview-box');
  const previewImg = previewBox ? previewBox.querySelector('.item-preview-img') : null;

  if (previewBox && previewImg) {
    if (!force && idx === 0) {
      const r = previewBox.getBoundingClientRect();
      if (r.bottom > window.innerHeight || r.top < 72) {
        previewBox.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    }
    const existing = state.activeReveals.get(key);
    if (!force && existing && typeof existing.transitionToReveal === 'function') {
      // Zero-hitch handoff on the exact same running WebGL context & shader!
      existing.transitionToReveal(previewImg, {
        durationMs: 1250,
        onComplete: () => state.activeReveals.delete(key),
      });
      return;
    }
    cancelReveal(key);
    const session = createHalftone3DSession(previewBox, previewImg, { fit: 'contain', durationMs: 1250 });
    state.activeReveals.set(key, session);
    session.transitionToReveal(previewImg, {
      durationMs: 1250,
      onComplete: () => state.activeReveals.delete(key),
    });
    return;
  }

  cancelReveal(key);
  const thumbEl = cardEl.querySelector('.thumb-frame');
  const thumbImg = thumbEl ? thumbEl.querySelector('.item-thumb') : null;
  if (thumbEl && thumbImg) {
    state.activeReveals.set(key, playHalftone3DReveal(thumbEl, thumbImg, {
      fit: 'cover',
      durationMs: 850,
      onComplete: () => state.activeReveals.delete(key),
    }));
  }
}

/**
 * Seamlessly update a finished card's header & buttons IN PLACE while preserving its
 * live .item-preview-box & WebGL context so loading -> reveal morphs with ZERO hitch!
 */
function finishCardInPlace(idx) {
  const it = state.items[idx];
  const cardEl = document.querySelector(`#itemList .item-card[data-idx="${idx}"]`);
  const existingSession = state.activeReveals.get(`card_${idx}`);
  const liveBox = cardEl ? cardEl.querySelector('.item-preview-box') : null;
  const liveImg = liveBox ? liveBox.querySelector('.item-preview-img') : null;
  const nextSrc = it ? (it.afterThumbUrl || it.afterServerUrl || '') : '';

  if (!it || !cardEl || !liveBox || !liveImg || !existingSession || typeof existingSession.transitionToReveal !== 'function' || !nextSrc) {
    replaceCardInPlace(idx);
    return;
  }

  // Parse updated card HTML to swap ONLY the header + drawer cleanly, preserving liveBox & its WebGL canvas
  const tpl = document.createElement('template');
  tpl.innerHTML = buildItemCardHtml(it, idx).trim();
  const freshCard = tpl.content.firstElementChild;

  cardEl.className = freshCard.className;
  const oldMain = cardEl.querySelector('.item-main');
  const newMain = freshCard.querySelector('.item-main');
  if (oldMain && newMain) {
    oldMain.replaceWith(newMain);
    bindCardEvents(newMain);
  }
  const oldDrawer = cardEl.querySelector('.item-drawer');
  const newDrawer = freshCard.querySelector('.item-drawer');
  if (oldDrawer && newDrawer) oldDrawer.replaceWith(newDrawer);
  else if (oldDrawer && !newDrawer) oldDrawer.remove();

  // Upgrade previewBox to clickable + add Replay button without detaching the running WebGL canvas
  liveBox.classList.add('is-clickable', 'js-compare');
  liveBox.setAttribute('role', 'button');
  liveBox.setAttribute('tabindex', '0');
  liveBox.setAttribute('aria-label', t('btnCompare'));
  if (!liveBox.querySelector('.js-replay-ht3d')) {
    const freshReplay = freshCard.querySelector('.js-replay-ht3d');
    if (freshReplay) liveBox.appendChild(freshReplay);
  }
  bindCardEvents(liveBox.parentElement || liveBox);

  // Swap cleaned image source & transition seamlessly on the same live WebGL context!
  liveImg.src = nextSrc;
  triggerCardReveal(cardEl, it, idx);
}

function replaceCardInPlace(idx) {
  const it = state.items[idx];
  const oldEl = document.querySelector(`#itemList .item-card[data-idx="${idx}"]`);
  if (!it || !oldEl) {
    renderWorkspace();
    return;
  }
  cancelReveal(`card_${idx}`);
  const tpl = document.createElement('template');
  tpl.innerHTML = buildItemCardHtml(it, idx).trim();
  const nextEl = tpl.content.firstElementChild;
  oldEl.replaceWith(nextEl);
  bindCardEvents(nextEl);
  if (it.working) startCardLoadingEffect(nextEl, it, idx);
  else triggerCardReveal(nextEl, it, idx);
}

function syncToolbarControls() {
  const doneCount = state.items.filter(it => it.report).length;
  document.getElementById('wsCount').textContent = t('selectedCount', state.items.length);

  const runBtn = document.getElementById('runBtn');
  if (state.running) {
    if (!runBtn.dataset.lockedWidth) {
      const w = Math.ceil(runBtn.getBoundingClientRect().width);
      if (w > 0) {
        runBtn.style.minWidth = `${w}px`;
        runBtn.dataset.lockedWidth = '1';
      }
    }
    runBtn.disabled = true;
    runBtn.innerHTML = `<span class="spinner" aria-hidden="true"></span><span>${esc(t('btnProcessing'))}</span>`;
  } else {
    runBtn.disabled = false;
    runBtn.style.minWidth = '';
    delete runBtn.dataset.lockedWidth;
    runBtn.textContent = t('btnProcess');
  }

  document.getElementById('addMoreBtn').disabled = state.running;
  document.getElementById('clearBtn').disabled = state.running;
  document.getElementById('downloadAllBtn').style.display = (doneCount >= 2 && state.runtime !== 'desktop') ? 'inline-flex' : 'none';
}

function renderWorkspace() {
  cancelAllReveals();
  const wrap = document.getElementById('workspaceWrap');
  const hasItems = state.items.length > 0;
  wrap.classList.toggle('visible', hasItems);
  if (!hasItems) return;

  syncToolbarControls();
  const listEl = document.getElementById('itemList');
  listEl.innerHTML = state.items.map((it, idx) => buildItemCardHtml(it, idx)).join('');
  bindCardEvents(listEl);

  state.items.forEach((it, idx) => {
    const cardEl = listEl.querySelector(`.item-card[data-idx="${idx}"]`);
    if (it.working) {
      startCardLoadingEffect(cardEl, it, idx);
    } else if (it.justFinished) {
      triggerCardReveal(cardEl, it, idx);
      it.justFinished = false;
    }
  });
}

function setProgress(visible, text = '', pct = 0) {
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  document.getElementById('wsProgress').classList.toggle('visible', visible);
  document.getElementById('progressText').textContent = text;
  document.getElementById('progressPct').textContent = `${clamped}%`;
  document.getElementById('progressFill').style.width = `${clamped}%`;
}

window.onBatchProgress = function (idx, total, filename, report) {
  const pct = Math.round((idx / Math.max(1, total)) * 100);
  if (total >= 2) {
    setProgress(true, t('progressParallel', idx, total, 1, ''), pct);
  } else {
    setProgress(false);
  }
  if (report) {
    const matchIdx = state.items.findIndex(it => it.path === report.input_path);
    if (matchIdx >= 0) {
      const match = state.items[matchIdx];
      match.working = false;
      match.progress = 100;
      match.report = report;
      match.justFinished = true;
      if (state.runtime === 'localhost' && report.output_path) {
        match.afterServerUrl = `/api/file?path=${encodeURIComponent(report.output_path)}&t=${Date.now()}`;
      }
      syncToolbarControls();
      finishCardInPlace(matchIdx);
      match.justFinished = false;
    }
  }
};

window.onBatchDone = function (summary) {
  state.running = false;
  setProgress(false);
  state.lastBatchDir = summary.output_dir || '';
  for (const rep of summary.reports || []) {
    const matchIdx = state.items.findIndex(it => it.path === rep.input_path);
    if (matchIdx >= 0) {
      const match = state.items[matchIdx];
      const alreadyDone = Boolean(match.report && !match.working);
      match.working = false;
      match.progress = 100;
      match.report = rep;
      if (state.runtime === 'localhost' && rep.output_path && !match.afterServerUrl) {
        match.afterServerUrl = `/api/file?path=${encodeURIComponent(rep.output_path)}&t=${Date.now()}`;
      }
      if (!alreadyDone) {
        match.justFinished = true;
        replaceCardInPlace(matchIdx);
        match.justFinished = false;
      }
    }
  }
  syncToolbarControls();
};

document.getElementById('runBtn').addEventListener('click', async () => {
  if (state.running || !state.items.length) return;
  clearUndoState(true);

  if (state.runtime === 'desktop') {
    state.running = true;
    state.items.forEach(it => { it.working = true; it.progress = 8; it.stage = 'decode'; });
    renderWorkspace();
    if (state.items.length >= 2) setProgress(true, t('progressParallel', 0, state.items.length, 1, ''), 8);
    else setProgress(false);
    await window.pywebview.api.start_batch(state.items.map(i => i.path), state.outputDir, state.preset);
    return;
  }

  if (state.runtime === 'localhost') {
    state.running = true;
    state.items.forEach(it => { it.working = true; it.progress = 8; it.stage = 'decode'; });
    renderWorkspace();
    if (state.items.length >= 2) setProgress(true, t('progressParallel', 0, state.items.length, 1, ''), 8);
    else setProgress(false);
    const outInput = document.getElementById('outputPath');
    const outVal = outInput.value.trim();
    outInput.value = outVal;
    try {
      const resp = await fetch('/api/process', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          paths: state.items.map(i => i.path),
          output_dir: outVal || state.defaultOutputDir,
          preset: state.preset,
        }),
      });
      const data = await resp.json();
      if (!data.job_id) throw new Error('No job id');
      const poll = async () => {
        const jr = await fetch(`/api/jobs/${data.job_id}`);
        const job = await jr.json();
        if (job.reports && job.reports.length) {
          const lastRep = job.reports[job.reports.length - 1];
          window.onBatchProgress(job.idx, job.total, job.current_file || lastRep.filename, lastRep);
        }
        if (job.status === 'done' && job.summary) { window.onBatchDone(job.summary); return; }
        if (job.status === 'error') {
          state.running = false;
          state.items.forEach(it => { it.working = false; });
          setProgress(false);
          renderWorkspace();
          return;
        }
        setTimeout(poll, 220);
      };
      setTimeout(poll, 160);
    } catch (err) {
      state.running = false;
      state.items.forEach(it => { it.working = false; it.error = String(err && err.message ? err.message : err); });
      setProgress(false);
      renderWorkspace();
    }
    return;
  }

  // Browser local multi-core pool with smooth monotonic stage progress
  const todo = [];
  for (let idx = 0; idx < state.items.length; idx++) {
    const it = state.items[idx];
    if (!it.file || it.error || (it.report && it.report.passed && it.report.preset_key === state.preset)) {
      it.working = false;
    } else {
      it.working = true;
      it.progress = 2;
      it.stage = 'decode';
      it.justFinished = false;
      todo.push({ it, idx });
    }
  }

  const total = todo.length;
  if (total === 0) return;

  state.running = true;
  renderWorkspace();

  const poolSize = computePoolSize(todo.map(x => x.it));
  const pool = ensureWorkerPool(poolSize);
  const concurrency = pool.length > 0 ? pool.length : 1;
  let nextCursor = 0;
  let doneCount = 0;
  let lastBatchPct = 2;

  const updateGlobalProgress = () => {
    if (total <= 1) {
      setProgress(false);
      return;
    }
    let sumPct = 0;
    for (const entry of todo) sumPct += entry.it.progress;
    const avgPct = Math.round(sumPct / total);
    if (avgPct > lastBatchPct) lastBatchPct = avgPct;
    setProgress(true, t('progressParallel', doneCount, total, concurrency, ''), lastBatchPct);
  };

  updateGlobalProgress();

  const runWorkerSlot = async (slotIdx) => {
    const worker = pool[slotIdx] || null;
    while (nextCursor < total) {
      const { it, idx } = todo[nextCursor++];
      try {
        const { outputBlob, afterThumbBlob, report } = await processInBrowserOptimized(
          it.file,
          state.preset,
          {},
          worker,
          (pct, stage) => {
            it.progress = Math.max(it.progress, pct);
            it.stage = stage;
            patchCardProgressDOM(idx, it);
            updateGlobalProgress();
          }
        );
        it.outputBlob = outputBlob;
        const previewBlob = afterThumbBlob || outputBlob;
        if (previewBlob) {
          if (it.afterThumbUrl) URL.revokeObjectURL(it.afterThumbUrl);
          it.afterThumbUrl = URL.createObjectURL(previewBlob);
        }
        it.report = report;
        it.justFinished = true;
        if (report && report.passed) state.hasUnsavedDownloads = true;
      } catch (err) {
        it.error = String(err && err.message ? err.message : err);
      }
      it.working = false;
      it.progress = 100;
      it.stage = 'done';
      doneCount++;
      syncToolbarControls();
      finishCardInPlace(idx);
      it.justFinished = false;
      updateGlobalProgress();
    }
  };

  await Promise.all(Array.from({ length: concurrency }, (_, s) => runWorkerSlot(s)));
  schedulePoolIdleCleanup();

  state.running = false;
  syncToolbarControls();
  setTimeout(() => {
    if (!state.running) setProgress(false);
  }, 420);
});

window.addEventListener('pywebviewready', () => { detectRuntime(); applyLanguage(); });
window.addEventListener('DOMContentLoaded', () => {
  applyLanguage();
  setTimeout(() => { detectRuntime(); }, 30);
});
