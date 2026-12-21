import { inspectBrowserFile, processBrowserFile, applyManualRemovalToBuffer } from './engine.js?v=10';
import { TRANSLATIONS } from './i18n.js?v=10';
import { buildZipBlob } from './zip.js?v=10';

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
  const w = new Worker('./worker.js?v=10', { type: 'module' });
  w.onmessage = (e) => {
    const { id, ok, outputBuffer, outputMime, report, manualResult, error } = e.data;
    const job = workerPending.get(id);
    if (!job) return;
    workerPending.delete(id);
    if (ok) {
      job.resolve({ outputBlob: new Blob([outputBuffer], { type: outputMime }), report, manualResult });
    } else {
      job.reject(new Error(error || 'Worker processing error'));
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

async function runOnWorker(worker, msg, transfer) {
  const id = workerReqId++;
  return new Promise((resolve, reject) => {
    workerPending.set(id, { resolve, reject });
    worker.postMessage({ id, ...msg }, transfer);
  });
}

async function processInBrowserOptimized(file, presetKey, options = {}, workerOverride = null) {
  const worker = workerOverride || ensureWorkerPool(1)[0] || null;
  if (worker) {
    try {
      const buf = await file.arrayBuffer();
      return await runOnWorker(
        worker,
        { type: 'process', buffer: buf, filename: file.name, mimeType: file.type, presetKey, options },
        [buf]
      );
    } catch (err) {
      if (String(err && err.message) !== 'WORKER_UNAVAILABLE') throw err;
    }
  }
  return processBrowserFile(file, presetKey, options);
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
  preset: 'balanced',
  defaultOutputDir: '',
  outputDir: '',
  lastBatchDir: '',
  items: [], // { id, path, file, thumbUrl, afterServerUrl, outputBlob, inspection, report, error, working, expandedMode }
  running: false,
  compareUrlsToRevoke: [],
};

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
  // Keep legal page links carrying current language parameter
  document.querySelectorAll('a[data-legal-hash]').forEach(a => {
    const hash = a.dataset.legalHash || '';
    a.href = `./legal.html?lang=${state.lang}${hash ? '#' + hash : ''}`;
  });
  updatePresetUI();
  renderWorkspace();
}

function toggleLanguage() {
  state.lang = state.lang === 'vi' ? 'en' : 'vi';
  try { localStorage.setItem('removelayer_lang', state.lang); } catch { /* ignore */ }
  applyLanguage();
}

document.getElementById('headerLangBtn').addEventListener('click', toggleLanguage);
document.getElementById('footerLangBtn').addEventListener('click', toggleLanguage);

// Preset Segmented Control
const PRESET_INDEX = { high_fidelity: 0, balanced: 1, strong: 2, deep: 3 };
const PRESET_DESC_KEY = {
  high_fidelity: 'presetDescHigh',
  balanced: 'presetDescBalanced',
  strong: 'presetDescStrong',
  deep: 'presetDescDeep',
};

function updatePresetUI() {
  const idx = PRESET_INDEX[state.preset] ?? 1;
  document.getElementById('segIndicator').style.transform = `translateX(${idx * 100}%)`;
  document.querySelectorAll('#presetControl .seg-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.preset === state.preset);
  });
  document.getElementById('presetDesc').textContent = t(PRESET_DESC_KEY[state.preset] || 'presetDescBalanced');
}

document.querySelectorAll('#presetControl .seg-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    if (state.running) return;
    state.preset = btn.dataset.preset;
    updatePresetUI();
  });
});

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
  btn.addEventListener('click', () => {
    btn.closest('.faq-item').classList.toggle('open');
  });
});

// Compare Modal (creates full-res preview URLs ONLY while open, revokes immediately on close -> zero memory leak!)
const compareModal = document.getElementById('compareModal');
function closeCompareModal() {
  compareModal.classList.remove('open');
  document.getElementById('compareBody').innerHTML = '';
  for (const u of state.compareUrlsToRevoke) URL.revokeObjectURL(u);
  state.compareUrlsToRevoke = [];
}
document.getElementById('closeCompareBtn').addEventListener('click', closeCompareModal);
compareModal.addEventListener('click', (e) => { if (e.target === compareModal) closeCompareModal(); });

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

  if (spotBtn) {
    spotBtn.addEventListener('click', () => {
      if (spotBusy) return;
      spotMode = !spotMode;
      stage.classList.toggle('spot-mode', spotMode);
      spotBtn.classList.toggle('btn-spot-active', spotMode);
      spotBtn.textContent = spotMode ? t('btnManualSpotActive') : t('btnManualSpot');
    });
  }

  const move = (clientX) => {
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
      // Map click coordinates accurately through object-fit: contain letterboxing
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
          const nextUrl = URL.createObjectURL(res.outputBlob);
          state.compareUrlsToRevoke.push(nextUrl);
          afterImg.src = nextUrl;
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

// File & Folder Ingestion (generates tiny 128px thumbnails so mobile browsers never run out of GPU memory!)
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

async function ingestBrowserFiles(fileEntries) {
  if (!fileEntries.length) return;
  const supported = /\.(jpe?g|png|webp|tiff?|bmp)$/i;
  const validEntries = fileEntries.filter(({ file }) => supported.test(file.name) || (file.type && file.type.startsWith('image/')));
  if (!validEntries.length) return;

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
        added[idx] = {
          id: data.path || `${file.name}_${Date.now()}_${Math.random()}`,
          path: data.path,
          file,
          thumbUrl: thumbBlob ? URL.createObjectURL(thumbBlob) : null,
          afterServerUrl: null,
          outputBlob: null,
          inspection: data.inspection,
          report: null,
          error: data.error || null,
          working: false,
          expandedMode: null,
        };
      } catch (err) {
        added[idx] = {
          id: `${file.name}_${Date.now()}_${idx}`,
          path: file.name,
          file,
          thumbUrl: null,
          afterServerUrl: null,
          outputBlob: null,
          inspection: null,
          report: null,
          error: String(err),
          working: false,
          expandedMode: null,
        };
      }
    } else {
      try {
        const { inspection, thumbBlob } = await inspectBrowserFile(file);
        added[idx] = {
          id: `${relPath || file.name}_${file.size}_${file.lastModified}`,
          path: relPath || file.name,
          file,
          thumbUrl: thumbBlob ? URL.createObjectURL(thumbBlob) : null,
          afterServerUrl: null,
          outputBlob: null,
          inspection,
          report: null,
          error: null,
          working: false,
          expandedMode: null,
        };
      } catch (err) {
        added[idx] = {
          id: `${file.name}_${Date.now()}_${idx}`,
          path: file.name,
          file,
          thumbUrl: null,
          afterServerUrl: null,
          outputBlob: null,
          inspection: null,
          report: null,
          error: String(err),
          working: false,
          expandedMode: null,
        };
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
  mergeItems(items.map(it => ({
    id: it.path,
    path: it.path,
    file: null,
    thumbUrl: null,
    afterServerUrl: null,
    outputBlob: null,
    inspection: it.inspection,
    report: null,
    error: it.error || null,
    working: false,
    expandedMode: null,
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
['dragenter', 'dragover'].forEach(evt => {
  document.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.add('dragover'); });
});
document.addEventListener('dragleave', e => { e.preventDefault(); dropzone.classList.remove('dragover'); });
document.addEventListener('drop', async e => {
  e.preventDefault();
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
  const target = state.lastBatchDir || document.getElementById('outputPath').value.trim() || state.outputDir || state.defaultOutputDir;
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

document.getElementById('clearBtn').addEventListener('click', () => {
  if (state.running) return;
  for (const it of state.items) {
    if (it.thumbUrl) URL.revokeObjectURL(it.thumbUrl);
  }
  state.items = [];
  terminateWorkerPool();
  renderWorkspace();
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
  const prevText = btn.textContent;
  btn.disabled = true;
  btn.textContent = t('btnZipping');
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
      }
    }
  } finally {
    btn.disabled = false;
    btn.textContent = prevText;
  }
});

document.getElementById('exportCsvBtn').addEventListener('click', () => {
  const done = state.items.filter(it => it.report).map(it => it.report);
  if (!done.length) return;
  const cols = ['filename', 'status', 'preset_key', 'found_metadata', 'remaining_metadata', 'ssim', 'psnr_db', 'delta_e_mean', 'delta_e_max', 'flat_delta_e_mean', 'flat_delta_e_p99', 'flat_banding_index', 'seam_ratio', 'icc_preserved', 'dpi_preserved'];
  const lines = [cols.join(',')];
  for (const r of done) {
    const m = r.quality_gate.metrics;
    lines.push([
      `"${String(r.filename).replace(/"/g, '""')}"`,
      r.status, r.preset_key,
      r.metadata_summary.found_removable_count,
      r.metadata_summary.remaining_removable_count,
      m.ssim, m.psnr_db, m.delta_e_mean, m.delta_e_max,
      m.flat_delta_e_mean, m.flat_delta_e_p99, m.flat_banding_index, m.seam_ratio,
      r.invariants.icc_preserved, r.invariants.dpi_preserved,
    ].join(','));
  }
  downloadBlob(new Blob(['\ufeff' + lines.join('\n')], { type: 'text/csv;charset=utf-8' }), 'removelayer_report.csv');
});

function renderDrawerHtml(it) {
  if (!it.expandedMode) return '';

  if (it.expandedMode === 'meta' && it.inspection) {
    const ins = it.inspection;
    const rows = ins.items.length
      ? ins.items.map(row => `
          <tr>
            <td>${esc(row.category)}</td>
            <td class="mono">${esc(row.key)}</td>
            <td class="mono">${esc(row.value)}</td>
            <td class="${row.action === 'preserve' ? 'act-kp' : 'act-rm'}">${row.action === 'preserve' ? esc(t('actPreserve')) : esc(t('actRemove'))}</td>
          </tr>`).join('')
      : `<tr><td colspan="4" style="color:var(--ink-muted)">${esc(t('metaEmpty'))}</td></tr>`;
    return `
      <div class="item-drawer">
        <div class="table-scroll">
          <table>
            <thead><tr><th>${esc(t('metaColGroup'))}</th><th>${esc(t('metaColKey'))}</th><th>${esc(t('metaColVal'))}</th><th>${esc(t('metaColAct'))}</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      </div>`;
  }

  if (it.expandedMode === 'tech' && it.report) {
    const r = it.report;
    const m = r.quality_gate.metrics;
    const ms = r.metadata_summary;
    const inv = r.invariants;
    const failRows = r.quality_gate.failed_checks.length
      ? `<div class="table-scroll" style="margin-bottom:10px;">
           <table>
             <thead><tr><th>${esc(t('techFailedTitle'))}</th><th>Measured</th><th>Limit</th></tr></thead>
             <tbody>${r.quality_gate.failed_checks.map(fc => `
               <tr><td>${esc(fc.label)}</td><td class="mono">${esc(fc.measured)}</td><td class="mono">${esc(fc.limit)}</td></tr>
             `).join('')}</tbody>
           </table>
         </div>`
      : '';
    return `
      <div class="item-drawer">
        <div class="tech-grid">
          <div class="tech-cell"><div class="tech-k">${esc(t('techSummaryMeta'))}</div><div class="tech-v">${ms.found_removable_count} → ${ms.remaining_removable_count}</div></div>
          <div class="tech-cell"><div class="tech-k">${esc(t('techSummarySsim'))}</div><div class="tech-v">${m.ssim} · ${m.psnr_db} dB</div></div>
          <div class="tech-cell"><div class="tech-k">${esc(t('techSummaryColor'))}</div><div class="tech-v">${m.delta_e_mean} / P99 ${m.delta_e_p99} / Max ${m.delta_e_max}</div></div>
          <div class="tech-cell"><div class="tech-k">${esc(t('techSummaryFlat'))}</div><div class="tech-v">ΔE ${m.flat_delta_e_mean} · Banding ${m.flat_banding_index}</div></div>
          <div class="tech-cell"><div class="tech-k">${esc(t('techSummaryKeep'))}</div><div class="tech-v">${inv.icc_preserved ? t('techYes') : t('techNo')} · ${inv.dimensions_actual[0]}×${inv.dimensions_actual[1]}</div></div>
          <div class="tech-cell"><div class="tech-k">${esc(t('techCornerMark'))}</div><div class="tech-v">${r.corner_mark && r.corner_mark.removed ? esc(t('techCornerRemoved', r.corner_mark.bbox[2])) : esc(t('techCornerNone'))}</div></div>
          <div class="tech-cell"><div class="tech-k">Border / Seam / Time</div><div class="tech-v">ΔL ${m.border_luma_shift} · ${m.seam_ratio} · ${r.elapsed_ms}ms</div></div>
        </div>
        ${failRows}
        <div class="drawer-foot">
          <p class="honest-micro">${esc(t('honestShort'))}</p>
          <button class="btn btn-secondary btn-sm js-dl-json" type="button">${esc(t('btnDownloadJson'))}</button>
        </div>
      </div>`;
  }
  return '';
}

function renderWorkspace() {
  const wrap = document.getElementById('workspaceWrap');
  const hasItems = state.items.length > 0;
  wrap.classList.toggle('visible', hasItems);
  if (!hasItems) return;

  const doneCount = state.items.filter(it => it.report).length;
  const hasDone = doneCount > 0;
  document.getElementById('wsCount').textContent = t('selectedCount', state.items.length);
  const runBtn = document.getElementById('runBtn');
  runBtn.disabled = state.running;
  runBtn.textContent = state.running ? t('btnProcessing') : t('btnProcess');
  // Show ZIP batch download ONLY when 2 or more processed images exist; < 2 images use single-file download
  document.getElementById('downloadAllBtn').style.display = (doneCount >= 2 && state.runtime !== 'desktop') ? 'inline-flex' : 'none';
  document.getElementById('exportCsvBtn').style.display = hasDone ? 'inline-flex' : 'none';

  const listEl = document.getElementById('itemList');
  listEl.innerHTML = state.items.map((it, idx) => {
    const ins = it.inspection;
    const rep = it.report;
    const name = rep ? rep.filename : (ins ? ins.filename : (it.path.split(/[\\/]/).pop() || 'image'));
    const dims = ins ? `${ins.width}×${ins.height}` : '';

    let badgeCls = '';
    let badgeTxt = t('statusPending');
    let lineTxt = ins ? t('hiddenTagsFound', ins.removable_count) : (it.error || t('statusError'));

    if (it.working) {
      badgeTxt = t('statusWorking');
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

    const thumbHtml = it.thumbUrl
      ? `<img class="item-thumb" src="${it.thumbUrl}" alt="" />`
      : `<div class="item-thumb" aria-hidden="true"></div>`;

    let primaryActions = '';
    if (rep) {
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

    const metaToggleLabel = it.expandedMode === 'meta' ? t('btnHideDetails') : t('btnViewMeta');
    const techToggleLabel = it.expandedMode === 'tech' ? t('btnHideDetails') : t('btnTechDetails');
    const subLinks = [];
    if (ins) subLinks.push(`<button class="text-toggle js-toggle-meta" data-idx="${idx}" type="button">${esc(metaToggleLabel)}</button>`);
    if (rep) subLinks.push(`<button class="text-toggle js-toggle-tech" data-idx="${idx}" type="button">${esc(techToggleLabel)}</button>`);

    return `
      <div class="item-card" data-idx="${idx}">
        <div class="item-main">
          ${thumbHtml}
          <div class="item-info">
            <div class="item-head-row">
              <span class="item-name" title="${esc(name)}">${esc(name)}</span>
              ${dims ? `<span style="font-size:12px;color:var(--ink-muted)">${dims}</span>` : ''}
              <span class="pill-status ${badgeCls}">${esc(badgeTxt)}</span>
              ${rep && rep.elapsed_ms ? `<span class="item-time-tag">${(rep.elapsed_ms / 1000).toFixed(1)}s</span>` : ''}
            </div>
            <div class="item-meta-line">${esc(lineTxt)}</div>
          </div>
          <div class="item-actions">${primaryActions}</div>
        </div>
        ${subLinks.length ? `<div class="item-sub-actions">${subLinks.join('')}</div>` : ''}
        ${renderDrawerHtml(it)}
      </div>`;
  }).join('');

  listEl.querySelectorAll('.js-dl-one').forEach(b => b.addEventListener('click', () => downloadItemOutput(state.items[Number(b.dataset.idx)])));
  listEl.querySelectorAll('.js-compare').forEach(b => b.addEventListener('click', () => openCompareModal(state.items[Number(b.dataset.idx)])));
  listEl.querySelectorAll('.js-toggle-meta').forEach(b => b.addEventListener('click', () => {
    const it = state.items[Number(b.dataset.idx)];
    it.expandedMode = it.expandedMode === 'meta' ? null : 'meta';
    renderWorkspace();
  }));
  listEl.querySelectorAll('.js-toggle-tech').forEach(b => b.addEventListener('click', () => {
    const it = state.items[Number(b.dataset.idx)];
    it.expandedMode = it.expandedMode === 'tech' ? null : 'tech';
    renderWorkspace();
  }));
  listEl.querySelectorAll('.js-dl-json').forEach(b => b.addEventListener('click', () => {
    const card = b.closest('.item-card');
    const it = state.items[Number(card.dataset.idx)];
    if (!it.report) return;
    const stem = it.report.filename.replace(/\.[^.]+$/, '');
    downloadBlob(new Blob([JSON.stringify(it.report, null, 2)], { type: 'application/json' }), `${stem}_report.json`);
  }));
  listEl.querySelectorAll('.js-retry-png').forEach(b => b.addEventListener('click', async () => {
    if (state.running) return;
    const it = state.items[Number(b.dataset.idx)];
    if (!it.file) return;
    state.running = true;
    it.working = true;
    renderWorkspace();
    try {
      const { outputBlob, report } = await processInBrowserOptimized(it.file, state.preset, { forcePng: true });
      it.outputBlob = outputBlob;
      it.report = report;
    } catch (err) {
      it.error = String(err);
    }
    it.working = false;
    state.running = false;
    renderWorkspace();
  }));
}

function setProgress(visible, text = '', pct = 0) {
  document.getElementById('wsProgress').classList.toggle('visible', visible);
  document.getElementById('progressText').textContent = text;
  document.getElementById('progressPct').textContent = `${pct}%`;
  document.getElementById('progressFill').style.width = `${pct}%`;
}

window.onBatchProgress = function (idx, total, filename, report) {
  setProgress(true, t('progressLabel', idx, total, filename), Math.round((idx / Math.max(1, total)) * 100));
  if (report) {
    const match = state.items.find(it => it.path === report.input_path);
    if (match) {
      match.working = false;
      match.report = report;
      if (state.runtime === 'localhost' && report.output_path) {
        match.afterServerUrl = `/api/file?path=${encodeURIComponent(report.output_path)}&t=${Date.now()}`;
      }
    }
    renderWorkspace();
  }
};

window.onBatchDone = function (summary) {
  state.running = false;
  setProgress(false);
  state.lastBatchDir = summary.output_dir || '';
  for (const rep of summary.reports || []) {
    const match = state.items.find(it => it.path === rep.input_path);
    if (match) {
      match.working = false;
      match.report = rep;
      if (state.runtime === 'localhost' && rep.output_path) {
        match.afterServerUrl = `/api/file?path=${encodeURIComponent(rep.output_path)}&t=${Date.now()}`;
      }
    }
  }
  renderWorkspace();
};

document.getElementById('runBtn').addEventListener('click', async () => {
  if (state.running || !state.items.length) return;
  state.running = true;
  state.items.forEach(it => { it.working = true; });
  renderWorkspace();
  setProgress(true, t('btnProcessing'), 5);

  if (state.runtime === 'desktop') {
    await window.pywebview.api.start_batch(state.items.map(i => i.path), state.outputDir, state.preset);
    return;
  }

  if (state.runtime === 'localhost') {
    const outVal = document.getElementById('outputPath').value.trim();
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
    if (!data.job_id) {
      state.running = false;
      state.items.forEach(it => { it.working = false; });
      setProgress(false);
      renderWorkspace();
      return;
    }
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
      setTimeout(poll, 250);
    };
    setTimeout(poll, 180);
    return;
  }

  // True Multi-Core Adaptive Web Worker Pool (Desktop up to 4 cores, Mobile memory-safe 1-2 cores)
  const todo = [];
  for (const it of state.items) {
    if (!it.file || it.error || (it.report && it.report.passed && it.report.preset_key === state.preset)) {
      it.working = false;
    } else {
      todo.push(it);
    }
  }

  const total = todo.length;
  if (total > 0) {
    const poolSize = computePoolSize(todo);
    const pool = ensureWorkerPool(poolSize);
    const concurrency = pool.length > 0 ? pool.length : 1;
    let nextIdx = 0;
    let doneCount = 0;

    setProgress(
      true,
      concurrency > 1 ? t('progressParallel', 0, total, concurrency) : t('progressLabel', 1, total, todo[0].file.name),
      5
    );

    const runWorkerSlot = async (slotIdx) => {
      const worker = pool[slotIdx] || null;
      while (nextIdx < total) {
        const myIdx = nextIdx++;
        const it = todo[myIdx];
        try {
          const { outputBlob, report } = await processInBrowserOptimized(it.file, state.preset, {}, worker);
          it.outputBlob = outputBlob;
          it.report = report;
        } catch (err) {
          it.error = String(err && err.message ? err.message : err);
        }
        it.working = false;
        doneCount++;
        const pct = Math.round((doneCount / total) * 100);
        setProgress(
          true,
          concurrency > 1 ? t('progressParallel', doneCount, total, concurrency) : t('progressLabel', doneCount, total, it.file.name),
          pct
        );
        renderWorkspace();
      }
    };

    await Promise.all(Array.from({ length: concurrency }, (_, s) => runWorkerSlot(s)));
    schedulePoolIdleCleanup();
  }

  state.running = false;
  setProgress(false);
  renderWorkspace();
});

window.addEventListener('pywebviewready', () => { detectRuntime(); applyLanguage(); });
window.addEventListener('DOMContentLoaded', () => {
  applyLanguage();
  setTimeout(() => { detectRuntime(); }, 30);
});
