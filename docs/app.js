import {
  HONESTY_STATEMENT,
  PRESETS,
  inspectBrowserFile,
  processBrowserFile,
} from './engine.js';

const isDesktop = () => Boolean(window.pywebview && window.pywebview.api);
const webSessionId = 's_' + Math.random().toString(36).slice(2, 10);

const state = {
  runtime: 'browser', // 'desktop' | 'localhost' | 'browser'
  preset: 'balanced',
  presetsMeta: PRESETS,
  defaultOutputDir: '',
  outputDir: '',
  lastBatchDir: '',
  lastReportHtml: '',
  items: [], // { id, path, file, beforeUrl, afterUrl, outputBlob, inspection, report, error }
  selectedIndex: -1,
  activeTab: 'before',
  running: false,
  comparePct: 50,
};

function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fmtBytes(n) {
  if (!n) return '0 B';
  if (n < 1024) return `${n} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1048576).toFixed(2)} MB`;
}

async function detectRuntimeAndInit() {
  const statusEl = document.getElementById('engineStatus');
  const outBar = document.getElementById('localOutputBar');
  const outInput = document.getElementById('outputPath');
  const pickOutBtn = document.getElementById('pickOutBtn');

  if (isDesktop()) {
    state.runtime = 'desktop';
    const info = await window.pywebview.api.get_app_info();
    state.presetsMeta = info.presets || PRESETS;
    statusEl.textContent = info.capabilities.tier_label;
    outBar.classList.add('visible');
    outInput.readOnly = true;
    outInput.placeholder = 'Tự động (thư mục con image_prep_output)';
    pickOutBtn.style.display = 'inline-flex';
    updatePresetUI();
    return;
  }

  // Probe local Python backend ONLY when served from localhost/127.0.0.1 (avoids 404 on static hosting)
  const isLocalHost = location.hostname === '127.0.0.1' || location.hostname === 'localhost';
  if (isLocalHost) {
    try {
      const res = await fetch('/api/info', { cache: 'no-store' });
      if (res.ok) {
        const ct = res.headers.get('content-type') || '';
        if (ct.includes('application/json')) {
          const info = await res.json();
          if (info && info.capabilities) {
            state.runtime = 'localhost';
            state.presetsMeta = info.presets || PRESETS;
            state.defaultOutputDir = info.default_output_dir || '';
            statusEl.textContent = info.capabilities.tier_label;
            outBar.classList.add('visible');
            outInput.value = state.defaultOutputDir;
            updatePresetUI();
            return;
          }
        }
      }
    } catch {
      // Fall through to 100% browser-local mode
    }
  }

  state.runtime = 'browser';
  state.presetsMeta = PRESETS;
  statusEl.textContent = 'Xử lý trực tiếp trên trình duyệt (cục bộ)';
  updatePresetUI();
}

function updatePresetUI() {
  document.querySelectorAll('#presetControl .seg-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.preset === state.preset);
  });
  const meta = state.presetsMeta[state.preset] || PRESETS[state.preset];
  if (meta) document.getElementById('presetDesc').textContent = meta.description;
}

document.querySelectorAll('#presetControl .seg-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    if (state.running) return;
    state.preset = btn.dataset.preset;
    updatePresetUI();
  });
});

// FAQ Accordion
document.querySelectorAll('.faq-q').forEach(btn => {
  btn.addEventListener('click', () => {
    const item = btn.closest('.faq-item');
    const isOpen = item.classList.toggle('open');
    const icon = btn.querySelector('.faq-icon');
    if (icon) icon.textContent = isOpen ? '−' : '+';
  });
});

// Legal & Policy Modal
const MODAL_CONTENT = {
  privacy: {
    title: 'Chính sách bảo mật',
    html: `
      <p>RemoveLayer được thiết kế theo nguyên tắc xử lý hoàn toàn cục bộ trên thiết bị của bạn.</p>
      <h3>1. Không tải ảnh lên máy chủ</h3>
      <p>Khi sử dụng phiên bản web tĩnh, mọi thao tác đọc metadata, điều chỉnh tín hiệu pixel và đo kiểm chất lượng diễn ra trong bộ nhớ trình duyệt. Không có tệp ảnh hay dữ liệu EXIF/GPS nào được gửi qua mạng.</p>
      <h3>2. Không lưu trữ &amp; không theo dõi</h3>
      <p>Công cụ không tạo tài khoản, không đặt cookie theo dõi quảng cáo và không thu thập dữ liệu sử dụng cá nhân. Khi bạn đóng trang hoặc xóa danh sách, dữ liệu tạm trong trình duyệt sẽ được giải phóng.</p>
      <h3>3. Bảo toàn file gốc</h3>
      <p>RemoveLayer không bao giờ ghi đè, xóa hay di chuyển ảnh gốc của bạn. File đã xử lý được tạo thành bản sao mới giữ nguyên tên file.</p>
    `,
  },
  terms: {
    title: 'Điều khoản sử dụng',
    html: `
      <p>Bằng việc truy cập và sử dụng RemoveLayer, bạn đồng ý tuân thủ các điều khoản sau:</p>
      <h3>1. Mục đích sử dụng hợp pháp</h3>
      <p>Bạn chịu trách nhiệm hoàn toàn về quyền sở hữu hợp pháp đối với các hình ảnh bạn xử lý và tuân thủ pháp luật hiện hành cũng như quy định bản quyền nơi bạn cư trú.</p>
      <h3>2. Không bảo đảm tuyệt đối ngoài phạm vi đo đạc</h3>
      <p>Công cụ được cung cấp theo nguyên trạng ("as-is"). RemoveLayer chỉ xác nhận những chỉ số kỹ thuật đo được thực tế (metadata trên file đích đã được làm sạch và các chỉ số chất lượng ảnh đạt ngưỡng đã chọn).</p>
      <h3>3. Trách nhiệm sao lưu</h3>
      <p>Mặc dù công cụ không ghi đè file gốc, người dùng vẫn nên giữ bản lưu trữ riêng cho các tài liệu hình ảnh quan trọng.</p>
    `,
  },
  disclaimer: {
    title: 'Phạm vi đo đạc & giới hạn kỹ thuật',
    html: `
      <p>${esc(HONESTY_STATEMENT)}</p>
      <h3>Tác giả &amp; Phát triển</h3>
      <p>Phát triển bởi <strong>VanKhoa</strong>. Mã nguồn hoạt động hoàn toàn cục bộ trên máy tính (Python) và trình duyệt web.</p>
    `,
  },
};

const modalEl = document.getElementById('legalModal');
function openModal(key) {
  const data = MODAL_CONTENT[key] || MODAL_CONTENT.terms;
  document.getElementById('modalTitle').textContent = data.title;
  document.getElementById('modalBody').innerHTML = data.html;
  modalEl.classList.add('open');
}
function closeModal() { modalEl.classList.remove('open'); }

document.querySelectorAll('[data-modal]').forEach(btn => {
  btn.addEventListener('click', () => openModal(btn.dataset.modal));
});
document.getElementById('closeModalBtn').addEventListener('click', closeModal);
document.getElementById('acceptModalBtn').addEventListener('click', closeModal);
modalEl.addEventListener('click', (e) => { if (e.target === modalEl) closeModal(); });

// File & Folder Input Handling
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
    const res = [];
    const next = prefix ? `${prefix}/${entry.name}` : entry.name;
    for (const child of all) res.push(...(await collectEntryFiles(child, next)));
    return res;
  }
  return [];
}

async function ingestBrowserFiles(fileEntries) {
  if (!fileEntries.length) return;
  const supported = /\.(jpe?g|png|webp|tiff?|bmp)$/i;
  const added = [];

  for (const { file, relPath } of fileEntries) {
    if (!supported.test(file.name) && !(file.type && file.type.startsWith('image/'))) continue;

    if (state.runtime === 'localhost') {
      try {
        const resp = await fetch('/api/inspect-upload', {
          method: 'POST',
          headers: {
            'X-Filename': encodeURIComponent(file.name),
            'X-Relative-Path': encodeURIComponent(relPath || file.name),
            'X-Session-Id': encodeURIComponent(webSessionId),
          },
          body: file,
        });
        const data = await resp.json();
        if (data.skipped) continue;
        added.push({
          id: data.path || `${file.name}_${Date.now()}_${Math.random()}`,
          path: data.path,
          file,
          beforeUrl: URL.createObjectURL(file),
          afterUrl: null,
          outputBlob: null,
          inspection: data.inspection,
          report: null,
          error: data.error || null,
        });
      } catch (err) {
        added.push({
          id: `${file.name}_${Date.now()}`,
          path: file.name,
          file,
          beforeUrl: null,
          afterUrl: null,
          outputBlob: null,
          inspection: null,
          report: null,
          error: String(err),
        });
      }
    } else {
      try {
        const { inspection } = await inspectBrowserFile(file);
        added.push({
          id: `${relPath || file.name}_${file.size}_${file.lastModified}`,
          path: relPath || file.name,
          file,
          beforeUrl: URL.createObjectURL(file),
          afterUrl: null,
          outputBlob: null,
          inspection,
          report: null,
          error: null,
        });
      } catch (err) {
        added.push({
          id: `${file.name}_${Date.now()}`,
          path: file.name,
          file,
          beforeUrl: null,
          afterUrl: null,
          outputBlob: null,
          inspection: null,
          report: null,
          error: String(err),
        });
      }
    }
  }

  mergeItems(added);
}

function mergeItems(newItems) {
  const existing = new Set(state.items.map(i => i.id));
  for (const it of newItems) {
    if (!existing.has(it.id)) {
      state.items.push(it);
      existing.add(it.id);
    }
  }
  if (state.selectedIndex === -1 && state.items.length > 0) state.selectedIndex = 0;
  renderAll();
  if (state.items.length > 0) {
    document.getElementById('workspaceSection').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

window.onNativeFilesDropped = function (items) {
  if (state.running) return;
  const mapped = items.map(it => ({
    id: it.path,
    path: it.path,
    file: null,
    beforeUrl: null,
    afterUrl: null,
    outputBlob: null,
    inspection: it.inspection,
    report: null,
    error: it.error || null,
  }));
  mergeItems(mapped);
};

document.getElementById('pickFilesBtn').addEventListener('click', async (e) => {
  e.stopPropagation();
  if (state.running) return;
  if (state.runtime === 'desktop') {
    const res = await window.pywebview.api.pick_files();
    if (res && res.items) window.onNativeFilesDropped(res.items);
  } else {
    document.getElementById('webFileInput').click();
  }
});

document.getElementById('pickFolderBtn').addEventListener('click', async (e) => {
  e.stopPropagation();
  if (state.running) return;
  if (state.runtime === 'desktop') {
    const res = await window.pywebview.api.pick_folder();
    if (res && res.items) window.onNativeFilesDropped(res.items);
  } else {
    document.getElementById('webFolderInput').click();
  }
});

document.getElementById('dropzone').addEventListener('click', () => {
  if (state.running) return;
  document.getElementById('pickFilesBtn').click();
});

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
  document.addEventListener(evt, e => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });
});
document.addEventListener('dragleave', e => {
  e.preventDefault();
  dropzone.classList.remove('dragover');
});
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
  if (state.runtime === 'desktop') {
    await window.pywebview.api.open_directory(target);
  } else if (state.runtime === 'localhost') {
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
    if (it.beforeUrl) URL.revokeObjectURL(it.beforeUrl);
    if (it.afterUrl && it.afterUrl.startsWith('blob:')) URL.revokeObjectURL(it.afterUrl);
  }
  state.items = [];
  state.selectedIndex = -1;
  renderAll();
});

// Tabs
function setTab(tab) {
  state.activeTab = tab;
  document.getElementById('tabBefore').classList.toggle('active', tab === 'before');
  document.getElementById('tabAfter').classList.toggle('active', tab === 'after');
  document.getElementById('tabCompare').classList.toggle('active', tab === 'compare');
  renderDetail();
}
document.getElementById('tabBefore').addEventListener('click', () => setTab('before'));
document.getElementById('tabAfter').addEventListener('click', () => setTab('after'));
document.getElementById('tabCompare').addEventListener('click', () => setTab('compare'));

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

document.getElementById('downloadAllBtn').addEventListener('click', () => {
  const doneItems = state.items.filter(it => it.report);
  doneItems.forEach((it, idx) => {
    setTimeout(() => {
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
    }, idx * 180);
  });
});

document.getElementById('exportCsvBtn').addEventListener('click', () => {
  const done = state.items.filter(it => it.report).map(it => it.report);
  if (!done.length) return;
  const cols = ['filename', 'status', 'preset_key', 'found_metadata', 'remaining_metadata', 'ssim', 'psnr_db', 'delta_e_mean', 'delta_e_max', 'flat_delta_e_mean', 'flat_delta_e_p99', 'flat_banding_index', 'seam_ratio', 'icc_preserved', 'dpi_preserved'];
  const lines = [cols.join(',')];
  for (const r of done) {
    const m = r.quality_gate.metrics;
    const row = [
      `"${String(r.filename).replace(/"/g, '""')}"`,
      r.status,
      r.preset_key,
      r.metadata_summary.found_removable_count,
      r.metadata_summary.remaining_removable_count,
      m.ssim,
      m.psnr_db,
      m.delta_e_mean,
      m.delta_e_max,
      m.flat_delta_e_mean,
      m.flat_delta_e_p99,
      m.flat_banding_index,
      m.seam_ratio,
      r.invariants.icc_preserved,
      r.invariants.dpi_preserved,
    ];
    lines.push(row.join(','));
  }
  downloadBlob(new Blob(['\ufeff' + lines.join('\n')], { type: 'text/csv;charset=utf-8' }), 'removelayer_report.csv');
});

// Rendering
function renderAll() {
  const sec = document.getElementById('workspaceSection');
  sec.classList.toggle('visible', state.items.length > 0);
  document.getElementById('queueTitle').textContent = `Danh sách ảnh (${state.items.length})`;
  document.getElementById('runBtn').disabled = state.running || state.items.length === 0;
  const hasDone = state.items.some(it => it.report);
  document.getElementById('exportCsvBtn').disabled = !hasDone;
  document.getElementById('downloadAllBtn').disabled = !hasDone || state.runtime === 'desktop';
  renderQueue();
  renderDetail();
}

function renderQueue() {
  const listEl = document.getElementById('queueList');
  listEl.innerHTML = state.items.map((it, idx) => {
    const ins = it.inspection;
    const name = ins ? ins.filename : (it.path.split(/[\\/]/).pop() || 'image');
    const sub = ins
      ? `${ins.width}×${ins.height} · ${ins.removable_count} mục metadata`
      : (it.error || 'Lỗi đọc file');
    let badgeText = 'Chờ xử lý';
    let badgeCls = '';
    if (it.error) { badgeText = 'Lỗi'; badgeCls = 'fail'; }
    else if (it.report) {
      badgeText = it.report.passed ? 'Đạt' : 'Không đạt';
      badgeCls = it.report.passed ? 'pass' : 'fail';
    }
    return `
      <div class="queue-item ${idx === state.selectedIndex ? 'selected' : ''}" data-idx="${idx}">
        <div class="queue-info">
          <div class="queue-name" title="${esc(name)}">${esc(name)}</div>
          <div class="queue-sub">${esc(sub)}</div>
        </div>
        <span class="status-badge ${badgeCls}">${badgeText}</span>
      </div>`;
  }).join('');

  listEl.querySelectorAll('.queue-item').forEach(el => {
    el.addEventListener('click', () => {
      state.selectedIndex = Number(el.dataset.idx);
      renderQueue();
      renderDetail();
    });
  });
}

function renderDetail() {
  const body = document.getElementById('detailBody');
  const titleEl = document.getElementById('detailTitle');
  if (state.selectedIndex < 0 || state.selectedIndex >= state.items.length) {
    titleEl.textContent = 'Chi tiết ảnh';
    body.innerHTML = '<div class="honest-note">Chọn một ảnh trong danh sách để xem thông tin chi tiết.</div>';
    return;
  }

  const it = state.items[state.selectedIndex];
  const ins = it.inspection;
  titleEl.textContent = ins ? ins.filename : it.path;

  if (it.error) {
    body.innerHTML = `<div class="honest-note">Không thể đọc file: ${esc(it.error)}</div>`;
    return;
  }

  if (state.activeTab === 'before') {
    const dpiStr = ins.dpi ? `${ins.dpi[0]} × ${ins.dpi[1]}` : 'Không khai báo';
    const iccStr = ins.has_icc ? `${ins.icc_name || 'ICC'} (${fmtBytes(ins.icc_size_bytes)})` : 'Không có';
    const rows = ins.items.length
      ? ins.items.map(row => `
          <tr>
            <td>${esc(row.category)}</td>
            <td>${esc(row.source)}</td>
            <td class="mono">${esc(row.key)}</td>
            <td class="mono">${esc(row.value)}</td>
            <td class="${row.action === 'preserve' ? 'act-preserve' : 'act-remove'}">${row.action === 'preserve' ? 'Giữ nguyên' : 'Sẽ xóa'}</td>
          </tr>`).join('')
      : '<tr><td colspan="5" style="color:var(--text-muted)">Không tìm thấy trường metadata hay provenance nào trong file này.</td></tr>';

    body.innerHTML = `
      <div class="metrics-grid">
        <div class="metric-box"><div class="metric-k">Kích thước</div><div class="metric-v">${ins.width} × ${ins.height}</div></div>
        <div class="metric-box"><div class="metric-k">Hệ màu / Alpha</div><div class="metric-v">${esc(ins.color_mode)} · ${ins.has_alpha ? 'Có Alpha' : 'Không'}</div></div>
        <div class="metric-box"><div class="metric-k">Hướng ảnh</div><div class="metric-v">${ins.orientation}${ins.orientation !== 1 ? ' (sẽ chuẩn hóa)' : ' (chuẩn)'}</div></div>
        <div class="metric-box"><div class="metric-k">ICC / DPI</div><div class="metric-v">${esc(iccStr)} · ${esc(dpiStr)}</div></div>
      </div>
      <div class="table-wrap">
        <div class="table-head">
          <span>Thông tin provenance &amp; metadata tìm thấy</span>
          <span>${ins.removable_count} trường sẽ loại bỏ</span>
        </div>
        <table>
          <thead><tr><th>Nhóm</th><th>Nguồn</th><th>Trường</th><th>Giá trị</th><th>Xử lý</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    `;
    return;
  }

  const rep = it.report;
  if (!rep) {
    body.innerHTML = '<div class="honest-note">Ảnh này chưa được xử lý. Nhấn nút <strong>Xử lý tất cả</strong> ở thanh trên để bắt đầu.</div>';
    return;
  }

  if (state.activeTab === 'compare') {
    if (!it.beforeUrl || !it.afterUrl) {
      body.innerHTML = '<div class="honest-note">Chế độ so sánh trực quan khả dụng cho ảnh xử lý qua trình duyệt hoặc localhost.</div>';
      return;
    }
    body.innerHTML = `
      <div id="compareBox" class="compare-box">
        <img src="${it.beforeUrl}" alt="Ảnh gốc" draggable="false" />
        <div id="compareAfterWrap" class="compare-after-wrap" style="clip-path: inset(0 0 0 ${state.comparePct}%);">
          <img src="${it.afterUrl}" alt="Ảnh sau xử lý" draggable="false" />
        </div>
        <div id="compareDivider" class="compare-divider" style="left: ${state.comparePct}%;">
          <div class="compare-handle">↔</div>
        </div>
      </div>
      <div class="compare-labels">
        <span>Trái: Ảnh gốc</span>
        <span>Phải: Ảnh sau xử lý (SSIM ${rep.quality_gate.metrics.ssim} · ΔE TB ${rep.quality_gate.metrics.delta_e_mean})</span>
      </div>
    `;
    wireCompareSlider();
    return;
  }

  // Report tab
  const m = rep.quality_gate.metrics;
  const inv = rep.invariants;
  const ms = rep.metadata_summary;
  const dlHtml = it.outputBlob
    ? `<button id="dlSingleBtn" class="btn btn-primary btn-sm" type="button">Tải ảnh đã xử lý</button>
       <button id="dlJsonBtn" class="btn btn-secondary btn-sm" type="button">Tải báo cáo JSON</button>`
    : (state.runtime === 'localhost' && rep.output_path
      ? `<a class="btn btn-primary btn-sm" href="/api/file?download=1&path=${encodeURIComponent(rep.output_path)}">Tải ảnh đã xử lý</a>
         <button id="dlJsonBtn" class="btn btn-secondary btn-sm" type="button">Tải báo cáo JSON</button>`
      : `<button id="dlJsonBtn" class="btn btn-secondary btn-sm" type="button">Tải báo cáo JSON</button>`);

  const failTable = rep.quality_gate.failed_checks.length
    ? `<div class="table-wrap">
         <div class="table-head"><span>Tiêu chí không đạt ngưỡng</span></div>
         <table>
           <thead><tr><th>Chỉ số</th><th>Đo được</th><th>Ngưỡng</th></tr></thead>
           <tbody>${rep.quality_gate.failed_checks.map(fc => `
             <tr><td>${esc(fc.label)}</td><td class="mono">${esc(fc.measured)}</td><td class="mono">${esc(fc.limit)}</td></tr>
           `).join('')}</tbody>
         </table>
       </div>`
    : '';

  body.innerHTML = `
    <div class="status-banner ${rep.passed ? 'pass' : 'fail'}">
      <div>
        <strong>${rep.passed ? 'Đạt ngưỡng kiểm định chất lượng' : 'Không đạt ngưỡng — đã trả về ảnh gốc'}</strong>
        <div style="font-size:12px;color:var(--text-secondary);margin-top:2px;">
          ${esc(rep.preset_name)} · ${rep.elapsed_ms} ms · Nội dung: ${esc(rep.content_profile.content_class)} · Cường độ: ${rep.selected_params ? rep.selected_params.strength_scale : 0}×
        </div>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">${dlHtml}</div>
    </div>

    <div class="metrics-grid">
      <div class="metric-box"><div class="metric-k">Metadata (trước → sau)</div><div class="metric-v">${ms.found_removable_count} → ${ms.remaining_removable_count}</div></div>
      <div class="metric-box"><div class="metric-k">SSIM / PSNR</div><div class="metric-v">${m.ssim} · ${m.psnr_db} dB</div></div>
      <div class="metric-box"><div class="metric-k">ICC / DPI</div><div class="metric-v">${inv.icc_preserved ? 'Giữ nguyên' : 'Lỗi'} / ${inv.dpi_preserved ? 'Giữ nguyên' : 'Lỗi'}</div></div>
      <div class="metric-box"><div class="metric-k">Kích thước / Alpha</div><div class="metric-v">${inv.dimensions_actual[0]}×${inv.dimensions_actual[1]} · ${inv.alpha_preserved ? 'OK' : 'Lỗi'}</div></div>
    </div>

    ${failTable}

    <div class="table-wrap">
      <div class="table-head">
        <span>Số liệu chất lượng đo trên file xuất cuối</span>
        <span>${rep.attempts_count} vòng tự hiệu chỉnh</span>
      </div>
      <table>
        <thead><tr><th>Hạng mục</th><th>Giá trị đo được</th><th>Chi tiết</th></tr></thead>
        <tbody>
          <tr><td>Cấu trúc ảnh (Q1)</td><td class="mono">SSIM = ${m.ssim} · PSNR = ${m.psnr_db} dB</td><td>Biến đổi pixel RMS = ${m.signal_rms_diff}</td></tr>
          <tr><td>Sai lệch màu toàn ảnh (Q2)</td><td class="mono">ΔE2000 TB = ${m.delta_e_mean} · P99 = ${m.delta_e_p99} · Max = ${m.delta_e_max}</td><td>CIEDE2000 trên ảnh đích</td></tr>
          <tr><td>Vùng phẳng / nền trơn (Q3)</td><td class="mono">ΔE2000 TB = ${m.flat_delta_e_mean} · P99 = ${m.flat_delta_e_p99} · Max = ${m.flat_delta_e_max}</td><td>Tỷ lệ vùng phẳng ${(m.flat_pixel_ratio * 100).toFixed(1)}%</td></tr>
          <tr><td>Banding &amp; hạt vùng trơn (Q4)</td><td class="mono">Banding = ${m.flat_banding_index} · Nhiễu phẳng = ${m.flat_noise_delta}</td><td>Kiểm soát riêng trên vùng phẳng</td></tr>
          <tr><td>Viền mép &amp; đường nối (Q4)</td><td class="mono">Lệch sáng viền = ${m.border_luma_shift} · ΔE viền = ${m.border_delta_e_p99} · Đường nối = ${m.seam_ratio}</td><td>Viền 4px và lưới 8px</td></tr>
          <tr><td>Chi tiết vùng texture (Q4)</td><td class="mono">Giữ chi tiết = ${m.texture_detail_retention}</td><td>${m.has_texture_region ? 'Đo trên vùng texture dày' : 'Ảnh ít texture dày'}</td></tr>
        </tbody>
      </table>
    </div>

    <div class="honest-note">${esc(rep.honesty_statement)}</div>
  `;

  const dlSingle = document.getElementById('dlSingleBtn');
  if (dlSingle && it.outputBlob) {
    dlSingle.addEventListener('click', () => downloadBlob(it.outputBlob, rep.filename));
  }
  const dlJson = document.getElementById('dlJsonBtn');
  if (dlJson) {
    dlJson.addEventListener('click', () => {
      const stem = rep.filename.replace(/\.[^.]+$/, '');
      downloadBlob(new Blob([JSON.stringify(rep, null, 2)], { type: 'application/json' }), `${stem}_report.json`);
    });
  }
}

function wireCompareSlider() {
  const box = document.getElementById('compareBox');
  const wrap = document.getElementById('compareAfterWrap');
  const div = document.getElementById('compareDivider');
  if (!box || !wrap || !div) return;
  let dragging = false;

  const updatePos = (clientX) => {
    const rect = box.getBoundingClientRect();
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    state.comparePct = pct;
    wrap.style.clipPath = `inset(0 0 0 ${pct}%)`;
    div.style.left = `${pct}%`;
  };

  box.addEventListener('pointerdown', (e) => {
    dragging = true;
    box.setPointerCapture(e.pointerId);
    updatePos(e.clientX);
  });
  box.addEventListener('pointermove', (e) => {
    if (dragging) updatePos(e.clientX);
  });
  box.addEventListener('pointerup', () => { dragging = false; });
}

// Progress & Batch Processing
function setProgress(visible, text = '', pct = 0) {
  document.getElementById('progressStrip').classList.toggle('visible', visible);
  document.getElementById('progressText').textContent = text;
  document.getElementById('progressPct').textContent = `${pct}%`;
  document.getElementById('progressFill').style.width = `${pct}%`;
}

window.onBatchProgress = function (idx, total, filename, report) {
  const pct = Math.round((idx / Math.max(1, total)) * 100);
  setProgress(true, `Đang xử lý (${idx}/${total}): ${filename}`, pct);
  if (report) {
    const match = state.items.find(it => it.path === report.input_path);
    if (match) {
      match.report = report;
      if (state.runtime === 'localhost' && report.output_path) {
        match.afterUrl = `/api/file?path=${encodeURIComponent(report.output_path)}&t=${Date.now()}`;
      }
    }
    renderQueue();
    if (state.selectedIndex >= 0 && state.items[state.selectedIndex] === match) renderDetail();
  }
};

window.onBatchDone = function (summary) {
  state.running = false;
  setProgress(false);
  document.getElementById('runBtn').textContent = 'Xử lý tất cả';
  state.lastBatchDir = summary.output_dir || '';
  state.lastReportHtml = summary.report_html_path || '';
  for (const rep of summary.reports || []) {
    const match = state.items.find(it => it.path === rep.input_path);
    if (match) {
      match.report = rep;
      if (state.runtime === 'localhost' && rep.output_path) {
        match.afterUrl = `/api/file?path=${encodeURIComponent(rep.output_path)}&t=${Date.now()}`;
      }
    }
  }
  state.activeTab = 'after';
  document.getElementById('tabBefore').classList.remove('active');
  document.getElementById('tabAfter').classList.add('active');
  document.getElementById('tabCompare').classList.remove('active');
  renderAll();
};

document.getElementById('runBtn').addEventListener('click', async () => {
  if (state.running || !state.items.length) return;
  state.running = true;
  document.getElementById('runBtn').disabled = true;
  document.getElementById('runBtn').textContent = 'Đang xử lý...';
  setProgress(true, 'Đang khởi tạo...', 0);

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
      setProgress(false);
      document.getElementById('runBtn').textContent = 'Xử lý tất cả';
      renderAll();
      return;
    }
    const poll = async () => {
      const jr = await fetch(`/api/jobs/${data.job_id}`);
      const job = await jr.json();
      if (job.reports && job.reports.length) {
        const lastRep = job.reports[job.reports.length - 1];
        window.onBatchProgress(job.idx, job.total, job.current_file || lastRep.filename, lastRep);
      }
      if (job.status === 'done' && job.summary) {
        window.onBatchDone(job.summary);
        return;
      }
      if (job.status === 'error') {
        state.running = false;
        setProgress(false);
        document.getElementById('runBtn').textContent = 'Xử lý tất cả';
        renderAll();
        return;
      }
      setTimeout(poll, 300);
    };
    setTimeout(poll, 200);
    return;
  }

  // Browser-local processing loop (100% client-side, zero upload)
  const total = state.items.length;
  for (let i = 0; i < total; i++) {
    const it = state.items[i];
    if (!it.file || it.error) continue;
    setProgress(true, `Đang xử lý (${i + 1}/${total}): ${it.file.name}`, Math.round((i / total) * 100));
    await new Promise(r => setTimeout(r, 15)); // yield UI paint
    try {
      const { outputBlob, report } = await processBrowserFile(it.file, state.preset);
      it.outputBlob = outputBlob;
      if (it.afterUrl && it.afterUrl.startsWith('blob:')) URL.revokeObjectURL(it.afterUrl);
      it.afterUrl = URL.createObjectURL(outputBlob);
      it.report = report;
    } catch (err) {
      it.error = String(err);
    }
    setProgress(true, `Hoàn tất (${i + 1}/${total}): ${it.file.name}`, Math.round(((i + 1) / total) * 100));
    renderQueue();
    if (state.selectedIndex === i) renderDetail();
  }

  state.running = false;
  setProgress(false);
  document.getElementById('runBtn').textContent = 'Xử lý tất cả';
  setTab('after');
  renderAll();
});

window.addEventListener('pywebviewready', detectRuntimeAndInit);
window.addEventListener('DOMContentLoaded', () => {
  setTimeout(() => { detectRuntimeAndInit(); }, 40);
});
