/**
 * RemoveLayer v8 — Polarity-Agnostic 3-Channel RGB Physics + StarNet-32 Neural Verifier.
 * 1:1 browser port of image_prep/corner_mark_cleaner.py (100% offline, zero external deps).
 */

import { verifyCandidateStarNetJS } from './starnet_model.js?v=19';

const WM_WHITE = 252.2;
const MAX_ALPHA_CLAMP = 0.93;
const MAX_AUTO_OPACITY = 0.925;

const PREMULT_48_B64 =
  'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAABDQwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABNNTRQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACxNTSsAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAENNTUgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAE01NTU0UAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAME1NTU06AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAKTU1NTU1NCgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAwTU1NTU1NMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAApNTU1NTU1NTRQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAENNTU1NTU1NTToAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAJk1NTU1NTU1NTU0iAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAKTU1NTU1NTU1NTU1IDgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAApDTU1NTU1NTU1NTU1NQwUAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAD5NTU1NTU1NTU1NTU1NTToAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAME1NTU1NTU1NTU1NTU1NTU0wAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAwTU1NTU1NTU1NTU1NTU1NTU1NMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABTpNTU1NTU1NTU1NTU1NTU1NTU1NTT4KAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAPQ01NTU1NTU1NTU1NTU1NTU1NTU1NTU1DCgAAAAAAAAAAAAAAAAAAAAAAAAAAACJITU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTScAAAAAAAAAAAAAAAAAAAAAAAAUOk1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1DCgAAAAAAAAAAAAAAAAAACjBNTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTTAKAAAAAAAAAAAAABQ6TU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NMBQAAAAAABQrSE1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1DKxQAQ01NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1DRE1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1EABMrRE1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1JKxMAAAAAABMwTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NOhMAAAAAAAAAAAAACjBNTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTTAKAAAAAAAAAAAAAAAAAAAKRE1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU06EwAAAAAAAAAAAAAAAAAAAAAAACZNTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NSSEAAAAAAAAAAAAAAAAAAAAAAAAAAAAKRE1NTU1NTU1NTU1NTU1NTU1NTU1NTU1EDwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACj9NTU1NTU1NTU1NTU1NTU1NTU1NTToFAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAwTU1NTU1NTU1NTU1NTU1NTU1NMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAME1NTU1NTU1NTU1NTU1NTU0wAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADpNTU1NTU1NTU1NTU1NTT8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAVETU1NTU1NTU1NTU1NRAoAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAPSU1NTU1NTU1NTU1NCgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIk1NTU1NTU1NTU0nAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADpNTU1NTU1NTUQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABNNTU1NTU1NTQoAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAwTU1NTU1NMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAKTU1NTU1NCgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAOk1NTU0wAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAE01NTU0UAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAElNTUQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACxNTSsAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABNNTRQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABERAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA';

// D4-symmetric native 96x96 unit alpha octant (1176 bytes, synchronous decode)
const UNIT_96_OCT_B64 =
  'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAG3qAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAX//8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAWf//AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAnv//AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADl//8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA+////AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACS////AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAOP///8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAD7/////AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAALP/////AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAd//////8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAi///////AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAS8fz/////AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAHz///z8//8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA/n////////AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIv/////////AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAe+f////////8AAAAAAAAAAAAAAAAAAAAAAAAAAAAApP/8/P//////AAAAAAAAAAAAAAAAAAAAAAAAAABK//z8/P//////AAAAAAAAAAAAAAAAAAAAAAAACt7///////////8AAAAAAAAAAAAAAAAAAAAAAIr/////////////AAAAAAAAAAAAAAAAAAAAOP//////////////AAAAAAAAAAAAAAAAABve//////////////8AAAAAAAAAAAAAAACn////////////////AAAAAAAAAAAAAHz/////////////////AAAAAAAAAABC//////////////////8AAAAAAAAg8v//////////////////AAAAACDh////////////////////AAAg3v////////////////////8P2////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////P/8/Pz7/Pz7';

function decodeB64Bytes(b64) {
  if (typeof Buffer !== 'undefined') {
    const b = Buffer.from(b64, 'base64');
    return new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
  }
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

const ALPHA_48 = (() => {
  const bytes = decodeB64Bytes(PREMULT_48_B64);
  const out = new Float32Array(48 * 48);
  for (let i = 0; i < out.length; i++) out[i] = Math.min(MAX_ALPHA_CLAMP, bytes[i] / WM_WHITE);
  return out;
})();

const ALPHA_PEAK = (() => {
  let mx = 0;
  for (let i = 0; i < ALPHA_48.length; i++) if (ALPHA_48[i] > mx) mx = ALPHA_48[i];
  return mx || 0.3053;
})();

const UNIT_48 = (() => {
  const out = new Float32Array(48 * 48);
  const inv = 1.0 / Math.max(ALPHA_PEAK, 1e-6);
  for (let i = 0; i < out.length; i++) {
    const v = ALPHA_48[i] * inv;
    out[i] = v < 0 ? 0 : (v > 1 ? 1 : v);
  }
  return out;
})();

const UNIT_96 = (() => {
  const oct = decodeB64Bytes(UNIT_96_OCT_B64);
  const q48 = new Float32Array(48 * 48);
  let idx = 0;
  for (let y = 0; y < 48; y++) {
    for (let x = y; x < 48; x++) {
      const v = oct[idx++] / 255.0;
      q48[y * 48 + x] = v;
      q48[x * 48 + y] = v;
    }
  }
  const out = new Float32Array(96 * 96);
  for (let y = 0; y < 48; y++) {
    for (let x = 0; x < 48; x++) {
      const v = q48[y * 48 + x];
      out[y * 96 + x] = v;
      out[y * 96 + (95 - x)] = v;
      out[(95 - y) * 96 + x] = v;
      out[(95 - y) * 96 + (95 - x)] = v;
    }
  }
  return out;
})();

function edt1dSq(f, n, out) {
  const v = new Int32Array(n);
  const z = new Float32Array(n + 1);
  let k = 0;
  v[0] = 0;
  z[0] = -1e20;
  z[1] = 1e20;
  for (let q = 1; q < n; q++) {
    const fq = f[q];
    let s;
    while (true) {
      const vk = v[k];
      s = ((fq + q * q) - (f[vk] + vk * vk)) / (2.0 * (q - vk));
      if (s <= z[k]) k--;
      else break;
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = 1e20;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const d = q - v[k];
    out[q] = d * d + f[v[k]];
  }
}

function buildSdfFromUnit(unitMask, N) {
  const inside = new Uint8Array(N * N);
  for (let i = 0; i < N * N; i++) if (unitMask[i] >= 0.5) inside[i] = 1;
  const edt2d = (targetVal) => {
    const g = new Float32Array(N * N);
    for (let i = 0; i < N * N; i++) g[i] = inside[i] === targetVal ? 0.0 : 1e12;
    const colIn = new Float32Array(N), colOut = new Float32Array(N);
    for (let x = 0; x < N; x++) {
      for (let y = 0; y < N; y++) colIn[y] = g[y * N + x];
      edt1dSq(colIn, N, colOut);
      for (let y = 0; y < N; y++) g[y * N + x] = colOut[y];
    }
    const rowIn = new Float32Array(N), rowOut = new Float32Array(N);
    for (let y = 0; y < N; y++) {
      const base = y * N;
      for (let x = 0; x < N; x++) rowIn[x] = g[base + x];
      edt1dSq(rowIn, N, rowOut);
      for (let x = 0; x < N; x++) g[base + x] = Math.sqrt(rowOut[x]);
    }
    return g;
  };
  const dIn = edt2d(0);
  const dOut = edt2d(1);
  const sdf = new Float32Array(N * N);
  for (let i = 0; i < N * N; i++) {
    const c = unitMask[i];
    if (c > 0.01 && c < 0.99) sdf[i] = c - 0.5;
    else sdf[i] = inside[i] ? (dIn[i] - 0.5) : -(dOut[i] - 0.5);
  }
  return sdf;
}

const SDF_48 = buildSdfFromUnit(UNIT_48, 48);
let _sdf96Cache = null;
function getSdf96() {
  if (!_sdf96Cache) _sdf96Cache = buildSdfFromUnit(UNIT_96, 96);
  return _sdf96Cache;
}

const templateCache = new Map();

function sobelXY(plane, w, h) {
  const gx = new Float32Array(w * h);
  const gy = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y + 1 < h ? y + 1 : h - 1;
    const r0 = ym * w, r1 = y * w, r2 = yp * w;
    for (let x = 0; x < w; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < w ? x + 1 : w - 1;
      const tl = plane[r0 + xm], tc = plane[r0 + x], tr = plane[r0 + xp];
      const ml = plane[r1 + xm], mr = plane[r1 + xp];
      const bl = plane[r2 + xm], bc = plane[r2 + x], br = plane[r2 + xp];
      gx[r1 + x] = (-tl + tr - 2 * ml + 2 * mr - bl + br) * 0.25;
      gy[r1 + x] = (-tl - 2 * tc - tr + bl + 2 * bc + br) * 0.25;
    }
  }
  return { gx, gy };
}

function sepGaussianBlur2d(arr, w, h, sigma, edgeClamp = false) {
  if (sigma <= 0.04) return arr;
  const rad = Math.max(1, Math.ceil(2.6 * sigma));
  const kLen = 2 * rad + 1;
  const k = new Float32Array(kLen);
  let kSum = 0;
  for (let i = -rad; i <= rad; i++) {
    const v = Math.exp(-0.5 * (i / sigma) ** 2);
    k[i + rad] = v;
    kSum += v;
  }
  for (let i = 0; i < kLen; i++) k[i] /= kSum;

  const tmp = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -rad; i <= rad; i++) {
        let sx = x + i;
        if (sx < 0 || sx >= w) {
          if (!edgeClamp) continue;
          sx = sx < 0 ? 0 : w - 1;
        }
        acc += arr[row + sx] * k[i + rad];
      }
      tmp[row + x] = acc;
    }
  }
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -rad; i <= rad; i++) {
        let sy = y + i;
        if (sy < 0 || sy >= h) {
          if (!edgeClamp) continue;
          sy = sy < 0 ? 0 : h - 1;
        }
        acc += tmp[sy * w + x] * k[i + rad];
      }
      out[row + x] = acc;
    }
  }
  return out;
}

function renderUnitSdf(outSize, starSize, dx = 0, dy = 0, blurSigma = 0, pad = 0, edgeWidth = 1.0, shapeId = 0) {
  if (
    shapeId === 0 &&
    Math.abs(starSize - 48) < 0.015 &&
    Math.abs(dx) < 0.015 &&
    Math.abs(dy) < 0.015 &&
    blurSigma < 0.04 &&
    Math.abs(edgeWidth - 1.0) < 0.02 &&
    outSize === 48 + 2 * pad
  ) {
    if (pad === 0) return new Float32Array(UNIT_48);
    const out = new Float32Array(outSize * outSize);
    for (let y = 0; y < 48; y++) {
      const dstRow = (y + pad) * outSize + pad;
      const srcRow = y * 48;
      for (let x = 0; x < 48; x++) out[dstRow + x] = UNIT_48[srcRow + x];
    }
    return out;
  }

  if (
    shapeId === 1 &&
    Math.abs(starSize - 96) < 0.015 &&
    Math.abs(dx) < 0.015 &&
    Math.abs(dy) < 0.015 &&
    blurSigma < 0.04 &&
    Math.abs(edgeWidth - 1.0) < 0.02 &&
    outSize === 96 + 2 * pad
  ) {
    if (pad === 0) return new Float32Array(UNIT_96);
    const out = new Float32Array(outSize * outSize);
    for (let y = 0; y < 96; y++) {
      const dstRow = (y + pad) * outSize + pad;
      const srcRow = y * 96;
      for (let x = 0; x < 96; x++) out[dstRow + x] = UNIT_96[srcRow + x];
    }
    return out;
  }

  const refSz = shapeId === 1 ? 96 : 48;
  const refLim = refSz - 1;
  const sdfRef = shapeId === 1 ? getSdf96() : SDF_48;
  const out = new Float32Array(outSize * outSize);
  const scale = refSz / starSize;
  const invScale = starSize / refSz;
  const ew = Math.max(0.85, edgeWidth);
  const sampleSdf = (ix, iy) => {
    const cx = ix < 0 ? 0 : (ix > refLim ? refLim : ix);
    const cy = iy < 0 ? 0 : (iy > refLim ? refLim : iy);
    const val = sdfRef[cy * refSz + cx];
    const ox = ix < 0 ? -ix : (ix > refLim ? ix - refLim : 0);
    const oy = iy < 0 ? -iy : (iy > refLim ? iy - refLim : 0);
    return (ox === 0 && oy === 0) ? val : (val - Math.hypot(ox, oy));
  };

  for (let y = 0; y < outSize; y++) {
    const gy = (y - pad - dy + 0.5) * scale - 0.5;
    const y0 = Math.floor(gy);
    const fy = gy - y0;
    const row = y * outSize;
    for (let x = 0; x < outSize; x++) {
      const gx = (x - pad - dx + 0.5) * scale - 0.5;
      const x0 = Math.floor(gx);
      const fx = gx - x0;
      const s00 = sampleSdf(x0, y0);
      const s10 = sampleSdf(x0 + 1, y0);
      const s01 = sampleSdf(x0, y0 + 1);
      const s11 = sampleSdf(x0 + 1, y0 + 1);
      const sdf = (s00 * (1 - fx) + s10 * fx) * (1 - fy) + (s01 * (1 - fx) + s11 * fx) * fy;
      let cov = (sdf * invScale) / ew + 0.5;
      if (cov < 0) cov = 0; else if (cov > 1) cov = 1;
      out[row + x] = cov;
    }
  }
  const res = blurSigma > 0.04 ? sepGaussianBlur2d(out, outSize, outSize, blurSigma, false) : out;
  for (let i = 0; i < res.length; i++) if (res[i] < 0.004) res[i] = 0;
  return res;
}

function getIntTemplate(size) {
  let entry = templateCache.get(size);
  if (entry) return entry;
  if (templateCache.size > 64) templateCache.clear();

  const unit = renderUnitSdf(size, size, 0, 0, 0, 0, 1.0);
  const pw = size + 4;
  const pad = new Float32Array(pw * pw);
  for (let y = 0; y < size; y++) {
    const dRow = (y + 2) * pw + 2;
    const sRow = y * size;
    for (let x = 0; x < size; x++) pad[dRow + x] = unit[sRow + x];
  }
  const { gx: tgx, gy: tgy } = sobelXY(pad, pw, pw);
  let tEnergy = 1e-8;
  const contourIdx = [];
  const qLists = [[], [], [], []];
  const qEnergies = [1e-8, 1e-8, 1e-8, 1e-8];
  const mid = pw * 0.5;

  for (let y = 0; y < pw; y++) {
    for (let x = 0; x < pw; x++) {
      const i = y * pw + x;
      const e = tgx[i] * tgx[i] + tgy[i] * tgy[i];
      if (e > 1e-4) {
        contourIdx.push(i);
        tEnergy += e;
        const qi = (y >= mid ? 2 : 0) + (x >= mid ? 1 : 0);
        qLists[qi].push(i);
        qEnergies[qi] += e;
      }
    }
  }

  const sparsePts = [];
  const prePts = [];
  let sparseEnergy = 1e-8;
  for (let q = 0; q < 4; q++) {
    const lst = qLists[q];
    if (!lst.length) continue;
    const nPick = Math.min(10, lst.length);
    const qPicked = [];
    for (let k = 0; k < nPick; k++) {
      const idx = lst[Math.floor((k * (lst.length - 1)) / Math.max(1, nPick - 1))];
      const oy = (idx / pw) | 0;
      const ox = idx - oy * pw;
      const tx = tgx[idx], ty = tgy[idx];
      sparsePts.push(ox, oy, tx, ty);
      sparseEnergy += tx * tx + ty * ty;
      qPicked.push([ox, oy, tx, ty]);
    }
    const iA = Math.floor(qPicked.length * 0.30);
    const iB = Math.floor(qPicked.length * 0.70);
    prePts.push(...qPicked[iA], ...qPicked[Math.min(qPicked.length - 1, iB)]);
  }

  entry = {
    size, unit, tgx, tgy, tEnergy, pw,
    contourIdx: new Int32Array(contourIdx),
    quadIdx: qLists.map(l => new Int32Array(l)),
    quadEnergies: qEnergies,
    sparsePts: new Float32Array(sparsePts),
    prePts: new Float32Array(prePts),
    sparseEnergy,
  };
  templateCache.set(size, entry);
  return entry;
}

function medianOf(arr) {
  if (!arr.length) return 0;
  arr.sort((a, b) => a - b);
  const m = arr.length >> 1;
  return (arr.length & 1) ? arr[m] : 0.5 * (arr[m - 1] + arr[m]);
}

function pctOf(arr, q) {
  if (!arr.length) return 0;
  arr.sort((a, b) => a - b);
  const idx = (q / 100) * (arr.length - 1);
  const lo = Math.floor(idx), hi = Math.min(arr.length - 1, lo + 1);
  return arr[lo] * (1 - (idx - lo)) + arr[hi] * (idx - lo);
}

function weightedMedian(vals, wts) {
  const n = vals.length;
  if (!n) return WM_WHITE;
  const idx = new Int32Array(n);
  let tot = 0;
  for (let i = 0; i < n; i++) { idx[i] = i; tot += wts[i]; }
  idx.sort((a, b) => vals[a] - vals[b]);
  if (tot <= 1e-8) return vals[idx[n >> 1]];
  let acc = 0, half = 0.5 * tot;
  for (let i = 0; i < n; i++) {
    acc += wts[idx[i]];
    if (acc >= half) return vals[idx[i]];
  }
  return vals[idx[n - 1]];
}

function huberIrlsLine(xs, ys, wInit, deltaH = 4.0) {
  const n = xs.length;
  const w = new Float64Array(n);
  for (let i = 0; i < n; i++) w[i] = wInit[i];
  let slope = -ALPHA_PEAK, intercept = ALPHA_PEAK * WM_WHITE;
  for (let it = 0; it < 6; it++) {
    let sw = 0, sx = 0, sy = 0;
    for (let i = 0; i < n; i++) { sw += w[i]; sx += w[i] * xs[i]; sy += w[i] * ys[i]; }
    if (sw <= 1e-9) break;
    const mx = sx / sw, my = sy / sw;
    let num = 0, den = 0;
    for (let i = 0; i < n; i++) {
      const dx = xs[i] - mx;
      num += w[i] * dx * (ys[i] - my);
      den += w[i] * dx * dx;
    }
    if (den <= 1e-6) break;
    slope = num / den;
    intercept = my - slope * mx;
    for (let i = 0; i < n; i++) {
      const r = Math.abs(ys[i] - (slope * xs[i] + intercept));
      w[i] = wInit[i] * (r <= deltaH ? 1.0 : deltaH / Math.max(r, 1e-6));
    }
  }
  return { slope, intercept };
}

function extractPaddedRgb(rgba, W, H, x0, y0, bw, bh, premul = false) {
  const out = new Float32Array(bw * bh * 3);
  for (let y = 0; y < bh; y++) {
    const sy = y0 + y < 0 ? 0 : (y0 + y >= H ? H - 1 : y0 + y);
    const sRow = sy * W, dRow = y * bw;
    for (let x = 0; x < bw; x++) {
      const sx = x0 + x < 0 ? 0 : (x0 + x >= W ? W - 1 : x0 + x);
      const sp = (sRow + sx) * 4, dp = (dRow + x) * 3;
      if (premul) {
        const af = rgba[sp + 3] / 255.0;
        out[dp] = rgba[sp] * af;
        out[dp + 1] = rgba[sp + 1] * af;
        out[dp + 2] = rgba[sp + 2] * af;
      } else {
        out[dp] = rgba[sp];
        out[dp + 1] = rgba[sp + 1];
        out[dp + 2] = rgba[sp + 2];
      }
    }
  }
  return out;
}

function splitRgbChannels(rgb, n) {
  const r = new Float32Array(n), g = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 3) { r[i] = rgb[p]; g[i] = rgb[p + 1]; b[i] = rgb[p + 2]; }
  return [r, g, b];
}

function erodeMask(mask, sz, iters = 2) {
  let e = new Uint8Array(mask);
  const nxt = new Uint8Array(sz * sz);
  for (let it = 0; it < iters; it++) {
    nxt.fill(0);
    for (let y = 1; y < sz - 1; y++) {
      const r = y * sz;
      for (let x = 1; x < sz - 1; x++) {
        const i = r + x;
        if (e[i] && e[i - 1] && e[i + 1] && e[i - sz] && e[i + sz]) nxt[i] = 1;
      }
    }
    e.set(nxt);
  }
  return e;
}

function hpRmsPlane(plane, mask, sz) {
  const absVals = [];
  for (let y = 0; y < sz; y++) {
    const ym = y > 0 ? y - 1 : 0, yp = y + 1 < sz ? y + 1 : sz - 1;
    const r0 = ym * sz, r1 = y * sz, r2 = yp * sz;
    for (let x = 0; x < sz; x++) {
      const i = r1 + x;
      if (!mask[i]) continue;
      const xm = x > 0 ? x - 1 : 0, xp = x + 1 < sz ? x + 1 : sz - 1;
      const lp = (
        plane[r0 + xm] + plane[r0 + x] + plane[r0 + xp] +
        plane[r1 + xm] + plane[r1 + x] + plane[r1 + xp] +
        plane[r2 + xm] + plane[r2 + x] + plane[r2 + xp]
      ) / 9.0;
      absVals.push(Math.abs(plane[i] - lp));
    }
  }
  if (absVals.length < 20) return 0.0;
  const med = medianOf(absVals.slice());
  const cap = Math.max(4.0, 2.8 * med);
  let sum2 = 0;
  for (let i = 0; i < absVals.length; i++) {
    const v = absVals[i] > cap ? cap : absVals[i];
    sum2 += v * v;
  }
  return Math.sqrt(sum2 / absVals.length);
}

function getCandidateLayouts(w, h) {
  const minDim = Math.min(w, h), maxDim = Math.max(w, h);
  const pri1k = w >= 256 && h >= 256;
  const pri2k = maxDim >= 640 && minDim >= 400;
  const pri4k = maxDim >= 1200 && minDim >= 720;
  const priUhd = maxDim >= 2400 && minDim >= 1400;
  const raw = [
    [48, 96, 96, '2k_48_m96', pri2k],
    [48, 32, 32, '1k_48_m32', pri1k],
    [96, 64, 64, 'lg_96_m64', pri4k],
    [96, 192, 192, '4k_96_m192', pri4k],
    [96, 96, 96, '4k_96_m96', pri4k],
    [96, 128, 128, '4k_96_m128', pri4k],
    [192, 128, 128, 'uhd_192_m128', priUhd],
    [192, 384, 384, 'uhd_192_m384', priUhd],
    [128, 96, 96, 'xl_128_m96', false],
    [64, 48, 48, 'std_64_m48', false],
    [64, 64, 64, 'std_64_m64', false],
    [48, 64, 64, 'std_48_m64', false],
    [32, 32, 32, 'sm_32_m32', false],
    [24, 48, 48, 'half2k_24_m48', false],
  ];
  for (const [refSz, refM, sc, pfx] of [
    [48, 96, Math.sqrt((w * h) / (2720 * 1530)), 'prop2k'],
    [96, 192, Math.sqrt((w * h) / (2752 * 1536)), 'prop4k'],
    [48, 32, minDim / 1024, 'prop1k'],
    [96, 64, minDim / 2048, 'proplg'],
  ]) {
    const szP = Math.round(refSz * sc), mrP = Math.round(refM * sc);
    if (szP >= 18 && szP <= 240) raw.push([szP, mrP, mrP, `${pfx}_${szP}_m${mrP}`, false]);
  }
  const out = [], seen = new Set();
  const add = (sz, x, y, tag, isPri) => {
    if (x < 0 || y < 0 || x + sz > w || y + sz > h) return;
    const k = `${sz}_${x}_${y}`;
    if (!seen.has(k)) { seen.add(k); out.push({ sz, x, y, tag, isPri }); }
  };
  for (const [sz, mr, mb, tag, isPri] of raw) add(sz, w - mr - sz, h - mb - sz, tag, isPri);
  for (const [sz, m1, m2, btag] of [[48, 96, 96, '2k_48_m96'], [48, 32, 32, '1k_48_m32'], [96, 64, 64, 'lg_96_m64'], [96, 192, 192, '4k_96_m192'], [96, 96, 96, '4k_96_m96']]) {
    add(sz, m1, h - m2 - sz, `bl_${btag}`, false);
    add(sz, w - m1 - sz, m2, `tr_${btag}`, false);
    add(sz, m1, m2, `tl_${btag}`, false);
  }
  return out;
}

function scoreRgbFastPrecomp(gxCh, gyCh, winW, ox, oy, size) {
  const tpl = getIntTemplate(size);
  const { tgx, tgy, tEnergy, contourIdx, pw } = tpl;
  let sumDot2 = 0, sumPe = 1e-8, bestCh = 0, maxDelta = 0;
  for (let c = 0; c < 3; c++) {
    const gxW = gxCh[c], gyW = gyCh[c];
    let dot = 0, pe = 1e-8;
    for (let k = 0; k < contourIdx.length; k++) {
      const ci = contourIdx[k];
      const cy = (ci / pw) | 0, cx = ci - cy * pw;
      const wi = (oy + cy) * winW + (ox + cx);
      const gx = gxW[wi], gy = gyW[wi];
      dot += gx * tgx[ci] + gy * tgy[ci];
      pe += gx * gx + gy * gy;
    }
    const ad = Math.abs(dot), dl = ad / tEnergy;
    if (dl > maxDelta) maxDelta = dl;
    if (dl >= 0.35) {
      const ncc = ad / Math.sqrt(pe * tEnergy);
      if (ncc > bestCh) bestCh = ncc;
    }
    sumDot2 += dot * dot;
    sumPe += pe;
  }
  if (maxDelta < 0.35) return 0;
  const rgbNcc = Math.sqrt(sumDot2 / (sumPe * tEnergy));
  return rgbNcc > bestCh ? rgbNcc : bestCh;
}

function scoreRgbFromPrecomp(gxCh, gyCh, rgbCh, winW, ox, oy, size) {
  const tpl = getIntTemplate(size);
  const { tgx, tgy, tEnergy, contourIdx, pw } = tpl;
  let sumDot2 = 0, sumPe = 1e-8, sumRDot2 = 0, sumRPe = 1e-8;
  let bestAbs = 0, bestSigned = 0, bestCh = 0, maxAbsDelta = 0;

  for (let c = 0; c < 3; c++) {
    const gxW = gxCh[c], gyW = gyCh[c], pW = rgbCh[c];
    let dot = 0, pe = 1e-8, rDot = 0, rPe = 1e-8, maxV = -1, minV = 999;
    for (let k = 0; k < contourIdx.length; k++) {
      const ci = contourIdx[k];
      const cy = (ci / pw) | 0, cx = ci - cy * pw;
      const wi = (oy + cy) * winW + (ox + cx);
      const gx = gxW[wi], gy = gyW[wi], pv = pW[wi];
      if (pv > maxV) maxV = pv;
      if (pv < minV) minV = pv;
      dot += gx * tgx[ci] + gy * tgy[ci];
      pe += gx * gx + gy * gy;
      const mag = Math.hypot(gx, gy) + 1e-6;
      const sc = mag > 26.0 ? 26.0 / mag : 1.0;
      const rx = gx * sc, ry = gy * sc;
      rDot += rx * tgx[ci] + ry * tgy[ci];
      rPe += rx * rx + ry * ry;
    }
    let chNcc = dot / Math.sqrt(pe * tEnergy);
    let chDelta = dot / tEnergy;
    sumDot2 += dot * dot; sumPe += pe;
    sumRDot2 += rDot * rDot; sumRPe += rPe;

    const rNcc = rDot / Math.sqrt(rPe * tEnergy);
    if (Math.abs(rNcc) > Math.abs(chNcc) && Math.abs(rDot / tEnergy) >= 0.45) {
      chNcc = rNcc; chDelta = rDot / tEnergy;
    }

    if (maxV >= 253.5 && minV < 252.0) {
      let du = 0, peu = 1e-8, tu = 0, cnt = 0;
      for (let k = 0; k < contourIdx.length; k++) {
        const ci = contourIdx[k];
        const cy = (ci / pw) | 0, cx = ci - cy * pw;
        const wi = (oy + cy) * winW + (ox + cx);
        if (pW[wi] < 252.0) {
          du += gxW[wi] * tgx[ci] + gyW[wi] * tgy[ci];
          peu += gxW[wi] * gxW[wi] + gyW[wi] * gyW[wi];
          tu += tgx[ci] * tgx[ci] + tgy[ci] * tgy[ci];
          cnt++;
        }
      }
      if (cnt >= 14 && tu >= 0.06 * tEnergy) {
        const nu = du / Math.sqrt(peu * tu);
        const minReq = tu < 0.16 * tEnergy ? 0.52 : 0.0;
        if (Math.abs(nu) > Math.abs(chNcc) && Math.abs(nu) >= minReq && Math.abs(du / tu) >= 0.50) {
          chNcc = nu; chDelta = du / tu;
        }
      }
    }

    if (Math.abs(chDelta) >= 0.40 && Math.abs(chNcc) > bestAbs) {
      bestAbs = Math.abs(chNcc); bestSigned = chNcc; bestCh = c;
    }
    if (Math.abs(chDelta) > maxAbsDelta) maxAbsDelta = Math.abs(chDelta);
  }
  const rgbNcc = Math.sqrt(sumDot2 / (sumPe * tEnergy));
  const rgbRNcc = Math.sqrt(sumRDot2 / (sumRPe * tEnergy));
  const joint = maxAbsDelta >= 0.40 ? Math.max(rgbNcc, rgbRNcc) : 0;
  return { absNcc: Math.max(bestAbs, joint), maxAbsDelta, bestCh, bestSigned };
}

function scoreRgbIntPatch(rgba, W, H, x, y, size, premul) {
  const pw = size + 4;
  const rgb = extractPaddedRgb(rgba, W, H, x - 2, y - 2, pw, pw, premul);
  const chs = splitRgbChannels(rgb, pw * pw);
  const gx = [], gy = [];
  for (let c = 0; c < 3; c++) { const g = sobelXY(chs[c], pw, pw); gx.push(g.gx); gy.push(g.gy); }
  return scoreRgbFromPrecomp(gx, gy, chs, pw, 0, 0, size);
}

function downsample2xRgbPlanes(chs, w, h) {
  const w2 = w >> 1, h2 = h >> 1;
  if (w2 < 2 || h2 < 2) return { chs, w, h };
  const out = [new Float32Array(w2 * h2), new Float32Array(w2 * h2), new Float32Array(w2 * h2)];
  for (let c = 0; c < 3; c++) {
    const src = chs[c], dst = out[c];
    for (let y = 0; y < h2; y++) {
      const r0 = (y * 2) * w, r1 = (y * 2 + 1) * w, dr = y * w2;
      for (let x = 0; x < w2; x++) {
        const x2 = x * 2;
        dst[dr + x] = 0.25 * (src[r0 + x2] + src[r0 + x2 + 1] + src[r1 + x2] + src[r1 + x2 + 1]);
      }
    }
  }
  return { chs: out, w: w2, h: h2 };
}

function buildRgbPyrLevel(chs, w, h, huberCap = 28.0) {
  const pw = w + 4, ph = h + 4;
  const gx = [], gy = [], g2 = [];
  const tmp = new Float32Array(pw * ph);
  for (let c = 0; c < 3; c++) {
    const src = chs[c];
    for (let y = 0; y < ph; y++) {
      const sy = y < 2 ? 0 : (y >= h + 2 ? h - 1 : y - 2);
      const sr = sy * w, dr = y * pw;
      for (let x = 0; x < pw; x++) {
        const sx = x < 2 ? 0 : (x >= w + 2 ? w - 1 : x - 2);
        tmp[dr + x] = src[sr + sx];
      }
    }
    const g = sobelXY(tmp, pw, ph);
    const gg = new Float32Array(pw * ph);
    if (huberCap > 0) {
      for (let i = 0; i < gg.length; i++) {
        let x = g.gx[i], y = g.gy[i];
        const m = Math.hypot(x, y) + 1e-6;
        if (m > huberCap) {
          const sc = huberCap / m;
          x *= sc; y *= sc;
          g.gx[i] = x; g.gy[i] = y;
        }
        gg[i] = x * x + y * y;
      }
    } else {
      for (let i = 0; i < gg.length; i++) gg[i] = g.gx[i] * g.gx[i] + g.gy[i] * g.gy[i];
    }
    gx.push(g.gx); gy.push(g.gy); g2.push(gg);
  }
  return { gx, gy, g2, w: pw, h: ph, origW: w, origH: h };
}

function scanBrCornerMultiscale(rgba, W, H, premul, maxPeaks = 8) {
  const minDim = Math.min(W, H);
  const roiW = Math.min(W, Math.max(360, Math.min(720, Math.floor(W * 0.38))));
  const roiH = Math.min(H, Math.max(360, Math.min(720, Math.floor(H * 0.38))));
  const rx0 = W - roiW, ry0 = H - roiH;
  const nPx = roiW * roiH;
  const roiChs = [new Float32Array(nPx), new Float32Array(nPx), new Float32Array(nPx)];
  for (let y = 0; y < roiH; y++) {
    const sRow = (ry0 + y) * W + rx0, dRow = y * roiW;
    for (let x = 0; x < roiW; x++) {
      const sp = (sRow + x) * 4, di = dRow + x;
      if (premul) {
        const af = rgba[sp + 3] / 255.0;
        roiChs[0][di] = rgba[sp] * af; roiChs[1][di] = rgba[sp + 1] * af; roiChs[2][di] = rgba[sp + 2] * af;
      } else {
        roiChs[0][di] = rgba[sp]; roiChs[1][di] = rgba[sp + 1]; roiChs[2][di] = rgba[sp + 2];
      }
    }
  }
  const p1 = buildRgbPyrLevel(roiChs, roiW, roiH, 28.0);
  const d2 = downsample2xRgbPlanes(roiChs, roiW, roiH);
  const p2 = buildRgbPyrLevel(d2.chs, d2.w, d2.h, 28.0);
  const p4 = Math.min(d2.w, d2.h) >= 80 ? (() => { const d4 = downsample2xRgbPlanes(d2.chs, d2.w, d2.h); return buildRgbPyrLevel(d4.chs, d4.w, d4.h, 28.0); })() : null;

  const minSz = Math.max(22, Math.round(0.015 * minDim));
  const maxSz = Math.min(196, Math.min(roiW, roiH) - 4);
  const scales = [22, 26, 30, 34, 38, 44, 48, 54, 62, 68, 76, 86, 96, 108, 124, 144, 168, 192];
  const rawPeaks = [];

  for (const sz of scales) {
    if (sz < minSz || sz > maxSz) continue;
    let pyr, lv, psz, step;
    if (sz >= 104 && p4 && Math.min(p4.origW, p4.origH) >= (sz >> 2) + 6) {
      pyr = 4; lv = p4; psz = Math.max(12, Math.round(sz / 4)); step = 1;
    } else if (sz >= 32 && Math.min(p2.origW, p2.origH) >= (sz >> 1) + 6) {
      pyr = 2; lv = p2; psz = Math.max(12, Math.round(sz / 2)); step = 1;
    } else {
      pyr = 1; lv = p1; psz = sz; step = 2;
    }
    const tpl = getIntTemplate(psz);
    const pts = tpl.sparsePts, pre = tpl.prePts;
    const nPts = pts.length >> 2;
    if (!nPts) continue;
    const pw = psz + 4;
    const maxY = lv.h - pw + 1, maxX = lv.w - pw + 1;
    if (maxY <= 0 || maxX <= 0) continue;

    const gH = Math.ceil(maxY / step), gW = Math.ceil(maxX / step);
    const nccMap = new Float32Array(gW * gH);
    const { gx, gy, g2, w: lw } = lv;
    const gx0 = gx[0], gy0 = gy[0], g20 = g2[0];
    const gx1 = gx[1], gy1 = gy[1], g21 = g2[1];
    const gx2 = gx[2], gy2 = gy[2], g22 = g2[2];
    const tEn = tpl.sparseEnergy;
    const peFloor = 0.06 * nPts, peFloor3 = peFloor * 3.0;
    const hasPre = pre.length === 32;

    for (let gyi = 0; gyi < gH; gyi++) {
      const by = gyi * step, dstRow = gyi * gW;
      for (let gxi = 0; gxi < gW; gxi++) {
        const bx = gxi * step;
        if (hasPre) {
          let passPre = false;
          for (let c = 0; c < 3; c++) {
            const gxc = gx[c], gyc = gy[c];
            let qPos = 0, qNeg = 0, tot = 0;
            for (let q = 0; q < 32; q += 8) {
              const ia = (by + pre[q + 1]) * lw + (bx + pre[q]);
              const ib = (by + pre[q + 5]) * lw + (bx + pre[q + 4]);
              const dq = gxc[ia] * pre[q + 2] + gyc[ia] * pre[q + 3] + gxc[ib] * pre[q + 6] + gyc[ib] * pre[q + 7];
              tot += dq;
              if (dq > 0.05) qPos++; else if (dq < -0.05) qNeg++;
            }
            if ((qPos >= 2 && tot > 0.15) || (qNeg >= 2 && tot < -0.15)) { passPre = true; break; }
          }
          if (!passPre) continue;
        }
        let d0 = 0, p0 = 0, d1 = 0, p1c = 0, d2c = 0, p2c = 0;
        for (let k = 0; k < pts.length; k += 4) {
          const idx = (by + pts[k + 1]) * lw + (bx + pts[k]);
          const tx = pts[k + 2], ty = pts[k + 3];
          d0 += gx0[idx] * tx + gy0[idx] * ty; p0 += g20[idx];
          d1 += gx1[idx] * tx + gy1[idx] * ty; p1c += g21[idx];
          d2c += gx2[idx] * tx + gy2[idx] * ty; p2c += g22[idx];
        }
        const ad0 = Math.abs(d0), ad1 = Math.abs(d1), ad2 = Math.abs(d2c);
        if (Math.max(ad0, ad1, ad2) / tEn < 0.32) continue;
        const n0 = ad0 / Math.sqrt(Math.max(p0, peFloor) * tEn);
        const n1 = ad1 / Math.sqrt(Math.max(p1c, peFloor) * tEn);
        const n2 = ad2 / Math.sqrt(Math.max(p2c, peFloor) * tEn);
        const nRgb = Math.sqrt((d0 * d0 + d1 * d1 + d2c * d2c) / (Math.max(p0 + p1c + p2c, peFloor3) * tEn));
        const best = Math.max(nRgb, n0, n1, n2);
        nccMap[dstRow + gxi] = best > 1.0 ? 1.0 : best;
      }
    }

    for (let p = 0; p < 3; p++) {
      let bestVal = 0, bestIdx = -1;
      for (let i = 0; i < nccMap.length; i++) if (nccMap[i] > bestVal) { bestVal = nccMap[i]; bestIdx = i; }
      if (bestVal < 0.38 || bestIdx < 0) break;
      const gyi = (bestIdx / gW) | 0, gxi = bestIdx - gyi * gW;
      const radS = Math.max(3, Math.floor(psz / (2 * step)));
      for (let y = Math.max(0, gyi - radS); y <= Math.min(gH - 1, gyi + radS); y++) {
        const r = y * gW;
        for (let x = Math.max(0, gxi - radS); x <= Math.min(gW - 1, gxi + radS); x++) nccMap[r + x] = 0;
      }
      const fullX = Math.max(0, Math.min(W - sz, rx0 + Math.round(gxi * step * pyr)));
      const fullY = Math.max(0, Math.min(H - sz, ry0 + Math.round(gyi * step * pyr)));
      rawPeaks.push({ score: bestVal, x: fullX, y: fullY, sz });
    }
  }

  rawPeaks.sort((a, b) => b.score - a.score);
  const selected = [];
  for (const pk of rawPeaks) {
    const cx = pk.x + pk.sz * 0.5, cy = pk.y + pk.sz * 0.5;
    let dup = false;
    for (const s of selected) {
      if (Math.hypot(cx - (s.x + s.sz * 0.5), cy - (s.y + s.sz * 0.5)) < Math.max(pk.sz, s.sz) * 0.45 && Math.abs(pk.sz - s.sz) <= Math.max(4, Math.floor(0.10 * s.sz))) {
        dup = true; break;
      }
    }
    if (!dup) {
      selected.push({ x: pk.x, y: pk.y, sz: pk.sz, score: pk.score, tag: `br_s${pk.sz}` });
      if (selected.length >= maxPeaks) break;
    }
  }
  return selected;
}

function scanFullImageRgbMultiscale(rgba, W, H, premul, maxPeaks = 8) {
  const minDim = Math.min(W, H), maxDim = Math.max(W, H);
  const minFullSz = Math.max(22, Math.round(0.015 * minDim));
  const nPx = W * H;
  const fullChs = [new Float32Array(nPx), new Float32Array(nPx), new Float32Array(nPx)];
  if (premul) {
    for (let i = 0, p = 0; i < nPx; i++, p += 4) {
      const af = rgba[p + 3] / 255.0;
      fullChs[0][i] = rgba[p] * af; fullChs[1][i] = rgba[p + 1] * af; fullChs[2][i] = rgba[p + 2] * af;
    }
  } else {
    for (let i = 0, p = 0; i < nPx; i++, p += 4) {
      fullChs[0][i] = rgba[p]; fullChs[1][i] = rgba[p + 1]; fullChs[2][i] = rgba[p + 2];
    }
  }

  const p1 = maxDim <= 1400 ? buildRgbPyrLevel(fullChs, W, H) : null;
  const d2 = downsample2xRgbPlanes(fullChs, W, H);
  const p2 = buildRgbPyrLevel(d2.chs, d2.w, d2.h);
  const d4 = downsample2xRgbPlanes(d2.chs, d2.w, d2.h);
  const p4 = buildRgbPyrLevel(d4.chs, d4.w, d4.h);
  const p8 = minDim >= 1200 ? (() => { const d8 = downsample2xRgbPlanes(d4.chs, d4.w, d4.h); return buildRgbPyrLevel(d8.chs, d8.w, d8.h); })() : null;

  const scales = [22, 26, 28, 32, 36, 42, 48, 56, 64, 74, 86, 96, 112, 128, 144, 164, 192, 224, 256];
  const rawPeaks = [];

  for (const sz of scales) {
    if (sz < minFullSz || sz > minDim - 2) continue;
    let pyr, lv, psz, step;
    if (sz >= 160 && p8 && Math.min(p8.origW, p8.origH) >= (sz >> 3) + 6) {
      pyr = 8; lv = p8; psz = Math.max(12, Math.round(sz / 8)); step = 1;
    } else if (sz >= 44 && Math.min(p4.origW, p4.origH) >= (sz >> 2) + 6) {
      pyr = 4; lv = p4; psz = Math.max(12, Math.round(sz / 4)); step = 1;
    } else if (sz >= 24 && Math.min(p2.origW, p2.origH) >= (sz >> 1) + 6) {
      pyr = 2; lv = p2; psz = Math.max(12, Math.round(sz / 2)); step = (maxDim > 1500 && sz >= 32) ? 2 : 1;
    } else if (p1) {
      pyr = 1; lv = p1; psz = sz; step = 2;
    } else {
      pyr = 2; lv = p2; psz = Math.max(11, Math.round(sz / 2)); step = 1;
    }

    const tpl = getIntTemplate(psz);
    const pts = tpl.sparsePts, pre = tpl.prePts;
    const nPts = pts.length >> 2;
    if (!nPts) continue;
    const pw = psz + 4;
    const maxY = lv.h - pw + 1, maxX = lv.w - pw + 1;
    if (maxY <= 0 || maxX <= 0) continue;

    const gH = Math.ceil(maxY / step), gW = Math.ceil(maxX / step);
    const nccMap = new Float32Array(gW * gH);
    const { gx, gy, g2, w: lw } = lv;
    const gx0 = gx[0], gy0 = gy[0], g20 = g2[0];
    const gx1 = gx[1], gy1 = gy[1], g21 = g2[1];
    const gx2 = gx[2], gy2 = gy[2], g22 = g2[2];
    const tEn = tpl.sparseEnergy;
    const peFloor = 0.06 * nPts;
    const peFloor3 = peFloor * 3.0;
    const hasPre = pre.length === 32;

    for (let gyi = 0; gyi < gH; gyi++) {
      const by = gyi * step, dstRow = gyi * gW;
      for (let gxi = 0; gxi < gW; gxi++) {
        const bx = gxi * step;
        // Polarity-agnostic 8-point RGB pre-filter (rejects ~82% of background fast while keeping negative & pastel marks!)
        if (hasPre) {
          let passPre = false;
          for (let c = 0; c < 3; c++) {
            const gxc = gx[c], gyc = gy[c];
            let qPos = 0, qNeg = 0, tot = 0;
            for (let q = 0; q < 32; q += 8) {
              const ia = (by + pre[q + 1]) * lw + (bx + pre[q]);
              const ib = (by + pre[q + 5]) * lw + (bx + pre[q + 4]);
              const dq = gxc[ia] * pre[q + 2] + gyc[ia] * pre[q + 3] + gxc[ib] * pre[q + 6] + gyc[ib] * pre[q + 7];
              tot += dq;
              if (dq > 0.05) qPos++; else if (dq < -0.05) qNeg++;
            }
            if ((qPos >= 2 && tot > 0.15) || (qNeg >= 2 && tot < -0.15)) { passPre = true; break; }
          }
          if (!passPre) continue;
        }
        let d0 = 0, p0 = 0, d1 = 0, p1c = 0, d2c = 0, p2c = 0;
        for (let k = 0; k < pts.length; k += 4) {
          const idx = (by + pts[k + 1]) * lw + (bx + pts[k]);
          const tx = pts[k + 2], ty = pts[k + 3];
          d0 += gx0[idx] * tx + gy0[idx] * ty; p0 += g20[idx];
          d1 += gx1[idx] * tx + gy1[idx] * ty; p1c += g21[idx];
          d2c += gx2[idx] * tx + gy2[idx] * ty; p2c += g22[idx];
        }
        const ad0 = Math.abs(d0), ad1 = Math.abs(d1), ad2 = Math.abs(d2c);
        const maxDl = Math.max(ad0, ad1, ad2) / tEn;
        if (maxDl < 0.32) continue;
        const n0 = ad0 / Math.sqrt(Math.max(p0, peFloor) * tEn);
        const n1 = ad1 / Math.sqrt(Math.max(p1c, peFloor) * tEn);
        const n2 = ad2 / Math.sqrt(Math.max(p2c, peFloor) * tEn);
        const nRgb = Math.sqrt((d0 * d0 + d1 * d1 + d2c * d2c) / (Math.max(p0 + p1c + p2c, peFloor3) * tEn));
        const best = Math.max(nRgb, n0, n1, n2);
        nccMap[dstRow + gxi] = best > 1.0 ? 1.0 : best;
      }
    }

    for (let p = 0; p < 3; p++) {
      let bestVal = 0, bestIdx = -1;
      for (let i = 0; i < nccMap.length; i++) if (nccMap[i] > bestVal) { bestVal = nccMap[i]; bestIdx = i; }
      if (bestVal < 0.42 || bestIdx < 0) break;
      const gyi = (bestIdx / gW) | 0, gxi = bestIdx - gyi * gW;
      const radS = Math.max(3, Math.floor(psz / (2 * step)));
      for (let y = Math.max(0, gyi - radS); y <= Math.min(gH - 1, gyi + radS); y++) {
        const r = y * gW;
        for (let x = Math.max(0, gxi - radS); x <= Math.min(gW - 1, gxi + radS); x++) nccMap[r + x] = 0;
      }
      const fullX = Math.max(0, Math.min(W - sz, Math.round(gxi * step * pyr)));
      const fullY = Math.max(0, Math.min(H - sz, Math.round(gyi * step * pyr)));
      rawPeaks.push({ score: bestVal, x: fullX, y: fullY, sz });
    }
  }

  rawPeaks.sort((a, b) => b.score - a.score);
  const selected = [];
  for (const pk of rawPeaks) {
    const cx = pk.x + pk.sz * 0.5, cy = pk.y + pk.sz * 0.5;
    let dup = false;
    for (const s of selected) {
      if (Math.hypot(cx - (s.x + s.sz * 0.5), cy - (s.y + s.sz * 0.5)) < Math.max(pk.sz, s.sz) * 0.48 && Math.abs(pk.sz - s.sz) <= Math.max(4, Math.floor(0.10 * s.sz))) {
        dup = true; break;
      }
    }
    if (!dup) {
      selected.push({ x: pk.x, y: pk.y, sz: pk.sz, score: pk.score, tag: `full_s${pk.sz}` });
      if (selected.length >= maxPeaks) break;
    }
  }
  return selected;
}

function estimateSmoothSurround(rgbPatch, uMap, sz) {
  const n = sz * sz;
  const known = new Uint8Array(n);
  let kCnt = 0;
  for (let i = 0; i < n; i++) if (uMap[i] < 0.015) { known[i] = 1; kCnt++; }
  const surf = new Float32Array(rgbPatch);
  if (kCnt === 0 || kCnt === n) return surf;
  for (let c = 0; c < 3; c++) {
    const vals = [];
    for (let i = 0; i < n; i++) if (known[i]) vals.push(rgbPatch[i * 3 + c]);
    const med = medianOf(vals);
    for (let i = 0; i < n; i++) if (!known[i]) surf[i * 3 + c] = med;
  }
  const tmp = new Float32Array(surf.length);
  for (let it = 0; it < 18; it++) {
    for (let y = 0; y < sz; y++) {
      const ym = y > 0 ? y - 1 : 0, yp = y + 1 < sz ? y + 1 : sz - 1;
      for (let x = 0; x < sz; x++) {
        const i = y * sz + x, p = i * 3;
        if (known[i]) { tmp[p] = surf[p]; tmp[p + 1] = surf[p + 1]; tmp[p + 2] = surf[p + 2]; continue; }
        const xm = x > 0 ? x - 1 : 0, xp = x + 1 < sz ? x + 1 : sz - 1;
        const pU = (ym * sz + x) * 3, pD = (yp * sz + x) * 3, pL = (y * sz + xm) * 3, pR = (y * sz + xp) * 3;
        tmp[p] = 0.25 * (surf[pU] + surf[pD] + surf[pL] + surf[pR]);
        tmp[p + 1] = 0.25 * (surf[pU + 1] + surf[pD + 1] + surf[pL + 1] + surf[pR + 1]);
        tmp[p + 2] = 0.25 * (surf[pU + 2] + surf[pD + 2] + surf[pL + 2] + surf[pR + 2]);
      }
    }
    surf.set(tmp);
  }
  return surf;
}

function sampleContourNormalPairs(rgbPatch, uMap, tgx, tgy, sz, edgeWidth, blurSigma) {
  const candPts = [];
  for (let y = 0; y < sz; y++) {
    for (let x = 0; x < sz; x++) {
      const i = y * sz + x;
      const m = Math.hypot(tgx[i], tgy[i]);
      if (uMap[i] >= 0.18 && uMap[i] <= 0.82 && m > 0.04) candPts.push([x, y, tgx[i] / m, tgy[i] / m]);
    }
  }
  if (candPts.length < 12) {
    candPts.length = 0;
    for (let y = 0; y < sz; y++) {
      for (let x = 0; x < sz; x++) {
        const i = y * sz + x;
        const m = Math.hypot(tgx[i], tgy[i]);
        if (m > 0.03) candPts.push([x, y, tgx[i] / m, tgy[i] / m]);
      }
    }
  }
  if (!candPts.length) return { bOut: [], iIn: [], uK: [], wEdge: [] };

  const picked = [];
  if (candPts.length > 160) {
    for (let k = 0; k < 160; k++) picked.push(candPts[Math.floor((k * (candPts.length - 1)) / 159)]);
  } else {
    picked.push(...candPts);
  }

  const clampI = (v) => (v < 0 ? 0 : (v >= sz ? sz - 1 : v));
  const collect = (dStep, uInMin, uOutMax) => {
    const dOut2 = dStep + 2.2;
    const bOut = [], iIn = [], uK = [], wEdge = [];
    for (const [x, y, nx, ny] of picked) {
      const ix = clampI(Math.round(x + nx * dStep)), iy = clampI(Math.round(y + ny * dStep));
      const ox = clampI(Math.round(x - nx * dStep)), oy = clampI(Math.round(y - ny * dStep));
      const ui = uMap[iy * sz + ix], uo = uMap[oy * sz + ox];
      if (ui < uInMin || uo > uOutMax) continue;
      const ox2 = clampI(Math.round(x - nx * dOut2)), oy2 = clampI(Math.round(y - ny * dOut2));
      const op = (oy * sz + ox) * 3, ip = (iy * sz + ix) * 3, o2p = (oy2 * sz + ox2) * 3;
      const bo = [rgbPatch[op], rgbPatch[op + 1], rgbPatch[op + 2]];
      const ii = [rgbPatch[ip], rgbPatch[ip + 1], rgbPatch[ip + 2]];
      const jump = Math.max(Math.abs(bo[0] - rgbPatch[o2p]), Math.abs(bo[1] - rgbPatch[o2p + 1]), Math.abs(bo[2] - rgbPatch[o2p + 2]));
      bOut.push(bo); iIn.push(ii); uK.push(ui);
      wEdge.push(1.0 / (1.0 + (jump / 10.0) ** 2));
    }
    return { bOut, iIn, uK, wEdge };
  };

  const baseD = sz >= 72 ? 3.0 : 2.2;
  let res = collect(Math.max(baseD, 1.20 * edgeWidth + 1.4 * blurSigma + 1.0), 0.78, 0.03);
  if (res.uK.length < 16) res = collect(Math.max(1.8, 0.90 * edgeWidth + 0.9), 0.55, 0.05);
  return res;
}

function invertWithRegularization(rgbPatch, uMap, sz, kAlpha, wVec, surroundRgb, rmsOutY, applyBilateral = true) {
  const n = sz * sz;
  const rec = new Float32Array(n * 3);
  const aMap = new Float32Array(n);
  let hasSat = false;
  for (let i = 0; i < n; i++) {
    const a = Math.min(MAX_ALPHA_CLAMP, Math.max(0, uMap[i] * kAlpha));
    aMap[i] = a;
    const inv = 1.0 / Math.max(1.0 - MAX_ALPHA_CLAMP, 1.0 - a);
    const p = i * 3;
    for (let c = 0; c < 3; c++) {
      const pc = rgbPatch[p + c];
      if (pc >= 254.0 && a > 0.04) hasSat = true;
      rec[p + c] = (pc - a * wVec[c]) * inv;
    }
  }

  if (hasSat) {
    for (let c = 0; c < 3; c++) {
      if (wVec[c] < 245.0) continue;
      for (let i = 0; i < n; i++) {
        const a = aMap[i];
        if (a <= 0.01) continue;
        const p = i * 3;
        const pc = rgbPatch[p + c], sc = surroundRgb[p + c];
        let rc = rec[p + c];
        if (pc >= 254.2 && a > 0.04 && sc < 253.5 && rc < sc - 1.5) {
          const clipW = Math.min(1, Math.max(0, (pc - 253.5) / 1.5)) * 0.78;
          let guide = sc;
          for (let cj = 0; cj < 3; cj++) {
            if (cj !== c && rgbPatch[p + cj] < 253.0) guide = rec[p + cj] + (sc - surroundRgb[p + cj]);
          }
          guide = Math.max(0, Math.min(255, guide));
          rc = rc * (1 - clipW) + guide * clipW;
        }
        if (pc >= 254.0 && sc >= 252.0 && rc < Math.min(pc, sc) - 1.0) {
          const sw = Math.min(1, Math.max(0, (pc - 253.5) / 1.5)) * Math.min(1, Math.max(0, (sc - 251.0) / 4.0));
          rc = rc * (1 - sw) + Math.min(pc, sc) * sw;
        }
        rec[p + c] = rc;
      }
    }
  }
  for (let i = 0; i < rec.length; i++) rec[i] = rec[i] < 0 ? 0 : (rec[i] > 255 ? 255 : rec[i]);

  if (applyBilateral && kAlpha >= 0.68) {
    const rawCore = new Uint8Array(n);
    let rcCnt = 0;
    for (let i = 0; i < n; i++) if (uMap[i] >= 0.90) { rawCore[i] = 1; rcCnt++; }
    let coreM = erodeMask(rawCore, sz, 1);
    let cmCnt = 0;
    for (let i = 0; i < n; i++) if (coreM[i]) cmCnt++;
    if (cmCnt < 20) { for (let i = 0; i < n; i++) coreM[i] = uMap[i] >= 0.45 ? 1 : 0; }
    const yRec = new Float32Array(n);
    for (let i = 0, p = 0; i < n; i++, p += 3) yRec[i] = 0.2126 * rec[p] + 0.7152 * rec[p + 1] + 0.0722 * rec[p + 2];
    const rmsIn = hpRmsPlane(yRec, coreM, sz);
    const targetRms = Math.max(rmsOutY, 1.4);
    if (rmsIn > targetRms * 1.28) {
      const shrink = Math.max(0.10, Math.min(0.72, 1.0 - (targetRms * 1.12) / Math.max(rmsIn, 1e-5)));
      const sigR2 = 2.0 * Math.max(14.0, targetRms * 2.4) ** 2;
      const out = new Float32Array(rec);
      for (let y = 0; y < sz; y++) {
        for (let x = 0; x < sz; x++) {
          const i = y * sz + x;
          const mw = Math.max(0, Math.min(1, (uMap[i] - 0.05) / 0.35)) * shrink;
          if (mw <= 1e-4) continue;
          const p = i * 3;
          const r0 = rec[p], g0 = rec[p + 1], b0 = rec[p + 2];
          let nr = 0, ng = 0, nb = 0, den = 0;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = y + dy < 0 ? 0 : (y + dy >= sz ? sz - 1 : y + dy);
            const wy = dy === 0 ? 1.0 : 0.5;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = x + dx < 0 ? 0 : (x + dx >= sz ? sz - 1 : x + dx);
              const wx = dx === 0 ? 1.0 : 0.5;
              const np = (ny * sz + nx) * 3;
              const dr = rec[np] - r0, dg = rec[np + 1] - g0, db = rec[np + 2] - b0;
              const wt = wx * wy * Math.exp(-((dr * dr + dg * dg + db * db) / 3.0) / sigR2);
              nr += rec[np] * wt; ng += rec[np + 1] * wt; nb += rec[np + 2] * wt; den += wt;
            }
          }
          const invD = 1.0 / Math.max(den, 1e-6);
          out[p] = Math.max(0, Math.min(255, r0 * (1 - mw) + nr * invD * mw));
          out[p + 1] = Math.max(0, Math.min(255, g0 * (1 - mw) + ng * invD * mw));
          out[p + 2] = Math.max(0, Math.min(255, b0 * (1 - mw) + nb * invD * mw));
        }
      }
      return out;
    }
  }
  return rec;
}

function solveJointAlphaAndColor(
  rgbPatch, uMap, tgx, tgy, contourIdx, sz, surroundRgb, isNative48,
  edgeWidth = 1.0, blurSigma = 0.0, kHint = null, fixedK = null, applyBilateral = true
) {
  const n = sz * sz;
  const yOrig = new Float32Array(n);
  const outerRaw = new Uint8Array(n), coreRaw = new Uint8Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 3) {
    yOrig[i] = 0.2126 * rgbPatch[p] + 0.7152 * rgbPatch[p + 1] + 0.0722 * rgbPatch[p + 2];
    if (uMap[i] <= 0.005) outerRaw[i] = 1;
    if (uMap[i] >= 0.96) coreRaw[i] = 1;
  }
  const outerInner = erodeMask(outerRaw, sz, 2);
  let coreInner = erodeMask(coreRaw, sz, 2);
  let ciCnt = 0;
  for (let i = 0; i < n; i++) if (coreInner[i]) ciCnt++;
  if (ciCnt < 30) {
    const c92 = new Uint8Array(n);
    for (let i = 0; i < n; i++) if (uMap[i] >= 0.92) c92[i] = 1;
    coreInner = erodeMask(c92, sz, 1);
    ciCnt = 0;
    for (let i = 0; i < n; i++) if (coreInner[i]) ciCnt++;
  }
  const rmsOutY = hpRmsPlane(yOrig, outerInner, sz);
  const rmsInRawY = hpRmsPlane(yOrig, coreInner, sz);

  const pairs = sampleContourNormalPairs(rgbPatch, uMap, tgx, tgy, sz, edgeWidth, blurSigma);
  const nPairs = pairs.uK.length;
  const hasPairs = nPairs >= 10;
  const deltas = [], validPc = [];
  if (hasPairs) {
    for (let i = 0; i < nPairs; i++) {
      const u = Math.max(pairs.uK[i], 0.15);
      const bo = pairs.bOut[i], ii = pairs.iIn[i];
      deltas.push([(ii[0] - bo[0]) / u, (ii[1] - bo[1]) / u, (ii[2] - bo[2]) / u]);
      validPc.push([
        ii[0] < 254.2 || (bo[0] >= 253.8 && ii[0] < bo[0] - 0.1),
        ii[1] < 254.2 || (bo[1] >= 253.8 && ii[1] < bo[1] - 0.1),
        ii[2] < 254.2 || (bo[2] >= 253.8 && ii[2] < bo[2] - 0.1),
      ]);
    }
  }

  let tEn = 1e-8;
  for (let k = 0; k < contourIdx.length; k++) {
    const idx = contourIdx[k];
    tEn += tgx[idx] * tgx[idx] + tgy[idx] * tgy[idx];
  }
  const chs = splitRgbChannels(rgbPatch, n);
  const gradDeltas = [0, 0, 0], chBgMed = [128, 128, 128], chActive = [false, false, false], peOrigC = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const pl = chs[c];
    const outVals = [];
    for (let i = 0; i < n; i++) if (uMap[i] < 0.015) outVals.push(pl[i]);
    chBgMed[c] = outVals.length ? medianOf(outVals) : 128.0;
    const g = sobelXY(pl, sz, sz);
    let minC = 999;
    for (let k = 0; k < contourIdx.length; k++) if (pl[contourIdx[k]] < minC) minC = pl[contourIdx[k]];
    const isInvW = chBgMed[c] >= 253.5 && minC < 254.8;
    let dotC = 0, peC = 1e-8, tVc = 0, cntVc = 0;
    for (let k = 0; k < contourIdx.length; k++) {
      const idx = contourIdx[k];
      if (!isInvW && pl[idx] >= 253.0) continue;
      dotC += g.gx[idx] * tgx[idx] + g.gy[idx] * tgy[idx];
      peC += g.gx[idx] * g.gx[idx] + g.gy[idx] * g.gy[idx];
      tVc += tgx[idx] * tgx[idx] + tgy[idx] * tgy[idx];
      cntVc++;
    }
    if (tVc >= 0.06 * tEn && cntVc >= 10) {
      gradDeltas[c] = dotC / tVc;
      peOrigC[c] = peC;
      if (Math.abs(dotC) / Math.sqrt(peC * tVc) >= 0.18 || Math.abs(gradDeltas[c]) >= 0.50) chActive[c] = true;
    }
  }

  const estimateWCandidates = (kVal) => {
    const wRaw = [WM_WHITE, WM_WHITE, WM_WHITE];
    let gpenTint = 0;
    for (let c = 0; c < 3; c++) {
      const vals = [], wts = [];
      if (hasPairs) {
        for (let i = 0; i < nPairs; i++) {
          if (validPc[i][c]) { vals.push(pairs.bOut[i][c] + deltas[i][c] / kVal); wts.push(pairs.wEdge[i]); }
        }
      }
      let wc = WM_WHITE;
      if (vals.length >= 8) wc = weightedMedian(vals, wts);
      else if (chActive[c]) wc = chBgMed[c] + gradDeltas[c] / kVal;
      if (wc > 255.5) gpenTint += (wc - 255.5) ** 2;
      else if (wc < -0.5) gpenTint += (-0.5 - wc) ** 2;
      wRaw[c] = wc;
    }
    const actC = [];
    for (let c = 0; c < 3; c++) if (chActive[c]) actC.push(c);
    const wTint = wRaw.map(v => Math.max(0, Math.min(255, v)));
    let wNeu = [WM_WHITE, WM_WHITE, WM_WHITE], gpenNeu = 0;
    if (actC.length >= 1) {
      const uncl = actC.filter(c => chBgMed[c] < 238.0);
      const refC = uncl.length ? uncl : actC;
      const wMedRaw = medianOf(refC.map(c => wRaw[c]));
      gpenNeu = 3.0 * (Math.max(0, wMedRaw - 255.5) ** 2 + Math.max(0, -0.5 - wMedRaw) ** 2);
      let wm = Math.max(0, Math.min(255, wMedRaw));
      if (Math.abs(kVal - ALPHA_PEAK) < 0.022 && Math.abs(wm - WM_WHITE) <= 11.0) wm = WM_WHITE;
      wNeu = [wm, wm, wm];
      for (let c = 0; c < 3; c++) if (!chActive[c]) wTint[c] = wm;
    }
    return { wNeu, gpenNeu, wTint, gpenTint };
  };

  if (fixedK !== null) {
    const kVal = Math.max(0.045, Math.min(MAX_AUTO_OPACITY, fixedK));
    const { wNeu, wTint } = estimateWCandidates(kVal);
    const sp = Math.max(...wTint) - Math.min(...wTint);
    const wUse = sp <= 12.0 ? wNeu : wTint;
    const recF = invertWithRegularization(rgbPatch, uMap, sz, kVal, wUse, surroundRgb, rmsOutY, applyBilateral);
    return { rec: recF, wmRgb: wUse, peakAlpha: kVal };
  }

  const allBgHigh = Math.min(...chBgMed) >= 253.4;
  const medDeltaAll = medianOf(gradDeltas.slice());
  const isPureWhite254 = allBgHigh && medDeltaAll >= -2.4 && medDeltaAll <= -0.35;
  if (isPureWhite254 && isNative48) {
    const wCan = [WM_WHITE, WM_WHITE, WM_WHITE];
    const recC = invertWithRegularization(rgbPatch, uMap, sz, ALPHA_PEAK, wCan, surroundRgb, rmsOutY, applyBilateral);
    return { rec: recC, wmRgb: wCan, peakAlpha: ALPHA_PEAK };
  }

  const kCands = [ALPHA_PEAK, 0.50];
  if (kHint !== null && kHint >= 0.045 && kHint <= MAX_AUTO_OPACITY) kCands.push(kHint);
  let kWithin = null, kNeutral = null;
  let clipCnt = 0;
  for (let i = 0; i < rgbPatch.length; i++) if (rgbPatch[i] >= 253.5) clipCnt++;
  const clipFrac = clipCnt / rgbPatch.length;
  if (hasPairs && clipFrac < 0.22) {
    const dxL = [], dyL = [], dwL = [];
    for (let c = 0; c < 3; c++) {
      const bc = [], dc = [], wc = [];
      for (let i = 0; i < nPairs; i++) {
        if (validPc[i][c] && pairs.wEdge[i] > 0.12) { bc.push(pairs.bOut[i][c]); dc.push(deltas[i][c]); wc.push(pairs.wEdge[i]); }
      }
      if (bc.length >= 12 && (pctOf(bc.slice(), 90) - pctOf(bc.slice(), 10)) >= 20.0) {
        const b0 = weightedMedian(bc, wc), d0 = weightedMedian(dc, wc);
        for (let i = 0; i < bc.length; i++) { dxL.push(bc[i] - b0); dyL.push(dc[i] - d0); dwL.push(wc[i]); }
      }
    }
    if (dxL.length) {
      const { slope } = huberIrlsLine(dxL, dyL, dwL, 5.0);
      if (-slope >= 0.04 && -slope <= 0.94) { kWithin = Math.max(0.045, Math.min(MAX_AUTO_OPACITY, -slope)); kCands.push(kWithin); }
    }
    const bf = [], df = [], wf = [];
    for (let i = 0; i < nPairs; i++) {
      if (pairs.wEdge[i] <= 0.12) continue;
      for (let c = 0; c < 3; c++) if (validPc[i][c]) { bf.push(pairs.bOut[i][c]); df.push(deltas[i][c]); wf.push(pairs.wEdge[i]); }
    }
    if (bf.length >= 24 && (pctOf(bf.slice(), 90) - pctOf(bf.slice(), 10)) >= 18.0) {
      const { slope, intercept } = huberIrlsLine(bf, df, wf, 4.0);
      if (-slope >= 0.04 && -slope <= 0.94) {
        const wImp = intercept / Math.max(1e-4, -slope);
        if (wImp >= -8.0 && wImp <= 265.0) { kNeutral = Math.max(0.045, Math.min(MAX_AUTO_OPACITY, -slope)); kCands.push(kNeutral); }
      }
    }
  }
  if (rmsOutY >= 3.2 && ciCnt >= 30) {
    const rRaw = rmsInRawY / Math.max(rmsOutY, 1e-4);
    if (rRaw >= 0.05 && rRaw <= 0.95) kCands.push(Math.max(0.045, Math.min(MAX_AUTO_OPACITY, 1.0 - rRaw)));
  }
  const kw254 = [];
  for (let c = 0; c < 3; c++) {
    if (chActive[c] && chBgMed[c] < 235.0) {
      const vs = [], ws = [];
      if (hasPairs) for (let i = 0; i < nPairs; i++) if (validPc[i][c]) { vs.push(deltas[i][c]); ws.push(pairs.wEdge[i]); }
      const dMed = vs.length >= 8 ? weightedMedian(vs, ws) : gradDeltas[c];
      if (dMed > 2.0) {
        const ki = dMed / Math.max(12.0, 254.0 - chBgMed[c]);
        if (ki >= 0.045 && ki <= 0.94) kw254.push(ki);
      }
    }
  }
  if (kw254.length) kCands.push(Math.max(0.045, Math.min(MAX_AUTO_OPACITY, medianOf(kw254))));

  const gridSet = [];
  for (const kc of kCands) {
    for (const off of [-0.03, 0.0, 0.03]) {
      const kv = Math.round(Math.max(0.045, Math.min(MAX_AUTO_OPACITY, kc + off)) * 1000) / 1000;
      if (!gridSet.some(g => Math.abs(kv - g) < 0.016)) gridSet.push(kv);
    }
  }

  const evalWLoss = (kVal, wVec, gPen) => {
    const rec = invertWithRegularization(rgbPatch, uMap, sz, kVal, wVec, surroundRgb, rmsOutY, false);
    const rChs = splitRgbChannels(rec, n);
    let dirLoss = 0;
    for (let c = 0; c < 3; c++) {
      const g = sobelXY(rChs[c], sz, sz);
      let da = 0;
      for (let k = 0; k < contourIdx.length; k++) {
        const idx = contourIdx[k];
        const gx = g.gx[idx], gy = g.gy[idx];
        const m = Math.hypot(gx, gy) + 1e-6, sc = m > 26.0 ? 26.0 / m : 1.0;
        da += (gx * sc) * tgx[idx] + (gy * sc) * tgy[idx];
      }
      dirLoss += (da * da) / (tEn * Math.max(peOrigC[c], 16.0));
    }
    let pairLoss = 0;
    if (hasPairs) {
      const errs = [];
      for (let c = 0; c < 3; c++) {
        const ev = [], ew = [];
        for (let i = 0; i < nPairs; i++) {
          if (validPc[i][c] && pairs.wEdge[i] > 0.12) {
            ev.push(Math.abs(deltas[i][c] - kVal * (wVec[c] - pairs.bOut[i][c])));
            ew.push(pairs.wEdge[i]);
          }
        }
        if (ev.length >= 8) errs.push(weightedMedian(ev, ew));
      }
      if (errs.length) {
        let s2 = 0; for (const e of errs) s2 += e * e;
        pairLoss = (s2 / errs.length) * 0.10;
      }
    }
    let texLoss = 0;
    if (rmsOutY >= 3.2 && ciCnt >= 30) {
      const yR = new Float32Array(n);
      for (let i = 0, p = 0; i < n; i++, p += 3) yR[i] = 0.2126 * rec[p] + 0.7152 * rec[p + 1] + 0.0722 * rec[p + 2];
      const rmsIn = hpRmsPlane(yR, coreInner, sz);
      const lr = Math.log((rmsIn + 0.6) / (rmsOutY + 0.6));
      texLoss = 0.90 * lr * lr;
    }
    const wSpread = Math.max(...wVec) - Math.min(...wVec);
    const neutralPen = 0.0018 * wSpread * wSpread;
    let priorPen = 0;
    const wMean = (wVec[0] + wVec[1] + wVec[2]) / 3.0;
    if (medDeltaAll >= 0 && wMean < 248.0) {
      if (Math.abs(kVal - ALPHA_PEAK) > 0.025) priorPen += 0.0011 * (248.0 - wMean) ** 2;
      else if (rmsOutY >= 3.2) priorPen += 0.00045 * (248.0 - wMean) ** 2;
    }
    if (rmsOutY < 3.2 && kWithin === null && kNeutral === null) {
      if (medDeltaAll >= 0) priorPen += 0.00025 * (wMean - 253.5) ** 2;
      else if (isPureWhite254) priorPen += 0.30 * Math.abs(kVal - ALPHA_PEAK) + 0.002 * (wMean - WM_WHITE) ** 2;
      else priorPen += 0.06 * Math.abs(kVal - ALPHA_PEAK);
    }
    if (Math.abs(kVal - ALPHA_PEAK) < 0.012 && wSpread < 1.0 && Math.abs(wMean - WM_WHITE) < 5.0) priorPen -= 0.035;
    else if (Math.abs(kVal - 0.50) < 0.015 && wSpread < 1.0 && wMean >= 249.0) priorPen -= 0.018;
    if (kHint !== null) priorPen += 0.12 * (kVal - kHint) ** 2;

    const fitCore = dirLoss + pairLoss;
    return { total: fitCore + texLoss + 0.045 * gPen + neutralPen + priorPen, fitCore, dirLoss, rec };
  };

  const scoreK = (kVal) => {
    const { wNeu, gpenNeu, wTint, gpenTint } = estimateWCandidates(kVal);
    const rn = evalWLoss(kVal, wNeu, gpenNeu);
    if (Math.max(...wTint) - Math.min(...wTint) > 10.0) {
      const rt = evalWLoss(kVal, wTint, gpenTint);
      if (rt.total < rn.total && rt.fitCore < rn.fitCore * 0.65 && (rn.fitCore - rt.fitCore) >= 0.06) {
        return { loss: rt.total, dirLoss: rt.dirLoss, rec: rt.rec, w: wTint };
      }
    }
    return { loss: rn.total, dirLoss: rn.dirLoss, rec: rn.rec, w: wNeu };
  };

  let bestLoss = 1e18, bestDirLoss = 1e18, bestK = ALPHA_PEAK, bestRec = new Float32Array(rgbPatch), bestW = [WM_WHITE, WM_WHITE, WM_WHITE];
  for (const kv of gridSet) {
    const r = scoreK(kv);
    if (r.loss < bestLoss) { bestLoss = r.loss; bestDirLoss = r.dirLoss; bestK = kv; bestRec = r.rec; bestW = r.w; }
  }
  for (const dk of [-0.012, 0.012]) {
    const kv = Math.max(0.045, Math.min(MAX_AUTO_OPACITY, bestK + dk));
    const r = scoreK(kv);
    if (r.loss < bestLoss * 0.985) { bestLoss = r.loss; bestDirLoss = r.dirLoss; bestK = kv; bestRec = r.rec; bestW = r.w; }
  }

  let satCnt = 0;
  for (let i = 0; i < rgbPatch.length; i++) if (rgbPatch[i] >= 254.5) satCnt++;
  if (satCnt / rgbPatch.length >= 0.04 && bestDirLoss > 0.20) {
    const wBoost = [255, 255, 255];
    for (let c = 0; c < 3; c++) {
      const vs = [], ws = [];
      if (hasPairs) for (let i = 0; i < nPairs; i++) if (validPc[i][c]) { vs.push(pairs.bOut[i][c] + deltas[i][c] / ALPHA_PEAK); ws.push(pairs.wEdge[i]); }
      if (vs.length >= 6) wBoost[c] = Math.max(252, Math.min(305, weightedMedian(vs, ws)));
      else if (chActive[c] && chBgMed[c] < 240) wBoost[c] = Math.max(252, Math.min(305, chBgMed[c] + gradDeltas[c] / ALPHA_PEAK));
    }
    if (Math.max(...wBoost) > 258.0) {
      const actVals = [];
      for (let c = 0; c < 3; c++) if (chActive[c]) actVals.push(wBoost[c]);
      const wm = medianOf(actVals.length ? actVals : wBoost.slice());
      const wbv = [wm, wm, wm];
      const recB = invertWithRegularization(rgbPatch, uMap, sz, ALPHA_PEAK, wbv, surroundRgb, rmsOutY, false);
      const rChs = splitRgbChannels(recB, n);
      let dlb = 0;
      for (let c = 0; c < 3; c++) {
        const g = sobelXY(rChs[c], sz, sz);
        let da = 0;
        for (let k = 0; k < contourIdx.length; k++) {
          const idx = contourIdx[k];
          const gx = g.gx[idx], gy = g.gy[idx], m = Math.hypot(gx, gy) + 1e-6, sc = m > 26.0 ? 26.0 / m : 1.0;
          da += (gx * sc) * tgx[idx] + (gy * sc) * tgy[idx];
        }
        dlb += (da * da) / (tEn * Math.max(peOrigC[c], 16.0));
      }
      if (dlb < Math.min(0.08, bestDirLoss * 0.45)) { bestK = ALPHA_PEAK; bestRec = recB; bestW = wbv; }
    }
  }

  if (applyBilateral && bestK >= 0.68) {
    bestRec = invertWithRegularization(rgbPatch, uMap, sz, bestK, bestW, surroundRgb, rmsOutY, true);
  }
  return { rec: bestRec, wmRgb: bestW, peakAlpha: bestK };
}

function ycbcrChromaAlphaRefine(rgbPatch, recRgb, alphaY, wmRgb, evalMask, sz) {
  const n = sz * sz;
  const cb0 = new Float32Array(n), cr0 = new Float32Array(n);
  const yRec = new Float32Array(n), cbCur = new Float32Array(n), crCur = new Float32Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 3) {
    const r0 = rgbPatch[p], g0 = rgbPatch[p + 1], b0 = rgbPatch[p + 2];
    cb0[i] = -0.168736 * r0 - 0.331264 * g0 + 0.5 * b0;
    cr0[i] = 0.5 * r0 - 0.418688 * g0 - 0.081312 * b0;
    const rr = recRgb[p], rg = recRgb[p + 1], rb = recRgb[p + 2];
    yRec[i] = 0.299 * rr + 0.587 * rg + 0.114 * rb;
    cbCur[i] = -0.168736 * rr - 0.331264 * rg + 0.5 * rb;
    crCur[i] = 0.5 * rr - 0.418688 * rg - 0.081312 * rb;
  }
  const wCb = -0.168736 * wmRgb[0] - 0.331264 * wmRgb[1] + 0.5 * wmRgb[2];
  const wCr = 0.5 * wmRgb[0] - 0.418688 * wmRgb[1] - 0.081312 * wmRgb[2];

  const chromaE = (cb, cr) => {
    const g1 = sobelXY(cb, sz, sz), g2 = sobelXY(cr, sz, sz);
    let e = 0;
    for (let i = 0; i < n; i++) if (evalMask[i]) e += g1.gx[i] ** 2 + g1.gy[i] ** 2 + g2.gx[i] ** 2 + g2.gy[i] ** 2;
    return e;
  };
  let bestE = chromaE(cbCur, crCur), bestCb = cbCur, bestCr = crCur, improved = false;
  for (const sigC of [0.65, 0.95, 1.25]) {
    const ac = sepGaussianBlur2d(alphaY, sz, sz, sigC, false);
    const cbC = new Float32Array(n), crC = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const a = Math.max(0, Math.min(MAX_ALPHA_CLAMP, ac[i]));
      const inv = 1.0 / Math.max(1.0 - MAX_ALPHA_CLAMP, 1.0 - a);
      cbC[i] = (cb0[i] - a * wCb) * inv;
      crC[i] = (cr0[i] - a * wCr) * inv;
    }
    const e = chromaE(cbC, crC);
    if (e < bestE * 0.92) { bestE = e; bestCb = cbC; bestCr = crC; improved = true; }
  }
  if (!improved) return recRgb;
  const out = new Float32Array(n * 3);
  for (let i = 0, p = 0; i < n; i++, p += 3) {
    const y = yRec[i], cb = bestCb[i], cr = bestCr[i];
    out[p] = Math.max(0, Math.min(255, y + 1.402 * cr));
    out[p + 1] = Math.max(0, Math.min(255, y - 0.344136 * cb - 0.714136 * cr));
    out[p + 2] = Math.max(0, Math.min(255, y + 1.772 * cb));
  }
  return out;
}

function quadSymmetrySignedOk(qNccs, qBgs, polarity, strict) {
  const aligned = qNccs.map(n => n * polarity);
  let active = [];
  if (polarity > 0) {
    for (let i = 0; i < 4; i++) if (qBgs[i] < 251.5 || aligned[i] >= 0.25) active.push(aligned[i]);
  } else {
    for (let i = 0; i < 4; i++) if (qBgs[i] > 3.5 || aligned[i] >= 0.25) active.push(aligned[i]);
  }
  if (!active.length) active = aligned.slice();
  active.sort((a, b) => b - a);
  if (strict) {
    if (active.length >= 4) return active[2] >= 0.34 && active[3] >= 0.16 && 0.5 * (active[1] + active[2]) >= 0.44;
    if (active.length >= 2) return active[1] >= 0.40 && active[active.length - 1] >= 0.24;
    return active[0] >= 0.65;
  }
  if (active.length >= 4) return active[2] >= 0.18 && active[3] >= 0.02;
  if (active.length >= 2) return active[1] >= 0.26;
  return active[0] >= 0.45;
}

function check4NotchConcavity(probeB, uMap, outSz, pad, dxF, dyF, szF, polarity) {
  const cx = pad + dxF + szF * 0.5, cy = pad + dyF + szF * 0.5;
  const bgVals = [], coreVals = [];
  for (let i = 0; i < outSz * outSz; i++) {
    if (uMap[i] < 0.01) bgVals.push(probeB[i]);
    else if (uMap[i] >= 0.72) coreVals.push(probeB[i]);
  }
  if (!bgVals.length || !coreVals.length) return true;
  const bgMed = medianOf(bgVals);
  const coreStep = (medianOf(coreVals) - bgMed) * polarity;
  if (coreStep < 6.0) return true;
  const rN = szF * 0.29;
  const nVals = [];
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      const nx = Math.round(cx + sx * rN), ny = Math.round(cy + sy * rN);
      if (nx >= 1 && nx < outSz - 1 && ny >= 1 && ny < outSz - 1 && uMap[ny * outSz + nx] < 0.05) {
        const sub = [];
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) sub.push(probeB[(ny + dy) * outSz + (nx + dx)]);
        nVals.push(medianOf(sub));
      }
    }
  }
  if (nVals.length < 3) return true;
  const notchStep = (medianOf(nVals) - bgMed) * polarity;
  return notchStep <= 0.55 * coreStep + 2.5;
}

function refineContinuousParams(rgba, W, H, x0, y0, sz0, isCanon, isCanon48, premul) {
  const maxDs = isCanon48 ? 0 : Math.max(6, Math.round(sz0 * 0.22));
  const maxSz = Math.min(256, sz0 + maxDs), minSz = Math.max(18, sz0 - maxDs);
  const rPos = sz0 >= 120 ? 5 : (sz0 >= 56 ? 4 : 3);
  const margin = maxDs + rPos + 6;
  const wx0 = x0 - margin, wy0 = y0 - margin;
  const winSz = maxSz + 2 * margin + 4;
  const rgbWin = extractPaddedRgb(rgba, W, H, wx0, wy0, winSz, winSz, premul);
  const rgbWinChs = splitRgbChannels(rgbWin, winSz * winSz);
  const gxWin = [], gyWin = [];
  for (let c = 0; c < 3; c++) { const g = sobelXY(rgbWinChs[c], winSz, winSz); gxWin.push(g.gx); gyWin.push(g.gy); }

  const winScoreFast = (px, py, psz) => {
    const ox = (px - 2) - wx0, oy = (py - 2) - wy0;
    if (ox < 0 || oy < 0 || ox + psz + 4 > winSz || oy + psz + 4 > winSz) return 0;
    return scoreRgbFastPrecomp(gxWin, gyWin, winSz, ox, oy, psz);
  };
  const winScoreFull = (px, py, psz) => {
    const ox = (px - 2) - wx0, oy = (py - 2) - wy0;
    if (ox < 0 || oy < 0 || ox + psz + 4 > winSz || oy + psz + 4 > winSz) return 0;
    return scoreRgbFromPrecomp(gxWin, gyWin, rgbWinChs, winSz, ox, oy, psz).absNcc;
  };

  let bestX = x0, bestY = y0, bestSz = sz0;
  let bestNcc = winScoreFast(bestX, bestY, bestSz);
  if (!(isCanon48 && bestNcc >= 0.88)) {
    for (let dy = -rPos; dy <= rPos; dy++) {
      for (let dx = -rPos; dx <= rPos; dx++) {
        const nx = x0 + dx, ny = y0 + dy;
        if (nx < 0 || ny < 0 || nx + bestSz > W || ny + bestSz > H) continue;
        const sc = winScoreFast(nx, ny, bestSz);
        if (sc > bestNcc + 0.004) { bestNcc = sc; bestX = nx; bestY = ny; }
      }
    }
  }
  if (!(isCanon48 && bestNcc >= 0.85)) {
    const cx0 = x0 + sz0 * 0.5, cy0 = y0 + sz0 * 0.5;
    const stepS = maxDs >= 6 ? 2 : 1;
    for (let szT = minSz; szT <= maxSz; szT += stepS) {
      const bxT = Math.max(0, Math.min(W - szT, Math.round(cx0 - szT * 0.5)));
      const byT = Math.max(0, Math.min(H - szT, Math.round(cy0 - szT * 0.5)));
      for (let dy = -2; dy <= 2; dy += 2) {
        for (let dx = -2; dx <= 2; dx += 2) {
          const nx = bxT + dx, ny = byT + dy;
          if (nx < 0 || ny < 0 || nx + szT > W || ny + szT > H) continue;
          const sc = winScoreFast(nx, ny, szT);
          if (sc > bestNcc + 0.004) { bestNcc = sc; bestX = nx; bestY = ny; bestSz = szT; }
        }
      }
    }
    bestNcc = Math.max(bestNcc, winScoreFull(bestX, bestY, bestSz));
    if (bestNcc < (isCanon ? 0.28 : 0.44)) return null;

    const ax = bestX, ay = bestY, asz = bestSz;
    for (let szT = Math.max(minSz, asz - 2); szT <= Math.min(maxSz, asz + 2); szT++) {
      const sh = Math.round((asz - szT) * 0.5);
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const nx = ax + sh + dx, ny = ay + sh + dy;
          if (nx < 0 || ny < 0 || nx + szT > W || ny + szT > H) continue;
          const sc = winScoreFast(nx, ny, szT);
          if (sc > bestNcc + 0.003) { bestNcc = sc; bestX = nx; bestY = ny; bestSz = szT; }
        }
      }
    }
    bestNcc = Math.max(bestNcc, winScoreFull(bestX, bestY, bestSz));
    if (!isCanon && bestNcc < 0.48) return null;
  }

  if (!isCanon) {
    const tplQ = getIntTemplate(bestSz);
    const oxQ = (bestX - 2) - wx0, oyQ = (bestY - 2) - wy0, pwQ = bestSz + 4;
    if (oxQ >= 0 && oyQ >= 0 && oxQ + pwQ <= winSz && oyQ + pwQ <= winSz) {
      let qOkAny = false;
      for (let c = 0; c < 3; c++) {
        const gxc = gxWin[c], gyc = gyWin[c], pc = rgbWinChs[c];
        const qn = [0, 0, 0, 0], qb = [128, 128, 128, 128];
        for (let q = 0; q < 4; q++) {
          const ql = tplQ.quadIdx[q];
          let qd = 0, qpe = 1e-8;
          const vals = [];
          for (let k = 0; k < ql.length; k++) {
            const ci = ql[k], cy = (ci / pwQ) | 0, cx = ci - cy * pwQ;
            const wi = (oyQ + cy) * winSz + (oxQ + cx);
            qd += gxc[wi] * tplQ.tgx[ci] + gyc[wi] * tplQ.tgy[ci];
            qpe += gxc[wi] * gxc[wi] + gyc[wi] * gyc[wi];
            vals.push(pc[wi]);
          }
          qn[q] = qd / Math.sqrt(qpe * tplQ.quadEnergies[q]);
          qb[q] = medianOf(vals);
        }
        const polQ = (qn[0] + qn[1] + qn[2] + qn[3]) >= 0 ? 1.0 : -1.0;
        if (quadSymmetrySignedOk(qn, qb, polQ, false)) { qOkAny = true; break; }
      }
      if (!qOkAny) return null;
    }
  }

  const pad = 6, outSz = bestSz + 2 * pad, nOut = outSz * outSz;
  const rgbPatch = extractPaddedRgb(rgba, W, H, bestX - pad, bestY - pad, outSz, outSz, premul);
  const uInit = renderUnitSdf(outSz, bestSz, 0, 0, 0, pad, 1.0);
  const surroundRgb = estimateSmoothSurround(rgbPatch, uInit, outSz);
  const refG = sobelXY(uInit, outSz, outSz);
  const eb = new Uint8Array(nOut);
  for (let y = 0; y < outSz; y++) {
    for (let x = 0; x < outSz; x++) {
      const i = y * outSz + x;
      if (refG.gx[i] * refG.gx[i] + refG.gy[i] * refG.gy[i] > 1e-4) {
        for (let oy = -2; oy <= 2; oy++) {
          const ny = y + oy; if (ny < 0 || ny >= outSz) continue;
          for (let ox = -2; ox <= 2; ox++) {
            const nx = x + ox; if (nx < 0 || nx >= outSz) continue;
            eb[ny * outSz + nx] = 1;
          }
        }
      }
    }
  }
  let eBeforeRgb = 1e-8;
  const pChs = splitRgbChannels(rgbPatch, nOut);
  for (let c = 0; c < 3; c++) {
    const g0 = sobelXY(pChs[c], outSz, outSz);
    for (let i = 0; i < nOut; i++) if (eb[i]) eBeforeRgb += g0.gx[i] * g0.gx[i] + g0.gy[i] * g0.gy[i];
  }

  let shapeId = 0;

  const evalObj = (dxF, dyF, szF, sigF, ewF, fixedK = null, applyBil = false, shId = null) => {
    const sid = shId === null ? shapeId : shId;
    const u = renderUnitSdf(outSz, szF, dxF, dyF, sigF, pad, ewF, sid);
    const tg = sobelXY(u, outSz, outSz);
    const cIdx = [];
    for (let i = 0; i < nOut; i++) if (tg.gx[i] * tg.gx[i] + tg.gy[i] * tg.gy[i] > 1e-4) cIdx.push(i);
    const isNat = sid === 0 && bestSz === 48 && Math.abs(szF - 48) < 0.02 && Math.abs(dxF) < 0.02 && Math.abs(dyF) < 0.02 && sigF < 0.04 && Math.abs(ewF - 1.0) < 0.05;
    const sol = solveJointAlphaAndColor(rgbPatch, u, tg.gx, tg.gy, cIdx, outSz, surroundRgb, isNat, ewF, sigF, null, fixedK, applyBil);
    const rChs = splitRgbChannels(sol.rec, nOut);
    let eGrad = 0;
    for (let c = 0; c < 3; c++) {
      const rg = sobelXY(rChs[c], outSz, outSz);
      for (let i = 0; i < nOut; i++) if (eb[i]) eGrad += rg.gx[i] * rg.gx[i] + rg.gy[i] * rg.gy[i];
    }
    return { e: eGrad, rec: sol.rec, wmRgb: sol.wmRgb, peakAlpha: sol.peakAlpha, u };
  };

  let curDx = 0, curDy = 0, curSz = bestSz, curSig = 0, curEw = 1.0;
  let best = evalObj(curDx, curDy, curSz, curSig, curEw, null, true, 0);
  if (bestSz >= 54) {
    const r96 = evalObj(curDx, curDy, curSz, curSig, curEw, null, true, 1);
    const pref96 = (r96.e < best.e * 0.992) || (bestSz === 96 && r96.peakAlpha >= 0.44 && r96.e <= best.e * 1.005);
    if (pref96) { shapeId = 1; best = r96; }
  }
  const earlyThresh = ((bestSz <= 64 && best.peakAlpha <= 0.36) || (shapeId === 1 && bestSz === 96)) ? 0.022 : 0.012;
  if (best.e / eBeforeRgb <= earlyThresh) {
    const alphaY = new Float32Array(nOut);
    for (let i = 0; i < nOut; i++) alphaY[i] = best.u[i] * best.peakAlpha;
    best.rec = ycbcrChromaAlphaRefine(rgbPatch, best.rec, alphaY, best.wmRgb, eb, outSz);
    return { bx: bestX, by: bestY, bsz: bestSz, dxF: curDx, dyF: curDy, szF: curSz, sigF: curSig, ewF: curEw, recPad: best.rec, wmRgb: best.wmRgb, peakAlpha: best.peakAlpha, shapeId };
  }

  best = evalObj(curDx, curDy, curSz, curSig, curEw, best.peakAlpha, false);
  const nativeE = best.e;
  const maxSig = isCanon48 ? 0.70 : Math.min(1.15, Math.max(0.55, 0.034 * bestSz));
  const sigCands = [0.0, 0.35, 0.70, 1.05].filter(s => s <= maxSig + 1e-3);
  const ewCands = bestSz >= 56 ? [1.0, 1.6, 2.2, 2.8] : [1.0, 1.5, 2.0];

  for (const cew of ewCands) {
    if (Math.abs(cew - curEw) < 0.05) continue;
    const r = evalObj(curDx, curDy, curSz, curSig, cew, best.peakAlpha);
    if (r.e < best.e * 0.965) { best = r; curEw = cew; }
  }
  for (const st of [{ xy: 0.35, sz: 0.60, sigG: sigCands }, { xy: 0.15, sz: 0.25, sigG: null }]) {
    for (const cdx of [curDx - st.xy, curDx + st.xy]) {
      if (Math.abs(cdx) > 1.4) continue;
      const r = evalObj(cdx, curDy, curSz, curSig, curEw, best.peakAlpha);
      if (r.e < best.e * 0.990) { best = r; curDx = cdx; }
    }
    for (const cdy of [curDy - st.xy, curDy + st.xy]) {
      if (Math.abs(cdy) > 1.4) continue;
      const r = evalObj(curDx, cdy, curSz, curSig, curEw, best.peakAlpha);
      if (r.e < best.e * 0.990) { best = r; curDy = cdy; }
    }
    for (const ds of [-st.sz, st.sz]) {
      let moved = false;
      for (let it = 0; it < 5; it++) {
        const csz = curSz + ds;
        if (csz < 16 || csz > 256 || Math.abs(csz - bestSz) > Math.max(2.2, bestSz * 0.07)) break;
        const cdx = curDx - ds * 0.5, cdy = curDy - ds * 0.5;
        const r = evalObj(cdx, cdy, csz, curSig, curEw, best.peakAlpha);
        if (r.e < best.e * 0.988) { best = r; curSz = csz; curDx = cdx; curDy = cdy; moved = true; } else break;
      }
      if (moved) break;
    }
    if (st.sigG) {
      for (const csig of st.sigG) {
        if (Math.abs(csig - curSig) < 1e-3) continue;
        const r = evalObj(curDx, curDy, curSz, csig, curEw, best.peakAlpha);
        if (r.e < best.e * 0.965) { best = r; curSig = csig; }
      }
    } else {
      for (const dsig of [-0.20, 0.20]) {
        const csig = Math.max(0, Math.min(maxSig, curSig + dsig));
        if (Math.abs(csig - curSig) < 1e-3) continue;
        const r = evalObj(curDx, curDy, curSz, csig, curEw, best.peakAlpha);
        if (r.e < best.e * 0.985) { best = r; curSig = csig; }
      }
      for (const dew of [-0.30, 0.30]) {
        const cew = Math.max(1.0, Math.min(3.2, curEw + dew));
        if (Math.abs(cew - curEw) < 0.05) continue;
        const r = evalObj(curDx, curDy, curSz, curSig, cew, best.peakAlpha);
        if (r.e < best.e * 0.985) { best = r; curEw = cew; }
      }
    }
  }
  if (bestSz === 48 && best.e >= nativeE * 0.965) { curDx = 0; curDy = 0; curSz = 48; curSig = 0; curEw = 1.0; }
  else if (bestSz === 96 && shapeId === 1 && best.e >= nativeE * 0.955) { curDx = 0; curDy = 0; curSz = 96; curSig = 0; curEw = 1.0; }
  best = evalObj(curDx, curDy, curSz, curSig, curEw, null, true);
  const alphaY = new Float32Array(nOut);
  for (let i = 0; i < nOut; i++) alphaY[i] = best.u[i] * best.peakAlpha;
  best.rec = ycbcrChromaAlphaRefine(rgbPatch, best.rec, alphaY, best.wmRgb, eb, outSz);
  return { bx: bestX, by: bestY, bsz: bestSz, dxF: curDx, dyF: curDy, szF: curSz, sigF: curSig, ewF: curEw, recPad: best.rec, wmRgb: best.wmRgb, peakAlpha: best.peakAlpha, shapeId };
}

function applyContourRingingDampener(recPatch, uMap, sz, blurSigma, edgeRatio, peakAlpha, edgeWidth) {
  const highOp = peakAlpha > 0.42;
  const softRim = blurSigma >= 0.15 || edgeWidth >= 1.45;
  if (!highOp && !softRim && edgeRatio < 0.04) return { out: recPatch, applied: false };
  const n = sz * sz;
  const star = new Uint8Array(n);
  for (let i = 0; i < n; i++) if (uMap[i] > 0.05) star[i] = 1;
  const dil1 = new Uint8Array(n), ero1 = new Uint8Array(n);
  for (let y = 0; y < sz; y++) {
    for (let x = 0; x < sz; x++) {
      const i = y * sz + x, s = star[i];
      const u = y > 0 ? star[(y - 1) * sz + x] : 0;
      const d = y + 1 < sz ? star[(y + 1) * sz + x] : 0;
      const l = x > 0 ? star[y * sz + x - 1] : 0;
      const r = x + 1 < sz ? star[y * sz + x + 1] : 0;
      dil1[i] = s | u | d | l | r;
      ero1[i] = s & u & d & l & r;
    }
  }
  const band = new Uint8Array(n);
  let bandCnt = 0;
  for (let i = 0; i < n; i++) if (dil1[i] && !ero1[i]) { band[i] = 1; bandCnt++; }
  if (!bandCnt) return { out: recPatch, applied: false };

  const recY = new Float32Array(n), cb = new Float32Array(n), cr = new Float32Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 3) {
    const r = recPatch[p], g = recPatch[p + 1], b = recPatch[p + 2];
    recY[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    cb[i] = -0.168736 * r - 0.331264 * g + 0.5 * b;
    cr[i] = 0.5 * r - 0.418688 * g - 0.081312 * b;
  }
  const { gx, gy } = sobelXY(recY, sz, sz);
  const extG = [], bandG = [];
  for (let y = 0; y < sz; y++) {
    for (let x = 0; x < sz; x++) {
      const i = y * sz + x, gm = Math.hypot(gx[i], gy[i]);
      if (band[i]) bandG.push(gm);
      else if (!dil1[i]) {
        const u = y > 0 ? dil1[(y - 1) * sz + x] : 0;
        const d = y + 1 < sz ? dil1[(y + 1) * sz + x] : 0;
        const l = x > 0 ? dil1[y * sz + x - 1] : 0;
        const r = x + 1 < sz ? dil1[y * sz + x + 1] : 0;
        if (!(u | d | l | r)) extG.push(gm);
      }
    }
  }
  const bgGrad = (extG.length ? (softRim ? pctOf(extG, 75) : medianOf(extG)) : 2.0) + 0.8;
  const bandGrad = softRim ? pctOf(bandG, 85) : medianOf(bandG);
  const excess = bandGrad / bgGrad;
  if (!highOp && !softRim && edgeRatio < 0.16 && excess < 1.38) return { out: recPatch, applied: false };
  if (!highOp && excess < 1.15 && blurSigma < 0.25 && edgeWidth < 1.45 && edgeRatio < 0.22) return { out: recPatch, applied: false };

  if ((highOp || edgeWidth >= 1.50) && excess >= (edgeWidth >= 1.50 ? 1.28 : 1.35)) {
    const rim = new Uint8Array(n);
    for (let i = 0; i < n; i++) if ((uMap[i] > 0.02 && uMap[i] < 0.90) || band[i]) rim[i] = 1;
    const blendW = Math.max(0.35, Math.min(0.85, 0.35 * (excess - 1.0)));
    const out = new Float32Array(recPatch);
    for (let y = 0; y < sz; y++) {
      for (let x = 0; x < sz; x++) {
        const i = y * sz + x;
        if (!rim[i]) continue;
        let nr = 0, ng = 0, nb = 0, den = 0;
        for (let dy = -3; dy <= 3; dy++) {
          const ny = y + dy < 0 ? 0 : (y + dy >= sz ? sz - 1 : y + dy);
          for (let dx = -3; dx <= 3; dx++) {
            if (!dx && !dy) continue;
            const nx = x + dx < 0 ? 0 : (x + dx >= sz ? sz - 1 : x + dx);
            const ni = ny * sz + nx;
            if (rim[ni]) continue;
            const wt = 1.0 / (dx * dx + dy * dy), np = ni * 3;
            nr += recPatch[np] * wt; ng += recPatch[np + 1] * wt; nb += recPatch[np + 2] * wt; den += wt;
          }
        }
        if (den > 1e-6) {
          const p = i * 3;
          out[p] = Math.max(0, Math.min(255, recPatch[p] * (1 - blendW) + (nr / den) * blendW));
          out[p + 1] = Math.max(0, Math.min(255, recPatch[p + 1] * (1 - blendW) + (ng / den) * blendW));
          out[p + 2] = Math.max(0, Math.min(255, recPatch[p + 2] * (1 - blendW) + (nb / den) * blendW));
        }
      }
    }
    return { out, applied: true };
  }

  const strength = Math.max(0.16, Math.min(0.58, 0.32 * Math.max(0, excess - 0.85) + 0.25 * Math.min(1, blurSigma)));
  const cStrength = Math.min(0.78, strength * 1.35);
  const cbS = sepGaussianBlur2d(cb, sz, sz, 1.05, true);
  const crS = sepGaussianBlur2d(cr, sz, sz, 1.05, true);
  const inv2s2 = 1.0 / (2.0 * 144.0);
  const out = new Float32Array(recPatch);
  for (let y = 0; y < sz; y++) {
    for (let x = 0; x < sz; x++) {
      const i = y * sz + x;
      if (!band[i]) continue;
      const yc = recY[i];
      let num = 0, den = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy < 0 ? 0 : (y + dy >= sz ? sz - 1 : y + dy);
        const wy = dy === 0 ? 1.0 : 0.5;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx < 0 ? 0 : (x + dx >= sz ? sz - 1 : x + dx);
          const wx = dx === 0 ? 1.0 : 0.5;
          const nv = recY[ny * sz + nx], df = nv - yc;
          const wt = wx * wy * Math.exp(-df * df * inv2s2);
          num += wt * nv; den += wt;
        }
      }
      const ym = yc * (1 - strength) + (num / Math.max(den, 1e-6)) * strength;
      const cbm = cb[i] * (1 - cStrength) + cbS[i] * cStrength;
      const crm = cr[i] * (1 - cStrength) + crS[i] * cStrength;
      const p = i * 3;
      out[p] = Math.max(0, Math.min(255, ym + 1.402 * crm));
      out[p + 1] = Math.max(0, Math.min(255, ym - 0.344136 * cbm - 0.714136 * crm));
      out[p + 2] = Math.max(0, Math.min(255, ym + 1.772 * cbm));
    }
  }
  return { out, applied: true };
}

function verifyAndExtractRemoval(rgba, W, H, cx0, cy0, csz0, ctag, isCanon, premul, isBrRoi = false) {
  const ref = refineContinuousParams(rgba, W, H, cx0, cy0, csz0, isCanon, isCanon && csz0 === 48, premul);
  if (!ref) return { payload: null, ncc: 0 };
  const { bx, by, bsz, dxF, dyF, szF, sigF, ewF, recPad, wmRgb, peakAlpha, shapeId = 0 } = ref;
  if (peakAlpha > MAX_AUTO_OPACITY) return { payload: null, ncc: 0 };

  const pad = 6, outSz = bsz + 2 * pad, nOut = outSz * outSz;
  const uRef = renderUnitSdf(outSz, szF, dxF, dyF, sigF, pad, ewF, shapeId);
  const alphaRef = new Float32Array(nOut);
  for (let i = 0; i < nOut; i++) alphaRef[i] = Math.min(MAX_ALPHA_CLAMP, uRef[i] * peakAlpha);
  const { gx: tgx, gy: tgy } = sobelXY(uRef, outSz, outSz);
  const contourIdx = [];
  let tEnergy = 1e-8;
  for (let i = 0; i < nOut; i++) {
    const m2 = tgx[i] * tgx[i] + tgy[i] * tgy[i];
    if (m2 > 1e-4) { contourIdx.push(i); tEnergy += m2; }
  }

  const rgbBeforePad = extractPaddedRgb(rgba, W, H, bx - pad, by - pad, outSz, outSz, premul);
  const recU8Pad = new Float32Array(nOut * 3);
  for (let i = 0; i < recU8Pad.length; i++) recU8Pad[i] = Math.max(0, Math.min(255, Math.round(recPad[i])));

  const yB = new Float32Array(nOut), yA = new Float32Array(nOut);
  for (let i = 0, p = 0; i < nOut; i++, p += 3) {
    yB[i] = 0.2126 * rgbBeforePad[p] + 0.7152 * rgbBeforePad[p + 1] + 0.0722 * rgbBeforePad[p + 2];
    yA[i] = 0.2126 * recU8Pad[p] + 0.7152 * recU8Pad[p + 1] + 0.0722 * recU8Pad[p + 2];
  }
  const bChs = splitRgbChannels(rgbBeforePad, nOut);
  const aChs = splitRgbChannels(recU8Pad, nOut);
  const probes = [[yB, yA], [bChs[0], aChs[0]], [bChs[1], aChs[1]], [bChs[2], aChs[2]]];
  let bestProbeSc = -1, probeB = yB, probeA = yA, probePol = 1.0, probeCh = 0;
  for (let ci = 0; ci < 4; ci++) {
    const [pb, pa] = probes[ci];
    const g = sobelXY(pb, outSz, outSz);
    let d0 = 0, pe0 = 1e-8, rd0 = 0, rpe0 = 1e-8;
    for (let k = 0; k < contourIdx.length; k++) {
      const idx = contourIdx[k], gx = g.gx[idx], gy = g.gy[idx];
      d0 += gx * tgx[idx] + gy * tgy[idx]; pe0 += gx * gx + gy * gy;
      const m = Math.hypot(gx, gy) + 1e-6, sc = m > 26.0 ? 26.0 / m : 1.0;
      const rx = gx * sc, ry = gy * sc;
      rd0 += rx * tgx[idx] + ry * tgy[idx]; rpe0 += rx * rx + ry * ry;
    }
    const n0 = d0 / Math.sqrt(pe0 * tEnergy), dl0 = d0 / tEnergy, rn0 = rd0 / Math.sqrt(rpe0 * tEnergy);
    const scP = Math.max(Math.abs(n0), Math.abs(rn0));
    if (Math.abs(dl0) >= 0.45 && scP > bestProbeSc + (ci > 0 ? 0.04 : 0.0)) {
      bestProbeSc = scP; probeB = pb; probeA = pa;
      probePol = (Math.abs(n0) >= Math.abs(rn0) ? n0 : rn0) >= 0 ? 1.0 : -1.0;
      probeCh = ci;
    }
  }

  const { gx: pgx, gy: pgy } = sobelXY(probeB, outSz, outSz);
  let evalIdx = contourIdx, tEnEval = tEnergy;
  let maxPB = -1, minPBc = 999;
  for (let i = 0; i < nOut; i++) if (probeB[i] > maxPB) maxPB = probeB[i];
  for (let k = 0; k < contourIdx.length; k++) if (probeB[contourIdx[k]] < minPBc) minPBc = probeB[contourIdx[k]];
  if (probePol > 0 && maxPB >= 253.5 && minPBc < 252.0) {
    const uc = []; let tu = 0;
    for (let k = 0; k < contourIdx.length; k++) {
      const idx = contourIdx[k];
      if (probeB[idx] < 252.0) { uc.push(idx); tu += tgx[idx] * tgx[idx] + tgy[idx] * tgy[idx]; }
    }
    if (uc.length >= 14 && tu >= (isCanon ? 0.06 : 0.25) * tEnergy) { evalIdx = uc; tEnEval = tu + 1e-8; }
  }

  let dotB = 0, peB = 1e-8, rDotB = 0, rPeB = 1e-8;
  for (let k = 0; k < evalIdx.length; k++) {
    const idx = evalIdx[k], gx = pgx[idx], gy = pgy[idx];
    dotB += gx * tgx[idx] + gy * tgy[idx]; peB += gx * gx + gy * gy;
    const m = Math.hypot(gx, gy) + 1e-6, sc = m > 26.0 ? 26.0 / m : 1.0;
    const rx = gx * sc, ry = gy * sc;
    rDotB += rx * tgx[idx] + ry * tgy[idx]; rPeB += rx * rx + ry * ry;
  }
  dotB *= probePol; rDotB *= probePol;
  let gradNccB = dotB / Math.sqrt(peB * tEnEval), deltaB = dotB / tEnEval;
  const robNccB = rDotB / Math.sqrt(rPeB * tEnEval), robDeltaB = rDotB / tEnEval;

  const minFullSz = Math.max(22, Math.round(0.015 * Math.min(W, H)));
  if (!isCanon && szF < minFullSz - 1.5) return { payload: null, ncc: Math.max(gradNccB, robNccB) };

  const midX = pad + dxF + szF * 0.5, midY = pad + dyF + szF * 0.5;
  const qD = [0, 0, 0, 0], qPe = [1e-8, 1e-8, 1e-8, 1e-8], qTe = [1e-8, 1e-8, 1e-8, 1e-8];
  const qrD = [0, 0, 0, 0], qrPe = [1e-8, 1e-8, 1e-8, 1e-8];
  const qVals = [[], [], [], []];
  for (let k = 0; k < evalIdx.length; k++) {
    const idx = evalIdx[k], py = (idx / outSz) | 0, px = idx - py * outSz;
    const q = (py >= midY ? 2 : 0) + (px >= midX ? 1 : 0);
    const gx = pgx[idx], gy = pgy[idx];
    qD[q] += gx * tgx[idx] + gy * tgy[idx]; qPe[q] += gx * gx + gy * gy;
    const m = Math.hypot(gx, gy) + 1e-6, sc = m > 26.0 ? 26.0 / m : 1.0;
    const rx = gx * sc, ry = gy * sc;
    qrD[q] += rx * tgx[idx] + ry * tgy[idx]; qrPe[q] += rx * rx + ry * ry;
    qTe[q] += tgx[idx] * tgx[idx] + tgy[idx] * tgy[idx];
    qVals[q].push(probeB[idx]);
  }
  const qNccs = [0, 0, 0, 0], qRNccs = [0, 0, 0, 0], qBgs = [probePol > 0 ? 255 : 0, probePol > 0 ? 255 : 0, probePol > 0 ? 255 : 0, probePol > 0 ? 255 : 0], qDeltas = [0, 0, 0, 0];
  for (let q = 0; q < 4; q++) {
    if (qVals[q].length) {
      qNccs[q] = qD[q] / Math.sqrt(qPe[q] * qTe[q]);
      qRNccs[q] = qrD[q] / Math.sqrt(qrPe[q] * qTe[q]);
      qBgs[q] = medianOf(qVals[q]);
      qDeltas[q] = (qD[q] / qTe[q]) * probePol;
    }
  }

  const useRobust = robNccB > gradNccB + 0.08 && robNccB >= (isCanon ? 0.42 : 0.58);
  const effNccB = useRobust ? robNccB : gradNccB;
  const effDelta = useRobust ? robDeltaB : deltaB;

  let minNcc = isCanon ? 0.34 : 0.56;
  let lowSnrRescue = false;
  if (effDelta < 2.2) {
    const strictLow = isCanon ? 0.54 : 0.68;
    if (isCanon && effNccB >= 0.38 && effNccB < strictLow) lowSnrRescue = true;
    else minNcc = Math.max(minNcc, strictLow);
  }
  if (effNccB < minNcc || effDelta < 0.48) return { payload: null, ncc: effNccB };

  if (!isCanon && (sigF >= 0.35 || ewF >= 2.4)) {
    const uSharp = renderUnitSdf(outSz, szF, dxF, dyF, 0, pad, 1.0);
    const sg = sobelXY(uSharp, outSz, outSz);
    let sd = 0, spe = 1e-8, ste = 1e-8;
    for (let i = 0; i < nOut; i++) {
      const m2 = sg.gx[i] * sg.gx[i] + sg.gy[i] * sg.gy[i];
      if (m2 > 1e-4) { sd += pgx[i] * sg.gx[i] + pgy[i] * sg.gy[i]; spe += pgx[i] * pgx[i] + pgy[i] * pgy[i]; ste += m2; }
    }
    if (Math.abs(sd) / Math.sqrt(spe * ste) < 0.44) return { payload: null, ncc: effNccB };
  }

  const qUse = useRobust ? qRNccs : qNccs;
  if (!quadSymmetrySignedOk(qUse, qBgs, probePol, !isCanon)) return { payload: null, ncc: effNccB };
  if (!check4NotchConcavity(probeB, uRef, outSz, pad, dxF, dyF, szF, probePol)) return { payload: null, ncc: effNccB };

  if (!useRobust) {
    const actD = [];
    for (let q = 0; q < 4; q++) if (probePol > 0 ? qBgs[q] < 248.0 : qBgs[q] > 8.0) actD.push(qDeltas[q]);
    if (actD.length >= 3) {
      const dMed = medianOf(actD.slice()), dMax = Math.max(...actD);
      const ratioLim = (isCanon && evalIdx !== contourIdx) ? 5.2 : 3.8;
      if (dMed <= 0.25 || dMax > ratioLim * Math.max(dMed, 2.0)) return { payload: null, ncc: effNccB };
    }
  }

  const wLuma = 0.2126 * wmRgb[0] + 0.7152 * wmRgb[1] + 0.0722 * wmRgb[2];
  if (wLuma < -0.5 || wLuma > 308.0) return { payload: null, ncc: effNccB };

  const bgPB = [], corePB = [], bgPA = [], corePA = [], coreY = [], bgY = [];
  for (let i = 0; i < nOut; i++) {
    if (uRef[i] < 0.01) { bgPB.push(probeB[i]); bgPA.push(probeA[i]); bgY.push(yB[i]); }
    else if (uRef[i] >= 0.72) { corePB.push(probeB[i]); corePA.push(probeA[i]); coreY.push(yB[i]); }
  }
  if (corePB.length && bgPB.length) {
    const stepB = (medianOf(corePB) - medianOf(bgPB)) * probePol;
    const stepA = (medianOf(corePA) - medianOf(bgPA)) * probePol;
    if (!isCanon) {
      if (stepB < 0.55) return { payload: null, ncc: effNccB };
      if (stepB >= 6.0 && Math.abs(stepA) > 0.38 * stepB + 3.5) return { payload: null, ncc: effNccB };
      if (stepB >= 30.0) {
        const stdOf = (arr) => {
          let s = 0; for (const v of arr) s += v;
          const m = s / arr.length;
          let v2 = 0; for (const v of arr) v2 += (v - m) ** 2;
          return Math.sqrt(v2 / arr.length);
        };
        const ycStd = stdOf(coreY), ybStd = stdOf(bgY);
        if (ybStd >= 4.0 && ycStd / Math.max(ybStd, 1e-4) < 0.07) return { payload: null, ncc: effNccB };
        const ycMed = medianOf(coreY.slice()), ybMed = medianOf(bgY.slice());
        if (ycStd < 0.85 && ycMed >= 250.5 && ybMed < 200.0 && peakAlpha >= 0.89) {
          if ((ycMed - ybMed) / Math.max(1.0, 255.0 - ybMed) >= 0.93) return { payload: null, ncc: effNccB };
        }
      }
    }
  }

  const { gx: rgx, gy: rgy } = sobelXY(probeA, outSz, outSz);
  let dotA = 0, peA = 1e-8, rDotA = 0, rPeA = 1e-8;
  for (let k = 0; k < evalIdx.length; k++) {
    const idx = evalIdx[k], gx = rgx[idx], gy = rgy[idx];
    dotA += gx * tgx[idx] + gy * tgy[idx]; peA += gx * gx + gy * gy;
    const m = Math.hypot(gx, gy) + 1e-6, sc = m > 26.0 ? 26.0 / m : 1.0;
    const rx = gx * sc, ry = gy * sc;
    rDotA += rx * tgx[idx] + ry * tgy[idx]; rPeA += rx * rx + ry * ry;
  }
  dotA *= probePol; rDotA *= probePol;
  let gradNccA = dotA / Math.sqrt(Math.max(peA, 0.10 * peB) * tEnEval);
  let edgeRatio = peA / peB;
  const robNccA = rDotA / Math.sqrt(Math.max(rPeA, 0.10 * rPeB) * tEnEval);
  const robEr = rPeA / rPeB;

  let rgbEB = 1e-8, rgbEA = 1e-8;
  for (let c = 0; c < 3; c++) {
    const gb = sobelXY(bChs[c], outSz, outSz), ga = sobelXY(aChs[c], outSz, outSz);
    for (let k = 0; k < evalIdx.length; k++) {
      const idx = evalIdx[k];
      rgbEB += gb.gx[idx] ** 2 + gb.gy[idx] ** 2;
      rgbEA += ga.gx[idx] ** 2 + ga.gy[idx] ** 2;
    }
  }
  const rgbEr = rgbEA / rgbEB;
  const wSpread = Math.max(...wmRgb) - Math.min(...wmRgb);
  const normScale = (1.0 - 0.55 * peakAlpha) ** 2;
  let neuralErRescue = false;
  if (!isCanon) {
    if (wSpread > 52.0 && rgbEr > 0.20) return { payload: null, ncc: effNccB };
    if (wSpread > 90.0 && peakAlpha > 0.80) return { payload: null, ncc: effNccB };
    if (rgbEr > 0.56 && edgeRatio > 0.42) {
      const canRescue =
        wSpread <= 45.0 &&
        ((gradNccB - gradNccA) >= 0.44 || (robNccB - robNccA) >= 0.44) &&
        (Math.abs(gradNccA) <= 0.18 || Math.abs(robNccA) <= 0.20) &&
        ((edgeRatio * normScale) <= 0.96 || robEr <= 0.88) &&
        (rgbEr * normScale) <= 0.96;
      if (canRescue) neuralErRescue = true;
      else return { payload: null, ncc: effNccB };
    }
  }

  const minDrop = isCanon ? 0.24 : 0.36;
  let maxEr;
  if (isCanon) maxEr = Math.min(0.99, Math.max(0.85, 1.12 - 0.55 * gradNccB * gradNccB));
  else {
    maxEr = 0.48;
    if ((gradNccB - gradNccA) >= 0.50 && Math.abs(gradNccA) <= 0.16 && gradNccB >= 0.70) {
      maxEr = Math.min(0.70, Math.max(0.48, 0.96 - 0.45 * gradNccB * gradNccB));
    }
  }
  let maxAfter = isCanon ? 0.32 : 0.24;
  const deltaA = Math.abs(dotA / tEnEval);
  if (edgeRatio <= 0.06 && deltaA <= 1.35 && gradNccB >= 0.85) maxAfter = 0.52;
  let l2ErOk = (edgeRatio <= maxEr) || (isCanon && robEr <= 0.88) || (isCanon && (edgeRatio * normScale) <= 0.96 && Math.abs(gradNccA) <= 0.14 && (gradNccB - gradNccA) >= 0.30);
  if (!isCanon && !l2ErOk) {
    if (
      wSpread <= 45.0 &&
      (gradNccB - gradNccA) >= 0.44 &&
      Math.abs(gradNccA) <= 0.18 &&
      ((edgeRatio * normScale) <= 0.96 || robEr <= 0.88) &&
      (rgbEr * normScale) <= 0.96
    ) {
      l2ErOk = true;
      neuralErRescue = true;
    }
  }
  const l2Pass = (gradNccB - gradNccA) >= minDrop && Math.abs(gradNccA) <= maxAfter && l2ErOk;
  const robErOk = (robEr <= 0.88) || (isCanon && (robEr * normScale) <= 0.94 && Math.abs(robNccA) <= 0.22);
  const robPass = useRobust && (robNccB - robNccA) >= 0.30 && Math.abs(robNccA) <= 0.28 && robErOk;

  if (useRobust && robPass) { gradNccB = robNccB; gradNccA = robNccA; edgeRatio = robEr; }
  else if (!l2Pass) return { payload: null, ncc: effNccB };

  // StarNet-32 neural verification gate (1:1 synced with Python corner_mark_cleaner.py)
  const alignedQ = qUse.map(q => q * probePol);
  const sn = verifyCandidateStarNetJS(rgbBeforePad, recU8Pad, uRef, outSz, {
    grad_ncc_b: gradNccB, grad_ncc_a: gradNccA, edge_ratio: edgeRatio, rgb_er: rgbEr,
    peak_alpha: peakAlpha, w_luma: wLuma, w_spread: wSpread,
    q_min: Math.min(...alignedQ), q_med: medianOf(alignedQ.slice()),
    polarity: probePol, delta_b: effDelta,
  });
  const isPartialClip = isCanon && evalIdx !== contourIdx;
  if (lowSnrRescue) {
    const reqP = (isCanon && probePol < 0 && Math.abs(gradNccA) <= 0.14) ? 0.72 : 0.85;
    if (sn.pWm < reqP || Math.abs(gradNccA) > 0.16) return { payload: null, ncc: gradNccB };
  } else if (neuralErRescue) {
    const reqErP = isBrRoi ? 0.72 : 0.86;
    if (sn.pWm < reqErP) return { payload: null, ncc: gradNccB };
  } else if (isPartialClip && gradNccB >= 0.55 && Math.abs(gradNccA) <= 0.16) {
    // Blown highlight covers part of star: trust strict clipped physics proof
  } else {
    const nThresh = isCanon ? 0.25 : 0.45;
    if (sn.pWm < nThresh) return { payload: null, ncc: gradNccB };
  }

  const damp = applyContourRingingDampener(recPad, uRef, outSz, sigF, edgeRatio, peakAlpha, ewF);
  const recFinalPad = damp.out;
  const finalProbe = new Float32Array(nOut);
  for (let i = 0, p = 0; i < nOut; i++, p += 3) {
    const r = Math.max(0, Math.min(255, Math.round(recFinalPad[p])));
    const g = Math.max(0, Math.min(255, Math.round(recFinalPad[p + 1])));
    const b = Math.max(0, Math.min(255, Math.round(recFinalPad[p + 2])));
    finalProbe[i] = probeCh === 1 ? r : (probeCh === 2 ? g : (probeCh === 3 ? b : 0.2126 * r + 0.7152 * g + 0.0722 * b));
  }
  const fg = sobelXY(finalProbe, outSz, outSz);
  let df = 0, pef = 1e-8;
  for (let k = 0; k < evalIdx.length; k++) {
    const idx = evalIdx[k];
    df += fg.gx[idx] * tgx[idx] + fg.gy[idx] * tgy[idx];
    pef += fg.gx[idx] * fg.gx[idx] + fg.gy[idx] * fg.gy[idx];
  }
  gradNccA = (df * probePol) / Math.sqrt(Math.max(pef, 0.10 * peB) * tEnEval);
  edgeRatio = pef / peB;

  const writeMask = new Uint8Array(nOut);
  for (let i = 0; i < nOut; i++) if (uRef[i] > 0.008) writeMask[i] = 1;
  if (damp.applied) {
    const sm = new Uint8Array(nOut);
    for (let i = 0; i < nOut; i++) if (uRef[i] > 0.05) sm[i] = 1;
    for (let y = 0; y < outSz; y++) {
      for (let x = 0; x < outSz; x++) {
        const i = y * outSz + x;
        if ((y > 0 && sm[i - outSz]) || (y + 1 < outSz && sm[i + outSz]) || (x > 0 && sm[i - 1]) || (x + 1 < outSz && sm[i + 1])) writeMask[i] = 1;
      }
    }
  }
  return {
    ncc: gradNccB,
    payload: {
      bx, by, pad, outSz, dxF, dyF, szF, sigF, ewF, peakAlpha, wmRgb, wLuma,
      gradNccBefore: gradNccB, gradNccAfter: gradNccA, edgeRatio, tag: ctag,
      recFinalPad, alphaRef, writeMask, neuralProb: sn.pWm,
    },
  };
}

function detectHighkeyInkMark(rgba, W, H, cands) {
  const pad = 6;
  const evalInkBox = (bx, by, sz, tag) => {
    if (bx < 0 || by < 0 || bx + sz > W || by + sz > H) return null;
    const outSz = sz + 2 * pad, n = outSz * outSz;
    const patch = extractPaddedRgb(rgba, W, H, bx - pad, by - pad, outSz, outSz, false);
    const uRef = renderUnitSdf(outSz, sz, 0, 0, 0, pad, 1.0);
    const yB = new Float32Array(n), minB = new Float32Array(n);
    const allMin = [];
    for (let i = 0, p = 0; i < n; i++, p += 3) {
      const r = patch[p], g = patch[p + 1], b = patch[p + 2];
      yB[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const mn = Math.min(r, g, b); minB[i] = mn; allMin.push(mn);
    }
    if (medianOf(allMin) < 240.0) return null;

    for (const [probeB, isMin] of [[yB, false], [minB, true]]) {
      const inkCore = [], inkOut = [];
      for (let i = 0; i < n; i++) {
        if (probeB[i] < 215.0) {
          if (uRef[i] >= 0.72) inkCore.push(probeB[i]);
          else if (uRef[i] < 0.01) inkOut.push(probeB[i]);
        }
      }
      if (inkCore.length < 18 || inkOut.length < 18) continue;
      const cP15 = pctOf(inkCore, 15), oP15 = pctOf(inkOut, 15);
      if (oP15 > 160.0 || cP15 <= oP15 + 14.0) continue;
      let kEst = Math.max(0.15, Math.min(0.78, (cP15 - oP15) / Math.max(30.0, 253.5 - oP15)));
      const wVal = Math.abs(kEst - ALPHA_PEAK) <= 0.05 ? WM_WHITE : 254.0;
      if (Math.abs(kEst - ALPHA_PEAK) <= 0.04) kEst = ALPHA_PEAK;
      else if (Math.abs(kEst - 0.50) <= 0.04) kEst = 0.50;

      const alphaRef = new Float32Array(n), rec = new Float32Array(n * 3);
      const inkCoreA = [], inkOutA = [], idxAll = [];
      let sumU = 0, sumPb = 0, sumPa = 0;
      const probeA = new Float32Array(n);
      for (let i = 0, p = 0; i < n; i++, p += 3) {
        const a = Math.min(MAX_ALPHA_CLAMP, uRef[i] * kEst);
        alphaRef[i] = a;
        const inv = 1.0 / Math.max(0.08, 1.0 - a);
        const r = Math.max(0, Math.min(255, (patch[p] - a * wVal) * inv));
        const g = Math.max(0, Math.min(255, (patch[p + 1] - a * wVal) * inv));
        const b = Math.max(0, Math.min(255, (patch[p + 2] - a * wVal) * inv));
        rec[p] = r; rec[p + 1] = g; rec[p + 2] = b;
        const pa = isMin ? Math.min(r, g, b) : (0.2126 * r + 0.7152 * g + 0.0722 * b);
        probeA[i] = pa;
        if (probeB[i] < 215.0) {
          if (uRef[i] >= 0.72) inkCoreA.push(pa);
          else if (uRef[i] < 0.01) inkOutA.push(pa);
        }
        if (pa < Math.min(175.0, oP15 + 70.0) && probeB[i] < 228.0) {
          idxAll.push(i); sumU += uRef[i]; sumPb += probeB[i]; sumPa += pa;
        }
      }
      if (idxAll.length < 32) continue;
      const cnt = idxAll.length, mU = sumU / cnt, mPb = sumPb / cnt, mPa = sumPa / cnt;
      let vU = 0, vPb = 0, vPa = 0, covB = 0, covA = 0;
      for (const i of idxAll) {
        const du = uRef[i] - mU, dpb = probeB[i] - mPb, dpa = probeA[i] - mPa;
        vU += du * du; vPb += dpb * dpb; vPa += dpa * dpa; covB += du * dpb; covA += du * dpa;
      }
      if (Math.sqrt(vU / cnt) < 0.14 || Math.sqrt(vPb / cnt) < 2.0 || vPa < 1e-6) continue;
      const cb = covB / Math.sqrt(vU * vPb), ca = covA / Math.sqrt(vU * vPa);
      if (cb >= 0.74 && Math.abs(ca) <= 0.30 && Math.abs(pctOf(inkCoreA, 15) - pctOf(inkOutA, 15)) <= 15.0) {
        const writeMask = new Uint8Array(n);
        for (let i = 0; i < n; i++) if (uRef[i] > 0.008) writeMask[i] = 1;
        return {
          bx, by, pad, outSz, dxF: 0, dyF: 0, szF: sz, sigF: 0, ewF: 1.0, peakAlpha: kEst,
          wmRgb: [wVal, wVal, wVal], wLuma: wVal, gradNccBefore: cb, gradNccAfter: ca, edgeRatio: 0.15,
          tag: `${tag}_ink`, recFinalPad: rec, alphaRef, writeMask, neuralProb: -1.0,
        };
      }
    }
    return null;
  };

  for (const c of cands) {
    if (!c.isPri) continue;
    const hit = evalInkBox(c.x, c.y, c.sz, c.tag);
    if (hit) return hit;
  }

  // Non-canonical white-document bottom-right scan
  const subSample = [];
  for (let y = 0; y < H; y += 4) for (let x = 0; x < W; x += 4) {
    const p = (y * W + x) * 4;
    subSample.push(Math.min(rgba[p], rgba[p + 1], rgba[p + 2]));
  }
  if (pctOf(subSample, 60) < 242.0) return null;
  const ry0 = Math.floor(H * 0.55), rx0 = Math.floor(W * 0.55);
  const sh = H - ry0, sw = W - rx0;
  const inkVals = [];
  const subMin = new Float32Array(sh * sw);
  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      const p = ((ry0 + y) * W + (rx0 + x)) * 4;
      const mn = Math.min(rgba[p], rgba[p + 1], rgba[p + 2]);
      subMin[y * sw + x] = mn;
      if (mn < 225.0) inkVals.push(mn);
    }
  }
  if (inkVals.length < 60) return null;
  const oFloor = pctOf(inkVals, 10);
  if (oFloor > 150.0) return null;

  // Coarse 4px stride scan for lifted ink blob inside star
  let bestGlobal = null, bestSc = -1;
  for (const sz of [36, 42, 48, 54, 64, 76, 96]) {
    if (sz > Math.min(sh, sw) - 8) continue;
    const u = getIntTemplate(sz).unit;
    // Sample every 2px inside star for speed
    const uPts = [];
    for (let uy = 0; uy < sz; uy += 2) for (let ux = 0; ux < sz; ux += 2) if (u[uy * sz + ux] > 0.25) uPts.push(ux, uy, u[uy * sz + ux]);
    let bestLift = 0, bpx = 0, bpy = 0;
    for (let py = 0; py <= sh - sz; py += 4) {
      for (let px = 0; px <= sw - sz; px += 4) {
        let sNum = 0, sDen = 3.0;
        for (let k = 0; k < uPts.length; k += 3) {
          const v = subMin[(py + uPts[k + 1]) * sw + (px + uPts[k])];
          if (v < 225.0) { sNum += Math.max(0, Math.min(120, v - oFloor)) * uPts[k + 2]; sDen += uPts[k + 2]; }
        }
        const ml = sNum / sDen;
        if (ml > bestLift) { bestLift = ml; bpx = px; bpy = py; }
      }
    }
    if (bestLift < 16.0) continue;
    const cx = rx0 + bpx, cy = ry0 + bpy;
    for (const dsz of [-2, 0, 2]) {
      const s2 = sz + dsz;
      for (const dy of [-3, 0, 3]) for (const dx of [-3, 0, 3]) {
        const h2 = evalInkBox(cx + dx, cy + dy, s2, `doc_s${s2}`);
        if (h2) {
          const sc = h2.gradNccBefore - Math.abs(h2.gradNccAfter) * 0.5 + 0.002 * s2;
          if (sc > bestSc) { bestSc = sc; bestGlobal = h2; }
        }
      }
    }
  }
  return bestGlobal;
}

export function detectAndRemoveCornerMarkInPlace(rgba, W, H) {
  if (W < 64 || H < 64) return { detected: false, removed: false, removed_count: 0 };
  let hasTransparency = false;
  for (let i = 3; i < rgba.length; i += 4) if (rgba[i] < 250) { hasTransparency = true; break; }

  const cands = getCandidateLayouts(W, H);
  const tier1Scored = [];
  let bestRejectedNcc = 0;
  for (const c of cands) {
    const sc = scoreRgbIntPatch(rgba, W, H, c.x, c.y, c.sz, hasTransparency);
    if (sc.absNcc > bestRejectedNcc) bestRejectedNcc = sc.absNcc;
    if (sc.absNcc >= 0.24 && sc.maxAbsDelta >= 0.42) {
      tier1Scored.push({ ...c, ncc: sc.absNcc, dMax: sc.maxAbsDelta, rank: sc.absNcc + (c.isPri ? 0.08 : 0) });
    }
  }
  tier1Scored.sort((a, b) => b.rank - a.rank);

  const tier1Top = [];
  for (const c of tier1Scored) {
    const cx = c.x + c.sz * 0.5, cy = c.y + c.sz * 0.5;
    if (tier1Top.some(t => Math.hypot(cx - (t.x + t.sz * 0.5), cy - (t.y + t.sz * 0.5)) < Math.max(c.sz, t.sz) * 0.40 && Math.abs(c.sz - t.sz) <= 4)) continue;
    let bx = c.x, by = c.y, bestNcc = c.ncc, bestDm = c.dMax;
    const padJ = 4, jsz = c.sz + 2 * padJ + 4;
    const jwin = extractPaddedRgb(rgba, W, H, c.x - padJ - 2, c.y - padJ - 2, jsz, jsz, hasTransparency);
    const jChs = splitRgbChannels(jwin, jsz * jsz);
    const jgx = [], jgy = [];
    for (let ch = 0; ch < 3; ch++) { const g = sobelXY(jChs[ch], jsz, jsz); jgx.push(g.gx); jgy.push(g.gy); }
    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        if (!dx && !dy) continue;
        const nx = c.x + dx, ny = c.y + dy;
        if (nx < 0 || ny < 0 || nx + c.sz > W || ny + c.sz > H) continue;
        const r2 = scoreRgbFromPrecomp(jgx, jgy, jChs, jsz, padJ + dx, padJ + dy, c.sz);
        if (r2.absNcc > bestNcc + 0.015) { bestNcc = r2.absNcc; bestDm = r2.maxAbsDelta; bx = nx; by = ny; }
      }
    }
    tier1Top.push({ sz: c.sz, bx, by, tag: c.tag, isPri: c.isPri, ncc: bestNcc, dMax: bestDm });
    if (tier1Top.length >= 5) break;
  }

  const removedPayloads = [];
  for (const t1 of tier1Top) {
    if (t1.ncc >= (t1.isPri ? 0.34 : 0.44) && t1.dMax >= 0.45) {
      const v = verifyAndExtractRemoval(rgba, W, H, t1.bx, t1.by, t1.sz, t1.tag, t1.isPri, hasTransparency);
      if (v.ncc > bestRejectedNcc) bestRejectedNcc = v.ncc;
      if (v.payload) { removedPayloads.push(v.payload); break; }
    }
  }

  if (!removedPayloads.length && !hasTransparency) {
    const inkPl = detectHighkeyInkMark(rgba, W, H, cands);
    if (inkPl) removedPayloads.push(inkPl);
  }

  if (!removedPayloads.length) {
    const brPeaks = scanBrCornerMultiscale(rgba, W, H, hasTransparency, 8);
    for (const pk of brPeaks) {
      const v = verifyAndExtractRemoval(rgba, W, H, pk.x, pk.y, pk.sz, pk.tag, false, hasTransparency, true);
      if (v.ncc > bestRejectedNcc) bestRejectedNcc = v.ncc;
      if (v.payload) { removedPayloads.push(v.payload); break; }
    }
  }

  if (!removedPayloads.length) {
    const peaks = scanFullImageRgbMultiscale(rgba, W, H, hasTransparency, 8);
    for (const pk of peaks) {
      if (removedPayloads.length >= 3) break;
      if (removedPayloads.length) {
        const pSz = removedPayloads[0].szF;
        if (pk.sz < pSz * 0.45 || pk.sz > pSz * 2.2) continue;
      }
      const rcx = pk.x + pk.sz * 0.5, rcy = pk.y + pk.sz * 0.5;
      if (removedPayloads.some(rp => Math.hypot(rcx - (rp.bx + rp.dxF + rp.szF * 0.5), rcy - (rp.by + rp.dyF + rp.szF * 0.5)) < Math.max(pk.sz, rp.szF) * 0.65)) continue;
      const v = verifyAndExtractRemoval(rgba, W, H, pk.x, pk.y, pk.sz, pk.tag, false, hasTransparency, false);
      if (v.ncc > bestRejectedNcc) bestRejectedNcc = v.ncc;
      if (v.payload) removedPayloads.push(v.payload);
    }
  }

  if (!removedPayloads.length) {
    return { detected: false, removed: false, removed_count: 0, grad_ncc_before: Math.round(bestRejectedNcc * 10000) / 10000 };
  }

  const allBboxes = [];
  for (const pl of removedPayloads) {
    const py0 = pl.by - pl.pad, px0 = pl.bx - pl.pad, outSz = pl.outSz;
    for (let sy = 0; sy < outSz; sy++) {
      const iy = py0 + sy;
      if (iy < 0 || iy >= H) continue;
      const dstRow = iy * W, srcRow = sy * outSz;
      for (let sx = 0; sx < outSz; sx++) {
        const ix = px0 + sx;
        if (ix < 0 || ix >= W) continue;
        const si = srcRow + sx;
        if (!pl.writeMask[si]) continue;
        const dp = (dstRow + ix) * 4, sp = si * 3;
        if (hasTransparency) {
          const aOut = rgba[dp + 3] / 255.0;
          if (aOut >= 0.996) {
            rgba[dp] = Math.max(0, Math.min(255, Math.round(pl.recFinalPad[sp])));
            rgba[dp + 1] = Math.max(0, Math.min(255, Math.round(pl.recFinalPad[sp + 1])));
            rgba[dp + 2] = Math.max(0, Math.min(255, Math.round(pl.recFinalPad[sp + 2])));
          } else {
            const aWm = Math.max(0, Math.min(MAX_ALPHA_CLAMP, pl.alphaRef[si] * (pl.wLuma / 255.0)));
            let aBg = (aOut - aWm) / Math.max(1.0 - MAX_ALPHA_CLAMP, 1.0 - aWm);
            if (aBg <= 0.015) { rgba[dp] = rgba[dp + 1] = rgba[dp + 2] = rgba[dp + 3] = 0; }
            else {
              if (aBg > 1.0) aBg = 1.0;
              const invA = 1.0 / aBg;
              rgba[dp] = Math.max(0, Math.min(255, Math.round(pl.recFinalPad[sp] * invA)));
              rgba[dp + 1] = Math.max(0, Math.min(255, Math.round(pl.recFinalPad[sp + 1] * invA)));
              rgba[dp + 2] = Math.max(0, Math.min(255, Math.round(pl.recFinalPad[sp + 2] * invA)));
              rgba[dp + 3] = Math.max(0, Math.min(255, Math.round(aBg * 255.0)));
            }
          }
        } else {
          rgba[dp] = Math.max(0, Math.min(255, Math.round(pl.recFinalPad[sp])));
          rgba[dp + 1] = Math.max(0, Math.min(255, Math.round(pl.recFinalPad[sp + 1])));
          rgba[dp + 2] = Math.max(0, Math.min(255, Math.round(pl.recFinalPad[sp + 2])));
        }
      }
    }
    allBboxes.push([Math.round(pl.bx + pl.dxF), Math.round(pl.by + pl.dyF), Math.round(pl.szF), Math.round(pl.szF)]);
  }

  const f = removedPayloads[0];
  return {
    detected: true, removed: true, removed_count: removedPayloads.length,
    bbox: allBboxes[0], all_bboxes: allBboxes,
    gain: Math.round((f.wLuma / WM_WHITE) * 10000) / 10000,
    peak_alpha: Math.round(f.peakAlpha * 10000) / 10000,
    edge_width: Math.round(f.ewF * 1000) / 1000,
    grad_ncc_before: Math.round(f.gradNccBefore * 10000) / 10000,
    grad_ncc_after: Math.round(f.gradNccAfter * 10000) / 10000,
    edge_ratio_after: Math.round(f.edgeRatio * 10000) / 10000,
    layout_tag: f.tag,
    subpixel_dx: Math.round(f.dxF * 1000) / 1000,
    subpixel_dy: Math.round(f.dyF * 1000) / 1000,
    star_size_f: Math.round(f.szF * 100) / 100,
    blur_sigma: Math.round(f.sigF * 1000) / 1000,
    wm_rgb: f.wmRgb.map(v => Math.round(v * 100) / 100),
    neural_prob: f.neuralProb >= 0 ? Math.round(f.neuralProb * 10000) / 10000 : null,
  };
}

export function removeCornerMarkAtPoint(rgba, W, H, clickX, clickY) {
  const cx = Math.max(0, Math.min(W - 1, Math.round(clickX)));
  const cy = Math.max(0, Math.min(H - 1, Math.round(clickY)));
  let hasTransparency = false;
  for (let i = 3; i < rgba.length; i += 4) if (rgba[i] < 250) { hasTransparency = true; break; }

  const scales = [24, 28, 32, 36, 42, 48, 56, 64, 74, 86, 96, 112, 128, 144, 168];
  const minDim = Math.min(W, H);
  let best = { ncc: -1, x: 0, y: 0, sz: 48 };
  for (const sz of scales) {
    if (sz > minDim - 4) continue;
    const x0 = Math.max(0, Math.min(W - sz, Math.round(cx - sz * 0.5)));
    const y0 = Math.max(0, Math.min(H - sz, Math.round(cy - sz * 0.5)));
    for (let dy = -12; dy <= 12; dy += 3) {
      for (let dx = -12; dx <= 12; dx += 3) {
        const nx = x0 + dx, ny = y0 + dy;
        if (nx < 0 || ny < 0 || nx + sz > W || ny + sz > H) continue;
        const sc = scoreRgbIntPatch(rgba, W, H, nx, ny, sz, hasTransparency);
        if (sc.absNcc > best.ncc && sc.maxAbsDelta >= 0.40) best = { ncc: sc.absNcc, x: nx, y: ny, sz };
      }
    }
  }

  if (best.ncc >= 0.24) {
    const ref = refineContinuousParams(rgba, W, H, best.x, best.y, best.sz, true, false, hasTransparency);
    if (ref) {
      const { bx, by, bsz, dxF, dyF, szF, sigF, ewF, recPad, peakAlpha, shapeId = 0 } = ref;
      const pad = 6, outSz = bsz + 2 * pad, nOut = outSz * outSz;
      const uRef = renderUnitSdf(outSz, szF, dxF, dyF, sigF, pad, ewF, shapeId);
      const damp = applyContourRingingDampener(recPad, uRef, outSz, sigF, 0.25, peakAlpha, ewF);
      const recFinal = damp.out;
      const py0 = by - pad, px0 = bx - pad;
      for (let sy = 0; sy < outSz; sy++) {
        const iy = py0 + sy; if (iy < 0 || iy >= H) continue;
        for (let sx = 0; sx < outSz; sx++) {
          const ix = px0 + sx; if (ix < 0 || ix >= W) continue;
          const si = sy * outSz + sx;
          if (uRef[si] <= 0.008) continue;
          const dp = (iy * W + ix) * 4, sp = si * 3;
          rgba[dp] = Math.max(0, Math.min(255, Math.round(recFinal[sp])));
          rgba[dp + 1] = Math.max(0, Math.min(255, Math.round(recFinal[sp + 1])));
          rgba[dp + 2] = Math.max(0, Math.min(255, Math.round(recFinal[sp + 2])));
        }
      }
      return { removed: true, mode: 'reverse_alpha', bbox: [Math.round(bx + dxF), Math.round(by + dyF), Math.round(szF), Math.round(szF)] };
    }
  }

  const estSz = Math.max(32, Math.min(96, Math.round(minDim * 0.045)));
  const pad = 8, outSz = estSz + 2 * pad, nOut = outSz * outSz;
  const bx = Math.max(0, Math.min(W - estSz, Math.round(cx - estSz * 0.5)));
  const by = Math.max(0, Math.min(H - estSz, Math.round(cy - estSz * 0.5)));
  const uRef = renderUnitSdf(outSz, estSz, 0, 0, 1.2, pad, 1.0);
  const rgbPatch = extractPaddedRgb(rgba, W, H, bx - pad, by - pad, outSz, outSz, false);
  const surf = estimateSmoothSurround(rgbPatch, uRef, outSz);
  const py0 = by - pad, px0 = bx - pad;
  for (let sy = 0; sy < outSz; sy++) {
    const iy = py0 + sy; if (iy < 0 || iy >= H) continue;
    for (let sx = 0; sx < outSz; sx++) {
      const ix = px0 + sx; if (ix < 0 || ix >= W) continue;
      const si = sy * outSz + sx;
      const wMix = Math.min(1.0, uRef[si] / 0.18);
      if (wMix <= 0.01) continue;
      const dp = (iy * W + ix) * 4, sp = si * 3;
      rgba[dp] = Math.round(rgba[dp] * (1 - wMix) + surf[sp] * wMix);
      rgba[dp + 1] = Math.round(rgba[dp + 1] * (1 - wMix) + surf[sp + 1] * wMix);
      rgba[dp + 2] = Math.round(rgba[dp + 2] * (1 - wMix) + surf[sp + 2] * wMix);
    }
  }
  return { removed: true, mode: 'harmonic_blend', bbox: [bx, by, estSz, estSz] };
}
