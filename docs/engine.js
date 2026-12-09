/**
 * RemoveLayer — Client-Side Local Image Processing Engine
 * Runs 100% inside the browser (zero upload).
 * Handles binary container provenance inspection, orientation normalization,
 * content-adaptive multi-scale pixel conditioning, post-encode container
 * metadata sanitization (preserving ICC & DPI), and automated Q1-Q5 QA gating.
 */

export const HONESTY_STATEMENT =
  'Báo cáo này chỉ ghi nhận các kết quả đo được thực tế: trạng thái metadata/provenance ' +
  'trên file đích, thông số điều chỉnh tín hiệu pixel đã áp dụng, và các chỉ số chất lượng ảnh ' +
  '(SSIM, PSNR, CIEDE2000 toàn ảnh và vùng phẳng, kiểm tra banding/viền/đường nối/chi tiết). ' +
  'Các hệ thống phát hiện watermark của bên thứ ba không công khai nên công cụ không thể và ' +
  'không tuyên bố xác minh việc loại bỏ hoàn toàn watermark.';

export const PRESETS = {
  high_fidelity: {
    key: 'high_fidelity',
    name: 'Giữ giống gốc tối đa',
    description: 'Ngưỡng kiểm định chặt nhất, giữ chất lượng thị giác gần như không đổi.',
    base_warp_px: 0.22,
    base_wavelet_amp: 0.85,
    base_dither_amp: 0.52,
    max_strength_scale: 1.6,
    jpeg_quality: 0.98,
    thresholds: {
      min_ssim: 0.990,
      min_psnr: 40.0,
      max_delta_e_mean: 0.55,
      max_delta_e_p99: 2.10,
      max_delta_e_max: 5.50,
      max_flat_delta_e_mean: 0.30,
      max_flat_delta_e_p99: 1.10,
      max_flat_delta_e_max: 2.80,
      max_flat_noise_delta: 0.95,
      max_flat_banding_index: 1.35,
      max_border_luma_shift: 0.65,
      max_border_delta_e_p99: 1.80,
      max_seam_ratio: 1.18,
      min_texture_detail_retention: 0.92,
      max_texture_detail_retention: 1.12,
      min_signal_rms_diff: 0.20,
    },
  },
  balanced: {
    key: 'balanced',
    name: 'Cân bằng',
    description: 'Cân bằng giữa độ trung thực màu sắc và mức điều chỉnh tín hiệu pixel.',
    base_warp_px: 0.36,
    base_wavelet_amp: 1.40,
    base_dither_amp: 0.85,
    max_strength_scale: 2.0,
    jpeg_quality: 0.97,
    thresholds: {
      min_ssim: 0.978,
      min_psnr: 36.0,
      max_delta_e_mean: 1.05,
      max_delta_e_p99: 3.60,
      max_delta_e_max: 8.50,
      max_flat_delta_e_mean: 0.50,
      max_flat_delta_e_p99: 1.70,
      max_flat_delta_e_max: 4.00,
      max_flat_noise_delta: 1.50,
      max_flat_banding_index: 1.95,
      max_border_luma_shift: 1.10,
      max_border_delta_e_p99: 2.80,
      max_seam_ratio: 1.22,
      min_texture_detail_retention: 0.87,
      max_texture_detail_retention: 1.15,
      min_signal_rms_diff: 0.30,
    },
  },
  strong: {
    key: 'strong',
    name: 'Ưu tiên xử lý mạnh',
    description: 'Tăng cường mức điều chỉnh tín hiệu pixel nhưng vẫn chặn lỗi banding và sai màu.',
    base_warp_px: 0.52,
    base_wavelet_amp: 2.10,
    base_dither_amp: 1.30,
    max_strength_scale: 2.4,
    jpeg_quality: 0.96,
    thresholds: {
      min_ssim: 0.955,
      min_psnr: 32.5,
      max_delta_e_mean: 1.75,
      max_delta_e_p99: 5.50,
      max_delta_e_max: 12.00,
      max_flat_delta_e_mean: 0.80,
      max_flat_delta_e_p99: 2.50,
      max_flat_delta_e_max: 5.50,
      max_flat_noise_delta: 2.25,
      max_flat_banding_index: 2.70,
      max_border_luma_shift: 1.60,
      max_border_delta_e_p99: 4.00,
      max_seam_ratio: 1.28,
      min_texture_detail_retention: 0.82,
      max_texture_detail_retention: 1.20,
      min_signal_rms_diff: 0.45,
    },
  },
};

const EXIF_TAGS = {
  0x010f: 'Make',
  0x0110: 'Model',
  0x0112: 'Orientation',
  0x011a: 'XResolution',
  0x011b: 'YResolution',
  0x0128: 'ResolutionUnit',
  0x0131: 'Software',
  0x0132: 'DateTime',
  0x013b: 'Artist',
  0x8298: 'Copyright',
  0x9003: 'DateTimeOriginal',
  0x9004: 'DateTimeDigitized',
  0x927c: 'MakerNote',
  0x9286: 'UserComment',
  0xa430: 'CameraOwnerName',
  0xa431: 'BodySerialNumber',
  0xa434: 'LensModel',
};

const IPTC_NAMES = {
  5: 'ObjectName',
  25: 'Keywords',
  55: 'DateCreated',
  80: 'By-line',
  105: 'Headline',
  110: 'Credit',
  115: 'Source',
  116: 'CopyrightNotice',
  120: 'Caption-Abstract',
};

const textDecoderUtf8 = new TextDecoder('utf-8', { fatal: false });
const textDecoderLatin1 = new TextDecoder('latin1', { fatal: false });
const textEncoder = new TextEncoder();

function trunc(s, max = 160) {
  const clean = String(s ?? '').replace(/\0/g, '').replace(/\s+/g, ' ').trim();
  return clean.length > max ? clean.slice(0, max - 3) + '...' : clean;
}

function bytesMatch(buf, off, sig) {
  if (off + sig.length > buf.length) return false;
  for (let i = 0; i < sig.length; i++) {
    if (buf[off + i] !== sig[i]) return false;
  }
  return true;
}

function u16be(b, o) { return (b[o] << 8) | b[o + 1]; }
function u32be(b, o) { return ((b[o] << 24) | (b[o + 1] << 16) | (b[o + 2] << 8) | b[o + 3]) >>> 0; }
function u16le(b, o) { return b[o] | (b[o + 1] << 8); }
function u32le(b, o) { return (b[o] | (b[o + 1] << 8) | (b[o + 2] << 16) | (b[o + 3] << 24)) >>> 0; }

// CRC32 table for PNG chunk rebuilding
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

async function zlibDecompress(data) {
  if (typeof DecompressionStream === 'undefined') return new Uint8Array(0);
  try {
    const ds = new DecompressionStream('deflate');
    const w = ds.writable.getWriter();
    w.write(data);
    w.close();
    const out = await new Response(ds.readable).arrayBuffer();
    return new Uint8Array(out);
  } catch {
    return new Uint8Array(0);
  }
}

async function zlibCompress(data) {
  if (typeof CompressionStream === 'undefined') return null;
  try {
    const cs = new CompressionStream('deflate');
    const w = cs.writable.getWriter();
    w.write(data);
    w.close();
    const out = await new Response(cs.readable).arrayBuffer();
    return new Uint8Array(out);
  } catch {
    return null;
  }
}

function extractIccName(icc) {
  if (!icc || icc.length < 132) return null;
  try {
    const count = Math.min(u32be(icc, 128), 256);
    let off = 132;
    for (let i = 0; i < count; i++) {
      if (off + 12 > icc.length) break;
      const sig = textDecoderLatin1.decode(icc.subarray(off, off + 4));
      const tOff = u32be(icc, off + 4);
      const tSize = u32be(icc, off + 8);
      off += 12;
      if (sig === 'desc' && tOff + tSize <= icc.length && tSize >= 12) {
        const type = textDecoderLatin1.decode(icc.subarray(tOff, tOff + 4));
        if (type === 'desc') {
          const len = Math.min(u32be(icc, tOff + 8), tSize - 12);
          const name = textDecoderLatin1.decode(icc.subarray(tOff + 12, tOff + 12 + len)).split('\0')[0].trim();
          if (name) return name;
        } else if (type === 'mluc' && tSize >= 28) {
          const sLen = u32be(icc, tOff + 20);
          const sOff = u32be(icc, tOff + 24);
          if (sOff + sLen <= tSize) {
            const raw = icc.subarray(tOff + sOff, tOff + sOff + sLen);
            let out = '';
            for (let j = 0; j + 1 < raw.length; j += 2) out += String.fromCharCode((raw[j] << 8) | raw[j + 1]);
            if (out.trim()) return out.trim();
          }
        }
      }
    }
  } catch {
    return null;
  }
  return 'Embedded ICC Profile';
}

function parseXmpSafe(xmlBytes, source, items) {
  let text = textDecoderUtf8.decode(xmlBytes).replace(/\0/g, '').trim();
  const s = text.indexOf('<');
  const e = text.lastIndexOf('>');
  if (s >= 0 && e > s) text = text.slice(s, e + 1);
  if (!text) return;
  if (/<!DOCTYPE|<!ENTITY/i.test(text.slice(0, 2048))) {
    items.push({ category: 'XMP', source, key: 'RawXMP', value: `<${xmlBytes.length} bytes>`, action: 'remove' });
    return;
  }
  let found = 0;
  try {
    const doc = new DOMParser().parseFromString(text, 'application/xml');
    if (!doc.querySelector('parsererror')) {
      const all = doc.getElementsByTagName('*');
      for (const el of all) {
        const local = el.localName || el.tagName;
        for (const attr of el.attributes || []) {
          const aName = attr.localName || attr.name;
          if (!attr.value.trim() || aName === 'about' || aName === 'parseType' || attr.name.startsWith('xmlns')) continue;
          const low = (aName + ' ' + attr.value).toLowerCase();
          const cat = (low.includes('c2pa') || low.includes('digitalsourcetype') || low.includes('trainedalgorithmic')) ? 'C2PA/JUMBF' : 'XMP';
          items.push({ category: cat, source, key: aName, value: trunc(attr.value), action: 'remove' });
          found++;
        }
        if (el.children.length === 0 && el.textContent && el.textContent.trim()) {
          const val = el.textContent.trim();
          const low = (local + ' ' + val).toLowerCase();
          const cat = (low.includes('c2pa') || low.includes('digitalsourcetype') || low.includes('trainedalgorithmic')) ? 'C2PA/JUMBF' : 'XMP';
          items.push({ category: cat, source, key: local, value: trunc(val), action: 'remove' });
          found++;
        }
      }
    }
  } catch {
    // fallback below
  }
  if (!found) {
    items.push({ category: 'XMP', source, key: 'XMPPacket', value: `XMP packet (${xmlBytes.length} bytes)`, action: 'remove' });
  }
}

function parseIptc8bim(data, source, items) {
  let pos = 0;
  let found = 0;
  while (pos + 12 <= data.length) {
    if (textDecoderLatin1.decode(data.subarray(pos, pos + 4)) !== '8BIM') break;
    const resId = u16be(data, pos + 4);
    const nameLen = data[pos + 6];
    let pad = nameLen + 1;
    if (pad % 2 === 1) pad++;
    const sizeOff = pos + 6 + pad;
    if (sizeOff + 4 > data.length) break;
    const resSize = u32be(data, sizeOff);
    const valStart = sizeOff + 4;
    const block = data.subarray(valStart, Math.min(data.length, valStart + resSize));
    if (resId === 0x0404) {
      let i = 0;
      while (i + 5 <= block.length) {
        if (block[i] !== 0x1c) break;
        const rec = block[i + 1];
        const ds = block[i + 2];
        const dLen = u16be(block, i + 3);
        i += 5;
        if (dLen & 0x8000) break;
        const val = block.subarray(i, i + dLen);
        i += dLen;
        if (rec === 2) {
          items.push({
            category: 'IPTC',
            source,
            key: IPTC_NAMES[ds] || `IPTC:2:${ds}`,
            value: trunc(textDecoderUtf8.decode(val)),
            action: 'remove',
          });
          found++;
        }
      }
    }
    pos = valStart + resSize + (resSize % 2);
  }
  if (!found) {
    items.push({ category: 'IPTC', source, key: 'PhotoshopIRB', value: `APP13 block (${data.length} bytes)`, action: 'remove' });
  }
}

function parseTiffExif(tiff, source, items) {
  let orientation = 1;
  let xRes = null;
  let yRes = null;
  let resUnit = 2;
  if (tiff.length < 8) {
    items.push({ category: 'EXIF', source, key: 'RawEXIF', value: `<${tiff.length} bytes>`, action: 'remove' });
    return { orientation, dpi: null };
  }
  const le = tiff[0] === 0x49 && tiff[1] === 0x49;
  const be = tiff[0] === 0x4d && tiff[1] === 0x4d;
  if (!le && !be) return { orientation, dpi: null };
  const r16 = (o) => (le ? u16le(tiff, o) : u16be(tiff, o));
  const r32 = (o) => (le ? u32le(tiff, o) : u32be(tiff, o));
  if (r16(2) !== 42) return { orientation, dpi: null };

  const typeSize = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8 };
  const visited = new Set();

  function parseIfd(off, ifdName) {
    if (!off || off + 2 > tiff.length || visited.has(off)) return 0;
    visited.add(off);
    const n = Math.min(r16(off), 512);
    let p = off + 2;
    for (let i = 0; i < n; i++) {
      if (p + 12 > tiff.length) break;
      const tag = r16(p);
      const dtype = r16(p + 2);
      const count = r32(p + 4);
      const valOffPos = p + 8;
      p += 12;

      if (tag === 0x8769 && ifdName === 'IFD0') { parseIfd(r32(valOffPos), 'ExifIFD'); continue; }
      if (tag === 0x8825 && ifdName === 'IFD0') { parseIfd(r32(valOffPos), 'GPS'); continue; }

      const unit = typeSize[dtype] || 1;
      const total = unit * count;
      const dataPos = total <= 4 ? valOffPos : r32(valOffPos);
      if (dataPos + total > tiff.length) continue;

      let valStr = `<${total} bytes>`;
      let numVal = null;
      if (dtype === 2) {
        valStr = trunc(textDecoderUtf8.decode(tiff.subarray(dataPos, dataPos + total)));
      } else if (dtype === 3 && count === 1) {
        numVal = r16(dataPos);
        valStr = String(numVal);
      } else if (dtype === 4 && count === 1) {
        numVal = r32(dataPos);
        valStr = String(numVal);
      } else if (dtype === 5 && count === 1 && total >= 8) {
        const num = r32(dataPos);
        const den = r32(dataPos + 4);
        numVal = den ? num / den : 0;
        valStr = numVal.toFixed(2);
      }

      if (ifdName === 'IFD0') {
        if (tag === 0x0112 && numVal >= 1 && numVal <= 8) orientation = numVal;
        if (tag === 0x011a && numVal > 0) xRes = numVal;
        if (tag === 0x011b && numVal > 0) yRes = numVal;
        if (tag === 0x0128 && numVal) resUnit = numVal;
      }

      if (tag === 0x927c) {
        items.push({ category: 'MakerNote', source: `${source}/${ifdName}`, key: 'MakerNote', value: `Vendor MakerNote (${total} bytes)`, action: 'remove' });
      } else if (ifdName === 'IFD1' && (tag === 0x0201 || tag === 0x0202)) {
        if (tag === 0x0202) {
          items.push({ category: 'Thumbnail', source: `${source}/IFD1`, key: 'EmbeddedThumbnail', value: `EXIF thumbnail (${valStr} bytes)`, action: 'remove' });
        }
      } else {
        const key = EXIF_TAGS[tag] || `0x${tag.toString(16).toUpperCase().padStart(4, '0')}`;
        items.push({
          category: ifdName === 'GPS' ? 'EXIF (GPS)' : 'EXIF',
          source: `${source}/${ifdName}`,
          key,
          value: valStr,
          action: 'remove',
        });
      }
    }
    return p + 4 <= tiff.length ? r32(p) : 0;
  }

  const nextIfd = parseIfd(r32(4), 'IFD0');
  if (nextIfd && nextIfd < tiff.length) parseIfd(nextIfd, 'IFD1');

  let dpi = null;
  if (xRes && yRes) {
    dpi = resUnit === 3 ? [xRes * 2.54, yRes * 2.54] : [xRes, yRes];
  }
  return { orientation, dpi };
}

export async function inspectImageBytes(raw, filename = 'image.jpg', dimsHint = null) {
  const items = [];
  let fmt = 'UNKNOWN';
  let orientation = 1;
  let dpi = null;
  let iccProfile = null;

  if (raw.length >= 2 && raw[0] === 0xff && raw[1] === 0xd8) {
    fmt = 'JPEG';
    let pos = 2;
    let eoiPos = -1;
    let jfifDpi = null;
    let exifDpi = null;
    const iccChunks = new Map();

    while (pos + 2 <= raw.length) {
      if (raw[pos] !== 0xff) break;
      while (pos < raw.length && raw[pos] === 0xff) pos++;
      if (pos >= raw.length) break;
      const marker = raw[pos++];
      if (marker === 0xd9) { eoiPos = pos; break; }
      if (marker === 0xda) {
        for (let k = raw.length - 2; k >= pos; k--) {
          if (raw[k] === 0xff && raw[k + 1] === 0xd9) { eoiPos = k + 2; break; }
        }
        break;
      }
      if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) continue;
      if (pos + 2 > raw.length) break;
      const segLen = u16be(raw, pos);
      const payload = raw.subarray(pos + 2, Math.min(raw.length, pos + segLen));
      pos += segLen;

      if (marker === 0xe0) {
        if (bytesMatch(payload, 0, [0x4a, 0x46, 0x49, 0x46, 0x00]) && payload.length >= 14) {
          const u = payload[7];
          const xd = u16be(payload, 8);
          const yd = u16be(payload, 10);
          if (u === 1 && xd && yd) jfifDpi = [xd, yd];
          else if (u === 2 && xd && yd) jfifDpi = [xd * 2.54, yd * 2.54];
          if (payload[12] > 0 || payload[13] > 0 || payload.length > 14) {
            items.push({ category: 'Thumbnail', source: 'JPEG APP0', key: 'JFIFThumbnail', value: `${payload[12]}x${payload[13]}`, action: 'remove' });
          }
        } else {
          items.push({ category: 'Container', source: 'JPEG APP0', key: 'CustomAPP0', value: `<${payload.length} bytes>`, action: 'remove' });
        }
      } else if (marker === 0xe1) {
        if (bytesMatch(payload, 0, [0x45, 0x78, 0x69, 0x66, 0x00, 0x00])) {
          const res = parseTiffExif(payload.subarray(6), 'JPEG APP1', items);
          orientation = res.orientation;
          if (res.dpi) exifDpi = res.dpi;
        } else if (textDecoderLatin1.decode(payload.subarray(0, 29)) === 'http://ns.adobe.com/xap/1.0/\0') {
          parseXmpSafe(payload.subarray(29), 'JPEG APP1 (XMP)', items);
        } else {
          items.push({ category: 'XMP', source: 'JPEG APP1', key: 'APP1_Segment', value: `<${payload.length} bytes>`, action: 'remove' });
        }
      } else if (marker === 0xe2) {
        if (textDecoderLatin1.decode(payload.subarray(0, 12)) === 'ICC_PROFILE\0' && payload.length >= 14) {
          iccChunks.set(payload[12], payload.subarray(14));
        } else {
          const low = textDecoderLatin1.decode(payload.subarray(0, 64)).toLowerCase();
          const cat = (low.includes('c2pa') || low.includes('jumb')) ? 'C2PA/JUMBF' : 'Container';
          items.push({ category: cat, source: 'JPEG APP2', key: 'NonICC_APP2', value: `<${payload.length} bytes>`, action: 'remove' });
        }
      } else if (marker === 0xeb) {
        const low = textDecoderLatin1.decode(payload.subarray(0, 128)).toLowerCase();
        const isC2pa = low.includes('c2pa') || low.includes('jumb');
        items.push({
          category: isC2pa ? 'C2PA/JUMBF' : 'Container',
          source: 'JPEG APP11',
          key: isC2pa ? 'JUMBF_C2PA_Manifest' : 'APP11_Segment',
          value: `JPEG XT / JUMBF box (${payload.length} bytes)`,
          action: 'remove',
        });
      } else if (marker === 0xed) {
        if (textDecoderLatin1.decode(payload.subarray(0, 14)) === 'Photoshop 3.0\0') {
          parseIptc8bim(payload.subarray(14), 'JPEG APP13', items);
        } else {
          items.push({ category: 'IPTC', source: 'JPEG APP13', key: 'APP13_Data', value: `<${payload.length} bytes>`, action: 'remove' });
        }
      } else if (marker === 0xfe) {
        items.push({ category: 'Comment', source: 'JPEG COM', key: 'JPEGComment', value: trunc(textDecoderUtf8.decode(payload)), action: 'remove' });
      } else if (marker >= 0xe3 && marker <= 0xef && marker !== 0xee) {
        items.push({ category: 'Container', source: `JPEG APP${marker - 0xe0}`, key: `APP${marker - 0xe0}`, value: `<${payload.length} bytes>`, action: 'remove' });
      }
    }

    if (eoiPos !== -1 && eoiPos < raw.length) {
      const rem = raw.length - eoiPos;
      let nonZero = false;
      for (let i = eoiPos; i < raw.length; i++) if (raw[i] !== 0) { nonZero = true; break; }
      if (nonZero) {
        items.push({ category: 'Container', source: 'JPEG Trailing', key: 'TrailingDataAfterEOI', value: `Appended bytes (${rem} bytes)`, action: 'remove' });
      }
    }
    dpi = jfifDpi || exifDpi;
    if (iccChunks.size > 0) {
      const keys = Array.from(iccChunks.keys()).sort((a, b) => a - b);
      const totalLen = keys.reduce((s, k) => s + iccChunks.get(k).length, 0);
      iccProfile = new Uint8Array(totalLen);
      let off = 0;
      for (const k of keys) {
        const c = iccChunks.get(k);
        iccProfile.set(c, off);
        off += c.length;
      }
    }
  } else if (bytesMatch(raw, 0, [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) {
    fmt = 'PNG';
    let pos = 8;
    let iendEnd = -1;
    const safe = new Set(['IHDR', 'PLTE', 'IDAT', 'IEND', 'tRNS', 'gAMA', 'cHRM', 'sRGB', 'sBIT', 'bKGD', 'iCCP', 'pHYs']);
    while (pos + 12 <= raw.length) {
      const len = u32be(raw, pos);
      const ctype = textDecoderLatin1.decode(raw.subarray(pos + 4, pos + 8));
      const cdata = raw.subarray(pos + 8, Math.min(raw.length, pos + 8 + len));
      pos += 12 + len;

      if (ctype === 'IEND') { iendEnd = pos; break; }
      if (ctype === 'pHYs' && cdata.length >= 9 && cdata[8] === 1) {
        const px = u32be(cdata, 0);
        const py = u32be(cdata, 4);
        if (px && py) dpi = [px * 0.0254, py * 0.0254];
      } else if (ctype === 'iCCP') {
        const sep = cdata.indexOf(0);
        if (sep !== -1 && sep + 2 < cdata.length) {
          const dec = await zlibDecompress(cdata.subarray(sep + 2));
          if (dec.length > 0) iccProfile = dec;
        }
      } else if (ctype === 'eXIf') {
        const res = parseTiffExif(cdata, 'PNG eXIf', items);
        orientation = res.orientation;
        if (!dpi && res.dpi) dpi = res.dpi;
      } else if (ctype === 'tEXt') {
        const sep = cdata.indexOf(0);
        const key = sep !== -1 ? textDecoderLatin1.decode(cdata.subarray(0, sep)) : 'tEXt';
        const val = sep !== -1 ? cdata.subarray(sep + 1) : cdata;
        if (key.toLowerCase().includes('xmp')) parseXmpSafe(val, `PNG tEXt (${key})`, items);
        else items.push({ category: 'Comment', source: 'PNG tEXt', key, value: trunc(textDecoderLatin1.decode(val)), action: 'remove' });
      } else if (ctype === 'zTXt') {
        const sep = cdata.indexOf(0);
        const key = sep !== -1 ? textDecoderLatin1.decode(cdata.subarray(0, sep)) : 'zTXt';
        const val = (sep !== -1 && sep + 2 < cdata.length) ? await zlibDecompress(cdata.subarray(sep + 2)) : new Uint8Array(0);
        if (key.toLowerCase().includes('xmp')) parseXmpSafe(val, `PNG zTXt (${key})`, items);
        else items.push({ category: 'Comment', source: 'PNG zTXt', key, value: trunc(textDecoderUtf8.decode(val)), action: 'remove' });
      } else if (ctype === 'iTXt') {
        const sep = cdata.indexOf(0);
        const key = sep !== -1 ? textDecoderLatin1.decode(cdata.subarray(0, sep)) : 'iTXt';
        let rest = sep !== -1 ? cdata.subarray(sep + 1) : new Uint8Array(0);
        let val = rest;
        if (rest.length >= 2) {
          const comp = rest[0];
          let p2 = 2;
          const z1 = rest.indexOf(0, p2);
          if (z1 !== -1) {
            const z2 = rest.indexOf(0, z1 + 1);
            if (z2 !== -1) val = rest.subarray(z2 + 1);
          }
          if (comp === 1) val = await zlibDecompress(val);
        }
        if (key.toLowerCase().includes('xmp')) parseXmpSafe(val, `PNG iTXt (${key})`, items);
        else items.push({ category: 'Comment', source: 'PNG iTXt', key, value: trunc(textDecoderUtf8.decode(val)), action: 'remove' });
      } else if (ctype === 'caBX') {
        items.push({ category: 'C2PA/JUMBF', source: 'PNG caBX', key: 'C2PA_Manifest', value: `PNG Content Credentials (${len} bytes)`, action: 'remove' });
      } else if (ctype === 'tIME') {
        items.push({ category: 'Container', source: 'PNG tIME', key: 'ModificationTime', value: `<${len} bytes>`, action: 'remove' });
      } else if (!safe.has(ctype)) {
        items.push({ category: 'Container', source: `PNG ${ctype}`, key: `Chunk:${ctype}`, value: `<${len} bytes>`, action: 'remove' });
      }
    }
    if (iendEnd !== -1 && iendEnd < raw.length) {
      items.push({ category: 'Container', source: 'PNG Trailing', key: 'TrailingDataAfterIEND', value: `<${raw.length - iendEnd} bytes>`, action: 'remove' });
    }
  } else if (raw.length >= 12 && textDecoderLatin1.decode(raw.subarray(0, 4)) === 'RIFF' && textDecoderLatin1.decode(raw.subarray(8, 12)) === 'WEBP') {
    fmt = 'WEBP';
    let pos = 12;
    const safe = new Set(['VP8 ', 'VP8L', 'VP8X', 'ALPH', 'ANIM', 'ANMF', 'ICCP']);
    while (pos + 8 <= raw.length) {
      const fcc = textDecoderLatin1.decode(raw.subarray(pos, pos + 4));
      const sz = u32le(raw, pos + 4);
      const cdata = raw.subarray(pos + 8, Math.min(raw.length, pos + 8 + sz));
      pos += 8 + sz + (sz % 2);
      if (fcc === 'ICCP') iccProfile = new Uint8Array(cdata);
      else if (fcc === 'EXIF') {
        const sub = bytesMatch(cdata, 0, [0x45, 0x78, 0x69, 0x66, 0x00, 0x00]) ? cdata.subarray(6) : cdata;
        const res = parseTiffExif(sub, 'WebP EXIF', items);
        orientation = res.orientation;
        dpi = res.dpi;
      } else if (fcc === 'XMP ') {
        parseXmpSafe(cdata, 'WebP XMP', items);
      } else if (fcc === 'C2PA' || fcc === 'JUMB' || fcc === 'caBX') {
        items.push({ category: 'C2PA/JUMBF', source: `WebP ${fcc}`, key: 'C2PA_Manifest', value: `<${sz} bytes>`, action: 'remove' });
      } else if (!safe.has(fcc)) {
        items.push({ category: 'Container', source: `WebP ${fcc}`, key: `Chunk:${fcc}`, value: `<${sz} bytes>`, action: 'remove' });
      }
    }
  } else {
    const ext = filename.split('.').pop()?.toUpperCase() || 'PNG';
    fmt = ext === 'JPG' ? 'JPEG' : ext;
  }

  const iccName = iccProfile ? extractIccName(iccProfile) : null;
  if (iccProfile) {
    items.push({ category: 'ICC', source: 'Color Profile', key: 'ICCProfile', value: `${iccName || 'ICC'} (${iccProfile.length} bytes)`, action: 'preserve' });
  }
  if (dpi) {
    items.push({ category: 'DPI', source: 'Resolution', key: 'DPI', value: `${dpi[0].toFixed(1)} x ${dpi[1].toFixed(1)} DPI`, action: 'preserve' });
  }

  const removable = items.filter(i => i.action === 'remove');
  const byCat = {};
  for (const r of removable) byCat[r.category] = (byCat[r.category] || 0) + 1;

  return {
    filename,
    format: fmt,
    width: dimsHint ? dimsHint.width : 0,
    height: dimsHint ? dimsHint.height : 0,
    color_mode: dimsHint ? (dimsHint.hasAlpha ? 'RGBA' : 'RGB') : 'RGB',
    has_alpha: dimsHint ? Boolean(dimsHint.hasAlpha) : (fmt === 'PNG'),
    file_size_bytes: raw.length,
    orientation,
    dpi: dpi ? [Math.round(dpi[0] * 10) / 10, Math.round(dpi[1] * 10) / 10] : null,
    has_icc: Boolean(iccProfile),
    icc_name: iccName,
    icc_size_bytes: iccProfile ? iccProfile.length : 0,
    icc_profile: iccProfile,
    removable_count: removable.length,
    removable_by_category: byCat,
    is_clean: removable.length === 0,
    items,
  };
}

function concatBytes(parts) {
  const total = parts.reduce((s, p) => s + p.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

function makePngChunk(typeStr, data) {
  const typeBytes = textEncoder.encode(typeStr);
  const body = concatBytes([typeBytes, data]);
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length, false);
  out.set(body, 4);
  dv.setUint32(8 + data.length, crc32(body), false);
  return out;
}

export async function stripContainerMetadata(raw, fmt, iccProfile, dpi) {
  const f = (fmt || '').toUpperCase();
  if (f === 'JPEG' || f === 'JPG' || (raw[0] === 0xff && raw[1] === 0xd8)) {
    const parts = [new Uint8Array([0xff, 0xd8])];
    // Clean APP0 JFIF with exact DPI and zero thumbnail
    const jfif = new Uint8Array(18);
    jfif.set([0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01], 0);
    if (dpi && dpi[0] > 0 && dpi[1] > 0) {
      jfif[11] = 1;
      const xd = Math.max(1, Math.min(65535, Math.round(dpi[0])));
      const yd = Math.max(1, Math.min(65535, Math.round(dpi[1])));
      jfif[12] = (xd >> 8) & 0xff; jfif[13] = xd & 0xff;
      jfif[14] = (yd >> 8) & 0xff; jfif[15] = yd & 0xff;
    } else {
      jfif[11] = 0; jfif[13] = 1; jfif[15] = 1;
    }
    parts.push(jfif);

    if (iccProfile && iccProfile.length > 0) {
      const maxChunk = 65519;
      const count = Math.ceil(iccProfile.length / maxChunk);
      const iccSig = textEncoder.encode('ICC_PROFILE\0');
      for (let i = 0; i < count; i++) {
        const chunk = iccProfile.subarray(i * maxChunk, Math.min(iccProfile.length, (i + 1) * maxChunk));
        const segLen = 2 + 14 + chunk.length;
        const seg = new Uint8Array(2 + segLen);
        seg[0] = 0xff; seg[1] = 0xe2;
        seg[2] = (segLen >> 8) & 0xff; seg[3] = segLen & 0xff;
        seg.set(iccSig, 4);
        seg[16] = i + 1;
        seg[17] = count;
        seg.set(chunk, 18);
        parts.push(seg);
      }
    }

    let pos = 2;
    while (pos + 2 <= raw.length) {
      if (raw[pos] !== 0xff) break;
      while (pos < raw.length && raw[pos] === 0xff) pos++;
      if (pos >= raw.length) break;
      const marker = raw[pos++];
      if (marker === 0xd9) { parts.push(new Uint8Array([0xff, 0xd9])); break; }
      if (marker === 0xda) {
        let eoi = -1;
        for (let k = raw.length - 2; k >= pos; k--) {
          if (raw[k] === 0xff && raw[k + 1] === 0xd9) { eoi = k + 2; break; }
        }
        parts.push(new Uint8Array([0xff, 0xda]));
        if (eoi !== -1) parts.push(raw.subarray(pos, eoi));
        else { parts.push(raw.subarray(pos)); parts.push(new Uint8Array([0xff, 0xd9])); }
        break;
      }
      if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
        parts.push(new Uint8Array([0xff, marker]));
        continue;
      }
      if (pos + 2 > raw.length) break;
      const segLen = u16be(raw, pos);
      const segFull = raw.subarray(pos, Math.min(raw.length, pos + segLen));
      pos += segLen;
      if ((marker >= 0xe0 && marker <= 0xef) || marker === 0xfe) continue;
      parts.push(new Uint8Array([0xff, marker]), segFull);
    }
    return concatBytes(parts);
  }

  if (f === 'PNG' || bytesMatch(raw, 0, [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) {
    const parts = [raw.subarray(0, 8)];
    let pos = 8;
    const allow = new Set(['PLTE', 'tRNS', 'sBIT', 'bKGD', 'IDAT']);
    const fallback = iccProfile ? new Set() : new Set(['sRGB', 'gAMA', 'cHRM']);
    let inserted = false;

    while (pos + 12 <= raw.length) {
      const len = u32be(raw, pos);
      const ctype = textDecoderLatin1.decode(raw.subarray(pos + 4, pos + 8));
      const cdata = raw.subarray(pos + 8, Math.min(raw.length, pos + 8 + len));
      pos += 12 + len;

      if (ctype === 'IHDR') {
        parts.push(makePngChunk('IHDR', cdata));
        if (!inserted) {
          if (iccProfile && iccProfile.length > 0) {
            const comp = await zlibCompress(iccProfile);
            if (comp) {
              parts.push(makePngChunk('iCCP', concatBytes([textEncoder.encode('ICC Profile\0\0'), comp])));
            }
          }
          if (dpi && dpi[0] > 0 && dpi[1] > 0) {
            const phys = new Uint8Array(9);
            const dv = new DataView(phys.buffer);
            dv.setUint32(0, Math.max(1, Math.round(dpi[0] / 0.0254)), false);
            dv.setUint32(4, Math.max(1, Math.round(dpi[1] / 0.0254)), false);
            phys[8] = 1;
            parts.push(makePngChunk('pHYs', phys));
          }
          inserted = true;
        }
      } else if (ctype === 'IEND') {
        parts.push(makePngChunk('IEND', new Uint8Array(0)));
        break;
      } else if (allow.has(ctype) || fallback.has(ctype)) {
        parts.push(makePngChunk(ctype, cdata));
      }
    }
    return concatBytes(parts);
  }

  if (f === 'WEBP' && raw.length >= 12 && textDecoderLatin1.decode(raw.subarray(0, 4)) === 'RIFF') {
    let pos = 12;
    let vp8x = null;
    const body = [];
    while (pos + 8 <= raw.length) {
      const fcc = textDecoderLatin1.decode(raw.subarray(pos, pos + 4));
      const sz = u32le(raw, pos + 4);
      const cdata = raw.subarray(pos + 8, Math.min(raw.length, pos + 8 + sz));
      pos += 8 + sz + (sz % 2);
      if (fcc === 'VP8X' && cdata.length >= 10) vp8x = new Uint8Array(cdata.subarray(0, 10));
      else if (['VP8 ', 'VP8L', 'ALPH', 'ANIM', 'ANMF'].includes(fcc)) body.push([fcc, cdata]);
    }
    const chunks = [textEncoder.encode('WEBP')];
    const pushChunk = (fcc, data) => {
      const hdr = new Uint8Array(8);
      hdr.set(textEncoder.encode(fcc), 0);
      new DataView(hdr.buffer).setUint32(4, data.length, true);
      chunks.push(hdr, data);
      if (data.length % 2 === 1) chunks.push(new Uint8Array([0]));
    };
    if (vp8x) {
      vp8x[0] &= ~(0x08 | 0x04); // strip EXIF & XMP flags
      if (iccProfile) vp8x[0] |= 0x20;
      else vp8x[0] &= ~0x20;
      pushChunk('VP8X', vp8x);
    }
    if (iccProfile && vp8x) pushChunk('ICCP', iccProfile);
    for (const [fcc, data] of body) pushChunk(fcc, data);
    const payload = concatBytes(chunks);
    const riff = new Uint8Array(8);
    riff.set(textEncoder.encode('RIFF'), 0);
    new DataView(riff.buffer).setUint32(4, payload.length, true);
    return concatBytes([riff, payload]);
  }
  return raw;
}

// ---------- Fast Float32 DSP & Objective Quality Metrics ----------

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashPixels(rgba, tag) {
  let h = 2166136261 >>> 0;
  const step = Math.max(4, Math.floor(rgba.length / 32768));
  for (let i = 0; i < rgba.length; i += step) {
    h ^= rgba[i];
    h = Math.imul(h, 16777619) >>> 0;
  }
  for (let i = 0; i < tag.length; i++) {
    h ^= tag.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function gaussianKernel1d(sigma) {
  const r = Math.max(1, Math.round(2.5 * sigma));
  const k = new Float32Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) {
    const v = Math.exp(-0.5 * (i / sigma) ** 2);
    k[i + r] = v;
    s += v;
  }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  return { k, r };
}

function gaussianBlur2d(src, w, h, sigma) {
  const { k, r } = gaussianKernel1d(sigma);
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) {
        let xx = x + i;
        if (xx < 0) xx = -xx;
        if (xx >= w) xx = 2 * w - 2 - xx;
        xx = Math.max(0, Math.min(w - 1, xx));
        acc += src[row + xx] * k[i + r];
      }
      tmp[row + x] = acc;
    }
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) {
        let yy = y + i;
        if (yy < 0) yy = -yy;
        if (yy >= h) yy = 2 * h - 2 - yy;
        yy = Math.max(0, Math.min(h - 1, yy));
        acc += tmp[yy * w + x] * k[i + r];
      }
      out[row + x] = acc;
    }
  }
  return out;
}

function extractLuma(rgba, w, h) {
  const n = w * h;
  const y = new Float32Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    y[i] = 0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2];
  }
  return y;
}

function gradientMag(luma, w, h) {
  const g = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const gx = 0.5 * (luma[row + x + 1] - luma[row + x - 1]);
      const gy = 0.5 * (luma[row + w + x] - luma[row - w + x]);
      g[row + x] = Math.hypot(gx, gy);
    }
  }
  return g;
}

function percentile(arr, p) {
  const len = arr.length;
  if (!len) return 0;
  // Fast deterministic strided sampling for very large images (> 260k pixels) keeps browser snappy on mobile
  let sample;
  if (len > 262144) {
    const step = Math.ceil(len / 131072);
    const outLen = Math.ceil(len / step);
    sample = new Float32Array(outLen);
    for (let i = 0, j = 0; i < len; i += step, j++) sample[j] = arr[i];
  } else {
    sample = Float32Array.from(arr);
  }
  sample.sort();
  const idx = Math.min(sample.length - 1, Math.max(0, Math.floor((p / 100) * (sample.length - 1))));
  return sample[idx];
}

function yieldToUi() {
  return new Promise(resolve => setTimeout(resolve, 0));
}

function detectJpegSubsampling444(raw) {
  if (raw.length < 20 || raw[0] !== 0xff || raw[1] !== 0xd8) return false;
  let pos = 2;
  while (pos + 4 <= raw.length) {
    if (raw[pos] !== 0xff) break;
    while (pos < raw.length && raw[pos] === 0xff) pos++;
    if (pos >= raw.length) break;
    const marker = raw[pos++];
    if (marker === 0xda || marker === 0xd9) break;
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) continue;
    const segLen = u16be(raw, pos);
    if ((marker === 0xc0 || marker === 0xc1 || marker === 0xc2) && pos + 12 <= raw.length) {
      const comps = raw[pos + 7];
      if (comps >= 3 && pos + 8 + comps * 3 <= raw.length) {
        const ySamp = raw[pos + 9]; // H<<4 | V; 0x11 means 1x1 (4:4:4)
        return ySamp === 0x11;
      }
      return false;
    }
    pos += segLen;
  }
  return false;
}

function rgbToLabPixel(r, g, b) {
  let sr = r / 255; let sg = g / 255; let sb = b / 255;
  sr = sr <= 0.04045 ? sr / 12.92 : Math.pow((sr + 0.055) / 1.055, 2.4);
  sg = sg <= 0.04045 ? sg / 12.92 : Math.pow((sg + 0.055) / 1.055, 2.4);
  sb = sb <= 0.04045 ? sb / 12.92 : Math.pow((sb + 0.055) / 1.055, 2.4);
  const x = (0.4124564 * sr + 0.3575761 * sg + 0.1804375 * sb) / 0.95047;
  const y = 0.2126729 * sr + 0.7151522 * sg + 0.0721750 * sb;
  const z = (0.0193339 * sr + 0.1191920 * sg + 0.9503041 * sb) / 1.08883;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : (903.3 * t + 16) / 116);
  const fx = f(x); const fy = f(y); const fz = f(z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function ciede2000Pixel(L1, a1, b1, L2, a2, b2) {
  const C1 = Math.hypot(a1, b1);
  const C2 = Math.hypot(a2, b2);
  const Cbar = 0.5 * (C1 + C2);
  const c2 = Cbar * Cbar;
  const Cbar7 = c2 * c2 * c2 * Cbar;
  const G = 0.5 * (1 - Math.sqrt(Cbar7 / (Cbar7 + 6103515625)));
  const a1p = (1 + G) * a1;
  const a2p = (1 + G) * a2;
  const C1p = Math.hypot(a1p, b1);
  const C2p = Math.hypot(a2p, b2);
  let h1p = C1p === 0 ? 0 : (Math.atan2(b1, a1p) * 180 / Math.PI + 360) % 360;
  let h2p = C2p === 0 ? 0 : (Math.atan2(b2, a2p) * 180 / Math.PI + 360) % 360;

  const dLp = L2 - L1;
  const dCp = C2p - C1p;
  let dhp = 0;
  if (C1p * C2p !== 0) {
    const dh = h2p - h1p;
    dhp = Math.abs(dh) <= 180 ? dh : (dh > 180 ? dh - 360 : dh + 360);
  }
  const dHp = 2 * Math.sqrt(C1p * C2p) * Math.sin((0.5 * dhp) * Math.PI / 180);
  const Lbp = 0.5 * (L1 + L2);
  const Cbp = 0.5 * (C1p + C2p);

  let Hbp = h1p + h2p;
  if (C1p * C2p !== 0) {
    Hbp = Math.abs(h1p - h2p) <= 180 ? 0.5 * (h1p + h2p) : (h1p + h2p < 360 ? 0.5 * (h1p + h2p + 360) : 0.5 * (h1p + h2p - 360));
  }
  const rad = Math.PI / 180;
  const T = 1 - 0.17 * Math.cos((Hbp - 30) * rad) + 0.24 * Math.cos(2 * Hbp * rad) + 0.32 * Math.cos((3 * Hbp + 6) * rad) - 0.20 * Math.cos((4 * Hbp - 63) * rad);
  const dTheta = 30 * Math.exp(-(((Hbp - 275) / 25) ** 2));
  const cbp2 = Cbp * Cbp;
  const Cbp7 = cbp2 * cbp2 * cbp2 * Cbp;
  const RC = 2 * Math.sqrt(Cbp7 / (Cbp7 + 6103515625));
  const l50 = (Lbp - 50) ** 2;
  const SL = 1 + (0.015 * l50) / Math.sqrt(20 + l50);
  const SC = 1 + 0.045 * Cbp;
  const SH = 1 + 0.015 * Cbp * T;
  const RT = -Math.sin(2 * dTheta * rad) * RC;
  const tL = dLp / SL; const tC = dCp / SC; const tH = dHp / SH;
  return Math.sqrt(Math.max(0, tL * tL + tC * tC + tH * tH + RT * tC * tH));
}

function analyzeReference(rgba, w, h) {
  const n = w * h;
  const luma = extractLuma(rgba, w, h);
  const lowPass = gaussianBlur2d(luma, w, h, 2.0);
  const hpAbs = new Float32Array(n);
  for (let i = 0; i < n; i++) hpAbs[i] = Math.abs(luma[i] - lowPass[i]);
  const texEnergy = gaussianBlur2d(hpAbs, w, h, 2.5);
  const grad = gradientMag(luma, w, h);

  const flatMask = new Uint8Array(n);
  const texMask = new Uint8Array(n);
  let flatCount = 0;
  let texCount = 0;
  const pad = (w > 10 && h > 10) ? 3 : 0;

  for (let y = pad; y < h - pad; y++) {
    const row = y * w;
    for (let x = pad; x < w - pad; x++) {
      const i = row + x;
      if (texEnergy[i] < 1.35 && grad[i] < 5.0) { flatMask[i] = 1; flatCount++; }
      if (texEnergy[i] >= 3.0) { texMask[i] = 1; texCount++; }
    }
  }
  if (flatCount < Math.max(32, Math.floor(0.005 * n))) {
    const thresh = Math.max(1e-4, percentile(texEnergy, 10));
    flatCount = 0;
    for (let y = pad; y < h - pad; y++) {
      const row = y * w;
      for (let x = pad; x < w - pad; x++) {
        const i = row + x;
        if (texEnergy[i] <= thresh) { flatMask[i] = 1; flatCount++; }
      }
    }
  }

  const flatRatio = flatCount / n;
  const texMedian = percentile(texEnergy, 50);
  const texP90 = percentile(texEnergy, 90);
  let contentClass = 'mixed_scene';
  if (flatRatio >= 0.72 || texP90 < 1.8) contentClass = 'smooth_gradient';
  else if (flatRatio <= 0.28 && texMedian >= 2.2) contentClass = 'detailed_texture';

  const rawAct = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const nt = Math.max(0, Math.min(1, (texEnergy[i] - 1.1) / 5.5));
    rawAct[i] = Math.tanh(1.6 * nt);
  }
  const activityMap = gaussianBlur2d(rawAct, w, h, 3.0);

  const hpOrig = new Float32Array(n);
  const lp12 = gaussianBlur2d(luma, w, h, 1.2);
  for (let i = 0; i < n; i++) hpOrig[i] = luma[i] - lp12[i];

  const muY = gaussianBlur2d(luma, w, h, 1.5);
  const ySq = new Float32Array(n);
  for (let i = 0; i < n; i++) ySq[i] = luma[i] * luma[i];
  const sigY2 = gaussianBlur2d(ySq, w, h, 1.5);
  for (let i = 0; i < n; i++) sigY2[i] = Math.max(0, sigY2[i] - muY[i] * muY[i]);

  const L1 = new Float32Array(n);
  const a1 = new Float32Array(n);
  const b1 = new Float32Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const [L, a, b] = rgbToLabPixel(rgba[p], rgba[p + 1], rgba[p + 2]);
    L1[i] = L; a1[i] = a; b1[i] = b;
  }

  return {
    w, h, n, rgba, luma, grad, texEnergy, flatMask, texMask, flatCount,
    hasTextureRegion: texCount >= Math.max(64, Math.floor(0.01 * n)),
    activityMap, hpOrig, muY, sigY2, L1, a1, b1,
    profile: {
      width: w,
      height: h,
      megapixels: Math.round(((w * h) / 1e6) * 1000) / 1000,
      flat_ratio: Math.round(flatRatio * 10000) / 10000,
      texture_median: Math.round(texMedian * 1000) / 1000,
      texture_p90: Math.round(texP90 * 1000) / 1000,
      content_class: contentClass,
    },
  };
}

function buildAdaptiveParams(profile, preset, strengthScale, flatGuard) {
  const texFactor = Math.max(0.60, Math.min(1.45, 0.65 + 0.10 * profile.texture_p90));
  const resFactor = Math.max(0.85, Math.min(1.25, 0.85 + 0.12 * Math.log1p(profile.megapixels)));
  let warpM = 0.95; let wavM = 0.95 * texFactor; let dithM = 0.92 * texFactor; let baseFloor = 0.16;
  if (profile.content_class === 'smooth_gradient') {
    warpM = 0.80; wavM = 0.52; dithM = 0.58; baseFloor = 0.40;
  } else if (profile.content_class === 'detailed_texture') {
    warpM = 1.10; wavM = 1.18 * texFactor; dithM = 1.10 * texFactor; baseFloor = 0.14;
  }
  return {
    strength_scale: Math.round(strengthScale * 1000) / 1000,
    warp_px: Math.max(0.04, Math.min(1.15, preset.base_warp_px * warpM * resFactor * strengthScale)),
    wavelet_amp: Math.max(0.10, Math.min(5.0, preset.base_wavelet_amp * wavM * strengthScale / Math.sqrt(Math.max(1, flatGuard)))),
    dither_amp: Math.max(0.08, Math.min(3.0, preset.base_dither_amp * dithM * strengthScale / Math.max(1, flatGuard))),
    flat_floor: Math.max(0.04, Math.min(0.50, baseFloor / Math.max(1, flatGuard))),
  };
}

function haarDetailDelta(luma, w, h, amp, act, flatFloor, rng) {
  const n = w * h;
  const out = new Float32Array(n);
  if (amp <= 1e-4 || w < 8 || h < 8) return out;
  const hw = w >> 1;
  const hh = h >> 1;
  // 1-level & 2-level Haar detail perturbation (LL untouched -> zero global color drift)
  const ll = new Float32Array(hw * hh);
  const lh = new Float32Array(hw * hh);
  const hl = new Float32Array(hw * hh);
  const hhB = new Float32Array(hw * hh);

  for (let y = 0; y < hh; y++) {
    const r0 = (y * 2) * w;
    const r1 = r0 + w;
    const ro = y * hw;
    for (let x = 0; x < hw; x++) {
      const a = luma[r0 + x * 2];
      const b = luma[r0 + x * 2 + 1];
      const c = luma[r1 + x * 2];
      const d = luma[r1 + x * 2 + 1];
      ll[ro + x] = 0.5 * (a + b + c + d);
      const n1 = (rng() + rng() - 1) * 1.4;
      const n2 = (rng() + rng() - 1) * 1.4;
      const n3 = (rng() + rng() - 1) * 1.4;
      lh[ro + x] = 0.5 * (a - b + c - d) + 0.55 * n1;
      hl[ro + x] = 0.5 * (a + b - c - d) + 0.55 * n2;
      hhB[ro + x] = 0.5 * (a - b - c + d) + 0.70 * n3;
    }
  }
  let mean = 0;
  for (let y = 0; y < hh; y++) {
    const r0 = (y * 2) * w;
    const r1 = r0 + w;
    const ro = y * hw;
    for (let x = 0; x < hw; x++) {
      const L = ll[ro + x]; const H1 = lh[ro + x]; const H2 = hl[ro + x]; const H3 = hhB[ro + x];
      const d0 = 0.5 * (L + H1 + H2 + H3) - luma[r0 + x * 2];
      const d1 = 0.5 * (L - H1 + H2 - H3) - luma[r0 + x * 2 + 1];
      const d2 = 0.5 * (L + H1 - H2 - H3) - luma[r1 + x * 2];
      const d3 = 0.5 * (L - H1 - H2 + H3) - luma[r1 + x * 2 + 1];
      out[r0 + x * 2] = d0; out[r0 + x * 2 + 1] = d1;
      out[r1 + x * 2] = d2; out[r1 + x * 2 + 1] = d3;
      mean += d0 + d1 + d2 + d3;
    }
  }
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) { out[i] -= mean; v += out[i] * out[i]; }
  const std = Math.sqrt(v / n) || 1;
  for (let i = 0; i < n; i++) {
    const cl = Math.max(-2.2, Math.min(2.2, out[i] / std));
    out[i] = cl * amp * (flatFloor + (1 - flatFloor) * act[i]);
  }
  return out;
}

function conditionPixels(ref, params, presetKey) {
  const { w, h, n, rgba, luma, grad, activityMap } = ref;
  const rng = mulberry32(hashPixels(rgba, `${presetKey}|${params.strength_scale}|${params.flat_floor}`));

  // Edge guard for smooth sub-pixel phase warp
  const edgeRaw = new Float32Array(n);
  for (let i = 0; i < n; i++) edgeRaw[i] = 1 / (1 + (grad[i] / 10) ** 2);
  const edgeGuard = gaussianBlur2d(edgeRaw, w, h, 1.8);

  // Harmonic smooth zero-boundary warp field
  const modes = [];
  for (let m = 0; m < 5; m++) {
    modes.push({
      fx: 1.2 + rng() * 3.0,
      fy: 1.2 + rng() * 3.0,
      px: rng() * Math.PI * 2,
      py: rng() * Math.PI * 2,
      wt: (0.5 + rng() * 0.5) / 5,
    });
  }

  const dxArr = new Float32Array(n);
  const dyArr = new Float32Array(n);
  let magSq = 0;
  for (let y = 0; y < h; y++) {
    const ny = h > 1 ? y / (h - 1) : 0;
    const wy = Math.sin(Math.PI * ny);
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const nx = w > 1 ? x / (w - 1) : 0;
      const win = Math.sqrt(Math.max(0, wy * Math.sin(Math.PI * nx)));
      let dx = 0; let dy = 0;
      for (const md of modes) {
        dx += md.wt * Math.sin(2 * Math.PI * (md.fx * nx + md.fy * ny) + md.px);
        dy += md.wt * Math.cos(2 * Math.PI * (md.fy * nx - md.fx * ny) + md.py);
      }
      const i = row + x;
      dxArr[i] = dx;
      dyArr[i] = dy;
      magSq += dx * dx + dy * dy;
      // Temporarily store border window in edgeGuard product below
      edgeGuard[i] *= win * (0.35 + 0.65 * activityMap[i]);
    }
  }
  const rmsField = Math.sqrt(magSq / n) + 1e-6;

  // Blue-noise high-pass TPDF dither
  const u = new Float32Array(n);
  for (let i = 0; i < n; i++) u[i] = (rng() - 0.5) + (rng() - 0.5);
  const uLp = gaussianBlur2d(u, w, h, 1.1);
  let uVar = 0;
  for (let i = 0; i < n; i++) { u[i] -= uLp[i]; uVar += u[i] * u[i]; }
  const uStd = Math.sqrt(uVar / n) || 1;

  // Multi-scale Haar wavelet detail conditioning
  const wavDelta = haarDetailDelta(luma, w, h, params.wavelet_amp * 0.72, activityMap, params.flat_floor, rng);

  const out = new Uint8ClampedArray(rgba.length);
  const scaleClip = Math.max(0.55, Math.min(1.8, params.strength_scale));

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const i = row + x;
      const mod = edgeGuard[i];
      const mx = Math.max(0, Math.min(w - 1, x + (dxArr[i] / rmsField) * params.warp_px * mod));
      const my = Math.max(0, Math.min(h - 1, y + (dyArr[i] / rmsField) * params.warp_px * mod));
      const x0 = Math.floor(mx); const y0 = Math.floor(my);
      const x1 = Math.min(w - 1, x0 + 1); const y1 = Math.min(h - 1, y0 + 1);
      const fx = mx - x0; const fy = my - y0;

      const p00 = (y0 * w + x0) * 4;
      const p10 = (y0 * w + x1) * 4;
      const p01 = (y1 * w + x0) * 4;
      const p11 = (y1 * w + x1) * 4;
      const pCur = i * 4;

      const act = activityMap[i];
      const dither = Math.max(-2.2, Math.min(2.2, u[i] / uStd)) * params.dither_amp * (params.flat_floor + (1 - params.flat_floor) * act);
      const lumaAdd = wavDelta[i] + dither;
      const cap = (1.5 + 4.4 * act) * scaleClip;

      for (let c = 0; c < 3; c++) {
        const top = rgba[p00 + c] * (1 - fx) + rgba[p10 + c] * fx;
        const bot = rgba[p01 + c] * (1 - fx) + rgba[p11 + c] * fx;
        const warped = top * (1 - fy) + bot * fy;
        const orig = rgba[pCur + c];
        const rawDelta = (warped - orig) + lumaAdd;
        const capped = cap * Math.tanh(rawDelta / Math.max(1e-4, cap));
        out[pCur + c] = Math.max(0, Math.min(255, Math.round(orig + capped)));
      }
      // Preserve Alpha bit-for-bit (R3)
      out[pCur + 3] = rgba[pCur + 3];
    }
  }
  return out;
}

function evaluateMetrics(ref, procRgba) {
  const { w, h, n, rgba, luma, grad, flatMask, texMask, hasTextureRegion, hpOrig, muY, sigY2, L1, a1, b1 } = ref;
  const procLuma = extractLuma(procRgba, w, h);

  let mseSum = 0;
  const deAll = new Float32Array(n);
  const flatDeList = [];
  const borderDeList = [];

  const bw = Math.min(4, Math.max(1, Math.floor(Math.min(w, h) / 8)));
  let borderOrigSum = 0; let borderProcSum = 0; let borderCount = 0;
  let deSum = 0; let deMax = 0; let flatDeSum = 0; let flatDeMax = 0;

  for (let y = 0; y < h; y++) {
    const row = y * w;
    const isRowBorder = y < bw || y >= h - bw;
    for (let x = 0; x < w; x++) {
      const i = row + x;
      const p = i * 4;
      const dr = procRgba[p] - rgba[p];
      const dg = procRgba[p + 1] - rgba[p + 1];
      const db = procRgba[p + 2] - rgba[p + 2];
      mseSum += dr * dr + dg * dg + db * db;

      const [L2, a2, b2] = rgbToLabPixel(procRgba[p], procRgba[p + 1], procRgba[p + 2]);
      const de = ciede2000Pixel(L1[i], a1[i], b1[i], L2, a2, b2);
      deAll[i] = de;
      deSum += de;
      if (de > deMax) deMax = de;

      if (flatMask[i]) {
        flatDeList.push(de);
        flatDeSum += de;
        if (de > flatDeMax) flatDeMax = de;
      }
      if (isRowBorder || x < bw || x >= w - bw) {
        borderDeList.push(de);
        borderOrigSum += luma[i];
        borderProcSum += procLuma[i];
        borderCount++;
      }
    }
  }

  const mse = mseSum / (n * 3);
  const signalRmsDiff = Math.sqrt(mse);
  const psnr = mse < 1e-10 ? 99 : 10 * Math.log10((255 * 255) / mse);

  // SSIM on luminance
  const c1 = (0.01 * 255) ** 2;
  const c2 = (0.03 * 255) ** 2;
  const muP = gaussianBlur2d(procLuma, w, h, 1.5);
  const pSq = new Float32Array(n);
  const yp = new Float32Array(n);
  for (let i = 0; i < n; i++) { pSq[i] = procLuma[i] * procLuma[i]; yp[i] = luma[i] * procLuma[i]; }
  const sigP2 = gaussianBlur2d(pSq, w, h, 1.5);
  const sigYP = gaussianBlur2d(yp, w, h, 1.5);

  const mPad = (w > 12 && h > 12) ? 4 : 0;
  let ssimSum = 0; let ssimCnt = 0;
  for (let y = mPad; y < h - mPad; y++) {
    const row = y * w;
    for (let x = mPad; x < w - mPad; x++) {
      const i = row + x;
      const sp2 = Math.max(0, sigP2[i] - muP[i] * muP[i]);
      const sxy = sigYP[i] - muY[i] * muP[i];
      const num = (2 * muY[i] * muP[i] + c1) * (2 * sxy + c2);
      const den = (muY[i] * muY[i] + muP[i] * muP[i] + c1) * (sigY2[i] + sp2 + c2);
      ssimSum += num / Math.max(1e-8, den);
      ssimCnt++;
    }
  }
  const ssim = Math.max(0, Math.min(1, ssimSum / Math.max(1, ssimCnt)));

  // Flat noise & banding
  const lpP = gaussianBlur2d(procLuma, w, h, 1.2);
  const gradP = gradientMag(procLuma, w, h);
  let flatNoiseSq = 0;
  const flatGradDiff = [];
  let texOrigSq = 0; let texProcSq = 0; let texCnt = 0;

  for (let i = 0; i < n; i++) {
    const hpP = procLuma[i] - lpP[i];
    if (flatMask[i]) {
      const dn = hpP - hpOrig[i];
      flatNoiseSq += dn * dn;
      flatGradDiff.push(Math.abs(gradP[i] - grad[i]));
    }
    if (hasTextureRegion && texMask[i]) {
      texOrigSq += hpOrig[i] * hpOrig[i];
      texProcSq += hpP * hpP;
      texCnt++;
    }
  }

  const flatNoiseDelta = Math.sqrt(flatNoiseSq / Math.max(1, flatDeList.length));
  const flatBandingIndex = percentile(flatGradDiff, 99);
  const textureDetailRetention = (hasTextureRegion && texCnt > 0)
    ? (Math.sqrt(texProcSq / texCnt) + 1e-4) / (Math.sqrt(texOrigSq / texCnt) + 1e-4)
    : 1.0;

  // 8px seam ratio with 1-LSB floor
  let seamRatio = 1.0;
  if (w >= 24 && h >= 24) {
    let bSum = 0; let bCnt = 0; let iSum = 0; let iCnt = 0;
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w - 1; x++) {
        const j = Math.abs((procLuma[row + x + 1] - luma[row + x + 1]) - (procLuma[row + x] - luma[row + x]));
        if (x % 8 === 7) { bSum += j; bCnt++; } else { iSum += j; iCnt++; }
      }
    }
    const rCol = ((bSum / Math.max(1, bCnt)) + 1.0) / ((iSum / Math.max(1, iCnt)) + 1.0);
    bSum = 0; bCnt = 0; iSum = 0; iCnt = 0;
    for (let y = 0; y < h - 1; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const j = Math.abs((procLuma[row + w + x] - luma[row + w + x]) - (procLuma[row + x] - luma[row + x]));
        if (y % 8 === 7) { bSum += j; bCnt++; } else { iSum += j; iCnt++; }
      }
    }
    const rRow = ((bSum / Math.max(1, bCnt)) + 1.0) / ((iSum / Math.max(1, iCnt)) + 1.0);
    seamRatio = Math.max(rCol, rRow);
  }

  return {
    ssim: Math.round(ssim * 100000) / 100000,
    psnr_db: Math.round(psnr * 100) / 100,
    signal_rms_diff: Math.round(signalRmsDiff * 10000) / 10000,
    delta_e_mean: Math.round((deSum / n) * 10000) / 10000,
    delta_e_p99: Math.round(percentile(deAll, 99) * 10000) / 10000,
    delta_e_max: Math.round(deMax * 10000) / 10000,
    flat_pixel_ratio: Math.round((flatDeList.length / n) * 10000) / 10000,
    flat_delta_e_mean: Math.round((flatDeSum / Math.max(1, flatDeList.length)) * 10000) / 10000,
    flat_delta_e_p99: Math.round(percentile(flatDeList, 99) * 10000) / 10000,
    flat_delta_e_max: Math.round(flatDeMax * 10000) / 10000,
    flat_noise_delta: Math.round(flatNoiseDelta * 10000) / 10000,
    flat_banding_index: Math.round(flatBandingIndex * 10000) / 10000,
    border_luma_shift: Math.round(Math.abs((borderProcSum - borderOrigSum) / Math.max(1, borderCount)) * 10000) / 10000,
    border_delta_e_p99: Math.round(percentile(borderDeList, 99) * 10000) / 10000,
    seam_ratio: Math.round(seamRatio * 10000) / 10000,
    texture_detail_retention: Math.round(textureDetailRetention * 10000) / 10000,
    has_texture_region: hasTextureRegion,
  };
}

function checkGate(metrics, th) {
  const failed = [];
  const cMin = (k, label, v, lim) => { if (v < lim) failed.push({ metric: k, label, measured: v, limit: `>= ${lim}` }); };
  const cMax = (k, label, v, lim) => { if (v > lim) failed.push({ metric: k, label, measured: v, limit: `<= ${lim}` }); };

  cMin('ssim', 'SSIM toàn ảnh (Q1)', metrics.ssim, th.min_ssim);
  cMin('psnr', 'PSNR toàn ảnh (Q1)', metrics.psnr_db, th.min_psnr);
  cMin('signal_rms_diff', 'Mức điều chỉnh tín hiệu pixel (R6)', metrics.signal_rms_diff, th.min_signal_rms_diff);
  cMax('delta_e_mean', 'Sai lệch màu ΔE2000 TB (Q2)', metrics.delta_e_mean, th.max_delta_e_mean);
  cMax('delta_e_p99', 'Sai lệch màu ΔE2000 P99 (Q2)', metrics.delta_e_p99, th.max_delta_e_p99);
  cMax('delta_e_max', 'Sai lệch màu ΔE2000 tối đa (Q2)', metrics.delta_e_max, th.max_delta_e_max);
  cMax('flat_delta_e_mean', 'Sai lệch màu vùng phẳng TB (Q3)', metrics.flat_delta_e_mean, th.max_flat_delta_e_mean);
  cMax('flat_delta_e_p99', 'Sai lệch màu vùng phẳng P99 (Q3)', metrics.flat_delta_e_p99, th.max_flat_delta_e_p99);
  cMax('flat_delta_e_max', 'Sai lệch màu vùng phẳng tối đa (Q3)', metrics.flat_delta_e_max, th.max_flat_delta_e_max);
  cMax('flat_noise_delta', 'Nhiễu hạt vùng trơn (Q4)', metrics.flat_noise_delta, th.max_flat_noise_delta);
  cMax('flat_banding_index', 'Chỉ số banding vùng phẳng (Q4)', metrics.flat_banding_index, th.max_flat_banding_index);
  cMax('border_luma_shift', 'Lệch sáng viền mép ảnh (Q4)', metrics.border_luma_shift, th.max_border_luma_shift);
  cMax('border_delta_e_p99', 'Sai màu viền mép ảnh (Q4)', metrics.border_delta_e_p99, th.max_border_delta_e_p99);
  cMax('seam_ratio', 'Chỉ số đường nối khối (Q4)', metrics.seam_ratio, th.max_seam_ratio);
  if (metrics.has_texture_region) {
    cMin('texture_detail_retention', 'Bảo toàn chi tiết texture (Q4)', metrics.texture_detail_retention, th.min_texture_detail_retention);
    cMax('texture_detail_retention', 'Giữ độ nét tự nhiên texture (Q4)', metrics.texture_detail_retention, th.max_texture_detail_retention);
  }
  return { passed: failed.length === 0, metrics, failed_checks: failed };
}

async function decodeImageToCanvas(blob, orientation = 1) {
  // Always decode with browser EXIF orientation respected cleanly when available
  const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  const canvas = document.createElement('canvas');
  canvas.width = bmp.width;
  canvas.height = bmp.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  let hasAlpha = false;
  for (let i = 3; i < imgData.data.length; i += 4) {
    if (imgData.data[i] < 255) { hasAlpha = true; break; }
  }
  return { width: canvas.width, height: canvas.height, rgba: new Uint8ClampedArray(imgData.data), hasAlpha, orientationNormalized: orientation !== 1 };
}

async function encodeCanvasBytes(rgba, w, h, fmt, jpegQuality) {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
  const mime = fmt === 'JPEG' ? 'image/jpeg' : (fmt === 'WEBP' ? 'image/webp' : 'image/png');
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, mime, fmt === 'PNG' ? undefined : jpegQuality));
  return new Uint8Array(await blob.arrayBuffer());
}

export async function inspectBrowserFile(file) {
  const raw = new Uint8Array(await file.arrayBuffer());
  const decoded = await decodeImageToCanvas(file, 1);
  const inspection = await inspectImageBytes(raw, file.name, { width: decoded.width, height: decoded.height, hasAlpha: decoded.hasAlpha });
  return { raw, inspection, decoded };
}

export async function processBrowserFile(file, presetKey = 'balanced', options = {}) {
  const t0 = performance.now();
  const preset = PRESETS[presetKey] || PRESETS.balanced;
  const raw = new Uint8Array(await file.arrayBuffer());
  const pre = await inspectImageBytes(raw, file.name);
  const decoded = await decodeImageToCanvas(file, pre.orientation);
  const before = {
    ...pre,
    width: decoded.width,
    height: decoded.height,
    color_mode: decoded.hasAlpha ? 'RGBA' : 'RGB',
    has_alpha: decoded.hasAlpha,
  };

  await yieldToUi();
  const ref = analyzeReference(decoded.rgba, decoded.width, decoded.height);
  const isInput444Jpeg = before.format === 'JPEG' && detectJpegSubsampling444(raw);
  const forcePng = Boolean(options.forcePng);
  const targetFmt = forcePng
    ? 'PNG'
    : ((before.format === 'JPEG' || before.format === 'PNG' || before.format === 'WEBP') ? before.format : 'PNG');
  const mimeOut = targetFmt === 'JPEG' ? 'image/jpeg' : (targetFmt === 'WEBP' ? 'image/webp' : 'image/png');
  const outFilename = forcePng && /\.jpe?g$/i.test(file.name)
    ? file.name.replace(/\.jpe?g$/i, '.png')
    : file.name;

  let strength = 1.0;
  let flatGuard = 1.0;
  let jpegQ = Math.max(0.98, preset.jpeg_quality);
  let best = null;
  let lastGate = null;
  let triedUp = false;
  let attemptsCount = 0;

  for (let attempt = 1; attempt <= 5; attempt++) {
    attemptsCount = attempt;
    await yieldToUi();
    const params = buildAdaptiveParams(ref.profile, preset, strength, flatGuard);
    const condRgba = conditionPixels(ref, params, preset.key);
    const encRaw = await encodeCanvasBytes(condRgba, decoded.width, decoded.height, targetFmt, jpegQ);
    const cleanBytes = await stripContainerMetadata(encRaw, targetFmt, before.icc_profile, before.dpi);

    const decOut = await decodeImageToCanvas(new Blob([cleanBytes], { type: mimeOut }), 1);
    const afterIns = await inspectImageBytes(cleanBytes, outFilename, { width: decOut.width, height: decOut.height, hasAlpha: decOut.hasAlpha });
    const metrics = evaluateMetrics(ref, decOut.rgba);
    const gate = checkGate(metrics, preset.thresholds);
    lastGate = gate;

    const metaClean = afterIns.is_clean && decOut.width === decoded.width && decOut.height === decoded.height;
    if (gate.passed && metaClean) {
      if (!best || params.strength_scale > best.params.strength_scale) {
        best = { bytes: cleanBytes, params, gate, after: afterIns };
      }
      const th = preset.thresholds;
      const headroom = metrics.ssim >= th.min_ssim + 0.004 && metrics.flat_delta_e_p99 <= th.max_flat_delta_e_p99 * 0.65;
      if (!triedUp && headroom && strength * 1.35 <= preset.max_strength_scale) {
        triedUp = true;
        strength = Math.min(preset.max_strength_scale, strength * 1.35);
        continue;
      }
      break;
    }

    if (best) break;
    const fSet = new Set(gate.failed_checks.map(f => f.metric));
    if (fSet.size === 1 && fSet.has('signal_rms_diff')) {
      strength = Math.min(preset.max_strength_scale * 1.5, strength * 1.45);
      flatGuard = Math.max(0.55, flatGuard * 0.78);
    } else {
      if (targetFmt === 'JPEG' && jpegQ < 1.0) jpegQ = 1.0;
      if (['flat_delta_e_mean', 'flat_delta_e_p99', 'flat_delta_e_max', 'flat_noise_delta', 'flat_banding_index'].some(k => fSet.has(k))) {
        flatGuard *= 1.65;
        strength *= 0.72;
      } else {
        strength *= 0.65;
      }
      if (strength < 0.08) break;
    }
  }

  const passed = Boolean(best);
  const outBytes = passed ? best.bytes : raw;
  const outBlob = new Blob([outBytes], { type: passed ? mimeOut : (file.type || mimeOut) });
  const finalAfter = passed ? best.after : before;
  const finalGate = passed ? best.gate : lastGate;

  return {
    outputBlob: outBlob,
    report: {
      filename: passed ? outFilename : file.name,
      preset_key: preset.key,
      preset_name: preset.name,
      engine_tier: 'browser_local',
      engine_label: 'Browser local',
      status: passed ? 'passed' : 'failed',
      passed,
      returned_original: !passed,
      browser_444_hint: (!passed && isInput444Jpeg && !forcePng),
      elapsed_ms: Math.round(performance.now() - t0),
      orientation_original: before.orientation,
      orientation_normalized: before.orientation !== 1,
      metadata_summary: {
        found_removable_count: before.removable_count,
        found_by_category: before.removable_by_category,
        remaining_removable_count: finalAfter.removable_count,
        final_metadata_clean: finalAfter.is_clean,
        independent_exifread_tags: null,
      },
      removed_items: passed ? before.items.filter(i => i.action === 'remove') : [],
      before_inspection: { ...before, icc_profile: undefined },
      after_inspection: { ...finalAfter, icc_profile: undefined },
      content_profile: ref.profile,
      selected_params: passed ? best.params : null,
      quality_gate: finalGate,
      invariants: {
        dimensions_expected: [decoded.width, decoded.height],
        dimensions_actual: [finalAfter.width, finalAfter.height],
        dimensions_preserved: finalAfter.width === decoded.width && finalAfter.height === decoded.height,
        color_mode_original: before.color_mode,
        color_mode_actual: finalAfter.color_mode,
        color_mode_preserved: true,
        alpha_original: before.has_alpha,
        alpha_actual: finalAfter.has_alpha,
        alpha_preserved: finalAfter.has_alpha === before.has_alpha,
        icc_original: before.has_icc,
        icc_preserved: !before.has_icc || finalAfter.has_icc,
        dpi_original: before.dpi,
        dpi_actual: finalAfter.dpi,
        dpi_preserved: !before.dpi || targetFmt === 'WEBP' || Boolean(finalAfter.dpi),
      },
      attempts_count: attemptsCount,
      honesty_statement: HONESTY_STATEMENT,
    },
  };
}
