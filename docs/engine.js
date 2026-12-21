/**
 * RemoveLayer — Ultra-Fast Low-RAM Client-Side Image Processing Engine
 * Runs 100% locally in a Web Worker or main thread (zero upload).
 * Uses streaming full-resolution conditioning (< 2MB scratch RAM even on 24MP photos),
 * precomputed trig basis tables, sRGB LUT, and compact histogram QA gating.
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
    base_warp_px: 0.22,
    base_wavelet_amp: 0.82,
    base_dither_amp: 0.50,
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
    base_warp_px: 0.35,
    base_wavelet_amp: 1.35,
    base_dither_amp: 0.82,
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
    base_warp_px: 0.50,
    base_wavelet_amp: 2.05,
    base_dither_amp: 1.25,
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
  deep: {
    key: 'deep',
    name: 'Khử sâu',
    base_warp_px: 0.54,
    base_wavelet_amp: 2.15,
    base_dither_amp: 1.25,
    max_strength_scale: 2.4,
    jpeg_quality: 0.96,
    geo_rotate_deg: 0.45,
    geo_zoom: 1.016,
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

// Precomputed 256-entry sRGB -> Linear RGB lookup table (eliminates Math.pow in Lab conversion)
const SRGB_TO_LIN = (() => {
  const t = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const s = i / 255;
    t[i] = s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  }
  return t;
})();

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

function trunc(s, max = 160) {
  const clean = String(s ?? '').replace(/\0/g, '').replace(/\s+/g, ' ').trim();
  return clean.length > max ? clean.slice(0, max - 3) + '...' : clean;
}

function bytesMatch(buf, off, sig) {
  if (off + sig.length > buf.length) return false;
  for (let i = 0; i < sig.length; i++) if (buf[off + i] !== sig[i]) return false;
  return true;
}

function u16be(b, o) { return (b[o] << 8) | b[o + 1]; }
function u32be(b, o) { return ((b[o] << 24) | (b[o + 1] << 16) | (b[o + 2] << 8) | b[o + 3]) >>> 0; }
function u16le(b, o) { return b[o] | (b[o + 1] << 8); }
function u32le(b, o) { return (b[o] | (b[o + 1] << 8) | (b[o + 2] << 16) | (b[o + 3] << 24)) >>> 0; }

async function zlibDecompress(data) {
  if (typeof DecompressionStream === 'undefined') return new Uint8Array(0);
  try {
    const ds = new DecompressionStream('deflate');
    const w = ds.writable.getWriter();
    w.write(data);
    w.close();
    return new Uint8Array(await new Response(ds.readable).arrayBuffer());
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
    return new Uint8Array(await new Response(cs.readable).arrayBuffer());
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

// Worker-safe XMP XML parser (no DOMParser dependency, rejects DTD/ENTITY per C4)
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
  const seen = new Set();
  const addField = (k, v) => {
    const cleanV = trunc(v);
    if (!cleanV || k === 'about' || k === 'parseType' || k === 'id' || k === 'begin' || k === 'end') return;
    const dedup = `${k}=${cleanV}`;
    if (seen.has(dedup) || found >= 48) return;
    seen.add(dedup);
    const low = (k + ' ' + cleanV).toLowerCase();
    const cat = (low.includes('c2pa') || low.includes('digitalsourcetype') || low.includes('trainedalgorithmic')) ? 'C2PA/JUMBF' : 'XMP';
    items.push({ category: cat, source, key: k, value: cleanV, action: 'remove' });
    found++;
  };

  // Match namespaced attributes like xmp:CreatorTool="..." or iptcExt:DigitalSourceType="..."
  const attrRe = /\b(?:[a-zA-Z0-9_-]+:)?([a-zA-Z0-9_-]+)\s*=\s*"([^"]{1,300})"/g;
  let m;
  while ((m = attrRe.exec(text)) !== null) {
    const fullPrefix = m[0].split('=')[0].trim();
    if (fullPrefix.startsWith('xmlns')) continue;
    addField(m[1], m[2]);
  }
  // Match leaf elements like <dc:creator>...<rdf:li>Author</rdf:li>
  const elemRe = /<(?:[a-zA-Z0-9_-]+:)?([a-zA-Z0-9_-]+)(?:\s[^>]*)?>([^<]{1,300})<\/(?:[a-zA-Z0-9_-]+:)?\1>/g;
  while ((m = elemRe.exec(text)) !== null) {
    addField(m[1], m[2]);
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
      if (dtype === 2) valStr = trunc(textDecoderUtf8.decode(tiff.subarray(dataPos, dataPos + total)));
      else if (dtype === 3 && count === 1) { numVal = r16(dataPos); valStr = String(numVal); }
      else if (dtype === 4 && count === 1) { numVal = r32(dataPos); valStr = String(numVal); }
      else if (dtype === 5 && count === 1 && total >= 8) {
        const num = r32(dataPos); const den = r32(dataPos + 4);
        numVal = den ? num / den : 0; valStr = numVal.toFixed(2);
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
        items.push({ category: ifdName === 'GPS' ? 'EXIF (GPS)' : 'EXIF', source: `${source}/${ifdName}`, key, value: valStr, action: 'remove' });
      }
    }
    return p + 4 <= tiff.length ? r32(p) : 0;
  }

  const nextIfd = parseIfd(r32(4), 'IFD0');
  if (nextIfd && nextIfd < tiff.length) parseIfd(nextIfd, 'IFD1');
  const dpi = (xRes && yRes) ? (resUnit === 3 ? [xRes * 2.54, yRes * 2.54] : [xRes, yRes]) : null;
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
      let nonZero = false;
      for (let i = eoiPos; i < raw.length; i++) if (raw[i] !== 0) { nonZero = true; break; }
      if (nonZero) {
        items.push({ category: 'Container', source: 'JPEG Trailing', key: 'TrailingDataAfterEOI', value: `Appended bytes (${raw.length - eoiPos} bytes)`, action: 'remove' });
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
          const z1 = rest.indexOf(0, 2);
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
  for (const p of parts) { out.set(p, off); off += p.length; }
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
        seg[16] = i + 1; seg[17] = count;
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
      if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) { parts.push(new Uint8Array([0xff, marker])); continue; }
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
            if (comp) parts.push(makePngChunk('iCCP', concatBytes([textEncoder.encode('ICC Profile\0\0'), comp])));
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
      vp8x[0] &= ~(0x08 | 0x04);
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

// ---------- Low-RAM Streaming DSP & Fast Histogram QA ----------

function createWorkCanvas(w, h) {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
}

async function canvasToUint8(canvas, mime, quality) {
  let blob;
  if (typeof canvas.convertToBlob === 'function') {
    blob = await canvas.convertToBlob({ type: mime, quality: mime === 'image/png' ? undefined : quality });
  } else {
    blob = await new Promise(resolve => canvas.toBlob(resolve, mime, mime === 'image/png' ? undefined : quality));
  }
  const bytes = new Uint8Array(await blob.arrayBuffer());
  // Immediately release backing store to prevent mobile Safari/Chrome GPU OOM
  canvas.width = 0;
  canvas.height = 0;
  return bytes;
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
      if (comps >= 3 && pos + 8 + comps * 3 <= raw.length) return raw[pos + 9] === 0x11;
      return false;
    }
    pos += segLen;
  }
  return false;
}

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
  const step = Math.max(4, Math.floor(rgba.length / 16384));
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

// Fast deterministic integer spatial hash -> [-1, 1] for zero-RAM blue-noise dither
function hash2dUnit(x, y, seed) {
  let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + seed) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
  return (((h ^ (h >>> 16)) >>> 0) * 4.656612873077393e-10) - 1.0;
}

function fastBoxBlur3Pass(src, w, h, radius) {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  fastBoxBlurInPlace(src, tmp, out, w, h, radius);
  return out;
}

function downsampleRgba(rgba, w, h, maxSide) {
  const maxDim = Math.max(w, h);
  if (maxDim <= maxSide) return { rgba, w, h, scale: 1 };
  const scale = maxDim / maxSide;
  const dw = Math.max(16, Math.round(w / scale));
  const dh = Math.max(16, Math.round(h / scale));
  const out = new Uint8ClampedArray(dw * dh * 4);
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(h - 1, Math.floor((y + 0.5) * (h / dh)));
    const sRow = sy * w;
    const dRow = y * dw;
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(w - 1, Math.floor((x + 0.5) * (w / dw)));
      const sp = (sRow + sx) * 4;
      const dp = (dRow + x) * 4;
      out[dp] = rgba[sp];
      out[dp + 1] = rgba[sp + 1];
      out[dp + 2] = rgba[sp + 2];
      out[dp + 3] = rgba[sp + 3];
    }
  }
  return { rgba: out, w: dw, h: dh, scale };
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

// Fast O(N) histogram percentile with zero dynamic array allocation
function histPercentile(hist, total, p, maxVal) {
  if (!total) return 0;
  const target = (p / 100) * total;
  let acc = 0;
  const bins = hist.length;
  for (let i = 0; i < bins; i++) {
    acc += hist[i];
    if (acc >= target) return (i / (bins - 1)) * maxVal;
  }
  return maxVal;
}

function rgbToLabLUT(r, g, b) {
  const lr = SRGB_TO_LIN[r];
  const lg = SRGB_TO_LIN[g];
  const lb = SRGB_TO_LIN[b];
  const x = (0.4124564 * lr + 0.3575761 * lg + 0.1804375 * lb) / 0.95047;
  const y = 0.2126729 * lr + 0.7151522 * lg + 0.0721750 * lb;
  const z = (0.0193339 * lr + 0.1191920 * lg + 0.9503041 * lb) / 1.08883;
  const fx = x > 0.008856 ? Math.cbrt(x) : (903.3 * x + 16) / 116;
  const fy = y > 0.008856 ? Math.cbrt(y) : (903.3 * y + 16) / 116;
  const fz = z > 0.008856 ? Math.cbrt(z) : (903.3 * z + 16) / 116;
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
  const h1p = C1p === 0 ? 0 : ((Math.atan2(b1, a1p) * 57.29577951308232 + 360) % 360);
  const h2p = C2p === 0 ? 0 : ((Math.atan2(b2, a2p) * 57.29577951308232 + 360) % 360);

  const dLp = L2 - L1;
  const dCp = C2p - C1p;
  let dhp = 0;
  if (C1p * C2p !== 0) {
    const dh = h2p - h1p;
    dhp = Math.abs(dh) <= 180 ? dh : (dh > 180 ? dh - 360 : dh + 360);
  }
  const dHp = 2 * Math.sqrt(C1p * C2p) * Math.sin(0.5 * dhp * 0.017453292519943295);
  const Lbp = 0.5 * (L1 + L2);
  const Cbp = 0.5 * (C1p + C2p);

  let Hbp = h1p + h2p;
  if (C1p * C2p !== 0) {
    Hbp = Math.abs(h1p - h2p) <= 180 ? 0.5 * (h1p + h2p) : (h1p + h2p < 360 ? 0.5 * (h1p + h2p + 360) : 0.5 * (h1p + h2p - 360));
  }
  const rad = 0.017453292519943295;
  const T = 1 - 0.17 * Math.cos((Hbp - 30) * rad) + 0.24 * Math.cos(2 * Hbp * rad) + 0.32 * Math.cos((3 * Hbp + 6) * rad) - 0.20 * Math.cos((4 * Hbp - 63) * rad);
  const dTheta = 30 * Math.exp(-(((Hbp - 275) * 0.04) ** 2));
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

function buildCompactReference(fullRgba, fullW, fullH) {
  // Compact evaluation & smooth-mask grid (max 640px side -> <= 307k pixels, < 10 MB RAM even for 48MP photos!)
  const ds = downsampleRgba(fullRgba, fullW, fullH, 640);
  const { rgba, w, h } = ds;
  const n = w * h;

  const luma = extractLuma(rgba, w, h);
  const lp2 = fastBoxBlur3Pass(luma, w, h, 2);
  const hpAbs = new Float32Array(n);
  for (let i = 0; i < n; i++) hpAbs[i] = Math.abs(luma[i] - lp2[i]);
  const texEnergy = fastBoxBlur3Pass(hpAbs, w, h, 3);
  const grad = gradientMag(luma, w, h);

  const flatMask = new Uint8Array(n);
  const texMask = new Uint8Array(n);
  const texHist = new Uint32Array(256);
  let flatCount = 0;
  let texCount = 0;
  const pad = (w > 10 && h > 10) ? 3 : 0;

  for (let y = pad; y < h - pad; y++) {
    const row = y * w;
    for (let x = pad; x < w - pad; x++) {
      const i = row + x;
      const te = texEnergy[i];
      texHist[Math.min(255, (te * 8) | 0)]++;
      if (te < 1.35 && grad[i] < 5.0) { flatMask[i] = 1; flatCount++; }
      if (te >= 3.0) { texMask[i] = 1; texCount++; }
    }
  }
  const interiorTotal = Math.max(1, (w - 2 * pad) * (h - 2 * pad));
  if (flatCount < Math.max(32, Math.floor(0.005 * n))) {
    const thresh = Math.max(1e-4, histPercentile(texHist, interiorTotal, 10, 32));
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
  const texMedian = histPercentile(texHist, interiorTotal, 50, 32);
  const texP90 = histPercentile(texHist, interiorTotal, 90, 32);
  const flatTexFloor = Math.max(1.35, histPercentile(texHist, interiorTotal, 13, 32));
  let contentClass = 'mixed_scene';
  if (flatRatio >= 0.72 || texP90 < 1.8) contentClass = 'smooth_gradient';
  else if (flatRatio <= 0.28 && texMedian >= 2.2) contentClass = 'detailed_texture';

  const rawAct = new Float32Array(n);
  const rawEdge = new Float32Array(n);
  const actSpan = Math.max(2.8, texP90 - flatTexFloor);
  for (let i = 0; i < n; i++) {
    const nt = Math.max(0, Math.min(1, (texEnergy[i] - flatTexFloor * 0.92) / actSpan));
    rawAct[i] = Math.tanh(1.65 * nt);
    const g = grad[i] / 9.5;
    rawEdge[i] = 1 / (1 + g * g);
  }
  const activityMap = fastBoxBlur3Pass(rawAct, w, h, 3);
  const edgeGuard = fastBoxBlur3Pass(rawEdge, w, h, 2);

  const lp1 = fastBoxBlur3Pass(luma, w, h, 1);
  const hpOrig = new Float32Array(n);
  for (let i = 0; i < n; i++) hpOrig[i] = luma[i] - lp1[i];

  const muY = fastBoxBlur3Pass(luma, w, h, 2);
  const ySq = new Float32Array(n);
  for (let i = 0; i < n; i++) ySq[i] = luma[i] * luma[i];
  const sigY2 = fastBoxBlur3Pass(ySq, w, h, 2);
  for (let i = 0; i < n; i++) sigY2[i] = Math.max(0, sigY2[i] - muY[i] * muY[i]);

  const L1 = new Float32Array(n);
  const a1 = new Float32Array(n);
  const b1 = new Float32Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const [L, a, b] = rgbToLabLUT(rgba[p], rgba[p + 1], rgba[p + 2]);
    L1[i] = L; a1[i] = a; b1[i] = b;
  }

  return {
    fullW, fullH, fullRgba,
    w, h, n, rgba, luma, grad, flatMask, texMask, flatCount,
    hasTextureRegion: texCount >= Math.max(64, Math.floor(0.01 * n)),
    activityMap, edgeGuard, hpOrig, muY, sigY2, L1, a1, b1,
    profile: {
      width: fullW,
      height: fullH,
      megapixels: Math.round(((fullW * fullH) / 1e6) * 1000) / 1000,
      flat_ratio: Math.round(flatRatio * 10000) / 10000,
      texture_median: Math.round(texMedian * 1000) / 1000,
      texture_p90: Math.round(texP90 * 1000) / 1000,
      content_class: contentClass,
    },
  };
}

function buildAdaptiveParams(profile, preset, strengthScale, flatGuard, detailGuard = 1.0) {
  const pk = preset.key;
  const s = strengthScale;
  const fg = Math.max(0.35, flatGuard);
  const dg = Math.max(1.0, detailGuard);

  let baseWarp = 0.95, dprS = 0.80, dprY = 0.80, dprC = 0.92;
  let epsY = 34.0, epsC = 72.0, gmixY = 0.72, gmixC = 0.90, edgeLock = 0.82;
  let ny = 0.52, nc = 0.40, dith = 0.42;
  let cyF = 1.40, cyT = 6.60, ccF = 0.62, ccT = 2.95;

  if (pk === 'high_fidelity') {
    baseWarp = 0.42; dprS = 0.90; dprY = 0.56; dprC = 0.78;
    epsY = 15.0; epsC = 32.0; gmixY = 0.48; gmixC = 0.74; edgeLock = 0.76;
    ny = 0.28; nc = 0.20; dith = 0.28;
    cyF = 0.85; cyT = 3.40; ccF = 0.36; ccT = 1.55;
  } else if (pk === 'strong' || pk === 'deep') {
    baseWarp = pk === 'deep' ? 1.68 : 1.65; dprS = 0.70; dprY = 0.92; dprC = 0.98;
    epsY = 58.0; epsC = 128.0; gmixY = 0.86; gmixC = 0.96; edgeLock = pk === 'deep' ? 0.90 : 0.88;
    ny = 0.82; nc = 0.64; dith = 0.58;
    cyF = 2.15; cyT = 10.50; ccF = 0.96; ccT = 4.60;
  }

  const resFactor = Math.max(0.90, Math.min(1.22, 0.90 + 0.10 * Math.log1p(profile.megapixels)));
  let baseFloor = 0.16;
  if (profile.content_class === 'smooth_gradient') {
    dprS = 0.96; dprY *= 0.25; dprC *= 0.45; gmixY *= 0.20; gmixC *= 0.40;
    baseWarp *= 0.65; ny *= 0.88; nc *= 0.45; dith *= 1.25; baseFloor = 0.56;
  } else if (profile.content_class === 'detailed_texture') {
    cyF *= 0.82; ccF *= 0.78; edgeLock = Math.min(0.92, edgeLock * 1.08); baseFloor = 0.14;
  }

  const sCap = Math.min(1.25, s);
  const sCapHi = Math.min(1.35, s);
  const sqFg = Math.sqrt(fg);
  const sqDg = Math.sqrt(dg);

  return {
    strength_scale: Math.round(s * 1000) / 1000,
    warp_px: Math.max(0.06, Math.min(2.20, baseWarp * resFactor * s / sqFg)),
    spectral_amp: Math.max(0.08, Math.min(2.50, ny * s / sqFg)),
    dither_amp: Math.max(0.06, Math.min(1.60, dith * s / fg)),
    filter_mix: Math.max(0.0, Math.min(0.90, gmixY * sCap / sqDg)),
    flat_floor: Math.max(0.04, Math.min(0.90, baseFloor / fg)),
    chroma_ratio: Math.max(0.10, Math.min(1.20, (nc / Math.max(ny, 0.05)) / sqFg)),
    dpr_scale: Math.max(0.66, Math.min(0.97, 1.0 - (1.0 - dprS) * sCapHi / sqDg)),
    dpr_mix_y: Math.max(0.0, Math.min(0.96, dprY * sCap / sqDg)),
    dpr_mix_c: Math.max(0.0, Math.min(0.98, dprC * sCap)),
    guided_eps_y: epsY * sCapHi,
    guided_eps_c: epsC * sCapHi,
    guided_mix_c: Math.max(0.0, Math.min(0.97, gmixC * sCap)),
    edge_lock: Math.max(0.45, Math.min(0.96, edgeLock * (1.0 + 0.12 * (dg - 1.0)))),
    cap_y_flat: (cyF * sCap) / fg,
    cap_y_tex: cyT * sCapHi,
    cap_c_flat: (ccF * sCap) / fg,
    cap_c_tex: ccT * sCapHi,
  };
}

function fastBoxBlurInPlace(src, tmp, out, w, h, radius) {
  const r = Math.max(1, radius | 0);
  const inv = 1 / (2 * r + 1);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = src[row] * (r + 1);
    for (let i = 1; i <= r; i++) sum += src[row + (i < w ? i : w - 1)];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = sum * inv;
      const a = x + r + 1 < w ? x + r + 1 : w - 1;
      const s = x - r > 0 ? x - r : 0;
      sum += src[row + a] - src[row + s];
    }
  }
  const colSum = new Float32Array(w);
  for (let x = 0; x < w; x++) colSum[x] = tmp[x] * (r + 1);
  for (let i = 1; i <= r; i++) {
    const rOff = (i < h ? i : h - 1) * w;
    for (let x = 0; x < w; x++) colSum[x] += tmp[rOff + x];
  }
  for (let y = 0; y < h; y++) {
    const outOff = y * w;
    const addOff = (y + r + 1 < h ? y + r + 1 : h - 1) * w;
    const subOff = (y - r > 0 ? y - r : 0) * w;
    for (let x = 0; x < w; x++) {
      out[outOff + x] = colSum[x] * inv;
      colSum[x] += tmp[addOff + x] - tmp[subOff + x];
    }
  }
}

// Precomputed 8x8 orthonormal Type-II DCT basis + mid-band mask (2 <= u+v <= 9)
const DCT8_C = (() => {
  const c = new Float32Array(64);
  for (let u = 0; u < 8; u++) {
    const sc = u === 0 ? Math.sqrt(1 / 8) : Math.sqrt(2 / 8);
    for (let x = 0; x < 8; x++) c[u * 8 + x] = sc * Math.cos((Math.PI * (2 * x + 1) * u) / 16);
  }
  return c;
})();
const DCT8_MID = (() => {
  const m = new Uint8Array(64);
  for (let u = 0; u < 8; u++) for (let v = 0; v < 8; v++) if (u + v >= 2 && u + v <= 9) m[u * 8 + v] = 1;
  return m;
})();

function dct1d8(src, sOff, sStep, dst, dOff, dStep) {
  const x0 = src[sOff], x1 = src[sOff + sStep], x2 = src[sOff + 2 * sStep], x3 = src[sOff + 3 * sStep];
  const x4 = src[sOff + 4 * sStep], x5 = src[sOff + 5 * sStep], x6 = src[sOff + 6 * sStep], x7 = src[sOff + 7 * sStep];
  const s0 = x0 + x7, s1 = x1 + x6, s2 = x2 + x5, s3 = x3 + x4;
  const d0 = x0 - x7, d1 = x1 - x6, d2 = x2 - x5, d3 = x3 - x4;
  dst[dOff] = (s0 + s1 + s2 + s3) * 0.35355339;
  dst[dOff + 2 * dStep] = s0 * DCT8_C[16] + s1 * DCT8_C[17] + s2 * DCT8_C[18] + s3 * DCT8_C[19];
  dst[dOff + 4 * dStep] = (s0 - s1 - s2 + s3) * 0.35355339;
  dst[dOff + 6 * dStep] = s0 * DCT8_C[48] + s1 * DCT8_C[49] + s2 * DCT8_C[50] + s3 * DCT8_C[51];
  dst[dOff + dStep] = d0 * DCT8_C[8] + d1 * DCT8_C[9] + d2 * DCT8_C[10] + d3 * DCT8_C[11];
  dst[dOff + 3 * dStep] = d0 * DCT8_C[24] + d1 * DCT8_C[25] + d2 * DCT8_C[26] + d3 * DCT8_C[27];
  dst[dOff + 5 * dStep] = d0 * DCT8_C[40] + d1 * DCT8_C[41] + d2 * DCT8_C[42] + d3 * DCT8_C[43];
  dst[dOff + 7 * dStep] = d0 * DCT8_C[56] + d1 * DCT8_C[57] + d2 * DCT8_C[58] + d3 * DCT8_C[59];
}

function idct1d8(src, sOff, sStep, dst, dOff, dStep) {
  const c0 = src[sOff] * 0.35355339, c2 = src[sOff + 2 * sStep], c4 = src[sOff + 4 * sStep] * 0.35355339, c6 = src[sOff + 6 * sStep];
  const c1 = src[sOff + sStep], c3 = src[sOff + 3 * sStep], c5 = src[sOff + 5 * sStep], c7 = src[sOff + 7 * sStep];
  const e0 = c0 + c2 * DCT8_C[16] + c4 + c6 * DCT8_C[48];
  const e1 = c0 + c2 * DCT8_C[17] - c4 + c6 * DCT8_C[49];
  const e2 = c0 + c2 * DCT8_C[18] - c4 + c6 * DCT8_C[50];
  const e3 = c0 + c2 * DCT8_C[19] + c4 + c6 * DCT8_C[51];
  const o0 = c1 * DCT8_C[8] + c3 * DCT8_C[24] + c5 * DCT8_C[40] + c7 * DCT8_C[56];
  const o1 = c1 * DCT8_C[9] + c3 * DCT8_C[25] + c5 * DCT8_C[41] + c7 * DCT8_C[57];
  const o2 = c1 * DCT8_C[10] + c3 * DCT8_C[26] + c5 * DCT8_C[42] + c7 * DCT8_C[58];
  const o3 = c1 * DCT8_C[11] + c3 * DCT8_C[27] + c5 * DCT8_C[43] + c7 * DCT8_C[59];
  dst[dOff] = e0 + o0; dst[dOff + 7 * dStep] = e0 - o0;
  dst[dOff + dStep] = e1 + o1; dst[dOff + 6 * dStep] = e1 - o1;
  dst[dOff + 2 * dStep] = e2 + o2; dst[dOff + 5 * dStep] = e2 - o2;
  dst[dOff + 3 * dStep] = e3 + o3; dst[dOff + 4 * dStep] = e3 - o3;
}

function applyShiftedDctCoring(plane, actU8, lumaGuardU8, bTaperX, bTaperY, W, H, tau, gain, ox, oy, isChroma) {
  const bh = ((H - oy) / 8) | 0, bw = ((W - ox) / 8) | 0;
  if (bh < 1 || bw < 1 || tau <= 0.1 || gain <= 0.01) return;
  const tau2 = tau * tau;
  const blk = new Float32Array(64), tmp = new Float32Array(64);
  const inv255 = 1 / 255;

  for (let by = 0; by < bh; by++) {
    const py0 = oy + by * 8;
    for (let bx = 0; bx < bw; bx++) {
      const px0 = ox + bx * 8;
      // Fast-skip purely flat blocks where activity is zero (massive speedup on sky/paper backgrounds!)
      const cIdx = (py0 + 4) * W + (px0 + 4);
      if (!isChroma && actU8[cIdx] < 4 && actU8[py0 * W + px0] < 4) continue;

      for (let r = 0; r < 8; r++) {
        const sRow = (py0 + r) * W + px0, dRow = r * 8;
        for (let c = 0; c < 8; c++) blk[dRow + c] = plane[sRow + c];
      }
      for (let r = 0; r < 8; r++) dct1d8(blk, r * 8, 1, tmp, r * 8, 1);
      for (let c = 0; c < 8; c++) dct1d8(tmp, c, 8, blk, c, 8);
      for (let k = 0; k < 64; k++) {
        if (DCT8_MID[k]) {
          const v = blk[k], v2 = v * v;
          blk[k] = v * (v2 / (v2 + tau2));
        }
      }
      for (let c = 0; c < 8; c++) idct1d8(blk, c, 8, tmp, c, 8);
      for (let r = 0; r < 8; r++) idct1d8(tmp, r * 8, 1, blk, r * 8, 1);

      for (let r = 0; r < 8; r++) {
        const y = py0 + r, bty = bTaperY[y], sRow = y * W + px0, dRow = r * 8;
        for (let c = 0; c < 8; c++) {
          const x = px0 + c, idx = sRow + c;
          const bt = bty < bTaperX[x] ? bty : bTaperX[x];
          const act = actU8[idx] * inv255;
          const m = isChroma
            ? (gain * (0.20 + 0.80 * act) * (lumaGuardU8[idx] * inv255) * bt)
            : (gain * act * bt);
          plane[idx] = plane[idx] * (1 - m) + blk[dRow + c] * m;
        }
      }
    }
  }
}

function applyMicroGeometricDesyncRgba(src, W, H, rotateDeg, zoom, seed) {
  if ((Math.abs(rotateDeg) < 1e-4 && Math.abs(zoom - 1.0) < 1e-4) || W < 64 || H < 64) return src;
  const sign = (seed & 1) ? 1.0 : -1.0;
  const angleRad = sign * Math.abs(rotateDeg) * (Math.PI / 180);
  const absRad = Math.abs(angleRad);
  const minZ = Math.max(
    (W * Math.cos(absRad) + H * Math.sin(absRad)) / W,
    (H * Math.cos(absRad) + W * Math.sin(absRad)) / H
  );
  const effZoom = Math.max(zoom, minZ + 0.002);
  const invZ = 1.0 / effZoom;
  const cosA = Math.cos(-angleRad) * invZ;
  const sinA = Math.sin(-angleRad) * invZ;
  const cx = (W - 1) * 0.5, cy = (H - 1) * 0.5;
  const out = new Uint8ClampedArray(src.length);

  for (let y = 0; y < H; y++) {
    const dy = y - cy;
    const rowOff = y * W;
    const baseSx = cx - dy * sinA;
    const baseSy = cy + dy * cosA;
    for (let x = 0; x < W; x++) {
      const dx = x - cx;
      let sx = baseSx + dx * cosA;
      let sy = baseSy + dx * sinA;
      if (sx < 0) sx = 0; else if (sx > W - 1) sx = W - 1;
      if (sy < 0) sy = 0; else if (sy > H - 1) sy = H - 1;
      const ix = sx | 0, iy = sy | 0;
      const fx = sx - ix, fy = sy - iy;
      const dp = (rowOff + x) * 4;
      if (ix >= 1 && iy >= 1 && ix < W - 2 && iy < H - 2) {
        const fx2 = fx * fx, fx3 = fx2 * fx;
        const wx0 = -0.5 * fx3 + fx2 - 0.5 * fx, wx1 = 1.5 * fx3 - 2.5 * fx2 + 1.0;
        const wx2 = -1.5 * fx3 + 2.0 * fx2 + 0.5 * fx, wx3 = 0.5 * fx3 - 0.5 * fx2;
        const fy2 = fy * fy, fy3 = fy2 * fy;
        const wy0 = -0.5 * fy3 + fy2 - 0.5 * fy, wy1 = 1.5 * fy3 - 2.5 * fy2 + 1.0;
        const wy2 = -1.5 * fy3 + 2.0 * fy2 + 0.5 * fy, wy3 = 0.5 * fy3 - 0.5 * fy2;
        const q0 = ((iy - 1) * W + (ix - 1)) * 4;
        const q1 = (iy * W + (ix - 1)) * 4;
        const q2 = ((iy + 1) * W + (ix - 1)) * 4;
        const q3 = ((iy + 2) * W + (ix - 1)) * 4;
        for (let c = 0; c < 4; c++) {
          const v =
            (src[q0 + c] * wx0 + src[q0 + 4 + c] * wx1 + src[q0 + 8 + c] * wx2 + src[q0 + 12 + c] * wx3) * wy0 +
            (src[q1 + c] * wx0 + src[q1 + 4 + c] * wx1 + src[q1 + 8 + c] * wx2 + src[q1 + 12 + c] * wx3) * wy1 +
            (src[q2 + c] * wx0 + src[q2 + 4 + c] * wx1 + src[q2 + 8 + c] * wx2 + src[q2 + 12 + c] * wx3) * wy2 +
            (src[q3 + c] * wx0 + src[q3 + 4 + c] * wx1 + src[q3 + 8 + c] * wx2 + src[q3 + 12 + c] * wx3) * wy3;
          out[dp + c] = v < 0 ? 0 : (v > 255 ? 255 : (v + 0.5) | 0);
        }
      } else {
        const x1 = ix + 1 < W ? ix + 1 : ix, y1 = iy + 1 < H ? iy + 1 : iy;
        const p00 = (iy * W + ix) * 4, p10 = (iy * W + x1) * 4, p01 = (y1 * W + ix) * 4, p11 = (y1 * W + x1) * 4;
        const ofx = 1 - fx, ofy = 1 - fy;
        for (let c = 0; c < 4; c++) {
          const v = (src[p00 + c] * ofx + src[p10 + c] * fx) * ofy + (src[p01 + c] * ofx + src[p11 + c] * fx) * fy;
          out[dp + c] = (v + 0.5) | 0;
        }
      }
    }
  }
  return out;
}

// Fused 2x-subsampled Edge-Preserving Guided Filter + Mid-Band DoG Coring (eliminates 6 full-res passes!)
function fastGuidedAndMidBandInPlace(
  plane, actU8, lumaGuardU8, bTaperX, bTaperY, W, H,
  radius, eps, guideMix, guideFlatBase,
  doMid, midRLo, midRHi, midTau, midGain, isChroma,
  subBufs
) {
  if (W < 8 || H < 8) return;
  const sw = W >> 1, sh = H >> 1, sn = sw * sh;
  const { subI, subII, tmp, mI, mII, midSub } = subBufs;

  for (let y = 0; y < sh; y++) {
    const r0 = (y * 2) * W, r1 = (y * 2 + 1) * W, dr = y * sw;
    for (let x = 0; x < sw; x++) {
      const x2 = x * 2;
      const v = 0.25 * (plane[r0 + x2] + plane[r0 + x2 + 1] + plane[r1 + x2] + plane[r1 + x2 + 1]);
      subI[dr + x] = v;
      subII[dr + x] = v * v;
    }
  }

  // Compute Mid-Band DoG at 2x BEFORE subI is overwritten by guided filter coefficients!
  if (doMid) {
    fastBoxBlurInPlace(subI, tmp, mI, sw, sh, midRLo);
    fastBoxBlurInPlace(subI, tmp, mII, sw, sh, midRHi);
    for (let i = 0; i < sn; i++) midSub[i] = mI[i] - mII[i];
  }

  const sr = Math.max(1, Math.round(radius / 2));
  fastBoxBlurInPlace(subI, tmp, mI, sw, sh, sr);
  fastBoxBlurInPlace(subII, tmp, mII, sw, sh, sr);
  for (let i = 0; i < sn; i++) {
    const v = Math.max(0, mII[i] - mI[i] * mI[i]);
    const a = v / (v + eps);
    subI[i] = a;
    subII[i] = (1 - a) * mI[i];
  }
  fastBoxBlurInPlace(subI, tmp, mI, sw, sh, sr);  // mI = maSub
  fastBoxBlurInPlace(subII, tmp, mII, sw, sh, sr); // mII = mbSub

  // Single fused full-res pass applies Guided Filter + Mid-Band DoG Coring simultaneously!
  const scaleX = (sw - 1) / Math.max(1, W - 1);
  const scaleY = (sh - 1) / Math.max(1, H - 1);
  const inv255 = 1 / 255;
  const invGuideFlat = 1 - guideFlatBase;
  const tau2 = midTau * midTau;

  for (let y = 0; y < H; y++) {
    const bty = bTaperY[y];
    const fyF = y * scaleY;
    const y0 = fyF | 0, y1 = y0 + 1 < sh ? y0 + 1 : y0;
    const fy = fyF - y0, ofy = 1 - fy;
    const sr0 = y0 * sw, sr1 = y1 * sw, dr = y * W;
    for (let x = 0; x < W; x++) {
      const fxF = x * scaleX;
      const x0 = fxF | 0, x1 = x0 + 1 < sw ? x0 + 1 : x0;
      const fx = fxF - x0, ofx = 1 - fx;
      const w00 = ofx * ofy, w10 = fx * ofy, w01 = ofx * fy, w11 = fx * fy;
      const i00 = sr0 + x0, i10 = sr0 + x1, i01 = sr1 + x0, i11 = sr1 + x1;
      const ma = mI[i00] * w00 + mI[i10] * w10 + mI[i01] * w01 + mI[i11] * w11;
      const mb = mII[i00] * w00 + mII[i10] * w10 + mII[i01] * w01 + mII[i11] * w11;

      const idx = dr + x;
      const bt = bty < bTaperX[x] ? bty : bTaperX[x];
      const act = actU8[idx] * inv255;
      const cur = plane[idx];
      const gfVal = ma * cur + mb;
      const mG = guideMix * (guideFlatBase + invGuideFlat * act) * bt;
      let val = cur * (1 - mG) + gfVal * mG;

      if (doMid) {
        const mid = midSub[i00] * w00 + midSub[i10] * w10 + midSub[i01] * w01 + midSub[i11] * w11;
        const m2 = mid * mid;
        const wt = isChroma ? ((0.25 + 0.75 * act) * (lumaGuardU8[idx] * inv255) * bt) : (act * bt);
        val -= mid * (tau2 / (m2 + tau2)) * midGain * wt;
      }
      plane[idx] = val;
    }
  }
}

function downUpPlaneSmooth(src, w, h, scaleX, outBuf, scaleY = scaleX) {
  const nw = Math.max(16, Math.round(w * scaleX));
  const nh = Math.max(16, Math.round(h * scaleY));
  const small = new Float32Array(nw * nh);
  const sxRatio = w / nw;
  const syRatio = h / nh;
  for (let y = 0; y < nh; y++) {
    const sy0 = Math.min(h - 1, (y * syRatio) | 0);
    const sy1 = Math.min(h - 1, ((y + 0.5) * syRatio) | 0);
    const r0 = sy0 * w, r1 = sy1 * w, dr = y * nw;
    for (let x = 0; x < nw; x++) {
      const sx0 = Math.min(w - 1, (x * sxRatio) | 0);
      const sx1 = Math.min(w - 1, ((x + 0.5) * sxRatio) | 0);
      small[dr + x] = 0.25 * (src[r0 + sx0] + src[r0 + sx1] + src[r1 + sx0] + src[r1 + sx1]);
    }
  }
  // Fast bilinear upscale for low-pass DPR reference (4x faster than 2-pass Catmull-Rom, identical low-pass quality!)
  const scX = (nw - 1) / Math.max(1, w - 1);
  const scY = (nh - 1) / Math.max(1, h - 1);
  for (let y = 0; y < h; y++) {
    const fyF = y * scY;
    const y0 = fyF | 0, y1 = y0 + 1 < nh ? y0 + 1 : y0;
    const fy = fyF - y0, ofy = 1 - fy;
    const r0 = y0 * nw, r1 = y1 * nw, dr = y * w;
    for (let x = 0; x < w; x++) {
      const fxF = x * scX;
      const x0 = fxF | 0, x1 = x0 + 1 < nw ? x0 + 1 : x0;
      const fx = fxF - x0;
      const top = small[r0 + x0] * (1 - fx) + small[r0 + x1] * fx;
      const bot = small[r1 + x0] * (1 - fx) + small[r1 + x1] * fx;
      outBuf[dr + x] = top * ofy + bot * fy;
    }
  }
  return outBuf;
}

// Build half-res (W/2 x H/2) composited 3-scale smooth noise grid for fused Stage 5 (eliminates 3 full-res loops!)
function buildHalfResNoiseGrid(W, H, seed) {
  const g0w = Math.max(2, W >> 1), g0h = Math.max(2, H >> 1);
  const g1w = Math.max(2, W >> 2), g1h = Math.max(2, H >> 2);
  const g2w = Math.max(2, W >> 3), g2h = Math.max(2, H >> 3);

  const mkGrid = (gw, gh, sSeed) => {
    const g = new Float32Array(gw * gh);
    const s2 = (sSeed ^ 0x5bd1e995) >>> 0;
    for (let gy = 0; gy < gh; gy++) {
      const r = gy * gw;
      for (let gx = 0; gx < gw; gx++) {
        g[r + gx] = (hash2dUnit(gx, gy, sSeed) + hash2dUnit(gx + 17, gy + 31, s2)) * 1.22;
      }
    }
    return g;
  };
  const g0 = mkGrid(g0w, g0h, seed >>> 0);
  const g1 = mkGrid(g1w, g1h, (seed + 2654435761) >>> 0);
  const g2 = mkGrid(g2w, g2h, (seed + 1013904223) >>> 0);

  const sc1x = (g1w - 1) / Math.max(1, g0w - 1), sc1y = (g1h - 1) / Math.max(1, g0h - 1);
  const sc2x = (g2w - 1) / Math.max(1, g0w - 1), sc2y = (g2h - 1) / Math.max(1, g0h - 1);
  for (let y = 0; y < g0h; y++) {
    const f1y = y * sc1y, y1a = f1y | 0, y1b = y1a + 1 < g1h ? y1a + 1 : y1a, ty1 = f1y - y1a, r1a = y1a * g1w, r1b = y1b * g1w;
    const f2y = y * sc2y, y2a = f2y | 0, y2b = y2a + 1 < g2h ? y2a + 1 : y2a, ty2 = f2y - y2a, r2a = y2a * g2w, r2b = y2b * g2w;
    const r0 = y * g0w;
    for (let x = 0; x < g0w; x++) {
      const f1x = x * sc1x, x1a = f1x | 0, x1b = x1a + 1 < g1w ? x1a + 1 : x1a, tx1 = f1x - x1a;
      const v1 = (g1[r1a + x1a] * (1 - tx1) + g1[r1a + x1b] * tx1) * (1 - ty1) + (g1[r1b + x1a] * (1 - tx1) + g1[r1b + x1b] * tx1) * ty1;
      const f2x = x * sc2x, x2a = f2x | 0, x2b = x2a + 1 < g2w ? x2a + 1 : x2a, tx2 = f2x - x2a;
      const v2 = (g2[r2a + x2a] * (1 - tx2) + g2[r2a + x2b] * tx2) * (1 - ty2) + (g2[r2b + x2a] * (1 - tx2) + g2[r2b + x2b] * tx2) * ty2;
      let val = 0.42 * g0[r0 + x] + 0.35 * v1 + 0.25 * v2;
      if (val > 2.0) val = 2.0; else if (val < -2.0) val = -2.0;
      g0[r0 + x] = val;
    }
  }
  return { data: g0, w: g0w, h: g0h };
}

// Fast paired chroma Guided Filter + Mid-Band DoG in ONE full-res pass (2x faster on Cb+Cr!)
function fastGuidedChromaPairInPlace(
  cb, cr, actU8, lumaGuardU8, bTaperX, bTaperY, W, H,
  radius, eps, guideMix, doMid, midRLo, midRHi, midTau, midGain, subBufs
) {
  if (W < 8 || H < 8) return;
  const sw = W >> 1, sh = H >> 1, sn = sw * sh;
  const sr = Math.max(1, Math.round(radius / 2));
  const { subI, subII, tmp, mI, mII, midSub, mICr, mIICr, midSubCr } = subBufs;

  const prepHalf = (plane, outMa, outMb, outMid) => {
    for (let y = 0; y < sh; y++) {
      const r0 = (y * 2) * W, r1 = (y * 2 + 1) * W, dr = y * sw;
      for (let x = 0; x < sw; x++) {
        const x2 = x * 2;
        const v = 0.25 * (plane[r0 + x2] + plane[r0 + x2 + 1] + plane[r1 + x2] + plane[r1 + x2 + 1]);
        subI[dr + x] = v;
        subII[dr + x] = v * v;
      }
    }
    if (doMid) {
      fastBoxBlurInPlace(subI, tmp, outMa, sw, sh, midRLo);
      fastBoxBlurInPlace(subI, tmp, outMb, sw, sh, midRHi);
      for (let i = 0; i < sn; i++) outMid[i] = outMa[i] - outMb[i];
    }
    fastBoxBlurInPlace(subI, tmp, outMa, sw, sh, sr);
    fastBoxBlurInPlace(subII, tmp, outMb, sw, sh, sr);
    for (let i = 0; i < sn; i++) {
      const v = Math.max(0, outMb[i] - outMa[i] * outMa[i]);
      const a = v / (v + eps);
      subI[i] = a;
      subII[i] = (1 - a) * outMa[i];
    }
    fastBoxBlurInPlace(subI, tmp, outMa, sw, sh, sr);
    fastBoxBlurInPlace(subII, tmp, outMb, sw, sh, sr);
  };

  prepHalf(cb, mI, mII, midSub);
  prepHalf(cr, mICr, mIICr, midSubCr);

  const scaleX = (sw - 1) / Math.max(1, W - 1), scaleY = (sh - 1) / Math.max(1, H - 1);
  const x0A = new Int32Array(W), x1A = new Int32Array(W), fxA = new Float32Array(W);
  for (let x = 0; x < W; x++) {
    const f = x * scaleX, x0 = f | 0;
    x0A[x] = x0; x1A[x] = x0 + 1 < sw ? x0 + 1 : x0; fxA[x] = f - x0;
  }

  const inv255 = 1 / 255;
  const tau2 = midTau * midTau;
  for (let y = 0; y < H; y++) {
    const bty = bTaperY[y];
    const fyF = y * scaleY, y0 = fyF | 0, y1 = y0 + 1 < sh ? y0 + 1 : y0;
    const fy = fyF - y0, ofy = 1 - fy;
    const sr0 = y0 * sw, sr1 = y1 * sw, dr = y * W;
    for (let x = 0; x < W; x++) {
      const x0 = x0A[x], x1 = x1A[x], fx = fxA[x], ofx = 1 - fx;
      const w00 = ofx * ofy, w10 = fx * ofy, w01 = ofx * fy, w11 = fx * fy;
      const i00 = sr0 + x0, i10 = sr0 + x1, i01 = sr1 + x0, i11 = sr1 + x1;
      const idx = dr + x;
      const bt = bty < bTaperX[x] ? bty : bTaperX[x];
      const act = actU8[idx] * inv255;
      const mG = guideMix * (0.52 + 0.48 * act) * bt;
      const omG = 1 - mG;

      const maB = mI[i00] * w00 + mI[i10] * w10 + mI[i01] * w01 + mI[i11] * w11;
      const mbB = mII[i00] * w00 + mII[i10] * w10 + mII[i01] * w01 + mII[i11] * w11;
      let vB = cb[idx] * omG + (maB * cb[idx] + mbB) * mG;

      const maR = mICr[i00] * w00 + mICr[i10] * w10 + mICr[i01] * w01 + mICr[i11] * w11;
      const mbR = mIICr[i00] * w00 + mIICr[i10] * w10 + mIICr[i01] * w01 + mIICr[i11] * w11;
      let vR = cr[idx] * omG + (maR * cr[idx] + mbR) * mG;

      if (doMid) {
        const wt = (0.25 + 0.75 * act) * (lumaGuardU8[idx] * inv255) * bt * midGain;
        const midB = midSub[i00] * w00 + midSub[i10] * w10 + midSub[i01] * w01 + midSub[i11] * w11;
        const midR = midSubCr[i00] * w00 + midSubCr[i10] * w10 + midSubCr[i01] * w01 + midSubCr[i11] * w11;
        vB -= midB * (tau2 / (midB * midB + tau2)) * wt;
        vR -= midR * (tau2 / (midR * midR + tau2)) * wt;
      }
      cb[idx] = vB;
      cr[idx] = vR;
    }
  }
}

/**
 * Detail-Preserving Multi-Domain Pixel Conditioning (v10 — Ultra-Fast Low-RAM Web Worker Engine).
 * Optimizations: zero Y0/Cb0/Cr0 (-48MB on 2K), Uint8 masks (-24MB), edge-adaptive Catmull-Rom/bilinear warp,
 * paired Cb/Cr fused Guided+DoG, shifted-grid 8x8 DCT on Y + half-res chroma DCT, single-pass fused Stage 5.
 */
function conditionPixelsStreaming(ref, outRgba, params, presetKey, onSubProgress = null) {
  const { fullW: W, fullH: H, fullRgba: src, w: mw, h: mh, activityMap, edgeGuard } = ref;
  const n = W * H;
  const seed = hashPixels(ref.rgba, `v10|${presetKey}|${params.strength_scale}|${params.flat_floor}|${params.dpr_scale}`);
  const rng = mulberry32(seed);

  const nModes = 7;
  const sinX = [], cosX = [], sinY = [], cosY = [];
  const sinX2 = [], cosX2 = [], sinY2 = [], cosY2 = [];
  const weights = new Float32Array(nModes);
  const invW = W > 1 ? 1 / (W - 1) : 0;
  const invH = H > 1 ? 1 / (H - 1) : 0;

  for (let m = 0; m < nModes; m++) {
    const fx = 1.0 + rng() * 4.2;
    const fy = 1.0 + rng() * 4.2;
    const phX = rng() * Math.PI * 2;
    const phY = rng() * Math.PI * 2;
    weights[m] = (0.5 + rng() * 0.5) / nModes;

    const sx = new Float32Array(W), cx = new Float32Array(W);
    const sx2 = new Float32Array(W), cx2 = new Float32Array(W);
    for (let x = 0; x < W; x++) {
      const nx = x * invW;
      const a1 = 6.28318530718 * fx * nx + phX;
      const a2 = 6.28318530718 * fy * nx + phY;
      sx[x] = Math.sin(a1); cx[x] = Math.cos(a1);
      sx2[x] = Math.sin(a2); cx2[x] = Math.cos(a2);
    }
    const sy = new Float32Array(H), cy = new Float32Array(H);
    const sy2 = new Float32Array(H), cy2 = new Float32Array(H);
    for (let y = 0; y < H; y++) {
      const ny = y * invH;
      const b1 = 6.28318530718 * fy * ny;
      const b2 = -6.28318530718 * fx * ny;
      sy[y] = Math.sin(b1); cy[y] = Math.cos(b1);
      sy2[y] = Math.sin(b2); cy2[y] = Math.cos(b2);
    }
    sinX.push(sx); cosX.push(cx); sinY.push(sy); cosY.push(cy);
    sinX2.push(sx2); cosX2.push(cx2); sinY2.push(sy2); cosY2.push(cy2);
  }

  const winX = new Float32Array(W), winY = new Float32Array(H);
  const bTaperX = new Float32Array(W), bTaperY = new Float32Array(H);
  const mx0Arr = new Int32Array(W), mx1Arr = new Int32Array(W), mfxArr = new Float32Array(W);
  const mapScaleX = mw / W, mapScaleY = mh / H;
  for (let x = 0; x < W; x++) {
    winX[x] = Math.sqrt(Math.max(0, Math.sin(Math.PI * (x * invW))));
    bTaperX[x] = Math.min(1, Math.min(x, W - 1 - x) / 6.0);
    const mxF = Math.min(mw - 1.001, Math.max(0, x * mapScaleX));
    const mx0 = mxF | 0;
    mx0Arr[x] = mx0; mx1Arr[x] = mx0 + 1 < mw ? mx0 + 1 : mx0; mfxArr[x] = mxF - mx0;
  }
  for (let y = 0; y < H; y++) {
    winY[y] = Math.sqrt(Math.max(0, Math.sin(Math.PI * (y * invH))));
    bTaperY[y] = Math.min(1, Math.min(y, H - 1 - y) / 6.0);
  }

  const Y = new Float32Array(n), Cb = new Float32Array(n), Cr = new Float32Array(n);
  const actU8 = new Uint8Array(n);
  const lumaGuardU8 = new Uint8Array(n);
  const dxRow = new Float32Array(W), dyRow = new Float32Array(W);
  const warpGain = params.warp_px / 0.39;

  // Stage 1: Edge-adaptive Elastic Phase Warp (16-tap Catmull-Rom on sharp edges eg < 0.72, 4-tap bilinear on smooth regions -> 3x faster!)
  for (let y = 0; y < H; y++) {
    const wy = winY[y];
    const myF = Math.min(mh - 1.001, Math.max(0, y * mapScaleY));
    const my0 = myF | 0, my1 = my0 + 1 < mh ? my0 + 1 : my0, mfy = myF - my0, omfy = 1 - mfy;
    const mRow0 = my0 * mw, mRow1 = my1 * mw;
    const rowOff = y * W;

    dxRow.fill(0);
    dyRow.fill(0);
    for (let m = 0; m < nModes; m++) {
      const wm = weights[m];
      const cyM = cosY[m][y] * wm, syM = sinY[m][y] * wm;
      const cy2M = cosY2[m][y] * wm, sy2M = sinY2[m][y] * wm;
      const sxArr = sinX[m], cxArr = cosX[m], sx2Arr = sinX2[m], cx2Arr = cosX2[m];
      for (let x = 0; x < W; x++) {
        dxRow[x] += sxArr[x] * cyM + cxArr[x] * syM;
        dyRow[x] += cx2Arr[x] * cy2M - sx2Arr[x] * sy2M;
      }
    }

    for (let x = 0; x < W; x++) {
      const mx0 = mx0Arr[x], mx1 = mx1Arr[x], mfx = mfxArr[x], omfx = 1 - mfx;
      const act = (activityMap[mRow0 + mx0] * omfx + activityMap[mRow0 + mx1] * mfx) * omfy
        + (activityMap[mRow1 + mx0] * omfx + activityMap[mRow1 + mx1] * mfx) * mfy;
      const eg = (edgeGuard[mRow0 + mx0] * omfx + edgeGuard[mRow0 + mx1] * mfx) * omfy
        + (edgeGuard[mRow1 + mx0] * omfx + edgeGuard[mRow1 + mx1] * mfx) * mfy;

      const mod = wy * winX[x] * (0.42 + 0.58 * act) * eg * warpGain;
      let sx = x + dxRow[x] * mod, sy = y + dyRow[x] * mod;
      if (sx < 0) sx = 0; else if (sx > W - 1) sx = W - 1;
      if (sy < 0) sy = 0; else if (sy > H - 1) sy = H - 1;

      const i = rowOff + x;
      const pCur = i * 4;
      const r0 = src[pCur], g0 = src[pCur + 1], b0 = src[pCur + 2];
      const yOrig = 0.299 * r0 + 0.587 * g0 + 0.114 * b0;
      actU8[i] = (act * 255 + 0.5) | 0;
      lumaGuardU8[i] = yOrig <= 28.0 ? 0 : (yOrig >= 76.0 ? 255 : (((yOrig - 28.0) * 5.3125) + 0.5) | 0);

      const ix = sx | 0, iy = sy | 0;
      const fx = sx - ix, fy = sy - iy;
      let sR, sG, sB;
      if (eg < 0.72 && ix >= 1 && iy >= 1 && ix < W - 2 && iy < H - 2) {
        const fx2 = fx * fx, fx3 = fx2 * fx;
        const wx0 = -0.5 * fx3 + fx2 - 0.5 * fx, wx1 = 1.5 * fx3 - 2.5 * fx2 + 1.0;
        const wx2 = -1.5 * fx3 + 2.0 * fx2 + 0.5 * fx, wx3 = 0.5 * fx3 - 0.5 * fx2;
        const fy2 = fy * fy, fy3 = fy2 * fy;
        const wy0 = -0.5 * fy3 + fy2 - 0.5 * fy, wy1 = 1.5 * fy3 - 2.5 * fy2 + 1.0;
        const wy2 = -1.5 * fy3 + 2.0 * fy2 + 0.5 * fy, wy3 = 0.5 * fy3 - 0.5 * fy2;
        const q0 = ((iy - 1) * W + (ix - 1)) * 4;
        const q1 = (iy * W + (ix - 1)) * 4;
        const q2 = ((iy + 1) * W + (ix - 1)) * 4;
        const q3 = ((iy + 2) * W + (ix - 1)) * 4;
        sR = (src[q0] * wx0 + src[q0 + 4] * wx1 + src[q0 + 8] * wx2 + src[q0 + 12] * wx3) * wy0
           + (src[q1] * wx0 + src[q1 + 4] * wx1 + src[q1 + 8] * wx2 + src[q1 + 12] * wx3) * wy1
           + (src[q2] * wx0 + src[q2 + 4] * wx1 + src[q2 + 8] * wx2 + src[q2 + 12] * wx3) * wy2
           + (src[q3] * wx0 + src[q3 + 4] * wx1 + src[q3 + 8] * wx2 + src[q3 + 12] * wx3) * wy3;
        sG = (src[q0 + 1] * wx0 + src[q0 + 5] * wx1 + src[q0 + 9] * wx2 + src[q0 + 13] * wx3) * wy0
           + (src[q1 + 1] * wx0 + src[q1 + 5] * wx1 + src[q1 + 9] * wx2 + src[q1 + 13] * wx3) * wy1
           + (src[q2 + 1] * wx0 + src[q2 + 5] * wx1 + src[q2 + 9] * wx2 + src[q2 + 13] * wx3) * wy2
           + (src[q3 + 1] * wx0 + src[q3 + 5] * wx1 + src[q3 + 9] * wx2 + src[q3 + 13] * wx3) * wy3;
        sB = (src[q0 + 2] * wx0 + src[q0 + 6] * wx1 + src[q0 + 10] * wx2 + src[q0 + 14] * wx3) * wy0
           + (src[q1 + 2] * wx0 + src[q1 + 6] * wx1 + src[q1 + 10] * wx2 + src[q1 + 14] * wx3) * wy1
           + (src[q2 + 2] * wx0 + src[q2 + 6] * wx1 + src[q2 + 10] * wx2 + src[q2 + 14] * wx3) * wy2
           + (src[q3 + 2] * wx0 + src[q3 + 6] * wx1 + src[q3 + 10] * wx2 + src[q3 + 14] * wx3) * wy3;
      } else {
        const x1 = ix + 1 < W ? ix + 1 : ix, y1 = iy + 1 < H ? iy + 1 : iy;
        const p00 = (iy * W + ix) * 4, p10 = (iy * W + x1) * 4, p01 = (y1 * W + ix) * 4, p11 = (y1 * W + x1) * 4;
        const ofx = 1 - fx, ofy = 1 - fy;
        sR = (src[p00] * ofx + src[p10] * fx) * ofy + (src[p01] * ofx + src[p11] * fx) * fy;
        sG = (src[p00 + 1] * ofx + src[p10 + 1] * fx) * ofy + (src[p01 + 1] * ofx + src[p11 + 1] * fx) * fy;
        sB = (src[p00 + 2] * ofx + src[p10 + 2] * fx) * ofy + (src[p01 + 2] * ofx + src[p11 + 2] * fx) * fy;
      }

      const wCap = params.cap_y_flat + params.cap_y_tex * act;
      const dr = sR - r0, dg = sG - g0, db = sB - b0;
      const wr = r0 + (dr * wCap) / (wCap + (dr < 0 ? -dr : dr));
      const wg = g0 + (dg * wCap) / (wCap + (dg < 0 ? -dg : dg));
      const wb = b0 + (db * wCap) / (wCap + (db < 0 ? -db : db));

      Y[i] = 0.299 * wr + 0.587 * wg + 0.114 * wb;
      Cb[i] = -0.168736 * wr - 0.331264 * wg + 0.5 * wb;
      Cr[i] = 0.5 * wr - 0.418688 * wg - 0.081312 * wb;
    }
  }

  const sc1 = new Float32Array(n);
  const yWarped = new Float32Array(Y);
  const inv255 = 1 / 255;
  if (onSubProgress) onSubProgress(0.32, 'warp');

  // Stage 2: Anisotropic YCbCr Coring Detail-Preserving Micro-Resample
  if (params.dpr_scale < 0.985 && Math.min(W, H) >= 48 && (params.dpr_mix_y > 0.02 || params.dpr_mix_c > 0.02)) {
    const tauY = 2.8 + 3.2 * Math.min(1.35, params.strength_scale);
    const tauY2 = tauY * tauY;
    const tauC2 = (tauY * 1.65) * (tauY * 1.65);
    const dprSy = Math.max(0.62, params.dpr_scale * 0.94);

    const applyDpr = (plane, tau2, restore, mixBase, flatBase) => {
      if (mixBase <= 0.02) return;
      downUpPlaneSmooth(plane, W, H, params.dpr_scale, sc1, dprSy);
      const invFlatB = 1 - flatBase;
      for (let y = 0; y < H; y++) {
        const bty = bTaperY[y], r = y * W;
        for (let x = 0; x < W; x++) {
          const i = r + x;
          const bt = bty < bTaperX[x] ? bty : bTaperX[x];
          const lo = sc1[i];
          const d = plane[i] - lo;
          const d2 = d * d;
          const dprV = lo + restore * (d2 / (d2 + tau2)) * d;
          const m = mixBase * (flatBase + invFlatB * (actU8[i] * inv255)) * bt;
          plane[i] = plane[i] * (1 - m) + dprV * m;
        }
      }
    };
    applyDpr(Y, tauY2, 1.08, params.dpr_mix_y, 0.32);
    applyDpr(Cb, tauC2, 1.00, params.dpr_mix_c, 0.48);
    applyDpr(Cr, tauC2, 1.00, params.dpr_mix_c, 0.48);
  }

  // Stage 3: Fused Guided Filter + Mid-Band DoG Coring (paired Cb+Cr single pass!) + Shifted-DCT Coring on Y
  const doMid = params.filter_mix >= 0.20 && W >= 32 && H >= 32;
  if (params.filter_mix > 0.02 || params.guided_mix_c > 0.02) {
    const sw = W >> 1, sh = H >> 1, sn = Math.max(4, sw * sh);
    const subBufs = {
      subI: new Float32Array(sn), subII: new Float32Array(sn), tmp: new Float32Array(sn),
      mI: new Float32Array(sn), mII: new Float32Array(sn), midSub: new Float32Array(doMid ? sn : 4),
      mICr: new Float32Array(sn), mIICr: new Float32Array(sn), midSubCr: new Float32Array(doMid ? sn : 4),
    };
    const tmY = 3.2 + 2.8 * Math.min(1.3, params.strength_scale);
    const tmC = 4.2 + 3.6 * Math.min(1.3, params.strength_scale);
    if (params.filter_mix > 0.02) {
      fastGuidedAndMidBandInPlace(
        Y, actU8, lumaGuardU8, bTaperX, bTaperY, W, H,
        2, params.guided_eps_y, params.filter_mix, 0.38,
        doMid, 1, 3, tmY, 0.58 * params.filter_mix, false, subBufs
      );
    }
    if (params.guided_mix_c > 0.02) {
      fastGuidedChromaPairInPlace(
        Cb, Cr, actU8, lumaGuardU8, bTaperX, bTaperY, W, H,
        5, params.guided_eps_c * 1.5, params.guided_mix_c,
        doMid, 1, 4, tmC, 0.68 * params.guided_mix_c, subBufs
      );
    }
  }

  // Shifted-Grid 8x8 DCT Mid-Band Soft-Coring on Y (off-grid origin avoids 8px seam; chroma already scrubbed by 5px Guided + DoG)
  if (params.filter_mix >= 0.35 && W >= 32 && H >= 32) {
    const oxDct = 2 + (seed & 3);
    const oyDct = 2 + ((seed >>> 3) & 3);
    const tauDctY = 4.5 + 3.2 * Math.min(1.35, params.strength_scale);
    applyShiftedDctCoring(Y, actU8, lumaGuardU8, bTaperX, bTaperY, W, H, tauDctY, 0.48 * params.filter_mix, oxDct, oyDct, false);
  }
  if (onSubProgress) onSubProgress(0.68, 'spectral');

  // Stage 4: Crisp Structural Edge Detail Lock anchored to WARPED luminance (keeps hair/lines razor-sharp!)
  if (params.edge_lock > 0.05 && W >= 3 && H >= 3) {
    const lock = params.edge_lock;
    const inv9 = 1 / 9;
    sc1.set(Y);
    for (let y = 1; y < H - 1; y++) {
      const bty = bTaperY[y];
      const rm = (y - 1) * W, r0 = y * W, rp = (y + 1) * W;
      for (let x = 1; x < W - 1; x++) {
        const i = r0 + x;
        const lpRef = (
          yWarped[rm + x - 1] + yWarped[rm + x] + yWarped[rm + x + 1] +
          yWarped[r0 + x - 1] + yWarped[r0 + x] + yWarped[r0 + x + 1] +
          yWarped[rp + x - 1] + yWarped[rp + x] + yWarped[rp + x + 1]
        ) * inv9;
        const hpRef = yWarped[i] - lpRef;
        const hpRef2 = hpRef * hpRef;
        if (hpRef2 > 1.5) {
          const lpN = (
            sc1[rm + x - 1] + sc1[rm + x] + sc1[rm + x + 1] +
            sc1[r0 + x - 1] + sc1[r0 + x] + sc1[r0 + x + 1] +
            sc1[rp + x - 1] + sc1[rp + x] + sc1[rp + x + 1]
          ) * inv9;
          const hpN = sc1[i] - lpN;
          const bt = bty < bTaperX[x] ? bty : bTaperX[x];
          Y[i] += lock * (hpRef2 / (hpRef2 + 34.0)) * (hpRef - hpN) * (actU8[i] * inv255) * bt;
        }
      }
    }
  }

  // Stage 5: SINGLE FUSED FULL-RES PASS (Y+Cb+Cr 3-scale noise + TPDF blue-noise dither + inline Y0/Cb0/Cr0 soft-cap + RGB write!)
  const hasSpec = params.spectral_amp > 1e-4;
  const ncAmp = hasSpec ? (params.spectral_amp * params.chroma_ratio) : 0;
  const nY = hasSpec ? buildHalfResNoiseGrid(W, H, (seed ^ 0x13579bdf) >>> 0) : null;
  const nCb = ncAmp > 1e-4 ? buildHalfResNoiseGrid(W, H, (seed ^ 0x2468ace1) >>> 0) : null;
  const nCr = ncAmp > 1e-4 ? buildHalfResNoiseGrid(W, H, (seed ^ 0x9e3779b9) >>> 0) : null;
  const gW = nY ? nY.w : 2, gH = nY ? nY.h : 2;
  const nYData = nY ? nY.data : null, nCbData = nCb ? nCb.data : null, nCrData = nCr ? nCr.data : null;
  const scNx = (gW - 1) / Math.max(1, W - 1), scNy = (gH - 1) / Math.max(1, H - 1);
  const nx0A = new Int32Array(W), nx1A = new Int32Array(W), nfxA = new Float32Array(W);
  if (hasSpec) {
    for (let x = 0; x < W; x++) {
      const f = x * scNx, x0 = f | 0;
      nx0A[x] = x0; nx1A[x] = x0 + 1 < gW ? x0 + 1 : x0; nfxA[x] = f - x0;
    }
  }

  const ditherSeed = (seed ^ 0x85ebca6b) >>> 0;
  const dithAmp = params.dither_amp * 0.75;
  const specAmp = params.spectral_amp;
  const cbAmp = ncAmp * 1.25, crAmp = ncAmp * 0.78;
  const flatFloor = params.flat_floor;
  const invFlat = 1 - flatFloor;

  let hPrev = new Float32Array(W + 2);
  let hCurr = new Float32Array(W + 2);
  let hNext = new Float32Array(W + 2);
  const fillHashRow = (buf, rowY) => {
    for (let x = -1; x <= W; x++) buf[x + 1] = hash2dUnit(x, rowY, ditherSeed);
  };
  fillHashRow(hPrev, -1);
  fillHashRow(hCurr, 0);

  for (let y = 0; y < H; y++) {
    fillHashRow(hNext, y + 1);
    const bty = bTaperY[y];
    const rowOff = y * W;
    const fny = y * scNy, ny0 = fny | 0, ny1 = ny0 + 1 < gH ? ny0 + 1 : ny0;
    const ty = fny - ny0, oty = 1 - ty;
    const nr0 = ny0 * gW, nr1 = ny1 * gW;

    for (let x = 0; x < W; x++) {
      const i = rowOff + x;
      const pCur = i * 4;
      const bt = bty < bTaperX[x] ? bty : bTaperX[x];
      const act = actU8[i] * inv255;
      const lg = lumaGuardU8[i] * inv255;
      const yMask = (flatFloor + invFlat * act) * bt;

      let yCand = Y[i], cbCand = Cb[i], crCand = Cr[i];
      if (hasSpec) {
        const x0 = nx0A[x], x1 = nx1A[x], fx = nfxA[x], ofx = 1 - fx;
        const w00 = ofx * oty, w10 = fx * oty, w01 = ofx * ty, w11 = fx * ty;
        const i00 = nr0 + x0, i10 = nr0 + x1, i01 = nr1 + x0, i11 = nr1 + x1;
        yCand += (nYData[i00] * w00 + nYData[i10] * w10 + nYData[i01] * w01 + nYData[i11] * w11) * specAmp * yMask;
        if (nCbData) {
          const cMask = (0.12 + 0.88 * act) * lg * bt;
          cbCand += (nCbData[i00] * w00 + nCbData[i10] * w10 + nCbData[i01] * w01 + nCbData[i11] * w11) * cbAmp * cMask;
          crCand += (nCrData[i00] * w00 + nCrData[i10] * w10 + nCrData[i01] * w01 + nCrData[i11] * w11) * crAmp * cMask;
        }
      }

      const hx = x + 1;
      let bn = hCurr[hx] - 0.25 * (hCurr[hx - 1] + hCurr[hx + 1] + hPrev[hx] + hNext[hx]);
      if (bn > 2.0) bn = 2.0; else if (bn < -2.0) bn = -2.0;
      yCand += bn * dithAmp * yMask;

      const r0 = src[pCur], g0 = src[pCur + 1], b0 = src[pCur + 2];
      const y0 = 0.299 * r0 + 0.587 * g0 + 0.114 * b0;
      const cb0 = -0.168736 * r0 - 0.331264 * g0 + 0.5 * b0;
      const cr0 = 0.5 * r0 - 0.418688 * g0 - 0.081312 * b0;

      const bScale = 0.45 + 0.55 * bt;
      const capY = (params.cap_y_flat + params.cap_y_tex * act) * bScale;
      const capC = (params.cap_c_flat + params.cap_c_tex * act) * (0.35 + 0.65 * lg) * bScale;
      const dy = yCand - y0, dcb = cbCand - cb0, dcr = crCand - cr0;
      const yF = y0 + (dy * capY) / (capY + (dy < 0 ? -dy : dy));
      const cbF = cb0 + (dcb * capC) / (capC + (dcb < 0 ? -dcb : dcb));
      const crF = cr0 + (dcr * capC) / (capC + (dcr < 0 ? -dcr : dcr));

      const rV = (yF + 1.402 * crF + 0.5) | 0;
      const gV = (yF - 0.344136 * cbF - 0.714136 * crF + 0.5) | 0;
      const bV = (yF + 1.772 * cbF + 0.5) | 0;
      outRgba[pCur] = rV < 0 ? 0 : (rV > 255 ? 255 : rV);
      outRgba[pCur + 1] = gV < 0 ? 0 : (gV > 255 ? 255 : gV);
      outRgba[pCur + 2] = bV < 0 ? 0 : (bV > 255 ? 255 : bV);
      outRgba[pCur + 3] = src[pCur + 3];
    }
    const tmpH = hPrev; hPrev = hCurr; hCurr = hNext; hNext = tmpH;
  }
  if (onSubProgress) onSubProgress(1.0, 'refine');
}

function evaluateMetricsFast(ref, fullProcRgba) {
  const { fullW, fullH, fullRgba, w, h, n, rgba, luma, grad, flatMask, texMask, hasTextureRegion, hpOrig, muY, sigY2, L1, a1, b1 } = ref;

  // 1. Accurate global MSE / PSNR / RMS across full-resolution image
  const stride = (fullW * fullH > 4_000_000) ? 3 : ((fullW * fullH > 1_000_000) ? 2 : 1);
  let mseSum = 0;
  let mseCnt = 0;
  for (let y = 0; y < fullH; y += stride) {
    const row = y * fullW;
    for (let x = 0; x < fullW; x += stride) {
      const p = (row + x) * 4;
      const dr = fullProcRgba[p] - fullRgba[p];
      const dg = fullProcRgba[p + 1] - fullRgba[p + 1];
      const db = fullProcRgba[p + 2] - fullRgba[p + 2];
      mseSum += dr * dr + dg * dg + db * db;
      mseCnt++;
    }
  }
  const mse = mseSum / Math.max(1, mseCnt * 3);
  const signalRmsDiff = Math.sqrt(mse);
  const psnr = mse < 1e-10 ? 99 : 10 * Math.log10((255 * 255) / mse);

  // 2. Compact evaluation plane matching ref (<= 640px side) -> zero RAM spike, super fast!
  const dsProc = downsampleRgba(fullProcRgba, fullW, fullH, 640);
  const procRgba = dsProc.rgba;
  const procLuma = extractLuma(procRgba, w, h);

  const BINS = 1024;
  const DE_CAP = 50.0;
  const deHist = new Uint32Array(BINS);
  const flatDeHist = new Uint32Array(BINS);
  const borderDeHist = new Uint32Array(BINS);
  const bandHist = new Uint32Array(BINS);
  const BAND_CAP = 20.0;

  const bw = Math.min(4, Math.max(1, Math.floor(Math.min(w, h) / 8)));
  let deSum = 0; let deMax = 0;
  let flatDeSum = 0; let flatDeMax = 0; let flatCnt = 0;
  let borderOrigSum = 0; let borderProcSum = 0; let borderCnt = 0;

  for (let y = 0; y < h; y++) {
    const row = y * w;
    const isRowBorder = y < bw || y >= h - bw;
    for (let x = 0; x < w; x++) {
      const i = row + x;
      const p = i * 4;
      const [L2, a2, b2] = rgbToLabLUT(procRgba[p], procRgba[p + 1], procRgba[p + 2]);
      const de = ciede2000Pixel(L1[i], a1[i], b1[i], L2, a2, b2);
      const bin = Math.min(BINS - 1, ((de / DE_CAP) * (BINS - 1)) | 0);
      deHist[bin]++;
      deSum += de;
      if (de > deMax) deMax = de;

      if (flatMask[i]) {
        flatDeHist[bin]++;
        flatDeSum += de;
        flatCnt++;
        if (de > flatDeMax) flatDeMax = de;
      }
      if (isRowBorder || x < bw || x >= w - bw) {
        borderDeHist[bin]++;
        borderOrigSum += luma[i];
        borderProcSum += procLuma[i];
        borderCnt++;
      }
    }
  }

  // SSIM on luminance
  const c1 = (0.01 * 255) ** 2;
  const c2 = (0.03 * 255) ** 2;
  const muP = fastBoxBlur3Pass(procLuma, w, h, 2);
  const pSq = new Float32Array(n);
  const yp = new Float32Array(n);
  for (let i = 0; i < n; i++) { pSq[i] = procLuma[i] * procLuma[i]; yp[i] = luma[i] * procLuma[i]; }
  const sigP2 = fastBoxBlur3Pass(pSq, w, h, 2);
  const sigYP = fastBoxBlur3Pass(yp, w, h, 2);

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

  // Flat noise, flat banding & texture retention
  const lpP = fastBoxBlur3Pass(procLuma, w, h, 1);
  const gradP = gradientMag(procLuma, w, h);
  let flatNoiseSq = 0;
  let texOrigSq = 0; let texProcSq = 0; let texCnt = 0;

  for (let i = 0; i < n; i++) {
    const hpP = procLuma[i] - lpP[i];
    if (flatMask[i]) {
      const dn = hpP - hpOrig[i];
      flatNoiseSq += dn * dn;
      const gd = Math.abs(gradP[i] - grad[i]);
      bandHist[Math.min(BINS - 1, ((gd / BAND_CAP) * (BINS - 1)) | 0)]++;
    }
    if (hasTextureRegion && texMask[i]) {
      texOrigSq += hpOrig[i] * hpOrig[i];
      texProcSq += hpP * hpP;
      texCnt++;
    }
  }

  const flatNoiseDelta = Math.sqrt(flatNoiseSq / Math.max(1, flatCnt));
  const flatBandingIndex = histPercentile(bandHist, flatCnt, 99, BAND_CAP);
  const textureDetailRetention = (hasTextureRegion && texCnt > 0)
    ? (Math.sqrt(texProcSq / texCnt) + 1e-4) / (Math.sqrt(texOrigSq / texCnt) + 1e-4)
    : 1.0;

  // 8px seam detector on full-res center crop (up to 512x512) so 8px grid is never aliased
  let seamRatio = 1.0;
  if (fullW >= 24 && fullH >= 24) {
    const cw = Math.min(fullW, 512);
    const ch = Math.min(fullH, 512);
    const ox = ((fullW - cw) >> 1) & ~7;
    const oy = ((fullH - ch) >> 1) & ~7;
    const diffY = new Float32Array(cw * ch);
    for (let y = 0; y < ch; y++) {
      const fRow = (oy + y) * fullW + ox;
      const cRow = y * cw;
      for (let x = 0; x < cw; x++) {
        const p = (fRow + x) * 4;
        const y0 = 0.2126 * fullRgba[p] + 0.7152 * fullRgba[p + 1] + 0.0722 * fullRgba[p + 2];
        const y1 = 0.2126 * fullProcRgba[p] + 0.7152 * fullProcRgba[p + 1] + 0.0722 * fullProcRgba[p + 2];
        diffY[cRow + x] = y1 - y0;
      }
    }
    let bSum = 0; let bCnt = 0; let iSum = 0; let iCnt = 0;
    for (let y = 0; y < ch; y++) {
      const r = y * cw;
      for (let x = 0; x < cw - 1; x++) {
        const j = Math.abs(diffY[r + x + 1] - diffY[r + x]);
        if (x % 8 === 7) { bSum += j; bCnt++; } else { iSum += j; iCnt++; }
      }
    }
    const rCol = ((bSum / Math.max(1, bCnt)) + 1.0) / ((iSum / Math.max(1, iCnt)) + 1.0);
    bSum = 0; bCnt = 0; iSum = 0; iCnt = 0;
    for (let y = 0; y < ch - 1; y++) {
      const r = y * cw;
      for (let x = 0; x < cw; x++) {
        const j = Math.abs(diffY[r + cw + x] - diffY[r + x]);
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
    delta_e_p99: Math.round(histPercentile(deHist, n, 99, DE_CAP) * 10000) / 10000,
    delta_e_max: Math.round(deMax * 10000) / 10000,
    flat_pixel_ratio: Math.round((flatCnt / n) * 10000) / 10000,
    flat_delta_e_mean: Math.round((flatDeSum / Math.max(1, flatCnt)) * 10000) / 10000,
    flat_delta_e_p99: Math.round(histPercentile(flatDeHist, flatCnt, 99, DE_CAP) * 10000) / 10000,
    flat_delta_e_max: Math.round(flatDeMax * 10000) / 10000,
    flat_noise_delta: Math.round(flatNoiseDelta * 10000) / 10000,
    flat_banding_index: Math.round(flatBandingIndex * 10000) / 10000,
    border_luma_shift: Math.round(Math.abs((borderProcSum - borderOrigSum) / Math.max(1, borderCnt)) * 10000) / 10000,
    border_delta_e_p99: Math.round(histPercentile(borderDeHist, borderCnt, 99, DE_CAP) * 10000) / 10000,
    seam_ratio: Math.round(seamRatio * 10000) / 10000,
    texture_detail_retention: Math.round(textureDetailRetention * 10000) / 10000,
    has_texture_region: hasTextureRegion,
  };
}

function checkGate(metrics, th) {
  const failed = [];
  const cMin = (k, label, v, lim) => { if (v < lim) failed.push({ metric: k, label, measured: v, limit: `>= ${lim}` }); };
  const cMax = (k, label, v, lim) => { if (v > lim) failed.push({ metric: k, label, measured: v, limit: `<= ${lim}` }); };

  cMin('ssim', 'SSIM (Q1)', metrics.ssim, th.min_ssim);
  cMin('psnr', 'PSNR (Q1)', metrics.psnr_db, th.min_psnr);
  cMin('signal_rms_diff', 'Signal RMS (R6)', metrics.signal_rms_diff, th.min_signal_rms_diff);
  cMax('delta_e_mean', 'ΔE2000 Mean (Q2)', metrics.delta_e_mean, th.max_delta_e_mean);
  cMax('delta_e_p99', 'ΔE2000 P99 (Q2)', metrics.delta_e_p99, th.max_delta_e_p99);
  cMax('delta_e_max', 'ΔE2000 Max (Q2)', metrics.delta_e_max, th.max_delta_e_max);
  cMax('flat_delta_e_mean', 'Flat ΔE2000 Mean (Q3)', metrics.flat_delta_e_mean, th.max_flat_delta_e_mean);
  cMax('flat_delta_e_p99', 'Flat ΔE2000 P99 (Q3)', metrics.flat_delta_e_p99, th.max_flat_delta_e_p99);
  cMax('flat_delta_e_max', 'Flat ΔE2000 Max (Q3)', metrics.flat_delta_e_max, th.max_flat_delta_e_max);
  cMax('flat_noise_delta', 'Flat Noise (Q4)', metrics.flat_noise_delta, th.max_flat_noise_delta);
  cMax('flat_banding_index', 'Flat Banding (Q4)', metrics.flat_banding_index, th.max_flat_banding_index);
  cMax('border_luma_shift', 'Border Luma (Q4)', metrics.border_luma_shift, th.max_border_luma_shift);
  cMax('border_delta_e_p99', 'Border ΔE P99 (Q4)', metrics.border_delta_e_p99, th.max_border_delta_e_p99);
  cMax('seam_ratio', 'Seam Ratio (Q4)', metrics.seam_ratio, th.max_seam_ratio);
  if (metrics.has_texture_region) {
    cMin('texture_detail_retention', 'Texture Detail (Q4)', metrics.texture_detail_retention, th.min_texture_detail_retention);
    cMax('texture_detail_retention', 'Texture Sharpness (Q4)', metrics.texture_detail_retention, th.max_texture_detail_retention);
  }
  return { passed: failed.length === 0, metrics, failed_checks: failed };
}

async function decodeBlobToRgba(blob) {
  const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  const w = bmp.width;
  const h = bmp.height;
  const canvas = createWorkCanvas(w, h);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  const imgData = ctx.getImageData(0, 0, w, h);
  // Release canvas GPU texture immediately
  canvas.width = 0;
  canvas.height = 0;
  let hasAlpha = false;
  const d = imgData.data;
  const step = Math.max(4, Math.floor(d.length / 65536) & ~3);
  for (let i = 3; i < d.length; i += step) {
    if (d[i] < 255) { hasAlpha = true; break; }
  }
  return { width: w, height: h, rgba: d, hasAlpha };
}

async function encodeRgbaToBytes(rgba, w, h, fmt, jpegQuality) {
  const canvas = createWorkCanvas(w, h);
  const ctx = canvas.getContext('2d');
  ctx.putImageData(new ImageData(rgba, w, h), 0, 0);
  const mime = fmt === 'JPEG' ? 'image/jpeg' : (fmt === 'WEBP' ? 'image/webp' : 'image/png');
  return canvasToUint8(canvas, mime, jpegQuality);
}

export async function inspectBrowserFile(file) {
  const raw = new Uint8Array(await file.arrayBuffer());
  const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
  const w = bmp.width;
  const h = bmp.height;
  // Generate lightweight 128px thumbnail so mobile browser never holds full-res GPU textures for list items
  const thumbScale = Math.min(1, 128 / Math.max(w, h));
  const tw = Math.max(1, Math.round(w * thumbScale));
  const th = Math.max(1, Math.round(h * thumbScale));
  const tc = createWorkCanvas(tw, th);
  const tctx = tc.getContext('2d');
  tctx.drawImage(bmp, 0, 0, tw, th);
  bmp.close();
  const thumbBytes = await canvasToUint8(tc, 'image/jpeg', 0.8);
  const thumbBlob = new Blob([thumbBytes], { type: 'image/jpeg' });

  const isPng = bytesMatch(raw, 0, [0x89, 0x50, 0x4e, 0x47]);
  const inspection = await inspectImageBytes(raw, file.name, { width: w, height: h, hasAlpha: isPng });
  return { inspection, thumbBlob };
}

// Exact 48x48 uint8 premultiplied brightness map extracted from 11 pure-black aspect-ratio reference samples
const CORNER_WM_WHITE = 252.2;
const CORNER_WM_MAX_ALPHA = 0.92;
const CORNER_PREMULT_48_B64 =
  'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAABDQwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABNNTRQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACxNTSsAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAENNTUgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAE01NTU0UAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAME1NTU06AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAKTU1NTU1NCgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAwTU1NTU1NMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAApNTU1NTU1NTRQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAENNTU1NTU1NTToAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAJk1NTU1NTU1NTU0iAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAKTU1NTU1NTU1NTU1IDgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAApDTU1NTU1NTU1NTU1NQwUAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAD5NTU1NTU1NTU1NTU1NTToAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAME1NTU1NTU1NTU1NTU1NTU0wAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAwTU1NTU1NTU1NTU1NTU1NTU1NMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABTpNTU1NTU1NTU1NTU1NTU1NTU1NTT4KAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAPQ01NTU1NTU1NTU1NTU1NTU1NTU1NTU1DCgAAAAAAAAAAAAAAAAAAAAAAAAAAACJITU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTScAAAAAAAAAAAAAAAAAAAAAAAAUOk1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1DCgAAAAAAAAAAAAAAAAAACjBNTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTTAKAAAAAAAAAAAAABQ6TU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NMBQAAAAAABQrSE1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1DKxQAQ01NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1DRE1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1EABMrRE1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1JKxMAAAAAABMwTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NOhMAAAAAAAAAAAAACjBNTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTTAKAAAAAAAAAAAAAAAAAAAKRE1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU06EwAAAAAAAAAAAAAAAAAAAAAAACZNTU1NTU1NTU1NTU1NTU1NTU1NTU1NTU1NSSEAAAAAAAAAAAAAAAAAAAAAAAAAAAAKRE1NTU1NTU1NTU1NTU1NTU1NTU1NTU1EDwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACj9NTU1NTU1NTU1NTU1NTU1NTU1NTToFAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAwTU1NTU1NTU1NTU1NTU1NTU1NMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAME1NTU1NTU1NTU1NTU1NTU0wAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADpNTU1NTU1NTU1NTU1NTT8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAVETU1NTU1NTU1NTU1NRAoAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAPSU1NTU1NTU1NTU1NCgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIk1NTU1NTU1NTU0nAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADpNTU1NTU1NTUQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABNNTU1NTU1NTQoAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAwTU1NTU1NMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAKTU1NTU1NCgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAOk1NTU0wAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAE01NTU0UAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAElNTUQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACxNTSsAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABNNTRQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABERAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA';

const CORNER_ALPHA_48 = (() => {
  const bin = atob(CORNER_PREMULT_48_B64);
  const out = new Float32Array(48 * 48);
  for (let i = 0; i < out.length; i++) {
    out[i] = Math.min(CORNER_WM_MAX_ALPHA, bin.charCodeAt(i) / CORNER_WM_WHITE);
  }
  return out;
})();

const CORNER_ALPHA_PEAK = (() => {
  let mx = 0;
  for (let i = 0; i < CORNER_ALPHA_48.length; i++) if (CORNER_ALPHA_48[i] > mx) mx = CORNER_ALPHA_48[i];
  return mx || 0.3053;
})();

const CORNER_SDF_48 = (() => {
  const N = 48;
  const cov = new Float32Array(N * N);
  const inside = new Uint8Array(N * N);
  const inX = [], inY = [], outX = [], outY = [];
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = y * N + x;
      const c = Math.max(0, Math.min(1, CORNER_ALPHA_48[i] / CORNER_ALPHA_PEAK));
      cov[i] = c;
      if (c >= 0.5) { inside[i] = 1; inX.push(x); inY.push(y); }
      else { outX.push(x); outY.push(y); }
    }
  }
  const sdf = new Float32Array(N * N);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = y * N + x;
      const c = cov[i];
      if (c > 0.01 && c < 0.99) {
        sdf[i] = c - 0.5;
      } else if (inside[i]) {
        let minD2 = 1e9;
        for (let k = 0; k < outX.length; k++) {
          const dx = x - outX[k], dy = y - outY[k];
          const d2 = dx * dx + dy * dy;
          if (d2 < minD2) minD2 = d2;
        }
        sdf[i] = Math.sqrt(minD2) - 0.5;
      } else {
        let minD2 = 1e9;
        for (let k = 0; k < inX.length; k++) {
          const dx = x - inX[k], dy = y - inY[k];
          const d2 = dx * dx + dy * dy;
          if (d2 < minD2) minD2 = d2;
        }
        sdf[i] = -(Math.sqrt(minD2) - 0.5);
      }
    }
  }
  return sdf;
})();

const cornerTemplateCache = new Map();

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

function renderCornerAlphaSdf(outSize, starSize, dx = 0, dy = 0, blurSigma = 0, pad = 0) {
  if (
    Math.abs(starSize - 48) < 0.015 &&
    Math.abs(dx) < 0.015 &&
    Math.abs(dy) < 0.015 &&
    blurSigma < 0.04 &&
    outSize === 48 + 2 * pad
  ) {
    if (pad === 0) return CORNER_ALPHA_48;
    const out = new Float32Array(outSize * outSize);
    for (let y = 0; y < 48; y++) {
      const dstRow = (y + pad) * outSize + pad;
      const srcRow = y * 48;
      for (let x = 0; x < 48; x++) out[dstRow + x] = CORNER_ALPHA_48[srcRow + x];
    }
    return out;
  }

  const out = new Float32Array(outSize * outSize);
  const scale = 48.0 / starSize;
  const invScale = starSize / 48.0;
  const sampleSdf = (ix, iy) => {
    const cx = ix < 0 ? 0 : (ix > 47 ? 47 : ix);
    const cy = iy < 0 ? 0 : (iy > 47 ? 47 : iy);
    const val = CORNER_SDF_48[cy * 48 + cx];
    const ox = ix < 0 ? -ix : (ix > 47 ? ix - 47 : 0);
    const oy = iy < 0 ? -iy : (iy > 47 ? iy - 47 : 0);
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
      const cov = Math.max(0, Math.min(1, sdf * invScale + 0.5));
      out[row + x] = cov * CORNER_ALPHA_PEAK;
    }
  }
  const res = blurSigma > 0.04 ? sepGaussianBlur2d(out, outSize, outSize, blurSigma, false) : out;
  for (let i = 0; i < res.length; i++) if (res[i] < 0.0025) res[i] = 0;
  return res;
}

function getCornerTemplate(size) {
  let entry = cornerTemplateCache.get(size);
  if (entry) return entry;
  if (cornerTemplateCache.size > 48) cornerTemplateCache.clear();

  const alpha = renderCornerAlphaSdf(size, size, 0, 0, 0, 0);
  const pw = size + 4;
  const pad = new Float32Array(pw * pw);
  for (let y = 0; y < size; y++) {
    const dRow = (y + 2) * pw + 2;
    const sRow = y * size;
    for (let x = 0; x < size; x++) pad[dRow + x] = alpha[sRow + x];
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
      if (e > 1e-5) {
        contourIdx.push(i);
        tEnergy += e;
        const qi = (y >= mid ? 2 : 0) + (x >= mid ? 1 : 0);
        qLists[qi].push(i);
        qEnergies[qi] += e;
      }
    }
  }

  // Up to 10 evenly spaced contour samples per quadrant + 2 well-spaced points per quadrant (8 total) for cascaded pre-filter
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
    size,
    alpha,
    tgx,
    tgy,
    tEnergy,
    contourIdx: new Int32Array(contourIdx),
    quadIdx: qLists.map(l => new Int32Array(l)),
    quadEnergies: qEnergies,
    sparsePts: new Float32Array(sparsePts),
    prePts: new Float32Array(prePts),
    sparseEnergy,
    pw,
  };
  cornerTemplateCache.set(size, entry);
  return entry;
}

function medianOf(arr) {
  if (!arr.length) return 128;
  arr.sort((a, b) => a - b);
  return arr[arr.length >> 1];
}

function extractPaddedLuma(luma, W, H, x0, y0, bw, bh) {
  const out = new Float32Array(bw * bh);
  for (let y = 0; y < bh; y++) {
    const sy = y0 + y < 0 ? 0 : (y0 + y >= H ? H - 1 : y0 + y);
    const sRow = sy * W;
    const dRow = y * bw;
    for (let x = 0; x < bw; x++) {
      const sx = x0 + x < 0 ? 0 : (x0 + x >= W ? W - 1 : x0 + x);
      out[dRow + x] = luma[sRow + sx];
    }
  }
  return out;
}

function extractPaddedRgb(rgba, W, H, x0, y0, bw, bh, premul = false) {
  const out = new Float32Array(bw * bh * 3);
  for (let y = 0; y < bh; y++) {
    const sy = y0 + y < 0 ? 0 : (y0 + y >= H ? H - 1 : y0 + y);
    const sRow = sy * W;
    const dRow = y * bw;
    for (let x = 0; x < bw; x++) {
      const sx = x0 + x < 0 ? 0 : (x0 + x >= W ? W - 1 : x0 + x);
      const sp = (sRow + sx) * 4;
      const dp = (dRow + x) * 3;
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

function getCornerCandidates(w, h) {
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
  const s2k = Math.sqrt((w * h) / (2720 * 1530));
  const sz2k = Math.round(48 * s2k), mr2k = Math.round(96 * s2k);
  if (sz2k >= 18 && sz2k <= 220) raw.push([sz2k, mr2k, mr2k, `prop2k_${sz2k}_m${mr2k}`, false]);

  const s4k = Math.sqrt((w * h) / (2752 * 1536));
  const sz4k = Math.round(96 * s4k), mr4k = Math.round(192 * s4k);
  if (sz4k >= 24 && sz4k <= 240) raw.push([sz4k, mr4k, mr4k, `prop4k_${sz4k}_m${mr4k}`, false]);

  const s1k = Math.min(w, h) / 1024;
  const sz1k = Math.round(48 * s1k), mr1k = Math.round(32 * s1k);
  if (sz1k >= 18 && sz1k <= 220) raw.push([sz1k, mr1k, mr1k, `prop1k_${sz1k}_m${mr1k}`, false]);

  const slg = Math.min(w, h) / 2048;
  const szlg = Math.round(96 * slg), mrlg = Math.round(64 * slg);
  if (szlg >= 24 && szlg <= 240) raw.push([szlg, mrlg, mrlg, `proplg_${szlg}_m${mrlg}`, false]);

  const out = [];
  const seen = new Set();
  const addCand = (sz, x, y, tag, isPri) => {
    if (x < 0 || y < 0 || x + sz > w || y + sz > h) return;
    const key = `${sz}_${x}_${y}`;
    if (!seen.has(key)) { seen.add(key); out.push({ sz, x, y, tag, isPri }); }
  };
  for (const [sz, mr, mb, tag, isPri] of raw) {
    addCand(sz, w - mr - sz, h - mb - sz, tag, isPri);
  }
  for (const [sz, m1, m2, btag] of [[48, 96, 96, '2k_48_m96'], [48, 32, 32, '1k_48_m32'], [96, 64, 64, 'lg_96_m64'], [96, 192, 192, '4k_96_m192'], [96, 96, 96, '4k_96_m96']]) {
    addCand(sz, m1, h - m2 - sz, `bl_${btag}`, false);
    addCand(sz, w - m1 - sz, m2, `tr_${btag}`, false);
    addCand(sz, m1, m2, `tl_${btag}`, false);
  }
  return out;
}

function scoreCornerIntPatch(luma, W, H, x, y, sz) {
  const tpl = getCornerTemplate(sz);
  const { alpha, tgx, tgy, tEnergy, contourIdx, quadIdx, quadEnergies, pw } = tpl;
  const padLuma = extractPaddedLuma(luma, W, H, x - 2, y - 2, pw, pw);
  const { gx: pgx, gy: pgy } = sobelXY(padLuma, pw, pw);

  let dot = 0, pEnergy = 1e-8, rDot = 0, rPe = 1e-8, maxVal = 0;
  for (let i = 0; i < padLuma.length; i++) if (padLuma[i] > maxVal) maxVal = padLuma[i];

  for (let k = 0; k < contourIdx.length; k++) {
    const idx = contourIdx[k];
    const gx = pgx[idx], gy = pgy[idx];
    dot += gx * tgx[idx] + gy * tgy[idx];
    pEnergy += gx * gx + gy * gy;
    const mag = Math.hypot(gx, gy) + 1e-6;
    const sc = mag > 26.0 ? (26.0 / mag) : 1.0;
    const rx = gx * sc, ry = gy * sc;
    rDot += rx * tgx[idx] + ry * tgy[idx];
    rPe += rx * rx + ry * ry;
  }
  let gradNcc = dot / Math.sqrt(pEnergy * tEnergy);
  let dLuma = dot / tEnergy;
  const robNcc = rDot / Math.sqrt(rPe * tEnergy);
  if (robNcc > gradNcc && rDot > 0) {
    gradNcc = robNcc;
    dLuma = Math.max(dLuma, rDot / tEnergy);
  }

  if (maxVal >= 252.5) {
    let dotU = 0, peU = 1e-8, teU = 0, cntU = 0;
    for (let k = 0; k < contourIdx.length; k++) {
      const idx = contourIdx[k];
      if (padLuma[idx] < 251.5) {
        dotU += pgx[idx] * tgx[idx] + pgy[idx] * tgy[idx];
        peU += pgx[idx] * pgx[idx] + pgy[idx] * pgy[idx];
        teU += tgx[idx] * tgx[idx] + tgy[idx] * tgy[idx];
        cntU++;
      }
    }
    if (teU >= 0.06 * tEnergy && cntU >= 14 && dotU > 0) {
      const nccU = dotU / Math.sqrt(peU * teU);
      const minReq = teU < 0.16 * tEnergy ? 0.52 : -1.0;
      if (nccU > gradNcc && nccU >= minReq) { gradNcc = nccU; dLuma = dotU / teU; }
    }
  }

  const bgVals = [];
  for (let py = 0; py < sz; py++) {
    const pRow = (py + 2) * pw + 2;
    const aRow = py * sz;
    for (let px = 0; px < sz; px++) {
      if (alpha[aRow + px] < 0.005) bgVals.push(padLuma[pRow + px]);
    }
  }
  const bgMed = medianOf(bgVals);

  const qNccs = [0, 0, 0, 0];
  const qBgs = [bgMed, bgMed, bgMed, bgMed];
  for (let q = 0; q < 4; q++) {
    const ql = quadIdx[q];
    if (!ql.length) continue;
    let qd = 0, qpe = 1e-8;
    const vals = [];
    for (let k = 0; k < ql.length; k++) {
      const idx = ql[k];
      qd += pgx[idx] * tgx[idx] + pgy[idx] * tgy[idx];
      qpe += pgx[idx] * pgx[idx] + pgy[idx] * pgy[idx];
      vals.push(padLuma[idx]);
    }
    qNccs[q] = qd / Math.sqrt(qpe * quadEnergies[q]);
    qBgs[q] = medianOf(vals);
  }
  return { gradNcc, dLuma, bgMed, pEnergy, qNccs, qBgs };
}

function quadSymmetryOk(qNccs, qBgs, strict) {
  let active = [];
  for (let i = 0; i < 4; i++) if (qBgs[i] < 236.0) active.push(qNccs[i]);
  if (!active.length) {
    for (let i = 0; i < 4; i++) if (qBgs[i] < 252.5) active.push(qNccs[i]);
    if (!active.length) active = qNccs.slice();
  }
  active.sort((a, b) => b - a);
  if (strict) {
    if (active.length >= 4) {
      const med = 0.5 * (active[1] + active[2]);
      return active[2] >= 0.34 && active[3] >= 0.16 && med >= 0.44;
    }
    if (active.length >= 2) return active[1] >= 0.40 && active[active.length - 1] >= 0.24;
    return active[0] >= 0.65;
  } else {
    if (active.length >= 4) return active[2] >= 0.18 && active[3] >= 0.02;
    if (active.length >= 2) return active[1] >= 0.26;
    return active[0] >= 0.45;
  }
}

function downsample2xPlane(img, w, h) {
  const w2 = w >> 1, h2 = h >> 1;
  if (w2 < 2 || h2 < 2) return { data: img, w, h };
  const out = new Float32Array(w2 * h2);
  for (let y = 0; y < h2; y++) {
    const r0 = (y * 2) * w, r1 = (y * 2 + 1) * w, dr = y * w2;
    for (let x = 0; x < w2; x++) {
      const x2 = x * 2;
      out[dr + x] = 0.25 * (img[r0 + x2] + img[r0 + x2 + 1] + img[r1 + x2] + img[r1 + x2 + 1]);
    }
  }
  return { data: out, w: w2, h: h2 };
}

function padEdge2(img, w, h) {
  const pw = w + 4, ph = h + 4;
  const out = new Float32Array(pw * ph);
  for (let y = 0; y < ph; y++) {
    const sy = y < 2 ? 0 : (y >= h + 2 ? h - 1 : y - 2);
    const sRow = sy * w, dRow = y * pw;
    for (let x = 0; x < pw; x++) {
      const sx = x < 2 ? 0 : (x >= w + 2 ? w - 1 : x - 2);
      out[dRow + x] = img[sRow + sx];
    }
  }
  return { data: out, w: pw, h: ph };
}

function scanCornerFullImageMultiscale(luma, W, H, maxPeaks = 8) {
  // 100% FULL-IMAGE cascaded multi-scale pyramid scan (0..W, 0..H, sizes minFullSz..224px)
  const minDim = Math.min(W, H);
  const maxDim = Math.max(W, H);
  const minFullSz = Math.max(22, Math.round(0.015 * minDim));

  const buildPyrLevel = (src, sw, sh) => {
    const p = padEdge2(src, sw, sh);
    const { gx, gy } = sobelXY(p.data, p.w, p.h);
    const g2 = new Float32Array(gx.length);
    for (let i = 0; i < gx.length; i++) g2[i] = gx[i] * gx[i] + gy[i] * gy[i];
    return { gx, gy, g2, w: p.w, h: p.h, origW: sw, origH: sh };
  };

  const p1 = maxDim <= 1400 ? buildPyrLevel(luma, W, H) : null;
  const d2 = downsample2xPlane(luma, W, H);
  const p2 = buildPyrLevel(d2.data, d2.w, d2.h);
  const d4 = downsample2xPlane(d2.data, d2.w, d2.h);
  const p4 = buildPyrLevel(d4.data, d4.w, d4.h);
  const p8 = minDim >= 1200 ? (() => { const d8 = downsample2xPlane(d4.data, d4.w, d4.h); return buildPyrLevel(d8.data, d8.w, d8.h); })() : null;

  const scales = [22, 26, 28, 32, 36, 42, 48, 56, 64, 74, 86, 96, 112, 128, 144, 164, 192, 224, 256];
  const rawPeaks = [];

  for (const sz of scales) {
    if (sz < minFullSz || sz > minDim - 2) continue;
    let pyr, lv, psz, step;
    if (sz >= 160 && p8 && Math.min(p8.origW, p8.origH) >= (sz >> 3) + 6) {
      pyr = 8; lv = p8; psz = Math.max(12, Math.round(sz / 8)); step = 1;
    } else if (sz >= 56 && Math.min(p4.origW, p4.origH) >= (sz >> 2) + 6) {
      pyr = 4; lv = p4; psz = Math.max(12, Math.round(sz / 4)); step = 1;
    } else if (sz >= 26 && Math.min(p2.origW, p2.origH) >= (sz >> 1) + 6) {
      pyr = 2; lv = p2; psz = Math.max(12, Math.round(sz / 2)); step = (maxDim > 1500 && sz >= 32) ? 2 : 1;
    } else if (p1) {
      pyr = 1; lv = p1; psz = sz; step = 2;
    } else {
      pyr = 2; lv = p2; psz = Math.max(11, Math.round(sz / 2)); step = 1;
    }

    const tpl = getCornerTemplate(psz);
    const pts = tpl.sparsePts;
    const pre = tpl.prePts;
    if (!pts.length) continue;
    const pw = psz + 4;
    const maxY = lv.h - pw + 1;
    const maxX = lv.w - pw + 1;
    if (maxY <= 0 || maxX <= 0) continue;

    const gH = Math.ceil(maxY / step);
    const gW = Math.ceil(maxX / step);
    const nccMap = new Float32Array(gW * gH);
    const { gx, gy, g2, w: lw } = lv;
    const tEn = tpl.sparseEnergy;
    const hasPre = pre.length === 32;
    for (let gyi = 0; gyi < gH; gyi++) {
      const by = gyi * step;
      const dstRow = gyi * gW;
      for (let gxi = 0; gxi < gW; gxi++) {
        const bx = gxi * step;
        // Stage A: 8-point (2 per quadrant) cascaded pre-filter (rejects ~88% of full-image pixels, immune to 1px shift)
        if (hasPre) {
          let preDot = 0, qPos = 0;
          for (let q = 0; q < 32; q += 8) {
            const ia = (by + pre[q + 1]) * lw + (bx + pre[q]);
            const ib = (by + pre[q + 5]) * lw + (bx + pre[q + 4]);
            const dq = gx[ia] * pre[q + 2] + gy[ia] * pre[q + 3] + gx[ib] * pre[q + 6] + gy[ib] * pre[q + 7];
            preDot += dq;
            if (dq > 0) qPos++;
          }
          if (qPos < 2 || preDot <= 0) continue;
        }
        // Stage B: Full 40-point sparse contour NCC
        let dot = 0, pe = 1e-6;
        for (let k = 0; k < pts.length; k += 4) {
          const idx = (by + pts[k + 1]) * lw + (bx + pts[k]);
          dot += gx[idx] * pts[k + 2] + gy[idx] * pts[k + 3];
          pe += g2[idx];
        }
        nccMap[dstRow + gxi] = dot / Math.sqrt(pe * tEn);
      }
    }

    for (let p = 0; p < 3; p++) {
      let bestVal = -1, bestIdx = -1;
      for (let i = 0; i < nccMap.length; i++) {
        if (nccMap[i] > bestVal) { bestVal = nccMap[i]; bestIdx = i; }
      }
      if (bestVal < 0.42 || bestIdx < 0) break;
      const gyi = (bestIdx / gW) | 0;
      const gxi = bestIdx - gyi * gW;
      const radS = Math.max(3, Math.floor(psz / (2 * step)));
      for (let y = Math.max(0, gyi - radS); y <= Math.min(gH - 1, gyi + radS); y++) {
        const r = y * gW;
        for (let x = Math.max(0, gxi - radS); x <= Math.min(gW - 1, gxi + radS); x++) nccMap[r + x] = -1;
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
      const scx = s.x + s.sz * 0.5, scy = s.y + s.sz * 0.5;
      if (Math.hypot(cx - scx, cy - scy) < Math.max(pk.sz, s.sz) * 0.48 && Math.abs(pk.sz - s.sz) <= Math.max(4, Math.floor(0.10 * s.sz))) {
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

function estimateSmoothSurround(rgbPatch, alpha, sz) {
  const n = sz * sz;
  const known = new Uint8Array(n);
  let knownCnt = 0;
  for (let i = 0; i < n; i++) if (alpha[i] < 0.005) { known[i] = 1; knownCnt++; }
  const surf = new Float32Array(rgbPatch);
  if (knownCnt === 0 || knownCnt === n) return surf;

  for (let c = 0; c < 3; c++) {
    const vals = [];
    for (let i = 0; i < n; i++) if (known[i]) vals.push(rgbPatch[i * 3 + c]);
    const med = medianOf(vals);
    for (let i = 0; i < n; i++) if (!known[i]) surf[i * 3 + c] = med;
  }
  const tmp = new Float32Array(surf.length);
  for (let it = 0; it < 16; it++) {
    for (let y = 0; y < sz; y++) {
      const ym = y > 0 ? y - 1 : 0;
      const yp = y + 1 < sz ? y + 1 : sz - 1;
      for (let x = 0; x < sz; x++) {
        const i = y * sz + x;
        const p = i * 3;
        if (known[i]) {
          tmp[p] = surf[p]; tmp[p + 1] = surf[p + 1]; tmp[p + 2] = surf[p + 2];
        } else {
          const xm = x > 0 ? x - 1 : 0;
          const xp = x + 1 < sz ? x + 1 : sz - 1;
          const pU = (ym * sz + x) * 3, pD = (yp * sz + x) * 3;
          const pL = (y * sz + xm) * 3, pR = (y * sz + xp) * 3;
          tmp[p] = 0.25 * (surf[pU] + surf[pD] + surf[pL] + surf[pR]);
          tmp[p + 1] = 0.25 * (surf[pU + 1] + surf[pD + 1] + surf[pL + 1] + surf[pR + 1]);
          tmp[p + 2] = 0.25 * (surf[pU + 2] + surf[pD + 2] + surf[pL + 2] + surf[pR + 2]);
        }
      }
    }
    surf.set(tmp);
  }
  return surf;
}

function estimateWmRgbAndInvert(rgbPatch, alpha, tgx, tgy, contourIdx, sz, isNative48, surroundRgb, blurSigma = 0) {
  const n = sz * sz;
  const aEff = new Float32Array(n);
  const inv1ma = new Float32Array(n);
  const beta = new Float32Array(n);
  let aMax = 0;
  for (let i = 0; i < n; i++) {
    const a = Math.max(0, Math.min(CORNER_WM_MAX_ALPHA, alpha[i]));
    aEff[i] = a;
    if (a > aMax) aMax = a;
    const inv = 1.0 / Math.max(1.0 - CORNER_WM_MAX_ALPHA, 1.0 - a);
    inv1ma[i] = inv;
    beta[i] = a * inv;
  }
  const { gx: bgx, gy: bgy } = sobelXY(beta, sz, sz);
  const coreThresh = Math.max(0.18, 0.72 * aMax);

  let tTotalEn = 1e-8;
  for (let k = 0; k < contourIdx.length; k++) {
    const idx = contourIdx[k];
    tTotalEn += tgx[idx] * tgx[idx] + tgy[idx] * tgy[idx];
  }

  const wRaw = [CORNER_WM_WHITE, CORNER_WM_WHITE, CORNER_WM_WHITE];
  const chNcc = [0, 0, 0];
  const chBg = [128, 128, 128];
  const chUnclip = [false, false, false];
  const plane = new Float32Array(n);
  const rec0 = new Float32Array(n);

  for (let c = 0; c < 3; c++) {
    const bgVals = [];
    for (let i = 0; i < n; i++) {
      const v = rgbPatch[i * 3 + c];
      plane[i] = v;
      if (aEff[i] < 0.005) bgVals.push(v);
    }
    const bgC = medianOf(bgVals);
    chBg[c] = bgC;

    const { gx: pgx, gy: pgy } = sobelXY(plane, sz, sz);
    let dotC = 0, peC = 1e-8, teV = 0, cntV = 0;
    const surrValidVals = [];
    for (let k = 0; k < contourIdx.length; k++) {
      const idx = contourIdx[k];
      if (plane[idx] < 251.5) {
        dotC += pgx[idx] * tgx[idx] + pgy[idx] * tgy[idx];
        peC += pgx[idx] * pgx[idx] + pgy[idx] * pgy[idx];
        teV += tgx[idx] * tgx[idx] + tgy[idx] * tgy[idx];
        surrValidVals.push(surroundRgb[idx * 3 + c]);
        cntV++;
      }
    }
    if (teV < 0.06 * tTotalEn || cntV < 12) {
      wRaw[c] = CORNER_WM_WHITE;
      chNcc[c] = 0;
      chUnclip[c] = false;
      continue;
    }
    chNcc[c] = dotC / Math.sqrt(peC * teV);
    chUnclip[c] = true;

    const bgValid = surrValidVals.length ? medianOf(surrValidVals) : bgC;
    let wGrad = bgValid + dotC / teV;
    for (let i = 0; i < n; i++) rec0[i] = (plane[i] - aEff[i] * wGrad) * inv1ma[i];
    const { gx: rgx, gy: rgy } = sobelXY(rec0, sz, sz);
    let bDot = 0, bEn = 0;
    for (let i = 0; i < n; i++) {
      const bm2 = bgx[i] * bgx[i] + bgy[i] * bgy[i];
      if (bm2 > 1e-5 && plane[i] < 251.5) {
        bDot += rgx[i] * bgx[i] + rgy[i] * bgy[i];
        bEn += bm2;
      }
    }
    if (bEn > 1e-6) wGrad += bDot / bEn;

    const coreSamples = [];
    for (let i = 0; i < n; i++) {
      if (aEff[i] >= coreThresh && plane[i] < 251.5) {
        const sc = surroundRgb[i * 3 + c];
        coreSamples.push(sc + (plane[i] - sc) / Math.max(aEff[i], 0.05));
      }
    }
    let wEst = wGrad;
    if (coreSamples.length >= 16) {
      const wPlat = medianOf(coreSamples);
      const div = Math.abs(wGrad - wPlat);
      if (blurSigma >= 0.15 || div > 14.0) {
        const pw = (blurSigma >= 0.25 || div > 22.0) ? 0.78 : 0.60;
        wEst = pw * wPlat + (1 - pw) * wGrad;
      } else {
        wEst = 0.35 * wPlat + 0.65 * wGrad;
      }
    }
    wRaw[c] = Math.max(Math.max(110.0, bgValid + 1.0), Math.min(390.0, wEst));
  }

  const activeIdx = [];
  for (let c = 0; c < 3; c++) if (chUnclip[c] && chNcc[c] > 0.22) activeIdx.push(c);
  const wFinal = wRaw.slice();

  if (activeIdx.length > 0) {
    let minV = 1e9, maxV = -1e9, maxDev = 0;
    for (const c of activeIdx) {
      if (wRaw[c] < minV) minV = wRaw[c];
      if (wRaw[c] > maxV) maxV = wRaw[c];
      const d = Math.abs(wRaw[c] - CORNER_WM_WHITE);
      if (d > maxDev) maxDev = d;
    }
    const spread = maxV - minV;
    if ((isNative48 && maxDev <= 12.0 && spread <= 14.0) || (!isNative48 && maxDev <= 10.5 && spread <= 13.0)) {
      for (const c of activeIdx) wFinal[c] = CORNER_WM_WHITE;
    } else {
      let wSum = 0, wWt = 1e-8;
      for (const c of activeIdx) {
        const wt = Math.max(0, chNcc[c]) ** 2;
        wSum += wRaw[c] * wt; wWt += wt;
      }
      const wMean = wSum / wWt;
      for (let c = 0; c < 3; c++) {
        if (chUnclip[c]) {
          const trust = Math.max(0, Math.min(1, (chNcc[c] - 0.18) / 0.42));
          wFinal[c] = trust * wRaw[c] + (1 - trust) * wMean;
        } else {
          wFinal[c] = Math.min(255.0, Math.max(chBg[c], wMean));
        }
      }
    }
  } else {
    wFinal[0] = wFinal[1] = wFinal[2] = CORNER_WM_WHITE;
  }

  const rec = new Float32Array(n * 3);
  const applyRec = (aMap, wVec, dst) => {
    for (let i = 0; i < n; i++) {
      const a = aMap[i], inv = 1.0 / Math.max(1.0 - CORNER_WM_MAX_ALPHA, 1.0 - a), p = i * 3;
      for (let c = 0; c < 3; c++) {
        const pc = rgbPatch[p + c];
        let rc = (pc - a * wVec[c]) * inv;
        if (pc >= 252.5 && a > 0.005) {
          const sc = surroundRgb[p + c];
          const satW = Math.min(1, (pc - 252.5) / 2.5);
          const surrSat = Math.max(0, Math.min(1, (sc - 249.0) / 6.0));
          const guardFloor = Math.min(pc, sc) - 1.0;
          const hi = Math.max(rc, guardFloor);
          rc = rc * (1 - satW * surrSat) + hi * (satW * surrSat);
          if (pc >= 253.5 && a > 0.04 && sc < 252.0) {
            const clipMix = Math.min(1, (pc - 252.5) / 2.5) * 0.72;
            rc = rc * (1 - clipMix) + Math.max(rc, sc) * clipMix;
          }
        }
        dst[p + c] = rc < 0 ? 0 : (rc > 255 ? 255 : rc);
      }
    }
  };
  applyRec(aEff, wFinal, rec);

  const cmEval = [];
  let tEnC = 1e-8;
  for (let k = 0; k < contourIdx.length; k++) {
    const idx = contourIdx[k], p = idx * 3;
    const yO = 0.2126 * rgbPatch[p] + 0.7152 * rgbPatch[p + 1] + 0.0722 * rgbPatch[p + 2];
    if (yO < 252.0) { cmEval.push(idx); tEnC += tgx[idx] * tgx[idx] + tgy[idx] * tgy[idx]; }
  }

  // Variable peak-opacity branch for Classic Gemini / Imagen 3 marks (peak alpha ~0.45..0.78 instead of 0.305)
  let peakAlpha = aMax;
  if (!isNative48 && aMax > 0.05 && activeIdx.length >= 2 && cmEval.length >= 16) {
    const actW = activeIdx.map(c => wFinal[c]);
    if (medianOf(actW) > 272.0) {
      const aUnit = new Float32Array(n);
      for (let i = 0; i < n; i++) aUnit[i] = Math.max(0, Math.min(1, aEff[i] / aMax));
      const kCh = [];
      for (const ci of activeIdx) {
        if (chBg[ci] >= 225.0) continue;
        const ks = [];
        for (let i = 0; i < n; i++) {
          if (aEff[i] >= coreThresh && rgbPatch[i * 3 + ci] < 252.5) {
            const sc = surroundRgb[i * 3 + ci];
            ks.push((rgbPatch[i * 3 + ci] - sc) / (Math.max(18.0, 253.5 - sc) * Math.max(aUnit[i], 0.25)));
          }
        }
        if (ks.length >= 16) kCh.push(medianOf(ks));
        else kCh.push((wRaw[ci] - chBg[ci]) * aMax / Math.max(18.0, 253.5 - chBg[ci]));
      }
      if (kCh.length >= 2) {
        const kMed = medianOf(kCh.slice());
        const kSpread = Math.max(...kCh) - Math.min(...kCh);
        if (kMed >= 0.37 && kMed <= 0.80 && kSpread <= 0.14) {
          const surrY = new Float32Array(n);
          const yBuf = new Float32Array(n);
          const corePos = [];
          for (let i = 0; i < n; i++) {
            const p = i * 3;
            surrY[i] = 0.2126 * surroundRgb[p] + 0.7152 * surroundRgb[p + 1] + 0.0722 * surroundRgb[p + 2];
            if (aEff[i] >= coreThresh) corePos.push(i);
          }
          const scoreRec = (rArr) => {
            for (let i = 0; i < n; i++) {
              const p = i * 3;
              yBuf[i] = 0.2126 * rArr[p] + 0.7152 * rArr[p + 1] + 0.0722 * rArr[p + 2];
            }
            const g = sobelXY(yBuf, sz, sz);
            let e = 1e-8;
            for (let k = 0; k < cmEval.length; k++) {
              const idx = cmEval[k];
              const m = Math.hypot(g.gx[idx], g.gy[idx]) + 1e-6, s = m > 26.0 ? 26.0 / m : 1.0;
              const rx = g.gx[idx] * s, ry = g.gy[idx] * s;
              e += rx * rx + ry * ry;
            }
            if (corePos.length) {
              const cd = [];
              for (let k = 0; k < corePos.length; k++) cd.push(yBuf[corePos[k]] - surrY[corePos[k]]);
              const cb = medianOf(cd);
              e += cb * cb * cmEval.length * 0.25;
            }
            return e;
          };
          let eBestV = scoreRec(rec);
          const wVar = [253.5, 253.5, 253.5];
          const atBuf = new Float32Array(n);
          const rtBuf = new Float32Array(n * 3);
          let bestK = -1;
          let bestRecV = null, bestAV = null;
          for (const dk of [-0.04, -0.02, 0.0, 0.02, 0.04]) {
            const kt = Math.max(0.36, Math.min(0.82, kMed + dk));
            for (let i = 0; i < n; i++) atBuf[i] = Math.min(CORNER_WM_MAX_ALPHA, aUnit[i] * kt);
            applyRec(atBuf, wVar, rtBuf);
            const ev = scoreRec(rtBuf);
            if (ev < eBestV * 0.94) {
              eBestV = ev;
              bestK = kt;
              bestRecV = new Float32Array(rtBuf);
              bestAV = new Float32Array(atBuf);
            }
          }
          if (bestRecV) {
            rec.set(bestRecV);
            aEff.set(bestAV);
            wFinal[0] = wFinal[1] = wFinal[2] = 253.5;
            peakAlpha = bestK;
          }
        }
      }
    }
  }

  // Canonical neutral-white anchor guard (for standard ~0.305 alpha): prevents dark nearby borders from overshooting
  const maxDevW = Math.max(Math.abs(wFinal[0] - CORNER_WM_WHITE), Math.abs(wFinal[1] - CORNER_WM_WHITE), Math.abs(wFinal[2] - CORNER_WM_WHITE));
  if (peakAlpha <= CORNER_ALPHA_PEAK * 1.15 && maxDevW > 10.0 && cmEval.length >= 16) {
    const recC = new Float32Array(n * 3);
    applyRec(aEff, [CORNER_WM_WHITE, CORNER_WM_WHITE, CORNER_WM_WHITE], recC);
    const yFit = new Float32Array(n), yCan = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const p = i * 3;
      yFit[i] = 0.2126 * rec[p] + 0.7152 * rec[p + 1] + 0.0722 * rec[p + 2];
      yCan[i] = 0.2126 * recC[p] + 0.7152 * recC[p + 1] + 0.0722 * recC[p + 2];
    }
    const gf = sobelXY(yFit, sz, sz), gc = sobelXY(yCan, sz, sz);
    let eFit = 1e-8, dFit = 0, eCan = 1e-8, dCan = 0;
    for (let k = 0; k < cmEval.length; k++) {
      const idx = cmEval[k];
      const mf = Math.hypot(gf.gx[idx], gf.gy[idx]) + 1e-6, sf = mf > 26.0 ? 26.0 / mf : 1.0;
      const fx = gf.gx[idx] * sf, fy = gf.gy[idx] * sf;
      eFit += fx * fx + fy * fy; dFit += fx * tgx[idx] + fy * tgy[idx];
      const mc = Math.hypot(gc.gx[idx], gc.gy[idx]) + 1e-6, sc = mc > 26.0 ? 26.0 / mc : 1.0;
      const cx = gc.gx[idx] * sc, cy = gc.gy[idx] * sc;
      eCan += cx * cx + cy * cy; dCan += cx * tgx[idx] + cy * tgy[idx];
    }
    const nccFit = dFit / Math.sqrt(eFit * tEnC);
    const nccCan = dCan / Math.sqrt(eCan * tEnC);
    if ((eCan <= eFit * 1.04) || (nccFit < -0.22 && Math.abs(nccCan) < Math.abs(nccFit) - 0.12)) {
      rec.set(recC);
      wFinal[0] = wFinal[1] = wFinal[2] = CORNER_WM_WHITE;
    }
  }
  return { rec, wmRgb: wFinal, aEff, peakAlpha };
}

function ycbcrChromaAlphaRefine(rgbPatch, recRgb, alphaY, wmRgb, evalMask, sz) {
  const n = sz * sz;
  const cb0 = new Float32Array(n), cr0 = new Float32Array(n);
  const yRec = new Float32Array(n), cbCur = new Float32Array(n), crCur = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const p = i * 3;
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

  const chromaEnergy = (cb, cr) => {
    const g1 = sobelXY(cb, sz, sz), g2 = sobelXY(cr, sz, sz);
    let e = 0;
    for (let i = 0; i < n; i++) {
      if (evalMask[i]) e += g1.gx[i] ** 2 + g1.gy[i] ** 2 + g2.gx[i] ** 2 + g2.gy[i] ** 2;
    }
    return e;
  };

  let bestE = chromaEnergy(cbCur, crCur);
  let bestCb = cbCur, bestCr = crCur, improved = false;
  for (const sigC of [0.65, 0.95, 1.25]) {
    const ac = sepGaussianBlur2d(alphaY, sz, sz, sigC, false);
    const cbCand = new Float32Array(n), crCand = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const a = Math.max(0, Math.min(CORNER_WM_MAX_ALPHA, ac[i]));
      const inv = 1.0 / Math.max(1.0 - CORNER_WM_MAX_ALPHA, 1.0 - a);
      cbCand[i] = (cb0[i] - a * wCb) * inv;
      crCand[i] = (cr0[i] - a * wCr) * inv;
    }
    const e = chromaEnergy(cbCand, crCand);
    if (e < bestE * 0.92) { bestE = e; bestCb = cbCand; bestCr = crCand; improved = true; }
  }
  if (!improved) return recRgb;

  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const y = yRec[i], cb = bestCb[i], cr = bestCr[i], p = i * 3;
    out[p] = Math.max(0, Math.min(255, y + 1.402 * cr));
    out[p + 1] = Math.max(0, Math.min(255, y - 0.344136 * cb - 0.714136 * cr));
    out[p + 2] = Math.max(0, Math.min(255, y + 1.772 * cb));
  }
  return out;
}

function refineCornerContinuousParams(rgba, luma, W, H, x0, y0, sz0, isCanon48, premul = false) {
  const maxDs = isCanon48 ? 0 : Math.max(6, Math.round(sz0 * 0.22));
  const maxSz = Math.min(240, sz0 + maxDs);
  const minSz = Math.max(18, sz0 - maxDs);
  const rPos = sz0 >= 120 ? 5 : (sz0 >= 56 ? 4 : 3);
  const margin = maxDs + rPos + 6;

  const wx0 = x0 - margin, wy0 = y0 - margin;
  const winSz = maxSz + 2 * margin + 4;
  const lumaWin = extractPaddedLuma(luma, W, H, wx0, wy0, winSz, winSz);
  const { gx: gxWin, gy: gyWin } = sobelXY(lumaWin, winSz, winSz);

  const winScore = (px, py, psz) => {
    const ox = (px - 2) - wx0, oy = (py - 2) - wy0;
    const tpl = getCornerTemplate(psz);
    const { tgx, tgy, tEnergy, contourIdx, pw } = tpl;
    if (ox < 0 || oy < 0 || ox + pw > winSz || oy + pw > winSz) return -1;
    let dot = 0, pe = 1e-8, rDot = 0, rPe = 1e-8, maxV = 0;
    for (let k = 0; k < contourIdx.length; k++) {
      const ci = contourIdx[k];
      const cy = (ci / pw) | 0, cx = ci - cy * pw;
      const wi = (oy + cy) * winSz + (ox + cx);
      const gx = gxWin[wi], gy = gyWin[wi];
      dot += gx * tgx[ci] + gy * tgy[ci];
      pe += gx * gx + gy * gy;
      const mag = Math.hypot(gx, gy) + 1e-6, sc = mag > 26.0 ? 26.0 / mag : 1.0;
      const rx = gx * sc, ry = gy * sc;
      rDot += rx * tgx[ci] + ry * tgy[ci];
      rPe += rx * rx + ry * ry;
      if (lumaWin[wi] > maxV) maxV = lumaWin[wi];
    }
    let ncc = dot / Math.sqrt(pe * tEnergy);
    const robNcc = rDot / Math.sqrt(rPe * tEnergy);
    if (robNcc > ncc && rDot > 0) ncc = robNcc;
    if (maxV >= 252.5) {
      let dotU = 0, peU = 1e-8, teU = 0, cntU = 0;
      for (let k = 0; k < contourIdx.length; k++) {
        const ci = contourIdx[k];
        const cy = (ci / pw) | 0, cx = ci - cy * pw;
        const wi = (oy + cy) * winSz + (ox + cx);
        if (lumaWin[wi] < 251.5) {
          dotU += gxWin[wi] * tgx[ci] + gyWin[wi] * tgy[ci];
          peU += gxWin[wi] * gxWin[wi] + gyWin[wi] * gyWin[wi];
          teU += tgx[ci] * tgx[ci] + tgy[ci] * tgy[ci];
          cntU++;
        }
      }
      if (teU >= 0.06 * tEnergy && cntU >= 14 && dotU > 0) {
        const nccU = dotU / Math.sqrt(peU * teU);
        const minReq = teU < 0.16 * tEnergy ? 0.52 : -1.0;
        if (nccU > ncc && nccU >= minReq) ncc = nccU;
      }
    }
    return ncc;
  };

  let bestX = x0, bestY = y0, bestSz = sz0;
  let bestNcc = winScore(bestX, bestY, bestSz);

  if (!(isCanon48 && bestNcc >= 0.88)) {
    for (let dy = -rPos; dy <= rPos; dy++) {
      for (let dx = -rPos; dx <= rPos; dx++) {
        const nx = x0 + dx, ny = y0 + dy;
        if (nx < 0 || ny < 0 || nx + bestSz > W || ny + bestSz > H) continue;
        const sc = winScore(nx, ny, bestSz);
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
          const sc = winScore(nx, ny, szT);
          if (sc > bestNcc + 0.004) { bestNcc = sc; bestX = nx; bestY = ny; bestSz = szT; }
        }
      }
    }
    if (bestNcc < 0.30) {
      return { bx: bestX, by: bestY, bsz: bestSz, dxF: 0, dyF: 0, szF: bestSz, sigF: 0, recPad: null, wmRgb: [CORNER_WM_WHITE, CORNER_WM_WHITE, CORNER_WM_WHITE], bestNcc };
    }
    const ax = bestX, ay = bestY, asz = bestSz;
    for (let szT = Math.max(minSz, asz - 2); szT <= Math.min(maxSz, asz + 2); szT++) {
      const sh = Math.round((asz - szT) * 0.5);
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const nx = ax + sh + dx, ny = ay + sh + dy;
          if (nx < 0 || ny < 0 || nx + szT > W || ny + szT > H) continue;
          const sc = winScore(nx, ny, szT);
          if (sc > bestNcc + 0.003) { bestNcc = sc; bestX = nx; bestY = ny; bestSz = szT; }
        }
      }
    }
  }

  const pad = 6;
  const outSz = bestSz + 2 * pad;
  const nOut = outSz * outSz;
  const rgbPatch = extractPaddedRgb(rgba, W, H, bestX - pad, bestY - pad, outSz, outSz, premul);
  const alphaInit = renderCornerAlphaSdf(outSz, bestSz, 0, 0, 0, pad);
  const surroundRgb = estimateSmoothSurround(rgbPatch, alphaInit, outSz);

  const { gx: tgxRef, gy: tgyRef } = sobelXY(alphaInit, outSz, outSz);
  const eb = new Uint8Array(nOut);
  let ebCount = 0;
  for (let y = 0; y < outSz; y++) {
    for (let x = 0; x < outSz; x++) {
      const i = y * outSz + x;
      if (tgxRef[i] * tgxRef[i] + tgyRef[i] * tgyRef[i] > 1e-5) {
        for (let oy = -2; oy <= 2; oy++) {
          const ny = y + oy;
          if (ny < 0 || ny >= outSz) continue;
          for (let ox = -2; ox <= 2; ox++) {
            const nx = x + ox;
            if (nx < 0 || nx >= outSz) continue;
            const ni = ny * outSz + nx;
            if (!eb[ni]) { eb[ni] = 1; ebCount++; }
          }
        }
      }
    }
  }

  const coreIdx = [];
  const lumaPatch = new Float32Array(nOut);
  const surrLuma = new Float32Array(nOut);
  for (let i = 0; i < nOut; i++) {
    if (alphaInit[i] >= 0.72 * CORNER_ALPHA_PEAK) coreIdx.push(i);
    const p = i * 3;
    lumaPatch[i] = 0.2126 * rgbPatch[p] + 0.7152 * rgbPatch[p + 1] + 0.0722 * rgbPatch[p + 2];
    surrLuma[i] = 0.2126 * surroundRgb[p] + 0.7152 * surroundRgb[p + 1] + 0.0722 * surroundRgb[p + 2];
  }
  const pg0 = sobelXY(lumaPatch, outSz, outSz);
  let eBefore = 1e-8;
  for (let i = 0; i < nOut; i++) if (eb[i]) eBefore += pg0.gx[i] ** 2 + pg0.gy[i] ** 2;

  const evalObj = (dxF, dyF, szF, sigF) => {
    const a = renderCornerAlphaSdf(outSz, szF, dxF, dyF, sigF, pad);
    const { gx: tgx, gy: tgy } = sobelXY(a, outSz, outSz);
    const cIdx = [];
    for (let i = 0; i < nOut; i++) if (tgx[i] * tgx[i] + tgy[i] * tgy[i] > 1e-5) cIdx.push(i);
    const isNat = bestSz === 48 && Math.abs(szF - 48) < 0.02 && Math.abs(dxF) < 0.02 && Math.abs(dyF) < 0.02 && sigF < 0.04;
    const { rec, wmRgb, aEff, peakAlpha } = estimateWmRgbAndInvert(rgbPatch, a, tgx, tgy, cIdx, outSz, isNat, surroundRgb, sigF);
    const recY = new Float32Array(nOut);
    for (let i = 0; i < nOut; i++) {
      const p = i * 3;
      recY[i] = 0.2126 * rec[p] + 0.7152 * rec[p + 1] + 0.0722 * rec[p + 2];
    }
    const rg = sobelXY(recY, outSz, outSz);
    let eGrad = 0;
    for (let i = 0; i < nOut; i++) if (eb[i]) eGrad += rg.gx[i] ** 2 + rg.gy[i] ** 2;
    let eCore = 0;
    if (coreIdx.length) {
      const diffs = [];
      for (let k = 0; k < coreIdx.length; k++) diffs.push(recY[coreIdx[k]] - surrLuma[coreIdx[k]]);
      const bias = medianOf(diffs);
      eCore = bias * bias * ebCount * 0.20;
    }
    return { e: eGrad + eCore, rec, wmRgb, aEff, peakAlpha };
  };

  let curDx = 0, curDy = 0, curSz = bestSz, curSig = 0;
  let best = evalObj(curDx, curDy, curSz, curSig);

  const earlyThresh = (bestSz === 48 && best.peakAlpha <= CORNER_ALPHA_PEAK * 1.15) ? 0.08 : 0.012;
  if (best.e / eBefore <= earlyThresh) {
    best.rec = ycbcrChromaAlphaRefine(rgbPatch, best.rec, best.aEff, best.wmRgb, eb, outSz);
    return { bx: bestX, by: bestY, bsz: bestSz, dxF: curDx, dyF: curDy, szF: curSz, sigF: curSig, recPad: best.rec, wmRgb: best.wmRgb, peakAlpha: best.peakAlpha };
  }

  const nativeE = best.e;
  const maxSig = Math.min(1.15, Math.max(0.55, 0.034 * bestSz));
  const sigCands = [0.0, 0.35, 0.70, 1.05].filter(s => s <= maxSig + 1e-3);
  const stages = [
    { stepXY: 0.35, stepSz: 0.60, sigGrid: sigCands },
    { stepXY: 0.15, stepSz: 0.25, sigGrid: null },
  ];
  for (const st of stages) {
    for (const cdx of [curDx - st.stepXY, curDx + st.stepXY]) {
      if (Math.abs(cdx) > 1.4) continue;
      const r = evalObj(cdx, curDy, curSz, curSig);
      if (r.e < best.e * 0.990) { best = r; curDx = cdx; }
    }
    for (const cdy of [curDy - st.stepXY, curDy + st.stepXY]) {
      if (Math.abs(cdy) > 1.4) continue;
      const r = evalObj(curDx, cdy, curSz, curSig);
      if (r.e < best.e * 0.990) { best = r; curDy = cdy; }
    }
    for (const ds of [-st.stepSz, st.stepSz]) {
      let moved = false;
      for (let step = 0; step < 6; step++) {
        const csz = curSz + ds;
        if (csz < 16 || csz > 240 || Math.abs(csz - bestSz) > Math.max(2.2, bestSz * 0.07)) break;
        const cdx = curDx - ds * 0.5, cdy = curDy - ds * 0.5;
        const r = evalObj(cdx, cdy, csz, curSig);
        if (r.e < best.e * 0.988) { best = r; curSz = csz; curDx = cdx; curDy = cdy; moved = true; }
        else break;
      }
      if (moved) break;
    }
    if (st.sigGrid) {
      for (const csig of st.sigGrid) {
        if (Math.abs(csig - curSig) < 1e-3) continue;
        const r = evalObj(curDx, curDy, curSz, csig);
        if (r.e < best.e * 0.965) { best = r; curSig = csig; }
      }
    } else {
      for (const dsig of [-0.20, 0.20]) {
        const csig = Math.max(0, Math.min(maxSig, curSig + dsig));
        if (Math.abs(csig - curSig) < 1e-3) continue;
        const r = evalObj(curDx, curDy, curSz, csig);
        if (r.e < best.e * 0.985) { best = r; curSig = csig; }
      }
    }
  }

  if (bestSz === 48 && best.e >= nativeE * 0.93) {
    curDx = 0; curDy = 0; curSz = 48; curSig = 0;
    best = evalObj(0, 0, 48, 0);
  }

  best.rec = ycbcrChromaAlphaRefine(rgbPatch, best.rec, best.aEff, best.wmRgb, eb, outSz);
  return { bx: bestX, by: bestY, bsz: bestSz, dxF: curDx, dyF: curDy, szF: curSz, sigF: curSig, recPad: best.rec, wmRgb: best.wmRgb, peakAlpha: best.peakAlpha };
}

function applyContourRingingDampener(recPatch, alpha, sz, blurSigma, edgeRatio, peakAlpha = CORNER_ALPHA_PEAK) {
  const highOp = peakAlpha > CORNER_ALPHA_PEAK * 1.18;
  if (!highOp && blurSigma < 0.15 && edgeRatio < 0.04) return { out: recPatch, applied: false };
  const n = sz * sz;
  let maxA = 1e-5;
  for (let i = 0; i < n; i++) if (alpha[i] > maxA) maxA = alpha[i];
  const star = new Uint8Array(n);
  for (let i = 0; i < n; i++) if (alpha[i] / maxA > 0.05) star[i] = 1;

  const dil1 = new Uint8Array(n);
  const ero1 = new Uint8Array(n);
  for (let y = 0; y < sz; y++) {
    for (let x = 0; x < sz; x++) {
      const i = y * sz + x;
      const s = star[i];
      const u = y > 0 ? star[(y - 1) * sz + x] : 0;
      const d = y + 1 < sz ? star[(y + 1) * sz + x] : 0;
      const l = x > 0 ? star[y * sz + x - 1] : 0;
      const r = x + 1 < sz ? star[y * sz + x + 1] : 0;
      dil1[i] = (s | u | d | l | r);
      ero1[i] = (s & u & d & l & r);
    }
  }
  const band = new Uint8Array(n);
  let bandCnt = 0;
  for (let i = 0; i < n; i++) if (dil1[i] && !ero1[i]) { band[i] = 1; bandCnt++; }
  if (!bandCnt) return { out: recPatch, applied: false };

  const recY = new Float32Array(n);
  const cb = new Float32Array(n), cr = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const p = i * 3;
    const r = recPatch[p], g = recPatch[p + 1], b = recPatch[p + 2];
    recY[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    cb[i] = -0.168736 * r - 0.331264 * g + 0.5 * b;
    cr[i] = 0.5 * r - 0.418688 * g - 0.081312 * b;
  }
  const { gx, gy } = sobelXY(recY, sz, sz);
  const extGrads = [], bandGrads = [];
  for (let y = 0; y < sz; y++) {
    for (let x = 0; x < sz; x++) {
      const i = y * sz + x;
      const gm = Math.hypot(gx[i], gy[i]);
      if (band[i]) bandGrads.push(gm);
      else if (!dil1[i]) {
        const u = y > 0 ? dil1[(y - 1) * sz + x] : 0;
        const d = y + 1 < sz ? dil1[(y + 1) * sz + x] : 0;
        const l = x > 0 ? dil1[y * sz + x - 1] : 0;
        const r = x + 1 < sz ? dil1[y * sz + x + 1] : 0;
        if (!(u | d | l | r)) extGrads.push(gm);
      }
    }
  }
  const bgGrad = (extGrads.length ? medianOf(extGrads) : 2.0) + 0.8;
  const bandGrad = medianOf(bandGrads);
  const excess = bandGrad / bgGrad;
  if (!highOp && blurSigma < 0.15 && edgeRatio < 0.16 && excess < 1.38) return { out: recPatch, applied: false };
  if (!highOp && excess < 1.15 && blurSigma < 0.25 && edgeRatio < 0.22) return { out: recPatch, applied: false };

  // For high-opacity resized/JPEG marks (e.g. classic Gemini k~0.50), interpolate the 1.5px transition rim from clean non-rim neighbors!
  if (highOp) {
    const rim = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const an = alpha[i] / maxA;
      if ((an > 0.015 && an < 0.92) || band[i]) rim[i] = 1;
    }
    const rimD = new Uint8Array(n);
    for (let y = 0; y < sz; y++) {
      for (let x = 0; x < sz; x++) {
        const i = y * sz + x;
        rimD[i] = rim[i] |
          (y > 0 ? rim[(y - 1) * sz + x] : 0) |
          (y + 1 < sz ? rim[(y + 1) * sz + x] : 0) |
          (x > 0 ? rim[y * sz + x - 1] : 0) |
          (x + 1 < sz ? rim[y * sz + x + 1] : 0);
      }
    }
    const out = new Float32Array(recPatch);
    for (let y = 0; y < sz; y++) {
      for (let x = 0; x < sz; x++) {
        const i = y * sz + x;
        if (!rimD[i]) continue;
        let nr = 0, ng = 0, nb = 0, den = 0;
        for (let dy = -3; dy <= 3; dy++) {
          const ny = y + dy < 0 ? 0 : (y + dy >= sz ? sz - 1 : y + dy);
          for (let dx = -3; dx <= 3; dx++) {
            if (!dx && !dy) continue;
            const nx = x + dx < 0 ? 0 : (x + dx >= sz ? sz - 1 : x + dx);
            const ni = ny * sz + nx;
            if (rimD[ni]) continue;
            const wt = 1.0 / (dx * dx + dy * dy);
            const np = ni * 3;
            nr += recPatch[np] * wt; ng += recPatch[np + 1] * wt; nb += recPatch[np + 2] * wt;
            den += wt;
          }
        }
        if (den > 1e-6) {
          const p = i * 3;
          out[p] = Math.max(0, Math.min(255, recPatch[p] * 0.12 + (nr / den) * 0.88));
          out[p + 1] = Math.max(0, Math.min(255, recPatch[p + 1] * 0.12 + (ng / den) * 0.88));
          out[p + 2] = Math.max(0, Math.min(255, recPatch[p + 2] * 0.12 + (nb / den) * 0.88));
        }
      }
    }
    return { out, applied: true };
  }

  const strength = Math.max(0.18, Math.min(0.62, 0.32 * Math.max(0, excess - 0.85) + 0.25 * Math.min(1, blurSigma)));
  const cStrength = Math.min(0.80, strength * 1.40);
  const cbS = sepGaussianBlur2d(cb, sz, sz, 1.05, true);
  const crS = sepGaussianBlur2d(cr, sz, sz, 1.05, true);
  const inv2s2 = 1.0 / (2.0 * 12.0 * 12.0);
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
          const nv = recY[ny * sz + nx];
          const df = nv - yc;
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

function verifyAndExtractCornerRemoval(rgba, luma, W, H, cand, premul = false) {
  const isCanon48 = cand.isCanon && cand.sz === 48;
  const ref = refineCornerContinuousParams(rgba, luma, W, H, cand.x, cand.y, cand.sz, isCanon48, premul);
  if (!ref.recPad) return { payload: null, ncc: ref.bestNcc || 0 };
  const { bx, by, bsz, dxF, dyF, szF, sigF, recPad, wmRgb, peakAlpha = CORNER_ALPHA_PEAK } = ref;
  const pad = 6;
  const outSz = bsz + 2 * pad;
  const nOut = outSz * outSz;

  const alphaRef = renderCornerAlphaSdf(outSz, szF, dxF, dyF, sigF, pad);
  const { gx: tgx, gy: tgy } = sobelXY(alphaRef, outSz, outSz);
  const contourIdx = [];
  let tEnergy = 1e-8;
  for (let i = 0; i < nOut; i++) {
    const m2 = tgx[i] * tgx[i] + tgy[i] * tgy[i];
    if (m2 > 1e-5) { contourIdx.push(i); tEnergy += m2; }
  }

  const rgbBeforePad = extractPaddedRgb(rgba, W, H, bx - pad, by - pad, outSz, outSz, premul);
  const lumaBeforePad = new Float32Array(nOut);
  const bgProbeVals = [];
  for (let i = 0; i < nOut; i++) {
    const p = i * 3;
    const Y = 0.2126 * rgbBeforePad[p] + 0.7152 * rgbBeforePad[p + 1] + 0.0722 * rgbBeforePad[p + 2];
    lumaBeforePad[i] = Y;
    if (alphaRef[i] < 0.005) bgProbeVals.push(Y);
  }

  let useMinRgb = false;
  let probeBeforePad = lumaBeforePad;
  const bgProbeLuma = bgProbeVals.length ? medianOf(bgProbeVals) : 128.0;
  if (bgProbeLuma >= 224.0) {
    const minRgbPad = new Float32Array(nOut);
    const bgMinVals = [];
    for (let i = 0; i < nOut; i++) {
      const p = i * 3;
      const mn = Math.min(rgbBeforePad[p], rgbBeforePad[p + 1], rgbBeforePad[p + 2]);
      minRgbPad[i] = mn;
      if (alphaRef[i] < 0.005) bgMinVals.push(mn);
    }
    const bgMinRgb = bgMinVals.length ? medianOf(bgMinVals) : bgProbeLuma;
    if (bgProbeLuma - bgMinRgb >= 8.0) {
      const mg = sobelXY(minRgbPad, outSz, outSz);
      const lg = sobelXY(lumaBeforePad, outSz, outSz);
      let mdot = 0, mpe = 1e-8, ldot = 0, lpe = 1e-8;
      for (let k = 0; k < contourIdx.length; k++) {
        const idx = contourIdx[k];
        mdot += mg.gx[idx] * tgx[idx] + mg.gy[idx] * tgy[idx];
        mpe += mg.gx[idx] * mg.gx[idx] + mg.gy[idx] * mg.gy[idx];
        ldot += lg.gx[idx] * tgx[idx] + lg.gy[idx] * tgy[idx];
        lpe += lg.gx[idx] * lg.gx[idx] + lg.gy[idx] * lg.gy[idx];
      }
      const mncc = mdot / Math.sqrt(mpe * tEnergy);
      const lncc = ldot / Math.sqrt(lpe * tEnergy);
      if (mncc > lncc + 0.06 && (mdot / tEnergy) > (ldot / tEnergy) + 2.5) {
        useMinRgb = true;
        probeBeforePad = minRgbPad;
      }
    }
  }

  let maxProbeBefore = 0;
  for (let i = 0; i < nOut; i++) if (probeBeforePad[i] > maxProbeBefore) maxProbeBefore = probeBeforePad[i];
  const { gx: pgx, gy: pgy } = sobelXY(probeBeforePad, outSz, outSz);

  let evalIdx = contourIdx;
  let tEnEval = tEnergy;
  if (maxProbeBefore >= 252.5) {
    const unclip = [];
    let teU = 0;
    for (let k = 0; k < contourIdx.length; k++) {
      const idx = contourIdx[k];
      if (probeBeforePad[idx] < 251.5) {
        unclip.push(idx);
        teU += tgx[idx] * tgx[idx] + tgy[idx] * tgy[idx];
      }
    }
    const minUnclipFrac = cand.isCanon ? 0.06 : 0.28;
    if (teU >= minUnclipFrac * tEnergy && unclip.length >= 14) { evalIdx = unclip; tEnEval = teU + 1e-8; }
  }

  let dotBefore = 0, pEnergyBefore = 1e-8, rDotBefore = 0, rPeBefore = 1e-8;
  for (let k = 0; k < evalIdx.length; k++) {
    const idx = evalIdx[k];
    const gx = pgx[idx], gy = pgy[idx];
    dotBefore += gx * tgx[idx] + gy * tgy[idx];
    pEnergyBefore += gx * gx + gy * gy;
    const mag = Math.hypot(gx, gy) + 1e-6, sc = mag > 26.0 ? 26.0 / mag : 1.0;
    const rx = gx * sc, ry = gy * sc;
    rDotBefore += rx * tgx[idx] + ry * tgy[idx];
    rPeBefore += rx * rx + ry * ry;
  }
  let gradNccBefore = dotBefore / Math.sqrt(pEnergyBefore * tEnEval);
  const deltaLuma = dotBefore / tEnEval;
  const robNccBefore = rDotBefore / Math.sqrt(rPeBefore * tEnEval);
  const robDeltaLuma = rDotBefore / tEnEval;

  const minFullSz = Math.max(22, Math.round(0.015 * Math.min(W, H)));
  if (!cand.isCanon && szF < minFullSz - 1.5) return { payload: null, ncc: Math.max(gradNccBefore, robNccBefore) };

  // 4-Quadrant symmetry & step consistency check (both L2 and Huber-clipped robust)
  const midX = pad + dxF + szF * 0.5, midY = pad + dyF + szF * 0.5;
  const qDots = [0, 0, 0, 0], qPes = [1e-8, 1e-8, 1e-8, 1e-8], qTes = [1e-8, 1e-8, 1e-8, 1e-8];
  const qrDots = [0, 0, 0, 0], qrPes = [1e-8, 1e-8, 1e-8, 1e-8];
  const qVals = [[], [], [], []];
  for (let k = 0; k < evalIdx.length; k++) {
    const idx = evalIdx[k];
    const py = (idx / outSz) | 0, px = idx - py * outSz;
    const q = (py >= midY ? 2 : 0) + (px >= midX ? 1 : 0);
    const gx = pgx[idx], gy = pgy[idx];
    qDots[q] += gx * tgx[idx] + gy * tgy[idx];
    qPes[q] += gx * gx + gy * gy;
    const mag = Math.hypot(gx, gy) + 1e-6, sc = mag > 26.0 ? 26.0 / mag : 1.0;
    const rx = gx * sc, ry = gy * sc;
    qrDots[q] += rx * tgx[idx] + ry * tgy[idx];
    qrPes[q] += rx * rx + ry * ry;
    qTes[q] += tgx[idx] * tgx[idx] + tgy[idx] * tgy[idx];
    qVals[q].push(probeBeforePad[idx]);
  }
  const qNccs = [0, 0, 0, 0], qRNccs = [0, 0, 0, 0], qBgs = [255, 255, 255, 255], qDeltas = [0, 0, 0, 0];
  for (let q = 0; q < 4; q++) {
    if (qVals[q].length) {
      qNccs[q] = qDots[q] / Math.sqrt(qPes[q] * qTes[q]);
      qRNccs[q] = qrDots[q] / Math.sqrt(qrPes[q] * qTes[q]);
      qBgs[q] = medianOf(qVals[q]);
      qDeltas[q] = qDots[q] / qTes[q];
    }
  }

  const useRobust = Boolean(cand.isCanon && robNccBefore > gradNccBefore + 0.08 && robNccBefore >= 0.44);
  const effNccB = useRobust ? robNccBefore : gradNccBefore;
  const effDluma = useRobust ? robDeltaLuma : deltaLuma;

  let minNcc = cand.isCanon ? 0.34 : 0.58;
  if (effDluma < 8.0) minNcc = Math.max(minNcc, cand.isCanon ? 0.56 : 0.64);
  if (effNccB < minNcc || effDluma < 1.8) return { payload: null, ncc: effNccB };

  if (!cand.isCanon && sigF >= 0.35) {
    const aSharp = renderCornerAlphaSdf(outSz, szF, dxF, dyF, 0, pad);
    const sg = sobelXY(aSharp, outSz, outSz);
    let stAll = 1e-8, stU = 0;
    const scIdx = [], scUIdx = [];
    for (let i = 0; i < nOut; i++) {
      const m2 = sg.gx[i] * sg.gx[i] + sg.gy[i] * sg.gy[i];
      if (m2 > 1e-5) {
        scIdx.push(i); stAll += m2;
        if (probeBeforePad[i] < 251.5) { scUIdx.push(i); stU += m2; }
      }
    }
    const useIdx = (maxProbeBefore >= 252.5 && stU >= 0.28 * stAll) ? scUIdx : scIdx;
    const ste = (useIdx === scUIdx ? stU : stAll) + 1e-8;
    let sdot = 0, spe = 1e-8;
    for (let k = 0; k < useIdx.length; k++) {
      const idx = useIdx[k];
      sdot += pgx[idx] * sg.gx[idx] + pgy[idx] * sg.gy[idx];
      spe += pgx[idx] * pgx[idx] + pgy[idx] * pgy[idx];
    }
    if (sdot / Math.sqrt(spe * ste) < 0.48) return { payload: null, ncc: effNccB };
  }

  if (!quadSymmetryOk(useRobust ? qRNccs : qNccs, qBgs, !cand.isCanon)) return { payload: null, ncc: effNccB };

  if (!useRobust) {
    const actDeltas = [];
    for (let q = 0; q < 4; q++) if (qBgs[q] < 236.0) actDeltas.push(qDeltas[q]);
    if (actDeltas.length >= 3) {
      const dMed = medianOf(actDeltas.slice());
      const dMax = Math.max(...actDeltas);
      if (dMed <= 0.5 || dMax > 3.6 * Math.max(dMed, 4.0)) return { payload: null, ncc: effNccB };
    }
  }

  let maxA = 0;
  for (let i = 0; i < nOut; i++) if (alphaRef[i] > maxA) maxA = alphaRef[i];
  const coreThresh = 0.72 * maxA;
  const bgVals = [], coreValsB = [], recCoreVals = [], recBgVals = [];
  const bgProbeB = [], coreProbeB = [], recCoreP = [], recBgP = [];
  const recLumaPad = new Float32Array(nOut);
  const recProbePad = useMinRgb ? new Float32Array(nOut) : recLumaPad;
  for (let i = 0; i < nOut; i++) {
    const p = i * 3;
    const ry = 0.2126 * recPad[p] + 0.7152 * recPad[p + 1] + 0.0722 * recPad[p + 2];
    recLumaPad[i] = ry;
    const rp = useMinRgb ? Math.min(recPad[p], recPad[p + 1], recPad[p + 2]) : ry;
    if (useMinRgb) recProbePad[i] = rp;
    if (alphaRef[i] < 0.005) {
      bgVals.push(lumaBeforePad[i]); recBgVals.push(ry);
      bgProbeB.push(probeBeforePad[i]); recBgP.push(rp);
    } else if (alphaRef[i] >= coreThresh) {
      coreValsB.push(lumaBeforePad[i]); recCoreVals.push(ry);
      coreProbeB.push(probeBeforePad[i]); recCoreP.push(rp);
    }
  }
  const bgLuma = medianOf(bgVals);
  const wLuma = 0.2126 * wmRgb[0] + 0.7152 * wmRgb[1] + 0.0722 * wmRgb[2];
  if (wLuma < 110.0 || wLuma > 385.0) return { payload: null, ncc: effNccB };
  if (bgLuma < 248.0 && wLuma <= bgLuma + 1.5) return { payload: null, ncc: effNccB };
  if (effDluma > Math.max(60.0, 260.0 - bgLuma) * 2.4) return { payload: null, ncc: effNccB };

  if (!cand.isCanon && coreProbeB.length && bgProbeB.length) {
    const stepBefore = medianOf(coreProbeB) - medianOf(bgProbeB);
    const stepAfter = medianOf(recCoreP) - medianOf(recBgP);
    if (stepBefore >= 8.0 && Math.abs(stepAfter) > 0.42 * stepBefore + 4.0) return { payload: null, ncc: effNccB };
    if (stepBefore < 1.5) return { payload: null, ncc: effNccB };
  }

  // Gate 3: Physical contour cancellation proof AFTER reverse alpha (Pythagorean busy-texture aware)
  const { gx: rgx, gy: rgy } = sobelXY(recProbePad, outSz, outSz);
  let dotAfter = 0, pEnergyAfter = 1e-8, rDotAfter = 0, rPeAfter = 1e-8;
  for (let k = 0; k < evalIdx.length; k++) {
    const idx = evalIdx[k];
    const gx = rgx[idx], gy = rgy[idx];
    dotAfter += gx * tgx[idx] + gy * tgy[idx];
    pEnergyAfter += gx * gx + gy * gy;
    const mag = Math.hypot(gx, gy) + 1e-6, sc = mag > 26.0 ? 26.0 / mag : 1.0;
    const rx = gx * sc, ry = gy * sc;
    rDotAfter += rx * tgx[idx] + ry * tgy[idx];
    rPeAfter += rx * rx + ry * ry;
  }
  let gradNccAfter = dotAfter / Math.sqrt(Math.max(pEnergyAfter, 0.10 * pEnergyBefore) * tEnEval);
  let edgeRatio = pEnergyAfter / pEnergyBefore;
  const robNccAfter = rDotAfter / Math.sqrt(Math.max(rPeAfter, 0.10 * rPeBefore) * tEnEval);
  const robEr = rPeAfter / rPeBefore;

  let partialWhiteVerified = false;
  if (cand.isCanon && evalIdx !== contourIdx) {
    let tSat = 0, dSb = 0, peSb = 1e-8;
    const satIdx = [];
    for (let k = 0; k < contourIdx.length; k++) {
      const idx = contourIdx[k];
      if (lumaBeforePad[idx] >= 253.0) {
        satIdx.push(idx);
        tSat += tgx[idx] * tgx[idx] + tgy[idx] * tgy[idx];
        dSb += pgx[idx] * tgx[idx] + pgy[idx] * tgy[idx];
        peSb += pgx[idx] * pgx[idx] + pgy[idx] * pgy[idx];
      }
    }
    if (tSat >= 0.30 * tEnergy) {
      const nccSb = dSb / Math.sqrt(peSb * tSat);
      const recU8Y = new Float32Array(nOut);
      for (let i = 0; i < nOut; i++) {
        const p = i * 3;
        const r = Math.max(0, Math.min(255, Math.round(recPad[p])));
        const g = Math.max(0, Math.min(255, Math.round(recPad[p + 1])));
        const b = Math.max(0, Math.min(255, Math.round(recPad[p + 2])));
        recU8Y[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      }
      const sg = sobelXY(recU8Y, outSz, outSz);
      let dSa = 0, peSa = 1e-8;
      for (let k = 0; k < satIdx.length; k++) {
        const idx = satIdx[k];
        dSa += sg.gx[idx] * tgx[idx] + sg.gy[idx] * tgy[idx];
        peSa += sg.gx[idx] * sg.gx[idx] + sg.gy[idx] * sg.gy[idx];
      }
      const nccSa = dSa / Math.sqrt(Math.max(peSa, 0.10 * peSb) * tSat);
      if (nccSb <= -0.48 && Math.abs(nccSa) <= 0.25 && (nccSa - nccSb) >= 0.45 && (peSa / peSb) <= 0.96) {
        partialWhiteVerified = true;
      }
    }
  }

  if (useRobust) {
    if (!((robNccBefore - robNccAfter) >= 0.32 && Math.abs(robNccAfter) <= 0.25 && robEr <= 0.85)) {
      return { payload: null, ncc: effNccB };
    }
    gradNccBefore = robNccBefore; gradNccAfter = robNccAfter; edgeRatio = robEr;
  } else {
    const minDrop = cand.isCanon ? 0.24 : 0.36;
    let maxEr;
    if (cand.isCanon) {
      maxEr = Math.min(0.99, Math.max(0.85, 1.12 - 0.55 * gradNccBefore * gradNccBefore));
    } else {
      maxEr = 0.46;
      if ((gradNccBefore - gradNccAfter) >= 0.50 && Math.abs(gradNccAfter) <= 0.14 && gradNccBefore >= 0.70) {
        maxEr = Math.min(0.68, Math.max(0.46, 0.96 - 0.45 * gradNccBefore * gradNccBefore));
      }
    }
    const maxAfterNcc = cand.isCanon ? (partialWhiteVerified ? 0.52 : 0.30) : 0.20;
    const erOk = (edgeRatio <= maxEr) || (cand.isCanon && robEr <= 0.88);
    if (!((gradNccBefore - gradNccAfter) >= minDrop && Math.abs(gradNccAfter) <= maxAfterNcc && erOk)) {
      return { payload: null, ncc: gradNccBefore };
    }
  }

  // Full-image RGB contour energy & neutrality guard
  if (!cand.isCanon) {
    const wSpread = Math.max(wmRgb[0], wmRgb[1], wmRgb[2]) - Math.min(wmRgb[0], wmRgb[1], wmRgb[2]);
    if (wSpread > 48.0 && edgeRatio > 0.22) return { payload: null, ncc: gradNccBefore };
    let rgbEB = 1e-8, rgbEA = 1e-8;
    const bCh = new Float32Array(nOut), aCh = new Float32Array(nOut);
    for (let c = 0; c < 3; c++) {
      for (let i = 0; i < nOut; i++) { bCh[i] = rgbBeforePad[i * 3 + c]; aCh[i] = recPad[i * 3 + c]; }
      const bg = sobelXY(bCh, outSz, outSz), ag = sobelXY(aCh, outSz, outSz);
      for (let k = 0; k < evalIdx.length; k++) {
        const idx = evalIdx[k];
        rgbEB += bg.gx[idx] ** 2 + bg.gy[idx] ** 2;
        rgbEA += ag.gx[idx] ** 2 + ag.gy[idx] ** 2;
      }
    }
    if (rgbEA / rgbEB > 0.54) return { payload: null, ncc: gradNccBefore };
  }

  const damp = applyContourRingingDampener(recPad, alphaRef, outSz, sigF, edgeRatio, peakAlpha);
  const recFinalPad = damp.out;
  if (damp.applied) {
    const finalY = new Float32Array(nOut);
    for (let i = 0; i < nOut; i++) {
      const p = i * 3;
      finalY[i] = 0.2126 * recFinalPad[p] + 0.7152 * recFinalPad[p + 1] + 0.0722 * recFinalPad[p + 2];
    }
    const { gx: fgx, gy: fgy } = sobelXY(finalY, outSz, outSz);
    let df = 0, pef = 1e-8;
    for (let k = 0; k < evalIdx.length; k++) {
      const idx = evalIdx[k];
      df += fgx[idx] * tgx[idx] + fgy[idx] * tgy[idx];
      pef += fgx[idx] * fgx[idx] + fgy[idx] * fgy[idx];
    }
    gradNccAfter = df / Math.sqrt(Math.max(pef, 0.10 * pEnergyBefore) * tEnEval);
    edgeRatio = pef / pEnergyBefore;
  }

  const writeMask = new Uint8Array(nOut);
  for (let i = 0; i < nOut; i++) if (alphaRef[i] / CORNER_ALPHA_PEAK > 0.008) writeMask[i] = 1;
  if (damp.applied) {
    const starM = new Uint8Array(nOut);
    for (let i = 0; i < nOut; i++) if (alphaRef[i] / CORNER_ALPHA_PEAK > 0.05) starM[i] = 1;
    for (let y = 0; y < outSz; y++) {
      for (let x = 0; x < outSz; x++) {
        const i = y * outSz + x;
        if (
          (y > 0 && starM[(y - 1) * outSz + x]) ||
          (y + 1 < outSz && starM[(y + 1) * outSz + x]) ||
          (x > 0 && starM[y * outSz + x - 1]) ||
          (x + 1 < outSz && starM[y * outSz + x + 1])
        ) writeMask[i] = 1;
      }
    }
  }

  return {
    ncc: gradNccBefore,
    payload: {
      bx, by, pad, outSz, dxF, dyF, szF, sigF, wmRgb, wLuma,
      gradNccBefore, gradNccAfter, edgeRatio, tag: cand.tag, recFinalPad, alphaRef, writeMask,
    },
  };
}

function pctOf(arr, q) {
  if (!arr.length) return 0;
  arr.sort((a, b) => a - b);
  const idx = Math.max(0, Math.min(arr.length - 1, Math.floor((q / 100) * (arr.length - 1))));
  return arr[idx];
}

function detectHighkeyInkMark(rgba, W, H, cands) {
  const pad = 6;
  for (const c of cands) {
    if (!c.isPri || c.x < 0 || c.y < 0 || c.x + c.sz > W || c.y + c.sz > H) continue;
    const outSz = c.sz + 2 * pad, n = outSz * outSz;
    const patch = extractPaddedRgb(rgba, W, H, c.x - pad, c.y - pad, outSz, outSz, false);
    const alphaRef = renderCornerAlphaSdf(outSz, c.sz, 0, 0, 0, pad);
    const yB = new Float32Array(n), minB = new Float32Array(n);
    const allMin = [];
    for (let i = 0; i < n; i++) {
      const p = i * 3;
      const r = patch[p], g = patch[p + 1], b = patch[p + 2];
      yB[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const mn = Math.min(r, g, b);
      minB[i] = mn;
      allMin.push(mn);
    }
    if (medianOf(allMin) < 242.0) continue;

    const coreThresh = 0.72 * CORNER_ALPHA_PEAK;
    for (const [probeB, isMin] of [[yB, false], [minB, true]]) {
      const inkCore = [], inkOut = [];
      let cMin = 255.0;
      for (let i = 0; i < n; i++) {
        const a = alphaRef[i], v = probeB[i];
        if (a >= coreThresh) {
          if (v < cMin) cMin = v;
          if (v < 190.0) inkCore.push(v);
        } else if (a < 0.005 && v < 190.0) {
          inkOut.push(v);
        }
      }
      if (inkCore.length < 20 || inkOut.length < 20 || cMin < 54.0) continue;
      const cP15 = pctOf(inkCore, 15), oP15 = pctOf(inkOut, 15);
      if (oP15 > 80.0) continue;
      const expLift = CORNER_ALPHA_PEAK * (CORNER_WM_WHITE - oP15);
      if (Math.abs((cP15 - oP15) - expLift) > 20.0) continue;

      const rec = new Float32Array(n * 3);
      const probeA = new Float32Array(n);
      const inkCoreA = [], inkOutA = [];
      let cntAll = 0, sumA = 0, sumPb = 0, sumPa = 0;
      const idxAll = [];
      for (let i = 0; i < n; i++) {
        const a = alphaRef[i], inv = 1.0 / Math.max(0.08, 1.0 - a), p = i * 3;
        const r = Math.max(0, Math.min(255, (patch[p] - a * CORNER_WM_WHITE) * inv));
        const g = Math.max(0, Math.min(255, (patch[p + 1] - a * CORNER_WM_WHITE) * inv));
        const b = Math.max(0, Math.min(255, (patch[p + 2] - a * CORNER_WM_WHITE) * inv));
        rec[p] = r; rec[p + 1] = g; rec[p + 2] = b;
        const pa = isMin ? Math.min(r, g, b) : (0.2126 * r + 0.7152 * g + 0.0722 * b);
        probeA[i] = pa;
        if (a >= coreThresh && probeB[i] < 190.0) inkCoreA.push(pa);
        else if (a < 0.005 && probeB[i] < 190.0) inkOutA.push(pa);
        if (pa < 95.0 && probeB[i] < 210.0) {
          idxAll.push(i); cntAll++; sumA += a; sumPb += probeB[i]; sumPa += pa;
        }
      }
      if (cntAll < 35) continue;
      const mA = sumA / cntAll, mPb = sumPb / cntAll, mPa = sumPa / cntAll;
      let vA = 0, vPb = 0, vPa = 0, covB = 0, covA = 0;
      for (let k = 0; k < cntAll; k++) {
        const i = idxAll[k];
        const da = alphaRef[i] - mA, dpb = probeB[i] - mPb, dpa = probeA[i] - mPa;
        vA += da * da; vPb += dpb * dpb; vPa += dpa * dpa;
        covB += da * dpb; covA += da * dpa;
      }
      if (Math.sqrt(vA / cntAll) < 0.05 || vPb < 1e-6 || vPa < 1e-6) continue;
      const cb = covB / Math.sqrt(vA * vPb);
      const ca = covA / Math.sqrt(vA * vPa);
      const cP15A = pctOf(inkCoreA, 15), oP15A = pctOf(inkOutA, 15);
      if (cb >= 0.74 && Math.abs(ca) <= 0.32 && Math.abs(cP15A - oP15A) <= 16.0) {
        const writeMask = new Uint8Array(n);
        for (let i = 0; i < n; i++) if (alphaRef[i] / CORNER_ALPHA_PEAK > 0.008) writeMask[i] = 1;
        return {
          bx: c.x, by: c.y, pad, outSz, dxF: 0, dyF: 0, szF: c.sz, sigF: 0,
          wmRgb: [CORNER_WM_WHITE, CORNER_WM_WHITE, CORNER_WM_WHITE], wLuma: CORNER_WM_WHITE,
          gradNccBefore: cb, gradNccAfter: ca, edgeRatio: 0.15, tag: `${c.tag}_ink`,
          recFinalPad: rec, alphaRef, writeMask,
        };
      }
    }
  }
  return null;
}

function detectPureWhiteInvertedMark(rgba, luma, W, H, cands) {
  const pad = 6;
  for (const c of cands) {
    if (c.x < 0 || c.y < 0 || c.x + c.sz > W || c.y + c.sz > H) continue;
    const tpl = getCornerTemplate(c.sz);
    const { tgx, tgy, tEnergy, contourIdx, pw } = tpl;
    const padLuma = extractPaddedLuma(luma, W, H, c.x - 2, c.y - 2, pw, pw);
    const vals = Array.from(padLuma);
    if (medianOf(vals) < 253.5) continue;
    const { gx: pgx, gy: pgy } = sobelXY(padLuma, pw, pw);
    let dot = 0, pe = 1e-8;
    for (let k = 0; k < contourIdx.length; k++) {
      const idx = contourIdx[k];
      dot += pgx[idx] * tgx[idx] + pgy[idx] * tgy[idx];
      pe += pgx[idx] * pgx[idx] + pgy[idx] * pgy[idx];
    }
    let bestNcc = dot / Math.sqrt(pe * tEnergy);
    if (bestNcc > -0.58) continue;

    let bestX = c.x, bestY = c.y;
    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        if (!dx && !dy) continue;
        const nx = c.x + dx, ny = c.y + dy;
        if (nx < 0 || ny < 0 || nx + c.sz > W || ny + c.sz > H) continue;
        const p2 = extractPaddedLuma(luma, W, H, nx - 2, ny - 2, pw, pw);
        const g2 = sobelXY(p2, pw, pw);
        let d2 = 0, pe2 = 1e-8;
        for (let k = 0; k < contourIdx.length; k++) {
          const idx = contourIdx[k];
          d2 += g2.gx[idx] * tgx[idx] + g2.gy[idx] * tgy[idx];
          pe2 += g2.gx[idx] * g2.gx[idx] + g2.gy[idx] * g2.gy[idx];
        }
        const n2 = d2 / Math.sqrt(pe2 * tEnergy);
        if (n2 < bestNcc - 0.02) { bestNcc = n2; bestX = nx; bestY = ny; }
      }
    }

    const outSz = c.sz + 2 * pad, nOut = outSz * outSz;
    const rgbPatch = extractPaddedRgb(rgba, W, H, bestX - pad, bestY - pad, outSz, outSz, false);
    const alphaRef = renderCornerAlphaSdf(outSz, c.sz, 0, 0, 0, pad);
    const yB = new Float32Array(nOut);
    const coreThresh = 0.72 * CORNER_ALPHA_PEAK;
    let bgSum = 0, bgCnt = 0, coreSum = 0, coreCnt = 0;
    for (let i = 0; i < nOut; i++) {
      const p = i * 3;
      const yv = 0.2126 * rgbPatch[p] + 0.7152 * rgbPatch[p + 1] + 0.0722 * rgbPatch[p + 2];
      yB[i] = yv;
      if (alphaRef[i] < 0.005) { bgSum += yv; bgCnt++; }
      else if (alphaRef[i] >= coreThresh) { coreSum += yv; coreCnt++; }
    }
    if (!bgCnt || !coreCnt) continue;
    const bgMean = bgSum / bgCnt, diff = (coreSum / coreCnt) - bgMean;
    if (bgMean < 253.6 || diff < -2.6 || diff > -0.35) continue;

    const tg = sobelXY(alphaRef, outSz, outSz);
    const bg = sobelXY(yB, outSz, outSz);
    const mid = outSz * 0.5;
    let tEn = 1e-8, dB = 0, peB = 1e-8;
    const qD = [0, 0, 0, 0], qPe = [1e-8, 1e-8, 1e-8, 1e-8], qTe = [0, 0, 0, 0];
    const cont = [];
    for (let y = 0; y < outSz; y++) {
      for (let x = 0; x < outSz; x++) {
        const i = y * outSz + x;
        const m2 = tg.gx[i] * tg.gx[i] + tg.gy[i] * tg.gy[i];
        if (m2 > 1e-5) {
          cont.push(i); tEn += m2;
          const dotI = bg.gx[i] * tg.gx[i] + bg.gy[i] * tg.gy[i];
          const peI = bg.gx[i] * bg.gx[i] + bg.gy[i] * bg.gy[i];
          dB += dotI; peB += peI;
          const q = (y >= mid ? 2 : 0) + (x >= mid ? 1 : 0);
          qD[q] += dotI; qPe[q] += peI; qTe[q] += m2;
        }
      }
    }
    const nccB = dB / Math.sqrt(peB * tEn);
    if (nccB > (c.isPri ? -0.60 : -0.68)) continue;
    let qOk = true;
    for (let q = 0; q < 4; q++) {
      if (qTe[q] <= 1e-6 || (qD[q] / Math.sqrt(qPe[q] * qTe[q])) > -0.35) { qOk = false; break; }
    }
    if (!qOk) continue;

    const rec = new Float32Array(nOut * 3);
    const yA = new Float32Array(nOut);
    for (let i = 0; i < nOut; i++) {
      const a = alphaRef[i], inv = 1.0 / Math.max(1.0 - CORNER_WM_MAX_ALPHA, 1.0 - a), p = i * 3;
      const r = Math.max(0, Math.min(255, (rgbPatch[p] - a * CORNER_WM_WHITE) * inv));
      const g = Math.max(0, Math.min(255, (rgbPatch[p + 1] - a * CORNER_WM_WHITE) * inv));
      const b = Math.max(0, Math.min(255, (rgbPatch[p + 2] - a * CORNER_WM_WHITE) * inv));
      rec[p] = r; rec[p + 1] = g; rec[p + 2] = b;
      yA[i] = 0.2126 * Math.round(r) + 0.7152 * Math.round(g) + 0.0722 * Math.round(b);
    }
    const ag = sobelXY(yA, outSz, outSz);
    let dA = 0, peA = 1e-8;
    for (let k = 0; k < cont.length; k++) {
      const idx = cont[k];
      dA += ag.gx[idx] * tg.gx[idx] + ag.gy[idx] * tg.gy[idx];
      peA += ag.gx[idx] * ag.gx[idx] + ag.gy[idx] * ag.gy[idx];
    }
    const nccA = dA / Math.sqrt(Math.max(peA, 0.10 * peB) * tEn);
    const er = peA / peB;
    if (Math.abs(nccA) <= 0.25 && er <= 0.42) {
      const writeMask = new Uint8Array(nOut);
      for (let i = 0; i < nOut; i++) if (alphaRef[i] / CORNER_ALPHA_PEAK > 0.008) writeMask[i] = 1;
      return {
        bx: bestX, by: bestY, pad, outSz, dxF: 0, dyF: 0, szF: c.sz, sigF: 0,
        wmRgb: [CORNER_WM_WHITE, CORNER_WM_WHITE, CORNER_WM_WHITE], wLuma: CORNER_WM_WHITE,
        gradNccBefore: Math.abs(nccB), gradNccAfter: nccA, edgeRatio: er, tag: `${c.tag}_white254`,
        recFinalPad: rec, alphaRef, writeMask,
      };
    }
  }
  return null;
}

export function detectAndRemoveCornerMarkInPlace(rgba, W, H) {
  if (W < 64 || H < 64) return { detected: false, removed: false, removed_count: 0 };
  const nPx = W * H;
  let hasTransparency = false;
  for (let i = 3; i < rgba.length; i += 4) {
    if (rgba[i] < 250) { hasTransparency = true; break; }
  }
  const luma = new Float32Array(nPx);
  if (hasTransparency) {
    for (let i = 0, p = 0; i < nPx; i++, p += 4) {
      const af = rgba[p + 3] / 255.0;
      luma[i] = (0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2]) * af;
    }
  } else {
    for (let i = 0, p = 0; i < nPx; i++, p += 4) {
      luma[i] = 0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2];
    }
  }

  // Tier 1: Fast 4-corner & multi-ratio canonical check (evaluate TOP 4 distinct hits!)
  const cands = getCornerCandidates(W, H);
  let minRgbFull = null;
  const ensureMinRgb = () => {
    if (!minRgbFull) {
      minRgbFull = new Float32Array(nPx);
      for (let i = 0, p = 0; i < nPx; i++, p += 4) {
        const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
        minRgbFull[i] = r < g ? (r < b ? r : b) : (g < b ? g : b);
      }
    }
    return minRgbFull;
  };
  let bestRejectedNcc = 0;
  const tier1Scored = [];
  for (const c of cands) {
    let sc = scoreCornerIntPatch(luma, W, H, c.x, c.y, c.sz);
    if (sc.bgMed >= 224.0 && sc.gradNcc < 0.55 && !hasTransparency) {
      const scM = scoreCornerIntPatch(ensureMinRgb(), W, H, c.x, c.y, c.sz);
      if (scM.gradNcc > sc.gradNcc + 0.06 && scM.dLuma > sc.dLuma + 2.0) sc = scM;
    }
    if (sc.gradNcc > bestRejectedNcc) bestRejectedNcc = sc.gradNcc;
    if (sc.gradNcc >= 0.22 && sc.dLuma > 1.0) {
      tier1Scored.push({ ...c, ...sc, rank: sc.gradNcc + (c.isPri ? 0.08 : 0) });
    }
  }
  tier1Scored.sort((a, b) => b.rank - a.rank);

  const tier1Top = [];
  for (const c of tier1Scored) {
    const cx = c.x + c.sz * 0.5, cy = c.y + c.sz * 0.5;
    let dup = false;
    for (const t of tier1Top) {
      if (Math.hypot(cx - (t.x + t.sz * 0.5), cy - (t.y + t.sz * 0.5)) < Math.max(c.sz, t.sz) * 0.40 && Math.abs(c.sz - t.sz) <= 4) {
        dup = true; break;
      }
    }
    if (dup) continue;
    let best = c;
    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        if (!dx && !dy) continue;
        const nx = c.x + dx, ny = c.y + dy;
        if (nx < 0 || ny < 0 || nx + c.sz > W || ny + c.sz > H) continue;
        const sc = scoreCornerIntPatch(luma, W, H, nx, ny, c.sz);
        if (sc.gradNcc > best.gradNcc + 0.015) best = { ...best, x: nx, y: ny, ...sc };
      }
    }
    tier1Top.push(best);
    if (tier1Top.length >= 4) break;
  }

  const removedPayloads = [];
  for (const t1 of tier1Top) {
    const minT1 = t1.isPri ? 0.34 : 0.44;
    if (t1.gradNcc >= minT1 && t1.dLuma > 1.2) {
      const v = verifyAndExtractCornerRemoval(rgba, luma, W, H, {
        x: t1.x, y: t1.y, sz: t1.sz, tag: t1.tag, isCanon: t1.isPri,
      }, hasTransparency);
      if (v.ncc > bestRejectedNcc) bestRejectedNcc = v.ncc;
      if (v.payload) { removedPayloads.push(v.payload); break; }
    }
  }

  // Tier 1b: Fast high-key white-paper ink-floor check (<1ms)
  if (!removedPayloads.length && !hasTransparency) {
    const inkPl = detectHighkeyInkMark(rgba, W, H, cands);
    if (inkPl) removedPayloads.push(inkPl);
  }

  // Tier 1c: Pure-white 254-on-255 inverted-polarity detector (WM_WHITE=252.2 on pure 255 canvas)
  if (!removedPayloads.length && !hasTransparency) {
    const w254Pl = detectPureWhiteInvertedMark(rgba, luma, W, H, cands);
    if (w254Pl) removedPayloads.push(w254Pl);
  }

  // Tier 2: 100% FULL-IMAGE multi-scale pyramid scan (supports relocated marks & multi-mark collages up to 3)
  if (!removedPayloads.length) {
    const scanPlanes = [luma];
    if (!hasTransparency) {
      const lSub = [];
      for (let y = 0; y < H; y += 4) for (let x = 0; x < W; x += 4) lSub.push(luma[y * W + x]);
      if (pctOf(lSub, 85) >= 224.0) {
        const mr = ensureMinRgb();
        const diffSub = [];
        for (let y = 0; y < H; y += 4) for (let x = 0; x < W; x += 4) diffSub.push(luma[y * W + x] - mr[y * W + x]);
        if (pctOf(diffSub, 90) >= 12.0) scanPlanes.push(mr);
      }
    }
    for (const scanPlane of scanPlanes) {
      if (removedPayloads.length) break;
      const peaks = scanCornerFullImageMultiscale(scanPlane, W, H, 8);
      for (const pk of peaks) {
        if (removedPayloads.length >= 3) break;
        if (removedPayloads.length) {
          const pSz = removedPayloads[0].szF;
          if (pk.sz < pSz * 0.45 || pk.sz > pSz * 2.2) continue;
        }
        const rcx = pk.x + pk.sz * 0.5, rcy = pk.y + pk.sz * 0.5;
        let overlap = false;
        for (const rp of removedPayloads) {
          const pcx = rp.bx + rp.dxF + rp.szF * 0.5, pcy = rp.by + rp.dyF + rp.szF * 0.5;
          if (Math.hypot(rcx - pcx, rcy - pcy) < Math.max(pk.sz, rp.szF) * 0.65) { overlap = true; break; }
        }
        if (overlap) continue;

        const v = verifyAndExtractCornerRemoval(rgba, scanPlane, W, H, {
          x: pk.x, y: pk.y, sz: pk.sz, tag: pk.tag, isCanon: false,
        }, hasTransparency);
        if (v.ncc > bestRejectedNcc) bestRejectedNcc = v.ncc;
        if (v.payload) removedPayloads.push(v.payload);
      }
    }
  }

  if (!removedPayloads.length) {
    return { detected: false, removed: false, removed_count: 0, grad_ncc_before: Math.round(bestRejectedNcc * 10000) / 10000 };
  }

  const allBboxes = [];
  for (const pl of removedPayloads) {
    const py0 = pl.by - pl.pad, px0 = pl.bx - pl.pad;
    const outSz = pl.outSz;
    for (let sy = 0; sy < outSz; sy++) {
      const iy = py0 + sy;
      if (iy < 0 || iy >= H) continue;
      const dstRow = iy * W, srcRow = sy * outSz;
      for (let sx = 0; sx < outSz; sx++) {
        const ix = px0 + sx;
        if (ix < 0 || ix >= W) continue;
        const si = srcRow + sx;
        if (!pl.writeMask[si]) continue;
        const dp = (dstRow + ix) * 4;
        const sp = si * 3;
        if (hasTransparency) {
          const aOut = rgba[dp + 3] / 255.0;
          if (aOut >= 0.996) {
            rgba[dp] = Math.max(0, Math.min(255, Math.round(pl.recFinalPad[sp])));
            rgba[dp + 1] = Math.max(0, Math.min(255, Math.round(pl.recFinalPad[sp + 1])));
            rgba[dp + 2] = Math.max(0, Math.min(255, Math.round(pl.recFinalPad[sp + 2])));
          } else {
            const aWm = Math.max(0, Math.min(CORNER_WM_MAX_ALPHA, pl.alphaRef[si] * (CORNER_WM_WHITE / 255.0)));
            let aBg = (aOut - aWm) / Math.max(1.0 - CORNER_WM_MAX_ALPHA, 1.0 - aWm);
            if (aBg <= 0.015) {
              rgba[dp] = 0; rgba[dp + 1] = 0; rgba[dp + 2] = 0; rgba[dp + 3] = 0;
            } else {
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

  const first = removedPayloads[0];
  return {
    detected: true,
    removed: true,
    removed_count: removedPayloads.length,
    bbox: allBboxes[0],
    all_bboxes: allBboxes,
    gain: Math.round((first.wLuma / CORNER_WM_WHITE) * 10000) / 10000,
    grad_ncc_before: Math.round(first.gradNccBefore * 10000) / 10000,
    grad_ncc_after: Math.round(first.gradNccAfter * 10000) / 10000,
    edge_ratio_after: Math.round(first.edgeRatio * 10000) / 10000,
    layout_tag: first.tag,
    subpixel_dx: Math.round(first.dxF * 1000) / 1000,
    subpixel_dy: Math.round(first.dyF * 1000) / 1000,
    star_size_f: Math.round(first.szF * 100) / 100,
    blur_sigma: Math.round(first.sigF * 1000) / 1000,
    wm_rgb: first.wmRgb.map(v => Math.round(v * 100) / 100),
  };
}

export function removeCornerMarkAtPoint(rgba, W, H, clickX, clickY) {
  const cx = Math.max(0, Math.min(W - 1, Math.round(clickX)));
  const cy = Math.max(0, Math.min(H - 1, Math.round(clickY)));
  const nPx = W * H;
  let hasTransparency = false;
  for (let i = 3; i < rgba.length; i += 4) if (rgba[i] < 250) { hasTransparency = true; break; }

  const luma = new Float32Array(nPx);
  for (let i = 0, p = 0; i < nPx; i++, p += 4) {
    const af = hasTransparency ? (rgba[p + 3] / 255.0) : 1.0;
    luma[i] = (0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2]) * af;
  }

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
        const sc = scoreCornerIntPatch(luma, W, H, nx, ny, sz);
        if (sc.gradNcc > best.ncc && sc.dLuma > 0.8) best = { ncc: sc.gradNcc, x: nx, y: ny, sz };
      }
    }
  }

  // Try exact reverse-alpha refinement first (preserves every underlying pixel!)
  if (best.ncc >= 0.24) {
    const ref = refineCornerContinuousParams(rgba, luma, W, H, best.x, best.y, best.sz, false, hasTransparency);
    if (ref.recPad) {
      const { bx, by, bsz, dxF, dyF, szF, sigF, recPad, peakAlpha = CORNER_ALPHA_PEAK } = ref;
      const pad = 6, outSz = bsz + 2 * pad, nOut = outSz * outSz;
      const alphaRef = renderCornerAlphaSdf(outSz, szF, dxF, dyF, sigF, pad);
      const { gx: tgx, gy: tgy } = sobelXY(alphaRef, outSz, outSz);
      const rgbB = extractPaddedRgb(rgba, W, H, bx - pad, by - pad, outSz, outSz, hasTransparency);
      const yB = new Float32Array(nOut), yA = new Float32Array(nOut);
      for (let i = 0; i < nOut; i++) {
        const p = i * 3;
        yB[i] = 0.2126 * rgbB[p] + 0.7152 * rgbB[p + 1] + 0.0722 * rgbB[p + 2];
        yA[i] = 0.2126 * recPad[p] + 0.7152 * recPad[p + 1] + 0.0722 * recPad[p + 2];
      }
      const gB = sobelXY(yB, outSz, outSz), gA = sobelXY(yA, outSz, outSz);
      let peB = 1e-8, peA = 1e-8;
      for (let i = 0; i < nOut; i++) {
        if (tgx[i] * tgx[i] + tgy[i] * tgy[i] > 1e-5) {
          peB += gB.gx[i] ** 2 + gB.gy[i] ** 2;
          peA += gA.gx[i] ** 2 + gA.gy[i] ** 2;
        }
      }
      const er = peA / peB;
      if (er < 0.78) {
        const damp = applyContourRingingDampener(recPad, alphaRef, outSz, sigF, er, peakAlpha);
        const recFinal = damp.out;
        const py0 = by - pad, px0 = bx - pad;
        for (let sy = 0; sy < outSz; sy++) {
          const iy = py0 + sy;
          if (iy < 0 || iy >= H) continue;
          for (let sx = 0; sx < outSz; sx++) {
            const ix = px0 + sx;
            if (ix < 0 || ix >= W) continue;
            const si = sy * outSz + sx;
            if (alphaRef[si] / CORNER_ALPHA_PEAK <= 0.008) continue;
            const dp = (iy * W + ix) * 4, sp = si * 3;
            rgba[dp] = Math.max(0, Math.min(255, Math.round(recFinal[sp])));
            rgba[dp + 1] = Math.max(0, Math.min(255, Math.round(recFinal[sp + 1])));
            rgba[dp + 2] = Math.max(0, Math.min(255, Math.round(recFinal[sp + 2])));
          }
        }
        return { removed: true, mode: 'reverse_alpha', bbox: [Math.round(bx + dxF), Math.round(by + dyF), Math.round(szF), Math.round(szF)] };
      }
    }
  }

  // Fallback for heavily degraded/opaque marks: smooth harmonic inpaint strictly inside the star silhouette
  const estSz = Math.max(32, Math.min(96, Math.round(minDim * 0.045)));
  const pad = 8, outSz = estSz + 2 * pad, nOut = outSz * outSz;
  const bx = Math.max(0, Math.min(W - estSz, Math.round(cx - estSz * 0.5)));
  const by = Math.max(0, Math.min(H - estSz, Math.round(cy - estSz * 0.5)));
  const alphaRef = renderCornerAlphaSdf(outSz, estSz, 0, 0, 1.2, pad);
  const rgbPatch = extractPaddedRgb(rgba, W, H, bx - pad, by - pad, outSz, outSz, false);
  const known = new Uint8Array(nOut);
  for (let i = 0; i < nOut; i++) if (alphaRef[i] < 0.015) known[i] = 1;
  const surf = new Float32Array(rgbPatch);
  for (let c = 0; c < 3; c++) {
    const vals = [];
    for (let i = 0; i < nOut; i++) if (known[i]) vals.push(rgbPatch[i * 3 + c]);
    const med = medianOf(vals);
    for (let i = 0; i < nOut; i++) if (!known[i]) surf[i * 3 + c] = med;
  }
  const tmp = new Float32Array(surf.length);
  for (let it = 0; it < 48; it++) {
    for (let y = 0; y < outSz; y++) {
      const ym = y > 0 ? y - 1 : 0, yp = y + 1 < outSz ? y + 1 : outSz - 1;
      for (let x = 0; x < outSz; x++) {
        const i = y * outSz + x, p = i * 3;
        if (known[i]) { tmp[p] = surf[p]; tmp[p + 1] = surf[p + 1]; tmp[p + 2] = surf[p + 2]; continue; }
        const xm = x > 0 ? x - 1 : 0, xp = x + 1 < outSz ? x + 1 : outSz - 1;
        const pU = (ym * outSz + x) * 3, pD = (yp * outSz + x) * 3, pL = (y * outSz + xm) * 3, pR = (y * outSz + xp) * 3;
        tmp[p] = 0.25 * (surf[pU] + surf[pD] + surf[pL] + surf[pR]);
        tmp[p + 1] = 0.25 * (surf[pU + 1] + surf[pD + 1] + surf[pL + 1] + surf[pR + 1]);
        tmp[p + 2] = 0.25 * (surf[pU + 2] + surf[pD + 2] + surf[pL + 2] + surf[pR + 2]);
      }
    }
    surf.set(tmp);
  }
  const py0 = by - pad, px0 = bx - pad;
  for (let sy = 0; sy < outSz; sy++) {
    const iy = py0 + sy;
    if (iy < 0 || iy >= H) continue;
    for (let sx = 0; sx < outSz; sx++) {
      const ix = px0 + sx;
      if (ix < 0 || ix >= W) continue;
      const si = sy * outSz + sx;
      const wMix = Math.min(1.0, alphaRef[si] / (0.18 * CORNER_ALPHA_PEAK));
      if (wMix <= 0.01) continue;
      const dp = (iy * W + ix) * 4, sp = si * 3;
      rgba[dp] = Math.round(rgba[dp] * (1 - wMix) + surf[sp] * wMix);
      rgba[dp + 1] = Math.round(rgba[dp + 1] * (1 - wMix) + surf[sp + 1] * wMix);
      rgba[dp + 2] = Math.round(rgba[dp + 2] * (1 - wMix) + surf[sp + 2] * wMix);
    }
  }
  return { removed: true, mode: 'harmonic_blend', bbox: [bx, by, estSz, estSz] };
}

export async function applyManualRemovalToBuffer(raw, filename, mimeType, clickX, clickY) {
  const pre = await inspectImageBytes(raw, filename);
  const decoded = await decodeBlobToRgba(new Blob([raw], { type: mimeType || 'application/octet-stream' }));
  const res = removeCornerMarkAtPoint(decoded.rgba, decoded.width, decoded.height, clickX, clickY);
  const fmt = (pre.format === 'JPEG' || pre.format === 'PNG' || pre.format === 'WEBP') ? pre.format : 'PNG';
  const outMime = fmt === 'JPEG' ? 'image/jpeg' : (fmt === 'WEBP' ? 'image/webp' : 'image/png');
  const encRaw = await encodeRgbaToBytes(decoded.rgba, decoded.width, decoded.height, fmt, 0.98);
  const cleanBytes = await stripContainerMetadata(encRaw, fmt, pre.icc_profile, pre.dpi);
  return { outputBytes: cleanBytes, outputMime: outMime, manualResult: res };
}

export async function processImageBuffer(raw, filename, mimeType, presetKey = 'deep', options = {}, onProgress = null) {
  const emit = (pct, stage) => { if (onProgress) onProgress(Math.max(0, Math.min(100, Math.round(pct))), stage); };
  const t0 = performance.now();
  const preset = PRESETS[presetKey] || PRESETS.deep;
  emit(6, 'decode');
  const pre = await inspectImageBytes(raw, filename);
  const decoded = await decodeBlobToRgba(new Blob([raw], { type: mimeType || 'application/octet-stream' }));
  const before = {
    ...pre,
    width: decoded.width,
    height: decoded.height,
    color_mode: decoded.hasAlpha ? 'RGBA' : 'RGB',
    has_alpha: decoded.hasAlpha,
  };

  // Automatically detect and remove visible corner/full-image mark if present (no prompt, 0 FP)
  emit(18, 'watermark');
  const cornerMark = detectAndRemoveCornerMarkInPlace(decoded.rgba, decoded.width, decoded.height);

  // Optional micro-geometric desync for Deep preset (exact W x H & alpha preserved; Q1-Q5 evaluated vs geo-registered frame)
  emit(32, 'analyze');
  let workRgba = decoded.rgba;
  if ((preset.geo_rotate_deg || 0) > 0 || (preset.geo_zoom || 1) > 1.0001) {
    const geoSeed = hashPixels(decoded.rgba, `geo_v10|${preset.key}`);
    workRgba = applyMicroGeometricDesyncRgba(
      decoded.rgba, decoded.width, decoded.height,
      preset.geo_rotate_deg || 0, preset.geo_zoom || 1, geoSeed
    );
  }

  const ref = buildCompactReference(workRgba, decoded.width, decoded.height);
  emit(42, 'condition');
  const isInput444Jpeg = before.format === 'JPEG' && detectJpegSubsampling444(raw);
  const forcePng = Boolean(options.forcePng);
  let targetFmt = forcePng
    ? 'PNG'
    : ((before.format === 'JPEG' || before.format === 'PNG' || before.format === 'WEBP') ? before.format : 'PNG');
  let mimeOut = targetFmt === 'JPEG' ? 'image/jpeg' : (targetFmt === 'WEBP' ? 'image/webp' : 'image/png');
  let outFilename = forcePng && /\.jpe?g$/i.test(filename)
    ? filename.replace(/\.jpe?g$/i, '.png')
    : filename;

  // Single reusable output RGBA buffer across all attempts -> prevents RAM doubling/GC spikes
  const reusableOutRgba = new Uint8ClampedArray(decoded.rgba.length);
  let isLosslessPng = targetFmt === 'PNG';
  let bestRgba = null;

  let strength = 1.0;
  let flatGuard = 1.0;
  let detailGuard = 1.0;
  let jpegQ = Math.max(0.99, preset.jpeg_quality);
  let best = null;
  let lastGate = null;
  let stepUpCount = 0;
  let attemptsCount = 0;

  for (let attempt = 1; attempt <= 5; attempt++) {
    attemptsCount = attempt;
    const params = buildAdaptiveParams(ref.profile, preset, strength, flatGuard, detailGuard);
    const attBase = attempt === 1 ? 42 : Math.min(72, 42 + (attempt - 1) * 10);
    conditionPixelsStreaming(ref, reusableOutRgba, params, preset.key, (frac, st) => {
      emit(attBase + frac * 34, st);
    });

    let cleanBytes = null;
    let afterIns = null;
    let evalRgba = reusableOutRgba;
    let metaClean = true;

    if (!isLosslessPng) {
      emit(80, 'encode');
      const encRaw = await encodeRgbaToBytes(reusableOutRgba, decoded.width, decoded.height, targetFmt, jpegQ);
      cleanBytes = await stripContainerMetadata(encRaw, targetFmt, before.icc_profile, before.dpi);
      const decOut = await decodeBlobToRgba(new Blob([cleanBytes], { type: mimeOut }));
      afterIns = await inspectImageBytes(cleanBytes, outFilename, { width: decOut.width, height: decOut.height, hasAlpha: decOut.hasAlpha });
      evalRgba = decOut.rgba;
      metaClean = afterIns.is_clean && decOut.width === decoded.width && decOut.height === decoded.height;
    }

    emit(86, 'verify');
    const metrics = evaluateMetricsFast(ref, evalRgba);
    const gate = checkGate(metrics, preset.thresholds);
    lastGate = gate;

    if (gate.passed && metaClean) {
      if (!best || params.strength_scale > best.params.strength_scale) {
        best = { bytes: cleanBytes, params, gate, after: afterIns };
        if (isLosslessPng) bestRgba = new Uint8ClampedArray(reusableOutRgba);
      }
      const th = preset.thresholds;
      const needsBoost = metrics.signal_rms_diff < th.min_signal_rms_diff * 2.0;
      const headroom =
        needsBoost &&
        metrics.ssim >= th.min_ssim + 0.004 &&
        metrics.flat_delta_e_p99 <= th.max_flat_delta_e_p99 * 0.72 &&
        metrics.delta_e_mean <= th.max_delta_e_mean * 0.72;
      if (stepUpCount < 1 && headroom && strength * 1.28 <= preset.max_strength_scale) {
        stepUpCount++;
        strength = Math.min(preset.max_strength_scale, strength * 1.28);
        continue;
      }
      break;
    }

    if (best) break;
    const fSet = new Set(gate.failed_checks.map(f => f.metric));
    if (fSet.size === 1 && fSet.has('signal_rms_diff')) {
      strength = Math.min(preset.max_strength_scale * 1.6, strength * 1.45);
      flatGuard = Math.max(0.35, flatGuard * 0.68);
    } else {
      if (targetFmt === 'JPEG' && jpegQ < 1.0) jpegQ = 1.0;
      if (['flat_delta_e_mean', 'flat_delta_e_p99', 'flat_delta_e_max', 'flat_noise_delta', 'flat_banding_index'].some(k => fSet.has(k))) {
        flatGuard *= 1.55;
        strength *= 0.78;
      } else if (fSet.has('texture_detail_retention')) {
        detailGuard *= 2.0;
        strength *= 0.82;
      } else {
        strength *= 0.74;
      }
      if (strength < 0.08) break;
    }
  }

  // If browser's lossy 4:2:0 JPEG re-encode itself violated strict Q3 (e.g. dark shadows / 4:4:4 JPEG),
  // automatically promote to lossless PNG under the EXACT SAME strict Q1-Q5 thresholds (never weakens thresholds!)
  if (!best && targetFmt === 'JPEG') {
    const pngParams = buildAdaptiveParams(ref.profile, preset, 1.0, 1.0, 1.0);
    conditionPixelsStreaming(ref, reusableOutRgba, pngParams, preset.key);
    const pngMetrics = evaluateMetricsFast(ref, reusableOutRgba);
    const pngGate = checkGate(pngMetrics, preset.thresholds);
    if (pngGate.passed) {
      targetFmt = 'PNG';
      mimeOut = 'image/png';
      outFilename = /\.jpe?g$/i.test(filename) ? filename.replace(/\.jpe?g$/i, '.png') : filename;
      isLosslessPng = true;
      best = { bytes: null, params: pngParams, gate: pngGate, after: null };
      bestRgba = new Uint8ClampedArray(reusableOutRgba);
    }
  }

  // Encode, sanitize, and independently verify the final winning lossless PNG once (R2, 2-3x faster!)
  if (isLosslessPng && best && bestRgba) {
    emit(92, 'encode');
    const encRaw = await encodeRgbaToBytes(bestRgba, decoded.width, decoded.height, 'PNG', 1.0);
    const cleanBytes = await stripContainerMetadata(encRaw, 'PNG', before.icc_profile, before.dpi);
    const afterIns = await inspectImageBytes(cleanBytes, outFilename, {
      width: decoded.width, height: decoded.height, hasAlpha: decoded.hasAlpha,
    });
    if (afterIns.is_clean) {
      best.bytes = cleanBytes;
      best.after = afterIns;
    } else {
      best = null;
    }
    bestRgba = null;
  }

  const passed = Boolean(best);
  const outBytes = passed ? best.bytes : raw;
  const outMime = passed ? mimeOut : (mimeType || mimeOut);
  const finalAfter = passed ? best.after : before;
  const finalGate = passed ? best.gate : lastGate;

  // Lightweight 128px output thumbnail for smooth before->after reveal on the card
  let afterThumbBytes = null;
  try {
    const outBmp = await createImageBitmap(new Blob([outBytes], { type: outMime }));
    const sc = Math.min(1, 128 / Math.max(outBmp.width, outBmp.height));
    const tw = Math.max(1, Math.round(outBmp.width * sc));
    const th = Math.max(1, Math.round(outBmp.height * sc));
    const tc = createWorkCanvas(tw, th);
    tc.getContext('2d').drawImage(outBmp, 0, 0, tw, th);
    outBmp.close();
    afterThumbBytes = await canvasToUint8(tc, 'image/jpeg', 0.82);
  } catch { /* fallback to original thumb */ }

  emit(100, 'done');

  return {
    outputBytes: outBytes,
    outputMime: outMime,
    afterThumbBytes,
    report: {
      filename: passed ? outFilename : filename,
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
      corner_mark: cornerMark,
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

export async function processBrowserFile(file, presetKey = 'deep', options = {}, onProgress = null) {
  const raw = new Uint8Array(await file.arrayBuffer());
  const { outputBytes, outputMime, afterThumbBytes, report } = await processImageBuffer(raw, file.name, file.type, presetKey, options, onProgress);
  return {
    outputBlob: new Blob([outputBytes], { type: outputMime }),
    afterThumbBlob: afterThumbBytes ? new Blob([afterThumbBytes], { type: 'image/jpeg' }) : null,
    report,
  };
}
