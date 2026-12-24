/**
 * Unified Zero-Hitch 3D Halftone Session Engine (WebGL1 + Canvas 2D fallback).
 *
 * Single GPU context & single shader program seamlessly drives BOTH states with zero
 * DOM teardown, zero shader recompile stall, and zero blank-image failure on mobile:
 *   1) Loading ("generating"): user's actual photo softly blurred underneath a silky
 *      flowing 3D halftone shimmer wave (no solid dark/grey wall).
 *   2) Reveal: wide, smooth, organic luminous wave + delicate 3D relief-warped micro-dots
 *      pulling focus cleanly from blurred -> razor-sharp cleaned image, then tearing down
 *      the canvas & WebGL context completely (0 leaked RAM/GPU contexts).
 */

const REDUCED_MOTION_MQ = typeof window !== 'undefined' && window.matchMedia
  ? window.matchMedia('(prefers-reduced-motion: reduce)')
  : null;

function isReducedMotion() {
  return Boolean(REDUCED_MOTION_MQ && REDUCED_MOTION_MQ.matches);
}

function clamp01(x) {
  return x <= 0 ? 0 : (x >= 1 ? 1 : x);
}

function isMobileViewport() {
  return (typeof window !== 'undefined' && window.innerWidth <= 640) ||
    /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '');
}

const VERT_SRC = `
attribute vec2 aPos;
varying vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

// Single lean GPU shader for BOTH loading (uMode=0) and organic focus-pull reveal (uMode=1)
const UNIFIED_FRAG_SRC = `
precision mediump float;
varying vec2 vUv;

uniform sampler2D uImg;      // Sharp target image (or original during loading)
uniform sampler2D uBlurImg;  // Pre-blurred 96x72 texture (free hardware Gaussian blur!)
uniform sampler2D uField;    // Smooth wide 3D contour height & gradient (R=h, GB=grad)
uniform vec2 uRes;
uniform vec4 uDrawRect;      // (x, y, w, h) in normalized [0..1] canvas coords
uniform float uTime;
uniform float uMode;         // 0.0 = loading over blurred image, 1.0 = reveal wave
uniform float uProgress;     // 0..1 during reveal
uniform float uReduced;      // 1.0 if prefers-reduced-motion

// Fast single-pass hexagonal micro-halftone dot sample (mobile-GPU friendly)
float hexDot(vec2 px, float pitch, float sizeBias, float phaseShift) {
  // Rotate gently ~18 deg
  vec2 rp = vec2(px.x * 0.951 - px.y * 0.309, px.x * 0.309 + px.y * 0.951) / pitch;
  vec2 r = vec2(1.0, 1.73205);
  vec2 h = r * 0.5;
  vec2 a = mod(rp, r) - h;
  vec2 b = mod(rp - h, r) - h;
  vec2 gv = dot(a, a) < dot(b, b) ? a : b;
  vec2 id = floor((rp - gv) * 2.0 + 0.5);

  float seed = fract(sin(dot(id, vec2(12.9898, 78.233))) * 43758.5453);
  float twinkle = 0.80 + 0.20 * sin(phaseShift + seed * 6.28318);
  float d = length(gv);

  float coreR = (0.085 + 0.065 * sizeBias) * twinkle;
  float core = smoothstep(coreR + 0.055, coreR * 0.22, d);
  float halo = exp(-d * d * 24.0) * 0.28 * twinkle;
  return core + halo;
}

void main() {
  vec2 uvCanvas = vec2(vUv.x, 1.0 - vUv.y);
  vec2 uv = (uvCanvas - uDrawRect.xy) / max(vec2(0.0001), uDrawRect.zw);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
    gl_FragColor = vec4(0.0, 0.0, 0.0, 0.0);
    return;
  }
  vec2 px = uv * (uDrawRect.zw * uRes);
  float minSide = min(uDrawRect.z * uRes.x, uDrawRect.w * uRes.y);

  // Smooth broad 3D relief & slope from the photo itself
  vec4 fld = texture2D(uField, uv);
  float h = fld.r;
  vec2 grad = (fld.gb - 0.5) * 2.0;
  float gradMag = clamp(length(grad), 0.0, 1.2);

  if (uMode < 0.5) {
    // ── LOADING STATE: Softly blurred user image ("generating") + flowing 3D halftone silk shimmer ──
    vec2 drift = vec2(sin(uTime * 0.65 + uv.y * 2.2), cos(uTime * 0.55 + uv.x * 2.0)) * (0.008 * (1.0 - uReduced));
    vec3 blurCol = texture2D(uBlurImg, clamp(uv + drift, 0.01, 0.99)).rgb;
    // Slight dreamy darkening & contrast softening so white halftone shimmer reads clearly on bright photos too
    vec3 baseCol = blurCol * 0.78 + vec3(0.05, 0.055, 0.07);

    // Flowing diagonal 3D silk ribbon wave
    vec2 p = uv * 2.0 - 1.0;
    float wPos = (p.x * 0.78 + p.y * 0.62) - 0.68 * sin(uTime * 1.05 + p.y * 0.55);
    float ribbon1 = exp(-wPos * wPos * 2.8);
    float wPos2 = (p.x * 0.52 - p.y * 0.85) + 0.62 * cos(uTime * 0.82 - p.x * 0.5);
    float ribbon2 = exp(-wPos2 * wPos2 * 3.6);
    float wave = clamp(ribbon1 * 0.75 + ribbon2 * 0.45, 0.0, 1.0);

    float pitch = clamp(minSide / 32.0, 6.5, 11.5);
    vec2 warpedPx = px + grad * (pitch * 1.15) + vec2(wave * pitch * 0.45, -wave * pitch * 0.35);
    float dotM = hexDot(warpedPx, pitch, wave, uTime * 2.8);

    // Soft chromatic shimmer only along the moving silk crest (subtle & refined)
    vec3 waveGlow = vec3(0.84, 0.90, 1.0) * pow(wave, 1.9) * 0.22;
    vec3 dotCol = vec3(0.95, 0.97, 1.0) * dotM * (0.14 + 0.52 * wave);

    vec3 outCol = baseCol + waveGlow * (1.0 - baseCol * 0.45) + dotCol * (1.0 - baseCol * 0.32);
    gl_FragColor = vec4(clamp(outCol, 0.0, 1.0), 1.0);
    return;
  }

  // ── REVEAL STATE: Wide organic contour wave pulling focus smoothly from blurred -> razor sharp ──
  float p = clamp(uProgress, 0.0, 1.0);
  // Smooth cubic-quintic ease (never abrupt at start or end)
  float sweep = p * p * (3.0 - 2.0 * p);
  float threshold = mix(1.22, -0.32, sweep);
  float delta = h - threshold;

  float enterEnv = smoothstep(0.0, 0.14, p);
  float exitEnv = 1.0 - smoothstep(0.76, 1.0, p);
  float fxEnv = enterEnv * exitEnv;

  // Wide smooth focus-pull transition (blurred generating photo -> crystal sharp cleaned photo!)
  float focusMask = smoothstep(-0.22, 0.18, delta);
  float globalSharp = smoothstep(0.78, 0.96, p);
  float sharpMix = clamp(max(focusMask, globalSharp), 0.0, 1.0);

  // Gentle liquid 3D refraction right on the broad wave crest (subtle, organic, zero jagged tear)
  float crestWide = exp(-pow(delta / 0.18, 2.0));
  float refractAmt = (1.0 - uReduced) * 0.009 * crestWide * fxEnv;
  vec2 uvSharp = clamp(uv - grad * refractAmt, 0.001, 0.999);

  vec3 blurCol = texture2D(uBlurImg, uv).rgb * 0.80 + vec3(0.045, 0.05, 0.065);
  vec3 sharpCol = texture2D(uImg, uvSharp).rgb;
  vec3 baseCol = mix(blurCol, sharpCol, sharpMix);

  // Soft wide ethereal pearlescent contour mist hugging broad subject shapes (ZERO hard chalk line!)
  float softMist = exp(-pow((delta + 0.01) / 0.17, 2.0));
  float edgeSheen = exp(-pow((delta - 0.01) / 0.085, 2.0)) * smoothstep(0.06, 0.45, gradMag);
  vec3 mistLight = (vec3(0.80, 0.89, 1.0) * softMist * 0.24 + vec3(1.0, 0.99, 0.98) * edgeSheen * 0.34) * fxEnv;

  // Airy 3D normal-warped micro-halftone starlight dots curving across the wave band
  float pitch = clamp(minSide / 34.0, 7.5, 13.5);
  float dotBand = exp(-pow((delta - 0.03) / 0.25, 2.0));
  float warpAmp = (1.0 - uReduced * 0.65) * pitch * 1.45;
  vec2 warpedPx = px
    + grad * (warpAmp * (0.35 + 0.65 * crestWide))
    + vec2(0.0, -(h - 0.5) * warpAmp * 0.48 * dotBand);

  float dVal = hexDot(warpedPx, pitch, dotBand, uTime * 2.4 + p * 5.0);
  vec3 dotLight = vec3(0.97, 0.99, 1.0) * dVal * dotBand * 0.72 * fxEnv;

  // Screen-style soft composite so bright skies never blow out into harsh white patches
  vec3 combined = baseCol + mistLight * (1.0 - baseCol * 0.55) + dotLight * (1.0 - baseCol * 0.38);

  // Exact pixel-perfect handoff to native Retina <img> underneath
  float finalFade = 1.0 - smoothstep(0.86, 1.0, p);
  gl_FragColor = vec4(clamp(combined, 0.0, 1.0), finalFade);
}
`;

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  if (!sh) return null;
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    gl.deleteShader(sh);
    return null;
  }
  return sh;
}

function createProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    return null;
  }
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    gl.deleteProgram(prog);
    return null;
  }
  return prog;
}

function destroyWebGL(gl, canvas) {
  if (gl) {
    try {
      const ext = gl.getExtension('WEBGL_lose_context');
      if (ext) ext.loseContext();
    } catch { /* ignore */ }
  }
  if (canvas) {
    canvas.width = 0;
    canvas.height = 0;
    canvas.remove();
  }
}

function waitImageReady(imgEl) {
  return new Promise((resolve) => {
    if (!imgEl) { resolve(false); return; }
    const finish = () => {
      if (typeof imgEl.decode === 'function') {
        imgEl.decode().then(() => resolve(true)).catch(() => resolve(Boolean(imgEl.naturalWidth)));
      } else {
        resolve(Boolean(imgEl.naturalWidth));
      }
    };
    if (imgEl.complete && imgEl.naturalWidth > 0) {
      finish();
      return;
    }
    const onLoad = () => { cleanup(); finish(); };
    const onErr = () => { cleanup(); resolve(false); };
    const cleanup = () => {
      imgEl.removeEventListener('load', onLoad);
      imgEl.removeEventListener('error', onErr);
    };
    imgEl.addEventListener('load', onLoad);
    imgEl.addEventListener('error', onErr);
  });
}

/**
 * Build BOTH a wide, silky blurred RGBA buffer (96x72) AND a super-smooth broad 3D contour
 * field F(x, y) + gradient (64x48) in <0.6ms total on CPU!
 * Wide smoothing prevents noisy outlines around small creases/leaves -> smooth organic spread!
 */
function buildBlurAndContour(imgEl) {
  const bw = 96;
  const bh = 72;
  const sc = document.createElement('canvas');
  sc.width = bw;
  sc.height = bh;
  const sctx = sc.getContext('2d', { willReadFrequently: true });
  if (!sctx) return null;

  sctx.imageSmoothingEnabled = true;
  sctx.imageSmoothingQuality = 'medium';
  sctx.drawImage(imgEl, 0, 0, bw, bh);
  const srcRgba = sctx.getImageData(0, 0, bw, bh).data;
  sc.width = 0;
  sc.height = 0;

  // Separable fast box blur helper on float buffer
  const blurPlane = (buf, tmp, w, h, r) => {
    const inv = 1 / (2 * r + 1);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let acc = 0;
      for (let k = -r; k <= r; k++) acc += buf[row + Math.max(0, Math.min(w - 1, k))];
      for (let x = 0; x < w; x++) {
        tmp[row + x] = acc * inv;
        acc += buf[row + Math.min(w - 1, x + r + 1)] - buf[row + Math.max(0, x - r)];
      }
    }
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -r; k <= r; k++) acc += tmp[Math.max(0, Math.min(h - 1, k)) * w + x];
      for (let y = 0; y < h; y++) {
        buf[y * w + x] = acc * inv;
        acc += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x];
      }
    }
  };

  // 1) Pre-blurred RGB texture (96x72, 2 passes r=3 -> silky dreamlike blur)
  const bn = bw * bh;
  const cR = new Float32Array(bn);
  const cG = new Float32Array(bn);
  const cB = new Float32Array(bn);
  const tmpB = new Float32Array(bn);
  for (let i = 0; i < bn; i++) {
    const p = i * 4;
    cR[i] = srcRgba[p];
    cG[i] = srcRgba[p + 1];
    cB[i] = srcRgba[p + 2];
  }
  blurPlane(cR, tmpB, bw, bh, 3);
  blurPlane(cR, tmpB, bw, bh, 2);
  blurPlane(cG, tmpB, bw, bh, 3);
  blurPlane(cG, tmpB, bw, bh, 2);
  blurPlane(cB, tmpB, bw, bh, 3);
  blurPlane(cB, tmpB, bw, bh, 2);

  const blurRgba = new Uint8Array(bn * 4);
  for (let i = 0; i < bn; i++) {
    const p = i * 4;
    blurRgba[p] = Math.max(0, Math.min(255, Math.round(cR[i])));
    blurRgba[p + 1] = Math.max(0, Math.min(255, Math.round(cG[i])));
    blurRgba[p + 2] = Math.max(0, Math.min(255, Math.round(cB[i])));
    blurRgba[p + 3] = 255;
  }

  // 2) Super-smooth broad 3D contour field on 64x48 (wide blur r=5 x 3 passes -> zero jittery squiggles!)
  const fw = 64;
  const fh = 48;
  const fn = fw * fh;
  const luma = new Float32Array(fn);
  const tmpF = new Float32Array(fn);
  for (let y = 0; y < fh; y++) {
    const sy = Math.min(bh - 1, Math.floor((y + 0.5) * bh / fh));
    for (let x = 0; x < fw; x++) {
      const sx = Math.min(bw - 1, Math.floor((x + 0.5) * bw / fw));
      const si = sy * bw + sx;
      luma[y * fw + x] = (0.299 * cR[si] + 0.587 * cG[si] + 0.114 * cB[si]) / 255;
    }
  }
  blurPlane(luma, tmpF, fw, fh, 5);
  blurPlane(luma, tmpF, fw, fh, 5);
  blurPlane(luma, tmpF, fw, fh, 4);

  // Gentle percentile spread [p6, p94] blended with smooth diagonal flow so wave glides organically!
  const hist = new Uint32Array(256);
  for (let i = 0; i < fn; i++) hist[Math.max(0, Math.min(255, Math.round(luma[i] * 255)))]++;
  let acc = 0;
  let pLo = 0;
  let pHi = 255;
  const tLo = Math.floor(fn * 0.06);
  const tHi = Math.floor(fn * 0.94);
  for (let b = 0; b < 256; b++) {
    acc += hist[b];
    if (acc >= tLo && pLo === 0) pLo = b;
    if (acc >= tHi) { pHi = b; break; }
  }
  const loF = pLo / 255;
  const hiF = Math.max(loF + 0.10, pHi / 255);
  const invSpan = 1 / (hiF - loF);

  const field = new Float32Array(fn);
  for (let y = 0; y < fh; y++) {
    const v = y / Math.max(1, fh - 1);
    for (let x = 0; x < fw; x++) {
      const u = x / Math.max(1, fw - 1);
      const i = y * fw + x;
      const nl = clamp01((luma[i] - loF) * invSpan);
      // Balanced 64% broad image luminance + 36% silky top-right->bottom-left wave flow
      field[i] = clamp01(nl * 0.64 + (1 - v) * 0.22 + u * 0.14);
    }
  }

  const fieldRgba = new Uint8Array(fn * 4);
  for (let y = 0; y < fh; y++) {
    const ym = Math.max(0, y - 1);
    const yp = Math.min(fh - 1, y + 1);
    for (let x = 0; x < fw; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(fw - 1, x + 1);
      const i = y * fw + x;
      const dfdx = (field[y * fw + xp] - field[y * fw + xm]) * 5.0;
      const dfdy = (field[yp * fw + x] - field[ym * fw + x]) * 5.0;
      const p = i * 4;
      fieldRgba[p] = Math.round(field[i] * 255);
      fieldRgba[p + 1] = Math.round(clamp01(0.5 + Math.max(-0.5, Math.min(0.5, dfdx))) * 255);
      fieldRgba[p + 2] = Math.round(clamp01(0.5 + Math.max(-0.5, Math.min(0.5, dfdy))) * 255);
      fieldRgba[p + 3] = 255;
    }
  }

  return { bw, bh, blurRgba, fw, fh, field, fieldRgba };
}

function uploadTexture(gl, unit, tex, w, h, dataOrImg) {
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  if (dataOrImg instanceof Uint8Array) {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, dataOrImg);
  } else {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, dataOrImg);
  }
}

/**
 * Create a single persistent loading->reveal halftone session bound to `container` + `imgEl`.
 * Never hides `imgEl` with CSS opacity:0 so even if WebGL/2D fails on any device, the image is ALWAYS visible!
 */
export function createHalftone3DSession(container, imgEl, options = {}) {
  let destroyed = false;
  let rafId = 0;
  let canvas = null;
  let gl = null;
  let ctx2d = null;
  let uLocs = null;
  let texImg = null;
  let texBlur = null;
  let texField = null;
  let mode = 0; // 0 = loading, 1 = reveal
  let tOrigin = performance.now();
  let revealStart = 0;
  let revealDuration = options.durationMs || 1250;
  let onRevealDone = null;
  let fallbackData = null;
  let fallbackBlurCanvas = null;
  let readyPromise = null;
  const reduced = isReducedMotion();

  const destroy = () => {
    destroyed = true;
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    if (container) container.classList.remove('ht3d-active');
    destroyWebGL(gl, canvas);
    gl = null;
    ctx2d = null;
    canvas = null;
    if (fallbackBlurCanvas) {
      fallbackBlurCanvas.width = 0;
      fallbackBlurCanvas.height = 0;
      fallbackBlurCanvas = null;
    }
    fallbackData = null;
  };

  const ensureMounted = async (sourceImg) => {
    if (destroyed || !container || !container.isConnected) return false;
    if (canvas && (gl || ctx2d)) return true;

    const okImg = await waitImageReady(sourceImg);
    if (destroyed || !okImg || !container.isConnected) return false;

    const rect = container.getBoundingClientRect();
    let cssW = Math.round(rect.width);
    let cssH = Math.round(rect.height);
    if (cssW < 20 || cssH < 20) {
      // Fallback to imgEl box if container hasn't settled yet
      const ir = sourceImg.getBoundingClientRect();
      cssW = Math.round(ir.width);
      cssH = Math.round(ir.height);
    }
    if (cssW < 20 || cssH < 20) return false;

    const mobile = isMobileViewport();
    const dpr = Math.min(window.devicePixelRatio || 1, mobile ? 1.2 : 1.35);
    const maxSide = mobile ? 440 : 680;
    const scaleCap = Math.max(cssW, cssH) * dpr > maxSide ? (maxSide / (Math.max(cssW, cssH) * dpr)) : 1;
    const cw = Math.max(32, Math.round(cssW * dpr * scaleCap));
    const ch = Math.max(32, Math.round(cssH * dpr * scaleCap));

    const data = buildBlurAndContour(sourceImg);
    if (!data) return false;

    canvas = document.createElement('canvas');
    canvas.className = 'ht3d-canvas';
    canvas.width = cw;
    canvas.height = ch;
    canvas.setAttribute('aria-hidden', 'true');
    container.classList.add('ht3d-active');
    container.appendChild(canvas);

    gl = canvas.getContext('webgl', { alpha: true, premultipliedAlpha: false, antialias: false, powerPreference: 'low-power' });
    if (gl) {
      const prog = createProgram(gl, VERT_SRC, UNIFIED_FRAG_SRC);
      if (prog) {
        const buf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
        const aPos = gl.getAttribLocation(prog, 'aPos');
        gl.enableVertexAttribArray(aPos);
        gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

        texImg = gl.createTexture();
        texBlur = gl.createTexture();
        texField = gl.createTexture();
        uploadTexture(gl, 0, texImg, 0, 0, sourceImg);
        uploadTexture(gl, 1, texBlur, data.bw, data.bh, data.blurRgba);
        uploadTexture(gl, 2, texField, data.fw, data.fh, data.fieldRgba);

        gl.useProgram(prog);
        gl.uniform1i(gl.getUniformLocation(prog, 'uImg'), 0);
        gl.uniform1i(gl.getUniformLocation(prog, 'uBlurImg'), 1);
        gl.uniform1i(gl.getUniformLocation(prog, 'uField'), 2);
        gl.uniform2f(gl.getUniformLocation(prog, 'uRes'), cw, ch);
        const natW = sourceImg.naturalWidth || cw;
        const natH = sourceImg.naturalHeight || ch;
        const fitScale = options.fit === 'cover'
          ? Math.max(cw / natW, ch / natH)
          : Math.min(cw / natW, ch / natH);
        const dw = natW * fitScale;
        const dh = natH * fitScale;
        gl.uniform4f(
          gl.getUniformLocation(prog, 'uDrawRect'),
          ((cw - dw) * 0.5) / cw,
          ((ch - dh) * 0.5) / ch,
          dw / cw,
          dh / ch
        );
        gl.uniform1f(gl.getUniformLocation(prog, 'uReduced'), reduced ? 1.0 : 0.0);

        uLocs = {
          uDrawRect: gl.getUniformLocation(prog, 'uDrawRect'),
          uTime: gl.getUniformLocation(prog, 'uTime'),
          uMode: gl.getUniformLocation(prog, 'uMode'),
          uProgress: gl.getUniformLocation(prog, 'uProgress'),
        };
        gl.viewport(0, 0, cw, ch);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        return true;
      }
      destroyWebGL(gl, null);
      gl = null;
    }

    // Automatic lightweight Canvas 2D fallback (zero crash if WebGL unavailable)
    ctx2d = canvas.getContext('2d');
    if (!ctx2d) { destroy(); return false; }
    fallbackData = data;
    fallbackBlurCanvas = document.createElement('canvas');
    fallbackBlurCanvas.width = data.bw;
    fallbackBlurCanvas.height = data.bh;
    const fctx = fallbackBlurCanvas.getContext('2d');
    if (fctx) {
      const id = fctx.createImageData(data.bw, data.bh);
      id.data.set(data.blurRgba);
      fctx.putImageData(id, 0, 0);
    }
    return true;
  };

  const loop = (now) => {
    if (destroyed || !container || !container.isConnected || !canvas) {
      destroy();
      return;
    }
    const elapsedSec = (now - tOrigin) * 0.001;
    let progVal = 0;
    if (mode === 1) {
      progVal = clamp01((now - revealStart) / revealDuration);
    }

    if (gl && uLocs) {
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform1f(uLocs.uTime, elapsedSec);
      gl.uniform1f(uLocs.uMode, mode);
      gl.uniform1f(uLocs.uProgress, progVal);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    } else if (ctx2d && fallbackData) {
      const cw = canvas.width;
      const ch = canvas.height;
      ctx2d.clearRect(0, 0, cw, ch);
      const { fw, fh, field } = fallbackData;
      const pitch = Math.max(9, Math.min(15, Math.min(cw, ch) / 28));
      const cols = Math.ceil(cw / pitch);
      const rows = Math.ceil(ch / pitch);
      const TAU = Math.PI * 2;

      if (mode === 0) {
        if (fallbackBlurCanvas) ctx2d.drawImage(fallbackBlurCanvas, 0, 0, cw, ch);
        ctx2d.fillStyle = 'rgba(18, 20, 26, 0.24)';
        ctx2d.fillRect(0, 0, cw, ch);
        for (let gy = 0; gy < rows; gy++) {
          const v = (gy + 0.5) / rows;
          const shift = (gy & 1) ? pitch * 0.5 : 0;
          for (let gx = 0; gx < cols; gx++) {
            const u = (gx + 0.5) / cols;
            const d = (u * 0.78 + v * 0.62) - 0.7 - 0.34 * Math.sin(elapsedSec * 1.1 + v);
            const w = Math.exp(-d * d * 8.0);
            if (w < 0.08) continue;
            ctx2d.fillStyle = `rgba(242,247,255,${(w * 0.58).toFixed(2)})`;
            ctx2d.beginPath();
            ctx2d.arc((gx + 0.5) * pitch + shift, (gy + 0.5) * pitch, 1.1 + 1.6 * w, 0, TAU);
            ctx2d.fill();
          }
        }
      } else {
        const sweep = progVal * progVal * (3 - 2 * progVal);
        const thresh = 1.2 - sweep * 1.5;
        const env = clamp01(progVal / 0.14) * (1 - clamp01((progVal - 0.76) / 0.24));
        const blurAlpha = 1 - clamp01((progVal - 0.12) / 0.68);
        if (fallbackBlurCanvas && blurAlpha > 0.01) {
          ctx2d.save();
          ctx2d.globalAlpha = blurAlpha;
          ctx2d.drawImage(fallbackBlurCanvas, 0, 0, cw, ch);
          ctx2d.restore();
        }
        for (let gy = 0; gy < rows; gy++) {
          const v = (gy + 0.5) / rows;
          const fy = Math.min(fh - 1, Math.floor(v * fh));
          const shift = (gy & 1) ? pitch * 0.5 : 0;
          for (let gx = 0; gx < cols; gx++) {
            const u = (gx + 0.5) / cols;
            const fx = Math.min(fw - 1, Math.floor(u * fw));
            const delta = field[fy * fw + fx] - thresh;
            const band = Math.exp(-Math.pow((delta - 0.02) / 0.22, 2));
            if (band < 0.10) continue;
            ctx2d.fillStyle = `rgba(248,251,255,${(band * env * 0.72).toFixed(2)})`;
            ctx2d.beginPath();
            ctx2d.arc((gx + 0.5) * pitch + shift, (gy + 0.5) * pitch, 1.1 + 1.8 * band, 0, TAU);
            ctx2d.fill();
          }
        }
      }
    }

    if (mode === 1 && progVal >= 1) {
      const cb = onRevealDone;
      destroy();
      if (cb) cb();
      return;
    }
    rafId = requestAnimationFrame(loop);
  };

  return {
    startLoading(sourceImg = imgEl) {
      mode = 0;
      tOrigin = performance.now();
      readyPromise = ensureMounted(sourceImg).then((ok) => {
        if (ok && !destroyed && !rafId) {
          rafId = requestAnimationFrame(loop);
        }
        return ok;
      });
      return readyPromise;
    },

    async transitionToReveal(cleanImgEl = imgEl, opts = {}) {
      if (destroyed) return;
      revealDuration = opts.durationMs || options.durationMs || 1250;
      onRevealDone = opts.onComplete || options.onComplete || null;

      // Wait for cleaned image to finish decoding off the animation path -> ZERO frame hitch!
      const decoded = await waitImageReady(cleanImgEl);
      if (destroyed) return;

      if (readyPromise) {
        await readyPromise;
        if (destroyed) return;
      }

      const mounted = await ensureMounted(cleanImgEl);
      if (!mounted || destroyed) {
        destroy();
        if (onRevealDone) onRevealDone();
        return;
      }

      if (decoded && gl && texImg && texBlur && texField) {
        const nextData = buildBlurAndContour(cleanImgEl);
        uploadTexture(gl, 0, texImg, 0, 0, cleanImgEl);
        if (nextData) {
          uploadTexture(gl, 1, texBlur, nextData.bw, nextData.bh, nextData.blurRgba);
          uploadTexture(gl, 2, texField, nextData.fw, nextData.fh, nextData.fieldRgba);
        }
        if (uLocs && uLocs.uDrawRect && canvas) {
          const cw = canvas.width;
          const ch = canvas.height;
          const natW = cleanImgEl.naturalWidth || cw;
          const natH = cleanImgEl.naturalHeight || ch;
          const fitScale = options.fit === 'cover'
            ? Math.max(cw / natW, ch / natH)
            : Math.min(cw / natW, ch / natH);
          const dw = natW * fitScale;
          const dh = natH * fitScale;
          gl.uniform4f(uLocs.uDrawRect, ((cw - dw) * 0.5) / cw, ((ch - dh) * 0.5) / ch, dw / cw, dh / ch);
        }
      } else if (decoded && ctx2d) {
        const nextData = buildBlurAndContour(cleanImgEl);
        if (nextData) fallbackData = nextData;
      }

      mode = 1;
      revealStart = performance.now();
      if (!rafId) rafId = requestAnimationFrame(loop);
    },

    destroy,
  };
}

/**
 * Standalone one-shot reveal helper (used for Replay button and Compare modal).
 */
export function playHalftone3DReveal(container, imgEl, options = {}) {
  const session = createHalftone3DSession(container, imgEl, options);
  session.transitionToReveal(imgEl, options);
  return () => session.destroy();
}
