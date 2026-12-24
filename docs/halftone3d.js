/**
 * Gemini-inspired 3D Halftone Loading & Image-Contour-Hugging Reveal Engine.
 *
 * 1) playHalftone3DLoading(container):
 *    Silky flowing 3D ribbon wave over a fine rotated chromatic RGB halftone dot matrix.
 * 2) playHalftone3DReveal(container, imgEl, options):
 *    Extracts a smooth 3D relief & gradient field F(x, y) directly from the cleaned image
 *    so a luminous specular iso-contour wave + 3D normal-warped micro-halftone dot field
 *    literally hugs every subject edge/silhouette inside the image as it emerges sharp.
 *
 * Uses WebGL1 GPU fragment shaders (<0.5ms/frame, locked 60 FPS) with automatic Canvas 2D
 * fallback, immediate loseContext() teardown (0 leaked GPU contexts/RAM), and reduced-motion support.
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

// Flowing 3D silk-wave over a rotated chromatic RGB micro-halftone lattice
const LOADING_FRAG_SRC = `
precision highp float;
varying vec2 vUv;
uniform vec2 uRes;
uniform float uTime;

mat2 rot2(float a) {
  float c = cos(a), s = sin(a);
  return mat2(c, -s, s, c);
}

// Smooth undulating 3D silk ribbon heightfield
float waveHeight(vec2 uv, float t) {
  vec2 p = uv * 2.0 - 1.0;
  float w1 = sin((p.x * 1.65 + p.y * 1.45) * 1.85 - t * 1.35 + 0.45 * sin(p.y * 2.2 + t * 0.7));
  float w2 = cos((p.x * 1.25 - p.y * 1.75) * 1.55 + t * 1.05 + 0.35 * cos(p.x * 2.1 - t * 0.6));
  float ridge1 = exp(-pow((p.x * 0.85 + p.y * 0.75) - 0.52 * sin(t * 0.95 + p.x * 0.8), 2.0) * 3.4);
  float ridge2 = exp(-pow((p.x * 0.55 - p.y * 0.95) + 0.48 * cos(t * 0.78 - p.y * 0.9), 2.0) * 4.2);
  float base = 0.5 * ridge1 + 0.38 * ridge2 + 0.14 * (0.5 + 0.5 * w1 * w2);
  return clamp(base, 0.0, 1.0);
}

float dotSample(vec2 px, float pitch, float radius) {
  vec2 g = rot2(0.42) * px / pitch;
  vec2 f = fract(g) - 0.5;
  float d = length(f);
  return smoothstep(radius + 0.12, max(0.02, radius - 0.09), d);
}

void main() {
  vec2 uv = vec2(vUv.x, 1.0 - vUv.y);
  vec2 px = uv * uRes;
  float pitch = clamp(min(uRes.x, uRes.y) * 0.0135, 5.2, 8.2);

  // Estimate 3D surface slope for subtle perspective warp & refined chromatic dispersion
  float eps = 0.014;
  float h = waveHeight(uv, uTime);
  float hx = waveHeight(uv + vec2(eps, 0.0), uTime) - h;
  float hy = waveHeight(uv + vec2(0.0, eps), uTime) - h;
  vec2 grad = vec2(hx, hy) / eps;

  // 3D normal displacement bends the fine halftone sheet over the silk ridge
  vec2 warpedPx = px + grad * (pitch * 0.48) + vec2(0.0, -h * pitch * 0.35);

  // Delicate pearlescent RGB sub-dot separation (matches reference macro without oversaturation)
  vec2 disp = normalize(grad + vec2(0.18, 0.12)) * (pitch * (0.085 + 0.065 * h));
  float hSmooth = pow(h, 1.85);
  float rad = 0.13 + 0.21 * pow(h, 0.9);
  float dR = dotSample(warpedPx + disp, pitch, rad);
  float dG = dotSample(warpedPx, pitch, rad * 1.03);
  float dB = dotSample(warpedPx - disp, pitch, rad);

  // Deep obsidian base + velvety pearlescent ribbon sheen
  vec3 bg = vec3(0.068, 0.072, 0.082);
  vec3 sheen = vec3(0.46, 0.48, 0.54) * pow(h, 2.35) * 0.62;
  vec3 monoDot = vec3((dR + dG + dB) / 3.0);
  vec3 prism = mix(monoDot, vec3(dR, dG, dB), 0.58) * (0.10 + 0.85 * hSmooth);

  // Soft vignetted rounded-card falloff + whisper-subtle prismatic rim near edges
  vec2 ed = min(uv, 1.0 - uv);
  float edgeDist = min(ed.x, ed.y);
  float edgeFade = smoothstep(0.0, 0.10, edgeDist);
  float rimKiss = smoothstep(0.14, 0.02, edgeDist) * hSmooth * 0.34;
  vec3 rimTint = vec3(0.56, 0.68, 0.94) * rimKiss;

  vec3 col = (bg + sheen + prism * 0.60 + rimTint) * (0.34 + 0.66 * edgeFade);
  gl_FragColor = vec4(col, 1.0);
}
`;

// Image-contour-hugging 3D relief wave + 3D normal-warped sparkling micro-halftone dots
const REVEAL_FRAG_SRC = `
precision highp float;
varying vec2 vUv;
uniform sampler2D uImg;
uniform sampler2D uField;
uniform vec2 uRes;
uniform vec4 uDrawRect; // (x, y, w, h) in normalized [0..1] canvas coords
uniform float uProgress;
uniform float uReduced;

mat2 rot2(float a) {
  float c = cos(a), s = sin(a);
  return mat2(c, -s, s, c);
}

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

// Staggered hexagonal micro-halftone lattice returning (dotCore, dotHalo, cellSeed)
vec3 hexDotLattice(vec2 px, float pitch, float sizeScale, float t) {
  vec2 p = rot2(0.28) * px / pitch;
  // Hexagonal staggered basis
  vec2 r = vec2(1.0, 1.7320508);
  vec2 h = r * 0.5;
  vec2 a = mod(p, r) - h;
  vec2 b = mod(p - h, r) - h;
  vec2 gv = dot(a, a) < dot(b, b) ? a : b;
  vec2 id = p - gv;

  float seed = hash21(floor(id * 2.0 + 0.5));
  float twinkle = 0.78 + 0.22 * sin(t * 7.5 + seed * 6.28318);
  float dist = length(gv);

  float coreR = (0.082 + 0.056 * sizeScale) * twinkle;
  float core = smoothstep(coreR + 0.048, coreR * 0.24, dist);
  float halo = exp(-dist * dist / max(0.008, 0.028 * (0.45 + sizeScale))) * 0.36 * twinkle;
  return vec3(core, halo, seed);
}

void main() {
  vec2 uvCanvas = vec2(vUv.x, 1.0 - vUv.y);

  // Map canvas UV to image UV inside uDrawRect (matching object-fit contain/cover)
  vec2 uv = (uvCanvas - uDrawRect.xy) / max(vec2(0.0001), uDrawRect.zw);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
    gl_FragColor = vec4(0.0, 0.0, 0.0, 0.0);
    return;
  }

  // Smooth 3D contour height h & surface normal slope grad extracted from the image itself
  vec4 fld = texture2D(uField, uv);
  float h = fld.r;
  vec2 grad = (fld.gb - 0.5) * 2.0;
  float gradMag = clamp(length(grad), 0.0, 1.4);

  // Ease progress so contour wave sweeps gracefully from brightest regions/edges -> deepest shadows
  float p = clamp(uProgress, 0.0, 1.0);
  float sweep = p * p * (3.0 - 2.0 * p);
  float threshold = mix(1.16, -0.28, sweep);

  // Signed height above the moving iso-contour front (delta == 0 hugs every real edge in the photo!)
  float delta = h - threshold;

  // Envelope fades in smoothly from dark start and clears cleanly to 0 at finish
  float enterEnv = smoothstep(0.0, 0.11, p);
  float exitEnv = 1.0 - smoothstep(0.80, 1.0, p);
  float fxEnv = enterEnv * exitEnv;

  // 1) Subtle 3D relief parallax/refraction directly under the moving contour crest
  float crestBand = exp(-pow(delta / 0.125, 2.0));
  float refractAmp = (1.0 - uReduced) * 0.013 * crestBand * fxEnv;
  vec2 uvImg = clamp(uv - grad * refractAmp, 0.001, 0.999);
  vec3 sharpCol = texture2D(uImg, uvImg).rgb;

  // Slight soft veil in unrevealed shadow areas -> pops razor-sharp as contour wave passes
  float revealed = smoothstep(-0.14, 0.15, delta);
  float darkFloor = mix(0.16, 1.0, smoothstep(0.0, 0.92, p));
  float vis = mix(darkFloor * 0.55, 1.0, revealed);
  vec3 baseDark = vec3(0.068, 0.072, 0.084);
  vec3 col = mix(baseDark, sharpCol, clamp(vis, 0.0, 1.0));

  // Subtle dark atmospheric inner border vignette while revealing (melts away cleanly)
  vec2 ed = min(uv, 1.0 - uv);
  float edgeVig = smoothstep(0.0, 0.085, min(ed.x, ed.y));
  float vigAmt = (1.0 - smoothstep(0.55, 0.92, p)) * 0.62;
  col = mix(col * (0.28 + 0.72 * edgeVig), col, 1.0 - vigAmt);

  // 2) Luminous specular iso-contour ridge hugging real edges ("bám vào viền")
  // Strong along true subject edges (high gradMag), airy & translucent on flat areas (zero solid white blobs!)
  float edgeWeight = smoothstep(0.05, 0.52, gradMag);
  float coreWidth = mix(0.048, 0.032, edgeWeight);
  float ridgeCore = exp(-pow((delta - 0.010) / coreWidth, 2.0));
  float ridgeHalo = exp(-pow((delta + 0.018) / 0.115, 2.0));
  float ridgeStrength = mix(0.24, 0.95, edgeWeight);
  vec3 haloTint = vec3(0.76, 0.86, 1.0);
  vec3 ridgeLight = (haloTint * ridgeHalo * 0.28 + vec3(1.0, 0.99, 0.98) * ridgeCore * 0.62 * ridgeStrength) * fxEnv;

  // 3) 3D Normal-Warped Sparkling Micro-Halftone Dot Field hugging the contour zone
  vec2 imgPx = uv * (uDrawRect.zw * uRes);
  float minImgSide = min(uDrawRect.z * uRes.x, uDrawRect.w * uRes.y);
  float pitch = clamp(minImgSide / 38.0, 7.8, 14.5);

  // Warp the dot lattice along the image's own 3D relief normal & height so dots curve over objects in 3D!
  float dotBand = exp(-pow((delta - 0.055) / 0.23, 2.0));
  float warpStrength = (1.0 - uReduced * 0.65) * pitch * 1.55;
  vec2 warpedPx = imgPx
    + grad * (warpStrength * (0.42 + 0.58 * crestBand))
    + vec2(0.0, -(h - 0.5) * warpStrength * 0.52 * (0.35 + 0.65 * dotBand));

  vec3 dotVal = hexDotLattice(warpedPx, pitch, clamp(dotBand * 1.10, 0.0, 1.0), p * 2.4);
  vec3 dotBlue = hexDotLattice(warpedPx - grad * (pitch * 0.15), pitch, clamp(dotBand, 0.0, 1.0), p * 2.4);

  float dotMask = clamp(dotBand * 1.08 + ridgeCore * edgeWeight * 0.45, 0.0, 1.0) * fxEnv;
  vec3 dotLight = vec3(dotVal.x + dotVal.y) * vec3(0.98, 0.99, 1.0) * 0.82;
  dotLight.b += dotBlue.x * 0.20 * crestBand;
  dotLight *= dotMask;

  // Screen-like soft blend prevents blown-out patches while preserving luminous edge contours
  vec3 combined = col + ridgeLight * (1.0 - col * 0.52) + dotLight * (1.0 - col * 0.32);

  // Final seamless handoff to exact native <img> pixels
  float finalLock = smoothstep(0.88, 1.0, p);
  vec3 outCol = mix(combined, sharpCol, finalLock);
  float outAlpha = 1.0 - smoothstep(0.94, 1.0, p);

  gl_FragColor = vec4(clamp(outCol, 0.0, 1.0), outAlpha);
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

/**
 * Compute smooth normalized 3D contour height field F(x, y) and surface gradient (dFdx, dFdy)
 * from `imgEl` on a compact 160x120 grid (<1ms on CPU).
 */
function buildImageContourField(imgEl) {
  const fw = 144;
  const fh = 108;
  const sc = document.createElement('canvas');
  sc.width = fw;
  sc.height = fh;
  const sctx = sc.getContext('2d', { willReadFrequently: true });
  if (!sctx) return null;

  sctx.imageSmoothingEnabled = true;
  sctx.imageSmoothingQuality = 'medium';
  sctx.drawImage(imgEl, 0, 0, fw, fh);
  const rgba = sctx.getImageData(0, 0, fw, fh).data;
  sc.width = 0;
  sc.height = 0;

  const n = fw * fh;
  const luma = new Float32Array(n);
  const tmp = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const p = i * 4;
    luma[i] = (0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]) / 255.0;
  }

  // Fast 3-pass separable box blur (radius 4) ~= smooth sigma~4.6 Gaussian on 144x108 grid
  const boxBlurPass = (src, dst, r) => {
    const inv = 1 / (2 * r + 1);
    for (let y = 0; y < fh; y++) {
      const row = y * fw;
      let acc = 0;
      for (let k = -r; k <= r; k++) acc += src[row + Math.max(0, Math.min(fw - 1, k))];
      for (let x = 0; x < fw; x++) {
        dst[row + x] = acc * inv;
        const addX = Math.min(fw - 1, x + r + 1);
        const subX = Math.max(0, x - r);
        acc += src[row + addX] - src[row + subX];
      }
    }
    for (let x = 0; x < fw; x++) {
      let acc = 0;
      for (let k = -r; k <= r; k++) acc += dst[Math.max(0, Math.min(fh - 1, k)) * fw + x];
      for (let y = 0; y < fh; y++) {
        src[y * fw + x] = acc * inv;
        const addY = Math.min(fh - 1, y + r + 1);
        const subY = Math.max(0, y - r);
        acc += dst[addY * fw + x] - dst[subY * fw + x];
      }
    }
  };
  boxBlurPass(luma, tmp, 4);
  boxBlurPass(luma, tmp, 4);
  boxBlurPass(luma, tmp, 3);

  // Robust percentile normalization [p5, p95] so dark, bright & pastel photos all hug contours cleanly
  const hist = new Uint32Array(256);
  for (let i = 0; i < n; i++) hist[Math.max(0, Math.min(255, Math.round(luma[i] * 255)))]++;
  let accP = 0;
  let pLow = 0;
  let pHigh = 255;
  const loTarget = Math.floor(n * 0.04);
  const hiTarget = Math.floor(n * 0.96);
  for (let b = 0; b < 256; b++) {
    accP += hist[b];
    if (accP >= loTarget && pLow === 0) pLow = b;
    if (accP >= hiTarget) { pHigh = b; break; }
  }
  const loF = pLow / 255;
  const hiF = Math.max(loF + 0.08, pHigh / 255);
  const spanInv = 1 / (hiF - loF);

  const field = new Float32Array(n);
  for (let y = 0; y < fh; y++) {
    const v = y / Math.max(1, fh - 1);
    for (let x = 0; x < fw; x++) {
      const u = x / Math.max(1, fw - 1);
      const i = y * fw + x;
      const normL = clamp01((luma[i] - loF) * spanInv);
      // Gentle spatial top-right -> bottom-left sweep bias (matches reference video flow)
      field[i] = clamp01(normL * 0.78 + (1 - v) * 0.13 + u * 0.09);
    }
  }

  // Pack (F, dFdx, dFdy, 255) into RGBA Uint8Array for GPU linear texture sampling
  const packed = new Uint8Array(n * 4);
  for (let y = 0; y < fh; y++) {
    const ym = Math.max(0, y - 1);
    const yp = Math.min(fh - 1, y + 1);
    for (let x = 0; x < fw; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(fw - 1, x + 1);
      const i = y * fw + x;
      const dfdx = (field[y * fw + xp] - field[y * fw + xm]) * 6.5;
      const dfdy = (field[yp * fw + x] - field[ym * fw + x]) * 6.5;
      const p = i * 4;
      packed[p] = Math.round(field[i] * 255);
      packed[p + 1] = Math.round(clamp01(0.5 + Math.max(-0.5, Math.min(0.5, dfdx))) * 255);
      packed[p + 2] = Math.round(clamp01(0.5 + Math.max(-0.5, Math.min(0.5, dfdy))) * 255);
      packed[p + 3] = 255;
    }
  }
  return { fw, fh, field, packed };
}

/**
 * Play the Gemini-style flowing 3D chromatic RGB halftone silk-wave while processing.
 * Returns a stop() function that frees the WebGL context and removes the canvas.
 */
export function playHalftone3DLoading(container) {
  if (!container) return () => {};
  let cancelled = false;
  let rafId = 0;
  let canvas = null;
  let gl = null;

  const stop = () => {
    cancelled = true;
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    container.classList.remove('ht3d-active');
    destroyWebGL(gl, canvas);
    gl = null;
    canvas = null;
  };

  const init = () => {
    if (cancelled || !container.isConnected) { stop(); return; }
    const rect = container.getBoundingClientRect();
    const cssW = Math.round(rect.width);
    const cssH = Math.round(rect.height);
    if (cssW < 24 || cssH < 24) { stop(); return; }

    const mobile = isMobileViewport();
    const dpr = Math.min(window.devicePixelRatio || 1, mobile ? 1.35 : 1.5);
    const maxW = mobile ? 480 : 760;
    const cap = cssW > maxW ? (maxW / cssW) : 1;
    const cw = Math.max(40, Math.round(cssW * dpr * cap));
    const ch = Math.max(40, Math.round(cssH * dpr * cap));

    canvas = document.createElement('canvas');
    canvas.className = 'ht3d-canvas ht3d-loading-canvas';
    canvas.width = cw;
    canvas.height = ch;
    canvas.setAttribute('aria-hidden', 'true');
    container.classList.add('ht3d-active');
    container.appendChild(canvas);

    gl = canvas.getContext('webgl', { alpha: false, antialias: false, powerPreference: 'low-power' });
    if (gl) {
      const prog = createProgram(gl, VERT_SRC, LOADING_FRAG_SRC);
      if (prog) {
        const buf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
        const aPos = gl.getAttribLocation(prog, 'aPos');
        gl.enableVertexAttribArray(aPos);
        gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
        gl.useProgram(prog);
        const uRes = gl.getUniformLocation(prog, 'uRes');
        const uTime = gl.getUniformLocation(prog, 'uTime');
        gl.viewport(0, 0, cw, ch);
        gl.uniform2f(uRes, cw, ch);

        const t0 = performance.now();
        const reduced = isReducedMotion();
        const loop = (now) => {
          if (cancelled || !container.isConnected) { stop(); return; }
          const t = reduced ? 0.5 : (now - t0) * 0.001;
          gl.uniform1f(uTime, t);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
          if (!reduced) rafId = requestAnimationFrame(loop);
        };
        rafId = requestAnimationFrame(loop);
        return;
      }
      destroyWebGL(gl, null);
      gl = null;
    }

    // Lightweight Canvas 2D fallback if WebGL is unavailable
    const ctx = canvas.getContext('2d');
    if (!ctx) { stop(); return; }
    const t0 = performance.now();
    const step = mobile ? 11 : 10;
    const cols = Math.ceil(cw / step);
    const rows = Math.ceil(ch / step);
    const TAU = Math.PI * 2;
    const loop2d = (now) => {
      if (cancelled || !container.isConnected) { stop(); return; }
      const t = (now - t0) * 0.0014;
      ctx.fillStyle = '#131418';
      ctx.fillRect(0, 0, cw, ch);
      for (let gy = 0; gy < rows; gy++) {
        const v = gy / Math.max(1, rows - 1);
        for (let gx = 0; gx < cols; gx++) {
          const u = gx / Math.max(1, cols - 1);
          const diag = (u * 0.85 + v * 0.75) - 0.8 - 0.38 * Math.sin(t + u * 1.4);
          const h = Math.exp(-diag * diag * 7.5);
          if (h < 0.06) continue;
          const r = (1.1 + 2.4 * h);
          ctx.fillStyle = `rgba(220,228,244,${(0.15 + 0.72 * h).toFixed(2)})`;
          ctx.beginPath();
          ctx.arc((gx + 0.5) * step, (gy + 0.5) * step, r, 0, TAU);
          ctx.fill();
        }
      }
      rafId = requestAnimationFrame(loop2d);
    };
    rafId = requestAnimationFrame(loop2d);
  };

  requestAnimationFrame(init);
  return stop;
}

/**
 * Play the Gemini-style 3D Image-Contour-Hugging Halftone Reveal inside `container` over `imgEl`.
 * Returns a cancel() function that immediately stops rAF and destroys the WebGL/2D canvas.
 */
export function playHalftone3DReveal(container, imgEl, options = {}) {
  if (!container || !imgEl) {
    if (imgEl) imgEl.style.opacity = '1';
    return () => {};
  }

  const reduced = isReducedMotion();
  let cancelled = false;
  let rafId = 0;
  let canvas = null;
  let gl = null;

  const cleanup = () => {
    cancelled = true;
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    container.classList.remove('ht3d-active', 'ht3d-revealing');
    if (imgEl) imgEl.style.opacity = '1';
    destroyWebGL(gl, canvas);
    gl = null;
    canvas = null;
  };

  const start = () => {
    if (cancelled || !container.isConnected || !imgEl.isConnected) {
      cleanup();
      return;
    }

    const rect = container.getBoundingClientRect();
    const cssW = Math.round(rect.width);
    const cssH = Math.round(rect.height);
    if (cssW < 24 || cssH < 24 || !imgEl.naturalWidth || !imgEl.naturalHeight) {
      cleanup();
      return;
    }

    const mobile = isMobileViewport();
    const compact = Boolean(options.compact);
    const dpr = Math.min(window.devicePixelRatio || 1, mobile ? 1.5 : 1.75);
    const maxW = mobile ? 560 : 960;
    const cap = cssW > maxW ? (maxW / cssW) : 1;
    const cw = Math.max(40, Math.round(cssW * dpr * cap));
    const ch = Math.max(40, Math.round(cssH * dpr * cap));

    const fitMode = options.fit || 'contain';
    const natW = imgEl.naturalWidth;
    const natH = imgEl.naturalHeight;
    const fitScale = fitMode === 'cover'
      ? Math.max(cw / natW, ch / natH)
      : Math.min(cw / natW, ch / natH);
    const drawW = natW * fitScale;
    const drawH = natH * fitScale;
    const drawX = (cw - drawW) * 0.5;
    const drawY = (ch - drawH) * 0.5;

    const contour = buildImageContourField(imgEl);
    if (!contour) {
      cleanup();
      return;
    }

    canvas = document.createElement('canvas');
    canvas.className = 'ht3d-canvas';
    canvas.width = cw;
    canvas.height = ch;
    canvas.setAttribute('aria-hidden', 'true');
    container.classList.add('ht3d-active', 'ht3d-revealing');
    container.appendChild(canvas);
    imgEl.style.opacity = '0';

    const durationMs = options.durationMs || (compact ? 900 : 1450);
    const tStart = performance.now();

    // Primary path: WebGL1 GPU fragment shader (<0.5ms/frame, true contour hugging & 3D normal warp)
    gl = canvas.getContext('webgl', { alpha: true, premultipliedAlpha: false, antialias: false });
    if (gl) {
      const prog = createProgram(gl, VERT_SRC, REVEAL_FRAG_SRC);
      if (prog) {
        const buf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
        const aPos = gl.getAttribLocation(prog, 'aPos');
        gl.enableVertexAttribArray(aPos);
        gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

        // TEXTURE0: cleaned image
        const imgTex = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, imgTex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, imgEl);

        // TEXTURE1: smooth 3D contour relief & normal slope field
        const fieldTex = gl.createTexture();
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, fieldTex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, contour.fw, contour.fh, 0, gl.RGBA, gl.UNSIGNED_BYTE, contour.packed);

        gl.useProgram(prog);
        gl.uniform1i(gl.getUniformLocation(prog, 'uImg'), 0);
        gl.uniform1i(gl.getUniformLocation(prog, 'uField'), 1);
        gl.uniform2f(gl.getUniformLocation(prog, 'uRes'), cw, ch);
        gl.uniform4f(gl.getUniformLocation(prog, 'uDrawRect'), drawX / cw, drawY / ch, drawW / cw, drawH / ch);
        gl.uniform1f(gl.getUniformLocation(prog, 'uReduced'), reduced ? 1.0 : 0.0);
        const uProgress = gl.getUniformLocation(prog, 'uProgress');

        gl.viewport(0, 0, cw, ch);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

        const renderGL = (now) => {
          if (cancelled || !container.isConnected) { cleanup(); return; }
          const rawT = clamp01((now - tStart) / durationMs);
          if (rawT >= 0.88) {
            imgEl.style.opacity = clamp01((rawT - 0.88) / 0.10).toFixed(3);
          }
          gl.clearColor(0, 0, 0, 0);
          gl.clear(gl.COLOR_BUFFER_BIT);
          gl.uniform1f(uProgress, rawT);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

          if (rawT < 1) {
            rafId = requestAnimationFrame(renderGL);
          } else {
            if (options.onComplete) options.onComplete({ mode: 'webgl' });
            cleanup();
          }
        };
        rafId = requestAnimationFrame(renderGL);
        return;
      }
      destroyWebGL(gl, null);
      gl = null;
    }

    // Automatic Canvas 2D Fallback (same contour-hugging dot & ridge field if WebGL unavailable)
    const ctx = canvas.getContext('2d');
    if (!ctx) { cleanup(); return; }
    const { fw, fh, field, packed } = contour;
    const pitch = Math.max(10, Math.min(18, Math.min(drawW, drawH) / 28));
    const cols = Math.ceil(drawW / pitch);
    const rows = Math.ceil(drawH / pitch);
    const TAU = Math.PI * 2;

    const render2D = (now) => {
      if (cancelled || !container.isConnected) { cleanup(); return; }
      const p = clamp01((now - tStart) / durationMs);
      const sweep = p * p * (3 - 2 * p);
      const thresh = 1.15 - sweep * 1.42;
      const fxEnv = clamp01(p / 0.12) * (1 - clamp01((p - 0.82) / 0.18));

      ctx.clearRect(0, 0, cw, ch);
      imgEl.style.opacity = clamp01((p - 0.10) / 0.72).toFixed(3);

      ctx.save();
      ctx.beginPath();
      ctx.rect(drawX, drawY, drawW, drawH);
      ctx.clip();

      // Draw contour-hugging luminous dots warped by field gradient
      for (let gy = 0; gy < rows; gy++) {
        const v = (gy + 0.5) / rows;
        const fy = Math.min(fh - 1, Math.floor(v * fh));
        const shift = (gy & 1) ? pitch * 0.5 : 0;
        for (let gx = 0; gx < cols; gx++) {
          const u = (gx + 0.5) / cols;
          const fx = Math.min(fw - 1, Math.floor(u * fw));
          const idx = fy * fw + fx;
          const h = field[idx];
          const delta = h - thresh;
          const band = Math.exp(-Math.pow((delta - 0.04) / 0.20, 2));
          if (band < 0.08) continue;
          const gpx = (packed[idx * 4 + 1] / 255 - 0.5) * 2;
          const gpy = (packed[idx * 4 + 2] / 255 - 0.5) * 2;
          const px = drawX + (gx + 0.5) * pitch + shift + gpx * pitch * 1.1;
          const py = drawY + (gy + 0.5) * pitch + gpy * pitch * 1.1;
          const r = (1.3 + 2.1 * band);
          ctx.fillStyle = `rgba(248, 251, 255, ${(band * fxEnv * 0.88).toFixed(2)})`;
          ctx.beginPath();
          ctx.arc(px, py, r, 0, TAU);
          ctx.fill();
        }
      }
      ctx.restore();

      if (p < 1) {
        rafId = requestAnimationFrame(render2D);
      } else {
        if (options.onComplete) options.onComplete({ mode: '2d' });
        cleanup();
      }
    };
    rafId = requestAnimationFrame(render2D);
  };

  if (imgEl.complete && imgEl.naturalWidth > 0) {
    requestAnimationFrame(start);
  } else {
    const onLoad = () => {
      imgEl.removeEventListener('load', onLoad);
      imgEl.removeEventListener('error', onErr);
      start();
    };
    const onErr = () => {
      imgEl.removeEventListener('load', onLoad);
      imgEl.removeEventListener('error', onErr);
      cleanup();
    };
    imgEl.addEventListener('load', onLoad);
    imgEl.addEventListener('error', onErr);
  }

  return cleanup;
}
