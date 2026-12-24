/**
 * Lightweight 3D Halftone Reveal renderer (Canvas 2D + typed arrays).
 * Renders a perspective-elevated halftone dot wave that settles smoothly into
 * the sharp target image, then tears down its canvas buffer (zero idle CPU/RAM).
 */

const REDUCED_MOTION_MQ = typeof window !== 'undefined' && window.matchMedia
  ? window.matchMedia('(prefers-reduced-motion: reduce)')
  : null;

function isReducedMotion() {
  return Boolean(REDUCED_MOTION_MQ && REDUCED_MOTION_MQ.matches);
}

function easeOutCubic(x) {
  const t = 1 - x;
  return 1 - t * t * t;
}

function easeOutQuint(x) {
  const t = 1 - x;
  return 1 - t * t * t * t * t;
}

function clamp01(x) {
  return x <= 0 ? 0 : (x >= 1 ? 1 : x);
}

function isMobileViewport() {
  return (typeof window !== 'undefined' && window.innerWidth <= 640) ||
    /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '');
}

/**
 * Play a 3D halftone reveal inside `container` over `imgEl`.
 * Returns a cancel() function that cleanly releases all canvas resources.
 */
export function playHalftone3DReveal(container, imgEl, options = {}) {
  if (!container || !imgEl || isReducedMotion()) {
    if (imgEl) imgEl.style.opacity = '1';
    return () => {};
  }

  let cancelled = false;
  let rafId = 0;
  let canvas = null;
  let sampleCanvas = null;

  const cleanup = () => {
    cancelled = true;
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    container.classList.remove('ht3d-active');
    container.style.transform = '';
    if (imgEl) {
      imgEl.style.opacity = '1';
      imgEl.style.transform = '';
    }
    if (canvas) {
      canvas.width = 0;
      canvas.height = 0;
      canvas.remove();
      canvas = null;
    }
    if (sampleCanvas) {
      sampleCanvas.width = 0;
      sampleCanvas.height = 0;
      sampleCanvas = null;
    }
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
    const dpr = Math.min(window.devicePixelRatio || 1, mobile ? 1.35 : 1.5);
    const maxW = mobile ? 480 : 720;
    const scaleCap = cssW > maxW ? (maxW / cssW) : 1;
    const cw = Math.max(32, Math.round(cssW * dpr * scaleCap));
    const ch = Math.max(32, Math.round(cssH * dpr * scaleCap));

    // Compute exact "object-fit" draw rect matching imgEl (contain or cover)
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

    // Adaptive halftone pitch based on longer image edge so portrait & landscape look equally bold & 3D
    const targetSpan = options.compact
      ? (mobile ? 10 : 12)
      : (mobile ? 22 : 30);
    const minCell = options.compact ? 4.5 : (mobile ? 7.5 : 8.5);
    const cell = Math.max(minCell, Math.max(drawW, drawH) / targetSpan);
    const cols = Math.max(6, Math.min(38, Math.ceil(drawW / cell)));
    const rows = Math.max(6, Math.min(34, Math.ceil(drawH / cell)));
    const count = cols * rows;

    // Single fast downsample of the cleaned image into cols x rows grid
    sampleCanvas = document.createElement('canvas');
    sampleCanvas.width = cols;
    sampleCanvas.height = rows;
    const sctx = sampleCanvas.getContext('2d', { willReadFrequently: true });
    if (!sctx) {
      cleanup();
      return;
    }
    sctx.imageSmoothingEnabled = true;
    sctx.imageSmoothingQuality = 'medium';
    if (fitMode === 'cover') {
      const srcScale = Math.max(cols / natW, rows / natH);
      const sw = cols / srcScale;
      const sh = rows / srcScale;
      sctx.drawImage(imgEl, (natW - sw) * 0.5, (natH - sh) * 0.5, sw, sh, 0, 0, cols, rows);
    } else {
      sctx.drawImage(imgEl, 0, 0, cols, rows);
    }
    const pixels = sctx.getImageData(0, 0, cols, rows).data;
    sampleCanvas.width = 0;
    sampleCanvas.height = 0;
    sampleCanvas = null;

    // Precompute flat typed arrays (zero per-frame allocations)
    const dotX = new Float32Array(count);
    const dotY = new Float32Array(count);
    const dotLuma = new Float32Array(count);
    const dotPhase = new Float32Array(count);
    const dotRBase = new Float32Array(count);
    const dotStyle = new Array(count);

    const stepX = drawW / cols;
    const stepY = drawH / rows;
    const fullRadius = Math.hypot(stepX, stepY) * 0.54;
    const baseRadius = Math.min(stepX, stepY) * 0.46;

    for (let gy = 0; gy < rows; gy++) {
      // Classic print halftone stagger on alternate rows for organic optical density
      const rowOffset = (gy & 1) ? stepX * 0.22 : -stepX * 0.10;
      const v = rows > 1 ? gy / (rows - 1) : 0.5;
      for (let gx = 0; gx < cols; gx++) {
        const idx = gy * cols + gx;
        const p = idx * 4;
        const r = pixels[p];
        const g = pixels[p + 1];
        const b = pixels[p + 2];
        const a = pixels[p + 3];
        const luma = (0.299 * r + 0.587 * g + 0.114 * b) / 255;

        const u = cols > 1 ? gx / (cols - 1) : 0.5;
        dotX[idx] = drawX + (gx + 0.5) * stepX + rowOffset;
        dotY[idx] = drawY + (gy + 0.5) * stepY;
        dotLuma[idx] = luma;
        // Diagonal 3D wave with subtle radial bow so center pops toward viewer
        const radial = Math.hypot(u - 0.5, v - 0.5) * 0.18;
        dotPhase[idx] = clamp01(u * 0.52 + v * 0.34 + radial);
        // Stronger contrast tones start as bolder print halftone dots
        dotRBase[idx] = baseRadius * (0.34 + 0.66 * (1 - luma * 0.65));
        dotStyle[idx] = a < 250 ? `rgba(${r},${g},${b},${(a / 255).toFixed(2)})` : `rgb(${r},${g},${b})`;
      }
    }

    canvas = document.createElement('canvas');
    canvas.className = 'ht3d-canvas';
    canvas.width = cw;
    canvas.height = ch;
    canvas.setAttribute('aria-hidden', 'true');
    const ctx = canvas.getContext('2d', { alpha: true });
    if (!ctx) {
      cleanup();
      return;
    }

    container.classList.add('ht3d-active');
    container.appendChild(canvas);
    imgEl.style.opacity = '0';

    const durationMs = options.durationMs || (options.compact ? 680 : 1120);
    const focal = Math.max(cw, ch) * 1.05;
    const maxElevation = Math.min(cw, ch) * (options.compact ? 0.24 : 0.32);
    const cx = cw * 0.5;
    const cy = ch * 0.5;
    const maxTiltX = options.tiltContainer === false ? 0 : (options.compact ? 6 : 9.5);
    const maxTiltY = options.tiltContainer === false ? 0 : (options.compact ? -7 : -10.5);
    const TAU = Math.PI * 2;
    const tStart = performance.now();

    let frameCount = 0;
    let totalDrawMs = 0;
    let maxFrameMs = 0;
    let prevTick = tStart;

    const renderFrame = (now) => {
      if (cancelled || !container.isConnected) {
        cleanup();
        return;
      }
      const dt = now - prevTick;
      prevTick = now;
      const t0Draw = performance.now();
      const rawT = clamp01((now - tStart) / durationMs);
      const settle = easeOutQuint(rawT);

      // Smooth 3D card-plane perspective settle on the container (GPU transform)
      if (maxTiltX !== 0 || maxTiltY !== 0) {
        const tiltLeft = 1 - settle;
        const rx = (maxTiltX * tiltLeft).toFixed(2);
        const ry = (maxTiltY * tiltLeft).toFixed(2);
        const sc = (0.968 + 0.032 * settle).toFixed(4);
        container.style.transform = `perspective(920px) rotateX(${rx}deg) rotateY(${ry}deg) scale(${sc})`;
      }

      // Cross-fade sharp native image cleanly in the final 34%
      const imgAlpha = clamp01((rawT - 0.62) / 0.34);
      imgEl.style.opacity = easeOutCubic(imgAlpha).toFixed(3);

      // Fade halftone layer out cleanly once dots lock flush onto the image
      const canvasAlpha = 1 - easeOutCubic(clamp01((rawT - 0.68) / 0.32));
      ctx.clearRect(0, 0, cw, ch);

      if (canvasAlpha > 0.01) {
        ctx.save();
        ctx.globalAlpha = canvasAlpha;

        // Crisp paper-matte backdrop during early dot assembly (disappears as image emerges)
        const paperAlpha = (1 - easeOutCubic(clamp01((rawT - 0.30) / 0.44))) * 0.92;
        if (paperAlpha > 0.01) {
          ctx.fillStyle = `rgba(241, 242, 245, ${paperAlpha.toFixed(3)})`;
          ctx.fillRect(drawX, drawY, drawW, drawH);
        }

        // Clip cleanly to the image bounds so dots never bleed outside the frame
        ctx.beginPath();
        ctx.rect(drawX, drawY, drawW, drawH);
        ctx.clip();

        // Pass 1: Soft grounded cast shadows for dots currently elevated in Z
        ctx.fillStyle = 'rgba(15, 17, 21, 0.16)';
        ctx.beginPath();
        let hasShadows = false;
        for (let i = 0; i < count; i++) {
          const localT = clamp01((rawT * 1.44 - dotPhase[i] * 0.48) / 0.76);
          if (localT <= 0.01) continue;
          const elev = Math.sin(localT * Math.PI) * (1 - localT * 0.30);
          if (elev < 0.05) continue;
          const z = elev * maxElevation;
          const rCur = dotRBase[i] * (0.28 + 0.72 * easeOutCubic(localT)) * (1 + elev * 0.18);
          const sx = dotX[i] + z * 0.18;
          const sy = dotY[i] + z * 0.26;
          ctx.moveTo(sx + rCur, sy);
          ctx.arc(sx, sy, rCur, 0, TAU);
          hasShadows = true;
        }
        if (hasShadows) ctx.fill();

        // Pass 2: Elevated 3D perspective-projected colored halftone dots
        for (let i = 0; i < count; i++) {
          const localT = clamp01((rawT * 1.44 - dotPhase[i] * 0.48) / 0.76);
          if (localT <= 0.005) continue;

          // Smooth pop-up -> settle-to-plane Z arc
          const appear = easeOutCubic(localT);
          const elev = Math.sin(localT * Math.PI) * (1 - localT * 0.30);
          const z = elev * maxElevation;
          const persp = focal / Math.max(focal * 0.35, focal - z);

          const px = cx + (dotX[i] - cx) * persp;
          const py = cy + (dotY[i] - cy) * persp;

          // Radius transitions from halftone print dot -> full tile coverage as dot lands
          const lockT = clamp01((localT - 0.56) / 0.44);
          const radius = (dotRBase[i] * (0.28 + 0.72 * appear) + (fullRadius - dotRBase[i]) * easeOutCubic(lockT)) * persp;

          ctx.fillStyle = dotStyle[i];
          ctx.beginPath();
          ctx.arc(px, py, radius, 0, TAU);
          ctx.fill();

          // Crisp 3D specular crown on raised dots (fades away as z -> 0)
          if (elev > 0.14 && radius > 2.2 && dotLuma[i] < 0.90) {
            ctx.fillStyle = `rgba(255, 255, 255, ${(elev * 0.30).toFixed(3)})`;
            ctx.beginPath();
            ctx.arc(px - radius * 0.27, py - radius * 0.27, radius * 0.33, 0, TAU);
            ctx.fill();
          }
        }
        ctx.restore();
      }

      const drawMs = performance.now() - t0Draw;
      frameCount++;
      totalDrawMs += drawMs;
      if (dt > maxFrameMs && frameCount > 1) maxFrameMs = dt;

      if (rawT < 1) {
        rafId = requestAnimationFrame(renderFrame);
      } else {
        if (options.onComplete) {
          options.onComplete({
            frames: frameCount,
            avgDrawMs: Number((totalDrawMs / Math.max(1, frameCount)).toFixed(2)),
            maxFrameGapMs: Number(maxFrameMs.toFixed(1)),
            dots: count,
          });
        }
        cleanup();
      }
    };

    rafId = requestAnimationFrame(renderFrame);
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
