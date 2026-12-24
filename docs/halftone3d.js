/**
 * True 3D Perspective Halftone Relief Reveal (Canvas 2D + zero-alloc Float32Arrays).
 *
 * Projects a luminance-modulated 3D halftone dot matrix through a real 3D camera
 * (Rx(pitch) * Ry(yaw) + perspective projection) with grounded shadows on the tilted
 * image plane, a 3D specular highlight on elevated beads, and a diagonal 3D wave
 * that crystallizes directly into the sharp cleaned photo before releasing all buffers.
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

function easeOutCubic(x) {
  const t = 1 - x;
  return 1 - t * t * t;
}

function easeOutQuint(x) {
  const t = 1 - x;
  return 1 - t * t * t * t * t;
}

function easeInOutSine(x) {
  return 0.5 - 0.5 * Math.cos(Math.PI * x);
}

function isMobileViewport() {
  return (typeof window !== 'undefined' && window.innerWidth <= 640) ||
    /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '');
}

/**
 * Play a true 3D perspective halftone relief reveal inside `container` over `imgEl`.
 * Returns a cancel() function that immediately stops rAF and frees all canvas memory.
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
  let sampleCanvas = null;

  const cleanup = () => {
    cancelled = true;
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    container.classList.remove('ht3d-active');
    if (imgEl) {
      imgEl.style.opacity = '1';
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
    const compact = Boolean(options.compact);
    const dpr = Math.min(window.devicePixelRatio || 1, mobile ? 1.4 : 1.5);
    const maxW = mobile ? 520 : 860;
    const scaleCap = cssW > maxW ? (maxW / cssW) : 1;
    const cw = Math.max(40, Math.round(cssW * dpr * scaleCap));
    const ch = Math.max(40, Math.round(cssH * dpr * scaleCap));

    // Exact match to imgEl object-fit box so handoff to sharp <img> is pixel-exact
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

    // Bold, sculptural halftone grid pitch (~400-650 3D beads -> crisp & locked 60 FPS)
    const targetSpan = compact
      ? (mobile ? 10 : 12)
      : (mobile ? 21 : 27);
    const minCell = compact ? 5 : (mobile ? 9.5 : 11);
    const cell = Math.max(minCell, Math.max(drawW, drawH) / targetSpan);
    const cols = Math.max(7, Math.min(34, Math.round(drawW / cell)));
    const rows = Math.max(7, Math.min(30, Math.round(drawH / cell)));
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

    // Precompute 3D halftone relief points in centered plane coordinates (zero per-frame alloc)
    const localX = new Float32Array(count);
    const localY = new Float32Array(count);
    const baseReliefZ = new Float32Array(count);
    const dotPhase = new Float32Array(count);
    const dotR = new Float32Array(count);
    const dotLuma = new Float32Array(count);
    const dotFill = new Array(count);
    const dotRim = new Array(count);

    const stepX = drawW / cols;
    const stepY = drawH / rows;
    const pitch = Math.min(stepX, stepY);
    const maxBeadR = pitch * 0.455;
    const minBeadR = pitch * 0.16;
    const maxDim = Math.max(drawW, drawH);
    const reliefAmp = maxDim * (compact ? 0.10 : 0.13);

    for (let gy = 0; gy < rows; gy++) {
      const rowShift = (gy & 1) ? stepX * 0.18 : -stepX * 0.09;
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
        localX[idx] = (gx + 0.5) * stepX + rowShift - drawW * 0.5;
        localY[idx] = (gy + 0.5) * stepY - drawH * 0.5;
        dotLuma[idx] = luma;

        // Classic halftone modulation: darker / richer tones form larger & taller 3D relief beads
        const inkWeight = 1 - luma;
        dotR[idx] = minBeadR + (maxBeadR - minBeadR) * (0.22 + 0.78 * Math.pow(inkWeight, 0.78));
        // Real 3D relief height driven by tone + subtle radial dome
        const radialDome = Math.max(0, 1 - Math.hypot(u - 0.5, v - 0.5) * 1.45);
        baseReliefZ[idx] = reliefAmp * (0.22 + 0.62 * inkWeight + 0.24 * radialDome);

        // Diagonal top-left -> bottom-right wave phase (finishes right over cleaned bottom-right corner)
        dotPhase[idx] = clamp01(u * 0.56 + v * 0.44);

        const alphaStr = a < 250 ? (a / 255).toFixed(2) : null;
        dotFill[idx] = alphaStr ? `rgba(${r},${g},${b},${alphaStr})` : `rgb(${r},${g},${b})`;
        // Darker underside shade for unmistakable 3D cylindrical/spherical bead depth
        const dr = Math.max(0, Math.round(r * 0.62));
        const dg = Math.max(0, Math.round(g * 0.62));
        const db = Math.max(0, Math.round(b * 0.62));
        dotRim[idx] = alphaStr ? `rgba(${dr},${dg},${db},${alphaStr})` : `rgb(${dr},${dg},${db})`;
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

    const allow3DCamera = !reduced && options.tiltCamera !== false;
    const durationMs = options.durationMs || (compact ? 950 : 1850);
    const focal = Math.max(cw, ch) * 1.28;
    const cx = cw * 0.5;
    const cy = ch * 0.5;
    const halfW = drawW * 0.5;
    const halfH = drawH * 0.5;
    const crestBoost = maxDim * (compact ? 0.14 : 0.20);
    const maxPitchRad = allow3DCamera ? (compact ? 0.30 : 0.44) : 0; // ~25 deg true 3D pitch
    const maxYawRad = allow3DCamera ? (compact ? 0.26 : 0.38) : 0;   // ~22 deg true 3D yaw
    const TAU = Math.PI * 2;
    const tStart = performance.now();

    // Scratch arrays for 4 plane corners (projected matte paper backing under the floating 3D beads)
    const cornerX = [-halfW, halfW, halfW, -halfW];
    const cornerY = [-halfH, -halfH, halfH, halfH];
    const projCX = new Float32Array(4);
    const projCY = new Float32Array(4);

    let frameCount = 0;
    let totalDrawMs = 0;
    let maxFrameGapMs = 0;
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

      // Phase 1 (0..0.34): Sculpted 3D halftone relief rises at dramatic 25-deg camera angle & orbits flat
      // Phase 2 (0.30..0.94): Diagonal 3D wave crest rolls top-left -> bottom-right, crystallizing into sharp photo
      // Phase 3 (0.94..1.00): Pixel-exact lock to native <img> and immediate canvas teardown
      const introPop = easeOutCubic(clamp01(rawT / 0.24));
      const camFlatten = easeOutQuint(clamp01((rawT - 0.14) / 0.44));
      const pitch = maxPitchRad * (1 - camFlatten);
      const yaw = maxYawRad * (1 - camFlatten);
      const camZ = maxDim * (allow3DCamera ? 0.28 * (1 - camFlatten) : 0);

      const sinP = Math.sin(pitch);
      const cosP = Math.cos(pitch);
      const sinY = Math.sin(yaw);
      const cosY = Math.cos(yaw);
      const minDenom = focal * 0.32;

      // Diagonal crystallization wave sweeps from -0.24 -> +1.36 across rawT in [0.30, 0.95]
      const waveProgress = easeInOutSine(clamp01((rawT - 0.30) / 0.65));
      const waveHead = -0.24 + waveProgress * 1.60;
      const waveBand = 0.28;

      ctx.clearRect(0, 0, cw, ch);

      if (rawT >= 0.94) {
        imgEl.style.opacity = clamp01((rawT - 0.94) / 0.06).toFixed(3);
      }

      // 1) Project the 4 plane corners (zero allocation)
      for (let k = 0; k < 4; k++) {
        const x = cornerX[k];
        const y = cornerY[k];
        const y1 = y * cosP;
        const z1 = y * sinP;
        const x2 = x * cosY + z1 * sinY;
        const z2 = -x * sinY + z1 * cosY;
        const s = focal / Math.max(minDenom, focal + camZ - z2);
        projCX[k] = cx + x2 * s;
        projCY[k] = cy + y1 * s;
      }

      const canvasFade = 1 - clamp01((rawT - 0.94) / 0.06);
      ctx.save();
      ctx.globalAlpha = canvasFade;

      // Grounded shadow beneath the tilted 3D studio card
      if (1 - camFlatten > 0.015) {
        const planeLift = 1 - camFlatten;
        ctx.fillStyle = `rgba(15, 17, 21, ${(0.12 * planeLift).toFixed(3)})`;
        ctx.beginPath();
        ctx.moveTo(projCX[0] + 6 * planeLift, projCY[0] + 18 * planeLift);
        ctx.lineTo(projCX[1] + 6 * planeLift, projCY[1] + 18 * planeLift);
        ctx.lineTo(projCX[2] + 6 * planeLift, projCY[2] + 18 * planeLift);
        ctx.lineTo(projCX[3] + 6 * planeLift, projCY[3] + 18 * planeLift);
        ctx.closePath();
        ctx.fill();
      }

      // Crisp matte studio card backing for high halftone dot contrast
      ctx.beginPath();
      ctx.moveTo(projCX[0], projCY[0]);
      ctx.lineTo(projCX[1], projCY[1]);
      ctx.lineTo(projCX[2], projCY[2]);
      ctx.lineTo(projCX[3], projCY[3]);
      ctx.closePath();
      ctx.fillStyle = '#f8f9fb';
      ctx.fill();
      ctx.strokeStyle = 'rgba(15, 17, 21, 0.09)';
      ctx.lineWidth = 1;
      ctx.stroke();

      // 2) Behind the diagonal wave crest, reveal the sharp cleaned photo
      const sweepLine = waveHead - waveBand * 0.32;
      if (sweepLine > 0) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(projCX[0], projCY[0]);
        ctx.lineTo(projCX[1], projCY[1]);
        ctx.lineTo(projCX[2], projCY[2]);
        ctx.lineTo(projCX[3], projCY[3]);
        ctx.closePath();
        ctx.clip();

        const tx = (sweepLine / 0.56 - 0.5) * drawW;
        const ty = -halfH;
        const tY1 = ty * cosP;
        const tZ1 = ty * sinP;
        const tS = focal / Math.max(minDenom, focal + camZ - (-tx * sinY + tZ1 * cosY));
        const pTopX = cx + (tx * cosY + tZ1 * sinY) * tS;
        const pTopY = cy + tY1 * tS;

        const lx = -halfW;
        const ly = (sweepLine / 0.44 - 0.5) * drawH;
        const lY1 = ly * cosP;
        const lZ1 = ly * sinP;
        const lS = focal / Math.max(minDenom, focal + camZ - (-lx * sinY + lZ1 * cosY));
        const pLeftX = cx + (lx * cosY + lZ1 * sinY) * lS;
        const pLeftY = cy + lY1 * lS;

        const dx = pLeftX - pTopX;
        const dy = pLeftY - pTopY;
        const ext = 4.0;
        ctx.beginPath();
        ctx.moveTo(pTopX - dx * ext, pTopY - dy * ext);
        ctx.lineTo(pLeftX + dx * ext, pLeftY + dy * ext);
        ctx.lineTo(projCX[0] - cw, projCY[0] - ch);
        ctx.closePath();
        ctx.clip();

        const centerScale = focal / Math.max(minDenom, focal + camZ);
        const iw = drawW * centerScale;
        const ih = drawH * centerScale;
        if (fitMode === 'cover') {
          const sCover = Math.max(iw / natW, ih / natH);
          const sw = iw / sCover;
          const sh = ih / sCover;
          ctx.drawImage(imgEl, (natW - sw) * 0.5, (natH - sh) * 0.5, sw, sh, cx - iw * 0.5, cy - ih * 0.5, iw, ih);
        } else {
          ctx.drawImage(imgEl, cx - iw * 0.5, cy - ih * 0.5, iw, ih);
        }
        ctx.restore();
      }

      // 3) Grounded cast shadows onto the z=0 plane (single batched path, zero allocation)
      ctx.fillStyle = 'rgba(15, 17, 21, 0.21)';
      ctx.beginPath();
      let hasShadows = false;
      for (let gy = 0; gy < rows; gy++) {
        for (let gx = cols - 1; gx >= 0; gx--) {
          const i = gy * cols + gx;
          const d = waveHead - dotPhase[i];
          if (d > waveBand) continue;

          const settleT = d > 0 ? clamp01(d / waveBand) : 0;
          const crest = d > -waveBand * 0.65 && d < waveBand
            ? Math.sin(clamp01((d + waveBand * 0.65) / (waveBand * 1.65)) * Math.PI)
            : 0;
          const z = (baseReliefZ[i] * introPop * (1 - settleT * 0.85)) + (crest * crestBoost * introPop);
          if (z < 1.5) continue;

          const sxP = localX[i] + z * 0.25;
          const syP = localY[i] + z * 0.35;
          const sy1 = syP * cosP;
          const sz1 = syP * sinP;
          const ss = focal / Math.max(minDenom, focal + camZ - (-sxP * sinY + sz1 * cosY));
          const spx = cx + (sxP * cosY + sz1 * sinY) * ss;
          const spy = cy + sy1 * ss;
          const sr = dotR[i] * introPop * (1 - settleT * 0.35) * ss * 0.96;
          if (sr < 0.7) continue;
          ctx.moveTo(spx + sr, spy);
          ctx.arc(spx, spy, sr, 0, TAU);
          hasShadows = true;
        }
      }
      if (hasShadows) ctx.fill();

      // 4) Extruded 3D Halftone Beads in exact back-to-front painter's order (zero allocation)
      for (let gy = 0; gy < rows; gy++) {
        for (let gx = cols - 1; gx >= 0; gx--) {
          const i = gy * cols + gx;
          const d = waveHead - dotPhase[i];
          if (d > waveBand) continue;

          const settleT = d > 0 ? easeOutCubic(clamp01(d / waveBand)) : 0;
          const crest = d > -waveBand * 0.65 && d < waveBand
            ? Math.sin(clamp01((d + waveBand * 0.65) / (waveBand * 1.65)) * Math.PI)
            : 0;

          const z = (baseReliefZ[i] * introPop * (1 - settleT)) + (crest * crestBoost * introPop);
          const x = localX[i];
          const y = localY[i];

          const ty1 = y * cosP - z * sinP;
          const tz1 = y * sinP + z * cosP;
          const ts = focal / Math.max(minDenom, focal + camZ - (-x * sinY + tz1 * cosY));
          const tpx = cx + (x * cosY + tz1 * sinY) * ts;
          const tpy = cy + ty1 * ts;
          const rProj = dotR[i] * (0.30 + 0.70 * introPop) * (1 + crest * 0.28) * (1 - settleT * 0.25) * ts;
          if (rProj < 0.8) continue;

          const dotAlpha = 1 - settleT * 0.92;
          if (dotAlpha < 0.03) continue;
          ctx.globalAlpha = canvasFade * dotAlpha;

          // 3D extruded bead body/underside
          if (z > 3.0 && rProj > 2.0) {
            const zb = z * 0.38;
            const by1 = y * cosP - zb * sinP;
            const bz1 = y * sinP + zb * cosP;
            const bs = focal / Math.max(minDenom, focal + camZ - (-x * sinY + bz1 * cosY));
            ctx.fillStyle = dotRim[i];
            ctx.beginPath();
            ctx.arc(cx + (x * cosY + bz1 * sinY) * bs, cy + by1 * bs, rProj * 0.97, 0, TAU);
            ctx.fill();
          }

          // Top colored halftone dot face
          ctx.fillStyle = dotFill[i];
          ctx.beginPath();
          ctx.arc(tpx, tpy, rProj, 0, TAU);
          ctx.fill();

          // 3D studio specular crown on elevated beads
          if (rProj > 2.3 && dotLuma[i] < 0.92) {
            const hlAlpha = Math.min(0.46, 0.18 + crest * 0.26 + (1 - camFlatten) * 0.14);
            ctx.fillStyle = `rgba(255, 255, 255, ${hlAlpha.toFixed(3)})`;
            ctx.beginPath();
            ctx.arc(tpx - rProj * 0.28, tpy - rProj * 0.28, rProj * 0.30, 0, TAU);
            ctx.fill();
          }
        }
      }

      ctx.restore();

      const drawMs = performance.now() - t0Draw;
      frameCount++;
      totalDrawMs += drawMs;
      if (dt > maxFrameGapMs && frameCount > 1) maxFrameGapMs = dt;

      if (rawT < 1) {
        rafId = requestAnimationFrame(renderFrame);
      } else {
        if (options.onComplete) {
          options.onComplete({
            frames: frameCount,
            avgDrawMs: Number((totalDrawMs / Math.max(1, frameCount)).toFixed(2)),
            maxFrameGapMs: Number(maxFrameGapMs.toFixed(1)),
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
