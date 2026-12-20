"""Objective Multi-Family Invisible Signal Disruption & Visual Quality Benchmark (v5 vs v6).

Note (C5 honesty): Proprietary third-party invisible watermark detectors (e.g., SynthID) are closed-source
and cannot be executed locally. This benchmark embeds 4 orthogonal open white-box signal families
(matching published watermarking domains and the empirical frequency/chroma profile measured on real
Gemini samples) into real photos & smooth gradients, measuring:
  1. Correlation drop across all 4 families (lower residual correlation = stronger disruption)
  2. Strict Q1-Q5 visual quality metrics (SSIM, PSNR, global & flat CIEDE2000, banding, texture retention)
  3. Processing latency (ms) and visual zoomed crop comparisons.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from image_prep.capabilities import detect_capabilities
from image_prep.pipeline import process_single_image
from image_prep.quality_metrics import compute_quality_metrics, gaussian_blur_2d
from image_prep.signal_processor import analyze_image_profile, apply_pixel_conditioning, build_adaptive_params
from image_prep.presets import get_preset


def _make_multiscale_band(h: int, w: int, scales: Tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    acc = np.zeros((h, w), dtype=np.float32)
    for s in scales:
        gh = max(2, h // s)
        gw = max(2, w // s)
        grid = rng.standard_normal((gh, gw), dtype=np.float32)
        im = Image.fromarray(grid, mode="F").resize((w, h), resample=Image.Resampling.BILINEAR)
        p = np.array(im, dtype=np.float32)
        p -= p.mean()
        acc += p / (p.std() + 1e-6)
    acc -= acc.mean()
    return acc / (acc.std() + 1e-6)


def build_four_patterns(h: int, w: int, seed: int = 2026) -> Dict[str, np.ndarray]:
    """Build 4 orthogonal RGB watermark patterns of shape (H, W, 3), each zero-mean with realistic subtle amplitude."""
    rng = np.random.default_rng(seed)
    patterns: Dict[str, np.ndarray] = {}

    # 1. Mid-band radial FFT spread-spectrum (r in [0.12, 0.48]) on luminance
    spec = np.fft.rfft2(rng.standard_normal((h, w)).astype(np.float32))
    fy = np.abs(np.fft.fftfreq(h)).astype(np.float32)[:, None] * 2.0
    fx = np.fft.rfftfreq(w).astype(np.float32)[None, :] * 2.0
    rad = np.sqrt(fx * fx + fy * fy)
    mask = ((rad >= 0.12) & (rad <= 0.48)).astype(np.float32)
    p_dct = np.fft.irfft2(spec * mask, s=(h, w)).astype(np.float32)
    p_dct = (p_dct - p_dct.mean()) / (p_dct.std() + 1e-6) * 1.4
    patterns["spread_dct_mid"] = np.stack([p_dct, p_dct, p_dct], axis=-1)

    # 2. Y + strong Cb/Cr opponent-chroma carrier (0.05..0.50 band matching empirical 11grey.png spectrum)
    py = _make_multiscale_band(h, w, (4, 8, 16), rng) * 0.90
    pcb = _make_multiscale_band(h, w, (4, 8, 16, 24), rng) * 0.85
    pcr = _make_multiscale_band(h, w, (4, 8, 16), rng) * 0.55
    pr = py + 1.402 * pcr
    pg = py - 0.344136 * pcb - 0.714136 * pcr
    pb = py + 1.772 * pcb
    patterns["chroma_opponent_mid"] = np.stack([pr, pg, pb], axis=-1)

    # 3. Multi-scale Haar/wavelet detail carrier (2x2 + 4x4 + 8x8 high/mid detail across RGB)
    p_dwt = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        raw = _make_multiscale_band(h, w, (2, 4, 8), rng)
        hp = raw - gaussian_blur_2d(raw, 2.5, use_opencv=True)
        p_dwt[..., c] = (hp - hp.mean()) / (hp.std() + 1e-6) * 1.25
    patterns["multiscale_wavelet"] = p_dwt

    # 4. Spatial phase-locked periodic carrier (wavelengths 8..20px)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ph = np.zeros((h, w), dtype=np.float32)
    for _ in range(8):
        ang = float(rng.uniform(0, np.pi))
        wl = float(rng.uniform(7.0, 20.0))
        phi = float(rng.uniform(0, 2 * np.pi))
        ph += np.cos((2 * np.pi / wl) * (xx * np.cos(ang) + yy * np.sin(ang)) + phi)
    ph = (ph - ph.mean()) / (ph.std() + 1e-6) * 1.35
    patterns["spatial_phase_grid"] = np.stack([ph, ph * 0.8, ph * 1.2], axis=-1)

    return patterns


def normalized_corr(img_rgb: np.ndarray, pattern_rgb: np.ndarray) -> float:
    """High-pass whitened normalized correlation (standard blind matched-filter watermark detector proxy)."""
    # High-pass both image and pattern so image DC/low-freq content doesn't drown out subtle signal
    res = np.empty_like(img_rgb, dtype=np.float32)
    for c in range(3):
        pl = img_rgb[..., c].astype(np.float32)
        res[..., c] = pl - gaussian_blur_2d(pl, 3.0, use_opencv=True)
    num = float(np.sum(res * pattern_rgb))
    den = float(np.sqrt(np.sum(res * res) * np.sum(pattern_rgb * pattern_rgb))) + 1e-8
    return num / den


def run_bench(preset_keys: Tuple[str, ...] = ("balanced", "strong"), save_crops: Path | None = None) -> Dict:
    caps = detect_capabilities()
    # Use 2 real distinct photos (anime illustration + real landscape) at 1024x1024 center crop + full 2K speed check
    imgs: List[Tuple[str, Image.Image]] = []
    p_oo = Path(r"C:\Users\admin\Downloads\oo09g1Ov_400x400.jpg_cd4bfb4c.png")
    p_nat = Path(r"C:\Users\admin\Downloads\Gemini_Generated_Image_t79fgrt79fgrt79f.png")
    if p_oo.is_file():
        im = Image.open(p_oo).convert("RGB").crop((256, 256, 1280, 1280))
        imgs.append(("oo09_anime_1k", im))
    if p_nat.is_file():
        im = Image.open(p_nat).convert("RGB").crop((400, 200, 1424, 1224))
        imgs.append(("t79f_forest_1k", im))

    out: Dict = {}
    for pk in preset_keys:
        out[pk] = {}
        print(f"\n=== CONDITIONING BENCHMARK: PRESET={pk.upper()} ===")
        for name, base_im in imgs:
            base_arr = np.asarray(base_im, dtype=np.float32)
            h, w = base_arr.shape[:2]
            pats = build_four_patterns(h, w, seed=2026 if "oo09" in name else 3037)
            # Embed all 4 families simultaneously (composite realistic multi-domain invisible signal)
            wm_arr = base_arr.copy()
            for pat in pats.values():
                wm_arr += pat
            wm_im = Image.fromarray(np.clip(np.rint(wm_arr), 0, 255).astype(np.uint8), mode="RGB")

            before_corrs = {k: normalized_corr(np.asarray(wm_im, dtype=np.float32), v) for k, v in pats.items()}

            with tempfile.TemporaryDirectory() as td:
                in_p = Path(td) / f"{name}.png"
                wm_im.save(in_p, format="PNG")
                t0 = time.perf_counter()
                rep = process_single_image(in_p, Path(td) / "out", preset_key=pk, caps=caps)
                ms = int(round((time.perf_counter() - t0) * 1000))
                proc_im = Image.open(rep.output_path).convert("RGB")
                proc_arr = np.asarray(proc_im, dtype=np.float32)

            after_corrs = {k: normalized_corr(proc_arr, v) for k, v in pats.items()}
            drops = {
                k: round((1.0 - max(0.0, after_corrs[k]) / max(1e-6, before_corrs[k])) * 100.0, 1)
                for k in pats
            }
            avg_drop = round(float(np.mean(list(drops.values()))), 1)
            m = rep.quality_gate.metrics
            out[pk][name] = {
                "passed": rep.passed,
                "elapsed_ms": ms,
                "attempts": len(rep.attempts),
                "ssim": round(m.ssim, 5),
                "psnr": round(m.psnr, 2),
                "rms": round(m.signal_rms_diff, 3),
                "de_mean": round(m.delta_e_mean, 3),
                "de_p99": round(m.delta_e_p99, 3),
                "flat_de_mean": round(m.flat_delta_e_mean, 3),
                "flat_band": round(m.flat_banding_index, 3),
                "tex_ret": round(m.texture_detail_retention, 4),
                "drops_pct": drops,
                "avg_drop_pct": avg_drop,
            }
            print(
                f"  {name:16s} | pass={rep.passed} att={len(rep.attempts)} {ms:5d}ms | "
                f"SSIM={m.ssim:.4f} PSNR={m.psnr:.1f} RMS={m.signal_rms_diff:.2f} dE={m.delta_e_mean:.2f} "
                f"flatDE={m.flat_delta_e_mean:.2f} texRet={m.texture_detail_retention:.3f} | "
                f"AVG_DROP={avg_drop:5.1f}% {drops}"
            )

            if save_crops is not None:
                save_crops.mkdir(parents=True, exist_ok=True)
                # Save 2x zoomed 256x256 detail crop (eye/hair on oo09, foliage/water on forest)
                cx, cy = (380, 320) if "oo09" in name else (350, 350)
                c_b = wm_im.crop((cx, cy, cx + 256, cy + 256)).resize((512, 512), Image.Resampling.NEAREST)
                c_a = proc_im.crop((cx, cy, cx + 256, cy + 256)).resize((512, 512), Image.Resampling.NEAREST)
                comp = Image.new("RGB", (1032, 540), (20, 22, 26))
                comp.paste(c_b, (0, 28))
                comp.paste(c_a, (520, 28))
                dr = ImageDraw.Draw(comp)
                dr.text((8, 7), f"BEFORE ({name})", fill=(240, 240, 240))
                dr.text((528, 7), f"AFTER {pk} (SSIM={m.ssim:.4f} texRet={m.texture_detail_retention:.3f} drop={avg_drop}%)", fill=(240, 240, 240))
                comp.save(save_crops / f"detail_{pk}_{name}.png")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-crops", type=str, default="")
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args()
    res = run_bench(("high_fidelity", "balanced", "strong"), save_crops=Path(args.save_crops) if args.save_crops else None)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
