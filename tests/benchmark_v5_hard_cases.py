"""Comprehensive Hard-Case Benchmark Suite for Corner Watermark Cleaner (v4 baseline vs v5).

Strictly separates:
  - split="tuning"   : used during algorithm design and calibration
  - split="heldout"  : held-out final verification dataset with independent scenes,
                       crops, scales, JPEG qualities, color LUTs, and adversarial negatives

All thresholds are locked before v5 implementation and must NOT be loosened.
Can evaluate Python production entrypoint directly and export visual before/after crops.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from image_prep.corner_mark_cleaner import ALPHA_48, WM_WHITE, detect_and_remove_corner_mark

ALPHA_DIR = Path(r"C:\Users\admin\Downloads\alphareverbno")
REAL_PHOTOS = {
    "tuning": [
        Path(r"C:\Users\admin\Downloads\Gemini_Generated_Image_t79fgrt79fgrt79f.png"),
    ],
    "heldout": [
        Path(r"C:\Users\admin\Downloads\Gemini_Generated_Image_lqs9ulqs9ulqs9ul.png"),
        Path(r"C:\Users\admin\Downloads\Gemini_Generated_Image_jhs76pjhs76pjhs76p.png"),
    ],
}
# Correct exact filename on disk for third real photo
_REAL_3 = Path(r"C:\Users\admin\Downloads\Gemini_Generated_Image_jhs76pjhs76pjhs7.png")
REAL_PHOTOS["heldout"][1] = _REAL_3


def _build_gt_sdf_48() -> np.ndarray:
    """High-accuracy 48x48 signed distance field built from empirical ALPHA_48 for realistic vector marks."""
    peak = float(np.max(ALPHA_48))
    cov = np.clip(ALPHA_48 / peak, 0.0, 1.0)
    inside = cov >= 0.5
    # Exact Euclidean distance transform using pure NumPy (no SciPy required)
    h, w = cov.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    in_pts = np.argwhere(inside).astype(np.float32)
    out_pts = np.argwhere(~inside).astype(np.float32)

    d_in = np.zeros((h, w), dtype=np.float32)
    d_out = np.zeros((h, w), dtype=np.float32)
    for y in range(h):
        for x in range(w):
            if inside[y, x]:
                d2 = (out_pts[:, 0] - y) ** 2 + (out_pts[:, 1] - x) ** 2
                d_in[y, x] = math.sqrt(float(np.min(d2))) - 0.5
            else:
                d2 = (in_pts[:, 0] - y) ** 2 + (in_pts[:, 1] - x) ** 2
                d_out[y, x] = math.sqrt(float(np.min(d2))) - 0.5
    sdf = np.where(inside, d_in, -d_out).astype(np.float32)
    aa = (cov > 0.01) & (cov < 0.99)
    sdf[aa] = cov[aa] - 0.5
    return sdf


_GT_SDF_48 = _build_gt_sdf_48()
_ALPHA_PEAK = float(np.max(ALPHA_48))


def render_gt_alpha(size: float, dx: float = 0.0, dy: float = 0.0, blur_sigma: float = 0.0) -> Tuple[np.ndarray, int]:
    """Render ground-truth vector-sharp watermark alpha at arbitrary float size & sub-pixel shift."""
    if abs(size - 48.0) < 1e-4 and abs(dx) < 1e-4 and abs(dy) < 1e-4 and blur_sigma < 1e-4:
        return ALPHA_48.copy(), 48

    pad = max(2, int(math.ceil(blur_sigma * 3.0)) + 2)
    out_sz = int(math.ceil(size)) + 2 * pad
    # Map output pixel center (ox, oy) to 48x48 SDF coordinates
    scale = 48.0 / float(size)
    ys = (np.arange(out_sz, dtype=np.float32) - pad - dy + 0.5) * scale - 0.5
    xs = (np.arange(out_sz, dtype=np.float32) - pad - dx + 0.5) * scale - 0.5
    gx, gy = np.meshgrid(xs, ys)

    # Bilinear sample SDF with extrapolated negative outside border
    x0 = np.floor(gx).astype(np.int32)
    y0 = np.floor(gy).astype(np.int32)
    fx = gx - x0
    fy = gy - y0

    def sample_sdf(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
        cx = np.clip(ix, 0, 47)
        cy = np.clip(iy, 0, 47)
        val = _GT_SDF_48[cy, cx]
        # Extrapolate distance smoothly outside [0, 47]
        ox_d = np.maximum(0, -ix) + np.maximum(0, ix - 47)
        oy_d = np.maximum(0, -iy) + np.maximum(0, iy - 47)
        outside_d = np.sqrt(ox_d.astype(np.float32) ** 2 + oy_d.astype(np.float32) ** 2)
        return val - outside_d

    s00 = sample_sdf(x0, y0)
    s10 = sample_sdf(x0 + 1, y0)
    s01 = sample_sdf(x0, y0 + 1)
    s11 = sample_sdf(x0 + 1, y0 + 1)
    sdf = (s00 * (1.0 - fx) + s10 * fx) * (1.0 - fy) + (s01 * (1.0 - fx) + s11 * fx) * fy

    # Scale SDF to target pixel units & convert to 1px crisp AA coverage
    sdf_px = sdf * (float(size) / 48.0)
    cov = np.clip(sdf_px + 0.5, 0.0, 1.0)
    alpha = (cov * _ALPHA_PEAK).astype(np.float32)

    if blur_sigma > 0.05:
        im = Image.fromarray(np.clip(alpha * 1000.0, 0, 255).astype(np.uint8), mode="L")
        # High precision float Gaussian blur via separable 1D kernel
        rad = max(1, int(math.ceil(3.0 * blur_sigma)))
        k = np.exp(-0.5 * (np.arange(-rad, rad + 1, dtype=np.float32) / blur_sigma) ** 2)
        k /= k.sum()
        tmp = np.zeros_like(alpha)
        pa = np.pad(alpha, ((0, 0), (rad, rad)), mode="constant")
        for i, w in enumerate(k):
            tmp += w * pa[:, i : i + out_sz]
        out = np.zeros_like(alpha)
        pt = np.pad(tmp, ((rad, rad), (0, 0)), mode="constant")
        for i, w in enumerate(k):
            out += w * pt[i : i + out_sz, :]
        alpha = out
    alpha[alpha < 0.002] = 0.0
    return alpha, pad


def stamp_watermark(
    bg_rgb: np.ndarray,
    x: int,
    y: int,
    size: float = 48.0,
    dx: float = 0.0,
    dy: float = 0.0,
    blur_sigma: float = 0.0,
    wm_color: Tuple[float, float, float] = (WM_WHITE, WM_WHITE, WM_WHITE),
) -> Tuple[np.ndarray, np.ndarray]:
    """Composite watermark onto bg_rgb and return (watermarked_u8, full_alpha_map)."""
    h, w = bg_rgb.shape[:2]
    alpha_patch, pad = render_gt_alpha(size, dx=dx, dy=dy, blur_sigma=blur_sigma)
    ah, aw = alpha_patch.shape
    px = x - pad
    py = y - pad
    if abs(size - 48.0) < 1e-4 and abs(dx) < 1e-4 and abs(dy) < 1e-4 and blur_sigma < 1e-4:
        px, py = x, y

    full_a = np.zeros((h, w), dtype=np.float32)
    y0 = max(0, py)
    x0 = max(0, px)
    y1 = min(h, py + ah)
    x1 = min(w, px + aw)
    if y1 > y0 and x1 > x0:
        full_a[y0:y1, x0:x1] = alpha_patch[y0 - py : y1 - py, x0 - px : x1 - px]

    wm_col = np.array(wm_color, dtype=np.float32).reshape(1, 1, 3)
    out = bg_rgb.astype(np.float32) * (1.0 - full_a[..., None]) + wm_col * full_a[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), full_a


def make_synthetic_scene(w: int, h: int, seed: int, style: str = "natural") -> np.ndarray:
    """Generate realistic photographic-like scene (gradients, organic textures, lighting, sky, foliage)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / max(1, w - 1)
    ny = yy / max(1, h - 1)

    if style == "dark_forest":
        r = 28 + 35 * nx + 18 * np.sin(5 * nx + 3 * ny)
        g = 52 + 45 * (1 - ny) + 22 * np.cos(4 * nx - 6 * ny)
        b = 34 + 28 * ny + 15 * np.sin(7 * ny)
        tex = rng.normal(0, 8.5, (h, w, 3)).astype(np.float32)
        # Smooth multi-scale foliage clumps
        arr = np.stack([r, g, b], axis=-1) + tex
    elif style == "sunset_overexposed":
        # Bright clipped sunset corner in bottom-right: R clips at 255, G ~ 210, B ~ 140
        r = 215 + 55 * (nx * 0.6 + ny * 0.4)
        g = 155 + 65 * (nx * 0.5 + ny * 0.5)
        b = 95 + 55 * (nx * 0.5 + ny * 0.5)
        arr = np.stack([r, g, b], axis=-1) + rng.normal(0, 1.5, (h, w, 3)).astype(np.float32)
    elif style == "bright_sky":
        # Very bright cloud/sky ~ 242..252
        r = 236 + 15 * nx + 6 * np.sin(8 * nx + 4 * ny)
        g = 240 + 12 * ny + 5 * np.cos(6 * ny)
        b = 244 + 10 * (nx + ny) * 0.5
        arr = np.stack([r, g, b], axis=-1)
    elif style == "partial_sun_clip":
        # Vertical transition across watermark: left half blue sky (130, 175, 225), right half blown sun (255, 255, 255)
        arr = np.zeros((h, w, 3), dtype=np.float32)
        arr[..., 0] = 135 + 25 * ny
        arr[..., 1] = 175 + 20 * ny
        arr[..., 2] = 225 + 15 * ny
        # Bright blown cloud/sun disk clipping bottom-right half of star area
        cx = w - 96 - 12
        cy = h - 96 - 24
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        blob = np.clip((38.0 - dist) / 10.0, 0.0, 1.0)
        arr = arr * (1.0 - blob[..., None]) + 255.0 * blob[..., None]
    elif style == "brick_texture":
        # Rich structured architectural scene
        r = 125 + 40 * np.sin(20 * nx) * np.cos(14 * ny) + 20 * ny
        g = 82 + 30 * np.sin(18 * nx + 0.5) * np.cos(12 * ny) + 15 * nx
        b = 68 + 25 * np.cos(15 * nx - 10 * ny)
        arr = np.stack([r, g, b], axis=-1) + rng.normal(0, 5.0, (h, w, 3)).astype(np.float32)
    else:
        # Balanced photo-like smooth+textured landscape
        r = 65 + 95 * nx + 35 * np.sin(4 * nx + 2 * ny + seed)
        g = 85 + 75 * (1 - ny) + 30 * np.cos(3 * nx - 5 * ny + seed)
        b = 110 + 60 * ny + 25 * np.sin(6 * nx + 4 * ny)
        # Add fine organic grain
        arr = np.stack([r, g, b], axis=-1) + rng.normal(0, 3.5, (h, w, 3)).astype(np.float32)

    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def apply_color_filter(rgb_u8: np.ndarray, kind: str) -> np.ndarray:
    x = rgb_u8.astype(np.float32)
    if kind == "warm_sepia":
        # Warm film LUT: boosts warm amber, lowers blue highlight ceiling
        r = x[..., 0] * 0.88 + x[..., 1] * 0.14 + 8.0
        g = x[..., 0] * 0.08 + x[..., 1] * 0.78 + x[..., 2] * 0.06 + 4.0
        b = x[..., 1] * 0.10 + x[..., 2] * 0.62 + 2.0
        out = np.stack([r, g, b], axis=-1)
    elif kind == "cool_teal":
        r = x[..., 0] * 0.70 + 6.0
        g = x[..., 1] * 0.89 + x[..., 2] * 0.06 + 4.0
        b = x[..., 2] * 0.94 + x[..., 1] * 0.08 + 10.0
        out = np.stack([r, g, b], axis=-1)
    elif kind == "matte_faded":
        # Lifted blacks (+30), compressed whites (~212)
        out = 30.0 + x * 0.72
    elif kind == "exposure_dark":
        # Exposure -30%
        out = x * 0.70
    elif kind == "scurve_punch":
        # Nonlinear high-contrast S-curve
        t = x / 255.0
        s = t + 0.16 * np.sin(2.0 * math.pi * (t - 0.5))
        out = np.clip(s, 0.0, 1.0) * 255.0
    elif kind == "exposure_boost_clip":
        # Exposure +14% -> pushes bright background & watermark into 255 saturation
        out = x * 1.14
    else:
        out = x
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def encode_decode_jpeg(rgb_u8: np.ndarray, quality: int, subsampling: int = 2) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb_u8, mode="RGB").save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    buf.seek(0)
    with Image.open(buf) as im:
        im.load()
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def dilate_mask_2px(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            if dx == 0 and dy == 0:
                continue
            shifted = np.zeros_like(mask)
            sy0, sy1 = max(0, -dy), mask.shape[0] - max(0, dy)
            sx0, sx1 = max(0, -dx), mask.shape[1] - max(0, dx)
            ty0, ty1 = max(0, dy), mask.shape[0] - max(0, -dy)
            tx0, tx1 = max(0, dx), mask.shape[1] - max(0, -dx)
            shifted[ty0:ty1, tx0:tx1] = mask[sy0:sy1, sx0:sx1]
            out |= shifted
    return out


@dataclass
class BenchCase:
    case_id: str
    category: str
    has_mark: bool
    image: Image.Image
    gt_clean: Optional[np.ndarray] = None
    gt_alpha: Optional[np.ndarray] = None
    expected_bbox: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
    notes: str = ""


@dataclass
class CaseEvalResult:
    case_id: str
    category: str
    has_mark: bool
    passed: bool
    detected: bool
    removed: bool
    elapsed_ms: float
    bbox_pred: Optional[List[int]]
    bbox_gt: Optional[List[int]]
    err_before: Optional[float] = None
    err_after: Optional[float] = None
    p95_after: Optional[float] = None
    contour_ring_mae: Optional[float] = None
    tip_mae: Optional[float] = None
    clipped_min_dip: Optional[float] = None
    outside_max_diff: float = 0.0
    grad_ncc_before: float = 0.0
    grad_ncc_after: float = 0.0
    edge_ratio_after: float = 1.0
    layout_tag: str = ""
    fail_reason: str = ""


def _add_distractor(arr: np.ndarray, kind: str, cx: int, cy: int) -> np.ndarray:
    im = Image.fromarray(arr.copy(), mode="RGB")
    draw = ImageDraw.Draw(im)
    if kind == "diag_roof":
        draw.polygon([(cx - 40, cy + 40), (cx + 45, cy - 45), (cx + 70, cy - 20), (cx - 15, cy + 65)], fill=(245, 245, 242))
    elif kind == "white_circle":
        draw.ellipse([cx - 22, cy - 22, cx + 22, cy + 22], fill=(248, 248, 250))
    elif kind == "white_diamond":
        draw.polygon([(cx, cy - 24), (cx + 24, cy), (cx, cy + 24), (cx - 24, cy)], fill=(235, 235, 235))
    elif kind == "plus_cross":
        draw.rectangle([cx - 4, cy - 24, cx + 4, cy + 24], fill=(240, 240, 240))
        draw.rectangle([cx - 24, cy - 4, cx + 24, cy + 4], fill=(240, 240, 240))
    elif kind == "x_cross":
        draw.line([(cx - 22, cy - 22), (cx + 22, cy + 22)], fill=(240, 240, 240), width=7)
        draw.line([(cx - 22, cy + 22), (cx + 22, cy - 22)], fill=(240, 240, 240), width=7)
    elif kind == "text_stamp":
        draw.rectangle([cx - 24, cy - 10, cx + 24, cy + 10], fill=(230, 230, 230))
        draw.rectangle([cx - 18, cy - 5, cx + 18, cy + 5], fill=(60, 60, 60))
    elif kind == "soft_bokeh":
        out = arr.astype(np.float32)
        yy, xx = np.mgrid[0 : arr.shape[0], 0 : arr.shape[1]].astype(np.float32)
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 16.0 ** 2))
        out = out * (1.0 - 0.35 * g[..., None]) + 252.0 * (0.35 * g[..., None])
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return np.asarray(im, dtype=np.uint8)


def build_benchmark_suite(split: str) -> List[BenchCase]:
    assert split in ("tuning", "heldout")
    is_hold = split == "heldout"
    base_seed = 7000 if is_hold else 1000
    cases: List[BenchCase] = []

    # ── 0. Real unmodified Gemini reference images ──
    for rp in REAL_PHOTOS[split]:
        if rp.is_file():
            im = Image.open(rp).convert("RGB")
            w, h = im.size
            cases.append(BenchCase(
                case_id=f"real_gemini_{rp.stem[-8:]}",
                category="real_native",
                has_mark=True,
                image=im,
                expected_bbox=(w - 96 - 48, h - 96 - 48, 48, 48),
                notes=f"Real 2K Gemini photo {w}x{h}",
            ))

    if ALPHA_DIR.is_dir():
        ref_names = (
            ["219black.png", "23.png", "34black.png", "45.png", "54.png"]
            if is_hold
            else ["11black.png", "11grey.png", "21.png", "43black.png", "black169.png"]
        )
        for rn in ref_names:
            fp = ALPHA_DIR / rn
            if fp.is_file():
                im = Image.open(fp).convert("RGB")
                w, h = im.size
                bg_val = 128 if "grey" in rn else 0
                gt = np.full((h, w, 3), bg_val, dtype=np.uint8)
                a_full = np.zeros((h, w), dtype=np.float32)
                x0, y0 = w - 96 - 48, h - 96 - 48
                a_full[y0 : y0 + 48, x0 : x0 + 48] = ALPHA_48
                cases.append(BenchCase(
                    case_id=f"real_ref_{fp.stem}",
                    category="real_native",
                    has_mark=True,
                    image=im,
                    gt_clean=gt if bg_val in (0, 128) else None,
                    gt_alpha=a_full if bg_val in (0, 128) else None,
                    expected_bbox=(x0, y0, 48, 48),
                ))

    # ── 1. Cropped & Screenshotted Images ──
    crop_specs = (
        [
            ("crop_arb_38_71", 1000, 720, 38, 71, 48, "natural"),
            ("crop_tight_2px", 960, 680, 2, 3, 48, "dark_forest"),
            ("crop_asym_12_115", 1024, 768, 12, 115, 48, "brick_texture"),
            ("screen_phone_bar", 900, 1280, 52, 215, 48, "natural"),
            ("screen_browser_pad", 1200, 860, 155, 195, 48, "dark_forest"),
        ]
        if is_hold
        else [
            ("crop_arb_47_63", 1000, 720, 47, 63, 48, "natural"),
            ("crop_tight_3px", 960, 680, 3, 2, 48, "dark_forest"),
            ("crop_asym_15_85", 1024, 768, 15, 85, 48, "brick_texture"),
            ("screen_phone_bar", 900, 1280, 40, 190, 48, "natural"),
            ("screen_browser_pad", 1200, 860, 138, 175, 48, "dark_forest"),
        ]
    )
    for idx, (cid, w, h, mr, mb, sz, style) in enumerate(crop_specs):
        bg = make_synthetic_scene(w, h, base_seed + 100 + idx, style=style)
        x, y = w - mr - sz, h - mb - sz
        wm, full_a = stamp_watermark(bg, x, y, size=float(sz))
        # For screenshot variants, paint an actual UI navigation bar at the bottom!
        if cid.startswith("screen_"):
            bar_h = mb - 60
            bg[-bar_h:, :] = (24, 26, 30)
            wm[-bar_h:, :] = (24, 26, 30)
        cases.append(BenchCase(
            case_id=cid, category="crop_screenshot", has_mark=True,
            image=Image.fromarray(wm), gt_clean=bg, gt_alpha=full_a,
            expected_bbox=(x, y, sz, sz),
        ))

    # Also test a REAL Gemini photo cropped asymmetrically + screenshotted!
    real_rp = REAL_PHOTOS[split][0]
    if real_rp.is_file():
        rim = Image.open(real_rp).convert("RGB")
        rw, rh = rim.size
        cr_r, cr_b = (58, 42) if is_hold else (44, 62)
        cropped = rim.crop((0, 0, rw - cr_r, rh - cr_b))
        cw, ch = cropped.size
        cases.append(BenchCase(
            case_id="real_gemini_cropped",
            category="crop_screenshot",
            has_mark=True,
            image=cropped,
            expected_bbox=(cw - (96 - cr_r) - 48, ch - (96 - cr_b) - 48, 48, 48),
            notes="Real Gemini photo cropped arbitrarily",
        ))

    # ── 2. Resized & Social-Media Recompressed (Zalo / Messenger / Facebook) ──
    social_specs = (
        [
            ("social_zalo_1600", 1440, 960, 0.725, 0.35, 82, "natural"),
            ("social_messenger_soft", 1280, 960, 0.585, 0.55, 76, "dark_forest"),
            ("social_fb_subpx", 1500, 1000, 0.833, 0.45, 80, "brick_texture"),
            ("social_odd_73pct", 1200, 900, 0.731, 0.60, 78, "natural"),
            ("social_upscale_145", 880, 660, 1.45, 0.40, 84, "dark_forest"),
        ]
        if is_hold
        else [
            ("social_zalo_1920", 1440, 960, 0.706, 0.35, 82, "natural"),
            ("social_messenger_soft", 1280, 960, 0.555, 0.55, 76, "dark_forest"),
            ("social_fb_subpx", 1500, 1000, 0.792, 0.45, 80, "brick_texture"),
            ("social_odd_83pct", 1200, 900, 0.837, 0.60, 78, "natural"),
            ("social_upscale_137", 880, 660, 1.37, 0.40, 84, "dark_forest"),
        ]
    )
    for idx, (cid, src_w, src_h, scale, blur_s, jq, style) in enumerate(social_specs):
        bg0 = make_synthetic_scene(src_w, src_h, base_seed + 200 + idx, style=style)
        x0, y0 = src_w - 96 - 48, src_h - 96 - 48
        wm0, a0 = stamp_watermark(bg0, x0, y0, size=48.0)

        nw = int(round(src_w * scale))
        nh = int(round(src_h * scale))
        # Apply identical resize + soft blur + JPEG 4:2:0 to BOTH clean GT and watermarked image!
        im_bg = Image.fromarray(bg0).resize((nw, nh), resample=Image.Resampling.BICUBIC)
        im_wm = Image.fromarray(wm0).resize((nw, nh), resample=Image.Resampling.BICUBIC)
        im_a = Image.fromarray(np.clip(a0 * 255.0 / _ALPHA_PEAK, 0, 255).astype(np.uint8), mode="L").resize(
            (nw, nh), resample=Image.Resampling.BICUBIC
        )
        if blur_s > 0:
            im_bg = im_bg.filter(ImageFilter.GaussianBlur(radius=blur_s))
            im_wm = im_wm.filter(ImageFilter.GaussianBlur(radius=blur_s))
            im_a = im_a.filter(ImageFilter.GaussianBlur(radius=blur_s))

        bg_final = encode_decode_jpeg(np.asarray(im_bg, dtype=np.uint8), quality=jq, subsampling=2)
        wm_final = encode_decode_jpeg(np.asarray(im_wm, dtype=np.uint8), quality=jq, subsampling=2)
        a_final = (np.asarray(im_a, dtype=np.float32) / 255.0) * _ALPHA_PEAK
        est_sz = int(round(48.0 * scale))
        est_x = int(round(x0 * scale))
        est_y = int(round(y0 * scale))
        cases.append(BenchCase(
            case_id=cid, category="resized_social", has_mark=True,
            image=Image.fromarray(wm_final), gt_clean=bg_final, gt_alpha=a_final,
            expected_bbox=(est_x, est_y, est_sz, est_sz),
            notes=f"scale={scale:.3f} (sz~{48*scale:.1f}), blur={blur_s}, JPEG Q={jq} 4:2:0",
        ))

    # ── 3. Low-Quality JPEG Compression ──
    jpeg_specs = (
        [
            ("jpeg_q55_natural", 1024, 768, 55, "natural"),
            ("jpeg_q62_forest", 1024, 768, 62, "dark_forest"),
            ("jpeg_q68_brick", 1024, 768, 68, "brick_texture"),
        ]
        if is_hold
        else [
            ("jpeg_q55_natural", 1024, 768, 55, "natural"),
            ("jpeg_q60_forest", 1024, 768, 60, "dark_forest"),
            ("jpeg_q68_brick", 1024, 768, 68, "brick_texture"),
        ]
    )
    for idx, (cid, w, h, jq, style) in enumerate(jpeg_specs):
        bg0 = make_synthetic_scene(w, h, base_seed + 300 + idx, style=style)
        x, y = w - 96 - 48, h - 96 - 48
        wm0, full_a = stamp_watermark(bg0, x, y, size=48.0)
        bg_j = encode_decode_jpeg(bg0, quality=jq, subsampling=2)
        wm_j = encode_decode_jpeg(wm0, quality=jq, subsampling=2)
        cases.append(BenchCase(
            case_id=cid, category="low_quality_jpeg", has_mark=True,
            image=Image.fromarray(wm_j), gt_clean=bg_j, gt_alpha=full_a,
            expected_bbox=(x, y, 48, 48),
            notes=f"JPEG Q={jq} 4:2:0",
        ))

    # ── 4. Overexposed / Locally Clipped Bright Backgrounds ──
    bright_specs = [
        ("overexp_sky_244", 1024, 768, "bright_sky", None),
        ("overexp_sunset_ch_clip", 1024, 768, "sunset_overexposed", None),
        ("overexp_partial_sun", 1024, 768, "partial_sun_clip", None),
        ("overexp_boost_clip", 1024, 768, "sunset_overexposed", "exposure_boost_clip"),
    ]
    for idx, (cid, w, h, style, post_lut) in enumerate(bright_specs):
        bg0 = make_synthetic_scene(w, h, base_seed + 400 + idx, style=style)
        x, y = w - 96 - 48, h - 96 - 48
        wm0, full_a = stamp_watermark(bg0, x, y, size=48.0)
        if post_lut:
            bg_f = apply_color_filter(bg0, post_lut)
            wm_f = apply_color_filter(wm0, post_lut)
        else:
            bg_f, wm_f = bg0, wm0
        cases.append(BenchCase(
            case_id=cid, category="overexposed_bright", has_mark=True,
            image=Image.fromarray(wm_f), gt_clean=bg_f, gt_alpha=full_a,
            expected_bbox=(x, y, 48, 48),
        ))

    # ── 5. Color-Graded / Filtered / Contrast-Adjusted Images ──
    filter_specs = [
        ("filter_warm_sepia", "warm_sepia", "natural"),
        ("filter_cool_teal", "cool_teal", "dark_forest"),
        ("filter_matte_faded", "matte_faded", "natural"),
        ("filter_exposure_dark", "exposure_dark", "brick_texture"),
        ("filter_scurve_punch", "scurve_punch", "natural"),
    ]
    for idx, (cid, lut, style) in enumerate(filter_specs):
        w, h = 1024, 768
        bg0 = make_synthetic_scene(w, h, base_seed + 500 + idx, style=style)
        x, y = w - 96 - 48, h - 96 - 48
        wm0, full_a = stamp_watermark(bg0, x, y, size=48.0)
        bg_f = apply_color_filter(bg0, lut)
        wm_f = apply_color_filter(wm0, lut)
        cases.append(BenchCase(
            case_id=cid, category="color_filtered", has_mark=True,
            image=Image.fromarray(wm_f), gt_clean=bg_f, gt_alpha=full_a,
            expected_bbox=(x, y, 48, 48),
            notes=f"LUT={lut}",
        ))

    # ── 6. Large & Non-48x48 Vector-Sharp Watermarks ──
    large_specs = (
        [
            ("size_96_m64", 1600, 1200, 96, 64, 64, "natural"),
            ("size_128_m96", 2048, 1536, 128, 96, 96, "dark_forest"),
            ("size_72_m80", 1400, 1000, 72, 80, 80, "brick_texture"),
            ("size_64_m48", 1280, 960, 64, 48, 48, "natural"),
            ("size_30_m26", 800, 600, 30, 26, 26, "dark_forest"),
        ]
        if is_hold
        else [
            ("size_96_m64", 1600, 1200, 96, 64, 64, "natural"),
            ("size_128_m96", 2048, 1536, 128, 96, 96, "dark_forest"),
            ("size_80_m72", 1400, 1000, 80, 72, 72, "brick_texture"),
            ("size_64_m48", 1280, 960, 64, 48, 48, "natural"),
            ("size_28_m24", 800, 600, 28, 24, 24, "dark_forest"),
        ]
    )
    for idx, (cid, w, h, sz, mr, mb, style) in enumerate(large_specs):
        bg = make_synthetic_scene(w, h, base_seed + 600 + idx, style=style)
        x, y = w - mr - sz, h - mb - sz
        wm, full_a = stamp_watermark(bg, x, y, size=float(sz))
        cases.append(BenchCase(
            case_id=cid, category="large_non48", has_mark=True,
            image=Image.fromarray(wm), gt_clean=bg, gt_alpha=full_a,
            expected_bbox=(x, y, sz, sz),
            notes=f"vector SDF {sz}x{sz} @ m=({mr},{mb})",
        ))

    # ── 7. Clean Negative Controls (20 diverse images + adversarial corner distractors -> MUST be 0 FP!) ──
    neg_styles = ["natural", "dark_forest", "brick_texture", "bright_sky", "sunset_overexposed"]
    for idx, st in enumerate(neg_styles):
        bg = make_synthetic_scene(1024, 768, base_seed + 700 + idx, style=st)
        cases.append(BenchCase(case_id=f"clean_scene_{st}", category="clean_negative", has_mark=False, image=Image.fromarray(bg), gt_clean=bg))

    # Adversarial distractors directly at canonical & arbitrary bottom-right coordinates
    distractors = ["diag_roof", "white_circle", "white_diamond", "plus_cross", "x_cross", "text_stamp", "soft_bokeh"]
    for idx, dk in enumerate(distractors):
        bg = make_synthetic_scene(1024, 768, base_seed + 750 + idx, style="dark_forest" if idx % 2 == 0 else "natural")
        # Canonical position
        d1 = _add_distractor(bg, dk, 1024 - 96 - 24, 768 - 96 - 24)
        cases.append(BenchCase(case_id=f"clean_adv_canon_{dk}", category="clean_negative", has_mark=False, image=Image.fromarray(d1), gt_clean=d1))
        # Arbitrary ROI position
        d2 = _add_distractor(bg, dk, 1024 - 165, 768 - 140)
        cases.append(BenchCase(case_id=f"clean_adv_roi_{dk}", category="clean_negative", has_mark=False, image=Image.fromarray(d2), gt_clean=d2))

    # Real clean crops (top-left of real Gemini photos where NO watermark exists)
    for idx, rp in enumerate(REAL_PHOTOS[split]):
        if rp.is_file():
            rim = Image.open(rp).convert("RGB")
            clean_crop = rim.crop((0, 0, min(1200, rim.width - 300), min(900, rim.height - 300)))
            cases.append(BenchCase(
                case_id=f"clean_real_crop_{idx}",
                category="clean_negative",
                has_mark=False,
                image=clean_crop,
                gt_clean=np.asarray(clean_crop, dtype=np.uint8),
            ))

    if is_hold and (ALPHA_DIR / "11white.png").is_file():
        imw = Image.open(ALPHA_DIR / "11white.png").convert("RGB")
        cases.append(BenchCase(
            case_id="clean_11white", category="clean_negative", has_mark=False,
            image=imw, gt_clean=np.asarray(imw, dtype=np.uint8),
        ))

    return cases


def evaluate_case(case: BenchCase, runner: Callable[[Image.Image], Tuple[Image.Image, object]] = detect_and_remove_corner_mark) -> CaseEvalResult:
    t0 = time.perf_counter()
    out_img, res = runner(case.image)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    in_arr = np.asarray(case.image.convert("RGB"), dtype=np.float32)
    out_arr = np.asarray(out_img.convert("RGB"), dtype=np.float32)
    rd = res.to_dict() if hasattr(res, "to_dict") else res

    detected = bool(rd.get("detected", False))
    removed = bool(rd.get("removed", False))
    bbox_pred = rd.get("bbox")
    bbox_gt = list(case.expected_bbox) if case.expected_bbox else None

    if not case.has_mark:
        max_diff = float(np.max(np.abs(out_arr - in_arr)))
        passed = (not detected) and (not removed) and (max_diff == 0.0)
        reason = "" if passed else f"FALSE POSITIVE! detected={detected} removed={removed} max_diff={max_diff:.2f} bbox={bbox_pred} tag={rd.get('layout_tag')}"
        return CaseEvalResult(
            case_id=case.case_id, category=case.category, has_mark=False, passed=passed,
            detected=detected, removed=removed, elapsed_ms=elapsed_ms,
            bbox_pred=bbox_pred, bbox_gt=None, outside_max_diff=max_diff,
            grad_ncc_before=float(rd.get("grad_ncc_before", 0.0)),
            grad_ncc_after=float(rd.get("grad_ncc_after", 0.0)),
            edge_ratio_after=float(rd.get("edge_ratio_after", 1.0)),
            layout_tag=str(rd.get("layout_tag", "")),
            fail_reason=reason,
        )

    # Positive case evaluation
    fail_reasons: List[str] = []
    if not removed or bbox_pred is None:
        fail_reasons.append(f"missed (ncc_before={rd.get('grad_ncc_before', 0):.3f})")

    # Check bbox center proximity
    if removed and bbox_pred is not None and case.expected_bbox is not None:
        px, py, pw, ph = bbox_pred
        gx, gy, gw, gh = case.expected_bbox
        pcx, pcy = px + pw * 0.5, py + ph * 0.5
        gcx, gcy = gx + gw * 0.5, gy + gh * 0.5
        tol = max(4.0, 0.12 * gw)
        if math.hypot(pcx - gcx, pcy - gcy) > tol or abs(pw - gw) > max(4.0, 0.15 * gw):
            fail_reasons.append(f"wrong_bbox pred={bbox_pred} gt={bbox_gt}")

    # Check non-watermark region untouched (strictly outside pred+4px or gt+6px box)
    outside_max = 0.0
    if case.expected_bbox is not None:
        gx, gy, gw, gh = case.expected_bbox
        h, w = in_arr.shape[:2]
        mask_box = np.zeros((h, w), dtype=bool)
        pad_b = max(6, int(round(0.15 * gw)))
        mask_box[max(0, gy - pad_b) : min(h, gy + gh + pad_b), max(0, gx - pad_b) : min(w, gx + gw + pad_b)] = True
        outside_max = float(np.max(np.abs(out_arr[~mask_box] - in_arr[~mask_box])))
        if outside_max > 0.0:
            fail_reasons.append(f"touched_outside_max={outside_max:.2f}")

    err_before = err_after = p95_after = contour_mae = tip_mae = clipped_dip = None

    if case.gt_clean is not None and case.gt_alpha is not None:
        gt_f = case.gt_clean.astype(np.float32)
        star_mask = case.gt_alpha > 0.02
        dil_mask = dilate_mask_2px(star_mask)
        ring_mask = dil_mask & (~star_mask)

        diff_b = np.abs(in_arr - gt_f)
        diff_a = np.abs(out_arr - gt_f)
        err_before = float(np.mean(diff_b[star_mask]))
        err_after = float(np.mean(diff_a[dil_mask]))
        p95_after = float(np.percentile(diff_a[dil_mask], 95.0))
        contour_mae = float(np.mean(diff_a[ring_mask])) if np.any(ring_mask) else 0.0

        # Sharp star tip zone (outer 22% radial distance from center of gt bbox)
        if case.expected_bbox is not None:
            gx, gy, gw, gh = case.expected_bbox
            cx, cy = gx + gw * 0.5, gy + gh * 0.5
            yy, xx = np.mgrid[0 : in_arr.shape[0], 0 : in_arr.shape[1]]
            r_norm = np.maximum(np.abs(xx - cx), np.abs(yy - cy)) / max(1.0, gw * 0.5)
            tip_mask = dil_mask & (r_norm >= 0.72)
            if np.any(tip_mask):
                tip_mae = float(np.mean(diff_a[tip_mask]))

        # Highlight clipped dip check (must NOT punch grey/cyan holes into clipped >=248 pixels!)
        clipped_mask = star_mask[..., None] & (gt_f >= 248.0)
        if np.any(clipped_mask):
            clipped_dip = float(np.min((out_arr - gt_f)[clipped_mask]))

        # Locked strict pass criteria per category
        if case.category == "overexposed_bright":
            if err_after > 2.8:
                fail_reasons.append(f"err_after={err_after:.2f}>2.8")
            if clipped_dip is not None and clipped_dip < -8.0:
                fail_reasons.append(f"clipped_grey_dip={clipped_dip:.2f}<-8.0")
            if err_before > 3.0 and err_after > err_before * 0.45:
                fail_reasons.append(f"reduction_poor {err_before:.2f}->{err_after:.2f}")
        elif case.category in ("resized_social", "low_quality_jpeg"):
            if err_after > 4.0:
                fail_reasons.append(f"err_after={err_after:.2f}>4.0")
            if contour_mae > 4.5:
                fail_reasons.append(f"contour_mae={contour_mae:.2f}>4.5")
            if err_after > err_before * 0.45:
                fail_reasons.append(f"reduction_poor {err_before:.2f}->{err_after:.2f}")
        elif case.category == "large_non48":
            if err_after > 2.0:
                fail_reasons.append(f"err_after={err_after:.2f}>2.0")
            if tip_mae is not None and tip_mae > 3.0:
                fail_reasons.append(f"tip_mae={tip_mae:.2f}>3.0")
            if err_after > err_before * 0.30:
                fail_reasons.append(f"reduction_poor {err_before:.2f}->{err_after:.2f}")
        else:
            # real_native, crop_screenshot, color_filtered
            if err_after > 2.5:
                fail_reasons.append(f"err_after={err_after:.2f}>2.5")
            if p95_after > 7.5:
                fail_reasons.append(f"p95_after={p95_after:.2f}>7.5")
            if err_after > err_before * 0.35:
                fail_reasons.append(f"reduction_poor {err_before:.2f}->{err_after:.2f}")
    else:
        # Real Gemini photo without clean ground truth: verify strong gradient cancellation
        ncc_after = float(rd.get("grad_ncc_after", 1.0))
        er = float(rd.get("edge_ratio_after", 1.0))
        if abs(ncc_after) > 0.20:
            fail_reasons.append(f"grad_ncc_after={ncc_after:.3f}>0.20")
        if er > 0.72:
            fail_reasons.append(f"edge_ratio={er:.3f}>0.72")

    return CaseEvalResult(
        case_id=case.case_id, category=case.category, has_mark=True,
        passed=(len(fail_reasons) == 0), detected=detected, removed=removed,
        elapsed_ms=elapsed_ms, bbox_pred=bbox_pred, bbox_gt=bbox_gt,
        err_before=err_before, err_after=err_after, p95_after=p95_after,
        contour_ring_mae=contour_mae, tip_mae=tip_mae, clipped_min_dip=clipped_dip,
        outside_max_diff=outside_max,
        grad_ncc_before=float(rd.get("grad_ncc_before", 0.0)),
        grad_ncc_after=float(rd.get("grad_ncc_after", 0.0)),
        edge_ratio_after=float(rd.get("edge_ratio_after", 1.0)),
        layout_tag=str(rd.get("layout_tag", "")),
        fail_reason="; ".join(fail_reasons),
    )


def save_crop_comparison(case: BenchCase, out_img: Image.Image, eval_res: CaseEvalResult, dst: Path) -> None:
    """Save 4x zoomed side-by-side Before | After (| GT if available) corner comparison PNG."""
    bbox = case.expected_bbox or (tuple(eval_res.bbox_pred) if eval_res.bbox_pred else None)
    if bbox is None:
        return
    gx, gy, gw, gh = bbox
    w, h = case.image.size
    pad = max(18, int(round(gw * 0.45)))
    x0, y0 = max(0, gx - pad), max(0, gy - pad)
    x1, y1 = min(w, gx + gw + pad), min(h, gy + gh + pad)

    scale = max(2, min(4, 240 // max(1, (x1 - x0))))
    c_before = case.image.convert("RGB").crop((x0, y0, x1, y1)).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.Resampling.NEAREST)
    c_after = out_img.convert("RGB").crop((x0, y0, x1, y1)).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.Resampling.NEAREST)
    panels = [("BEFORE", c_before), ("AFTER", c_after)]
    if case.gt_clean is not None:
        c_gt = Image.fromarray(case.gt_clean).crop((x0, y0, x1, y1)).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.Resampling.NEAREST)
        panels.append(("GROUND TRUTH", c_gt))

    pw, ph = c_before.size
    header_h = 30
    gap = 6
    canvas = Image.new("RGB", (len(panels) * pw + (len(panels) - 1) * gap, ph + header_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    status = "PASS" if eval_res.passed else "FAIL"
    for i, (label, pim) in enumerate(panels):
        ox = i * (pw + gap)
        canvas.paste(pim, (ox, header_h))
        txt = f"{label}"
        if i == 1 and eval_res.err_after is not None:
            txt += f" (MAE {eval_res.err_before:.1f}->{eval_res.err_after:.2f} {status})"
        elif i == 1:
            txt += f" ({status})"
        draw.text((ox + 6, 8), txt, fill=(240, 244, 248))
    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst)


def run_benchmark(split: str, export_crops_dir: Optional[Path] = None, json_out: Optional[Path] = None) -> Dict:
    cases = build_benchmark_suite(split)
    results: List[CaseEvalResult] = []
    by_cat: Dict[str, Dict[str, int]] = {}

    for c in cases:
        t0 = time.perf_counter()
        out_img, res = detect_and_remove_corner_mark(c.image)
        dt = (time.perf_counter() - t0) * 1000.0
        # Evaluate using already computed output
        ev = evaluate_case(c, runner=lambda _im, _o=out_img, _r=res: (_o, _r))
        ev.elapsed_ms = dt
        results.append(ev)

        slot = by_cat.setdefault(c.category, {"total": 0, "passed": 0})
        slot["total"] += 1
        if ev.passed:
            slot["passed"] += 1

        if export_crops_dir is not None and c.has_mark:
            save_crop_comparison(c, out_img, ev, export_crops_dir / f"{c.category}_{c.case_id}.png")

    pos = [r for r in results if r.has_mark]
    neg = [r for r in results if not r.has_mark]
    fp_count = sum(1 for r in neg if not r.passed)
    pos_pass = sum(1 for r in pos if r.passed)
    mean_ms = float(np.mean([r.elapsed_ms for r in results])) if results else 0.0
    max_ms = float(np.max([r.elapsed_ms for r in results])) if results else 0.0

    summary = {
        "split": split,
        "positive_passed": pos_pass,
        "positive_total": len(pos),
        "false_positives": fp_count,
        "negative_total": len(neg),
        "mean_ms": round(mean_ms, 2),
        "max_ms": round(max_ms, 2),
        "by_category": by_cat,
        "cases": [asdict(r) for r in results],
    }

    print(f"\n=== BENCHMARK SPLIT: {split.upper()} ===")
    print(f"Positive: {pos_pass}/{len(pos)} passed | Negative FP: {fp_count}/{len(neg)} | Time: mean {mean_ms:.1f}ms, max {max_ms:.1f}ms")
    for cat, st in by_cat.items():
        print(f"  {cat:20s}: {st['passed']:2d}/{st['total']:2d}")
    print("\nDetails:")
    for r in results:
        if r.has_mark or not r.passed:
            mae_s = f"MAE {r.err_before:.2f}->{r.err_after:.2f}" if r.err_after is not None else f"ncc {r.grad_ncc_before:.2f}->{r.grad_ncc_after:.2f}"
            extra = ""
            if r.contour_ring_mae is not None and r.category in ("resized_social", "low_quality_jpeg"):
                extra += f" ring={r.contour_ring_mae:.2f}"
            if r.tip_mae is not None and r.category == "large_non48":
                extra += f" tip={r.tip_mae:.2f}"
            if r.clipped_min_dip is not None and r.category == "overexposed_bright":
                extra += f" clipDip={r.clipped_min_dip:.1f}"
            flag = "PASS" if r.passed else "FAIL"
            print(f"  [{flag}] {r.category:18s} | {r.case_id:24s} | {mae_s:18s}{extra:22s} | {r.elapsed_ms:5.1f}ms | {r.fail_reason}")

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["tuning", "heldout", "both"], default="both")
    ap.add_argument("--export-crops", type=str, default="")
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args()

    splits = ["tuning", "heldout"] if args.split == "both" else [args.split]
    for sp in splits:
        cdir = Path(args.export_crops) / sp if args.export_crops else None
        jout = Path(args.json_out).with_stem(Path(args.json_out).stem + f"_{sp}") if (args.json_out and len(splits) > 1) else (Path(args.json_out) if args.json_out else None)
        run_benchmark(sp, export_crops_dir=cdir, json_out=jout)
