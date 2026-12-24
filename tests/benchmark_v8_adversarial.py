"""Locked Held-Out Adversarial Benchmark Suite for Corner Watermark Engine (v8).

Strictly disjoint from training/validation seeds (uses seeds 900000..999999 and held-out files).
Tests:
  1. Layer-1 White / Near-White / Pastel / Similar-Color / White+Text / Inverted Gray-on-White (24 cases)
  2. Variable Opacity (0.06..0.90) + Double-Stamped + Split-Boundary + Soft-Edge 96px (24 cases)
     - Enforces MAE, P95, Chroma shift dC, AND Texture Contrast Ratio (catches fake W=380 smears!)
  3. Adversarial & Real Clean Negatives (32 cases) -> HARD REQUIREMENT: 0 False Positives!
  4. Real Held-Out Gemini PNGs (17 real files including w5at53, 3a772af, 8sji8d, wxgii4, aziq5o, 1k 0.50-alpha)

Thresholds are LOCKED before v8 implementation and must NOT be loosened.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from image_prep.corner_mark_cleaner import (
    ALPHA_PEAK,
    WM_WHITE,
    detect_and_remove_corner_mark,
    render_alpha_sdf,
)

DL_DIR = Path(r"C:\Users\admin\Downloads")


def render_soft_or_sharp_alpha(
    size: float,
    peak_alpha: float = ALPHA_PEAK,
    dx: float = 0.0,
    dy: float = 0.0,
    blur_sigma: float = 0.0,
    bilinear_2x_soft: bool = False,
) -> Tuple[np.ndarray, int]:
    pad = max(6, int(math.ceil(blur_sigma * 3.0)) + 4)
    out_sz = int(math.ceil(size)) + 2 * pad
    if bilinear_2x_soft:
        # Simulates 2x upscaled Gemini 4k_96_m192 (like 8sji8d) with 2.5-3px transition width
        half_sz = max(16.0, size * 0.5)
        a_small = render_alpha_sdf(int(math.ceil(half_sz)) + 8, half_sz, dx * 0.5, dy * 0.5, 0.0, pad=4)
        im_a = Image.fromarray((a_small * 255.0).astype(np.float32), mode="F")
        a_up = np.asarray(im_a.resize((out_sz, out_sz), Image.BILINEAR), dtype=np.float32) / 255.0
        a = np.clip(a_up * (peak_alpha / max(ALPHA_PEAK, 1e-6)), 0.0, 0.96)
        a[a < 0.002] = 0.0
        return a, pad
    a = render_alpha_sdf(out_sz, size, dx=dx, dy=dy, blur_sigma=blur_sigma, pad=pad)
    a = np.clip(a * (peak_alpha / max(ALPHA_PEAK, 1e-6)), 0.0, 0.96)
    return a, pad


def stamp_case(
    bg_u8: np.ndarray,
    x: int,
    y: int,
    size: float = 48.0,
    peak_alpha: float = ALPHA_PEAK,
    wm_color: Tuple[float, float, float] = (WM_WHITE, WM_WHITE, WM_WHITE),
    dx: float = 0.0,
    dy: float = 0.0,
    blur_sigma: float = 0.0,
    bilinear_2x_soft: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = bg_u8.shape[:2]
    a_patch, pad = render_soft_or_sharp_alpha(size, peak_alpha, dx, dy, blur_sigma, bilinear_2x_soft)
    out_sz = a_patch.shape[0]
    px, py = x - pad, y - pad
    full_a = np.zeros((h, w), dtype=np.float32)
    y0, x0 = max(0, py), max(0, px)
    y1, x1 = min(h, py + out_sz), min(w, px + out_sz)
    if y1 > y0 and x1 > x0:
        full_a[y0:y1, x0:x1] = a_patch[y0 - py : y1 - py, x0 - px : x1 - px]
    wcol = np.array(wm_color, dtype=np.float32).reshape(1, 1, 3)
    out = bg_u8.astype(np.float32) * (1.0 - full_a[..., None]) + wcol * full_a[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), full_a


def jpeg_rt(u8: np.ndarray, q: int = 80, subsampling: int = 2) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(u8, mode="RGB").save(buf, format="JPEG", quality=q, subsampling=subsampling)
    buf.seek(0)
    with Image.open(buf) as im:
        im.load()
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def make_heldout_bg(w: int, h: int, kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = xx / max(1, w - 1), yy / max(1, h - 1)
    if kind.startswith("solid_"):
        r, g, b = [int(v) for v in kind.split("_")[1:]]
        arr = np.empty((h, w, 3), dtype=np.float32)
        arr[..., 0], arr[..., 1], arr[..., 2] = r, g, b
        return arr.astype(np.uint8)
    if kind == "white_paper_grain":
        arr = 247.0 + rng.normal(0, 2.0, (h, w, 3))
    elif kind == "bright_grad_235_255":
        base = 235.0 + 20.0 * (0.65 * nx + 0.35 * ny)
        arr = np.stack([base, base + 0.5, base + 1.0], axis=-1)
    elif kind == "dark_scene_yellow_corner":
        arr = np.stack([32 + 24 * nx, 44 + 26 * ny, 56 + 22 * nx], axis=-1) + rng.normal(0, 2.5, (h, w, 3))
        m = np.clip((nx - 0.70) * 8.0, 0, 1) * np.clip((ny - 0.62) * 8.0, 0, 1)
        arr = arr * (1 - m[..., None]) + np.array([254.0, 250.0, 206.0], dtype=np.float32) * m[..., None]
    elif kind == "dark_scene_white_corner":
        arr = np.stack([28 + 20 * nx, 36 + 22 * ny, 48 + 20 * nx], axis=-1) + rng.normal(0, 2.5, (h, w, 3))
        m = np.clip((nx - 0.70) * 8.0, 0, 1) * np.clip((ny - 0.62) * 8.0, 0, 1)
        arr = arr * (1 - m[..., None]) + 255.0 * m[..., None]
    elif kind == "split_pot_shadow":
        # Replicates w5at53: dark shadow (42,43,50) on left vs bright neutral pot (192,191,196) on right
        arr = np.empty((h, w, 3), dtype=np.float32)
        arr[..., 0], arr[..., 1], arr[..., 2] = 42.0, 43.0, 50.0
        split_x = w - 122
        edge = np.clip((xx - split_x) * 0.6, 0.0, 1.0)[..., None]
        pot = np.array([192.0, 191.0, 196.0], dtype=np.float32) + 8.0 * np.sin(5 * ny)[..., None]
        arr = arr * (1 - edge) + pot * edge + rng.normal(0, 2.2, (h, w, 3))
    elif kind == "split_cream_blue_stripe":
        # Replicates aziq5o: cream (226,222,210) with sharp dark blue band crossing the star
        arr = np.empty((h, w, 3), dtype=np.float32)
        arr[..., 0], arr[..., 1], arr[..., 2] = 226.0, 222.0, 210.0
        cx, cy = w - 120, h - 120
        dist = np.abs((xx - cx) + 0.6 * (yy - cy))
        band = (dist < 4.5).astype(np.float32)[..., None]
        arr = arr * (1 - band) + np.array([38.0, 68.0, 118.0], dtype=np.float32) * band
    elif kind == "split_white_sky":
        arr = np.full((h, w, 3), 255.0, dtype=np.float32)
        arr[:, w - 120 :, 0] = 188.0
        arr[:, w - 120 :, 1] = 218.0
        arr[:, w - 120 :, 2] = 246.0
    elif kind == "bright_stripes":
        st = ((xx // 7) % 2) * 16.0
        arr = np.stack([235 + st, 233 + st, 226 + st], axis=-1)
    elif kind == "white_colored_text":
        im = Image.new("RGB", (w, h), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        for ry in range(h - 260, h - 20, 16):
            for rx in range(w - 280, w - 20, 26):
                dr.rectangle([rx, ry, rx + 18, ry + 5], fill=(45, 95, 175))
                dr.rectangle([rx + 4, ry + 5, rx + 10, ry + 11], fill=(45, 95, 175))
        return np.asarray(im, dtype=np.uint8)
    elif kind == "rich_grass_texture":
        # High-frequency foliage/grass similar to 3a772af
        r = 55 + 22 * np.sin(36 * nx + 11 * ny) + 14 * np.cos(70 * nx - 28 * ny) + rng.normal(0, 10.5, (h, w))
        g = 88 + 28 * np.cos(32 * nx - 17 * ny) + 18 * np.sin(65 * nx + 34 * ny) + rng.normal(0, 11.5, (h, w))
        b = 26 + 14 * np.sin(29 * nx + 23 * ny) + rng.normal(0, 7.5, (h, w))
        arr = np.stack([r, g, b], axis=-1)
    elif kind == "rich_photo_texture":
        r = 72 + 48 * np.sin(22 * nx) * np.cos(19 * ny) + rng.normal(0, 8.0, (h, w))
        g = 96 + 42 * np.cos(18 * nx + 0.9) * np.sin(25 * ny) + rng.normal(0, 8.0, (h, w))
        b = 128 + 38 * np.sin(16 * nx - 13 * ny) + rng.normal(0, 8.0, (h, w))
        arr = np.stack([r, g, b], axis=-1)
    else:
        arr = np.stack([85 + 75 * nx, 100 + 55 * ny, 130 + 45 * nx], axis=-1) + rng.normal(0, 3.0, (h, w, 3))
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def bbox_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix0, iy0 = max(x1, x2), max(y1, y2)
    ix1, iy1 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    union = w1 * h1 + w2 * h2 - inter
    return inter / max(1, union)


def texture_contrast_ratio(out_f: np.ndarray, bg_f: np.ndarray, full_a: np.ndarray, exp_bbox: Tuple[int, int, int, int]) -> Optional[float]:
    x, y, bw, bh = exp_bbox
    h, w = bg_f.shape[:2]
    m = max(12, bw // 3)
    x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(w, x + bw + m), min(h, y + bh + m)
    op = 0.2126 * out_f[y0:y1, x0:x1, 0] + 0.7152 * out_f[y0:y1, x0:x1, 1] + 0.0722 * out_f[y0:y1, x0:x1, 2]
    bp = 0.2126 * bg_f[y0:y1, x0:x1, 0] + 0.7152 * bg_f[y0:y1, x0:x1, 1] + 0.0722 * bg_f[y0:y1, x0:x1, 2]
    ap = full_a[y0:y1, x0:x1]
    a_max = float(np.max(ap))
    if a_max < 0.03:
        return None
    core = ap >= 0.75 * a_max
    if np.count_nonzero(core) < 30:
        return None
    # Local 3x3 high-pass RMS inside star: restored vs true GT background
    def hp_rms(p: np.ndarray, mask: np.ndarray) -> float:
        pad = np.pad(p, 1, mode="edge")
        lp = (pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:] + pad[1:-1, :-2] + pad[1:-1, 1:-1] + pad[1:-1, 2:] + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]) / 9.0
        hp = p - lp
        return float(np.sqrt(np.mean(hp[mask] ** 2)))

    rms_gt = hp_rms(bp, core)
    if rms_gt < 3.0:
        return None
    rms_out = hp_rms(op, core)
    return round(rms_out / max(1e-5, rms_gt), 4)


def eval_case(
    name: str,
    group: str,
    bg_u8: np.ndarray,
    wm_u8: np.ndarray,
    full_a: np.ndarray,
    exp_bbox: Tuple[int, int, int, int],
    has_mark: bool = True,
    max_mae_override: Optional[float] = None,
    check_tex: bool = False,
    max_p95_override: Optional[float] = None,
) -> Dict:
    im = Image.fromarray(wm_u8, mode="RGB")
    t0 = time.perf_counter()
    out_im, res = detect_and_remove_corner_mark(im)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    out_f = np.asarray(out_im, dtype=np.float32)
    bg_f = bg_u8.astype(np.float32)
    wm_f = wm_u8.astype(np.float32)

    if not has_mark:
        passed = not res.removed
        return {
            "name": name, "group": group, "has_mark": False, "passed": passed,
            "removed": res.removed, "ncc_b": round(res.grad_ncc_before, 4),
            "tag": res.layout_tag, "ms": ms, "reason": "" if passed else f"FALSE_POSITIVE bbox=({res.x},{res.y},{res.size})",
        }

    mask = full_a > 0.01
    mae_b = float(np.mean(np.abs(wm_f[mask] - bg_f[mask])))
    mae_a = float(np.mean(np.abs(out_f[mask] - bg_f[mask])))
    p95_a = float(np.percentile(np.abs(out_f[mask] - bg_f[mask]), 95))
    rg_e = float(np.mean(np.abs((out_f[mask, 0] - out_f[mask, 1]) - (bg_f[mask, 0] - bg_f[mask, 1]))))
    gb_e = float(np.mean(np.abs((out_f[mask, 1] - out_f[mask, 2]) - (bg_f[mask, 1] - bg_f[mask, 2]))))
    dc = round(0.5 * (rg_e + gb_e), 2)
    iou = round(bbox_iou((res.x, res.y, res.size, res.size), exp_bbox), 3) if res.removed else 0.0
    tex_r = texture_contrast_ratio(out_f, bg_f, full_a, exp_bbox) if check_tex else None

    reasons = []
    if not res.removed:
        reasons.append("MISSED")
    else:
        if iou < 0.65:
            reasons.append(f"LOW_IOU({iou})")
        mae_lim = max_mae_override if max_mae_override is not None else max(2.2, 0.28 * mae_b)
        if mae_a > mae_lim:
            reasons.append(f"HIGH_MAE({mae_a:.2f}>{mae_lim:.2f})")
        if dc > 2.2:
            reasons.append(f"COLOR_SHIFT(dC={dc})")
        if max_p95_override is not None and p95_a > max_p95_override:
            reasons.append(f"HIGH_P95({p95_a:.1f}>{max_p95_override:.1f})")
        if tex_r is not None and not (0.84 <= tex_r <= 1.18):
            reasons.append(f"TEX_CONTRAST({tex_r})")

    return {
        "name": name, "group": group, "has_mark": True, "passed": len(reasons) == 0,
        "removed": res.removed, "iou": iou,
        "mae_b": round(mae_b, 2), "mae_a": round(mae_a, 2), "p95_a": round(p95_a, 2),
        "dC": dc, "tex_r": tex_r,
        "ncc_b": round(res.grad_ncc_before, 4), "ncc_a": round(res.grad_ncc_after, 4),
        "er": round(res.edge_ratio_after, 4), "wm_rgb": [round(v, 1) for v in res.wm_rgb],
        "tag": res.layout_tag, "ms": ms, "reason": "; ".join(reasons),
    }


def _make_trap_flare(bg: np.ndarray, cx: int, cy: int) -> np.ndarray:
    h, w = bg.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = np.abs(xx - cx), np.abs(yy - cy)
    a = np.clip(0.35 * (np.exp(-dx / 3.0) * np.exp(-dy / 20.0) + np.exp(-dy / 3.0) * np.exp(-dx / 20.0) + np.exp(-(dx * dx + dy * dy) / 72.0)), 0, 0.65)
    return np.clip(np.rint(bg.astype(np.float32) * (1 - a[..., None]) + 255.0 * a[..., None]), 0, 255).astype(np.uint8)


def _make_trap_diamond(bg: np.ndarray, cx: int, cy: int) -> np.ndarray:
    im = Image.fromarray(bg.copy(), mode="RGB")
    ImageDraw.Draw(im).polygon([(cx, cy - 24), (cx + 24, cy), (cx, cy + 24), (cx - 24, cy)], fill=(210, 220, 232))
    return np.asarray(im, dtype=np.uint8)


def _make_trap_bokeh(bg: np.ndarray, cx: int, cy: int) -> np.ndarray:
    h, w = bg.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = 0.35 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 18.0 ** 2))
    return np.clip(np.rint(bg.astype(np.float32) * (1 - a[..., None]) + 252.0 * a[..., None]), 0, 255).astype(np.uint8)


def run_benchmark(export_crops_dir: Optional[Path] = None) -> Dict:
    W, H = 1280, 720
    cx_can, cy_can = W - 96 - 48, H - 96 - 48
    cx_arb, cy_arb = W - 147 - 54, H - 79 - 54
    rows: List[Dict] = []

    # ── 1. Layer-1 White / Near-White / Pastel / Similar-Color / Inverted (24 cases) ──
    l1_specs = [
        ("l1_white255_canon", "solid_255_255_255", cx_can, cy_can, 48.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900001),
        ("l1_white255_crop_s54", "solid_255_255_255", cx_arb, cy_arb, 54.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900002),
        ("l1_white255_s96_canon", "solid_255_255_255", W - 192 - 96, H - 192 - 96, 96.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900003),
        ("l1_nearwhite250_canon", "solid_250_250_250", cx_can, cy_can, 48.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900004),
        ("l1_nearwhite248_canon", "solid_248_248_248", cx_can, cy_can, 48.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900005),
        ("l1_nearwhite248_crop_s54", "solid_248_248_248", cx_arb, cy_arb, 54.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900006),
        ("l1_nearwhite244_jpeg85", "solid_244_244_244", cx_can, cy_can, 48.0, ALPHA_PEAK, (WM_WHITE,) * 3, 85, 900007),
        ("l1_white_paper_grain", "white_paper_grain", cx_can, cy_can, 48.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900008),
        ("l1_white_paper_grain_a50", "white_paper_grain", cx_can, cy_can, 48.0, 0.50, (255.0,) * 3, None, 900009),
        ("l1_pastel_cream_canon", "solid_252_248_234", cx_can, cy_can, 48.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900010),
        ("l1_pastel_yellow_crop", "solid_255_253_215", cx_arb, cy_arb, 54.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900011),
        ("l1_pastel_pink_crop", "solid_255_236_242", cx_arb, cy_arb, 54.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900012),
        ("l1_pastel_cyan_crop", "solid_228_252_255", cx_arb, cy_arb, 54.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900013),
        ("l1_pastel_mint_canon", "solid_236_252_242", cx_can, cy_can, 48.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900014),
        ("l1_pastel_lavender_crop", "solid_244_236_254", cx_arb, cy_arb, 54.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900015),
        ("l1_dark_yellow_corner_crop", "dark_scene_yellow_corner", cx_arb, cy_arb, 54.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900016),
        ("l1_dark_white_corner_crop", "dark_scene_white_corner", cx_arb, cy_arb, 54.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900017),
        ("l1_split_white_sky_canon", "split_white_sky", cx_can, cy_can, 48.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900018),
        ("l1_bright_stripes_canon", "bright_stripes", cx_can, cy_can, 48.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900019),
        ("l1_white_colored_text_crop", "white_colored_text", cx_arb, cy_arb, 54.0, ALPHA_PEAK, (WM_WHITE,) * 3, None, 900020),
        ("l1_white_colored_text_a50", "white_colored_text", cx_can, cy_can, 48.0, 0.50, (255.0,) * 3, None, 900021),
        ("l1_gray_wm210_white255_can", "solid_255_255_255", cx_can, cy_can, 48.0, 0.305, (210.0,) * 3, None, 900022),
        ("l1_gray_wm180_white255_crop", "solid_255_255_255", cx_arb, cy_arb, 54.0, 0.305, (180.0,) * 3, None, 900023),
        ("l1_dark_wm80_white255_can", "solid_255_255_255", cx_can, cy_can, 48.0, 0.25, (80.0,) * 3, None, 900024),
    ]
    for name, bg_k, x, y, sz, pa, wcol, jq, seed in l1_specs:
        bg = make_heldout_bg(W, H, bg_k, seed)
        wm, fa = stamp_case(bg, x, y, size=sz, peak_alpha=pa, wm_color=wcol)
        if jq is not None:
            wm = jpeg_rt(wm, jq)
        rows.append(eval_case(name, "layer1_white_similar", bg, wm, fa, (x, y, int(sz), int(sz))))

    # ── 2. Variable Opacity (0.06..0.90) + Split Boundary + Soft-Edge 96px (24 cases) ──
    bg_grass = make_heldout_bg(W, H, "rich_grass_texture", 901001)
    bg_tex = make_heldout_bg(W, H, "rich_photo_texture", 901002)
    bg_col = make_heldout_bg(W, H, "solid_82_118_164", 901003)
    bg_hi = make_heldout_bg(W, H, "solid_216_220_228", 901004)
    for idx, pa in enumerate((0.06, 0.10, 0.15, 0.22, 0.305, 0.45, 0.50, 0.65, 0.78, 0.88)):
        wm, fa = stamp_case(bg_tex, cx_can, cy_can, size=48.0, peak_alpha=pa, wm_color=(254.0,) * 3)
        max_mae = 5.0 if pa >= 0.82 else (3.5 if pa >= 0.72 else 2.2)
        rows.append(eval_case(f"op_a{pa:.3f}_canon48_tex", "var_opacity", bg_tex, wm, fa, (cx_can, cy_can, 48, 48), max_mae_override=max_mae, check_tex=(pa <= 0.78)))

    for pa in (0.08, 0.15, 0.305, 0.50, 0.72, 0.86):
        wm, fa = stamp_case(bg_col, cx_arb, cy_arb, size=64.0, peak_alpha=pa, wm_color=(254.0,) * 3)
        max_mae = 4.5 if pa >= 0.82 else 2.2
        rows.append(eval_case(f"op_a{pa:.3f}_crop64_col", "var_opacity", bg_col, wm, fa, (cx_arb, cy_arb, 64, 64), max_mae_override=max_mae))

    # Grass texture at k=0.50 96x96 (replicates 3a772af!)
    wm_g50, fa_g50 = stamp_case(bg_grass, W - 64 - 96, H - 64 - 96, size=96.0, peak_alpha=0.50, wm_color=(255.0,) * 3)
    rows.append(eval_case("op_grass_lg96_a0.50", "var_opacity", bg_grass, wm_g50, fa_g50, (W - 64 - 96, H - 64 - 96, 96, 96), max_mae_override=2.5, check_tex=True))

    # Double-stamped 48x48 on texture
    wm_d1, fa_d1 = stamp_case(bg_tex, cx_can, cy_can, size=48.0, peak_alpha=ALPHA_PEAK)
    wm_d2, _ = stamp_case(wm_d1, cx_can, cy_can, size=48.0, peak_alpha=ALPHA_PEAK)
    rows.append(eval_case("op_double_stamp_tex", "var_opacity", bg_tex, wm_d2, fa_d1, (cx_can, cy_can, 48, 48), max_mae_override=2.5, check_tex=True))

    # Bright background at a=0.10 and a=0.50
    for pa in (0.10, 0.50):
        wm, fa = stamp_case(bg_hi, cx_can, cy_can, size=48.0, peak_alpha=pa, wm_color=(254.0,) * 3)
        rows.append(eval_case(f"op_bright218_a{pa:.2f}", "var_opacity", bg_hi, wm, fa, (cx_can, cy_can, 48, 48), max_mae_override=2.0))

    # Split pot + dark shadow (replicates w5at53 brown-stain failure!)
    bg_pot = make_heldout_bg(W, H, "split_pot_shadow", 902001)
    wm_pot, fa_pot = stamp_case(bg_pot, W - 192 - 96, H - 192 - 96, size=96.0, peak_alpha=ALPHA_PEAK, wm_color=(WM_WHITE,) * 3)
    rows.append(eval_case("split_pot_shadow_96", "split_and_soft", bg_pot, wm_pot, fa_pot, (W - 192 - 96, H - 192 - 96, 96, 96), max_mae_override=2.2, max_p95_override=5.5))

    # Split cream + blue stripe (replicates aziq5o warm-ghost failure!)
    bg_str = make_heldout_bg(W, H, "split_cream_blue_stripe", 902002)
    wm_str, fa_str = stamp_case(bg_str, cx_can, cy_can, size=48.0, peak_alpha=ALPHA_PEAK, wm_color=(WM_WHITE,) * 3)
    rows.append(eval_case("split_cream_blue_48", "split_and_soft", bg_str, wm_str, fa_str, (cx_can, cy_can, 48, 48), max_mae_override=2.2, max_p95_override=5.0))

    # 2x bilinear-upscaled 96x96 soft edge on black/teal split (replicates 8sji8d dotted-ring failure!)
    bg_8s = np.zeros((H, W, 3), dtype=np.uint8)
    bg_8s[H - 192 - 36 :, :] = (62, 180, 179)
    wm_8s, fa_8s = stamp_case(bg_8s, W - 192 - 96, H - 192 - 96, size=96.0, peak_alpha=0.302, wm_color=(255.0,) * 3, bilinear_2x_soft=True)
    rows.append(eval_case("soft_2x_96_black_teal", "split_and_soft", bg_8s, wm_8s, fa_8s, (W - 192 - 96, H - 192 - 96, 96, 96), max_mae_override=2.0, max_p95_override=5.5))

    # JPEG Q75 at a=0.50 resized s54
    wm_j50, fa_j50 = stamp_case(bg_tex, cx_arb, cy_arb, size=54.0, peak_alpha=0.50, wm_color=(255.0,) * 3)
    wm_j50 = jpeg_rt(wm_j50, 75)
    rows.append(eval_case("soft_jpeg75_s54_a0.50", "split_and_soft", bg_tex, wm_j50, fa_j50, (cx_arb, cy_arb, 54, 54), max_mae_override=4.2))

    # ── 3. Adversarial Synthetic + Real Clean Negatives (MUST HAVE 0 FALSE POSITIVES!) ──
    synth_negs = [
        ("neg_solid_white", make_heldout_bg(W, H, "solid_255_255_255", 903001)),
        ("neg_white_paper_grain", make_heldout_bg(W, H, "white_paper_grain", 903002)),
        ("neg_bright_stripes", make_heldout_bg(W, H, "bright_stripes", 903003)),
        ("neg_white_colored_text", make_heldout_bg(W, H, "white_colored_text", 903004)),
        ("neg_opaque_star_99", stamp_case(bg_col, cx_arb, cy_arb, size=64.0, peak_alpha=0.96, wm_color=(255.0,) * 3)[0]),
        ("neg_colored_yellow_star", stamp_case(bg_col, cx_arb, cy_arb, size=64.0, peak_alpha=0.95, wm_color=(250.0, 215.0, 20.0))[0]),
        ("neg_lens_flare_4ray", _make_trap_flare(bg_tex, cx_can + 24, cy_can + 24)),
        ("neg_diamond_canon", _make_trap_diamond(bg_col, cx_can + 24, cy_can + 24)),
        ("neg_bokeh_canon", _make_trap_bokeh(bg_tex, cx_can + 24, cy_can + 24)),
        ("neg_split_pot_clean", bg_pot),
    ]
    for nm, arr in synth_negs:
        rows.append(eval_case(nm, "negatives_synth", arr, arr, np.zeros((H, W), dtype=np.float32), (0, 0, 0, 0), has_mark=False))

    real_neg_names = [
        "707678706_3410076915828863_326657524660184539_n.jpg",
        "6134028655739474952.jpg",
        "932415838_40722483210732182_7400519665559549828_n.jpg",
        "21324.png",
        "Screenshot 2026-12-23 160712.png",
        "Screenshot 2026-12-17 230553.png",
        "Screenshot 2026-12-17 210808.png",
        "SHDAI__AI_75_E_235_HV966__PLOT1__V.jpg",
        "SHDAI__AI_75_E_235_HV966__PLOT3__V.jpg",
        "SHDAI__AI_75_E_154_HO593__0001__V.jpg",
        "z3653961886901_a6be96e85639d2ad48626d6fab8cf7aa.jpg",
        "z3389464152410_a6b08ec5393164bfdc2e815214890a13.jpg",
        "dad.png",
        "e199591e-99d7-48f4-8aa3-268859279309.png",
        "Máy tính khoa học họa tiết Việt Nam.png",
        "Logo chữ RADIXIS trắng tối giản.png",
        "Logo RADIXIS futurista biało na przezroczystości.png",
        "RADIXIS_wordmark_white_transparent.png",
        "Biểu trưng Radixis hình học tối giản.png",
        "Gemini_Generated_Image_k1yrn7k1yrn7k1yr_no_watermark.png",
        "Gemini_Generated_Image_3a772af567586bdc (1).png",
        "Gemini_Generated_Image_4btzki4btzki4btz (1).png",
        "Gemini_Generated_Image_6594c47bd27b92da (1).png",
        "Gemini_Generated_Image_gep0ugep0ugep0ug (1).png",
        "Gemini_Generated_Image_vikrpuvikrpuvikr.png",
    ]
    for nm in real_neg_names:
        fp = DL_DIR / nm
        if not fp.is_file():
            continue
        with Image.open(fp) as im:
            im.load()
            t0 = time.perf_counter()
            _, res = detect_and_remove_corner_mark(im)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            rows.append({
                "name": f"rneg_{nm[:32]}", "group": "negatives_real", "has_mark": False,
                "passed": not res.removed, "removed": res.removed,
                "ncc_b": round(res.grad_ncc_before, 4), "tag": res.layout_tag, "ms": ms,
                "reason": "" if not res.removed else f"FALSE_POSITIVE bbox=({res.x},{res.y},{res.size})",
            })

    # ── 4. Held-Out Real Gemini Photos (17 challenging real images) ──
    real_pos_names = [
        "Gemini_Generated_Image_3a772af567586bdc.png",
        "Gemini_Generated_Image_6594c47bd27b92da.png",
        "Gemini_Generated_Image_w5at53w5at53w5at.png",
        "Gemini_Generated_Image_8sji8d8sji8d8sji.png",
        "Gemini_Generated_Image_wxgii4wxgii4wxgi.png",
        "Gemini_Generated_Image_aziq5oaziq5oaziq.png",
        "Gemini_Generated_Image_h5crydh5crydh5cr.png",
        "Gemini_Generated_Image_k1yrn7k1yrn7k1yr.png",
        "Gemini_Generated_Image_uoyi3luoyi3luoyi.png",
        "Gemini_Generated_Image_4g1bnz4g1bnz4g1b.png",
        "Gemini_Generated_Image_frjbgzfrjbgzfrjb.png",
        "Gemini_Generated_Image_b4xkxob4xkxob4xk.png",
        "Gemini_Generated_Image_uym683uym683uym6.png",
        "Gemini_Generated_Image_19v5l519v5l519v5.png",
        "Gemini_Generated_Image_lqs9ulqs9ulqs9ul.png",
        "Gemini_Generated_Image_jhs76pjhs76pjhs7.png",
        "Gemini_Generated_Image_ist2s8ist2s8ist2.png",
    ]
    real_pos_rows = []
    if export_crops_dir is not None:
        export_crops_dir.mkdir(parents=True, exist_ok=True)
    for nm in real_pos_names:
        fp = DL_DIR / nm
        if not fp.is_file():
            continue
        with Image.open(fp) as im:
            im.load()
            t0 = time.perf_counter()
            out_im, res = detect_and_remove_corner_mark(im)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            w_phys_ok = all(-1.0 <= v <= 262.0 for v in res.wm_rgb)
            # Strict physical quality check on real photos: removed + physically valid W_rgb in [0..262] + no extreme ncc overshoot
            passed = bool(res.removed and w_phys_ok and abs(res.grad_ncc_after) <= 0.28)
            reasons = []
            if not res.removed:
                reasons.append("MISSED")
            if not w_phys_ok:
                reasons.append(f"NON_PHYS_W({[round(v,1) for v in res.wm_rgb]})")
            if abs(res.grad_ncc_after) > 0.28:
                reasons.append(f"OVERSHOOT_NCC({res.grad_ncc_after:+.3f})")
            real_pos_rows.append({
                "name": nm[23:], "group": "real_gemini_heldout", "has_mark": True,
                "passed": passed, "removed": res.removed,
                "bbox": [res.x, res.y, res.size], "wm_rgb": [round(v, 1) for v in res.wm_rgb],
                "ncc_b": round(res.grad_ncc_before, 4), "ncc_a": round(res.grad_ncc_after, 4),
                "er": round(res.edge_ratio_after, 4), "tag": res.layout_tag, "ms": ms,
                "reason": "; ".join(reasons),
            })
            if export_crops_dir is not None:
                w, h = im.size
                x, y, sz = (res.x, res.y, res.size) if res.removed else (max(0, w - 144), max(0, h - 144), 48)
                m = max(32, sz // 2)
                box = (max(0, x - m), max(0, y - m), min(w, x + sz + m), min(h, y + sz + m))
                b = im.convert("RGB").crop(box)
                a = out_im.convert("RGB").crop(box)
                cw, ch = b.size
                sc = max(1, min(3, 280 // max(1, max(cw, ch))))
                strip = Image.new("RGB", (cw * sc * 2 + 6, ch * sc), (30, 30, 30))
                strip.paste(b.resize((cw * sc, ch * sc), Image.NEAREST), (0, 0))
                strip.paste(a.resize((cw * sc, ch * sc), Image.NEAREST), (cw * sc + 6, 0))
                strip.save(export_crops_dir / f"{nm[23:-4]}.png")

    all_rows = rows + real_pos_rows
    summary = {}
    for r in all_rows:
        g = r["group"]
        summary.setdefault(g, {"passed": 0, "total": 0})
        summary[g]["total"] += 1
        if r["passed"]:
            summary[g]["passed"] += 1
    return {"summary": summary, "rows": all_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--crops-dir", type=str, default="")
    args = ap.parse_args()
    res = run_benchmark(Path(args.crops_dir) if args.crops_dir else None)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== V8 ADVERSARIAL HELD-OUT SUMMARY ===")
    tot_p = tot_n = 0
    for g, st in res["summary"].items():
        tot_p += st["passed"]
        tot_n += st["total"]
        print(f"  {g:24s}: {st['passed']:2d} / {st['total']:2d}")
    print(f"  {'TOTAL':24s}: {tot_p:2d} / {tot_n:2d}")
    print("\n--- FAILED CASES ---")
    for r in res["rows"]:
        if not r["passed"]:
            print(f"  FAIL [{r['group']:20s}] {r['name']:32s} | {r['reason']} | rem={r['removed']} ncc={r.get('ncc_b')}->{r.get('ncc_a')} wm={r.get('wm_rgb')} tag={r.get('tag')}")


if __name__ == "__main__":
    main()
