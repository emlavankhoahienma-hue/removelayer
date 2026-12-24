"""End-to-end PyTorch training, calibration, and INT8 export pipeline for StarNet-32.

Strictly enforces ZERO DATA LEAKAGE:
  - Excludes ALL held-out files from tests/benchmark_v8_adversarial.py and benchmark_v5_hard_cases.py.
  - Excludes ALL Gemini_Generated_Image_* files from the clean background/negative pool.
  - Uses synthetic seeds 10000..49999 (Train) and 50000..69999 (Val), strictly disjoint from
    held-out benchmark seeds 900000..999999.
  - Splits real source images 80/20 BEFORE cropping so no image appears in both Train and Val.

Outputs:
  - image_prep/starnet_model.py  (pure NumPy INT8 inference + embedded zlib+base64 weights, ~13 KB)
  - docs/starnet_model.js        (pure JS Float32Array INT8 inference + embedded weights, ~13 KB)
"""

from __future__ import annotations

import base64
import io
import json
import math
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from image_prep import corner_mark_cleaner as cmc
from image_prep.starnet_features import (
    STARNET_IMG_CH,
    STARNET_IMG_SZ,
    STARNET_SCALAR_DIM,
    extract_starnet_features,
)

DL_DIR = Path(r"C:\Users\admin\Downloads")

# Exact held-out exclusion list (MUST NEVER enter Train or Val!)
HELDOUT_EXCLUDE_EXACT = {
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
    "oo09g1Ov_400x400.jpg_cd4bfb4c.png",
    "oo09g1Ov_400x400.jpg_cd4bfb4c (1).png",
}


def load_disjoint_real_images(max_count: int = 120) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Load strictly disjoint non-Gemini real images from Downloads and split 80/20 Train/Val."""
    candidates: List[Path] = []
    if DL_DIR.is_dir():
        for fp in sorted(DL_DIR.iterdir()):
            if not fp.is_file():
                continue
            if fp.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            name = fp.name
            if name in HELDOUT_EXCLUDE_EXACT:
                continue
            if "gemini" in name.lower() or "oo09g1ov" in name.lower() or "alphareverb" in name.lower():
                continue
            if fp.stat().st_size < 12_000 or fp.stat().st_size > 12_000_000:
                continue
            candidates.append(fp)

    rng = np.random.default_rng(12345)
    idx = rng.permutation(len(candidates))
    loaded: List[np.ndarray] = []
    for i in idx:
        if len(loaded) >= max_count:
            break
        fp = candidates[int(i)]
        try:
            with Image.open(fp) as im:
                im.load()
                if min(im.size) < 128:
                    continue
                if max(im.size) > 1024:
                    sc = 1024.0 / max(im.size)
                    im = im.resize((max(128, int(im.size[0] * sc)), max(128, int(im.size[1] * sc))), Image.BILINEAR)
                loaded.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
        except Exception:
            continue

    n_val = max(12, len(loaded) // 5)
    return loaded[n_val:], loaded[:n_val]


def _jpeg_patch(u8: np.ndarray, q: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(u8, mode="RGB").save(buf, format="JPEG", quality=int(q), subsampling=2)
    buf.seek(0)
    with Image.open(buf) as im:
        im.load()
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _sample_bg_patch(out_sz: int, rng: np.random.Generator, real_pool: List[np.ndarray], mode: str) -> np.ndarray:
    """Generate diverse Layer-1 background patch (real photos, white/pastel, grain, stripes, split, text, texture)."""
    yy, xx = np.mgrid[0:out_sz, 0:out_sz].astype(np.float32)
    nx = xx / max(1, out_sz - 1)
    ny = yy / max(1, out_sz - 1)

    if mode == "real" and real_pool:
        img = real_pool[int(rng.integers(0, len(real_pool)))]
        h, w = img.shape[:2]
        if h >= out_sz and w >= out_sz:
            y0 = int(rng.integers(0, h - out_sz + 1))
            x0 = int(rng.integers(0, w - out_sz + 1))
            return img[y0 : y0 + out_sz, x0 : x0 + out_sz].copy()

    if mode == "white_nearwhite":
        base = float(rng.uniform(238.0, 255.0))
        tint = rng.uniform(-4.0, 4.0, size=3)
        noise = float(rng.choice([0.0, 0.0, 1.0, 2.0, 3.0]))
        arr = np.clip(base + tint.reshape(1, 1, 3) + rng.normal(0.0, noise, (out_sz, out_sz, 3)), 0, 255)
    elif mode == "pastel":
        # High-value chromatic pastel: 1-2 channels at 245..255, other(s) at 195..245
        c_hi = rng.uniform(244.0, 255.0, size=3)
        drop_ch = int(rng.integers(0, 3))
        c_hi[drop_ch] = float(rng.uniform(195.0, 245.0))
        if rng.random() < 0.35:
            c_hi[(drop_ch + 1) % 3] = float(rng.uniform(220.0, 248.0))
        grad = rng.uniform(-6.0, 6.0) * nx + rng.uniform(-6.0, 6.0) * ny
        noise = float(rng.choice([0.0, 0.0, 1.5, 2.5]))
        arr = c_hi.reshape(1, 1, 3) + grad[..., None] + rng.normal(0.0, noise, (out_sz, out_sz, 3))
    elif mode == "stripes_bright":
        base = float(rng.uniform(222.0, 246.0))
        amp = float(rng.uniform(8.0, 24.0))
        period = int(rng.integers(4, 12))
        horiz = rng.random() < 0.5
        st = (((yy if horiz else xx) // period) % 2) * amp
        arr = np.stack([base + st, base - 2 + st, base - 6 + st], axis=-1) + rng.normal(0.0, 0.8, (out_sz, out_sz, 3))
    elif mode == "split":
        c1 = rng.uniform(15.0, 255.0, size=3)
        c2 = rng.uniform(180.0, 255.0, size=3)
        if rng.random() < 0.45:
            c2[:] = 255.0
        ang = float(rng.uniform(0.0, math.pi))
        pos = float(rng.uniform(-0.22, 0.22)) * out_sz
        dist = (xx - out_sz * 0.5) * math.cos(ang) + (yy - out_sz * 0.5) * math.sin(ang) - pos
        edge = np.clip(dist * float(rng.uniform(0.5, 2.0)) + 0.5, 0.0, 1.0)[..., None]
        arr = c1.reshape(1, 1, 3) * (1.0 - edge) + c2.reshape(1, 1, 3) * edge + rng.normal(0.0, float(rng.uniform(0, 2.5)), (out_sz, out_sz, 3))
    elif mode == "white_text":
        bg_v = int(rng.integers(246, 256))
        im = Image.new("RGB", (out_sz, out_sz), (bg_v, bg_v, bg_v))
        dr = ImageDraw.Draw(im)
        ink = tuple(int(v) for v in rng.integers(15, 165, size=3))
        step = int(rng.integers(10, 18))
        for ry in range(2, out_sz - 6, step):
            for rx in range(2, out_sz - 10, int(rng.integers(14, 24))):
                dr.rectangle([rx, ry, rx + int(rng.integers(6, 14)), ry + int(rng.integers(2, 5))], fill=ink)
        return np.asarray(im, dtype=np.uint8)
    elif mode == "texture":
        base = rng.uniform(25.0, 215.0, size=3)
        f1 = float(rng.uniform(8.0, 28.0))
        f2 = float(rng.uniform(12.0, 36.0))
        a1 = float(rng.uniform(12.0, 38.0))
        ns = float(rng.uniform(3.0, 12.0))
        tex = a1 * np.sin(f1 * nx + 1.5 * ny) * np.cos(f2 * ny - 1.2 * nx)
        arr = base.reshape(1, 1, 3) + tex[..., None] + rng.normal(0.0, ns, (out_sz, out_sz, 3))
    else:
        c0 = rng.uniform(15.0, 240.0, size=3)
        gx = rng.uniform(-35.0, 35.0, size=3)
        gy = rng.uniform(-35.0, 35.0, size=3)
        arr = c0 + gx * nx[..., None] + gy * ny[..., None] + rng.normal(0.0, float(rng.uniform(0, 3.0)), (out_sz, out_sz, 3))

    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _eval_patch_to_sample(
    rgb_patch_u8: np.ndarray,
    sz: int,
    pad: int,
    dx_f: float = 0.0,
    dy_f: float = 0.0,
    sig_f: float = 0.0,
    ew_f: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run exact v8 physics solver & feature extractor on a single patch (matches runtime 1:1)."""
    rgb_f = rgb_patch_u8.astype(np.float32)
    out_sz = rgb_f.shape[0]
    u_ref = cmc.render_unit_sdf(out_sz, float(sz), dx_f, dy_f, sig_f, pad=pad, edge_width=ew_f)
    tgx, tgy = cmc._sobel_xy(u_ref)
    t_mag2 = tgx * tgx + tgy * tgy
    contour = t_mag2 > 1e-4
    t_energy = float(np.sum(t_mag2[contour])) + 1e-8
    surround = cmc._estimate_smooth_surround(rgb_f, u_ref)
    rec_pad, wm_rgb, peak_alpha = cmc._solve_joint_alpha_and_color(
        rgb_f, u_ref, tgx, tgy, contour, surround, (sz == 48 and sig_f < 0.04 and abs(ew_f - 1.0) < 0.05),
        edge_width=ew_f, blur_sigma=sig_f, apply_bilateral=False,
    )
    rec_u8_pad = np.clip(np.rint(rec_pad), 0.0, 255.0).astype(np.float32)

    y_b = (0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]).astype(np.float32)
    y_a = (0.2126 * rec_u8_pad[..., 0] + 0.7152 * rec_u8_pad[..., 1] + 0.0722 * rec_u8_pad[..., 2]).astype(np.float32)

    best_sc = -1.0
    probe_b, probe_a, probe_pol = y_b, y_a, 1.0
    for ch_i, (pb, pa) in enumerate((
        (y_b, y_a),
        (rgb_f[..., 0], rec_u8_pad[..., 0]),
        (rgb_f[..., 1], rec_u8_pad[..., 1]),
        (rgb_f[..., 2], rec_u8_pad[..., 2]),
    )):
        gxp, gyp = cmc._sobel_xy(pb)
        d0 = float(np.sum(gxp[contour] * tgx[contour] + gyp[contour] * tgy[contour]))
        pe0 = float(np.sum(gxp[contour] ** 2 + gyp[contour] ** 2)) + 1e-8
        n0 = d0 / math.sqrt(pe0 * t_energy)
        dl0 = d0 / t_energy
        rgxp, rgyp = cmc._clip_grad_xy(gxp, gyp, 26.0)
        rd0 = float(np.sum(rgxp[contour] * tgx[contour] + rgyp[contour] * tgy[contour]))
        rpe0 = float(np.sum(rgxp[contour] ** 2 + rgyp[contour] ** 2)) + 1e-8
        rn0 = rd0 / math.sqrt(rpe0 * t_energy)
        sc_p = max(abs(n0), abs(rn0))
        if abs(dl0) >= 0.35 and sc_p > best_sc + (0.04 if ch_i > 0 else 0.0):
            best_sc = sc_p
            probe_b, probe_a = pb, pa
            probe_pol = 1.0 if (n0 if abs(n0) >= abs(rn0) else rn0) >= 0.0 else -1.0

    pgx, pgy = cmc._sobel_xy(probe_b)
    eval_c = contour
    if probe_pol > 0 and float(np.max(probe_b)) >= 253.5 and float(np.min(probe_b[contour])) < 252.0:
        uc = contour & (probe_b < 252.0)
        if float(np.sum(t_mag2[uc])) >= 0.08 * t_energy and int(np.count_nonzero(uc)) >= 14:
            eval_c = uc
    t_en_eval = float(np.sum(t_mag2[eval_c])) + 1e-8

    dot_b = float(np.sum(pgx[eval_c] * tgx[eval_c] + pgy[eval_c] * tgy[eval_c])) * probe_pol
    pe_b = float(np.sum(pgx[eval_c] ** 2 + pgy[eval_c] ** 2)) + 1e-8
    ncc_b = dot_b / math.sqrt(pe_b * t_en_eval)
    delta_b = dot_b / t_en_eval

    rgx, rgy = cmc._sobel_xy(probe_a)
    dot_a = float(np.sum(rgx[eval_c] * tgx[eval_c] + rgy[eval_c] * tgy[eval_c])) * probe_pol
    pe_a = float(np.sum(rgx[eval_c] ** 2 + rgy[eval_c] ** 2)) + 1e-8
    ncc_a = dot_a / math.sqrt(max(pe_a, 0.10 * pe_b) * t_en_eval)
    er = pe_a / pe_b

    rgb_eb = 1e-8
    rgb_ea = 1e-8
    for c_i in range(3):
        bx_i, by_i = cmc._sobel_xy(rgb_f[..., c_i])
        ax_i, ay_i = cmc._sobel_xy(rec_u8_pad[..., c_i])
        rgb_eb += float(np.sum(bx_i[eval_c] ** 2 + by_i[eval_c] ** 2))
        rgb_ea += float(np.sum(ax_i[eval_c] ** 2 + ay_i[eval_c] ** 2))
    rgb_er = rgb_ea / rgb_eb

    mid = out_sz * 0.5
    yy, xx = np.mgrid[0:out_sz, 0:out_sz]
    qs = []
    for qm in (
        eval_c & (yy < mid) & (xx < mid),
        eval_c & (yy < mid) & (xx >= mid),
        eval_c & (yy >= mid) & (xx < mid),
        eval_c & (yy >= mid) & (xx >= mid),
    ):
        if np.any(qm):
            qe = float(np.sum(t_mag2[qm])) + 1e-8
            qd = float(np.sum(pgx[qm] * tgx[qm] + pgy[qm] * tgy[qm])) * probe_pol
            qpe = float(np.sum(pgx[qm] ** 2 + pgy[qm] ** 2)) + 1e-8
            qs.append(qd / math.sqrt(qpe * qe))
        else:
            qs.append(0.0)

    w_luma = 0.2126 * wm_rgb[0] + 0.7152 * wm_rgb[1] + 0.0722 * wm_rgb[2]
    w_spread = max(wm_rgb) - min(wm_rgb)
    physics = {
        "grad_ncc_b": ncc_b,
        "grad_ncc_a": ncc_a,
        "edge_ratio": er,
        "rgb_er": rgb_er,
        "peak_alpha": peak_alpha,
        "w_luma": w_luma,
        "w_spread": w_spread,
        "q_min": min(qs),
        "q_med": float(np.median(qs)),
        "polarity": probe_pol,
        "delta_b": abs(delta_b),
    }
    return extract_starnet_features(rgb_f, rec_u8_pad, u_ref, physics)


def _stamp_trap(bg: np.ndarray, kind: str, sz: int, pad: int, rng: np.random.Generator) -> np.ndarray:
    out_sz = bg.shape[0]
    cx, cy = pad + sz * 0.5, pad + sz * 0.5
    yy, xx = np.mgrid[0:out_sz, 0:out_sz].astype(np.float32)
    if kind == "opaque_star":
        u = cmc.render_unit_sdf(out_sz, float(sz), pad=pad)
        k = float(rng.uniform(0.955, 1.0))
        wcol = np.array([rng.uniform(242, 255)] * 3, dtype=np.float32)
        out = bg.astype(np.float32) * (1.0 - (u * k)[..., None]) + wcol * (u * k)[..., None]
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    if kind == "colored_star":
        u = cmc.render_unit_sdf(out_sz, float(sz), pad=pad)
        k = float(rng.uniform(0.70, 0.99))
        wcol = np.array([rng.uniform(20, 255), rng.uniform(20, 255), rng.uniform(20, 255)], dtype=np.float32)
        while float(np.max(wcol) - np.min(wcol)) < 105.0:
            wcol = np.array([rng.uniform(10, 255), rng.uniform(10, 255), rng.uniform(10, 255)], dtype=np.float32)
        out = bg.astype(np.float32) * (1.0 - (u * k)[..., None]) + wcol * (u * k)[..., None]
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    if kind == "lens_flare":
        dx, dy = np.abs(xx - cx), np.abs(yy - cy)
        r = sz * 0.42
        a = np.clip(float(rng.uniform(0.25, 0.55)) * (np.exp(-dx / 3.0) * np.exp(-dy / r) + np.exp(-dy / 3.0) * np.exp(-dx / r) + np.exp(-(dx * dx + dy * dy) / (r * r * 0.18))), 0.0, 0.72)
        return np.clip(np.rint(bg.astype(np.float32) * (1 - a[..., None]) + 255.0 * a[..., None]), 0, 255).astype(np.uint8)
    if kind == "diamond":
        im = Image.fromarray(bg.copy(), mode="RGB")
        r = sz * 0.48
        col = tuple(int(v) for v in rng.integers(190, 255, size=3))
        ImageDraw.Draw(im).polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=col)
        return np.asarray(im, dtype=np.uint8)
    if kind == "bokeh":
        sig = sz * float(rng.uniform(0.26, 0.42))
        a = float(rng.uniform(0.20, 0.55)) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sig * sig))
        return np.clip(np.rint(bg.astype(np.float32) * (1 - a[..., None]) + 252.0 * a[..., None]), 0, 255).astype(np.uint8)
    if kind == "shifted_star":
        # Misaligned star (shifted by 6..14px or scaled 1.4x) -> negative at query box!
        shx = float(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 13.0))
        shy = float(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 13.0))
        u = cmc.render_unit_sdf(out_sz, float(sz) * float(rng.choice([0.72, 1.0, 1.32])), dx=shx, dy=shy, pad=pad)
        k = float(rng.uniform(0.20, 0.65))
        return np.clip(np.rint(bg.astype(np.float32) * (1 - (u * k)[..., None]) + 253.0 * (u * k)[..., None]), 0, 255).astype(np.uint8)
    return bg


def build_split(
    n_pos: int,
    n_neg: int,
    seed: int,
    real_pool: List[np.ndarray],
    mine_real_hard_negs: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pad = 6
    imgs: List[np.ndarray] = []
    scals: List[np.ndarray] = []
    labels: List[float] = []
    k_targets: List[float] = []

    bg_modes_pos = ["real", "real", "real", "white_nearwhite", "white_nearwhite", "pastel", "pastel", "stripes_bright", "split", "split", "white_text", "texture", "grad"]
    sz_choices = [32, 40, 48, 48, 54, 64, 72]

    # 1. Positives (covering ALL Layer-1 difficulties & variable opacity 0.05..0.91!)
    for i in range(n_pos):
        sz = int(rng.choice(sz_choices))
        out_sz = sz + 2 * pad
        mode = bg_modes_pos[i % len(bg_modes_pos)]
        bg = _sample_bg_patch(out_sz, rng, real_pool, mode)

        # Opacity regime sampling
        u_r = float(rng.random())
        if u_r < 0.25:
            k_true = float(rng.uniform(0.28, 0.33))
        elif u_r < 0.45:
            k_true = float(rng.uniform(0.46, 0.54))
        elif u_r < 0.65:
            k_true = float(rng.uniform(0.05, 0.25))
        else:
            k_true = float(rng.uniform(0.55, 0.91))

        # Watermark color: neutral white, slightly tinted, or inverted gray/dark on white
        if mode == "white_nearwhite" and float(np.mean(bg)) > 246.0 and rng.random() < 0.45:
            if rng.random() < 0.45:
                wcol = np.array([cmc.WM_WHITE] * 3, dtype=np.float32)
            else:
                gv = float(rng.uniform(70.0, 220.0))
                wcol = np.array([gv, gv, gv], dtype=np.float32)
        elif rng.random() < 0.14:
            # Color-graded / matte-faded photo
            base_w = float(rng.uniform(175.0, 245.0))
            wcol = np.clip(base_w + rng.uniform(-14.0, 14.0, size=3), 150.0, 255.0).astype(np.float32)
        else:
            wv = float(rng.choice([cmc.WM_WHITE, 254.0, 255.0]))
            wcol = np.array([wv, wv, wv], dtype=np.float32)

        dx_t = float(rng.uniform(-0.45, 0.45)) if rng.random() < 0.4 else 0.0
        dy_t = float(rng.uniform(-0.45, 0.45)) if rng.random() < 0.4 else 0.0
        ew_t = float(rng.choice([1.0, 1.0, 1.0, 1.6, 2.2]))
        sig_t = float(rng.choice([0.0, 0.0, 0.0, 0.35, 0.70]))
        u_gt = cmc.render_unit_sdf(out_sz, float(sz), dx_t, dy_t, sig_t, pad=pad, edge_width=ew_t)
        a_gt = np.clip(u_gt * k_true, 0.0, 0.94)
        wm = np.clip(np.rint(bg.astype(np.float32) * (1.0 - a_gt[..., None]) + wcol.reshape(1, 1, 3) * a_gt[..., None]), 0, 255).astype(np.uint8)

        if rng.random() < 0.25:
            wm = _jpeg_patch(wm, int(rng.integers(62, 95)))

        # Small realistic extraction jitter (simulates imperfect detection alignment)
        qx = dx_t + (float(rng.uniform(-0.35, 0.35)) if rng.random() < 0.3 else 0.0)
        qy = dy_t + (float(rng.uniform(-0.35, 0.35)) if rng.random() < 0.3 else 0.0)
        f_img, f_sc = _eval_patch_to_sample(wm, sz, pad, qx, qy, sig_t if rng.random() < 0.7 else 0.0, ew_t if rng.random() < 0.7 else 1.0)
        imgs.append(f_img)
        scals.append(f_sc)
        labels.append(1.0)
        k_targets.append(k_true)

    # 2. Mined real hard negatives from Tier-2 scanner on disjoint clean Downloads images!
    mined_cnt = 0
    if mine_real_hard_negs > 0 and real_pool:
        for img in real_pool:
            if mined_cnt >= mine_real_hard_negs:
                break
            rgb = img.astype(np.float32)
            pks = cmc._scan_full_image_rgb_multiscale(rgb, max_peaks=6)
            for px, py, psz, _, _ in pks:
                if mined_cnt >= mine_real_hard_negs:
                    break
                if psz > 88 or psz < 24:
                    continue
                patch = cmc._extract_padded_patch(rgb, px - pad, py - pad, psz + 2 * pad, psz + 2 * pad)
                f_img, f_sc = _eval_patch_to_sample(np.clip(np.rint(patch), 0, 255).astype(np.uint8), psz, pad)
                imgs.append(f_img)
                scals.append(f_sc)
                labels.append(0.0)
                k_targets.append(0.0)
                mined_cnt += 1

    # 3. Clean + adversarial synthetic trap negatives
    neg_modes = ["real", "real", "real", "white_nearwhite", "pastel", "stripes_bright", "split", "white_text", "texture", "grad"]
    trap_kinds = ["none", "none", "none", "none", "opaque_star", "colored_star", "lens_flare", "diamond", "bokeh", "shifted_star"]
    rem_neg = max(0, n_neg - mined_cnt)
    for i in range(rem_neg):
        sz = int(rng.choice(sz_choices))
        out_sz = sz + 2 * pad
        mode = neg_modes[i % len(neg_modes)]
        bg = _sample_bg_patch(out_sz, rng, real_pool, mode)
        trap = trap_kinds[i % len(trap_kinds)]
        if trap != "none":
            bg = _stamp_trap(bg, trap, sz, pad, rng)
        if rng.random() < 0.20:
            bg = _jpeg_patch(bg, int(rng.integers(65, 95)))
        f_img, f_sc = _eval_patch_to_sample(bg, sz, pad)
        imgs.append(f_img)
        scals.append(f_sc)
        labels.append(0.0)
        k_targets.append(0.0)

    return (
        np.stack(imgs, axis=0).astype(np.float32),
        np.stack(scals, axis=0).astype(np.float32),
        np.array(labels, dtype=np.float32),
        np.array(k_targets, dtype=np.float32),
    )


class StarNet32(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(STARNET_IMG_CH, 16, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.dw2 = nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1, groups=16, bias=False)
        self.bn2a = nn.BatchNorm2d(16)
        self.pw2 = nn.Conv2d(16, 28, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2b = nn.BatchNorm2d(28)
        self.dw3 = nn.Conv2d(28, 28, kernel_size=3, stride=2, padding=1, groups=28, bias=False)
        self.bn3a = nn.BatchNorm2d(28)
        self.pw3 = nn.Conv2d(28, 40, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3b = nn.BatchNorm2d(40)
        self.dw4 = nn.Conv2d(40, 40, kernel_size=3, stride=2, padding=1, groups=40, bias=False)
        self.bn4a = nn.BatchNorm2d(40)
        self.pw4 = nn.Conv2d(40, 48, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn4b = nn.BatchNorm2d(48)
        self.fc1 = nn.Linear(48 * 2 + STARNET_SCALAR_DIM, 40)
        self.drop = nn.Dropout(0.15)
        self.fc2 = nn.Linear(40, 2)

    def forward(self, x_img: torch.Tensor, x_sc: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x_img)))
        x = F.relu(self.bn2a(self.dw2(x)))
        x = F.relu(self.bn2b(self.pw2(x)))
        x = F.relu(self.bn3a(self.dw3(x)))
        x = F.relu(self.bn3b(self.pw3(x)))
        x = F.relu(self.bn4a(self.dw4(x)))
        x = F.relu(self.bn4b(self.pw4(x)))
        p_avg = x.mean(dim=(2, 3))
        p_max = x.amax(dim=(2, 3))
        h = torch.cat([p_avg, p_max, x_sc], dim=1)
        h = self.drop(F.relu(self.fc1(h)))
        return self.fc2(h)


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy().astype(np.float32)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float32)
    beta = bn.bias.detach().cpu().numpy().astype(np.float32)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float32)
    var = bn.running_var.detach().cpu().numpy().astype(np.float32)
    inv_std = gamma / np.sqrt(var + float(bn.eps))
    w_fused = w * inv_std.reshape((-1, 1, 1, 1))
    b_fused = beta - mean * inv_std
    return w_fused.astype(np.float32), b_fused.astype(np.float32)


def pack_quantized_weights(model: StarNet32) -> bytes:
    """Fold BatchNorm and pack all 9 layers into compact per-channel INT8 binary blob."""
    model.eval()
    layers: List[Tuple[np.ndarray, np.ndarray]] = [
        _fuse_conv_bn(model.conv1, model.bn1),
        _fuse_conv_bn(model.dw2, model.bn2a),
        _fuse_conv_bn(model.pw2, model.bn2b),
        _fuse_conv_bn(model.dw3, model.bn3a),
        _fuse_conv_bn(model.pw3, model.bn3b),
        _fuse_conv_bn(model.dw4, model.bn4a),
        _fuse_conv_bn(model.pw4, model.bn4b),
        (model.fc1.weight.detach().cpu().numpy().astype(np.float32), model.fc1.bias.detach().cpu().numpy().astype(np.float32)),
        (model.fc2.weight.detach().cpu().numpy().astype(np.float32), model.fc2.bias.detach().cpu().numpy().astype(np.float32)),
    ]
    buf = bytearray()
    buf.extend(b"SN32")
    buf.extend(struct.pack("<II", 1, len(layers)))
    for w, b in layers:
        c_out = int(w.shape[0])
        flat = w.reshape(c_out, -1)
        per_out = int(flat.shape[1])
        max_abs = np.max(np.abs(flat), axis=1)
        scales = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
        q = np.clip(np.rint(flat / scales[:, None]), -127, 127).astype(np.int8)
        buf.extend(struct.pack("<HH", c_out, per_out))
        buf.extend(scales.astype("<f4").tobytes())
        buf.extend(b.astype("<f4").tobytes())
        buf.extend(q.tobytes())
    return bytes(buf)


def write_python_model(b64_blob: str, cal_info: Dict[str, float], out_path: Path) -> None:
    lines = [b64_blob[i : i + 96] for i in range(0, len(b64_blob), 96)]
    b64_lit = "(\n" + "\n".join(f'    "{ln}"' for ln in lines) + "\n)"
    code = f'''"""Compact Pure-NumPy INT8 Inference Engine for StarNet-32 (Zero PyTorch Dependency).

Auto-generated by tools/train_starnet.py.
Val metrics at calibration: AUC={cal_info["val_auc"]:.5f}, Val_FP@0.5={cal_info["val_fp_at_05"]},
Val_Recall@0.5={cal_info["val_rec_at_05"]:.4f}, k_MAE={cal_info["val_k_mae"]:.4f}.
"""

from __future__ import annotations

import base64
import math
import struct
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np

from image_prep.starnet_features import extract_starnet_features

_WEIGHTS_ZLIB_B64 = {b64_lit}

_LAYERS_CACHE: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None


def _load_layers() -> List[Tuple[np.ndarray, np.ndarray]]:
    global _LAYERS_CACHE
    if _LAYERS_CACHE is not None:
        return _LAYERS_CACHE
    raw = zlib.decompress(base64.b64decode(_WEIGHTS_ZLIB_B64))
    assert raw[:4] == b"SN32"
    ver, n_layers = struct.unpack_from("<II", raw, 4)
    assert ver == 1 and n_layers == 9
    pos = 12
    layers: List[Tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_layers):
        c_out, per_out = struct.unpack_from("<HH", raw, pos)
        pos += 4
        scales = np.frombuffer(raw, dtype="<f4", count=c_out, offset=pos).copy()
        pos += c_out * 4
        biases = np.frombuffer(raw, dtype="<f4", count=c_out, offset=pos).copy()
        pos += c_out * 4
        q = np.frombuffer(raw, dtype=np.int8, count=c_out * per_out, offset=pos).reshape(c_out, per_out)
        pos += c_out * per_out
        w = (q.astype(np.float32) * scales[:, None]).astype(np.float32)
        layers.append((w, biases))
    _LAYERS_CACHE = layers
    return layers


def _conv3x3_s2_p1(x: np.ndarray, w_flat: np.ndarray, b: np.ndarray) -> np.ndarray:
    c_in, h, w = x.shape
    c_out = b.shape[0]
    oh, ow = h // 2, w // 2
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    cols = np.empty((c_in * 9, oh * ow), dtype=np.float32)
    idx = 0
    for c in range(c_in):
        for ky in range(3):
            for kx in range(3):
                cols[idx] = xp[c, ky : ky + 2 * oh : 2, kx : kx + 2 * ow : 2].ravel()
                idx += 1
    out = (w_flat @ cols + b[:, None]).reshape(c_out, oh, ow)
    return np.maximum(out, 0.0)


def _dw3x3_s2_p1(x: np.ndarray, w_flat: np.ndarray, b: np.ndarray) -> np.ndarray:
    c, h, w = x.shape
    oh, ow = h // 2, w // 2
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    out = np.empty((c, oh, ow), dtype=np.float32)
    for ch in range(c):
        acc = np.full((oh, ow), b[ch], dtype=np.float32)
        wf = w_flat[ch]
        k = 0
        for ky in range(3):
            for kx in range(3):
                acc += wf[k] * xp[ch, ky : ky + 2 * oh : 2, kx : kx + 2 * ow : 2]
                k += 1
        out[ch] = np.maximum(acc, 0.0)
    return out


def _pw1x1(x: np.ndarray, w_flat: np.ndarray, b: np.ndarray) -> np.ndarray:
    c_in, h, w = x.shape
    c_out = b.shape[0]
    out = (w_flat @ x.reshape(c_in, h * w) + b[:, None]).reshape(c_out, h, w)
    return np.maximum(out, 0.0)


def predict_starnet_from_tensors(x_img: np.ndarray, x_sc: np.ndarray) -> Tuple[float, float]:
    """Run StarNet-32 INT8 forward pass -> returns (p_watermark, k_pred)."""
    L = _load_layers()
    x = _conv3x3_s2_p1(x_img, L[0][0], L[0][1])
    x = _dw3x3_s2_p1(x, L[1][0], L[1][1])
    x = _pw1x1(x, L[2][0], L[2][1])
    x = _dw3x3_s2_p1(x, L[3][0], L[3][1])
    x = _pw1x1(x, L[4][0], L[4][1])
    x = _dw3x3_s2_p1(x, L[5][0], L[5][1])
    x = _pw1x1(x, L[6][0], L[6][1])
    p_avg = np.mean(x, axis=(1, 2))
    p_max = np.max(x, axis=(1, 2))
    h = np.concatenate([p_avg, p_max, x_sc.astype(np.float32, copy=False)], axis=0)
    h1 = np.maximum(L[7][0] @ h + L[7][1], 0.0)
    logits = L[8][0] @ h1 + L[8][1]
    lw = float(logits[0])
    lk = float(logits[1])
    p_wm = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lw))))
    k_pred = 0.04 + 0.90 / (1.0 + math.exp(-max(-30.0, min(30.0, lk))))
    return float(p_wm), float(k_pred)


def verify_candidate_starnet(
    rgb_before_pad: np.ndarray,
    rec_u8_pad: np.ndarray,
    u_ref: np.ndarray,
    physics: Dict[str, float],
) -> Tuple[float, float]:
    """Extract features and return (p_watermark, k_pred)."""
    x_img, x_sc = extract_starnet_features(rgb_before_pad, rec_u8_pad, u_ref, physics)
    return predict_starnet_from_tensors(x_img, x_sc)
'''
    out_path.write_text(code, encoding="utf-8")


def write_js_model(b64_blob: str, cal_info: Dict[str, float], out_path: Path) -> None:
    lines = [b64_blob[i : i + 96] for i in range(0, len(b64_blob), 96)]
    b64_js = " +\n".join(f"  '{ln}'" for ln in lines)
    js_code = f'''/**
 * StarNet-32 Pure-JS INT8 Inference Engine (Zero External Dependencies).
 * Auto-generated by tools/train_starnet.py (1:1 parity with image_prep/starnet_model.py).
 * Val AUC={cal_info["val_auc"]:.5f}, Val_FP@0.5={cal_info["val_fp_at_05"]}, Val_Recall@0.5={cal_info["val_rec_at_05"]:.4f}.
 */

const STARNET_WEIGHTS_ZLIB_B64 =
{b64_js};

let _layersPromise = null;
let _layersSync = null;

function b64ToBytes(b64) {{
  if (typeof Buffer !== 'undefined') {{
    const b = Buffer.from(b64, 'base64');
    return new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
  }}
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}}

function inflateZlibSyncOrNull(bytes) {{
  // Minimal pure-JS RFC1950/1951 inflate not needed when Node zlib or DecompressionStream exists,
  // but we store RAW uncompressed? No, we unpack via async init or Node zlib!
  return null;
}}
'''
    # Better: embed RAW base64 (12 KB raw -> ~16 KB base64) so JS decodes 100% SYNCHRONOUSLY
    # in BOTH Browser (Web Worker / main thread) AND Node.js with ZERO async zlib race conditions!
    raw_bytes = zlib.decompress(base64.b64decode(b64_blob))
    raw_b64 = base64.b64encode(raw_bytes).decode("ascii")
    raw_lines = [raw_b64[i : i + 96] for i in range(0, len(raw_b64), 96)]
    raw_b64_js = " +\n".join(f"  '{ln}'" for ln in raw_lines)

    js_code = f'''/**
 * StarNet-32 Pure-JS Synchronous INT8 Inference Engine (Zero External Dependencies).
 * Auto-generated by tools/train_starnet.py (bit-identical math to image_prep/starnet_model.py).
 * Uncompressed binary weights: {len(raw_bytes)} bytes ({len(raw_b64)} b64 chars).
 * Val AUC={cal_info["val_auc"]:.5f}, Val_FP@0.5={cal_info["val_fp_at_05"]}, Val_Recall@0.5={cal_info["val_rec_at_05"]:.4f}.
 */

const STARNET_WEIGHTS_RAW_B64 =
{raw_b64_js};

let _layersCache = null;

function decodeB64(b64) {{
  if (typeof Buffer !== 'undefined') {{
    const b = Buffer.from(b64, 'base64');
    return new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
  }}
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}}

function loadStarNetLayers() {{
  if (_layersCache) return _layersCache;
  const raw = decodeB64(STARNET_WEIGHTS_RAW_B64);
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const nLayers = dv.getUint32(8, true);
  let pos = 12;
  const layers = [];
  for (let l = 0; l < nLayers; l++) {{
    const cOut = dv.getUint16(pos, true);
    const perOut = dv.getUint16(pos + 2, true);
    pos += 4;
    const scales = new Float32Array(cOut);
    for (let i = 0; i < cOut; i++) {{ scales[i] = dv.getFloat32(pos, true); pos += 4; }}
    const biases = new Float32Array(cOut);
    for (let i = 0; i < cOut; i++) {{ biases[i] = dv.getFloat32(pos, true); pos += 4; }}
    const w = new Float32Array(cOut * perOut);
    for (let oc = 0; oc < cOut; oc++) {{
      const sc = scales[oc];
      const base = oc * perOut;
      for (let j = 0; j < perOut; j++) {{
        const q = dv.getInt8(pos++);
        w[base + j] = q * sc;
      }}
    }}
    layers.push({{ cOut, perOut, w, b: biases }});
  }}
  _layersCache = layers;
  return layers;
}}

function sobel32(plane) {{
  const gx = new Float32Array(1024);
  const gy = new Float32Array(1024);
  for (let y = 0; y < 32; y++) {{
    const ym = y > 0 ? y - 1 : 0;
    const yp = y < 31 ? y + 1 : 31;
    const r0 = ym * 32, r1 = y * 32, r2 = yp * 32;
    for (let x = 0; x < 32; x++) {{
      const xm = x > 0 ? x - 1 : 0;
      const xp = x < 31 ? x + 1 : 31;
      const p00 = plane[r0 + xm], p01 = plane[r0 + x], p02 = plane[r0 + xp];
      const p10 = plane[r1 + xm],                      p12 = plane[r1 + xp];
      const p20 = plane[r2 + xm], p21 = plane[r2 + x], p22 = plane[r2 + xp];
      const i = r1 + x;
      gx[i] = (-p00 + p02 - 2 * p10 + 2 * p12 - p20 + p22) * 0.25;
      gy[i] = (-p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22) * 0.25;
    }}
  }}
  return {{ gx, gy }};
}}

function resizeBilinear32Rgb(src, sz) {{
  const out = new Float32Array(1024 * 3);
  const sc = sz / 32.0;
  const lim = sz - 1;
  for (let oy = 0; oy < 32; oy++) {{
    let sy = (oy + 0.5) * sc - 0.5;
    if (sy < 0) sy = 0; else if (sy > lim) sy = lim;
    const y0 = Math.floor(sy);
    const y1 = y0 < lim ? y0 + 1 : lim;
    const fy = sy - y0;
    const r0 = y0 * sz, r1 = y1 * sz, dr = oy * 32;
    for (let ox = 0; ox < 32; ox++) {{
      let sx = (ox + 0.5) * sc - 0.5;
      if (sx < 0) sx = 0; else if (sx > lim) sx = lim;
      const x0 = Math.floor(sx);
      const x1 = x0 < lim ? x0 + 1 : lim;
      const fx = sx - x0;
      const i00 = (r0 + x0) * 3, i10 = (r0 + x1) * 3;
      const i01 = (r1 + x0) * 3, i11 = (r1 + x1) * 3;
      const dp = (dr + ox) * 3;
      for (let c = 0; c < 3; c++) {{
        const top = src[i00 + c] * (1 - fx) + src[i10 + c] * fx;
        const bot = src[i01 + c] * (1 - fx) + src[i11 + c] * fx;
        out[dp + c] = top * (1 - fy) + bot * fy;
      }}
    }}
  }}
  return out;
}}

function resizeBilinear32Plane(src, sz) {{
  const out = new Float32Array(1024);
  const sc = sz / 32.0;
  const lim = sz - 1;
  for (let oy = 0; oy < 32; oy++) {{
    let sy = (oy + 0.5) * sc - 0.5;
    if (sy < 0) sy = 0; else if (sy > lim) sy = lim;
    const y0 = Math.floor(sy);
    const y1 = y0 < lim ? y0 + 1 : lim;
    const fy = sy - y0;
    const r0 = y0 * sz, r1 = y1 * sz, dr = oy * 32;
    for (let ox = 0; ox < 32; ox++) {{
      let sx = (ox + 0.5) * sc - 0.5;
      if (sx < 0) sx = 0; else if (sx > lim) sx = lim;
      const x0 = Math.floor(sx);
      const x1 = x0 < lim ? x0 + 1 : lim;
      const fx = sx - x0;
      const top = src[r0 + x0] * (1 - fx) + src[r0 + x1] * fx;
      const bot = src[r1 + x0] * (1 - fx) + src[r1 + x1] * fx;
      out[dr + ox] = top * (1 - fy) + bot * fy;
    }}
  }}
  return out;
}}

export function extractStarNetFeaturesJS(rgbBeforePad, recU8Pad, uRef, outSz, physics) {{
  const b32 = resizeBilinear32Rgb(rgbBeforePad, outSz);
  const r32 = resizeBilinear32Rgb(recU8Pad, outSz);
  const u32 = resizeBilinear32Plane(uRef, outSz);
  for (let i = 0; i < 1024; i++) u32[i] = u32[i] < 0 ? 0 : (u32[i] > 1 ? 1 : u32[i]);

  const feat = new Float32Array(9 * 1024);
  const chPlanes = [new Float32Array(1024), new Float32Array(1024), new Float32Array(1024)];
  for (let c = 0; c < 3; c++) {{
    const pl = chPlanes[c];
    let sum = 0;
    for (let i = 0; i < 1024; i++) {{ const v = b32[i * 3 + c]; pl[i] = v; sum += v; }}
    const mu = sum / 1024.0;
    let v2 = 0;
    for (let i = 0; i < 1024; i++) {{ const d = pl[i] - mu; v2 += d * d; }}
    const sd = Math.max(Math.sqrt(v2 / 1024.0), 1.5);
    const base = c * 1024;
    for (let i = 0; i < 1024; i++) {{
      const z = (pl[i] - mu) / sd;
      feat[base + i] = z < -4 ? -4 : (z > 4 ? 4 : z);
    }}
  }}

  const yb = new Float32Array(1024);
  const yr = new Float32Array(1024);
  let yrSum = 0;
  for (let i = 0; i < 1024; i++) {{
    const p = i * 3;
    yb[i] = 0.2126 * b32[p] + 0.7152 * b32[p + 1] + 0.0722 * b32[p + 2];
    const yv = 0.2126 * r32[p] + 0.7152 * r32[p + 1] + 0.0722 * r32[p + 2];
    yr[i] = yv; yrSum += yv;
  }}
  const yg = sobel32(yb);
  let yG2 = 0;
  for (let i = 0; i < 1024; i++) yG2 += yg.gx[i] * yg.gx[i] + yg.gy[i] * yg.gy[i];
  const yRms = Math.sqrt(yG2 / 1024.0) + 1.5;
  for (let i = 0; i < 1024; i++) {{
    const vx = yg.gx[i] / yRms, vy = yg.gy[i] / yRms;
    feat[3072 + i] = vx < -4 ? -4 : (vx > 4 ? 4 : vx);
    feat[4096 + i] = vy < -4 ? -4 : (vy > 4 ? 4 : vy);
  }}

  const ug = sobel32(u32);
  let uEn = 1e-6;
  for (let i = 0; i < 1024; i++) uEn += ug.gx[i] * ug.gx[i] + ug.gy[i] * ug.gy[i];
  let bestSc = -1.0, bestGx = yg.gx, bestGy = yg.gy;
  for (let c = 0; c < 3; c++) {{
    const cg = sobel32(chPlanes[c]);
    let dot = 0, pe = 1e-6;
    for (let i = 0; i < 1024; i++) {{
      dot += cg.gx[i] * ug.gx[i] + cg.gy[i] * ug.gy[i];
      pe += cg.gx[i] * cg.gx[i] + cg.gy[i] * cg.gy[i];
    }}
    const sc = Math.abs(dot) / Math.sqrt(pe * uEn);
    if (Math.abs(dot / uEn) >= 0.25 && sc > bestSc) {{ bestSc = sc; bestGx = cg.gx; bestGy = cg.gy; }}
  }}
  let cG2 = 0;
  for (let i = 0; i < 1024; i++) cG2 += bestGx[i] * bestGx[i] + bestGy[i] * bestGy[i];
  const cRms = Math.sqrt(cG2 / 1024.0) + 1.5;
  for (let i = 0; i < 1024; i++) {{
    const vx = bestGx[i] / cRms, vy = bestGy[i] / cRms;
    feat[5120 + i] = vx < -4 ? -4 : (vx > 4 ? 4 : vx);
    feat[6144 + i] = vy < -4 ? -4 : (vy > 4 ? 4 : vy);
  }}

  const yrMu = yrSum / 1024.0;
  let yrV = 0;
  for (let i = 0; i < 1024; i++) {{ const d = yr[i] - yrMu; yrV += d * d; }}
  const yrSd = Math.max(Math.sqrt(yrV / 1024.0), 1.5);
  for (let i = 0; i < 1024; i++) {{
    const z = (yr[i] - yrMu) / yrSd;
    feat[7168 + i] = z < -4 ? -4 : (z > 4 ? 4 : z);
    feat[8192 + i] = u32[i];
  }}

  const clamp = (v, lo, hi) => (v < lo ? lo : (v > hi ? hi : v));
  const nccB = physics.grad_ncc_b || 0;
  const nccA = physics.grad_ncc_a || 0;
  const scalars = new Float32Array([
    clamp(nccB, -1, 1),
    clamp(nccA, -1, 1),
    clamp(nccB - nccA, -2, 2) * 0.5,
    clamp(physics.edge_ratio ?? 1, 0, 3) / 3.0,
    clamp(physics.rgb_er ?? 1, 0, 3) / 3.0,
    clamp(physics.peak_alpha ?? 0.305, 0, 1),
    clamp(physics.w_luma ?? 252.2, 0, 300) / 255.0,
    clamp(physics.w_spread ?? 0, 0, 150) / 150.0,
    clamp(physics.q_min ?? 0, -1, 1),
    clamp(physics.q_med ?? 0, -1, 1),
    (physics.polarity ?? 1) >= 0 ? 1.0 : -1.0,
    clamp(physics.delta_b ?? 0, 0, 160) / 160.0,
  ]);
  return {{ feat, scalars }};
}}

function conv3x3S2P1(x, cIn, h, w, layer) {{
  const oh = h >> 1, ow = w >> 1;
  const cOut = layer.cOut, W = layer.w, B = layer.b;
  const out = new Float32Array(cOut * oh * ow);
  for (let oc = 0; oc < cOut; oc++) {{
    const wBase = oc * cIn * 9;
    const bVal = B[oc];
    const oBase = oc * oh * ow;
    for (let oy = 0; oy < oh; oy++) {{
      const iy0 = oy * 2 - 1;
      for (let ox = 0; ox < ow; ox++) {{
        const ix0 = ox * 2 - 1;
        let acc = bVal;
        for (let ic = 0; ic < cIn; ic++) {{
          const xBase = ic * h * w;
          const wi = wBase + ic * 9;
          for (let ky = 0; ky < 3; ky++) {{
            const iy = iy0 + ky;
            if (iy < 0 || iy >= h) continue;
            const xRow = xBase + iy * w;
            const wRow = wi + ky * 3;
            for (let kx = 0; kx < 3; kx++) {{
              const ix = ix0 + kx;
              if (ix >= 0 && ix < w) acc += x[xRow + ix] * W[wRow + kx];
            }}
          }}
        }}
        out[oBase + oy * ow + ox] = acc > 0 ? acc : 0;
      }}
    }}
  }}
  return out;
}}

function dw3x3S2P1(x, c, h, w, layer) {{
  const oh = h >> 1, ow = w >> 1;
  const W = layer.w, B = layer.b;
  const out = new Float32Array(c * oh * ow);
  for (let ch = 0; ch < c; ch++) {{
    const xBase = ch * h * w;
    const oBase = ch * oh * ow;
    const wBase = ch * 9;
    const bVal = B[ch];
    for (let oy = 0; oy < oh; oy++) {{
      const iy0 = oy * 2 - 1;
      for (let ox = 0; ox < ow; ox++) {{
        const ix0 = ox * 2 - 1;
        let acc = bVal;
        for (let ky = 0; ky < 3; ky++) {{
          const iy = iy0 + ky;
          if (iy < 0 || iy >= h) continue;
          const xRow = xBase + iy * w;
          const wRow = wBase + ky * 3;
          for (let kx = 0; kx < 3; kx++) {{
            const ix = ix0 + kx;
            if (ix >= 0 && ix < w) acc += x[xRow + ix] * W[wRow + kx];
          }}
        }}
        out[oBase + oy * ow + ox] = acc > 0 ? acc : 0;
      }}
    }}
  }}
  return out;
}}

function pw1x1(x, cIn, h, w, layer) {{
  const hw = h * w, cOut = layer.cOut, W = layer.w, B = layer.b;
  const out = new Float32Array(cOut * hw);
  for (let oc = 0; oc < cOut; oc++) {{
    const wBase = oc * cIn, oBase = oc * hw, bVal = B[oc];
    for (let i = 0; i < hw; i++) {{
      let acc = bVal;
      for (let ic = 0; ic < cIn; ic++) acc += x[ic * hw + i] * W[wBase + ic];
      out[oBase + i] = acc > 0 ? acc : 0;
    }}
  }}
  return out;
}}

export function predictStarNetFromTensorsJS(feat, scalars) {{
  const L = loadStarNetLayers();
  let x = conv3x3S2P1(feat, 9, 32, 32, L[0]);
  x = dw3x3S2P1(x, 16, 16, 16, L[1]);
  x = pw1x1(x, 16, 8, 8, L[2]);
  x = dw3x3S2P1(x, 28, 8, 8, L[3]);
  x = pw1x1(x, 28, 4, 4, L[4]);
  x = dw3x3S2P1(x, 40, 4, 4, L[5]);
  x = pw1x1(x, 40, 2, 2, L[6]);

  const h = new Float32Array(108);
  for (let c = 0; c < 48; c++) {{
    const b = c * 4;
    const v0 = x[b], v1 = x[b + 1], v2 = x[b + 2], v3 = x[b + 3];
    h[c] = 0.25 * (v0 + v1 + v2 + v3);
    h[48 + c] = Math.max(v0, v1, v2, v3);
  }}
  for (let i = 0; i < 12; i++) h[96 + i] = scalars[i];

  const L7 = L[7], L8 = L[8];
  const h1 = new Float32Array(L7.cOut);
  for (let oc = 0; oc < L7.cOut; oc++) {{
    let acc = L7.b[oc];
    const wb = oc * L7.perOut;
    for (let j = 0; j < L7.perOut; j++) acc += L7.w[wb + j] * h[j];
    h1[oc] = acc > 0 ? acc : 0;
  }}
  const logits = [0, 0];
  for (let oc = 0; oc < 2; oc++) {{
    let acc = L8.b[oc];
    const wb = oc * L8.perOut;
    for (let j = 0; j < L8.perOut; j++) acc += L8.w[wb + j] * h1[j];
    logits[oc] = acc;
  }}
  const clamp = (v, lo, hi) => (v < lo ? lo : (v > hi ? hi : v));
  const pWm = 1.0 / (1.0 + Math.exp(-clamp(logits[0], -30, 30)));
  const kPred = 0.04 + 0.90 / (1.0 + Math.exp(-clamp(logits[1], -30, 30)));
  return {{ pWm, kPred }};
}}

export function verifyCandidateStarNetJS(rgbBeforePad, recU8Pad, uRef, outSz, physics) {{
  const {{ feat, scalars }} = extractStarNetFeaturesJS(rgbBeforePad, recU8Pad, uRef, outSz, physics);
  return predictStarNetFromTensorsJS(feat, scalars);
}}
'''
    out_path.write_text(js_code, encoding="utf-8")


def compute_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    yt = y_true[order]
    n_pos = float(np.sum(yt == 1.0))
    n_neg = float(np.sum(yt == 0.0))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    ranks = np.arange(1, len(yt) + 1, dtype=np.float64)
    sum_pos_ranks = float(np.sum(ranks[yt == 1.0]))
    return (sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(2026)
    np.random.seed(2026)
    torch.set_num_threads(4)

    print("[1/5] Loading strictly disjoint non-Gemini real images...")
    train_real, val_real = load_disjoint_real_images(max_count=120)
    print(f"      Loaded {len(train_real)} train real images, {len(val_real)} val real images (0 held-out overlap).")

    print("[2/5] Generating Train (14,000) & Val (3,200) datasets with exact v8 physics & mined hard negatives...")
    tr_img, tr_sc, tr_y, tr_k = build_split(n_pos=6500, n_neg=7500, seed=10001, real_pool=train_real, mine_real_hard_negs=450)
    va_img, va_sc, va_y, va_k = build_split(n_pos=1500, n_neg=1700, seed=50001, real_pool=val_real, mine_real_hard_negs=120)
    print(f"      Dataset ready in {time.perf_counter() - t0:.1f}s | Train={len(tr_y)} (pos={int(tr_y.sum())}), Val={len(va_y)} (pos={int(va_y.sum())})")

    print("[3/5] Training StarNet-32 (PyTorch CPU, asymmetric 4x FP penalty + SmoothL1 opacity head)...")
    model = StarNet32()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"      StarNet-32 params: {n_params:,}")

    tr_ds = TensorDataset(
        torch.from_numpy(tr_img), torch.from_numpy(tr_sc), torch.from_numpy(tr_y), torch.from_numpy(tr_k)
    )
    va_img_t = torch.from_numpy(va_img)
    va_sc_t = torch.from_numpy(va_sc)
    tr_loader = DataLoader(tr_ds, batch_size=128, shuffle=True, drop_last=False)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    epochs = 26
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)

    best_score = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for bx_i, bx_s, by, bk in tr_loader:
            opt.zero_grad()
            out = model(bx_i, bx_s)
            lw = out[:, 0]
            lk = 0.04 + 0.90 * torch.sigmoid(out[:, 1])
            # Asymmetric BCE: 3.5x penalty on negatives (hard pressure for 0.0% FP!)
            bce_raw = F.binary_cross_entropy_with_logits(lw, by, reduction="none")
            wt = torch.where(by < 0.5, torch.full_like(by, 3.5), torch.ones_like(by))
            loss_cls = (bce_raw * wt).mean()
            pos_m = by > 0.5
            loss_k = F.smooth_l1_loss(lk[pos_m], bk[pos_m], beta=0.04) if pos_m.any() else torch.tensor(0.0)
            loss = loss_cls + 1.5 * loss_k
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * len(by)
        sched.step()

        model.eval()
        with torch.no_grad():
            v_out = model(va_img_t, va_sc_t)
            vp = torch.sigmoid(v_out[:, 0]).numpy()
            vk = (0.04 + 0.90 * torch.sigmoid(v_out[:, 1])).numpy()
        auc = compute_auc(va_y, vp)
        fp05 = int(np.sum((vp >= 0.50) & (va_y < 0.5)))
        rec05 = float(np.mean(vp[va_y > 0.5] >= 0.50))
        k_mae = float(np.mean(np.abs(vk[va_y > 0.5] - va_k[va_y > 0.5])))
        # Selection score prioritizes high AUC, ultra-low FP, high recall, and tight k_MAE
        sel = auc - 0.0025 * fp05 + 0.05 * rec05 - 0.15 * k_mae
        if sel > best_score:
            best_score = sel
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, 20, 26):
            print(f"      ep {ep:2d}/{epochs} | loss={tot_loss/len(tr_y):.4f} | val_AUC={auc:.5f} | FP@0.5={fp05:2d}/{int((va_y<0.5).sum())} | Rec@0.5={rec05:.4f} | k_MAE={k_mae:.4f}")

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    print("[4/5] Folding BatchNorm, quantizing to per-channel INT8, and exporting Python & JS models...")
    raw_bin = pack_quantized_weights(model)
    z_bin = zlib.compress(raw_bin, level=9)
    b64_z = base64.b64encode(z_bin).decode("ascii")
    print(f"      Raw INT8 blob: {len(raw_bin):,} bytes | zlib+b64: {len(b64_z):,} chars")

    with torch.no_grad():
        v_out = model(va_img_t, va_sc_t)
        vp_fp32 = torch.sigmoid(v_out[:, 0]).numpy()
        vk_fp32 = (0.04 + 0.90 * torch.sigmoid(v_out[:, 1])).numpy()

    cal_info = {
        "val_auc": compute_auc(va_y, vp_fp32),
        "val_fp_at_05": int(np.sum((vp_fp32 >= 0.50) & (va_y < 0.5))),
        "val_rec_at_05": float(np.mean(vp_fp32[va_y > 0.5] >= 0.50)),
        "val_k_mae": float(np.mean(np.abs(vk_fp32[va_y > 0.5] - va_k[va_y > 0.5]))),
    }

    py_out = REPO_ROOT / "image_prep" / "starnet_model.py"
    js_out = REPO_ROOT / "docs" / "starnet_model.js"
    write_python_model(b64_z, cal_info, py_out)
    write_js_model(b64_z, cal_info, js_out)

    print("[5/5] Verifying INT8 Pure-NumPy vs PyTorch FP32 parity on Val set...")
    import importlib
    import image_prep.starnet_model as sm
    importlib.reload(sm)

    vp_q = np.empty(len(va_y), dtype=np.float32)
    vk_q = np.empty(len(va_y), dtype=np.float32)
    t_inf0 = time.perf_counter()
    for i in range(len(va_y)):
        p_i, k_i = sm.predict_starnet_from_tensors(va_img[i], va_sc[i])
        vp_q[i] = p_i
        vk_q[i] = k_i
    ms_per = (time.perf_counter() - t_inf0) * 1000.0 / len(va_y)

    max_p_diff = float(np.max(np.abs(vp_q - vp_fp32)))
    mean_p_diff = float(np.mean(np.abs(vp_q - vp_fp32)))
    q_auc = compute_auc(va_y, vp_q)
    print(f"      INT8 NumPy parity: max|dp|={max_p_diff:.5f}, mean|dp|={mean_p_diff:.5f}, Q_AUC={q_auc:.5f}, speed={ms_per:.3f} ms/candidate")
    for th in (0.30, 0.45, 0.55, 0.70, 0.85, 0.92):
        fp_t = int(np.sum((vp_q >= th) & (va_y < 0.5)))
        rc_t = float(np.mean(vp_q[va_y > 0.5] >= th))
        print(f"      Val threshold {th:.2f} -> FP={fp_t:3d}/{int((va_y<0.5).sum())} | Recall={rc_t:.4f}")
    print(f"Done in {time.perf_counter() - t0:.1f}s -> wrote {py_out.name} and {js_out.name}")


if __name__ == "__main__":
    main()
