"""Deterministic 32x32x9 visual + 12-scalar physics feature extractor for StarNet-32.

Pure NumPy implementation mirrored 1:1 in browser JS (docs/engine.js) so Python and JS
produce numerically identical tensors (< 1e-5 max error) with zero external ML dependencies.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

STARNET_IMG_CH = 9
STARNET_IMG_SZ = 32
STARNET_SCALAR_DIM = 12


def _sobel_32(plane: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p = np.pad(plane.astype(np.float32, copy=False), 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    ) * 0.25
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    ) * 0.25
    return gx.astype(np.float32), gy.astype(np.float32)


def _bilinear_resize_to_32(arr: np.ndarray) -> np.ndarray:
    """Exact center-aligned bilinear resize to 32x32 (supports 2D and 3D HWC float32 arrays)."""
    h, w = arr.shape[:2]
    if h == 32 and w == 32:
        return arr.astype(np.float32, copy=True)
    ys = (np.arange(32, dtype=np.float32) + 0.5) * (h / 32.0) - 0.5
    xs = (np.arange(32, dtype=np.float32) + 0.5) * (w / 32.0) - 0.5
    ys = np.clip(ys, 0.0, float(h - 1))
    xs = np.clip(xs, 0.0, float(w - 1))
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    fy = (ys - y0).astype(np.float32)
    fx = (xs - x0).astype(np.float32)

    if arr.ndim == 2:
        v00 = arr[np.ix_(y0, x0)]
        v10 = arr[np.ix_(y0, x1)]
        v01 = arr[np.ix_(y1, x0)]
        v11 = arr[np.ix_(y1, x1)]
        top = v00 * (1.0 - fx[None, :]) + v10 * fx[None, :]
        bot = v01 * (1.0 - fx[None, :]) + v11 * fx[None, :]
        return (top * (1.0 - fy[:, None]) + bot * fy[:, None]).astype(np.float32)

    v00 = arr[y0[:, None], x0[None, :], :]
    v10 = arr[y0[:, None], x1[None, :], :]
    v01 = arr[y1[:, None], x0[None, :], :]
    v11 = arr[y1[:, None], x1[None, :], :]
    fx3 = fx[None, :, None]
    fy3 = fy[:, None, None]
    top = v00 * (1.0 - fx3) + v10 * fx3
    bot = v01 * (1.0 - fx3) + v11 * fx3
    return (top * (1.0 - fy3) + bot * fy3).astype(np.float32)


def extract_starnet_features(
    rgb_before_pad: np.ndarray,
    rec_u8_pad: np.ndarray,
    u_ref: np.ndarray,
    physics: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (img_9x32x32 float32, scalars_12 float32) for StarNet-32."""
    b32 = _bilinear_resize_to_32(rgb_before_pad.astype(np.float32, copy=False))
    r32 = _bilinear_resize_to_32(rec_u8_pad.astype(np.float32, copy=False))
    u32 = np.clip(_bilinear_resize_to_32(u_ref.astype(np.float32, copy=False)), 0.0, 1.0)

    feat = np.empty((STARNET_IMG_CH, 32, 32), dtype=np.float32)

    # Channels 0..2: locally z-normalized before-patch RGB (preserves 1-level white-on-white & pastel steps)
    for c in range(3):
        ch = b32[..., c]
        mu = float(np.mean(ch))
        sd = float(np.std(ch))
        feat[c] = np.clip((ch - mu) / max(sd, 1.5), -4.0, 4.0)

    # Channels 3..4: normalized luminance Sobel (gx, gy) of before-patch
    yb = (0.2126 * b32[..., 0] + 0.7152 * b32[..., 1] + 0.0722 * b32[..., 2]).astype(np.float32)
    ygx, ygy = _sobel_32(yb)
    y_rms = math.sqrt(float(np.mean(ygx * ygx + ygy * ygy))) + 1.5
    feat[3] = np.clip(ygx / y_rms, -4.0, 4.0)
    feat[4] = np.clip(ygy / y_rms, -4.0, 4.0)

    # Channels 5..6: normalized Sobel (gx, gy) of highest-correlation color channel vs U32
    ugx, ugy = _sobel_32(u32)
    u_en = float(np.sum(ugx * ugx + ugy * ugy)) + 1e-6
    best_sc = -1.0
    best_gx, best_gy = ygx, ygy
    for c in range(3):
        cgx, cgy = _sobel_32(b32[..., c])
        dot = float(np.sum(cgx * ugx + cgy * ugy))
        pe = float(np.sum(cgx * cgx + cgy * cgy)) + 1e-6
        sc = abs(dot) / math.sqrt(pe * u_en)
        if abs(dot / u_en) >= 0.25 and sc > best_sc:
            best_sc = sc
            best_gx, best_gy = cgx, cgy
    c_rms = math.sqrt(float(np.mean(best_gx * best_gx + best_gy * best_gy))) + 1.5
    feat[5] = np.clip(best_gx / c_rms, -4.0, 4.0)
    feat[6] = np.clip(best_gy / c_rms, -4.0, 4.0)

    # Channel 7: z-normalized post-removal luminance (true watermark -> clean bg; FP -> inverted star hole!)
    yr = (0.2126 * r32[..., 0] + 0.7152 * r32[..., 1] + 0.0722 * r32[..., 2]).astype(np.float32)
    yr_mu = float(np.mean(yr))
    yr_sd = float(np.std(yr))
    feat[7] = np.clip((yr - yr_mu) / max(yr_sd, 1.5), -4.0, 4.0)

    # Channel 8: canonical star unit mask prior
    feat[8] = u32

    # 12 dimensionless physics scalars (NO position shortcut!)
    ncc_b = float(physics.get("grad_ncc_b", 0.0))
    ncc_a = float(physics.get("grad_ncc_a", 0.0))
    er = float(physics.get("edge_ratio", 1.0))
    rgb_er = float(physics.get("rgb_er", 1.0))
    pk = float(physics.get("peak_alpha", 0.305))
    w_luma = float(physics.get("w_luma", 252.2))
    w_spread = float(physics.get("w_spread", 0.0))
    q_min = float(physics.get("q_min", 0.0))
    q_med = float(physics.get("q_med", 0.0))
    pol = float(physics.get("polarity", 1.0))
    delta_b = float(physics.get("delta_b", 0.0))
    scalars = np.array(
        [
            max(-1.0, min(1.0, ncc_b)),
            max(-1.0, min(1.0, ncc_a)),
            max(-2.0, min(2.0, ncc_b - ncc_a)) * 0.5,
            max(0.0, min(3.0, er)) / 3.0,
            max(0.0, min(3.0, rgb_er)) / 3.0,
            max(0.0, min(1.0, pk)),
            max(0.0, min(300.0, w_luma)) / 255.0,
            max(0.0, min(150.0, w_spread)) / 150.0,
            max(-1.0, min(1.0, q_min)),
            max(-1.0, min(1.0, q_med)),
            1.0 if pol >= 0.0 else -1.0,
            max(0.0, min(160.0, delta_b)) / 160.0,
        ],
        dtype=np.float32,
    )
    return feat, scalars
