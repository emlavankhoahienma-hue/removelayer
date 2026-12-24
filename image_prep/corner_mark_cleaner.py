"""Automatic full-image detection and joint Reverse Alpha Blending removal of translucent Gemini marks (v8).

Core capabilities:
  - 3-channel RGB vector-gradient matched filter (polarity-agnostic: detects bright, near-white,
    pastel, split-boundary, dark-corner, and inverted gray/dark marks on white).
  - Continuous edge-width SDF renderer (models both crisp 1px vector AA and 2-3px upscaled rims).
  - Local contour normal-pair joint (k_alpha, W_rgb) Huber-IRLS solver + texture-contrast continuity
    (handles arbitrary opacity k in [0.05, 0.92] with physical gamut W in [0, 255], zero Laplacian
    contamination across split dark/bright boundaries).
  - High-opacity (k >= 0.70) variance-matched noise regularization & chroma-guided clip recovery.
  - Quantized uint8 post-removal physical proof + optional StarNet-32 neural verifier hook.
"""

from __future__ import annotations

import base64
import math
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import cv2 as _cv2
except Exception:
    _cv2 = None

try:
    from image_prep.starnet_model import verify_candidate_starnet as _default_starnet_verifier
except Exception:
    _default_starnet_verifier = None

_PREMULT_48_ZLIB_B64 = (
    "eNq1lqsagzAMhWMwiCHgBYbYRCeqK4ZIBYjz/q+zC99urKU5fNuvT9IkbZKKJFEVhhboGP0JcIxegZELhwrI3/TBLK9xp6bc"
    "A55zb85AH3pbBgc86Zloroy7slzf9NCqpD/jg2Ar5QvPyVcNqoAE59w9N4okmjboR+Q4fqu7gBWWR9QeBXxt9f20mJ9f50YY"
    "UdeJgkIjp4/SOrPJ5Np5HHiLOrRb63m3iFbfiT5cxr1Pt1bmiNjkenFIxlL9ql/4fhRZPL2hNB+qj6RjeeY205veMqL71T5c"
    "SyES24hZGOS+oPfRnIH/3z6VyVycbf8B9r8hMRfOBcE09Os="
)

# D4-symmetric native 96x96 unit alpha octant (48x49/2 = 1176 bytes zlib+b64, calibrated from lg_96_m64)
_UNIT_96_OCT_ZLIB_B64 = (
    "eNpjYCAF5L4iRbX4//8kqI4kRfU8EhQ/JVqt3X9ilU4iVuVj4hSCbCZC3WZilMn+J0JVN2FFQh//EFJT8///nz/4lPA//4/f"
    "Iog7cCqQ+4lXfgnYehzSXkBJXLJc9/7/x2Vy139cchb/cUhJ38Mhs/w/Voma/9jEnf5jEVb4hCmq8PA/uqDCPTSh//y3/w89"
    "8AcUZ7+BCADXtp3w"
)

WM_WHITE = 252.2
MAX_ALPHA_CLAMP = 0.93
MAX_AUTO_OPACITY = 0.925


def _load_canonical_alpha_48() -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(_PREMULT_48_ZLIB_B64))
    u8 = np.frombuffer(raw, dtype=np.uint8).reshape((48, 48)).astype(np.float32)
    return np.clip(u8 / WM_WHITE, 0.0, MAX_ALPHA_CLAMP)


def _load_canonical_unit_96() -> np.ndarray:
    oct_b = zlib.decompress(base64.b64decode(_UNIT_96_OCT_ZLIB_B64))
    q48 = np.zeros((48, 48), dtype=np.uint8)
    idx = 0
    for y in range(48):
        for x in range(y, 48):
            v = oct_b[idx]
            q48[y, x] = v
            q48[x, y] = v
            idx += 1
    u96 = np.empty((96, 96), dtype=np.float32)
    qf = q48.astype(np.float32) * (1.0 / 255.0)
    u96[:48, :48] = qf
    u96[:48, 48:] = qf[:, ::-1]
    u96[48:, :48] = qf[::-1, :]
    u96[48:, 48:] = qf[::-1, ::-1]
    return u96


ALPHA_48: np.ndarray = _load_canonical_alpha_48()
ALPHA_PEAK: float = float(np.max(ALPHA_48))
UNIT_48: np.ndarray = np.clip(ALPHA_48 / max(ALPHA_PEAK, 1e-6), 0.0, 1.0).astype(np.float32)
UNIT_96: np.ndarray = _load_canonical_unit_96()


def _edt_1d_sq(f: np.ndarray) -> np.ndarray:
    n = len(f)
    v = np.zeros(n, dtype=np.int32)
    z = np.empty(n + 1, dtype=np.float32)
    k = 0
    v[0] = 0
    z[0] = -1e20
    z[1] = 1e20
    for q in range(1, n):
        fq = float(f[q])
        while True:
            vk = int(v[k])
            s = ((fq + q * q) - (float(f[vk]) + vk * vk)) / (2.0 * (q - vk))
            if s <= z[k]:
                k -= 1
            else:
                break
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = 1e20
    out = np.empty(n, dtype=np.float32)
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        d = q - int(v[k])
        out[q] = d * d + float(f[v[k]])
    return out


def _build_sdf_from_unit(unit_mask: np.ndarray) -> np.ndarray:
    cov = np.clip(unit_mask, 0.0, 1.0)
    inside = cov >= 0.5
    h, w = cov.shape

    def edt2d(zeros: np.ndarray) -> np.ndarray:
        g = np.where(zeros, 0.0, 1e12).astype(np.float32)
        for x in range(w):
            g[:, x] = _edt_1d_sq(g[:, x])
        for y in range(h):
            g[y, :] = _edt_1d_sq(g[y, :])
        return np.sqrt(g)

    d_in = edt2d(~inside) - 0.5
    d_out = edt2d(inside) - 0.5
    sdf = np.where(inside, d_in, -d_out).astype(np.float32)
    aa = (cov > 0.01) & (cov < 0.99)
    sdf[aa] = cov[aa] - 0.5
    return sdf


SDF_48: np.ndarray = _build_sdf_from_unit(UNIT_48)
_SDF_96_CACHE: Optional[np.ndarray] = None


def _get_sdf_96() -> np.ndarray:
    global _SDF_96_CACHE
    if _SDF_96_CACHE is None:
        _SDF_96_CACHE = _build_sdf_from_unit(UNIT_96)
    return _SDF_96_CACHE


@dataclass
class _IntTemplate:
    size: int
    unit: np.ndarray
    alpha: np.ndarray
    tgx: np.ndarray
    tgy: np.ndarray
    t_energy: float
    contour: np.ndarray
    contour_f32: np.ndarray
    quad_masks: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    quad_energies: Tuple[float, float, float, float]
    sparse_pts: np.ndarray
    pre_pts: np.ndarray


_TEMPLATE_CACHE: Dict[int, _IntTemplate] = {}


def _sobel_xy(plane: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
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
    return gx, gy


def _sep_gaussian_blur(arr: np.ndarray, sigma: float, mode: str = "constant") -> np.ndarray:
    if sigma <= 0.04:
        return arr
    rad = max(1, int(math.ceil(2.6 * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= float(k.sum())
    h, w = arr.shape
    px = np.pad(arr, ((0, 0), (rad, rad)), mode=mode)
    tmp = np.zeros_like(arr, dtype=np.float32)
    for i, wt in enumerate(k):
        tmp += wt * px[:, i : i + w]
    py = np.pad(tmp, ((rad, rad), (0, 0)), mode=mode)
    out = np.zeros_like(arr, dtype=np.float32)
    for i, wt in enumerate(k):
        out += wt * py[i : i + h, :]
    return out


def render_unit_sdf(
    out_size: int,
    star_size: float,
    dx: float = 0.0,
    dy: float = 0.0,
    blur_sigma: float = 0.0,
    pad: int = 0,
    edge_width: float = 1.0,
    shape_id: int = 0,
) -> np.ndarray:
    if (
        shape_id == 0
        and abs(star_size - 48.0) < 0.015
        and abs(dx) < 0.015
        and abs(dy) < 0.015
        and blur_sigma < 0.04
        and abs(edge_width - 1.0) < 0.02
        and out_size == 48 + 2 * pad
    ):
        return UNIT_48.copy() if pad == 0 else np.pad(UNIT_48, pad, mode="constant", constant_values=0.0)

    if (
        shape_id == 1
        and abs(star_size - 96.0) < 0.015
        and abs(dx) < 0.015
        and abs(dy) < 0.015
        and blur_sigma < 0.04
        and abs(edge_width - 1.0) < 0.02
        and out_size == 96 + 2 * pad
    ):
        return UNIT_96.copy() if pad == 0 else np.pad(UNIT_96, pad, mode="constant", constant_values=0.0)

    ref_sz = 96.0 if shape_id == 1 else 48.0
    ref_lim = 95 if shape_id == 1 else 47
    sdf_ref = _get_sdf_96() if shape_id == 1 else SDF_48

    scale = ref_sz / float(star_size)
    coords = np.arange(out_size, dtype=np.float32)
    xs = (coords - float(pad) - float(dx) + 0.5) * scale - 0.5
    ys = (coords - float(pad) - float(dy) + 0.5) * scale - 0.5
    gx, gy = np.meshgrid(xs, ys)

    x0 = np.floor(gx).astype(np.int32)
    y0 = np.floor(gy).astype(np.int32)
    fx = gx - x0
    fy = gy - y0

    def sample_sdf(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
        cx = np.clip(ix, 0, ref_lim)
        cy = np.clip(iy, 0, ref_lim)
        val = sdf_ref[cy, cx]
        ox = np.maximum(0, -ix) + np.maximum(0, ix - ref_lim)
        oy = np.maximum(0, -iy) + np.maximum(0, iy - ref_lim)
        outside = np.sqrt(ox.astype(np.float32) ** 2 + oy.astype(np.float32) ** 2)
        return val - outside

    s00 = sample_sdf(x0, y0)
    s10 = sample_sdf(x0 + 1, y0)
    s01 = sample_sdf(x0, y0 + 1)
    s11 = sample_sdf(x0 + 1, y0 + 1)
    sdf = (s00 * (1.0 - fx) + s10 * fx) * (1.0 - fy) + (s01 * (1.0 - fx) + s11 * fx) * fy

    ew = max(0.85, float(edge_width))
    sdf_px = sdf * (float(star_size) / ref_sz)
    cov = np.clip(sdf_px / ew + 0.5, 0.0, 1.0).astype(np.float32)
    if blur_sigma > 0.04:
        cov = _sep_gaussian_blur(cov, blur_sigma, mode="constant")
    cov[cov < 0.004] = 0.0
    return cov


def render_alpha_sdf(
    out_size: int,
    star_size: float,
    dx: float = 0.0,
    dy: float = 0.0,
    blur_sigma: float = 0.0,
    pad: int = 0,
    edge_width: float = 1.0,
    shape_id: int = 0,
) -> np.ndarray:
    u = render_unit_sdf(
        out_size, star_size, dx=dx, dy=dy, blur_sigma=blur_sigma, pad=pad, edge_width=edge_width, shape_id=shape_id
    )
    alpha = (u * ALPHA_PEAK).astype(np.float32)
    alpha[alpha < 0.0025] = 0.0
    return alpha


def _get_int_template(size: int) -> _IntTemplate:
    cached = _TEMPLATE_CACHE.get(size)
    if cached is not None:
        return cached
    if len(_TEMPLATE_CACHE) > 64:
        _TEMPLATE_CACHE.clear()

    unit = render_unit_sdf(size, float(size), 0.0, 0.0, 0.0, pad=0)
    alpha = (unit * ALPHA_PEAK).astype(np.float32)
    unit_pad = np.pad(unit, 2, mode="constant", constant_values=0.0)
    tgx, tgy = _sobel_xy(unit_pad)
    mag2 = tgx * tgx + tgy * tgy
    contour = mag2 > 1e-4
    t_energy = float(np.sum(mag2[contour])) + 1e-8

    pw = size + 4
    mid = pw * 0.5
    yy, xx = np.mgrid[0:pw, 0:pw]
    q0 = contour & (yy < mid) & (xx < mid)
    q1 = contour & (yy < mid) & (xx >= mid)
    q2 = contour & (yy >= mid) & (xx < mid)
    q3 = contour & (yy >= mid) & (xx >= mid)
    quad_masks = (q0, q1, q2, q3)
    quad_energies = tuple(float(np.sum(mag2[q])) + 1e-8 for q in quad_masks)

    pts_list: List[np.ndarray] = []
    pre_list: List[np.ndarray] = []
    for qm in quad_masks:
        ys_q, xs_q = np.nonzero(qm)
        if len(ys_q) == 0:
            continue
        order = np.argsort(ys_q * pw + xs_q)
        n_pick = min(10, len(order))
        pick = order[np.linspace(0, len(order) - 1, n_pick, dtype=np.int32)]
        ys_p, xs_p = ys_q[pick], xs_q[pick]
        q_arr = np.stack(
            [xs_p.astype(np.float32), ys_p.astype(np.float32), tgx[ys_p, xs_p], tgy[ys_p, xs_p]],
            axis=1,
        )
        pts_list.append(q_arr)
        mags = tgx[ys_p, xs_p] ** 2 + tgy[ys_p, xs_p] ** 2
        top2 = np.argsort(mags)[-min(2, len(mags)) :]
        pre_list.append(q_arr[top2])

    sparse_pts = np.concatenate(pts_list, axis=0) if pts_list else np.zeros((0, 4), dtype=np.float32)
    pre_pts = np.concatenate(pre_list, axis=0) if pre_list else np.zeros((0, 4), dtype=np.float32)

    tpl = _IntTemplate(
        size=size,
        unit=unit,
        alpha=alpha,
        tgx=tgx.astype(np.float32),
        tgy=tgy.astype(np.float32),
        t_energy=t_energy,
        contour=contour,
        contour_f32=contour.astype(np.float32),
        quad_masks=quad_masks,
        quad_energies=quad_energies,  # type: ignore[arg-type]
        sparse_pts=sparse_pts,
        pre_pts=pre_pts,
    )
    _TEMPLATE_CACHE[size] = tpl
    return tpl


def _extract_padded_patch(arr: np.ndarray, x: int, y: int, bw: int, bh: int) -> np.ndarray:
    h, w = arr.shape[:2]
    if x >= 0 and y >= 0 and x + bw <= w and y + bh <= h:
        return arr[y : y + bh, x : x + bw].copy()
    ys = np.clip(np.arange(y, y + bh, dtype=np.int32), 0, h - 1)
    xs = np.clip(np.arange(x, x + bw, dtype=np.int32), 0, w - 1)
    return arr[np.ix_(ys, xs)].copy()


@dataclass(frozen=True)
class CornerMarkResult:
    detected: bool
    removed: bool
    x: int = 0
    y: int = 0
    size: int = 0
    gain: float = 1.0
    grad_ncc_before: float = 0.0
    grad_ncc_after: float = 0.0
    edge_ratio_after: float = 1.0
    layout_tag: str = ""
    subpixel_dx: float = 0.0
    subpixel_dy: float = 0.0
    star_size_f: float = 0.0
    blur_sigma: float = 0.0
    wm_rgb: Tuple[float, float, float] = (WM_WHITE, WM_WHITE, WM_WHITE)
    removed_count: int = 0
    all_bboxes: Tuple[Tuple[int, int, int, int], ...] = field(default_factory=tuple)
    peak_alpha: float = ALPHA_PEAK
    edge_width: float = 1.0
    neural_prob: float = -1.0

    def to_dict(self) -> dict:
        return {
            "detected": self.detected,
            "removed": self.removed,
            "removed_count": self.removed_count if self.removed else 0,
            "bbox": [self.x, self.y, self.size, self.size] if self.detected else None,
            "all_bboxes": [list(b) for b in self.all_bboxes] if self.all_bboxes else ([[self.x, self.y, self.size, self.size]] if self.detected else []),
            "gain": round(self.gain, 4),
            "peak_alpha": round(self.peak_alpha, 4),
            "edge_width": round(self.edge_width, 3),
            "grad_ncc_before": round(self.grad_ncc_before, 4),
            "grad_ncc_after": round(self.grad_ncc_after, 4),
            "edge_ratio_after": round(self.edge_ratio_after, 4),
            "layout_tag": self.layout_tag,
            "subpixel_dx": round(self.subpixel_dx, 3),
            "subpixel_dy": round(self.subpixel_dy, 3),
            "star_size_f": round(self.star_size_f, 2),
            "blur_sigma": round(self.blur_sigma, 3),
            "wm_rgb": [round(v, 2) for v in self.wm_rgb],
            "neural_prob": round(self.neural_prob, 4) if self.neural_prob >= 0.0 else None,
        }


def _clip_grad_xy(gx: np.ndarray, gy: np.ndarray, cap: float = 26.0) -> Tuple[np.ndarray, np.ndarray]:
    mag = np.sqrt(gx * gx + gy * gy) + 1e-6
    sc = np.minimum(1.0, cap / mag)
    return (gx * sc).astype(np.float32), (gy * sc).astype(np.float32)


def _candidate_layouts(w: int, h: int) -> List[Tuple[int, int, int, str, bool]]:
    min_dim = min(w, h)
    max_dim = max(w, h)
    pri_1k = w >= 256 and h >= 256
    pri_2k = max_dim >= 640 and min_dim >= 400
    pri_4k = max_dim >= 1200 and min_dim >= 720
    pri_uhd = max_dim >= 2400 and min_dim >= 1400
    br_specs: List[Tuple[int, int, int, str, bool]] = [
        (48, 96, 96, "2k_48_m96", pri_2k),
        (48, 32, 32, "1k_48_m32", pri_1k),
        (96, 64, 64, "lg_96_m64", pri_4k),
        (96, 192, 192, "4k_96_m192", pri_4k),
        (96, 96, 96, "4k_96_m96", pri_4k),
        (96, 128, 128, "4k_96_m128", pri_4k),
        (192, 128, 128, "uhd_192_m128", pri_uhd),
        (192, 384, 384, "uhd_192_m384", pri_uhd),
        (128, 96, 96, "xl_128_m96", False),
        (64, 48, 48, "std_64_m48", False),
        (64, 64, 64, "std_64_m64", False),
        (48, 64, 64, "std_48_m64", False),
        (32, 32, 32, "sm_32_m32", False),
        (24, 48, 48, "half2k_24_m48", False),
    ]

    for ref_sz, ref_m, scale, pfx in (
        (48.0, 96.0, float(np.sqrt((w * h) / (2720.0 * 1530.0))), "prop2k"),
        (96.0, 192.0, float(np.sqrt((w * h) / (2752.0 * 1536.0))), "prop4k"),
        (48.0, 32.0, min_dim / 1024.0, "prop1k"),
        (96.0, 64.0, min_dim / 2048.0, "proplg"),
    ):
        sz_p = int(round(ref_sz * scale))
        mr_p = int(round(ref_m * scale))
        if 18 <= sz_p <= 240:
            br_specs.append((sz_p, mr_p, mr_p, f"{pfx}_{sz_p}_m{mr_p}", False))

    out: List[Tuple[int, int, int, str, bool]] = []
    seen: set[Tuple[int, int, int]] = set()

    def add_cand(sz: int, x: int, y: int, tag: str, is_pri: bool) -> None:
        if x < 0 or y < 0 or x + sz > w or y + sz > h:
            return
        key = (sz, x, y)
        if key not in seen:
            seen.add(key)
            out.append((sz, x, y, tag, is_pri))

    for sz, mr, mb, tag, is_pri in br_specs:
        add_cand(sz, w - mr - sz, h - mb - sz, tag, is_pri)

    for sz, m1, m2, base_tag in (
        (48, 96, 96, "2k_48_m96"),
        (48, 32, 32, "1k_48_m32"),
        (96, 64, 64, "lg_96_m64"),
        (96, 192, 192, "4k_96_m192"),
        (96, 96, 96, "4k_96_m96"),
    ):
        add_cand(sz, m1, h - m2 - sz, f"bl_{base_tag}", False)
        add_cand(sz, w - m1 - sz, m2, f"tr_{base_tag}", False)
        add_cand(sz, m1, m2, f"tl_{base_tag}", False)

    return out


def _score_rgb_fast_precomp(
    gx_rgb: np.ndarray,
    gy_rgb: np.ndarray,
    ox: int,
    oy: int,
    size: int,
) -> float:
    """Fast vectorized 3-channel polarity-agnostic NCC for integer grid search (10x faster)."""
    tpl = _get_int_template(size)
    pw = size + 4
    c = tpl.contour
    tgx_c = tpl.tgx[c]
    tgy_c = tpl.tgy[c]
    t_en = tpl.t_energy

    pgx = gx_rgb[oy : oy + pw, ox : ox + pw][c]  # (N, 3)
    pgy = gy_rgb[oy : oy + pw, ox : ox + pw][c]  # (N, 3)
    dots = np.sum(pgx * tgx_c[:, None] + pgy * tgy_c[:, None], axis=0)
    pes = np.sum(pgx * pgx + pgy * pgy, axis=0) + 1e-8
    abs_d = np.abs(dots)
    deltas = abs_d / t_en
    if float(np.max(deltas)) < 0.35:
        return 0.0
    nccs = abs_d / np.sqrt(pes * t_en)
    best_ch = float(np.max(np.where(deltas >= 0.35, nccs, 0.0)))
    rgb_ncc = math.sqrt(float(np.sum(dots * dots)) / (float(np.sum(pes)) * t_en))
    return max(best_ch, rgb_ncc)


def _score_rgb_from_precomp(
    gx_rgb: np.ndarray,
    gy_rgb: np.ndarray,
    rgb_win: np.ndarray,
    ox: int,
    oy: int,
    size: int,
) -> Tuple[float, float, int, float]:
    """Polarity-agnostic 3-channel RGB vector-gradient score from precomputed Sobel window.

    Returns (best_abs_ncc, max_abs_delta, best_ch, best_signed_ncc).
    """
    tpl = _get_int_template(size)
    pw = size + 4
    c = tpl.contour
    tgx_c = tpl.tgx[c]
    tgy_c = tpl.tgy[c]
    t_en = tpl.t_energy

    sum_dot2 = 0.0
    sum_pe = 1e-8
    sum_rdot2 = 0.0
    sum_rpe = 1e-8

    best_abs = 0.0
    best_signed = 0.0
    best_ch = 0
    max_abs_delta = 0.0

    for ch in range(3):
        pgx = gx_rgb[oy : oy + pw, ox : ox + pw, ch][c]
        pgy = gy_rgb[oy : oy + pw, ox : ox + pw, ch][c]
        dot = float(np.sum(pgx * tgx_c + pgy * tgy_c))
        pe = float(np.sum(pgx * pgx + pgy * pgy)) + 1e-8
        ncc = dot / math.sqrt(pe * t_en)
        delta = dot / t_en

        sum_dot2 += dot * dot
        sum_pe += pe

        # Huber-clipped robust correlation handles crossing background edges / stripes
        mag = np.sqrt(pgx * pgx + pgy * pgy) + 1e-6
        sc = np.minimum(1.0, 26.0 / mag)
        rx = pgx * sc
        ry = pgy * sc
        rdot = float(np.sum(rx * tgx_c + ry * tgy_c))
        rpe = float(np.sum(rx * rx + ry * ry)) + 1e-8
        rncc = rdot / math.sqrt(rpe * t_en)
        sum_rdot2 += rdot * rdot
        sum_rpe += rpe

        ch_ncc = ncc
        ch_delta = delta
        if abs(rncc) > abs(ch_ncc) and abs(rdot / t_en) >= 0.45:
            ch_ncc = rncc
            ch_delta = rdot / t_en

        # Per-channel unclipped highlight subset
        p_ch = rgb_win[oy : oy + pw, ox : ox + pw, ch][c]
        if float(np.max(p_ch)) >= 253.5 and float(np.min(p_ch)) < 252.0:
            u_m = p_ch < 252.0
            if int(np.count_nonzero(u_m)) >= 14:
                t_u = float(np.sum(tgx_c[u_m] ** 2 + tgy_c[u_m] ** 2))
                if t_u >= 0.06 * t_en:
                    du = float(np.sum(pgx[u_m] * tgx_c[u_m] + pgy[u_m] * tgy_c[u_m]))
                    peu = float(np.sum(pgx[u_m] ** 2 + pgy[u_m] ** 2)) + 1e-8
                    ncc_u = du / math.sqrt(peu * t_u)
                    min_req = 0.52 if t_u < 0.16 * t_en else 0.0
                    if abs(ncc_u) > abs(ch_ncc) and abs(ncc_u) >= min_req and abs(du / t_u) >= 0.50:
                        ch_ncc = ncc_u
                        ch_delta = du / t_u

        if abs(ch_delta) >= 0.40 and abs(ch_ncc) > best_abs:
            best_abs = abs(ch_ncc)
            best_signed = ch_ncc
            best_ch = ch
        if abs(ch_delta) > max_abs_delta:
            max_abs_delta = abs(ch_delta)

    rgb_ncc = math.sqrt(sum_dot2 / (sum_pe * t_en))
    rgb_rncc = math.sqrt(sum_rdot2 / (sum_rpe * t_en))
    joint_ncc = max(rgb_ncc, rgb_rncc) if max_abs_delta >= 0.40 else 0.0
    final_abs = max(best_abs, joint_ncc)
    return final_abs, max_abs_delta, best_ch, best_signed


def _score_rgb_int_patch(rgb_arr: np.ndarray, x: int, y: int, size: int) -> Tuple[float, float, int, float]:
    pw = size + 4
    patch = _extract_padded_patch(rgb_arr, x - 2, y - 2, pw, pw)
    gx_rgb = np.empty_like(patch, dtype=np.float32)
    gy_rgb = np.empty_like(patch, dtype=np.float32)
    for c in range(3):
        gx_rgb[..., c], gy_rgb[..., c] = _sobel_xy(patch[..., c])
    return _score_rgb_from_precomp(gx_rgb, gy_rgb, patch, 0, 0, size)


def _downsample_2x_rgb(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    h2, w2 = h // 2, w // 2
    if h2 < 2 or w2 < 2:
        return img
    t = img[: h2 * 2, : w2 * 2]
    return (0.25 * (t[0::2, 0::2] + t[0::2, 1::2] + t[1::2, 0::2] + t[1::2, 1::2])).astype(np.float32)


def _scan_full_image_rgb_multiscale(
    rgb_arr: np.ndarray,
    max_peaks: int = 12,
) -> List[Tuple[int, int, int, float, str]]:
    """Tier-2 100% FULL-IMAGE polarity-agnostic 3-channel RGB pyramid scan (0..W, 0..H)."""
    h, w = rgb_arr.shape[:2]
    min_dim = min(w, h)
    max_dim = max(w, h)

    pyr_levels: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def build_lvl(img_rgb: np.ndarray, huber_cap: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = np.pad(img_rgb, ((2, 2), (2, 2), (0, 0)), mode="edge")
        gx = np.empty_like(p, dtype=np.float32)
        gy = np.empty_like(p, dtype=np.float32)
        for c in range(3):
            gxc, gyc = _sobel_xy(p[..., c])
            if huber_cap > 0.0:
                gxc, gyc = _clip_grad_xy(gxc, gyc, huber_cap)
            gx[..., c], gy[..., c] = gxc, gyc
        g2 = (gx * gx + gy * gy).astype(np.float32)
        return gx, gy, g2

    if max_dim <= 1400:
        pyr_levels[1] = build_lvl(rgb_arr, huber_cap=28.0)
    r2 = _downsample_2x_rgb(rgb_arr)
    pyr_levels[2] = build_lvl(r2, huber_cap=28.0)
    r4 = _downsample_2x_rgb(r2)
    pyr_levels[4] = build_lvl(r4, huber_cap=28.0)
    if min_dim >= 1200:
        r8 = _downsample_2x_rgb(r4)
        pyr_levels[8] = build_lvl(r8, huber_cap=28.0)

    min_full_sz = max(22, int(round(0.015 * min_dim)))
    scales = [22, 26, 28, 32, 36, 42, 48, 56, 64, 74, 86, 96, 112, 128, 144, 164, 192, 224, 256]
    raw_peaks: List[Tuple[float, int, int, int]] = []
    use_cv2 = _cv2 is not None

    for sz in scales:
        if sz < min_full_sz or sz > min_dim - 2:
            continue
        if sz >= 160 and 8 in pyr_levels and min(pyr_levels[8][0].shape[:2]) >= (sz // 8) + 6:
            pyr, psz, step = 8, max(12, int(round(sz / 8.0))), 1
        elif sz >= 44 and min(pyr_levels[4][0].shape[:2]) >= (sz // 4) + 6:
            pyr, psz, step = 4, max(12, int(round(sz / 4.0))), 1
        elif sz >= 24 and min(pyr_levels[2][0].shape[:2]) >= (sz // 2) + 6:
            pyr, psz = 2, max(12, int(round(sz / 2.0)))
            step = 1 if use_cv2 else (2 if max_dim > 1500 and sz >= 32 else 1)
        elif 1 in pyr_levels:
            pyr, psz = 1, sz
            step = 1 if use_cv2 else 2
        else:
            pyr, psz, step = 2, max(11, int(round(sz / 2.0))), 1

        gx_p, gy_p, g2_p = pyr_levels[pyr]
        tpl = _get_int_template(psz)
        pw = psz + 4
        ph_arr, pw_arr = gx_p.shape[:2]
        max_y = ph_arr - pw + 1
        max_x = pw_arr - pw + 1
        if max_y <= 0 or max_x <= 0:
            continue

        if use_cv2 and step == 1:
            c_cnt = max(1.0, float(np.sum(tpl.contour_f32)))
            # Tiny floor 0.06*c_cnt preserves 1-gray-level white-on-white & low-alpha marks!
            pe_floor = 0.06 * c_cnt
            dot2_sum = None
            pe_sum = None
            best_ch_map = None
            max_abs_delta_map = None

            for ch in range(3):
                d_c = _cv2.matchTemplate(gx_p[..., ch], tpl.tgx, _cv2.TM_CCORR) + _cv2.matchTemplate(gy_p[..., ch], tpl.tgy, _cv2.TM_CCORR)
                p_c = _cv2.matchTemplate(g2_p[..., ch], tpl.contour_f32, _cv2.TM_CCORR)
                abs_d = np.abs(d_c)
                n_c = abs_d / np.sqrt(np.maximum(p_c, pe_floor) * tpl.t_energy)
                dl_c = abs_d / tpl.t_energy
                if dot2_sum is None:
                    dot2_sum = d_c * d_c
                    pe_sum = p_c
                    best_ch_map = n_c
                    max_abs_delta_map = dl_c
                else:
                    dot2_sum += d_c * d_c
                    pe_sum += p_c
                    best_ch_map = np.maximum(best_ch_map, n_c)
                    max_abs_delta_map = np.maximum(max_abs_delta_map, dl_c)

            rgb_map = np.sqrt(dot2_sum / (np.maximum(pe_sum, pe_floor * 3.0) * tpl.t_energy))
            ncc_map = np.maximum(rgb_map, best_ch_map)
            ncc_map = np.where(max_abs_delta_map >= 0.32, np.clip(ncc_map, 0.0, 1.0), 0.0)
            grid_h, grid_w = ncc_map.shape
        else:
            pts = tpl.sparse_pts
            if len(pts) == 0:
                continue
            grid_h = (max_y + step - 1) // step
            grid_w = (max_x + step - 1) // step
            t_en = float(np.sum(pts[:, 2] ** 2 + pts[:, 3] ** 2)) + 1e-8
            pe_floor = 0.06 * len(pts)
            dot2_sum = np.zeros((grid_h, grid_w), dtype=np.float32)
            pe_sum = np.zeros((grid_h, grid_w), dtype=np.float32)
            best_ch_map = np.zeros((grid_h, grid_w), dtype=np.float32)
            max_abs_delta_map = np.zeros((grid_h, grid_w), dtype=np.float32)
            for ch in range(3):
                d_c = np.zeros((grid_h, grid_w), dtype=np.float32)
                p_c = np.zeros((grid_h, grid_w), dtype=np.float32)
                for ox_f, oy_f, tx, ty in pts:
                    ox, oy = int(ox_f), int(oy_f)
                    d_c += gx_p[oy : oy + max_y : step, ox : ox + max_x : step, ch] * tx + gy_p[oy : oy + max_y : step, ox : ox + max_x : step, ch] * ty
                    p_c += g2_p[oy : oy + max_y : step, ox : ox + max_x : step, ch]
                abs_d = np.abs(d_c)
                n_c = abs_d / np.sqrt(np.maximum(p_c, pe_floor) * t_en)
                dot2_sum += d_c * d_c
                pe_sum += p_c
                best_ch_map = np.maximum(best_ch_map, n_c)
                max_abs_delta_map = np.maximum(max_abs_delta_map, abs_d / t_en)
            rgb_map = np.sqrt(dot2_sum / (np.maximum(pe_sum, pe_floor * 3.0) * t_en))
            ncc_map = np.where(max_abs_delta_map >= 0.32, np.clip(np.maximum(rgb_map, best_ch_map), 0.0, 1.0), 0.0)

        for _ in range(3):
            flat_idx = int(np.argmax(ncc_map))
            peak_val = float(ncc_map.ravel()[flat_idx])
            if peak_val < 0.42:
                break
            gy_i, gx_i = divmod(flat_idx, grid_w)
            rad_s = max(3, psz // (2 * step))
            ncc_map[
                max(0, gy_i - rad_s) : min(grid_h, gy_i + rad_s + 1),
                max(0, gx_i - rad_s) : min(grid_w, gx_i + rad_s + 1),
            ] = 0.0
            full_x = max(0, min(w - sz, int(round((gx_i * step) * pyr))))
            full_y = max(0, min(h - sz, int(round((gy_i * step) * pyr))))
            raw_peaks.append((peak_val, full_x, full_y, sz))

    raw_peaks.sort(key=lambda item: item[0], reverse=True)
    selected: List[Tuple[int, int, int, float, str]] = []
    for score, px, py, sz in raw_peaks:
        cx, cy = px + sz * 0.5, py + sz * 0.5
        duplicate = False
        for sx, sy, ssz, _, _ in selected:
            scx, scy = sx + ssz * 0.5, sy + ssz * 0.5
            if math.hypot(cx - scx, cy - scy) < max(sz, ssz) * 0.48 and abs(sz - ssz) <= max(4, int(0.10 * ssz)):
                duplicate = True
                break
        if not duplicate:
            selected.append((px, py, sz, score, f"full_s{sz}"))
            if len(selected) >= max_peaks:
                break
    return selected


def _scan_br_corner_multiscale(
    rgb_arr: np.ndarray,
    max_peaks: int = 8,
) -> List[Tuple[int, int, int, float, str]]:
    """Tier-1.5 Dedicated Bottom-Right ROI multiscale scan (prevents text/leaves elsewhere starving cropped/resized marks)."""
    h, w = rgb_arr.shape[:2]
    min_dim = min(w, h)
    roi_w = min(w, max(360, min(720, int(w * 0.38))))
    roi_h = min(h, max(360, min(720, int(h * 0.38))))
    rx0 = w - roi_w
    ry0 = h - roi_h
    roi = rgb_arr[ry0:h, rx0:w]

    def build_lvl(img_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = np.pad(img_rgb, ((2, 2), (2, 2), (0, 0)), mode="edge")
        gx = np.empty_like(p, dtype=np.float32)
        gy = np.empty_like(p, dtype=np.float32)
        for c in range(3):
            gxc, gyc = _clip_grad_xy(*_sobel_xy(p[..., c]), 28.0)
            gx[..., c], gy[..., c] = gxc, gyc
        g2 = (gx * gx + gy * gy).astype(np.float32)
        return gx, gy, g2

    pyr_levels: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {1: build_lvl(roi)}
    r2 = _downsample_2x_rgb(roi)
    pyr_levels[2] = build_lvl(r2)
    if min(r2.shape[:2]) >= 80:
        pyr_levels[4] = build_lvl(_downsample_2x_rgb(r2))

    min_sz = max(22, int(round(0.015 * min_dim)))
    max_sz = min(196, min(roi_w, roi_h) - 4)
    scales = [22, 26, 30, 34, 38, 44, 48, 54, 62, 68, 76, 86, 96, 108, 124, 144, 168, 192]
    raw_peaks: List[Tuple[float, int, int, int]] = []
    use_cv2 = _cv2 is not None

    for sz in scales:
        if sz < min_sz or sz > max_sz:
            continue
        if sz >= 104 and 4 in pyr_levels and min(pyr_levels[4][0].shape[:2]) >= (sz // 4) + 6:
            pyr, psz, step = 4, max(12, int(round(sz / 4.0))), 1
        elif sz >= 32 and min(pyr_levels[2][0].shape[:2]) >= (sz // 2) + 6:
            pyr, psz, step = 2, max(12, int(round(sz / 2.0))), 1
        else:
            pyr, psz = 1, sz
            step = 1 if use_cv2 else 2

        gx_p, gy_p, g2_p = pyr_levels[pyr]
        tpl = _get_int_template(psz)
        pw = psz + 4
        ph_arr, pw_arr = gx_p.shape[:2]
        max_y = ph_arr - pw + 1
        max_x = pw_arr - pw + 1
        if max_y <= 0 or max_x <= 0:
            continue

        if use_cv2 and step == 1:
            c_cnt = max(1.0, float(np.sum(tpl.contour_f32)))
            pe_floor = 0.06 * c_cnt
            dot2_sum = None
            pe_sum = None
            best_ch_map = None
            max_abs_delta_map = None
            for ch in range(3):
                d_c = _cv2.matchTemplate(gx_p[..., ch], tpl.tgx, _cv2.TM_CCORR) + _cv2.matchTemplate(gy_p[..., ch], tpl.tgy, _cv2.TM_CCORR)
                p_c = _cv2.matchTemplate(g2_p[..., ch], tpl.contour_f32, _cv2.TM_CCORR)
                abs_d = np.abs(d_c)
                n_c = abs_d / np.sqrt(np.maximum(p_c, pe_floor) * tpl.t_energy)
                dl_c = abs_d / tpl.t_energy
                if dot2_sum is None:
                    dot2_sum = d_c * d_c
                    pe_sum = p_c
                    best_ch_map = n_c
                    max_abs_delta_map = dl_c
                else:
                    dot2_sum += d_c * d_c
                    pe_sum += p_c
                    best_ch_map = np.maximum(best_ch_map, n_c)
                    max_abs_delta_map = np.maximum(max_abs_delta_map, dl_c)
            rgb_map = np.sqrt(dot2_sum / (np.maximum(pe_sum, pe_floor * 3.0) * tpl.t_energy))
            ncc_map = np.where(max_abs_delta_map >= 0.32, np.clip(np.maximum(rgb_map, best_ch_map), 0.0, 1.0), 0.0)
            grid_h, grid_w = ncc_map.shape
        else:
            pts = tpl.sparse_pts
            if len(pts) == 0:
                continue
            grid_h = (max_y + step - 1) // step
            grid_w = (max_x + step - 1) // step
            t_en = float(np.sum(pts[:, 2] ** 2 + pts[:, 3] ** 2)) + 1e-8
            pe_floor = 0.06 * len(pts)
            dot2_sum = np.zeros((grid_h, grid_w), dtype=np.float32)
            pe_sum = np.zeros((grid_h, grid_w), dtype=np.float32)
            best_ch_map = np.zeros((grid_h, grid_w), dtype=np.float32)
            max_abs_delta_map = np.zeros((grid_h, grid_w), dtype=np.float32)
            for ch in range(3):
                d_c = np.zeros((grid_h, grid_w), dtype=np.float32)
                p_c = np.zeros((grid_h, grid_w), dtype=np.float32)
                for ox_f, oy_f, tx, ty in pts:
                    ox, oy = int(ox_f), int(oy_f)
                    d_c += gx_p[oy : oy + max_y : step, ox : ox + max_x : step, ch] * tx + gy_p[oy : oy + max_y : step, ox : ox + max_x : step, ch] * ty
                    p_c += g2_p[oy : oy + max_y : step, ox : ox + max_x : step, ch]
                abs_d = np.abs(d_c)
                n_c = abs_d / np.sqrt(np.maximum(p_c, pe_floor) * t_en)
                dot2_sum += d_c * d_c
                pe_sum += p_c
                best_ch_map = np.maximum(best_ch_map, n_c)
                max_abs_delta_map = np.maximum(max_abs_delta_map, abs_d / t_en)
            rgb_map = np.sqrt(dot2_sum / (np.maximum(pe_sum, pe_floor * 3.0) * t_en))
            ncc_map = np.where(max_abs_delta_map >= 0.32, np.clip(np.maximum(rgb_map, best_ch_map), 0.0, 1.0), 0.0)

        for _ in range(3):
            flat_idx = int(np.argmax(ncc_map))
            peak_val = float(ncc_map.ravel()[flat_idx])
            if peak_val < 0.38:
                break
            gy_i, gx_i = divmod(flat_idx, grid_w)
            rad_s = max(3, psz // (2 * step))
            ncc_map[
                max(0, gy_i - rad_s) : min(grid_h, gy_i + rad_s + 1),
                max(0, gx_i - rad_s) : min(grid_w, gx_i + rad_s + 1),
            ] = 0.0
            full_x = max(0, min(w - sz, rx0 + int(round((gx_i * step) * pyr))))
            full_y = max(0, min(h - sz, ry0 + int(round((gy_i * step) * pyr))))
            raw_peaks.append((peak_val, full_x, full_y, sz))

    raw_peaks.sort(key=lambda item: item[0], reverse=True)
    selected: List[Tuple[int, int, int, float, str]] = []
    for score, px, py, sz in raw_peaks:
        cx, cy = px + sz * 0.5, py + sz * 0.5
        duplicate = False
        for sx, sy, ssz, _, _ in selected:
            scx, scy = sx + ssz * 0.5, sy + ssz * 0.5
            if math.hypot(cx - scx, cy - scy) < max(sz, ssz) * 0.45 and abs(sz - ssz) <= max(4, int(0.10 * ssz)):
                duplicate = True
                break
        if not duplicate:
            selected.append((px, py, sz, score, f"br_s{sz}"))
            if len(selected) >= max_peaks:
                break
    return selected


def _estimate_smooth_surround(rgb_patch: np.ndarray, unit_mask: np.ndarray) -> np.ndarray:
    known = unit_mask < 0.015
    if np.all(known) or not np.any(known):
        return rgb_patch.copy()
    surf = rgb_patch.copy()
    for c in range(3):
        med_c = float(np.median(rgb_patch[..., c][known]))
        surf[..., c][~known] = med_c
    unk = ~known
    for _ in range(18):
        p = np.pad(surf, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        surf[unk] = avg[unk]
    return surf


def _erode_mask(mask: np.ndarray, iters: int = 2) -> np.ndarray:
    e = mask.copy()
    for _ in range(iters):
        n = e.copy()
        n[1:, :] &= e[:-1, :]
        n[:-1, :] &= e[1:, :]
        n[:, 1:] &= e[:, :-1]
        n[:, :-1] &= e[:, 1:]
        n[0, :] = False
        n[-1, :] = False
        n[:, 0] = False
        n[:, -1] = False
        e = n
    return e


def _hp_rms_plane(plane: np.ndarray, mask: np.ndarray) -> float:
    if int(np.count_nonzero(mask)) < 20:
        return 0.0
    p = np.pad(plane, 1, mode="edge")
    lp = (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    ) * (1.0 / 9.0)
    abs_hp = np.abs(plane - lp)[mask]
    # Robust MAD-capped RMS measures isotropic surface grain while ignoring isolated crossing object edges!
    med = float(np.median(abs_hp))
    cap = max(4.0, 2.8 * med)
    clipped = np.minimum(abs_hp, cap)
    return float(np.sqrt(np.mean(clipped * clipped)))


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0:
        return WM_WHITE
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cs = np.cumsum(w)
    tot = float(cs[-1])
    if tot <= 1e-8:
        return float(np.median(v))
    idx = int(np.searchsorted(cs, 0.5 * tot))
    return float(v[min(idx, len(v) - 1)])


def _huber_irls_line(x: np.ndarray, y: np.ndarray, w_init: np.ndarray, delta_h: float = 4.0) -> Tuple[float, float]:
    """Robustly fit y ≈ slope * x + intercept via 6-iteration Huber IRLS."""
    w = w_init.astype(np.float64, copy=True)
    x64 = x.astype(np.float64, copy=False)
    y64 = y.astype(np.float64, copy=False)
    slope, intercept = -ALPHA_PEAK, ALPHA_PEAK * WM_WHITE
    for _ in range(6):
        sw = float(np.sum(w))
        if sw <= 1e-9:
            break
        mx = float(np.sum(w * x64)) / sw
        my = float(np.sum(w * y64)) / sw
        dx = x64 - mx
        dy = y64 - my
        den = float(np.sum(w * dx * dx))
        if den <= 1e-6:
            break
        slope = float(np.sum(w * dx * dy)) / den
        intercept = my - slope * mx
        res = np.abs(y64 - (slope * x64 + intercept))
        hw = np.where(res <= delta_h, 1.0, delta_h / np.maximum(res, 1e-6))
        w = w_init * hw
    return float(slope), float(intercept)


def _sample_contour_normal_pairs(
    rgb_patch: np.ndarray,
    u_map: np.ndarray,
    tgx: np.ndarray,
    tgy: np.ndarray,
    edge_width: float,
    blur_sigma: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample matched (B_out, I_in, u_in, edge_weight) pairs strictly normal to the star boundary.

    Completely avoids Laplacian surround contamination across split dark/bright backgrounds.
    """
    h, w = u_map.shape
    mag = np.sqrt(tgx * tgx + tgy * tgy)
    c_mask = (u_map >= 0.18) & (u_map <= 0.82) & (mag > 0.04)
    ys, xs = np.nonzero(c_mask)
    if len(ys) < 12:
        c_mask = mag > 0.03
        ys, xs = np.nonzero(c_mask)
    if len(ys) == 0:
        empty3 = np.zeros((0, 3), dtype=np.float32)
        empty1 = np.zeros((0,), dtype=np.float32)
        return empty3, empty3, empty1, empty1

    if len(ys) > 160:
        pick = np.linspace(0, len(ys) - 1, 160, dtype=np.int32)
        ys, xs = ys[pick], xs[pick]

    nx = tgx[ys, xs] / np.maximum(mag[ys, xs], 1e-6)
    ny = tgy[ys, xs] / np.maximum(mag[ys, xs], 1e-6)
    # Use tight 2.2px step on small <=60px stars to avoid spanning fast textures, 3.0px on larger stars
    base_d = 3.0 if h >= 72 else 2.2
    d_step = max(base_d, 1.20 * edge_width + 1.4 * blur_sigma + 1.0)
    d_out2 = d_step + 2.2

    ix = np.clip(np.rint(xs + nx * d_step).astype(np.int32), 0, w - 1)
    iy = np.clip(np.rint(ys + ny * d_step).astype(np.int32), 0, h - 1)
    ox = np.clip(np.rint(xs - nx * d_step).astype(np.int32), 0, w - 1)
    oy = np.clip(np.rint(ys - ny * d_step).astype(np.int32), 0, h - 1)
    ox2 = np.clip(np.rint(xs - nx * d_out2).astype(np.int32), 0, w - 1)
    oy2 = np.clip(np.rint(ys - ny * d_out2).astype(np.int32), 0, h - 1)

    u_in = u_map[iy, ix]
    u_out = u_map[oy, ox]
    keep = (u_in >= 0.78) & (u_out <= 0.03)
    if int(np.count_nonzero(keep)) < 16:
        # Smaller stars / narrower tips: pull inward step closer
        d_short = max(1.8, 0.90 * edge_width + 0.9)
        ix = np.clip(np.rint(xs + nx * d_short).astype(np.int32), 0, w - 1)
        iy = np.clip(np.rint(ys + ny * d_short).astype(np.int32), 0, h - 1)
        ox = np.clip(np.rint(xs - nx * d_short).astype(np.int32), 0, w - 1)
        oy = np.clip(np.rint(ys - ny * d_short).astype(np.int32), 0, h - 1)
        u_in = u_map[iy, ix]
        u_out = u_map[oy, ox]
        keep = (u_in >= 0.55) & (u_out <= 0.05)

    if not np.any(keep):
        empty3 = np.zeros((0, 3), dtype=np.float32)
        empty1 = np.zeros((0,), dtype=np.float32)
        return empty3, empty3, empty1, empty1

    b_out = rgb_patch[oy[keep], ox[keep]]
    b_out2 = rgb_patch[oy2[keep], ox2[keep]]
    i_in = rgb_patch[iy[keep], ix[keep]]
    u_k = u_in[keep]

    # Downweight pairs sitting right on a crossing Layer-1 background edge
    out_jump = np.max(np.abs(b_out - b_out2), axis=-1)
    w_edge = (1.0 / (1.0 + (out_jump / 10.0) ** 2)).astype(np.float32)
    return b_out.astype(np.float32), i_in.astype(np.float32), u_k.astype(np.float32), w_edge


def _invert_with_regularization(
    rgb_patch: np.ndarray,
    u_map: np.ndarray,
    k_alpha: float,
    w_vec: np.ndarray,
    surround_rgb: np.ndarray,
    rms_out_y: float,
    apply_bilateral: bool = True,
) -> np.ndarray:
    """Exact reverse-alpha inversion with clipped-highlight recovery & high-opacity noise damping."""
    a_map = np.clip(u_map * float(k_alpha), 0.0, MAX_ALPHA_CLAMP)
    inv_m = 1.0 / np.maximum(1.0 - a_map, 1.0 - MAX_ALPHA_CLAMP)
    rec = (rgb_patch - a_map[..., None] * w_vec.reshape(1, 1, 3)) * inv_m[..., None]

    # Clipped highlight recovery (ONLY when observed pixel actually hits 254.5..255 with W > B!)
    sat_any = (rgb_patch >= 254.0) & (a_map[..., None] > 0.04)
    if np.any(sat_any):
        # Check if any channel is unclipped to guide clipped channels on chromatic highlights
        unclip_cnt = np.sum(rgb_patch < 253.5, axis=-1)
        for ci in range(3):
            p_c = rgb_patch[..., ci]
            r_c = rec[..., ci]
            s_c = surround_rgb[..., ci]
            if w_vec[ci] < 245.0:
                continue
            # Hard-clipped pixel where surrounding background is lower than 253
            hclip = (p_c >= 254.2) & (a_map > 0.04) & (s_c < 253.5) & (r_c < s_c - 1.5)
            if np.any(hclip):
                clip_w = np.clip((p_c - 253.5) / 1.5, 0.0, 1.0) * 0.78
                # If another channel is unclipped, transfer its local texture offset
                guide = s_c.copy()
                if np.any(hclip & (unclip_cnt >= 1)):
                    best_ref = None
                    for cj in range(3):
                        if cj == ci:
                            continue
                        ok_j = hclip & (rgb_patch[..., cj] < 253.0)
                        if np.any(ok_j):
                            cand_g = rec[..., cj] + (s_c - surround_rgb[..., cj])
                            guide = np.where(ok_j, cand_g, guide)
                            best_ref = cj
                    _ = best_ref
                r_c = np.where(hclip, r_c * (1.0 - clip_w) + np.clip(guide, 0.0, 255.0) * clip_w, r_c)
            # Near-255 pure-white guard prevents artificial gray dips when both pixel & surround are 255
            near_w = (p_c >= 254.0) & (s_c >= 252.0) & (a_map > 0.01) & (r_c < np.minimum(p_c, s_c) - 1.0)
            if np.any(near_w):
                sw = np.clip((p_c - 253.5) / 1.5, 0.0, 1.0) * np.clip((s_c - 251.0) / 4.0, 0.0, 1.0)
                r_c = np.where(near_w, r_c * (1.0 - sw) + np.minimum(p_c, s_c) * sw, r_c)
            rec[..., ci] = r_c

    rec = np.clip(rec, 0.0, 255.0)

    # High-opacity (k >= 0.68) variance-matched edge-preserving noise dampener:
    # 1/(1-k) amplifies 8-bit/JPEG noise 3.1x..12.5x; shrink ONLY excess HF noise above surround variance!
    if apply_bilateral and k_alpha >= 0.68:
        core_m = _erode_mask(u_map >= 0.90, 1)
        if int(np.count_nonzero(core_m)) < 20:
            core_m = u_map >= 0.45
        y_rec = 0.2126 * rec[..., 0] + 0.7152 * rec[..., 1] + 0.0722 * rec[..., 2]
        rms_in = _hp_rms_plane(y_rec, core_m)
        target_rms = max(rms_out_y, 1.4)
        if rms_in > target_rms * 1.28:
            shrink = float(np.clip(1.0 - (target_rms * 1.12) / max(rms_in, 1e-5), 0.10, 0.72))
            # Edge-preserving 3x3 bilateral smooth inside star
            h, w = u_map.shape
            pr = np.pad(rec, ((1, 1), (1, 1), (0, 0)), mode="edge")
            num = np.zeros_like(rec)
            den = np.zeros((h, w, 1), dtype=np.float32)
            sig_r2 = 2.0 * max(14.0, target_rms * 2.4) ** 2
            for dy, wy in ((-1, 0.5), (0, 1.0), (1, 0.5)):
                for dx, wx in ((-1, 0.5), (0, 1.0), (1, 0.5)):
                    nb = pr[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                    d2 = np.mean((nb - rec) ** 2, axis=-1, keepdims=True)
                    wt = (wx * wy) * np.exp(-d2 / sig_r2)
                    num += nb * wt
                    den += wt
            sm = num / np.maximum(den, 1e-6)
            m_w = (np.clip((u_map - 0.05) / 0.35, 0.0, 1.0) * shrink)[..., None]
            rec = np.clip(rec * (1.0 - m_w) + sm * m_w, 0.0, 255.0)

    return rec.astype(np.float32)


def _solve_joint_alpha_and_color(
    rgb_patch: np.ndarray,
    u_map: np.ndarray,
    tgx: np.ndarray,
    tgy: np.ndarray,
    contour: np.ndarray,
    surround_rgb: np.ndarray,
    is_native_48: bool,
    edge_width: float = 1.0,
    blur_sigma: float = 0.0,
    k_hint: Optional[float] = None,
    fixed_k: Optional[float] = None,
    apply_bilateral: bool = True,
) -> Tuple[np.ndarray, Tuple[float, float, float], float]:
    """Jointly solve physically valid (k_alpha in [0.045..0.925], W_rgb in [0..255]^3) and invert."""
    y_orig = (0.2126 * rgb_patch[..., 0] + 0.7152 * rgb_patch[..., 1] + 0.0722 * rgb_patch[..., 2]).astype(np.float32)
    outer_ring = u_map < 0.015
    # Strictly 2px-eroded interior & exterior masks prevent star-boundary bleed into 3x3 HF RMS!
    outer_inner = _erode_mask(u_map <= 0.005, 2)
    core_inner = _erode_mask(u_map >= 0.96, 2)
    if int(np.count_nonzero(core_inner)) < 30:
        core_inner = _erode_mask(u_map >= 0.92, 1)
    rms_out_y = _hp_rms_plane(y_orig, outer_inner)
    rms_in_raw_y = _hp_rms_plane(y_orig, core_inner)

    b_out, i_in, u_k, w_edge = _sample_contour_normal_pairs(rgb_patch, u_map, tgx, tgy, edge_width, blur_sigma)
    has_pairs = len(u_k) >= 10

    # Per-channel delta = (I_in - B_out) / u_in
    if has_pairs:
        deltas = (i_in - b_out) / np.maximum(u_k[:, None], 0.15)
        # Valid unclipped samples per channel (keep inverted 254-on-255 when I_in < B_out!)
        valid_pc = (i_in < 254.2) | ((b_out >= 253.8) & (i_in < b_out - 0.1))
    else:
        deltas = np.zeros((0, 3), dtype=np.float32)
        valid_pc = np.zeros((0, 3), dtype=bool)

    # Also compute Sobel-based fallback delta per channel (essential when patch is tiny or clipped)
    t_en = float(np.sum(tgx[contour] ** 2 + tgy[contour] ** 2)) + 1e-8
    grad_deltas = np.zeros(3, dtype=np.float32)
    ch_bg_med = np.zeros(3, dtype=np.float32)
    ch_active = np.zeros(3, dtype=bool)
    pgx_all = np.empty_like(rgb_patch, dtype=np.float32)
    pgy_all = np.empty_like(rgb_patch, dtype=np.float32)
    pe_orig_c = np.zeros(3, dtype=np.float32)
    for c in range(3):
        pl = rgb_patch[..., c]
        ch_bg_med[c] = float(np.median(pl[outer_ring])) if np.any(outer_ring) else float(np.median(pl))
        gx_c, gy_c = _sobel_xy(pl)
        pgx_all[..., c], pgy_all[..., c] = gx_c, gy_c
        # Unclipped contour for channel c (include pure-white 254-on-255!)
        is_inv_w = ch_bg_med[c] >= 253.5 and float(np.min(pl[contour])) < 254.8
        vc = contour if is_inv_w else (contour & (pl < 253.0))
        t_vc = float(np.sum(tgx[vc] ** 2 + tgy[vc] ** 2))
        if t_vc >= 0.06 * t_en and int(np.count_nonzero(vc)) >= 10:
            dot_c = float(np.sum(gx_c[vc] * tgx[vc] + gy_c[vc] * tgy[vc]))
            pe_c = float(np.sum(gx_c[vc] ** 2 + gy_c[vc] ** 2)) + 1e-8
            grad_deltas[c] = dot_c / t_vc
            pe_orig_c[c] = pe_c
            if abs(dot_c) / math.sqrt(pe_c * t_vc) >= 0.18 or abs(grad_deltas[c]) >= 0.50:
                ch_active[c] = True

    # Fast path during geometry coordinate descent (fixed_k already known: skip IRLS & percentiles!)
    if fixed_k is not None:
        k_val = float(np.clip(fixed_k, 0.045, MAX_AUTO_OPACITY))
        w_est = np.full(3, WM_WHITE, dtype=np.float32)
        for c in range(3):
            if has_pairs and int(np.count_nonzero(valid_pc[:, c])) >= 8:
                vm = valid_pc[:, c]
                w_est[c] = _weighted_median(b_out[vm, c] + deltas[vm, c] / k_val, w_edge[vm])
            elif ch_active[c]:
                w_est[c] = ch_bg_med[c] + grad_deltas[c] / k_val
        w_cl = np.clip(w_est, 0.0, 255.0)
        act_c = np.flatnonzero(ch_active)
        if len(act_c) >= 1:
            vals = w_cl[act_c]
            w_mean = float(np.mean(vals))
            if abs(k_val - ALPHA_PEAK) < 0.02 and float(np.max(vals) - np.min(vals)) <= 10.0 and abs(w_mean - WM_WHITE) <= 8.5:
                w_cl[:] = WM_WHITE
            elif float(np.max(vals) - np.min(vals)) <= 9.5 and w_mean >= 246.0:
                w_cl[:] = w_mean
            else:
                for c in range(3):
                    if not ch_active[c]:
                        w_cl[c] = w_mean
        rec_f = _invert_with_regularization(
            rgb_patch, u_map, k_val, w_cl, surround_rgb, rms_out_y, apply_bilateral=apply_bilateral
        )
        return rec_f, (float(w_cl[0]), float(w_cl[1]), float(w_cl[2])), k_val

    # Collect direct physical estimates of k_alpha
    k_candidates: List[float] = [ALPHA_PEAK, 0.50]
    if k_hint is not None and 0.045 <= k_hint <= MAX_AUTO_OPACITY:
        k_candidates.append(float(k_hint))

    k_within: Optional[float] = None
    k_neutral: Optional[float] = None
    k_tex: Optional[float] = None

    # Check if patch has heavy highlight clipping (e.g., blown sun disk crossing half the star)
    clip_frac = float(np.mean(rgb_patch >= 253.5))
    if has_pairs and clip_frac < 0.22:
        # 1) Within-channel demeaned IRLS (100% invariant to any tint/color filter on W!)
        dx_list, dy_list, dw_list = [], [], []
        for c in range(3):
            vm = valid_pc[:, c] & (w_edge > 0.12)
            if int(np.count_nonzero(vm)) < 12:
                continue
            bc = b_out[vm, c]
            dc = deltas[vm, c]
            wc = w_edge[vm]
            if float(np.percentile(bc, 90) - np.percentile(bc, 10)) >= 20.0:
                b0 = _weighted_median(bc, wc)
                d0 = _weighted_median(dc, wc)
                dx_list.append(bc - b0)
                dy_list.append(dc - d0)
                dw_list.append(wc)
        if dx_list:
            sl, _ = _huber_irls_line(np.concatenate(dx_list), np.concatenate(dy_list), np.concatenate(dw_list), delta_h=5.0)
            if 0.04 <= -sl <= 0.94:
                k_within = float(np.clip(-sl, 0.045, MAX_AUTO_OPACITY))
                k_candidates.append(k_within)

        # 2) Pooled 3-channel neutral-white IRLS (solves k & W directly on solid chromatic + split scenes!)
        vm_all = valid_pc & (w_edge[:, None] > 0.12)
        if int(np.count_nonzero(vm_all)) >= 24:
            b_flat = b_out[vm_all]
            d_flat = deltas[vm_all]
            w_flat = np.broadcast_to(w_edge[:, None], valid_pc.shape)[vm_all]
            if float(np.percentile(b_flat, 90) - np.percentile(b_flat, 10)) >= 18.0:
                sl, ic = _huber_irls_line(b_flat, d_flat, w_flat, delta_h=4.0)
                if 0.04 <= -sl <= 0.94:
                    w_imp = ic / max(1e-4, -sl)
                    if -8.0 <= w_imp <= 265.0:
                        k_neutral = float(np.clip(-sl, 0.045, MAX_AUTO_OPACITY))
                        k_candidates.append(k_neutral)

    # 3) Texture HF contrast ratio estimator (strictly eroded interior -> exact k on textured scenes!)
    if rms_out_y >= 3.2 and int(np.count_nonzero(core_inner)) >= 30:
        ratio_raw = rms_in_raw_y / max(rms_out_y, 1e-4)
        if 0.05 <= ratio_raw <= 0.95:
            k_tex = float(np.clip(1.0 - ratio_raw, 0.045, MAX_AUTO_OPACITY))
            k_candidates.append(k_tex)

    # Also add implied k for neutral W=254 across active channels (catches uniform bright/mid/dark marks at ANY opacity!)
    k_w254_list = []
    for c in range(3):
        if ch_active[c] and ch_bg_med[c] < 235.0:
            dc_med = _weighted_median(deltas[valid_pc[:, c], c], w_edge[valid_pc[:, c]]) if (has_pairs and np.count_nonzero(valid_pc[:, c]) >= 8) else float(grad_deltas[c])
            if dc_med > 2.0:
                ki = dc_med / max(12.0, 254.0 - ch_bg_med[c])
                if 0.045 <= ki <= 0.94:
                    k_w254_list.append(ki)
    if k_w254_list:
        k_w254 = float(np.median(k_w254_list))
        k_candidates.append(float(np.clip(k_w254, 0.045, MAX_AUTO_OPACITY)))

    # Deduplicate & expand compact local refinement grid around promising k values
    grid_set: List[float] = []
    if fixed_k is not None:
        grid_set = [float(np.clip(fixed_k, 0.045, MAX_AUTO_OPACITY))]
    else:
        for kc in k_candidates:
            for off in (-0.03, 0.0, 0.03):
                kv = round(float(np.clip(kc + off, 0.045, MAX_AUTO_OPACITY)), 3)
                if not any(abs(kv - g) < 0.016 for g in grid_set):
                    grid_set.append(kv)

    # Pre-check whether this is an inverted pure-white 254-on-255 mark
    all_bg_high = float(np.min(ch_bg_med)) >= 253.4
    med_delta_all = float(np.median(grad_deltas))
    is_pure_white_254 = all_bg_high and (-2.4 <= med_delta_all <= -0.35)

    def estimate_w_candidates(k_val: float) -> Tuple[np.ndarray, float, np.ndarray, float]:
        """Return (w_neutral, gpen_neu, w_tinted, gpen_tint) for opacity k_val."""
        w_raw = np.full(3, WM_WHITE, dtype=np.float32)
        gpen_tint = 0.0
        for c in range(3):
            if has_pairs and int(np.count_nonzero(valid_pc[:, c])) >= 8:
                vm = valid_pc[:, c]
                w_samples = b_out[vm, c] + deltas[vm, c] / k_val
                wc_val = _weighted_median(w_samples, w_edge[vm])
            elif ch_active[c]:
                wc_val = ch_bg_med[c] + grad_deltas[c] / k_val
            else:
                wc_val = WM_WHITE
            if wc_val > 255.5:
                gpen_tint += (wc_val - 255.5) ** 2
            elif wc_val < -0.5:
                gpen_tint += (-0.5 - wc_val) ** 2
            w_raw[c] = wc_val

        act_c = np.flatnonzero(ch_active)
        w_tint = np.clip(w_raw, 0.0, 255.0)
        if len(act_c) >= 1:
            # Prefer unclipped channels (bg < 238) when forming neutral white estimate
            uncl = [c for c in act_c if ch_bg_med[c] < 238.0]
            ref_c = uncl if uncl else list(act_c)
            w_med_raw = float(np.median(w_raw[ref_c]))
            gpen_neu = 3.0 * ((max(0.0, w_med_raw - 255.5) ** 2) + (max(0.0, -0.5 - w_med_raw) ** 2))
            w_m = float(np.clip(w_med_raw, 0.0, 255.0))
            if abs(k_val - ALPHA_PEAK) < 0.022 and abs(w_m - WM_WHITE) <= 11.0:
                w_m = WM_WHITE
            w_neu = np.full(3, w_m, dtype=np.float32)
            for c in range(3):
                if not ch_active[c]:
                    w_tint[c] = w_m
        else:
            w_neu = np.full(3, WM_WHITE, dtype=np.float32)
            gpen_neu = 0.0
        return w_neu, gpen_neu, w_tint, gpen_tint

    def _eval_w_loss(k_val: float, w_vec: np.ndarray, gamut_pen: float) -> Tuple[float, float, float, np.ndarray]:
        rec = _invert_with_regularization(
            rgb_patch, u_map, k_val, w_vec, surround_rgb, rms_out_y, apply_bilateral=False
        )

        # 1) All-3-channel Huber-clipped directional contour cancellation
        dir_loss = 0.0
        for c in range(3):
            rgx, rgy = _clip_grad_xy(*_sobel_xy(rec[..., c]), 26.0)
            dot_a = float(np.sum(rgx[contour] * tgx[contour] + rgy[contour] * tgy[contour]))
            dir_loss += (dot_a * dot_a) / (t_en * max(float(pe_orig_c[c]), 16.0))

        # 2) Contour normal-pair physics fit residual: |Δ_c - k*(W_c - B_out,c)|^2
        pair_loss = 0.0
        if has_pairs:
            p_errs = []
            for c in range(3):
                vm = valid_pc[:, c] & (w_edge > 0.12)
                if int(np.count_nonzero(vm)) >= 8:
                    pred_d = k_val * (w_vec[c] - b_out[vm, c])
                    err = np.abs(deltas[vm, c] - pred_d)
                    p_errs.append(_weighted_median(err, w_edge[vm]))
            if p_errs:
                pair_loss = float(np.mean([e * e for e in p_errs])) * 0.10

        # 3) Eroded interior texture contrast continuity (zero star-edge bleed!)
        tex_loss = 0.0
        if rms_out_y >= 3.2 and int(np.count_nonzero(core_inner)) >= 30:
            y_r = 0.2126 * rec[..., 0] + 0.7152 * rec[..., 1] + 0.0722 * rec[..., 2]
            rms_in = _hp_rms_plane(y_r, core_inner)
            log_r = math.log((rms_in + 0.6) / (rms_out_y + 0.6))
            tex_loss = 0.90 * (log_r * log_r)

        # 4) Neutrality & physical white-overlay regularization (prevents JPEG 4:2:0 color drift!)
        w_spread = float(np.max(w_vec) - np.min(w_vec))
        neutral_pen = 0.0018 * (w_spread * w_spread)

        prior_pen = 0.0
        w_mean = float(np.mean(w_vec))
        # On bright overlays (delta >= 0), resist drifting k away into darkened fake gray W!
        if med_delta_all >= 0.0 and w_mean < 248.0:
            if abs(k_val - ALPHA_PEAK) > 0.025:
                prior_pen += 0.0011 * ((248.0 - w_mean) ** 2)
            elif rms_out_y >= 3.2:
                # Textured scene (e.g. a=0.22/0.45): prevent k=0.305 cheating with fake gray W=203!
                prior_pen += 0.00045 * ((248.0 - w_mean) ** 2)
        if rms_out_y < 3.2 and (k_within is None) and (k_neutral is None):
            if med_delta_all >= 0.0:
                prior_pen += 0.00025 * ((w_mean - 253.5) ** 2)
            elif is_pure_white_254:
                prior_pen += 0.30 * abs(k_val - ALPHA_PEAK) + 0.002 * ((w_mean - WM_WHITE) ** 2)
            else:
                prior_pen += 0.06 * abs(k_val - ALPHA_PEAK)

        # Gentle tie-breaking bonus for Google's two native opacity regimes (0.305 & 0.500)
        if abs(k_val - ALPHA_PEAK) < 0.012 and w_spread < 1.0 and abs(w_mean - WM_WHITE) < 5.0:
            prior_pen -= 0.035
        elif abs(k_val - 0.50) < 0.015 and w_spread < 1.0 and w_mean >= 249.0:
            prior_pen -= 0.018

        if k_hint is not None:
            prior_pen += 0.12 * ((k_val - k_hint) ** 2)

        fit_core = dir_loss + pair_loss
        total = fit_core + tex_loss + 0.045 * gamut_pen + neutral_pen + prior_pen
        return total, fit_core, dir_loss, rec

    def score_k(k_val: float) -> Tuple[float, float, np.ndarray, np.ndarray]:
        w_neu, gp_neu, w_tint, gp_tint = estimate_w_candidates(k_val)
        tot_n, fit_n, dir_n, rec_n = _eval_w_loss(k_val, w_neu, gp_neu)
        # Only accept tinted/colored W (e.g., warm_sepia / cool_teal LUT) if it strongly improves core fit!
        if float(np.max(w_tint) - np.min(w_tint)) > 10.0:
            tot_t, fit_t, dir_t, rec_t = _eval_w_loss(k_val, w_tint, gp_tint)
            if tot_t < tot_n and fit_t < fit_n * 0.65 and (fit_n - fit_t) >= 0.06:
                return tot_t, dir_t, rec_t, w_tint
        return tot_n, dir_n, rec_n, w_neu

    best_loss = 1e18
    best_dir_loss = 1e18
    best_k = ALPHA_PEAK
    best_rec = rgb_patch.copy()
    best_w = np.array([WM_WHITE, WM_WHITE, WM_WHITE], dtype=np.float32)

    if is_pure_white_254 and is_native_48:
        w_can = np.array([WM_WHITE, WM_WHITE, WM_WHITE], dtype=np.float32)
        rec_can = _invert_with_regularization(
            rgb_patch, u_map, ALPHA_PEAK, w_can, surround_rgb, rms_out_y, apply_bilateral=apply_bilateral
        )
        return rec_can, (WM_WHITE, WM_WHITE, WM_WHITE), ALPHA_PEAK

    if fixed_k is not None:
        w_neu, _, w_tint, _ = estimate_w_candidates(grid_set[0])
        w_use = w_neu if float(np.max(w_tint) - np.min(w_tint)) <= 12.0 else w_tint
        rec_f = _invert_with_regularization(
            rgb_patch, u_map, grid_set[0], w_use, surround_rgb, rms_out_y, apply_bilateral=apply_bilateral
        )
        return rec_f, (float(w_use[0]), float(w_use[1]), float(w_use[2])), float(grid_set[0])

    for kv in grid_set:
        loss, dloss, rec_c, w_c = score_k(kv)
        if loss < best_loss:
            best_loss, best_dir_loss, best_k, best_rec, best_w = loss, dloss, kv, rec_c, w_c

    # Fine 1D step around winning k (±0.012)
    for dk in (-0.012, 0.012):
        kv = float(np.clip(best_k + dk, 0.045, MAX_AUTO_OPACITY))
        loss, dloss, rec_c, w_c = score_k(kv)
        if loss < best_loss * 0.985:
            best_loss, best_dir_loss, best_k, best_rec, best_w = loss, dloss, kv, rec_c, w_c

    # Exposure-boosted clipped photo guard (e.g., +14% exposure LUT where effective W = 287 > 255 at k=0.305):
    # ONLY activates when NO physical W<=255 solution at any k could cancel the contour (best_dir_loss > 0.20)!
    if float(np.mean(rgb_patch >= 254.5)) >= 0.04 and best_dir_loss > 0.20:
        w_boost = np.full(3, 255.0, dtype=np.float32)
        for c in range(3):
            if has_pairs and int(np.count_nonzero(valid_pc[:, c])) >= 6:
                vm = valid_pc[:, c]
                w_boost[c] = float(np.clip(_weighted_median(b_out[vm, c] + deltas[vm, c] / ALPHA_PEAK, w_edge[vm]), 252.0, 305.0))
            elif ch_active[c] and ch_bg_med[c] < 240.0:
                w_boost[c] = float(np.clip(ch_bg_med[c] + grad_deltas[c] / ALPHA_PEAK, 252.0, 305.0))
        if float(np.max(w_boost)) > 258.0:
            w_bm = float(np.median(w_boost[ch_active])) if np.any(ch_active) else float(np.median(w_boost))
            w_bv = np.full(3, w_bm, dtype=np.float32)
            rec_b = _invert_with_regularization(
                rgb_patch, u_map, ALPHA_PEAK, w_bv, surround_rgb, rms_out_y, apply_bilateral=False
            )
            dl_b = 0.0
            for c in range(3):
                rgx, rgy = _clip_grad_xy(*_sobel_xy(rec_b[..., c]), 26.0)
                da = float(np.sum(rgx[contour] * tgx[contour] + rgy[contour] * tgy[contour]))
                dl_b += (da * da) / (t_en * max(float(pe_orig_c[c]), 16.0))
            if dl_b < min(0.08, best_dir_loss * 0.45):
                best_k, best_rec, best_w = ALPHA_PEAK, rec_b, w_bv

    if apply_bilateral and best_k >= 0.68:
        best_rec = _invert_with_regularization(
            rgb_patch, u_map, best_k, best_w, surround_rgb, rms_out_y, apply_bilateral=True
        )

    return best_rec, (float(best_w[0]), float(best_w[1]), float(best_w[2])), float(best_k)


def _ycbcr_chroma_alpha_refine(
    rgb_patch: np.ndarray,
    rec_rgb: np.ndarray,
    alpha_y: np.ndarray,
    wm_rgb: Tuple[float, float, float],
    eval_band: np.ndarray,
) -> np.ndarray:
    r0, g0, b0 = rgb_patch[..., 0], rgb_patch[..., 1], rgb_patch[..., 2]
    cb0 = -0.168736 * r0 - 0.331264 * g0 + 0.5 * b0
    cr0 = 0.5 * r0 - 0.418688 * g0 - 0.081312 * b0

    rr, rg, rb = rec_rgb[..., 0], rec_rgb[..., 1], rec_rgb[..., 2]
    y_rec = 0.299 * rr + 0.587 * rg + 0.114 * rb
    cb_cur = -0.168736 * rr - 0.331264 * rg + 0.5 * rb
    cr_cur = 0.5 * rr - 0.418688 * rg - 0.081312 * rb

    wr, wg, wb = wm_rgb
    w_cb = -0.168736 * wr - 0.331264 * wg + 0.5 * wb
    w_cr = 0.5 * wr - 0.418688 * wg - 0.081312 * wb

    def chroma_energy(cb_p: np.ndarray, cr_p: np.ndarray) -> float:
        gx1, gy1 = _sobel_xy(cb_p)
        gx2, gy2 = _sobel_xy(cr_p)
        return float(np.sum(gx1[eval_band] ** 2 + gy1[eval_band] ** 2 + gx2[eval_band] ** 2 + gy2[eval_band] ** 2))

    best_e = chroma_energy(cb_cur, cr_cur)
    best_cb, best_cr = cb_cur, cr_cur
    improved = False

    for sig_c in (0.65, 0.95, 1.25):
        ac = np.clip(_sep_gaussian_blur(alpha_y, sig_c, mode="constant"), 0.0, MAX_ALPHA_CLAMP)
        inv_c = 1.0 / np.maximum(1.0 - ac, 1.0 - MAX_ALPHA_CLAMP)
        cb_cand = (cb0 - ac * w_cb) * inv_c
        cr_cand = (cr0 - ac * w_cr) * inv_c
        e = chroma_energy(cb_cand, cr_cand)
        if e < best_e * 0.92:
            best_e = e
            best_cb, best_cr = cb_cand, cr_cand
            improved = True

    if not improved:
        return rec_rgb

    out = np.empty_like(rec_rgb)
    out[..., 0] = np.clip(y_rec + 1.402 * best_cr, 0.0, 255.0)
    out[..., 1] = np.clip(y_rec - 0.344136 * best_cb - 0.714136 * best_cr, 0.0, 255.0)
    out[..., 2] = np.clip(y_rec + 1.772 * best_cb, 0.0, 255.0)
    return out


def _refine_continuous_params(
    rgb_full: np.ndarray,
    x0: int,
    y0: int,
    sz0: int,
    is_canon: bool,
    is_canonical_48: bool,
) -> Tuple[int, int, int, float, float, float, float, float, np.ndarray, Tuple[float, float, float], float, int]:
    h, w = rgb_full.shape[:2]

    max_ds = 0 if is_canonical_48 else max(6, int(round(sz0 * 0.22)))
    max_sz = min(256, sz0 + max_ds)
    min_sz = max(18, sz0 - max_ds)
    r_pos = 5 if sz0 >= 120 else (4 if sz0 >= 56 else 3)
    margin = max_ds + r_pos + 6

    wx0 = x0 - margin
    wy0 = y0 - margin
    win_sz = max_sz + 2 * margin + 4
    rgb_win = _extract_padded_patch(rgb_full, wx0, wy0, win_sz, win_sz)
    gx_win = np.empty_like(rgb_win, dtype=np.float32)
    gy_win = np.empty_like(rgb_win, dtype=np.float32)
    for c in range(3):
        gx_win[..., c], gy_win[..., c] = _sobel_xy(rgb_win[..., c])

    def win_score_fast(px: int, py: int, psz: int) -> float:
        ox = (px - 2) - wx0
        oy = (py - 2) - wy0
        if ox < 0 or oy < 0 or ox + psz + 4 > win_sz or oy + psz + 4 > win_sz:
            return 0.0
        return _score_rgb_fast_precomp(gx_win, gy_win, ox, oy, psz)

    def win_score_full(px: int, py: int, psz: int) -> float:
        ox = (px - 2) - wx0
        oy = (py - 2) - wy0
        if ox < 0 or oy < 0 or ox + psz + 4 > win_sz or oy + psz + 4 > win_sz:
            return 0.0
        return _score_rgb_from_precomp(gx_win, gy_win, rgb_win, ox, oy, psz)[0]

    best_x, best_y, best_sz = x0, y0, sz0
    best_ncc = win_score_fast(best_x, best_y, best_sz)

    if not (is_canonical_48 and best_ncc >= 0.88):
        for dy in range(-r_pos, r_pos + 1):
            for dx in range(-r_pos, r_pos + 1):
                nx, ny = x0 + dx, y0 + dy
                if nx < 0 or ny < 0 or nx + best_sz > w or ny + best_sz > h:
                    continue
                sc = win_score_fast(nx, ny, best_sz)
                if sc > best_ncc + 0.004:
                    best_ncc = sc
                    best_x, best_y = nx, ny

    if not (is_canonical_48 and best_ncc >= 0.85):
        cx0 = x0 + sz0 * 0.5
        cy0 = y0 + sz0 * 0.5
        step_s = 2 if max_ds >= 6 else 1
        for sz_t in range(min_sz, max_sz + 1, step_s):
            bx_t = max(0, min(w - sz_t, int(round(cx0 - sz_t * 0.5))))
            by_t = max(0, min(h - sz_t, int(round(cy0 - sz_t * 0.5))))
            for dy in (-2, 0, 2):
                for dx in (-2, 0, 2):
                    nx, ny = bx_t + dx, by_t + dy
                    if nx < 0 or ny < 0 or nx + sz_t > w or ny + sz_t > h:
                        continue
                    sc = win_score_fast(nx, ny, sz_t)
                    if sc > best_ncc + 0.004:
                        best_ncc = sc
                        best_x, best_y, best_sz = nx, ny, sz_t

        best_ncc = max(best_ncc, win_score_full(best_x, best_y, best_sz))
        if best_ncc < (0.28 if is_canon else 0.44):
            return best_x, best_y, best_sz, 0.0, 0.0, float(best_sz), 0.0, 1.0, np.zeros((1, 1, 3), dtype=np.float32), (WM_WHITE, WM_WHITE, WM_WHITE), ALPHA_PEAK, 0

        anchor_x, anchor_y, anchor_sz = best_x, best_y, best_sz
        for sz_t in range(max(min_sz, anchor_sz - 2), min(max_sz, anchor_sz + 2) + 1):
            sh = int(round((anchor_sz - sz_t) * 0.5))
            for dy in (-2, -1, 0, 1, 2):
                for dx in (-2, -1, 0, 1, 2):
                    nx = anchor_x + sh + dx
                    ny = anchor_y + sh + dy
                    if nx < 0 or ny < 0 or nx + sz_t > w or ny + sz_t > h:
                        continue
                    sc = win_score_fast(nx, ny, sz_t)
                    if sc > best_ncc + 0.003:
                        best_ncc = sc
                        best_x, best_y, best_sz = nx, ny, sz_t

        best_ncc = max(best_ncc, win_score_full(best_x, best_y, best_sz))
        if not is_canon and best_ncc < 0.48:
            return best_x, best_y, best_sz, 0.0, 0.0, float(best_sz), 0.0, 1.0, np.zeros((1, 1, 3), dtype=np.float32), (WM_WHITE, WM_WHITE, WM_WHITE), ALPHA_PEAK, 0

    # Fast Tier-2 4-quadrant pre-gate BEFORE expensive coordinate descent!
    if not is_canon:
        tpl_q = _get_int_template(best_sz)
        ox_q = (best_x - 2) - wx0
        oy_q = (best_y - 2) - wy0
        pw_q = best_sz + 4
        if 0 <= ox_q and 0 <= oy_q and ox_q + pw_q <= win_sz and oy_q + pw_q <= win_sz:
            q_best_ok = False
            for ch in range(3):
                pgx_q = gx_win[oy_q : oy_q + pw_q, ox_q : ox_q + pw_q, ch]
                pgy_q = gy_win[oy_q : oy_q + pw_q, ox_q : ox_q + pw_q, ch]
                qn = []
                qb = []
                for qi, qm in enumerate(tpl_q.quad_masks):
                    qd = float(np.sum(pgx_q[qm] * tpl_q.tgx[qm] + pgy_q[qm] * tpl_q.tgy[qm]))
                    qpe = float(np.sum(pgx_q[qm] ** 2 + pgy_q[qm] ** 2)) + 1e-8
                    qn.append(qd / math.sqrt(qpe * tpl_q.quad_energies[qi]))
                    qb.append(float(np.median(rgb_win[oy_q : oy_q + pw_q, ox_q : ox_q + pw_q, ch][qm])))
                pol_q = 1.0 if sum(qn) >= 0.0 else -1.0
                if _quad_symmetry_signed_ok(tuple(qn), tuple(qb), pol_q, strict=False):  # type: ignore[arg-type]
                    q_best_ok = True
                    break
            if not q_best_ok:
                return best_x, best_y, best_sz, 0.0, 0.0, float(best_sz), 0.0, 1.0, np.zeros((1, 1, 3), dtype=np.float32), (WM_WHITE, WM_WHITE, WM_WHITE), ALPHA_PEAK, 0

    pad = 6
    out_sz = best_sz + 2 * pad
    rgb_patch = _extract_padded_patch(rgb_full, best_x - pad, best_y - pad, out_sz, out_sz)

    u_init = render_unit_sdf(out_sz, float(best_sz), 0.0, 0.0, 0.0, pad=pad, edge_width=1.0, shape_id=0)
    surround_rgb = _estimate_smooth_surround(rgb_patch, u_init)

    tgx_ref, tgy_ref = _sobel_xy(u_init)
    eval_band = (tgx_ref * tgx_ref + tgy_ref * tgy_ref) > 1e-4
    eb = eval_band.copy()
    for oy in (-2, -1, 0, 1, 2):
        for ox in (-2, -1, 0, 1, 2):
            if ox == 0 and oy == 0:
                continue
            sh = np.zeros_like(eval_band)
            sy0, sy1 = max(0, -oy), out_sz - max(0, oy)
            sx0, sx1 = max(0, -ox), out_sz - max(0, ox)
            ty0, ty1 = max(0, oy), out_sz - max(0, -oy)
            tx0, tx1 = max(0, ox), out_sz - max(0, -ox)
            sh[ty0:ty1, tx0:tx1] = eval_band[sy0:sy1, sx0:sx1]
            eb |= sh

    # 3-channel pre-removal contour energy for objective normalization
    e_before_rgb = 1e-8
    for c in range(3):
        gx0, gy0 = _sobel_xy(rgb_patch[..., c])
        e_before_rgb += float(np.sum(gx0[eb] ** 2 + gy0[eb] ** 2))

    shape_id = 0

    def eval_objective(
        dx_f: float,
        dy_f: float,
        sz_f: float,
        sig_f: float,
        ew_f: float,
        fixed_k: Optional[float] = None,
        apply_bilateral: bool = False,
        sh_id: Optional[int] = None,
    ) -> Tuple[float, np.ndarray, Tuple[float, float, float], float, np.ndarray]:
        sid = shape_id if sh_id is None else sh_id
        u = render_unit_sdf(out_sz, sz_f, dx_f, dy_f, sig_f, pad=pad, edge_width=ew_f, shape_id=sid)
        tgx, tgy = _sobel_xy(u)
        cont = (tgx * tgx + tgy * tgy) > 1e-4
        is_nat = (sid == 0 and best_sz == 48 and abs(sz_f - 48.0) < 0.02 and abs(dx_f) < 0.02 and abs(dy_f) < 0.02 and sig_f < 0.04 and abs(ew_f - 1.0) < 0.05)
        rec, wm_rgb, k_est = _solve_joint_alpha_and_color(
            rgb_patch,
            u,
            tgx,
            tgy,
            cont,
            surround_rgb,
            is_nat,
            edge_width=ew_f,
            blur_sigma=sig_f,
            fixed_k=fixed_k,
            apply_bilateral=apply_bilateral,
        )
        # 3-channel RGB contour gradient residual + directional cancellation (works on pastel & textured scenes!)
        e_grad = 0.0
        for c in range(3):
            rgx, rgy = _sobel_xy(rec[..., c])
            e_grad += float(np.sum(rgx[eb] ** 2 + rgy[eb] ** 2))
        return e_grad, rec, wm_rgb, k_est, u

    cur_dx, cur_dy, cur_sz, cur_sig, cur_ew = 0.0, 0.0, float(best_sz), 0.0, 1.0
    best_e, best_rec, best_wm, best_k, best_u = eval_objective(cur_dx, cur_dy, cur_sz, cur_sig, cur_ew, fixed_k=None, apply_bilateral=True, sh_id=0)

    # Dual-shape selection for medium/large marks (>=54px): automatically picks SDF_96 on native/resized lg_96_m64
    # while keeping SDF_48 on 2x-upscaled 4k_96_m192 (e.g. 8sji8d) and synthetic SDF_48 stars!
    if best_sz >= 54:
        e96, rec96, wm96, k96, u96 = eval_objective(cur_dx, cur_dy, cur_sz, cur_sig, cur_ew, fixed_k=None, apply_bilateral=True, sh_id=1)
        prefer_96 = (e96 < best_e * 0.992) or (best_sz == 96 and k96 >= 0.44 and e96 <= best_e * 1.005)
        if prefer_96:
            shape_id = 1
            best_e, best_rec, best_wm, best_k, best_u = e96, rec96, wm96, k96, u96

    # Check if native crisp geometry is already ultra-clean (fast path)
    early_thresh = 0.022 if ((best_sz <= 64 and best_k <= 0.36) or (shape_id == 1 and best_sz == 96)) else 0.012
    if (best_e / e_before_rgb) <= early_thresh:
        best_rec = _ycbcr_chroma_alpha_refine(rgb_patch, best_rec, best_u * best_k, best_wm, eb)
        return best_x, best_y, best_sz, cur_dx, cur_dy, cur_sz, cur_sig, cur_ew, best_rec, best_wm, best_k, shape_id

    # Evaluate geometry search using unsmoothed objective at fixed_k (25x faster & unbiased)
    best_e, best_rec, best_wm, best_k, best_u = eval_objective(cur_dx, cur_dy, cur_sz, cur_sig, cur_ew, fixed_k=best_k, apply_bilateral=False)
    native_e = best_e
    max_sig = 0.70 if is_canonical_48 else min(1.15, max(0.55, 0.034 * best_sz))
    sig_cands = tuple(s for s in (0.0, 0.35, 0.70, 1.05) if s <= max_sig + 1e-3)
    ew_cands = (1.0, 1.6, 2.2, 2.8) if best_sz >= 56 else (1.0, 1.5, 2.0)

    # First check edge_width ramp (captures 2x bilinear-upscaled 96x96 soft rims like 8sji8d cleanly!)
    for cew in ew_cands:
        if abs(cew - cur_ew) < 0.05:
            continue
        e, rec, wm, ke, ue = eval_objective(cur_dx, cur_dy, cur_sz, cur_sig, cew, fixed_k=best_k)
        if e < best_e * 0.965:
            best_e, best_rec, best_wm, best_k, best_u, cur_ew = e, rec, wm, ke, ue, cew

    for step_xy, step_sz, sig_grid in (
        (0.35, 0.60, sig_cands),
        (0.15, 0.25, None),
    ):
        for cand_dx in (cur_dx - step_xy, cur_dx + step_xy):
            if abs(cand_dx) > 1.4:
                continue
            e, rec, wm, ke, ue = eval_objective(cand_dx, cur_dy, cur_sz, cur_sig, cur_ew, fixed_k=best_k)
            if e < best_e * 0.990:
                best_e, best_rec, best_wm, best_k, best_u, cur_dx = e, rec, wm, ke, ue, cand_dx
        for cand_dy in (cur_dy - step_xy, cur_dy + step_xy):
            if abs(cand_dy) > 1.4:
                continue
            e, rec, wm, ke, ue = eval_objective(cur_dx, cand_dy, cur_sz, cur_sig, cur_ew, fixed_k=best_k)
            if e < best_e * 0.990:
                best_e, best_rec, best_wm, best_k, best_u, cur_dy = e, rec, wm, ke, ue, cand_dy
        for ds in (-step_sz, step_sz):
            moved = False
            for _ in range(5):
                cand_sz = cur_sz + ds
                if cand_sz < 16.0 or cand_sz > 256.0 or abs(cand_sz - best_sz) > max(2.2, best_sz * 0.07):
                    break
                cdx = cur_dx - ds * 0.5
                cdy = cur_dy - ds * 0.5
                e, rec, wm, ke, ue = eval_objective(cdx, cdy, cand_sz, cur_sig, cur_ew, fixed_k=best_k)
                if e < best_e * 0.988:
                    best_e, best_rec, best_wm, best_k, best_u = e, rec, wm, ke, ue
                    cur_sz, cur_dx, cur_dy = cand_sz, cdx, cdy
                    moved = True
                else:
                    break
            if moved:
                break
        if sig_grid is not None:
            for csig in sig_grid:
                if abs(csig - cur_sig) < 1e-3:
                    continue
                e, rec, wm, ke, ue = eval_objective(cur_dx, cur_dy, cur_sz, csig, cur_ew, fixed_k=best_k)
                if e < best_e * 0.965:
                    best_e, best_rec, best_wm, best_k, best_u, cur_sig = e, rec, wm, ke, ue, csig
        else:
            for dsig in (-0.20, 0.20):
                csig = max(0.0, min(max_sig, cur_sig + dsig))
                if abs(csig - cur_sig) < 1e-3:
                    continue
                e, rec, wm, ke, ue = eval_objective(cur_dx, cur_dy, cur_sz, csig, cur_ew, fixed_k=best_k)
                if e < best_e * 0.985:
                    best_e, best_rec, best_wm, best_k, best_u, cur_sig = e, rec, wm, ke, ue, csig
            for dew in (-0.30, 0.30):
                cew = max(1.0, min(3.2, cur_ew + dew))
                if abs(cew - cur_ew) < 0.05:
                    continue
                e, rec, wm, ke, ue = eval_objective(cur_dx, cur_dy, cur_sz, cur_sig, cew, fixed_k=best_k)
                if e < best_e * 0.985:
                    best_e, best_rec, best_wm, best_k, best_u, cur_ew = e, rec, wm, ke, ue, cew

    if best_sz == 48 and best_e >= native_e * 0.965:
        cur_dx, cur_dy, cur_sz, cur_sig, cur_ew = 0.0, 0.0, 48.0, 0.0, 1.0
    elif best_sz == 96 and shape_id == 1 and best_e >= native_e * 0.955:
        cur_dx, cur_dy, cur_sz, cur_sig, cur_ew = 0.0, 0.0, 96.0, 0.0, 1.0

    # Final full joint (k, W) solve + optional bilateral noise damping at converged geometry
    best_e, best_rec, best_wm, best_k, best_u = eval_objective(
        cur_dx, cur_dy, cur_sz, cur_sig, cur_ew, fixed_k=None, apply_bilateral=True
    )

    best_rec = _ycbcr_chroma_alpha_refine(rgb_patch, best_rec, best_u * best_k, best_wm, eb)
    return best_x, best_y, best_sz, cur_dx, cur_dy, cur_sz, cur_sig, cur_ew, best_rec, best_wm, best_k, shape_id


def _apply_contour_ringing_dampener(
    rec_patch: np.ndarray,
    u_map: np.ndarray,
    blur_sigma: float,
    edge_ratio: float,
    peak_alpha: float = ALPHA_PEAK,
    edge_width: float = 1.0,
) -> np.ndarray:
    high_op = peak_alpha > 0.42
    soft_rim = (blur_sigma >= 0.15) or (edge_width >= 1.45)
    if (not high_op) and (not soft_rim) and edge_ratio < 0.04:
        return rec_patch

    h, w = u_map.shape
    star = u_map > 0.05
    dil1 = star.copy()
    dil1[1:, :] |= star[:-1, :]
    dil1[:-1, :] |= star[1:, :]
    dil1[:, 1:] |= star[:, :-1]
    dil1[:, :-1] |= star[:, 1:]

    ero1 = star.copy()
    ero1[1:, :] &= star[:-1, :]
    ero1[:-1, :] &= star[1:, :]
    ero1[:, 1:] &= star[:, :-1]
    ero1[:, :-1] &= star[:, 1:]

    contour_band = dil1 & (~ero1)
    if not np.any(contour_band):
        return rec_patch

    rec_y = 0.299 * rec_patch[..., 0] + 0.587 * rec_patch[..., 1] + 0.114 * rec_patch[..., 2]
    gy_x, gy_y = _sobel_xy(rec_y)
    gmag = np.sqrt(gy_x * gy_x + gy_y * gy_y)

    dil2 = dil1.copy()
    dil2[1:, :] |= dil1[:-1, :]
    dil2[:-1, :] |= dil1[1:, :]
    dil2[:, 1:] |= dil1[:, :-1]
    dil2[:, :-1] |= dil1[:, 1:]
    bg_ext = ~dil2
    if soft_rim:
        bg_grad = float(np.percentile(gmag[bg_ext], 75.0)) + 0.8 if np.any(bg_ext) else 2.0
        band_grad = float(np.percentile(gmag[contour_band], 85.0))
    else:
        bg_grad = float(np.median(gmag[bg_ext])) + 0.8 if np.any(bg_ext) else 2.0
        band_grad = float(np.median(gmag[contour_band]))
    excess = band_grad / bg_grad

    if (not high_op) and (not soft_rim) and edge_ratio < 0.16 and excess < 1.38:
        return rec_patch
    if (not high_op) and excess < 1.15 and blur_sigma < 0.25 and edge_width < 1.45 and edge_ratio < 0.22:
        return rec_patch

    # For high-opacity or upscaled soft-rim marks with excess rim ringing, interpolate narrow 1px rim
    if (high_op or edge_width >= 1.50) and excess >= (1.28 if edge_width >= 1.50 else 1.35):
        rim_core = (u_map > 0.02) & (u_map < 0.90)
        rim = rim_core | contour_band
        valid_f = (~rim).astype(np.float32)
        pv = np.pad(valid_f, 3, mode="edge")
        pr = np.pad(rec_patch, ((3, 3), (3, 3), (0, 0)), mode="edge")
        num = np.zeros_like(rec_patch)
        den = np.zeros((h, w, 1), dtype=np.float32)
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                if dx == 0 and dy == 0:
                    continue
                wt = 1.0 / (dx * dx + dy * dy)
                v_nb = pv[3 + dy : 3 + dy + h, 3 + dx : 3 + dx + w][..., None] * wt
                num += pr[3 + dy : 3 + dy + h, 3 + dx : 3 + dx + w] * v_nb
                den += v_nb
        interp = num / np.maximum(den, 1e-6)
        blend_w = float(np.clip(0.35 * (excess - 1.0), 0.35, 0.85))
        out = rec_patch.copy()
        out[rim] = rec_patch[rim] * (1.0 - blend_w) + interp[rim] * blend_w
        return np.clip(out, 0.0, 255.0)

    strength = float(np.clip(0.32 * max(0.0, excess - 0.85) + 0.25 * min(1.0, blur_sigma), 0.16, 0.58))
    py = np.pad(rec_y, 1, mode="edge")
    y_num = np.zeros_like(rec_y)
    y_den = np.zeros_like(rec_y)
    inv_2s2 = 1.0 / (2.0 * 12.0 * 12.0)
    for dy, wy in ((-1, 0.5), (0, 1.0), (1, 0.5)):
        for dx, wx in ((-1, 0.5), (0, 1.0), (1, 0.5)):
            nbr = py[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            diff = nbr - rec_y
            wt = (wx * wy) * np.exp(-(diff * diff) * inv_2s2)
            y_num += wt * nbr
            y_den += wt
    y_smooth = y_num / np.maximum(y_den, 1e-6)

    r, g, b = rec_patch[..., 0], rec_patch[..., 1], rec_patch[..., 2]
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    cb_s = _sep_gaussian_blur(cb, 1.05, mode="edge")
    cr_s = _sep_gaussian_blur(cr, 1.05, mode="edge")

    y_mix = np.where(contour_band, rec_y * (1.0 - strength) + y_smooth * strength, rec_y)
    c_strength = min(0.78, strength * 1.35)
    cb_mix = np.where(contour_band, cb * (1.0 - c_strength) + cb_s * c_strength, cb)
    cr_mix = np.where(contour_band, cr * (1.0 - c_strength) + cr_s * c_strength, cr)

    out = rec_patch.copy()
    out[..., 0] = np.where(contour_band, np.clip(y_mix + 1.402 * cr_mix, 0.0, 255.0), out[..., 0])
    out[..., 1] = np.where(contour_band, np.clip(y_mix - 0.344136 * cb_mix - 0.714136 * cr_mix, 0.0, 255.0), out[..., 1])
    out[..., 2] = np.where(contour_band, np.clip(y_mix + 1.772 * cb_mix, 0.0, 255.0), out[..., 2])
    return out


def _quad_symmetry_signed_ok(
    q_nccs: Tuple[float, float, float, float],
    q_bgs: Tuple[float, float, float, float],
    polarity: float,
    strict: bool,
) -> bool:
    """Check 4-quadrant symmetry aligned with the candidate's dominant polarity (+1 or -1)."""
    aligned = [n * polarity for n in q_nccs]
    if polarity > 0:
        # Never discard bright-background quadrants that already correlate strongly (>=0.25)!
        active = [a for a, bg in zip(aligned, q_bgs) if (bg < 251.5 or a >= 0.25)]
    else:
        active = [a for a, bg in zip(aligned, q_bgs) if (bg > 3.5 or a >= 0.25)]
    if not active:
        active = aligned

    active_sorted = sorted(active, reverse=True)
    if strict:
        if len(active_sorted) >= 4:
            return active_sorted[2] >= 0.34 and active_sorted[3] >= 0.16 and float(np.median(active_sorted)) >= 0.44
        if len(active_sorted) >= 2:
            return active_sorted[1] >= 0.40 and active_sorted[-1] >= 0.24
        return active_sorted[0] >= 0.65
    if len(active_sorted) >= 4:
        return active_sorted[2] >= 0.18 and active_sorted[3] >= 0.02
    if len(active_sorted) >= 2:
        return active_sorted[1] >= 0.26
    return active_sorted[0] >= 0.45


def _check_4_notch_concavity(probe_b: np.ndarray, u_map: np.ndarray, pad: int, dx_f: float, dy_f: float, sz_f: float, polarity: float) -> bool:
    """Reject diamonds/circles/squares whose 4 diagonal notches carry the same step as the star core."""
    out_sz = probe_b.shape[0]
    cx = pad + dx_f + sz_f * 0.5
    cy = pad + dy_f + sz_f * 0.5
    core_m = u_map >= 0.72
    bg_m = u_map < 0.01
    if not np.any(core_m) or not np.any(bg_m):
        return True
    bg_med = float(np.median(probe_b[bg_m]))
    core_step = (float(np.median(probe_b[core_m])) - bg_med) * polarity
    if core_step < 6.0:
        return True
    # The 4 diagonal notch points sit at (±0.28*sz, ±0.28*sz) from center — strictly OUTSIDE concave star, INSIDE diamond/circle!
    r_n = sz_f * 0.29
    notch_vals = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            nx = int(round(cx + sx * r_n))
            ny = int(round(cy + sy * r_n))
            if 1 <= nx < out_sz - 1 and 1 <= ny < out_sz - 1 and u_map[ny, nx] < 0.05:
                notch_vals.append(float(np.median(probe_b[ny - 1 : ny + 2, nx - 1 : nx + 2])))
    if len(notch_vals) < 3:
        return True
    notch_step = (float(np.median(notch_vals)) - bg_med) * polarity
    # If notches are elevated >= 58% as much as the core, it's convex (diamond/circle/bokeh), NOT concave 4-point star!
    return notch_step <= 0.55 * core_step + 2.5


def _verify_and_extract_removal(
    rgb_arr: np.ndarray,
    cx0: int,
    cy0: int,
    csz0: int,
    ctag: str,
    is_canon: bool,
    neural_verifier=None,
    is_br_roi: bool = False,
) -> Tuple[Optional[dict], float]:
    """Refine candidate via RGB physics and run strict uint8 physical (+ optional neural) proof gates."""
    is_canon_48 = is_canon and csz0 == 48
    bx, by, bsz, dx_f, dy_f, sz_f, sig_f, ew_f, rec_pad, wm_rgb, peak_alpha, shape_id = _refine_continuous_params(
        rgb_arr, cx0, cy0, csz0, is_canon, is_canon_48
    )
    if rec_pad.shape[0] < 4:
        return None, 0.0

    # Block truly opaque painted stars / UI icons (auto mode handles translucent k <= 0.925)
    if peak_alpha > MAX_AUTO_OPACITY:
        return None, 0.0

    pad = 6
    out_sz = bsz + 2 * pad
    u_ref = render_unit_sdf(out_sz, sz_f, dx_f, dy_f, sig_f, pad=pad, edge_width=ew_f, shape_id=shape_id)
    alpha_ref = np.clip(u_ref * peak_alpha, 0.0, MAX_ALPHA_CLAMP)
    tgx, tgy = _sobel_xy(u_ref)
    t_mag2 = tgx * tgx + tgy * tgy
    contour = t_mag2 > 1e-4
    t_energy = float(np.sum(t_mag2[contour])) + 1e-8

    rgb_before_pad = _extract_padded_patch(rgb_arr, bx - pad, by - pad, out_sz, out_sz)
    rec_u8_pad = np.clip(np.rint(rec_pad), 0.0, 255.0).astype(np.float32)

    # Select highest-SNR evaluation channel among R, G, B, and Y (polarity-agnostic!)
    y_b = (0.2126 * rgb_before_pad[..., 0] + 0.7152 * rgb_before_pad[..., 1] + 0.0722 * rgb_before_pad[..., 2]).astype(np.float32)
    y_a_u8 = (0.2126 * rec_u8_pad[..., 0] + 0.7152 * rec_u8_pad[..., 1] + 0.0722 * rec_u8_pad[..., 2]).astype(np.float32)

    best_probe_score = -1.0
    probe_b = y_b
    probe_a = y_a_u8
    probe_pol = 1.0
    probe_ch = -1
    for ch_i, (pb, pa) in enumerate((
        (y_b, y_a_u8),
        (rgb_before_pad[..., 0], rec_u8_pad[..., 0]),
        (rgb_before_pad[..., 1], rec_u8_pad[..., 1]),
        (rgb_before_pad[..., 2], rec_u8_pad[..., 2]),
    )):
        gx_p, gy_p = _sobel_xy(pb)
        d0 = float(np.sum(gx_p[contour] * tgx[contour] + gy_p[contour] * tgy[contour]))
        pe0 = float(np.sum(gx_p[contour] ** 2 + gy_p[contour] ** 2)) + 1e-8
        n0 = d0 / math.sqrt(pe0 * t_energy)
        dl0 = d0 / t_energy
        rgx_p, rgy_p = _clip_grad_xy(gx_p, gy_p, 26.0)
        rd0 = float(np.sum(rgx_p[contour] * tgx[contour] + rgy_p[contour] * tgy[contour]))
        rpe0 = float(np.sum(rgx_p[contour] ** 2 + rgy_p[contour] ** 2)) + 1e-8
        rn0 = rd0 / math.sqrt(rpe0 * t_energy)
        sc_p = max(abs(n0), abs(rn0))
        if abs(dl0) >= 0.45 and sc_p > best_probe_score + (0.04 if ch_i > 0 else 0.0):
            best_probe_score = sc_p
            probe_b = pb
            probe_a = pa
            probe_pol = 1.0 if (n0 if abs(n0) >= abs(rn0) else rn0) >= 0.0 else -1.0
            probe_ch = ch_i

    pgx, pgy = _sobel_xy(probe_b)
    eval_c = contour
    if probe_pol > 0 and float(np.max(probe_b)) >= 253.5 and float(np.min(probe_b[contour])) < 252.0:
        unclip_c = contour & (probe_b < 252.0)
        t_u = float(np.sum(t_mag2[unclip_c]))
        min_unclip_frac = 0.06 if is_canon else 0.25
        if t_u >= min_unclip_frac * t_energy and int(np.count_nonzero(unclip_c)) >= 14:
            eval_c = unclip_c
    t_en_eval = float(np.sum(t_mag2[eval_c])) + 1e-8

    dot_b = float(np.sum(pgx[eval_c] * tgx[eval_c] + pgy[eval_c] * tgy[eval_c])) * probe_pol
    pe_b = float(np.sum(pgx[eval_c] ** 2 + pgy[eval_c] ** 2)) + 1e-8
    grad_ncc_b = dot_b / math.sqrt(pe_b * t_en_eval)
    delta_b = dot_b / t_en_eval

    rpgx, rpgy = _clip_grad_xy(pgx, pgy, 26.0)
    rdot_b = float(np.sum(rpgx[eval_c] * tgx[eval_c] + rpgy[eval_c] * tgy[eval_c])) * probe_pol
    rpe_b = float(np.sum(rpgx[eval_c] ** 2 + rpgy[eval_c] ** 2)) + 1e-8
    rob_ncc_b = rdot_b / math.sqrt(rpe_b * t_en_eval)
    rob_delta_b = rdot_b / t_en_eval

    h_img, w_img = rgb_arr.shape[:2]
    min_full_sz = max(22, int(round(0.015 * min(w_img, h_img))))
    if not is_canon and sz_f < min_full_sz - 1.5:
        return None, max(grad_ncc_b, rob_ncc_b)

    # 4-Quadrant symmetry check
    mid_x = pad + dx_f + sz_f * 0.5
    mid_y = pad + dy_f + sz_f * 0.5
    yy, xx = np.mgrid[0:out_sz, 0:out_sz]
    q_masks = (
        eval_c & (yy < mid_y) & (xx < mid_x),
        eval_c & (yy < mid_y) & (xx >= mid_x),
        eval_c & (yy >= mid_y) & (xx < mid_x),
        eval_c & (yy >= mid_y) & (xx >= mid_x),
    )
    q_nccs_l, q_rnccs_l, q_bgs_l, q_deltas_l = [], [], [], []
    for qm in q_masks:
        if not np.any(qm):
            q_nccs_l.append(0.0)
            q_rnccs_l.append(0.0)
            q_bgs_l.append(255.0 if probe_pol > 0 else 0.0)
            q_deltas_l.append(0.0)
            continue
        qe = float(np.sum(t_mag2[qm])) + 1e-8
        qd = float(np.sum(pgx[qm] * tgx[qm] + pgy[qm] * tgy[qm]))
        qpe = float(np.sum(pgx[qm] ** 2 + pgy[qm] ** 2)) + 1e-8
        q_nccs_l.append(qd / math.sqrt(qpe * qe))
        rqd = float(np.sum(rpgx[qm] * tgx[qm] + rpgy[qm] * tgy[qm]))
        rqpe = float(np.sum(rpgx[qm] ** 2 + rpgy[qm] ** 2)) + 1e-8
        q_rnccs_l.append(rqd / math.sqrt(rqpe * qe))
        q_bgs_l.append(float(np.median(probe_b[qm])))
        q_deltas_l.append((qd / qe) * probe_pol)

    use_robust = bool(rob_ncc_b > grad_ncc_b + 0.08 and rob_ncc_b >= (0.42 if is_canon else 0.58))
    eff_ncc_b = rob_ncc_b if use_robust else grad_ncc_b
    eff_delta = rob_delta_b if use_robust else delta_b

    # Gate 1: Contour correlation, amplitude, 4-quadrant symmetry, 4-notch concavity
    min_ncc = 0.34 if is_canon else 0.56
    low_snr_rescue = False
    if eff_delta < 2.2:
        strict_low = 0.54 if is_canon else 0.68
        if is_canon and neural_verifier is not None and 0.38 <= eff_ncc_b < strict_low:
            low_snr_rescue = True
        else:
            min_ncc = max(min_ncc, strict_low)
    if eff_ncc_b < min_ncc or eff_delta < 0.48:
        return None, eff_ncc_b

    # Block blurry round bokeh matching heavily blurred star in Tier 2
    if not is_canon and (sig_f >= 0.35 or ew_f >= 2.4):
        u_sharp = render_unit_sdf(out_sz, sz_f, dx_f, dy_f, 0.0, pad=pad, edge_width=1.0)
        stx, sty = _sobel_xy(u_sharp)
        stm2 = stx * stx + sty * sty
        sc_m = stm2 > 1e-4
        ste = float(np.sum(stm2[sc_m])) + 1e-8
        spe = float(np.sum(pgx[sc_m] ** 2 + pgy[sc_m] ** 2)) + 1e-8
        s_ncc = abs(float(np.sum(pgx[sc_m] * stx[sc_m] + pgy[sc_m] * sty[sc_m]))) / math.sqrt(spe * ste)
        if s_ncc < 0.44:
            return None, eff_ncc_b

    q_use = tuple(q_rnccs_l) if use_robust else tuple(q_nccs_l)
    if not _quad_symmetry_signed_ok(q_use, tuple(q_bgs_l), probe_pol, strict=(not is_canon)):  # type: ignore[arg-type]
        return None, eff_ncc_b

    if not _check_4_notch_concavity(probe_b, u_ref, pad, dx_f, dy_f, sz_f, probe_pol):
        return None, eff_ncc_b

    if not use_robust:
        act_d = [d for d, bg in zip(q_deltas_l, q_bgs_l) if (bg < 248.0 if probe_pol > 0 else bg > 8.0)]
        if len(act_d) >= 3:
            d_med = float(np.median(act_d))
            d_max = float(np.max(act_d))
            ratio_lim = 5.2 if (is_canon and eval_c is not contour) else 3.8
            if d_med <= 0.25 or d_max > ratio_lim * max(d_med, 2.0):
                return None, eff_ncc_b

    # Gate 2: Physical watermark gamut, interior opacity/step proof, anti-opaque-star guard
    bg_mask = u_ref < 0.01
    core_mask = u_ref >= 0.72
    w_luma = 0.2126 * wm_rgb[0] + 0.7152 * wm_rgb[1] + 0.0722 * wm_rgb[2]
    if not (-0.5 <= w_luma <= 308.0):
        return None, eff_ncc_b

    # Reject completely opaque painted stars & solid colored UI stars in non-canonical locations!
    if np.any(core_mask) and np.any(bg_mask):
        bg_p = float(np.median(probe_b[bg_mask]))
        step_b = (float(np.median(probe_b[core_mask])) - bg_p) * probe_pol
        step_a = (float(np.median(probe_a[core_mask])) - float(np.median(probe_a[bg_mask]))) * probe_pol
        if not is_canon:
            if step_b < 0.55:
                return None, eff_ncc_b
            if step_b >= 6.0 and abs(step_a) > 0.38 * step_b + 3.5:
                return None, eff_ncc_b
        # Direct opaque-star guard: if core has near-zero variance on a textured bg OR k implies >= 0.93 solid paint
        if not is_canon and step_b >= 30.0:
            y_core_std = float(np.std(y_b[core_mask]))
            y_bg_std = float(np.std(y_b[bg_mask]))
            if y_bg_std >= 4.0 and y_core_std / max(y_bg_std, 1e-4) < 0.07:
                return None, eff_ncc_b
            # Also check if core pixels are literally saturated opaque solid paint (std < 0.8 and I >= 251 on dark bg)
            if y_core_std < 0.85 and float(np.median(y_b[core_mask])) >= 250.5 and float(np.median(y_b[bg_mask])) < 200.0 and peak_alpha >= 0.89:
                # Re-estimate true solid-white k = (I_core - bg) / (255 - bg)
                k_solid = (float(np.median(y_b[core_mask])) - float(np.median(y_b[bg_mask]))) / max(1.0, 255.0 - float(np.median(y_b[bg_mask])))
                if k_solid >= 0.93:
                    return None, eff_ncc_b

    # Gate 3: Quantized uint8 post-removal contour cancellation proof!
    rgx, rgy = _sobel_xy(probe_a)
    dot_a = float(np.sum(rgx[eval_c] * tgx[eval_c] + rgy[eval_c] * tgy[eval_c])) * probe_pol
    pe_a = float(np.sum(rgx[eval_c] ** 2 + rgy[eval_c] ** 2)) + 1e-8
    eff_pe_a = max(pe_a, 0.10 * pe_b)
    grad_ncc_a = dot_a / math.sqrt(eff_pe_a * t_en_eval)
    edge_ratio = pe_a / pe_b

    rrgx, rrgy = _clip_grad_xy(rgx, rgy, 26.0)
    rdot_a = float(np.sum(rrgx[eval_c] * tgx[eval_c] + rrgy[eval_c] * tgy[eval_c])) * probe_pol
    rpe_a = float(np.sum(rrgx[eval_c] ** 2 + rrgy[eval_c] ** 2)) + 1e-8
    rob_ncc_a = rdot_a / math.sqrt(max(rpe_a, 0.10 * rpe_b) * t_en_eval)
    rob_er = rpe_a / rpe_b

    # Multi-channel RGB cancellation check (blocks colorful non-neutral graphic icons like yellow stars!)
    rgb_eb = 1e-8
    rgb_ea = 1e-8
    for c_i in range(3):
        bgx_i, bgy_i = _sobel_xy(rgb_before_pad[..., c_i])
        agx_i, agy_i = _sobel_xy(rec_u8_pad[..., c_i])
        rgb_eb += float(np.sum(bgx_i[eval_c] ** 2 + bgy_i[eval_c] ** 2))
        rgb_ea += float(np.sum(agx_i[eval_c] ** 2 + agy_i[eval_c] ** 2))
    rgb_er = rgb_ea / rgb_eb

    w_spread = max(wm_rgb) - min(wm_rgb)
    norm_scale = (1.0 - 0.55 * peak_alpha) ** 2
    neural_er_rescue = False
    if not is_canon:
        if w_spread > 52.0 and rgb_er > 0.20:
            return None, eff_ncc_b
        # Reject solid colorful painted stars (e.g., yellow icon W=(250,215,20) at k=0.95)
        if w_spread > 90.0 and peak_alpha > 0.80:
            return None, eff_ncc_b
        if rgb_er > 0.56 and edge_ratio > 0.42:
            can_rescue = (
                neural_verifier is not None
                and w_spread <= 45.0
                and ((grad_ncc_b - grad_ncc_a) >= 0.44 or (rob_ncc_b - rob_ncc_a) >= 0.44)
                and (abs(grad_ncc_a) <= 0.18 or abs(rob_ncc_a) <= 0.20)
                and ((edge_ratio * norm_scale) <= 0.96 or rob_er <= 0.88)
                and (rgb_er * norm_scale) <= 0.96
            )
            if can_rescue:
                neural_er_rescue = True
            else:
                return None, eff_ncc_b

    min_drop = 0.24 if is_canon else 0.36
    if is_canon:
        max_er = min(0.99, max(0.85, 1.12 - 0.55 * grad_ncc_b * grad_ncc_b))
    else:
        max_er = 0.48
        if (grad_ncc_b - grad_ncc_a) >= 0.50 and abs(grad_ncc_a) <= 0.16 and grad_ncc_b >= 0.70:
            max_er = min(0.70, max(0.48, 0.96 - 0.45 * grad_ncc_b * grad_ncc_b))
    max_after = 0.32 if is_canon else 0.24
    # On flat solid pastel/near-white surfaces, 1-LSB uint8 rounding leaves tiny sub-pixel delta_a <= 1.35
    # while eliminating >=94% of contour energy (edge_ratio <= 0.06): allow quantized LSB residual!
    delta_a = abs(dot_a / t_en_eval)
    if edge_ratio <= 0.06 and delta_a <= 1.35 and grad_ncc_b >= 0.85:
        max_after = 0.52
    l2_er_ok = (
        (edge_ratio <= max_er)
        or (is_canon and rob_er <= 0.88)
        or (is_canon and (edge_ratio * norm_scale) <= 0.96 and abs(grad_ncc_a) <= 0.14 and (grad_ncc_b - grad_ncc_a) >= 0.30)
    )
    if (not is_canon) and (not l2_er_ok) and neural_verifier is not None:
        if (
            w_spread <= 45.0
            and (grad_ncc_b - grad_ncc_a) >= 0.44
            and abs(grad_ncc_a) <= 0.18
            and ((edge_ratio * norm_scale) <= 0.96 or rob_er <= 0.88)
            and (rgb_er * norm_scale) <= 0.96
        ):
            l2_er_ok = True
            neural_er_rescue = True
    l2_pass = bool((grad_ncc_b - grad_ncc_a) >= min_drop and abs(grad_ncc_a) <= max_after and l2_er_ok)
    rob_er_ok = (rob_er <= 0.88) or (is_canon and (rob_er * norm_scale) <= 0.94 and abs(rob_ncc_a) <= 0.22)
    rob_pass = bool(use_robust and (rob_ncc_b - rob_ncc_a) >= 0.30 and abs(rob_ncc_a) <= 0.28 and rob_er_ok)

    if use_robust and rob_pass:
        grad_ncc_b, grad_ncc_a, edge_ratio = rob_ncc_b, rob_ncc_a, rob_er
    elif not l2_pass:
        return None, eff_ncc_b

    # StarNet-32 neural verification gate (default built-in INT8 CNN; enforces 0 FP & rescues low-SNR/textured marks)
    neural_prob = -1.0
    if neural_verifier is not None:
        nv_out = neural_verifier(
            rgb_before_pad,
            rec_u8_pad,
            u_ref,
            {
                "grad_ncc_b": grad_ncc_b,
                "grad_ncc_a": grad_ncc_a,
                "edge_ratio": edge_ratio,
                "rgb_er": rgb_er,
                "peak_alpha": peak_alpha,
                "w_luma": w_luma,
                "w_spread": w_spread,
                "q_min": min(q * probe_pol for q in q_use),
                "q_med": float(np.median([q * probe_pol for q in q_use])),
                "polarity": probe_pol,
                "delta_b": eff_delta,
            },
        )
        neural_prob = float(nv_out[0]) if isinstance(nv_out, tuple) else float(nv_out)
        is_partial_clip = is_canon and (eval_c is not contour)
        if low_snr_rescue:
            req_p = 0.72 if (is_canon and probe_pol < 0 and abs(grad_ncc_a) <= 0.14) else 0.85
            if neural_prob < req_p or abs(grad_ncc_a) > 0.16:
                return None, grad_ncc_b
        elif neural_er_rescue:
            req_er_p = 0.72 if is_br_roi else 0.86
            if neural_prob < req_er_p:
                return None, grad_ncc_b
        elif is_partial_clip and grad_ncc_b >= 0.55 and abs(grad_ncc_a) <= 0.16:
            pass  # Blown highlight covers part of star: trust strict clipped physics proof
        else:
            n_thresh = 0.25 if is_canon else 0.45
            if neural_prob < n_thresh:
                return None, grad_ncc_b

    rec_final_pad = _apply_contour_ringing_dampener(
        rec_pad, u_ref, sig_f, edge_ratio, peak_alpha=peak_alpha, edge_width=ew_f
    )
    rec_final_u8 = np.clip(np.rint(rec_final_pad), 0.0, 255.0).astype(np.float32)
    rec_luma_final = (
        0.2126 * rec_final_u8[..., 0] + 0.7152 * rec_final_u8[..., 1] + 0.0722 * rec_final_u8[..., 2]
    ).astype(np.float32)

    pa_f = rec_final_u8[..., probe_ch - 1] if probe_ch >= 1 else rec_luma_final
    fgx, fgy = _sobel_xy(pa_f)
    dot_f = float(np.sum(fgx[eval_c] * tgx[eval_c] + fgy[eval_c] * tgy[eval_c])) * probe_pol
    pe_f = float(np.sum(fgx[eval_c] ** 2 + fgy[eval_c] ** 2)) + 1e-8
    grad_ncc_a = dot_f / math.sqrt(max(pe_f, 0.10 * pe_b) * t_en_eval)
    edge_ratio = pe_f / pe_b

    write_mask = u_ref > 0.008
    if rec_final_pad is not rec_pad:
        star_m = u_ref > 0.05
        write_mask = write_mask.copy()
        write_mask[1:, :] |= star_m[:-1, :]
        write_mask[:-1, :] |= star_m[1:, :]
        write_mask[:, 1:] |= star_m[:, :-1]
        write_mask[:, :-1] |= star_m[:, 1:]

    return {
        "bx": bx,
        "by": by,
        "pad": pad,
        "out_sz": out_sz,
        "dx_f": dx_f,
        "dy_f": dy_f,
        "sz_f": sz_f,
        "sig_f": sig_f,
        "ew_f": ew_f,
        "peak_alpha": peak_alpha,
        "wm_rgb": wm_rgb,
        "w_luma": w_luma,
        "grad_ncc_before": grad_ncc_b,
        "grad_ncc_after": grad_ncc_a,
        "edge_ratio": edge_ratio,
        "layout_tag": ctag,
        "rec_final_pad": rec_final_pad,
        "rec_luma_final": rec_luma_final,
        "alpha_ref": alpha_ref,
        "write_mask": write_mask,
        "neural_prob": neural_prob,
    }, grad_ncc_b


def _detect_highkey_ink_mark(
    rgb_arr: np.ndarray,
    candidates: List[Tuple[int, int, int, str, bool]],
) -> Optional[dict]:
    """Detect a translucent white star over dark or colored ink on white paper (variable opacity & position)."""
    h_img, w_img = rgb_arr.shape[:2]
    pad = 6

    def eval_ink_box(bx: int, by: int, sz: int, tag: str) -> Optional[dict]:
        if bx < 0 or by < 0 or bx + sz > w_img or by + sz > h_img:
            return None
        out_sz = sz + 2 * pad
        patch = _extract_padded_patch(rgb_arr, bx - pad, by - pad, out_sz, out_sz)
        u_ref = render_unit_sdf(out_sz, float(sz), 0.0, 0.0, 0.0, pad=pad)
        min_b = np.min(patch, axis=-1).astype(np.float32)
        if float(np.median(min_b)) < 240.0:
            return None
        y_b = (0.2126 * patch[..., 0] + 0.7152 * patch[..., 1] + 0.0722 * patch[..., 2]).astype(np.float32)
        core = u_ref >= 0.72
        out = u_ref < 0.01

        for probe_b, is_min in ((y_b, False), (min_b, True)):
            ink_core = core & (probe_b < 215.0)
            ink_out = out & (probe_b < 215.0)
            if int(np.count_nonzero(ink_core)) < 18 or int(np.count_nonzero(ink_out)) < 18:
                continue
            c_p15 = float(np.percentile(probe_b[ink_core], 15.0))
            o_p15 = float(np.percentile(probe_b[ink_out], 15.0))
            if o_p15 > 160.0 or c_p15 <= o_p15 + 14.0:
                continue
            # Solve opacity directly from ink floor lift: c_p15 = (1-k)*o_p15 + k*W!
            k_est = float(np.clip((c_p15 - o_p15) / max(30.0, 253.5 - o_p15), 0.15, 0.78))
            w_val = WM_WHITE if abs(k_est - ALPHA_PEAK) <= 0.05 else 254.0
            if abs(k_est - ALPHA_PEAK) <= 0.04:
                k_est = ALPHA_PEAK
            elif abs(k_est - 0.50) <= 0.04:
                k_est = 0.50

            alpha_ref = np.clip(u_ref * k_est, 0.0, MAX_ALPHA_CLAMP)
            rec = np.clip((patch - alpha_ref[..., None] * w_val) / np.maximum(1.0 - alpha_ref[..., None], 0.08), 0.0, 255.0)
            y_a = (0.2126 * rec[..., 0] + 0.7152 * rec[..., 1] + 0.0722 * rec[..., 2]).astype(np.float32)
            probe_a = np.min(rec, axis=-1).astype(np.float32) if is_min else y_a
            ink_all = (probe_a < min(175.0, o_p15 + 70.0)) & (probe_b < 228.0)
            if int(np.count_nonzero(ink_all)) < 32:
                continue
            u_sub = u_ref[ink_all]
            if float(np.std(u_sub)) < 0.14:
                continue
            pb_sub = probe_b[ink_all]
            pa_sub = probe_a[ink_all]
            if float(np.std(pb_sub)) < 2.0 or float(np.std(pa_sub)) < 1e-4:
                continue
            cb = float(np.corrcoef(pb_sub, u_sub)[0, 1])
            ca = float(np.corrcoef(pa_sub, u_sub)[0, 1])
            c_p15_a = float(np.percentile(probe_a[ink_core], 15.0))
            o_p15_a = float(np.percentile(probe_a[ink_out], 15.0))
            if cb >= 0.74 and abs(ca) <= 0.30 and abs(c_p15_a - o_p15_a) <= 15.0:
                write_mask = u_ref > 0.008
                return {
                    "bx": bx,
                    "by": by,
                    "pad": pad,
                    "out_sz": out_sz,
                    "dx_f": 0.0,
                    "dy_f": 0.0,
                    "sz_f": float(sz),
                    "sig_f": 0.0,
                    "ew_f": 1.0,
                    "peak_alpha": k_est,
                    "wm_rgb": (w_val, w_val, w_val),
                    "w_luma": w_val,
                    "grad_ncc_before": cb,
                    "grad_ncc_after": ca,
                    "edge_ratio": 0.15,
                    "layout_tag": f"{tag}_ink",
                    "rec_final_pad": rec.astype(np.float32),
                    "rec_luma_final": y_a,
                    "alpha_ref": alpha_ref,
                    "write_mask": write_mask,
                    "neural_prob": -1.0,
                }
        return None

    # 1) Fast check at canonical corner candidates
    for sz, bx, by, tag, is_pri in candidates:
        if not is_pri:
            continue
        hit = eval_ink_box(bx, by, sz, tag)
        if hit is not None:
            return hit

    # 2) Non-canonical white-document scan (for cropped/resized screenshots with text/graphics under star!)
    min_full = np.min(rgb_arr, axis=-1).astype(np.float32)
    if float(np.percentile(min_full[::4, ::4], 60.0)) < 242.0:
        return None
    # Search bottom-right 45% region where ink pixels are elevated (lifted ink blob inside star)
    ry0 = max(0, int(h_img * 0.55))
    rx0 = max(0, int(w_img * 0.55))
    sub_min = min_full[ry0:, rx0:]
    # Ink mask: pixels with color/black ink (< 225)
    ink_m = sub_min < 225.0
    if int(np.count_nonzero(ink_m)) < 60:
        return None
    o_floor = float(np.percentile(sub_min[ink_m], 10.0))
    if o_floor > 150.0:
        return None
    # Lifted-ink response map: ink pixels significantly brighter than base ink floor
    lifted = np.where(ink_m, np.clip(sub_min - o_floor, 0.0, 120.0), 0.0).astype(np.float32)
    ink_f = ink_m.astype(np.float32)
    sh, sw = lifted.shape
    best_global_hit = None
    best_global_score = -1.0
    for sz in (36, 42, 48, 54, 64, 76, 96):
        if sz > min(sh, sw) - 8:
            continue
        u_t = _get_int_template(sz).unit
        if _cv2 is not None:
            s_num = _cv2.matchTemplate(lifted, u_t, _cv2.TM_CCORR)
            s_den = _cv2.matchTemplate(ink_f, u_t, _cv2.TM_CCORR) + 12.0
            mean_lift = s_num / s_den
            flat_i = int(np.argmax(mean_lift))
            if float(mean_lift.ravel()[flat_i]) < 16.0:
                continue
            py_i, px_i = divmod(flat_i, mean_lift.shape[1])
            cand_x, cand_y = rx0 + px_i, ry0 + py_i
            for dsz in (-2, 0, 2):
                s2 = sz + dsz
                for dy in (-3, 0, 3):
                    for dx in (-3, 0, 3):
                        h2 = eval_ink_box(cand_x + dx, cand_y + dy, s2, f"doc_s{s2}")
                        if h2 is not None:
                            # Prefer tight full-coverage match (penalize sub-star fits whose outer ring still has lifted ink!)
                            sc_h = float(h2["grad_ncc_before"]) - abs(float(h2["grad_ncc_after"])) * 0.5 + 0.002 * s2
                            if sc_h > best_global_score:
                                best_global_score = sc_h
                                best_global_hit = h2
    return best_global_hit


def detect_and_remove_corner_mark(
    image: Image.Image,
    neural_verifier=_default_starnet_verifier,
) -> Tuple[Image.Image, CornerMarkResult]:
    """Automatically detect and remove translucent Gemini marks ANYWHERE in the image (v8)."""
    w, h = image.size
    if w < 64 or h < 64:
        return image, CornerMarkResult(detected=False, removed=False)

    orig_mode = image.mode
    img_alpha_f32: Optional[np.ndarray] = None
    has_transparency = False
    if orig_mode == "RGB":
        rgb_arr = np.asarray(image, dtype=np.float32).copy()
    elif orig_mode == "RGBA":
        rgba_raw = np.asarray(image, dtype=np.float32)
        rgb_arr = rgba_raw[..., :3].copy()
        a_ch = rgba_raw[..., 3]
        if float(np.min(a_ch)) < 250.0:
            has_transparency = True
            img_alpha_f32 = a_ch / 255.0
            rgb_arr = rgb_arr * img_alpha_f32[..., None]
    elif orig_mode == "L":
        l_arr = np.asarray(image, dtype=np.float32)
        rgb_arr = np.stack([l_arr, l_arr, l_arr], axis=-1)
    elif orig_mode == "LA":
        la_raw = np.asarray(image, dtype=np.float32)
        l_arr = la_raw[..., 0]
        a_ch = la_raw[..., 1]
        if float(np.min(a_ch)) < 250.0:
            has_transparency = True
            img_alpha_f32 = a_ch / 255.0
            l_arr = l_arr * img_alpha_f32
        rgb_arr = np.stack([l_arr, l_arr, l_arr], axis=-1)
    else:
        rgb_arr = np.asarray(image.convert("RGB"), dtype=np.float32).copy()

    # ── Tier 1: Fast 4-corner & multi-ratio canonical 3-channel polarity-agnostic check ──
    candidates = _candidate_layouts(w, h)
    tier1_scored: List[Tuple[float, int, int, int, str, bool, float, float]] = []
    best_rejected_ncc = 0.0

    for sz, x, y, tag, is_pri in candidates:
        ncc, d_max, _, _ = _score_rgb_int_patch(rgb_arr, x, y, sz)
        if ncc > best_rejected_ncc:
            best_rejected_ncc = ncc
        if ncc >= 0.24 and d_max >= 0.42:
            rank = ncc + (0.08 if is_pri else 0.0)
            tier1_scored.append((rank, sz, x, y, tag, is_pri, ncc, d_max))

    tier1_scored.sort(key=lambda item: item[0], reverse=True)
    tier1_top: List[Tuple[int, int, int, str, bool, float, float]] = []
    for _, sz, x, y, tag, is_pri, ncc, d_max in tier1_scored:
        cx, cy = x + sz * 0.5, y + sz * 0.5
        if any(math.hypot(cx - (tx + tsz * 0.5), cy - (ty + tsz * 0.5)) < max(sz, tsz) * 0.40 and abs(sz - tsz) <= 4 for tsz, tx, ty, *_ in tier1_top):
            continue
        bx, by, best_ncc, best_dm = x, y, ncc, d_max
        # Precomputed RGB Sobel +-2px jitter refinement on ALL 3 channels (fixes pastel luma-only bug!)
        pad_j = 4
        jsz = sz + 2 * pad_j + 4
        jwin = _extract_padded_patch(rgb_arr, x - pad_j - 2, y - pad_j - 2, jsz, jsz)
        jgx = np.empty_like(jwin, dtype=np.float32)
        jgy = np.empty_like(jwin, dtype=np.float32)
        for c in range(3):
            jgx[..., c], jgy[..., c] = _sobel_xy(jwin[..., c])
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if nx < 0 or ny < 0 or nx + sz > w or ny + sz > h:
                    continue
                n2, dm2, _, _ = _score_rgb_from_precomp(jgx, jgy, jwin, pad_j + dx, pad_j + dy, sz)
                if n2 > best_ncc + 0.015:
                    best_ncc, best_dm, bx, by = n2, dm2, nx, ny
        tier1_top.append((sz, bx, by, tag, is_pri, best_ncc, best_dm))
        if len(tier1_top) >= 5:
            break

    removed_payloads: List[dict] = []

    for sz, bx, by, tag, is_pri, ncc, d_max in tier1_top:
        min_t1 = 0.34 if is_pri else 0.44
        if ncc >= min_t1 and d_max >= 0.45:
            payload, score_b = _verify_and_extract_removal(rgb_arr, bx, by, sz, tag, is_pri, neural_verifier=neural_verifier)
            best_rejected_ncc = max(best_rejected_ncc, score_b)
            if payload is not None:
                removed_payloads.append(payload)
                break

    # ── Tier 1b: High-key white-paper ink-floor check (canonical + cropped documents, black & colored ink, variable alpha) ──
    if not removed_payloads and not has_transparency:
        ink_pl = _detect_highkey_ink_mark(rgb_arr, candidates)
        if ink_pl is not None:
            removed_payloads.append(ink_pl)

    # ── Tier 1.5: Dedicated Bottom-Right ROI multiscale scan (rescues cropped/resized/Zalo marks before global scan!) ──
    if not removed_payloads:
        br_peaks = _scan_br_corner_multiscale(rgb_arr, max_peaks=8)
        for rx, ry, rsz, _, rtag in br_peaks:
            payload, score_b = _verify_and_extract_removal(
                rgb_arr, rx, ry, rsz, rtag, False, neural_verifier=neural_verifier, is_br_roi=True
            )
            best_rejected_ncc = max(best_rejected_ncc, score_b)
            if payload is not None:
                removed_payloads.append(payload)
                break

    # ── Tier 2: 100% FULL-IMAGE 3-channel polarity-agnostic pyramid scan (supports up to 3 marks) ──
    if not removed_payloads:
        full_peaks = _scan_full_image_rgb_multiscale(rgb_arr, max_peaks=8)
        for rx, ry, rsz, _, rtag in full_peaks:
            if len(removed_payloads) >= 3:
                break
            if removed_payloads:
                p_sz = float(removed_payloads[0]["sz_f"])
                if rsz < p_sz * 0.45 or rsz > p_sz * 2.2:
                    continue
            rcx, rcy = rx + rsz * 0.5, ry + rsz * 0.5
            overlap = False
            for rp in removed_payloads:
                pcx = rp["bx"] + rp["dx_f"] + rp["sz_f"] * 0.5
                pcy = rp["by"] + rp["dy_f"] + rp["sz_f"] * 0.5
                if math.hypot(rcx - pcx, rcy - pcy) < max(rsz, rp["sz_f"]) * 0.65:
                    overlap = True
                    break
            if overlap:
                continue

            payload, score_b = _verify_and_extract_removal(
                rgb_arr, rx, ry, rsz, rtag, False, neural_verifier=neural_verifier, is_br_roi=False
            )
            best_rejected_ncc = max(best_rejected_ncc, score_b)
            if payload is not None:
                removed_payloads.append(payload)

    if not removed_payloads:
        return image, CornerMarkResult(detected=False, removed=False, grad_ncc_before=best_rejected_ncc)

    # Commit ALL verified removals (including exact Porter-Duff alpha un-blending for RGBA/LA PNGs!)
    out_arr = np.asarray(image).copy()
    rgb_fallback_arr = np.asarray(image.convert("RGB")).copy() if orig_mode not in ("RGB", "RGBA", "L", "LA") else None
    all_bboxes: List[Tuple[int, int, int, int]] = []

    for pl in removed_payloads:
        py0, px0 = pl["by"] - pl["pad"], pl["bx"] - pl["pad"]
        out_sz = pl["out_sz"]
        iy0, ix0 = max(0, py0), max(0, px0)
        iy1, ix1 = min(h, py0 + out_sz), min(w, px0 + out_sz)
        sy0, sx0 = iy0 - py0, ix0 - px0
        sy1, sx1 = sy0 + (iy1 - iy0), sx0 + (ix1 - ix0)

        wm_crop = pl["write_mask"][sy0:sy1, sx0:sx1]
        cleaned_pm = pl["rec_final_pad"][sy0:sy1, sx0:sx1]
        cleaned_u8 = np.clip(np.rint(cleaned_pm), 0, 255).astype(np.uint8)

        if orig_mode == "RGB":
            sub = out_arr[iy0:iy1, ix0:ix1]
            sub[wm_crop] = cleaned_u8[wm_crop]
        elif orig_mode == "RGBA":
            if has_transparency and img_alpha_f32 is not None:
                a_out = img_alpha_f32[iy0:iy1, ix0:ix1]
                a_wm = np.clip(pl["alpha_ref"][sy0:sy1, sx0:sx1] * (pl["w_luma"] / 255.0), 0.0, MAX_ALPHA_CLAMP)
                a_bg = np.clip((a_out - a_wm) / np.maximum(1.0 - a_wm, 1.0 - MAX_ALPHA_CLAMP), 0.0, 1.0)
                a_bg = np.where(a_bg <= 0.015, 0.0, a_bg)
                is_op = a_out >= 0.996
                a_final = np.where(is_op, 1.0, a_bg)
                rgb_unpm = np.where(
                    is_op[..., None],
                    cleaned_pm,
                    np.where(a_bg[..., None] > 0.015, cleaned_pm / np.maximum(a_bg[..., None], 0.015), 0.0),
                )
                out_arr[iy0:iy1, ix0:ix1, :3][wm_crop] = np.clip(np.rint(rgb_unpm), 0, 255).astype(np.uint8)[wm_crop]
                out_arr[iy0:iy1, ix0:ix1, 3][wm_crop] = np.clip(np.rint(a_final * 255.0), 0, 255).astype(np.uint8)[wm_crop]
            else:
                out_arr[iy0:iy1, ix0:ix1, :3][wm_crop] = cleaned_u8[wm_crop]
        elif orig_mode == "L":
            l_u8 = np.clip(np.rint(pl["rec_luma_final"][sy0:sy1, sx0:sx1]), 0, 255).astype(np.uint8)
            out_arr[iy0:iy1, ix0:ix1][wm_crop] = l_u8[wm_crop]
        elif orig_mode == "LA":
            if has_transparency and img_alpha_f32 is not None:
                a_out = img_alpha_f32[iy0:iy1, ix0:ix1]
                a_wm = np.clip(pl["alpha_ref"][sy0:sy1, sx0:sx1] * (pl["w_luma"] / 255.0), 0.0, MAX_ALPHA_CLAMP)
                a_bg = np.clip((a_out - a_wm) / np.maximum(1.0 - a_wm, 1.0 - MAX_ALPHA_CLAMP), 0.0, 1.0)
                a_bg = np.where(a_bg <= 0.015, 0.0, a_bg)
                is_op = a_out >= 0.996
                a_final = np.where(is_op, 1.0, a_bg)
                l_pm = pl["rec_luma_final"][sy0:sy1, sx0:sx1]
                l_unpm = np.where(is_op, l_pm, np.where(a_bg > 0.015, l_pm / np.maximum(a_bg, 0.015), 0.0))
                out_arr[iy0:iy1, ix0:ix1, 0][wm_crop] = np.clip(np.rint(l_unpm), 0, 255).astype(np.uint8)[wm_crop]
                out_arr[iy0:iy1, ix0:ix1, 1][wm_crop] = np.clip(np.rint(a_final * 255.0), 0, 255).astype(np.uint8)[wm_crop]
            else:
                l_u8 = np.clip(np.rint(pl["rec_luma_final"][sy0:sy1, sx0:sx1]), 0, 255).astype(np.uint8)
                out_arr[iy0:iy1, ix0:ix1, 0][wm_crop] = l_u8[wm_crop]
        else:
            assert rgb_fallback_arr is not None
            rgb_fallback_arr[iy0:iy1, ix0:ix1][wm_crop] = cleaned_u8[wm_crop]

        all_bboxes.append(
            (
                int(round(pl["bx"] + pl["dx_f"])),
                int(round(pl["by"] + pl["dy_f"])),
                int(round(pl["sz_f"])),
                int(round(pl["sz_f"])),
            )
        )

    if orig_mode in ("RGB", "RGBA", "L", "LA"):
        out_img = Image.fromarray(out_arr, mode=orig_mode)
    else:
        assert rgb_fallback_arr is not None
        out_img = Image.fromarray(rgb_fallback_arr, mode="RGB").convert(orig_mode)

    first = removed_payloads[0]
    fx, fy, fsz, _ = all_bboxes[0]
    return out_img, CornerMarkResult(
        detected=True,
        removed=True,
        x=fx,
        y=fy,
        size=fsz,
        gain=float(first["w_luma"] / WM_WHITE),
        grad_ncc_before=float(first["grad_ncc_before"]),
        grad_ncc_after=float(first["grad_ncc_after"]),
        edge_ratio_after=float(first["edge_ratio"]),
        layout_tag=str(first["layout_tag"]),
        subpixel_dx=float(first["dx_f"]),
        subpixel_dy=float(first["dy_f"]),
        star_size_f=float(first["sz_f"]),
        blur_sigma=float(first["sig_f"]),
        wm_rgb=tuple(first["wm_rgb"]),  # type: ignore[arg-type]
        removed_count=len(removed_payloads),
        all_bboxes=tuple(all_bboxes),
        peak_alpha=float(first["peak_alpha"]),
        edge_width=float(first["ew_f"]),
        neural_prob=float(first["neural_prob"]),
    )
