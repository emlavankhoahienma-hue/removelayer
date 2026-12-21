"""Automatic full-image detection and Reverse Alpha Blending removal of translucent Gemini corner marks (v6).

Upgrades over v5:
  - Tier-1 instant 4-corner canonical check (bottom-right, bottom-left, top-right, top-left).
  - Tier-2 100% FULL-IMAGE multi-scale pyramid scan (0..W, 0..H, scales 20..232px) — no longer
    restricted to bottom-right ROI; detects marks moved anywhere, cropped, screenshotted, flipped,
    or duplicated in collages (supports removing up to 3 verified marks per image).
  - OpenCV SIMD matchTemplate acceleration when available + 2-stage cascaded pure-NumPy fallback.
  - Ultra-strict full-image zero-FP physics proof (4-quadrant concave arc symmetry, interior step
    cancellation ratio, 4-notch concavity check, and RGB contour energy reduction — blocks painted
    anime sparkles, diamonds, circles, bokeh, and graphic icons with 0 FP).
  - SDF vector-sharp rendering, continuous sub-pixel/scale/blur refinement, plateau+gradient RGB
    color estimation, highlight saturation guard, and YCbCr 4:2:0 chroma-halo elimination.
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

_PREMULT_48_ZLIB_B64 = (
    "eNq1lqsagzAMhWMwiCHgBYbYRCeqK4ZIBYjz/q+zC99urKU5fNuvT9IkbZKKJFEVhhboGP0JcIxegZELhwrI3/TBLK9xp6bc"
    "A55zb85AH3pbBgc86Zloroy7slzf9NCqpD/jg2Ar5QvPyVcNqoAE59w9N4okmjboR+Q4fqu7gBWWR9QeBXxt9f20mJ9f50YY"
    "UdeJgkIjp4/SOrPJ5Np5HHiLOrRb63m3iFbfiT5cxr1Pt1bmiNjkenFIxlL9ql/4fhRZPL2hNB+qj6RjeeY205veMqL71T5c"
    "SyES24hZGOS+oPfRnIH/3z6VyVycbf8B9r8hMRfOBcE09Os="
)

WM_WHITE = 252.2
MAX_ALPHA_CLAMP = 0.92


def _load_canonical_alpha_48() -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(_PREMULT_48_ZLIB_B64))
    u8 = np.frombuffer(raw, dtype=np.uint8).reshape((48, 48)).astype(np.float32)
    return np.clip(u8 / WM_WHITE, 0.0, MAX_ALPHA_CLAMP)


ALPHA_48: np.ndarray = _load_canonical_alpha_48()
ALPHA_PEAK: float = float(np.max(ALPHA_48))


def _build_sdf_48(alpha_48: np.ndarray) -> np.ndarray:
    cov = np.clip(alpha_48 / ALPHA_PEAK, 0.0, 1.0)
    inside = cov >= 0.5
    in_pts = np.argwhere(inside).astype(np.float32)
    out_pts = np.argwhere(~inside).astype(np.float32)
    yy, xx = np.mgrid[0:48, 0:48].astype(np.float32)

    pts_all = np.stack([yy.ravel(), xx.ravel()], axis=1)
    d_in = np.zeros(48 * 48, dtype=np.float32)
    d_out = np.zeros(48 * 48, dtype=np.float32)
    in_flat = inside.ravel()

    in_idx = np.flatnonzero(in_flat)
    out_idx = np.flatnonzero(~in_flat)
    if len(in_idx) and len(out_idx):
        diff_io = pts_all[in_idx, None, :] - out_pts[None, :, :]
        d_in[in_idx] = np.sqrt(np.min(np.sum(diff_io * diff_io, axis=2), axis=1)) - 0.5
        diff_oi = pts_all[out_idx, None, :] - in_pts[None, :, :]
        d_out[out_idx] = np.sqrt(np.min(np.sum(diff_oi * diff_oi, axis=2), axis=1)) - 0.5

    sdf = np.where(in_flat, d_in, -d_out).reshape(48, 48).astype(np.float32)
    aa = (cov > 0.01) & (cov < 0.99)
    sdf[aa] = cov[aa] - 0.5
    return sdf


SDF_48: np.ndarray = _build_sdf_48(ALPHA_48)


@dataclass
class _IntTemplate:
    size: int
    alpha: np.ndarray
    tgx: np.ndarray
    tgy: np.ndarray
    t_energy: float
    contour: np.ndarray
    contour_f32: np.ndarray
    quad_masks: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    quad_energies: Tuple[float, float, float, float]
    sparse_pts: np.ndarray  # (N, 4): ox, oy, tgx, tgy
    pre_pts: np.ndarray     # (8, 4): 2 strongest points per quadrant for cascaded pre-filter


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


def render_alpha_sdf(
    out_size: int,
    star_size: float,
    dx: float = 0.0,
    dy: float = 0.0,
    blur_sigma: float = 0.0,
    pad: int = 0,
) -> np.ndarray:
    if (
        abs(star_size - 48.0) < 0.015
        and abs(dx) < 0.015
        and abs(dy) < 0.015
        and blur_sigma < 0.04
        and out_size == 48 + 2 * pad
    ):
        return ALPHA_48.copy() if pad == 0 else np.pad(ALPHA_48, pad, mode="constant", constant_values=0.0)

    scale = 48.0 / float(star_size)
    coords = np.arange(out_size, dtype=np.float32)
    xs = (coords - float(pad) - float(dx) + 0.5) * scale - 0.5
    ys = (coords - float(pad) - float(dy) + 0.5) * scale - 0.5
    gx, gy = np.meshgrid(xs, ys)

    x0 = np.floor(gx).astype(np.int32)
    y0 = np.floor(gy).astype(np.int32)
    fx = gx - x0
    fy = gy - y0

    def sample_sdf(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
        cx = np.clip(ix, 0, 47)
        cy = np.clip(iy, 0, 47)
        val = SDF_48[cy, cx]
        ox = np.maximum(0, -ix) + np.maximum(0, ix - 47)
        oy = np.maximum(0, -iy) + np.maximum(0, iy - 47)
        outside = np.sqrt(ox.astype(np.float32) ** 2 + oy.astype(np.float32) ** 2)
        return val - outside

    s00 = sample_sdf(x0, y0)
    s10 = sample_sdf(x0 + 1, y0)
    s01 = sample_sdf(x0, y0 + 1)
    s11 = sample_sdf(x0 + 1, y0 + 1)
    sdf = (s00 * (1.0 - fx) + s10 * fx) * (1.0 - fy) + (s01 * (1.0 - fx) + s11 * fx) * fy

    sdf_px = sdf * (float(star_size) / 48.0)
    cov = np.clip(sdf_px + 0.5, 0.0, 1.0)
    alpha = (cov * ALPHA_PEAK).astype(np.float32)
    if blur_sigma > 0.04:
        alpha = _sep_gaussian_blur(alpha, blur_sigma, mode="constant")
    alpha[alpha < 0.0025] = 0.0
    return alpha


def _get_int_template(size: int) -> _IntTemplate:
    cached = _TEMPLATE_CACHE.get(size)
    if cached is not None:
        return cached
    if len(_TEMPLATE_CACHE) > 64:
        _TEMPLATE_CACHE.clear()

    alpha = render_alpha_sdf(size, float(size), 0.0, 0.0, 0.0, pad=0)
    alpha_pad = np.pad(alpha, 2, mode="constant", constant_values=0.0)
    tgx, tgy = _sobel_xy(alpha_pad)
    mag2 = tgx * tgx + tgy * tgy
    contour = mag2 > 1e-5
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
        ys_p = ys_q[pick]
        xs_p = xs_q[pick]
        q_arr = np.stack(
            [xs_p.astype(np.float32), ys_p.astype(np.float32), tgx[ys_p, xs_p], tgy[ys_p, xs_p]],
            axis=1,
        )
        pts_list.append(q_arr)
        # 2 strongest diagonal mid-arc points per quadrant for cascaded pre-filter
        mags = tgx[ys_p, xs_p] ** 2 + tgy[ys_p, xs_p] ** 2
        top2 = np.argsort(mags)[-min(2, len(mags)) :]
        pre_list.append(q_arr[top2])

    sparse_pts = np.concatenate(pts_list, axis=0) if pts_list else np.zeros((0, 4), dtype=np.float32)
    pre_pts = np.concatenate(pre_list, axis=0) if pre_list else np.zeros((0, 4), dtype=np.float32)

    tpl = _IntTemplate(
        size=size,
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

    def to_dict(self) -> dict:
        return {
            "detected": self.detected,
            "removed": self.removed,
            "removed_count": self.removed_count if self.removed else 0,
            "bbox": [self.x, self.y, self.size, self.size] if self.detected else None,
            "all_bboxes": [list(b) for b in self.all_bboxes] if self.all_bboxes else ([[self.x, self.y, self.size, self.size]] if self.detected else []),
            "gain": round(self.gain, 4),
            "grad_ncc_before": round(self.grad_ncc_before, 4),
            "grad_ncc_after": round(self.grad_ncc_after, 4),
            "edge_ratio_after": round(self.edge_ratio_after, 4),
            "layout_tag": self.layout_tag,
            "subpixel_dx": round(self.subpixel_dx, 3),
            "subpixel_dy": round(self.subpixel_dy, 3),
            "star_size_f": round(self.star_size_f, 2),
            "blur_sigma": round(self.blur_sigma, 3),
            "wm_rgb": [round(v, 2) for v in self.wm_rgb],
        }


def _clip_grad_xy(gx: np.ndarray, gy: np.ndarray, cap: float = 26.0) -> Tuple[np.ndarray, np.ndarray]:
    mag = np.sqrt(gx * gx + gy * gy) + 1e-6
    sc = np.minimum(1.0, cap / mag)
    return (gx * sc).astype(np.float32), (gy * sc).astype(np.float32)


def _candidate_layouts(w: int, h: int) -> List[Tuple[int, int, int, str, bool]]:
    """Tier-1 canonical placements across ALL 4 corners and aspect ratios (bottom-right prioritized)."""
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

    scale_2k = float(np.sqrt((w * h) / (2720.0 * 1530.0)))
    sz_2k = int(round(48.0 * scale_2k))
    mr_2k = int(round(96.0 * scale_2k))
    if 18 <= sz_2k <= 220:
        br_specs.append((sz_2k, mr_2k, mr_2k, f"prop2k_{sz_2k}_m{mr_2k}", False))

    scale_4k = float(np.sqrt((w * h) / (2752.0 * 1536.0)))
    sz_4k = int(round(96.0 * scale_4k))
    mr_4k = int(round(192.0 * scale_4k))
    if 24 <= sz_4k <= 240:
        br_specs.append((sz_4k, mr_4k, mr_4k, f"prop4k_{sz_4k}_m{mr_4k}", False))

    scale_1k = min(w, h) / 1024.0
    sz_1k = int(round(48.0 * scale_1k))
    mr_1k = int(round(32.0 * scale_1k))
    if 18 <= sz_1k <= 220:
        br_specs.append((sz_1k, mr_1k, mr_1k, f"prop1k_{sz_1k}_m{mr_1k}", False))

    scale_lg = min(w, h) / 2048.0
    sz_lg = int(round(96.0 * scale_lg))
    mr_lg = int(round(64.0 * scale_lg))
    if 24 <= sz_lg <= 240:
        br_specs.append((sz_lg, mr_lg, mr_lg, f"proplg_{sz_lg}_m{mr_lg}", False))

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

    other_corners = [
        (48, 96, 96, "2k_48_m96"),
        (48, 32, 32, "1k_48_m32"),
        (96, 64, 64, "lg_96_m64"),
        (96, 192, 192, "4k_96_m192"),
        (96, 96, 96, "4k_96_m96"),
    ]
    for sz, m1, m2, base_tag in other_corners:
        add_cand(sz, m1, h - m2 - sz, f"bl_{base_tag}", False)
        add_cand(sz, w - m1 - sz, m2, f"tr_{base_tag}", False)
        add_cand(sz, m1, m2, f"tl_{base_tag}", False)

    return out


def _score_from_precomputed_sobel(
    gx_win: np.ndarray,
    gy_win: np.ndarray,
    luma_win: np.ndarray,
    ox: int,
    oy: int,
    size: int,
) -> Tuple[float, float]:
    tpl = _get_int_template(size)
    pw = size + 4
    pgx = gx_win[oy : oy + pw, ox : ox + pw]
    pgy = gy_win[oy : oy + pw, ox : ox + pw]
    c = tpl.contour
    dot = float(np.sum(pgx[c] * tpl.tgx[c] + pgy[c] * tpl.tgy[c]))
    pe = float(np.sum(pgx[c] ** 2 + pgy[c] ** 2)) + 1e-8
    ncc = dot / math.sqrt(pe * tpl.t_energy)
    d_luma = dot / tpl.t_energy

    # Huber-clipped gradient correlation prevents high-contrast lines crossing the mark from swamping NCC
    rgx, rgy = _clip_grad_xy(pgx, pgy, 26.0)
    rdot = float(np.sum(rgx[c] * tpl.tgx[c] + rgy[c] * tpl.tgy[c]))
    rpe = float(np.sum(rgx[c] ** 2 + rgy[c] ** 2)) + 1e-8
    rncc = rdot / math.sqrt(rpe * tpl.t_energy)
    if rncc > ncc and rdot > 0:
        ncc = rncc
        d_luma = max(d_luma, rdot / tpl.t_energy)

    patch = luma_win[oy : oy + pw, ox : ox + pw]
    if float(np.max(patch)) >= 252.5:
        unclip = c & (patch < 251.5)
        t_u = float(np.sum(tpl.tgx[unclip] ** 2 + tpl.tgy[unclip] ** 2))
        if t_u >= 0.06 * tpl.t_energy and int(np.count_nonzero(unclip)) >= 14:
            dot_u = float(np.sum(pgx[unclip] * tpl.tgx[unclip] + pgy[unclip] * tpl.tgy[unclip]))
            pe_u = float(np.sum(pgx[unclip] ** 2 + pgy[unclip] ** 2)) + 1e-8
            ncc_u = dot_u / math.sqrt(pe_u * t_u)
            min_req = 0.52 if t_u < 0.16 * tpl.t_energy else -1.0
            if ncc_u > ncc and dot_u > 0 and ncc_u >= min_req:
                return ncc_u, dot_u / t_u
    return ncc, d_luma


def _score_int_patch(
    luma: np.ndarray,
    x: int,
    y: int,
    size: int,
) -> Tuple[float, float, float, float, Tuple[float, float, float, float], Tuple[float, float, float, float]]:
    tpl = _get_int_template(size)
    pw = size + 4
    patch_pad = _extract_padded_patch(luma, x - 2, y - 2, pw, pw)
    pgx, pgy = _sobel_xy(patch_pad)

    c = tpl.contour
    dot = float(np.sum(pgx[c] * tpl.tgx[c] + pgy[c] * tpl.tgy[c]))
    p_energy = float(np.sum(pgx[c] * pgx[c] + pgy[c] * pgy[c])) + 1e-8
    grad_ncc = dot / math.sqrt(p_energy * tpl.t_energy)
    delta_luma = dot / tpl.t_energy

    rgx, rgy = _clip_grad_xy(pgx, pgy, 26.0)
    rdot = float(np.sum(rgx[c] * tpl.tgx[c] + rgy[c] * tpl.tgy[c]))
    rpe = float(np.sum(rgx[c] ** 2 + rgy[c] ** 2)) + 1e-8
    rncc = rdot / math.sqrt(rpe * tpl.t_energy)
    if rncc > grad_ncc and rdot > 0:
        grad_ncc = rncc
        delta_luma = max(delta_luma, rdot / tpl.t_energy)

    if float(np.max(patch_pad)) >= 252.5:
        unclip = c & (patch_pad < 251.5)
        t_u = float(np.sum(tpl.tgx[unclip] ** 2 + tpl.tgy[unclip] ** 2))
        if t_u >= 0.06 * tpl.t_energy and int(np.count_nonzero(unclip)) >= 14:
            dot_u = float(np.sum(pgx[unclip] * tpl.tgx[unclip] + pgy[unclip] * tpl.tgy[unclip]))
            pe_u = float(np.sum(pgx[unclip] ** 2 + pgy[unclip] ** 2)) + 1e-8
            ncc_u = dot_u / math.sqrt(pe_u * t_u)
            min_req = 0.52 if t_u < 0.16 * tpl.t_energy else -1.0
            if ncc_u > grad_ncc and dot_u > 0 and ncc_u >= min_req:
                grad_ncc = ncc_u
                delta_luma = dot_u / t_u

    patch = patch_pad[2:-2, 2:-2]
    bg_mask = tpl.alpha < 0.005
    bg_med = float(np.median(patch[bg_mask])) if np.any(bg_mask) else float(np.median(patch))

    q_nccs: List[float] = []
    q_bgs: List[float] = []
    for qm, qe in zip(tpl.quad_masks, tpl.quad_energies):
        qd = float(np.sum(pgx[qm] * tpl.tgx[qm] + pgy[qm] * tpl.tgy[qm]))
        qpe = float(np.sum(pgx[qm] * pgx[qm] + pgy[qm] * pgy[qm])) + 1e-8
        q_nccs.append(qd / math.sqrt(qpe * qe))
        q_bgs.append(float(np.median(patch_pad[qm])) if np.any(qm) else bg_med)

    return grad_ncc, delta_luma, bg_med, p_energy, tuple(q_nccs), tuple(q_bgs)  # type: ignore[return-value]


def _quad_symmetry_ok(
    q_nccs: Tuple[float, float, float, float],
    q_bgs: Tuple[float, float, float, float],
    strict: bool,
) -> bool:
    active_nccs = [n for n, bg in zip(q_nccs, q_bgs) if bg < 236.0]
    if len(active_nccs) == 0:
        active_nccs = [n for n, bg in zip(q_nccs, q_bgs) if bg < 252.5]
        if len(active_nccs) == 0:
            active_nccs = list(q_nccs)

    active_sorted = sorted(active_nccs, reverse=True)
    if strict:
        if len(active_sorted) >= 4:
            return (
                active_sorted[2] >= 0.34
                and active_sorted[3] >= 0.16
                and float(np.median(active_sorted)) >= 0.44
            )
        if len(active_sorted) >= 2:
            return active_sorted[1] >= 0.40 and active_sorted[-1] >= 0.24
        return active_sorted[0] >= 0.65
    else:
        if len(active_sorted) >= 4:
            return active_sorted[2] >= 0.18 and active_sorted[3] >= 0.02
        if len(active_sorted) >= 2:
            return active_sorted[1] >= 0.26
        return active_sorted[0] >= 0.45


def _downsample_2x(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    h2, w2 = h // 2, w // 2
    if h2 < 2 or w2 < 2:
        return img
    t = img[: h2 * 2, : w2 * 2]
    return 0.25 * (t[0::2, 0::2] + t[0::2, 1::2] + t[1::2, 0::2] + t[1::2, 1::2])


def _scan_full_image_multiscale(luma: np.ndarray, max_peaks: int = 8) -> List[Tuple[int, int, int, float, str]]:
    """Tier-2 100% FULL-IMAGE multi-scale pyramid scan (0..W, 0..H, sizes 20..232px).

    Uses OpenCV SIMD matchTemplate when available (~25-65ms on 2K/4K!) or cascaded sparse-contour NumPy fallback.
    """
    h, w = luma.shape
    min_dim = min(w, h)
    max_dim = max(w, h)

    # Build full-image pyramid levels (padded 2px so marks touching the image border are detected cleanly!)
    pyr_levels: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def build_lvl(plane: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = np.pad(plane, 2, mode="edge")
        gx, gy = _sobel_xy(p)
        g2 = (gx * gx + gy * gy).astype(np.float32)
        return gx.astype(np.float32), gy.astype(np.float32), g2

    if max_dim <= 1400:
        pyr_levels[1] = build_lvl(luma)
    l2 = _downsample_2x(luma)
    pyr_levels[2] = build_lvl(l2)
    l4 = _downsample_2x(l2)
    pyr_levels[4] = build_lvl(l4)
    if min_dim >= 1200:
        l8 = _downsample_2x(l4)
        pyr_levels[8] = build_lvl(l8)

    min_full_sz = max(22, int(round(0.015 * min_dim)))
    scales = [22, 26, 28, 32, 36, 42, 48, 56, 64, 74, 86, 96, 112, 128, 144, 164, 192, 224, 256]
    raw_peaks: List[Tuple[float, int, int, int]] = []
    use_cv2 = _cv2 is not None

    for sz in scales:
        if sz < min_full_sz or sz > min_dim - 2:
            continue
        if sz >= 160 and 8 in pyr_levels and min(pyr_levels[8][0].shape) >= (sz // 8) + 6:
            pyr = 8
            psz = max(12, int(round(sz / 8.0)))
            step = 1
        elif sz >= 56 and min(pyr_levels[4][0].shape) >= (sz // 4) + 6:
            pyr = 4
            psz = max(12, int(round(sz / 4.0)))
            step = 1
        elif sz >= 26 and min(pyr_levels[2][0].shape) >= (sz // 2) + 6:
            pyr = 2
            psz = max(12, int(round(sz / 2.0)))
            step = 1 if use_cv2 else (2 if max_dim > 1500 and sz >= 32 else 1)
        elif 1 in pyr_levels:
            pyr = 1
            psz = sz
            step = 1 if use_cv2 else 2
        else:
            pyr = 2
            psz = max(11, int(round(sz / 2.0)))
            step = 1

        gx_p, gy_p, g2_p = pyr_levels[pyr]
        tpl = _get_int_template(psz)
        pw = psz + 4
        ph_arr, pw_arr = gx_p.shape
        max_y = ph_arr - pw + 1
        max_x = pw_arr - pw + 1
        if max_y <= 0 or max_x <= 0:
            continue

        if use_cv2 and step == 1:
            dot_map = _cv2.matchTemplate(gx_p, tpl.tgx, _cv2.TM_CCORR) + _cv2.matchTemplate(gy_p, tpl.tgy, _cv2.TM_CCORR)
            pe_map = _cv2.matchTemplate(g2_p, tpl.contour_f32, _cv2.TM_CCORR)
            c_cnt = max(1.0, float(np.sum(tpl.contour_f32)))
            ncc_map = dot_map / np.sqrt(np.maximum(pe_map, 2.0 * c_cnt) * tpl.t_energy)
            ncc_map = np.clip(ncc_map, -1.0, 1.0)
            grid_h, grid_w = ncc_map.shape
        else:
            # Pure-NumPy 2-stage cascaded sparse contour scan
            pts = tpl.sparse_pts
            if len(pts) == 0:
                continue
            grid_h = (max_y + step - 1) // step
            grid_w = (max_x + step - 1) // step
            dot_map = np.zeros((grid_h, grid_w), dtype=np.float32)
            pe_map = np.full((grid_h, grid_w), 1e-6, dtype=np.float32)
            t_en = float(np.sum(pts[:, 2] ** 2 + pts[:, 3] ** 2)) + 1e-8

            for ox_f, oy_f, tx, ty in pts:
                ox = int(ox_f)
                oy = int(oy_f)
                gx_s = gx_p[oy : oy + max_y : step, ox : ox + max_x : step]
                gy_s = gy_p[oy : oy + max_y : step, ox : ox + max_x : step]
                dot_map += gx_s * tx + gy_s * ty
                pe_map += g2_p[oy : oy + max_y : step, ox : ox + max_x : step]
            ncc_map = dot_map / np.sqrt(pe_map * t_en)

        # Extract up to 3 spatially distinct peaks across the entire image for this scale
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
            ] = -1.0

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


def _scan_roi_multiscale(luma: np.ndarray, max_peaks: int = 8) -> List[Tuple[int, int, int, float, str]]:
    """Backwards-compatible alias pointing to the v6 full-image multi-scale scanner."""
    return _scan_full_image_multiscale(luma, max_peaks=max_peaks)


def _estimate_smooth_surround(rgb_patch: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    known = alpha < 0.005
    if np.all(known) or not np.any(known):
        return rgb_patch.copy()
    surf = rgb_patch.copy()
    for c in range(3):
        med_c = float(np.median(rgb_patch[..., c][known]))
        surf[..., c][~known] = med_c
    unk = ~known
    for _ in range(16):
        p = np.pad(surf, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        surf[unk] = avg[unk]
    return surf


def _estimate_wm_rgb_and_invert(
    rgb_patch: np.ndarray,
    alpha: np.ndarray,
    tgx: np.ndarray,
    tgy: np.ndarray,
    contour: np.ndarray,
    is_native_48: bool,
    surround_rgb: np.ndarray,
    blur_sigma: float = 0.0,
) -> Tuple[np.ndarray, Tuple[float, float, float], np.ndarray]:
    a_eff = np.clip(alpha, 0.0, MAX_ALPHA_CLAMP)
    inv_1ma = 1.0 / np.maximum(1.0 - a_eff, 1.0 - MAX_ALPHA_CLAMP)
    beta = a_eff * inv_1ma
    bgx, bgy = _sobel_xy(beta)
    b_mag2 = bgx * bgx + bgy * bgy
    b_mask = b_mag2 > 1e-5

    bg_mask = a_eff < 0.005
    a_max = float(np.max(a_eff))
    core_mask = a_eff >= max(0.18, 0.72 * a_max)

    w_raw = np.zeros(3, dtype=np.float32)
    ch_ncc = np.zeros(3, dtype=np.float32)
    ch_bg = np.zeros(3, dtype=np.float32)
    ch_unclipped = np.zeros(3, dtype=bool)
    t_total_en = float(np.sum(tgx[contour] ** 2 + tgy[contour] ** 2)) + 1e-8

    for c in range(3):
        plane = rgb_patch[..., c]
        surr_c = surround_rgb[..., c]
        bg_c = float(np.median(plane[bg_mask])) if np.any(bg_mask) else float(np.median(plane))
        ch_bg[c] = bg_c

        pgx, pgy = _sobel_xy(plane)
        valid = contour & (plane < 251.5)
        t_en_v = float(np.sum(tgx[valid] ** 2 + tgy[valid] ** 2))
        if t_en_v < 0.06 * t_total_en or int(np.count_nonzero(valid)) < 12:
            w_raw[c] = WM_WHITE
            ch_ncc[c] = 0.0
            ch_unclipped[c] = False
            continue

        dot_c = float(np.sum(pgx[valid] * tgx[valid] + pgy[valid] * tgy[valid]))
        pe_c = float(np.sum(pgx[valid] ** 2 + pgy[valid] ** 2)) + 1e-8
        ncc_c = dot_c / math.sqrt(pe_c * t_en_v)
        ch_ncc[c] = ncc_c
        ch_unclipped[c] = True

        bg_valid = float(np.median(surr_c[valid])) if np.any(valid) else bg_c
        delta_c = dot_c / t_en_v
        w_grad = bg_valid + delta_c
        rec0 = (plane - a_eff * w_grad) * inv_1ma
        rgx, rgy = _sobel_xy(rec0)
        b_valid = b_mask & (plane < 251.5)
        b_en = float(np.sum(b_mag2[b_valid]))
        if b_en > 1e-6:
            dw = float(np.sum(rgx[b_valid] * bgx[b_valid] + rgy[b_valid] * bgy[b_valid])) / b_en
            w_grad = w_grad + dw

        core_v = core_mask & (plane < 251.5)
        if np.count_nonzero(core_v) >= 16:
            w_core_samples = surr_c[core_v] + (plane[core_v] - surr_c[core_v]) / np.maximum(a_eff[core_v], 0.05)
            w_plat = float(np.median(w_core_samples))
            div = abs(w_grad - w_plat)
            if blur_sigma >= 0.15 or div > 14.0:
                plat_wt = 0.78 if (blur_sigma >= 0.25 or div > 22.0) else 0.60
                w_est = plat_wt * w_plat + (1.0 - plat_wt) * w_grad
            else:
                w_est = 0.35 * w_plat + 0.65 * w_grad
        else:
            w_est = w_grad

        w_raw[c] = float(np.clip(w_est, max(110.0, bg_valid + 1.0), 390.0))

    active_idx = np.flatnonzero(ch_unclipped & (ch_ncc > 0.22))
    w_final = w_raw.copy()

    if len(active_idx) > 0:
        active_vals = w_raw[active_idx]
        spread = float(np.max(active_vals) - np.min(active_vals))
        max_dev_252 = float(np.max(np.abs(active_vals - WM_WHITE)))
        if is_native_48 and max_dev_252 <= 12.0 and spread <= 14.0:
            w_final[active_idx] = WM_WHITE
        elif (not is_native_48) and max_dev_252 <= 10.5 and spread <= 13.0:
            w_final[active_idx] = WM_WHITE
        else:
            weights = np.maximum(0.0, ch_ncc[active_idx]) ** 2
            w_mean = float(np.sum(active_vals * weights) / (np.sum(weights) + 1e-8))
            for c in range(3):
                if ch_unclipped[c]:
                    snr_trust = float(np.clip((ch_ncc[c] - 0.18) / 0.42, 0.0, 1.0))
                    w_final[c] = snr_trust * w_raw[c] + (1.0 - snr_trust) * w_mean
                else:
                    w_final[c] = min(255.0, max(ch_bg[c], w_mean))
    else:
        w_final[:] = WM_WHITE

    # Helper to apply highlight-saturation-guarded reverse blend for any (a_map, w_vec)
    def _invert_with_guard(a_map: np.ndarray, w_vec: np.ndarray) -> np.ndarray:
        inv_m = 1.0 / np.maximum(1.0 - a_map, 1.0 - MAX_ALPHA_CLAMP)
        r_out = (rgb_patch - a_map[..., None] * w_vec.reshape(1, 1, 3)) * inv_m[..., None]
        if np.any((rgb_patch >= 252.5) & (a_map[..., None] > 0.005)):
            for ci in range(3):
                p_c = rgb_patch[..., ci]
                r_c = r_out[..., ci]
                s_c = surround_rgb[..., ci]
                near_sat = (p_c >= 252.5) & (a_map > 0.005)
                if not np.any(near_sat):
                    continue
                sat_w = np.clip((p_c - 252.5) / 2.5, 0.0, 1.0)
                surr_sat = np.clip((s_c - 249.0) / 6.0, 0.0, 1.0)
                guard_floor = np.minimum(p_c, s_c) - 1.0
                r_c = r_c * (1.0 - sat_w * surr_sat) + np.maximum(r_c, guard_floor) * (sat_w * surr_sat)
                hard_clip = (p_c >= 253.5) & (a_map > 0.04) & (s_c < 252.0)
                if np.any(hard_clip):
                    clip_mix = np.clip((p_c - 252.5) / 2.5, 0.0, 1.0) * 0.72
                    r_c = np.where(hard_clip, r_c * (1.0 - clip_mix) + np.maximum(r_c, s_c) * clip_mix, r_c)
                r_out[..., ci] = r_c
        return np.clip(r_out, 0.0, 255.0)

    rec = _invert_with_guard(a_eff, w_final)

    # Variable peak-opacity branch for Classic Gemini / Imagen 3 marks (peak alpha ~0.45..0.78 instead of 0.305)
    # Triggered when neutral white at fixed k=0.305 implies W > 272 (physically impossible white -> higher opacity k!)
    y_orig_p = 0.2126 * rgb_patch[..., 0] + 0.7152 * rgb_patch[..., 1] + 0.0722 * rgb_patch[..., 2]
    cm_eval = contour & (y_orig_p < 252.0)
    if (not is_native_48) and a_max > 0.05 and len(active_idx) >= 2 and float(np.median(w_final[active_idx])) > 272.0 and np.count_nonzero(cm_eval) >= 16:
        a_unit = np.clip(a_eff / a_max, 0.0, 1.0)
        k_ch: List[float] = []
        for ci in active_idx:
            bg_c = float(ch_bg[ci])
            if bg_c >= 225.0:
                continue
            pl_c = rgb_patch[..., ci]
            sc_c = surround_rgb[..., ci]
            core_v = core_mask & (pl_c < 252.5)
            if np.count_nonzero(core_v) >= 16:
                k_samples = (pl_c[core_v] - sc_c[core_v]) / (np.maximum(18.0, 253.5 - sc_c[core_v]) * np.maximum(a_unit[core_v], 0.25))
                k_ch.append(float(np.median(k_samples)))
            else:
                k_ch.append(float((w_raw[ci] - bg_c) * a_max / max(18.0, 253.5 - bg_c)))
        if len(k_ch) >= 2:
            k_med = float(np.median(k_ch))
            k_spread = float(np.max(k_ch) - np.min(k_ch))
            # Strict neutral-white translucent range [0.37, 0.80] blocks opaque painted stars (k >= 0.90) & colored icons
            if 0.37 <= k_med <= 0.80 and k_spread <= 0.14:
                t_en_c = float(np.sum(tgx[cm_eval] ** 2 + tgy[cm_eval] ** 2)) + 1e-8
                y_fit = 0.2126 * rec[..., 0] + 0.7152 * rec[..., 1] + 0.0722 * rec[..., 2]
                fgx, fgy = _clip_grad_xy(*_sobel_xy(y_fit), 26.0)
                e_best_v = float(np.sum(fgx[cm_eval] ** 2 + fgy[cm_eval] ** 2)) + 1e-8
                surr_y_p = 0.2126 * surround_rgb[..., 0] + 0.7152 * surround_rgb[..., 1] + 0.0722 * surround_rgb[..., 2]
                if np.any(core_mask):
                    cb0 = float(np.median(y_fit[core_mask] - surr_y_p[core_mask]))
                    e_best_v += (cb0 * cb0) * float(np.count_nonzero(cm_eval)) * 0.25

                w_var = np.array([253.5, 253.5, 253.5], dtype=np.float32)
                best_var = None
                for dk in (-0.04, -0.02, 0.0, 0.02, 0.04):
                    kt = float(np.clip(k_med + dk, 0.36, 0.82))
                    at = np.clip(a_unit * kt, 0.0, MAX_ALPHA_CLAMP)
                    rt = _invert_with_guard(at, w_var)
                    yt = 0.2126 * rt[..., 0] + 0.7152 * rt[..., 1] + 0.0722 * rt[..., 2]
                    vgx, vgy = _clip_grad_xy(*_sobel_xy(yt), 26.0)
                    ev = float(np.sum(vgx[cm_eval] ** 2 + vgy[cm_eval] ** 2)) + 1e-8
                    if np.any(core_mask):
                        cbv = float(np.median(yt[core_mask] - surr_y_p[core_mask]))
                        ev += (cbv * cbv) * float(np.count_nonzero(cm_eval)) * 0.25
                    if ev < e_best_v * 0.94:
                        e_best_v = ev
                        best_var = (rt, at, w_var)
                if best_var is not None:
                    rec, a_eff, w_final = best_var[0], best_var[1], best_var[2].copy()

    # Canonical neutral-white anchor guard (for standard ~0.305 alpha): prevents dark nearby borders from overshooting
    if float(np.max(a_eff)) <= ALPHA_PEAK * 1.15 and float(np.max(np.abs(w_final - WM_WHITE))) > 10.0:
        rec_c = _invert_with_guard(a_eff, np.array([WM_WHITE, WM_WHITE, WM_WHITE], dtype=np.float32))
        if np.count_nonzero(cm_eval) >= 16:
            t_en_c = float(np.sum(tgx[cm_eval] ** 2 + tgy[cm_eval] ** 2)) + 1e-8
            y_fit = 0.2126 * rec[..., 0] + 0.7152 * rec[..., 1] + 0.0722 * rec[..., 2]
            y_can = 0.2126 * rec_c[..., 0] + 0.7152 * rec_c[..., 1] + 0.0722 * rec_c[..., 2]
            fgx, fgy = _clip_grad_xy(*_sobel_xy(y_fit), 26.0)
            cgx, cgy = _clip_grad_xy(*_sobel_xy(y_can), 26.0)
            e_fit = float(np.sum(fgx[cm_eval] ** 2 + fgy[cm_eval] ** 2)) + 1e-8
            e_can = float(np.sum(cgx[cm_eval] ** 2 + cgy[cm_eval] ** 2)) + 1e-8
            ncc_fit = float(np.sum(fgx[cm_eval] * tgx[cm_eval] + fgy[cm_eval] * tgy[cm_eval])) / math.sqrt(e_fit * t_en_c)
            ncc_can = float(np.sum(cgx[cm_eval] * tgx[cm_eval] + cgy[cm_eval] * tgy[cm_eval])) / math.sqrt(e_can * t_en_c)
            if (e_can <= e_fit * 1.04) or (ncc_fit < -0.22 and abs(ncc_can) < abs(ncc_fit) - 0.12):
                rec = rec_c
                w_final[:] = WM_WHITE

    return rec, (float(w_final[0]), float(w_final[1]), float(w_final[2])), a_eff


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
    luma_full: np.ndarray,
    x0: int,
    y0: int,
    sz0: int,
    is_canonical_48: bool,
) -> Tuple[int, int, int, float, float, float, float, np.ndarray, Tuple[float, float, float]]:
    h, w = rgb_full.shape[:2]

    max_ds = 0 if is_canonical_48 else max(6, int(round(sz0 * 0.22)))
    max_sz = min(240, sz0 + max_ds)
    min_sz = max(18, sz0 - max_ds)
    r_pos = 5 if sz0 >= 120 else (4 if sz0 >= 56 else 3)
    margin = max_ds + r_pos + 6

    wx0 = x0 - margin
    wy0 = y0 - margin
    win_sz = max_sz + 2 * margin + 4
    luma_win = _extract_padded_patch(luma_full, wx0, wy0, win_sz, win_sz)
    gx_win, gy_win = _sobel_xy(luma_win)

    def win_score(px: int, py: int, psz: int) -> float:
        ox = (px - 2) - wx0
        oy = (py - 2) - wy0
        if ox < 0 or oy < 0 or ox + psz + 4 > win_sz or oy + psz + 4 > win_sz:
            return -1.0
        return _score_from_precomputed_sobel(gx_win, gy_win, luma_win, ox, oy, psz)[0]

    best_x, best_y, best_sz = x0, y0, sz0
    best_ncc = win_score(best_x, best_y, best_sz)

    if not (is_canonical_48 and best_ncc >= 0.88):
        for dy in range(-r_pos, r_pos + 1):
            for dx in range(-r_pos, r_pos + 1):
                nx, ny = x0 + dx, y0 + dy
                if nx < 0 or ny < 0 or nx + best_sz > w or ny + best_sz > h:
                    continue
                sc = win_score(nx, ny, best_sz)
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
                    sc = win_score(nx, ny, sz_t)
                    if sc > best_ncc + 0.004:
                        best_ncc = sc
                        best_x, best_y, best_sz = nx, ny, sz_t

        # Fast-exit on false peaks BEFORE fine search & continuous coordinate descent!
        if best_ncc < 0.30:
            return best_x, best_y, best_sz, 0.0, 0.0, float(best_sz), 0.0, np.zeros((1, 1, 3), dtype=np.float32), (WM_WHITE, WM_WHITE, WM_WHITE), ALPHA_PEAK

        anchor_x, anchor_y, anchor_sz = best_x, best_y, best_sz
        for sz_t in range(max(min_sz, anchor_sz - 2), min(max_sz, anchor_sz + 2) + 1):
            sh = int(round((anchor_sz - sz_t) * 0.5))
            for dy in (-2, -1, 0, 1, 2):
                for dx in (-2, -1, 0, 1, 2):
                    nx = anchor_x + sh + dx
                    ny = anchor_y + sh + dy
                    if nx < 0 or ny < 0 or nx + sz_t > w or ny + sz_t > h:
                        continue
                    sc = win_score(nx, ny, sz_t)
                    if sc > best_ncc + 0.003:
                        best_ncc = sc
                        best_x, best_y, best_sz = nx, ny, sz_t

    pad = 6
    out_sz = best_sz + 2 * pad
    rgb_patch = _extract_padded_patch(rgb_full, best_x - pad, best_y - pad, out_sz, out_sz)

    alpha_init = render_alpha_sdf(out_sz, float(best_sz), 0.0, 0.0, 0.0, pad=pad)
    surround_rgb = _estimate_smooth_surround(rgb_patch, alpha_init)

    tgx_ref, tgy_ref = _sobel_xy(alpha_init)
    eval_band = (tgx_ref * tgx_ref + tgy_ref * tgy_ref) > 1e-5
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

    core_eval = alpha_init >= 0.72 * ALPHA_PEAK
    luma_patch = (0.2126 * rgb_patch[..., 0] + 0.7152 * rgb_patch[..., 1] + 0.0722 * rgb_patch[..., 2]).astype(np.float32)
    surr_luma = (0.2126 * surround_rgb[..., 0] + 0.7152 * surround_rgb[..., 1] + 0.0722 * surround_rgb[..., 2]).astype(np.float32)
    pgx0, pgy0 = _sobel_xy(luma_patch)
    e_before = float(np.sum(pgx0[eb] ** 2 + pgy0[eb] ** 2)) + 1e-8

    def eval_objective(dx_f: float, dy_f: float, sz_f: float, sig_f: float) -> Tuple[float, np.ndarray, Tuple[float, float, float], np.ndarray]:
        a = render_alpha_sdf(out_sz, sz_f, dx_f, dy_f, sig_f, pad=pad)
        tgx, tgy = _sobel_xy(a)
        cont = (tgx * tgx + tgy * tgy) > 1e-5
        is_nat = (best_sz == 48 and abs(sz_f - 48.0) < 0.02 and abs(dx_f) < 0.02 and abs(dy_f) < 0.02 and sig_f < 0.04)
        rec, wm_rgb, a_eff = _estimate_wm_rgb_and_invert(rgb_patch, a, tgx, tgy, cont, is_nat, surround_rgb, blur_sigma=sig_f)
        rec_y = (0.2126 * rec[..., 0] + 0.7152 * rec[..., 1] + 0.0722 * rec[..., 2]).astype(np.float32)
        rgx, rgy = _sobel_xy(rec_y)
        e_grad = float(np.sum(rgx[eb] ** 2 + rgy[eb] ** 2))
        if np.any(core_eval):
            core_bias = float(np.median(rec_y[core_eval] - surr_luma[core_eval]))
            e_core = (core_bias * core_bias) * float(np.count_nonzero(eb)) * 0.20
        else:
            e_core = 0.0
        return e_grad + e_core, rec, wm_rgb, a_eff

    cur_dx, cur_dy, cur_sz, cur_sig = 0.0, 0.0, float(best_sz), 0.0
    best_e, best_rec, best_wm, best_a = eval_objective(cur_dx, cur_dy, cur_sz, cur_sig)

    # Only fast-skip continuous sub-pixel refinement on exact native-48 low-opacity marks; resized/high-opacity marks refine to sub-pixel!
    early_thresh = 0.08 if (best_sz == 48 and float(np.max(best_a)) <= ALPHA_PEAK * 1.15) else 0.012
    if (best_e / e_before) <= early_thresh:
        best_rec = _ycbcr_chroma_alpha_refine(rgb_patch, best_rec, best_a, best_wm, eb)
        return best_x, best_y, best_sz, cur_dx, cur_dy, cur_sz, cur_sig, best_rec, best_wm, float(np.max(best_a))

    native_e = best_e
    max_sig = min(1.15, max(0.55, 0.034 * best_sz))
    sig_cands = tuple(s for s in (0.0, 0.35, 0.70, 1.05) if s <= max_sig + 1e-3)
    for step_xy, step_sz, sig_grid in (
        (0.35, 0.60, sig_cands),
        (0.15, 0.25, None),
    ):
        for cand_dx in (cur_dx - step_xy, cur_dx + step_xy):
            if abs(cand_dx) > 1.4:
                continue
            e, rec, wm, a_e = eval_objective(cand_dx, cur_dy, cur_sz, cur_sig)
            if e < best_e * 0.990:
                best_e, best_rec, best_wm, best_a, cur_dx = e, rec, wm, a_e, cand_dx
        for cand_dy in (cur_dy - step_xy, cur_dy + step_xy):
            if abs(cand_dy) > 1.4:
                continue
            e, rec, wm, a_e = eval_objective(cur_dx, cand_dy, cur_sz, cur_sig)
            if e < best_e * 0.990:
                best_e, best_rec, best_wm, best_a, cur_dy = e, rec, wm, a_e, cand_dy
        for ds in (-step_sz, step_sz):
            moved = False
            for _ in range(6):
                cand_sz = cur_sz + ds
                if cand_sz < 16.0 or cand_sz > 240.0 or abs(cand_sz - best_sz) > max(2.2, best_sz * 0.07):
                    break
                cdx = cur_dx - ds * 0.5
                cdy = cur_dy - ds * 0.5
                e, rec, wm, a_e = eval_objective(cdx, cdy, cand_sz, cur_sig)
                if e < best_e * 0.988:
                    best_e, best_rec, best_wm, best_a = e, rec, wm, a_e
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
                e, rec, wm, a_e = eval_objective(cur_dx, cur_dy, cur_sz, csig)
                if e < best_e * 0.965:
                    best_e, best_rec, best_wm, best_a, cur_sig = e, rec, wm, a_e, csig
        else:
            for dsig in (-0.20, 0.20):
                csig = max(0.0, min(max_sig, cur_sig + dsig))
                if abs(csig - cur_sig) < 1e-3:
                    continue
                e, rec, wm, a_e = eval_objective(cur_dx, cur_dy, cur_sz, csig)
                if e < best_e * 0.985:
                    best_e, best_rec, best_wm, best_a, cur_sig = e, rec, wm, a_e, csig

    if best_sz == 48 and best_e >= native_e * 0.93:
        cur_dx, cur_dy, cur_sz, cur_sig = 0.0, 0.0, 48.0, 0.0
        best_e, best_rec, best_wm, best_a = eval_objective(0.0, 0.0, 48.0, 0.0)

    best_rec = _ycbcr_chroma_alpha_refine(rgb_patch, best_rec, best_a, best_wm, eb)
    return best_x, best_y, best_sz, cur_dx, cur_dy, cur_sz, cur_sig, best_rec, best_wm, float(np.max(best_a))


def _apply_contour_ringing_dampener(
    rec_patch: np.ndarray,
    alpha: np.ndarray,
    blur_sigma: float,
    edge_ratio: float,
    peak_alpha: float = ALPHA_PEAK,
) -> np.ndarray:
    high_op = peak_alpha > ALPHA_PEAK * 1.18
    if (not high_op) and blur_sigma < 0.15 and edge_ratio < 0.04:
        return rec_patch

    h, w = alpha.shape
    a_norm = alpha / max(float(np.max(alpha)), 1e-5)
    star = a_norm > 0.05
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
    bg_grad = float(np.median(gmag[bg_ext])) + 0.8 if np.any(bg_ext) else 2.0
    band_grad = float(np.median(gmag[contour_band]))
    excess = band_grad / bg_grad

    if (not high_op) and blur_sigma < 0.15 and edge_ratio < 0.16 and excess < 1.38:
        return rec_patch
    if (not high_op) and excess < 1.15 and blur_sigma < 0.25 and edge_ratio < 0.22:
        return rec_patch

    # For high-opacity resized/JPEG marks (e.g. classic Gemini k~0.50), interpolate the 1.5px transition rim from clean non-rim neighbors!
    if high_op:
        rim_core = (a_norm > 0.015) & (a_norm < 0.92)
        rim = rim_core | contour_band
        rim_d = rim.copy()
        rim_d[1:, :] |= rim[:-1, :]
        rim_d[:-1, :] |= rim[1:, :]
        rim_d[:, 1:] |= rim[:, :-1]
        rim_d[:, :-1] |= rim[:, 1:]
        valid_f = (~rim_d).astype(np.float32)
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
        out = rec_patch.copy()
        out[rim_d] = rec_patch[rim_d] * 0.12 + interp[rim_d] * 0.88
        return np.clip(out, 0.0, 255.0)

    strength = float(np.clip(0.32 * max(0.0, excess - 0.85) + 0.25 * min(1.0, blur_sigma), 0.18, 0.62))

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
    c_strength = min(0.80, strength * 1.40)
    cb_mix = np.where(contour_band, cb * (1.0 - c_strength) + cb_s * c_strength, cb)
    cr_mix = np.where(contour_band, cr * (1.0 - c_strength) + cr_s * c_strength, cr)

    out = rec_patch.copy()
    out[..., 0] = np.where(contour_band, np.clip(y_mix + 1.402 * cr_mix, 0.0, 255.0), out[..., 0])
    out[..., 1] = np.where(contour_band, np.clip(y_mix - 0.344136 * cb_mix - 0.714136 * cr_mix, 0.0, 255.0), out[..., 1])
    out[..., 2] = np.where(contour_band, np.clip(y_mix + 1.772 * cb_mix, 0.0, 255.0), out[..., 2])
    return out


def _verify_and_extract_removal(
    rgb_arr: np.ndarray,
    luma: np.ndarray,
    cx0: int,
    cy0: int,
    csz0: int,
    ctag: str,
    is_canon: bool,
) -> Tuple[Optional[dict], float]:
    """Refine candidate and run strict physical proof gates (returns (removal_payload, grad_ncc_before))."""
    is_canon_48 = is_canon and csz0 == 48
    bx, by, bsz, dx_f, dy_f, sz_f, sig_f, rec_pad, wm_rgb, peak_alpha = _refine_continuous_params(
        rgb_arr, luma, cx0, cy0, csz0, is_canon_48
    )
    if rec_pad.shape[0] < 4:
        return None, 0.0

    pad = 6
    out_sz = bsz + 2 * pad
    alpha_ref = render_alpha_sdf(out_sz, sz_f, dx_f, dy_f, sig_f, pad=pad)
    tgx, tgy = _sobel_xy(alpha_ref)
    t_mag2 = tgx * tgx + tgy * tgy
    contour = t_mag2 > 1e-5
    t_energy = float(np.sum(t_mag2[contour])) + 1e-8

    rgb_before_pad = _extract_padded_patch(rgb_arr, bx - pad, by - pad, out_sz, out_sz)
    luma_before_pad = (
        0.2126 * rgb_before_pad[..., 0]
        + 0.7152 * rgb_before_pad[..., 1]
        + 0.0722 * rgb_before_pad[..., 2]
    ).astype(np.float32)

    # On bright chromatic backgrounds (pastel yellow/cream/cyan/pink where Y ~ 230..252),
    # min(R,G,B) obeys the exact same linear alpha-blend law with far stronger contrast.
    use_min_rgb = False
    probe_before_pad = luma_before_pad
    bg_probe_luma = float(np.median(luma_before_pad[alpha_ref < 0.005])) if np.any(alpha_ref < 0.005) else 128.0
    if bg_probe_luma >= 224.0:
        min_rgb_pad = np.min(rgb_before_pad, axis=-1).astype(np.float32)
        bg_min_rgb = float(np.median(min_rgb_pad[alpha_ref < 0.005])) if np.any(alpha_ref < 0.005) else bg_probe_luma
        if bg_probe_luma - bg_min_rgb >= 8.0:
            mgx, mgy = _sobel_xy(min_rgb_pad)
            lgx, lgy = _sobel_xy(luma_before_pad)
            mdot = float(np.sum(mgx[contour] * tgx[contour] + mgy[contour] * tgy[contour]))
            mpe = float(np.sum(mgx[contour] ** 2 + mgy[contour] ** 2)) + 1e-8
            ldot = float(np.sum(lgx[contour] * tgx[contour] + lgy[contour] * tgy[contour]))
            lpe = float(np.sum(lgx[contour] ** 2 + lgy[contour] ** 2)) + 1e-8
            mncc = mdot / math.sqrt(mpe * t_energy)
            lncc = ldot / math.sqrt(lpe * t_energy)
            if mncc > lncc + 0.06 and (mdot / t_energy) > (ldot / t_energy) + 2.5:
                use_min_rgb = True
                probe_before_pad = min_rgb_pad

    pgx, pgy = _sobel_xy(probe_before_pad)

    eval_c = contour
    if float(np.max(probe_before_pad)) >= 252.5:
        unclip_c = contour & (probe_before_pad < 251.5)
        t_u = float(np.sum(t_mag2[unclip_c]))
        min_unclip_frac = 0.06 if is_canon else 0.28
        if t_u >= min_unclip_frac * t_energy and int(np.count_nonzero(unclip_c)) >= 14:
            eval_c = unclip_c
    t_en_eval = float(np.sum(t_mag2[eval_c])) + 1e-8

    dot_before = float(np.sum(pgx[eval_c] * tgx[eval_c] + pgy[eval_c] * tgy[eval_c]))
    p_energy_before = float(np.sum(pgx[eval_c] ** 2 + pgy[eval_c] ** 2)) + 1e-8
    grad_ncc_before = dot_before / math.sqrt(p_energy_before * t_en_eval)
    delta_luma = dot_before / t_en_eval

    rpgx, rpgy = _clip_grad_xy(pgx, pgy, 26.0)
    rdot_before = float(np.sum(rpgx[eval_c] * tgx[eval_c] + rpgy[eval_c] * tgy[eval_c]))
    rpe_before = float(np.sum(rpgx[eval_c] ** 2 + rpgy[eval_c] ** 2)) + 1e-8
    rob_ncc_before = rdot_before / math.sqrt(rpe_before * t_en_eval)
    rob_delta_luma = rdot_before / t_en_eval

    # 4-Quadrant symmetry check (both standard L2 and Huber-clipped robust for marks crossing strong lines)
    mid_x = pad + dx_f + sz_f * 0.5
    mid_y = pad + dy_f + sz_f * 0.5
    yy, xx = np.mgrid[0:out_sz, 0:out_sz]
    q_masks = (
        eval_c & (yy < mid_y) & (xx < mid_x),
        eval_c & (yy < mid_y) & (xx >= mid_x),
        eval_c & (yy >= mid_y) & (xx < mid_x),
        eval_c & (yy >= mid_y) & (xx >= mid_x),
    )
    q_nccs_l: List[float] = []
    q_rnccs_l: List[float] = []
    q_bgs_l: List[float] = []
    q_deltas_l: List[float] = []
    for qm in q_masks:
        if not np.any(qm):
            q_nccs_l.append(0.0)
            q_rnccs_l.append(0.0)
            q_bgs_l.append(255.0)
            q_deltas_l.append(0.0)
            continue
        qe = float(np.sum(t_mag2[qm])) + 1e-8
        qd = float(np.sum(pgx[qm] * tgx[qm] + pgy[qm] * tgy[qm]))
        qpe = float(np.sum(pgx[qm] ** 2 + pgy[qm] ** 2)) + 1e-8
        q_nccs_l.append(qd / math.sqrt(qpe * qe))
        rqd = float(np.sum(rpgx[qm] * tgx[qm] + rpgy[qm] * tgy[qm]))
        rqpe = float(np.sum(rpgx[qm] ** 2 + rpgy[qm] ** 2)) + 1e-8
        q_rnccs_l.append(rqd / math.sqrt(rqpe * qe))
        q_bgs_l.append(float(np.median(probe_before_pad[qm])))
        q_deltas_l.append(qd / qe)

    h_img, w_img = rgb_arr.shape[:2]
    min_full_sz = max(22, int(round(0.015 * min(w_img, h_img))))
    if not is_canon and sz_f < min_full_sz - 1.5:
        return None, max(grad_ncc_before, rob_ncc_before)

    use_robust = bool(is_canon and rob_ncc_before > grad_ncc_before + 0.08 and rob_ncc_before >= 0.44)
    eff_ncc_b = rob_ncc_before if use_robust else grad_ncc_before
    eff_dluma = rob_delta_luma if use_robust else delta_luma

    # Gate 1: Contour correlation & 4-quadrant concave symmetry
    min_ncc = 0.34 if is_canon else 0.58
    if eff_dluma < 8.0:
        min_ncc = max(min_ncc, 0.56 if is_canon else 0.64)
    if eff_ncc_b < min_ncc or eff_dluma < 1.8:
        return None, eff_ncc_b

    # Non-canonical sharp-template check: blocks round blurry bokeh/highlights that only match heavily blurred stars!
    if not is_canon and sig_f >= 0.35:
        a_sharp = render_alpha_sdf(out_sz, sz_f, dx_f, dy_f, 0.0, pad=pad)
        stx, sty = _sobel_xy(a_sharp)
        stm2 = stx * stx + sty * sty
        sc_m = stm2 > 1e-5
        if float(np.max(probe_before_pad)) >= 252.5:
            sc_u = sc_m & (probe_before_pad < 251.5)
            if float(np.sum(stm2[sc_u])) >= 0.28 * (float(np.sum(stm2[sc_m])) + 1e-8):
                sc_m = sc_u
        ste = float(np.sum(stm2[sc_m])) + 1e-8
        spe = float(np.sum(pgx[sc_m] ** 2 + pgy[sc_m] ** 2)) + 1e-8
        s_ncc = float(np.sum(pgx[sc_m] * stx[sc_m] + pgy[sc_m] * sty[sc_m])) / math.sqrt(spe * ste)
        if s_ncc < 0.48:
            return None, eff_ncc_b

    q_use = tuple(q_rnccs_l) if use_robust else tuple(q_nccs_l)
    if not _quad_symmetry_ok(q_use, tuple(q_bgs_l), strict=(not is_canon)):  # type: ignore[arg-type]
        return None, eff_ncc_b

    if not use_robust:
        active_deltas = [d for d, bg in zip(q_deltas_l, q_bgs_l) if bg < 236.0]
        if len(active_deltas) >= 3:
            d_med = float(np.median(active_deltas))
            d_max = float(np.max(active_deltas))
            if d_med <= 0.5 or d_max > 3.6 * max(d_med, 4.0):
                return None, eff_ncc_b

    # Gate 2: Physically plausible watermark color, step amplitude & anti-opaque-sparkle interior proof
    bg_mask = alpha_ref < 0.005
    core_mask = alpha_ref >= 0.72 * float(np.max(alpha_ref))
    bg_luma = float(np.median(luma_before_pad[bg_mask])) if np.any(bg_mask) else 128.0
    w_luma = 0.2126 * wm_rgb[0] + 0.7152 * wm_rgb[1] + 0.0722 * wm_rgb[2]
    if w_luma < 110.0 or w_luma > 385.0:
        return None, eff_ncc_b
    if bg_luma < 248.0 and w_luma <= bg_luma + 1.5:
        return None, eff_ncc_b
    if eff_dluma > max(60.0, 260.0 - bg_luma) * 2.4:
        return None, eff_ncc_b

    rec_luma_pad = (
        0.2126 * rec_pad[..., 0]
        + 0.7152 * rec_pad[..., 1]
        + 0.0722 * rec_pad[..., 2]
    ).astype(np.float32)
    rec_probe_pad = np.min(rec_pad, axis=-1).astype(np.float32) if use_min_rgb else rec_luma_pad

    if not is_canon and np.any(core_mask) and np.any(bg_mask):
        bg_p = float(np.median(probe_before_pad[bg_mask]))
        step_before = float(np.median(probe_before_pad[core_mask])) - bg_p
        step_after = float(np.median(rec_probe_pad[core_mask])) - float(np.median(rec_probe_pad[bg_mask]))
        if step_before >= 8.0 and abs(step_after) > 0.42 * step_before + 4.0:
            return None, eff_ncc_b
        if step_before < 1.5:
            return None, eff_ncc_b

    # Gate 3: Physical contour cancellation proof AFTER reverse alpha (Pythagorean busy-texture aware!)
    rgx, rgy = _sobel_xy(rec_probe_pad)
    dot_after = float(np.sum(rgx[eval_c] * tgx[eval_c] + rgy[eval_c] * tgy[eval_c]))
    p_energy_after = float(np.sum(rgx[eval_c] ** 2 + rgy[eval_c] ** 2)) + 1e-8
    eff_energy_after = max(p_energy_after, 0.10 * p_energy_before)
    grad_ncc_after = dot_after / math.sqrt(eff_energy_after * t_en_eval)
    edge_ratio = p_energy_after / p_energy_before

    rrgx, rrgy = _clip_grad_xy(rgx, rgy, 26.0)
    rdot_after = float(np.sum(rrgx[eval_c] * tgx[eval_c] + rrgy[eval_c] * tgy[eval_c]))
    rpe_after = float(np.sum(rrgx[eval_c] ** 2 + rrgy[eval_c] ** 2)) + 1e-8
    rob_ncc_after = rdot_after / math.sqrt(max(rpe_after, 0.10 * rpe_before) * t_en_eval)
    rob_er = rpe_after / rpe_before

    # Double-sided partial-white proof: when a canonical mark straddles dark background + pure-white 255 highlight,
    # the 255 side has an inverted 254-on-255 contour (ncc <= -0.50 -> ~0) while the dark edge carries the sun gradient.
    partial_white_verified = False
    if is_canon and eval_c is not contour:
        sat_c = contour & (luma_before_pad >= 253.0)
        t_sat = float(np.sum(t_mag2[sat_c]))
        if t_sat >= 0.30 * t_energy:
            pe_sb = float(np.sum(pgx[sat_c] ** 2 + pgy[sat_c] ** 2)) + 1e-8
            ncc_sb = float(np.sum(pgx[sat_c] * tgx[sat_c] + pgy[sat_c] * tgy[sat_c])) / math.sqrt(pe_sb * t_sat)
            rec_u8_y = (
                0.2126 * np.clip(np.rint(rec_pad[..., 0]), 0.0, 255.0)
                + 0.7152 * np.clip(np.rint(rec_pad[..., 1]), 0.0, 255.0)
                + 0.0722 * np.clip(np.rint(rec_pad[..., 2]), 0.0, 255.0)
            ).astype(np.float32)
            sgx, sgy = _sobel_xy(rec_u8_y)
            pe_sa = float(np.sum(sgx[sat_c] ** 2 + sgy[sat_c] ** 2)) + 1e-8
            ncc_sa = float(np.sum(sgx[sat_c] * tgx[sat_c] + sgy[sat_c] * tgy[sat_c])) / math.sqrt(max(pe_sa, 0.10 * pe_sb) * t_sat)
            if ncc_sb <= -0.48 and abs(ncc_sa) <= 0.25 and (ncc_sa - ncc_sb) >= 0.45 and (pe_sa / pe_sb) <= 0.96:
                partial_white_verified = True

    if use_robust:
        if not ((rob_ncc_before - rob_ncc_after) >= 0.32 and abs(rob_ncc_after) <= 0.25 and rob_er <= 0.85):
            return None, eff_ncc_b
        grad_ncc_before, grad_ncc_after, edge_ratio = rob_ncc_before, rob_ncc_after, rob_er
    else:
        min_drop = 0.24 if is_canon else 0.36
        # On busy textures (flowers, cottages, grass), orthogonal background energy equals ~1 - ncc^2
        if is_canon:
            max_er = min(0.99, max(0.85, 1.12 - 0.55 * grad_ncc_before * grad_ncc_before))
        else:
            max_er = 0.46
            if (grad_ncc_before - grad_ncc_after) >= 0.50 and abs(grad_ncc_after) <= 0.14 and grad_ncc_before >= 0.70:
                max_er = min(0.68, max(0.46, 0.96 - 0.45 * grad_ncc_before * grad_ncc_before))
        max_after_ncc = (0.52 if partial_white_verified else 0.30) if is_canon else 0.20
        er_ok = (edge_ratio <= max_er) or (is_canon and rob_er <= 0.88)
        if not (
            (grad_ncc_before - grad_ncc_after) >= min_drop
            and abs(grad_ncc_after) <= max_after_ncc
            and er_ok
        ):
            return None, grad_ncc_before

    # Full-image RGB contour energy & neutrality guard (blocks colorful graphic icons / bokeh highlights!)
    if not is_canon:
        w_spread = max(wm_rgb) - min(wm_rgb)
        if w_spread > 48.0 and edge_ratio > 0.22:
            return None, grad_ncc_before
        rgb_e_b = 1e-8
        rgb_e_a = 1e-8
        for c_i in range(3):
            b_gx, b_gy = _sobel_xy(rgb_before_pad[..., c_i])
            a_gx, a_gy = _sobel_xy(rec_pad[..., c_i])
            rgb_e_b += float(np.sum(b_gx[eval_c] ** 2 + b_gy[eval_c] ** 2))
            rgb_e_a += float(np.sum(a_gx[eval_c] ** 2 + a_gy[eval_c] ** 2))
        if (rgb_e_a / rgb_e_b) > 0.54:
            return None, grad_ncc_before

    rec_final_pad = _apply_contour_ringing_dampener(rec_pad, alpha_ref, sig_f, edge_ratio, peak_alpha=peak_alpha)

    rec_luma_final = (
        0.2126 * rec_final_pad[..., 0]
        + 0.7152 * rec_final_pad[..., 1]
        + 0.0722 * rec_final_pad[..., 2]
    ).astype(np.float32)
    fgx, fgy = _sobel_xy(rec_luma_final)
    dot_f = float(np.sum(fgx[eval_c] * tgx[eval_c] + fgy[eval_c] * tgy[eval_c]))
    pe_f = float(np.sum(fgx[eval_c] ** 2 + fgy[eval_c] ** 2)) + 1e-8
    grad_ncc_after = dot_f / math.sqrt(max(pe_f, 0.10 * p_energy_before) * t_en_eval)
    edge_ratio = pe_f / p_energy_before

    a_norm = alpha_ref / max(ALPHA_PEAK, 1e-5)
    write_mask = a_norm > 0.008
    if rec_final_pad is not rec_pad:
        star_m = a_norm > 0.05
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
        "wm_rgb": wm_rgb,
        "w_luma": w_luma,
        "grad_ncc_before": grad_ncc_before,
        "grad_ncc_after": grad_ncc_after,
        "edge_ratio": edge_ratio,
        "layout_tag": ctag,
        "rec_final_pad": rec_final_pad,
        "rec_luma_final": rec_luma_final,
        "alpha_ref": alpha_ref,
        "write_mask": write_mask,
    }, grad_ncc_before


def _detect_highkey_ink_mark(
    rgb_arr: np.ndarray,
    candidates: List[Tuple[int, int, int, str, bool]],
) -> Optional[dict]:
    """Detect a white Gemini star stamped over dark/colored ink on pure-white paper."""
    h_img, w_img = rgb_arr.shape[:2]
    pad = 6
    for sz, bx, by, tag, is_pri in candidates:
        if not is_pri or bx < 0 or by < 0 or bx + sz > w_img or by + sz > h_img:
            continue
        out_sz = sz + 2 * pad
        patch = _extract_padded_patch(rgb_arr, bx - pad, by - pad, out_sz, out_sz)
        alpha_ref = render_alpha_sdf(out_sz, float(sz), 0.0, 0.0, 0.0, pad=pad)
        min_b = np.min(patch, axis=-1).astype(np.float32)
        if float(np.median(min_b)) < 242.0:
            continue
        y_b = (0.2126 * patch[..., 0] + 0.7152 * patch[..., 1] + 0.0722 * patch[..., 2]).astype(np.float32)
        core = alpha_ref >= 0.72 * ALPHA_PEAK
        out = alpha_ref < 0.005

        for probe_b, is_min in ((y_b, False), (min_b, True)):
            ink_core = core & (probe_b < 190.0)
            ink_out = out & (probe_b < 190.0)
            if int(np.count_nonzero(ink_core)) < 20 or int(np.count_nonzero(ink_out)) < 20:
                continue
            c_min = float(np.min(probe_b[core]))
            if c_min < 54.0:
                continue
            c_p15 = float(np.percentile(probe_b[ink_core], 15.0))
            o_p15 = float(np.percentile(probe_b[ink_out], 15.0))
            if o_p15 > 80.0:
                continue
            expected_lift = ALPHA_PEAK * (WM_WHITE - o_p15)
            if abs((c_p15 - o_p15) - expected_lift) > 20.0:
                continue

            rec = np.clip((patch - alpha_ref[..., None] * WM_WHITE) / np.maximum(1.0 - alpha_ref[..., None], 0.08), 0.0, 255.0)
            y_a = (0.2126 * rec[..., 0] + 0.7152 * rec[..., 1] + 0.0722 * rec[..., 2]).astype(np.float32)
            probe_a = np.min(rec, axis=-1).astype(np.float32) if is_min else y_a
            ink_all = (probe_a < 95.0) & (probe_b < 210.0)
            if int(np.count_nonzero(ink_all)) < 35:
                continue
            a_sub = alpha_ref[ink_all]
            if float(np.std(a_sub)) < 0.05:
                continue
            cb = float(np.corrcoef(probe_b[ink_all], a_sub)[0, 1])
            ca = float(np.corrcoef(probe_a[ink_all], a_sub)[0, 1])
            c_p15_after = float(np.percentile(probe_a[ink_core], 15.0))
            o_p15_after = float(np.percentile(probe_a[ink_out], 15.0))
            if cb >= 0.74 and abs(ca) <= 0.32 and abs(c_p15_after - o_p15_after) <= 16.0:
                write_mask = (alpha_ref / max(ALPHA_PEAK, 1e-5)) > 0.008
                return {
                    "bx": bx,
                    "by": by,
                    "pad": pad,
                    "out_sz": out_sz,
                    "dx_f": 0.0,
                    "dy_f": 0.0,
                    "sz_f": float(sz),
                    "sig_f": 0.0,
                    "wm_rgb": (WM_WHITE, WM_WHITE, WM_WHITE),
                    "w_luma": WM_WHITE,
                    "grad_ncc_before": cb,
                    "grad_ncc_after": ca,
                    "edge_ratio": 0.15,
                    "layout_tag": f"{tag}_ink",
                    "rec_final_pad": rec.astype(np.float32),
                    "rec_luma_final": y_a,
                    "alpha_ref": alpha_ref,
                    "write_mask": write_mask,
                }
    return None


def _detect_pure_white_inverted_mark(
    rgb_arr: np.ndarray,
    luma: np.ndarray,
    candidates: List[Tuple[int, int, int, str, bool]],
) -> Optional[dict]:
    """Detect WM_WHITE=252.2 star stamped onto pure-white 255 background (inverted -0.86..1.0 gray-level star)."""
    h_img, w_img = rgb_arr.shape[:2]
    pad = 6
    for sz, bx, by, tag, is_pri in candidates:
        if bx < 0 or by < 0 or bx + sz > w_img or by + sz > h_img:
            continue
        tpl = _get_int_template(sz)
        pw = sz + 4
        patch_pad = _extract_padded_patch(luma, bx - 2, by - 2, pw, pw)
        if float(np.median(patch_pad)) < 253.5:
            continue
        pgx, pgy = _sobel_xy(patch_pad)
        c = tpl.contour
        dot = float(np.sum(pgx[c] * tpl.tgx[c] + pgy[c] * tpl.tgy[c]))
        pe = float(np.sum(pgx[c] ** 2 + pgy[c] ** 2)) + 1e-8
        ncc = dot / math.sqrt(pe * tpl.t_energy)
        if ncc > -0.58:
            continue

        # Local +-2px jitter refinement for slightly shifted white-bg screenshots/crops
        best_x, best_y, best_ncc = bx, by, ncc
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = bx + dx, by + dy
                if nx < 0 or ny < 0 or nx + sz > w_img or ny + sz > h_img:
                    continue
                pp2 = _extract_padded_patch(luma, nx - 2, ny - 2, pw, pw)
                gx2, gy2 = _sobel_xy(pp2)
                d2 = float(np.sum(gx2[c] * tpl.tgx[c] + gy2[c] * tpl.tgy[c]))
                pe2 = float(np.sum(gx2[c] ** 2 + gy2[c] ** 2)) + 1e-8
                n2 = d2 / math.sqrt(pe2 * tpl.t_energy)
                if n2 < best_ncc - 0.02:
                    best_ncc, best_x, best_y = n2, nx, ny

        # Verify all 4 quadrants have negative inverted polarity & exact ~-0.86..-1.5 step on 255 background
        out_sz = sz + 2 * pad
        rgb_patch = _extract_padded_patch(rgb_arr, best_x - pad, best_y - pad, out_sz, out_sz)
        alpha_ref = render_alpha_sdf(out_sz, float(sz), 0.0, 0.0, 0.0, pad=pad)
        y_b = (0.2126 * rgb_patch[..., 0] + 0.7152 * rgb_patch[..., 1] + 0.0722 * rgb_patch[..., 2]).astype(np.float32)
        bg_mask = alpha_ref < 0.005
        core_mask = alpha_ref >= 0.72 * ALPHA_PEAK
        if not np.any(bg_mask) or not np.any(core_mask):
            continue
        bg_mean = float(np.mean(y_b[bg_mask]))
        core_mean = float(np.mean(y_b[core_mask]))
        diff = core_mean - bg_mean
        if bg_mean < 253.6 or not (-2.6 <= diff <= -0.35):
            continue

        tgx, tgy = _sobel_xy(alpha_ref)
        t_mag2 = tgx * tgx + tgy * tgy
        cont = t_mag2 > 1e-5
        t_en = float(np.sum(t_mag2[cont])) + 1e-8
        bgx, bgy = _sobel_xy(y_b)
        pe_b = float(np.sum(bgx[cont] ** 2 + bgy[cont] ** 2)) + 1e-8
        ncc_b = float(np.sum(bgx[cont] * tgx[cont] + bgy[cont] * tgy[cont])) / math.sqrt(pe_b * t_en)
        min_inv = -0.60 if is_pri else -0.68
        if ncc_b > min_inv:
            continue

        mid = out_sz * 0.5
        yy, xx = np.mgrid[0:out_sz, 0:out_sz]
        q_ok = True
        for qm in (
            cont & (yy < mid) & (xx < mid),
            cont & (yy < mid) & (xx >= mid),
            cont & (yy >= mid) & (xx < mid),
            cont & (yy >= mid) & (xx >= mid),
        ):
            if not np.any(qm):
                q_ok = False
                break
            qe = float(np.sum(t_mag2[qm])) + 1e-8
            qd = float(np.sum(bgx[qm] * tgx[qm] + bgy[qm] * tgy[qm]))
            qpe = float(np.sum(bgx[qm] ** 2 + bgy[qm] ** 2)) + 1e-8
            if qd / math.sqrt(qpe * qe) > -0.35:
                q_ok = False
                break
        if not q_ok:
            continue

        inv_1ma = 1.0 / np.maximum(1.0 - alpha_ref, 1.0 - MAX_ALPHA_CLAMP)
        rec = np.clip((rgb_patch - alpha_ref[..., None] * WM_WHITE) * inv_1ma[..., None], 0.0, 255.0).astype(np.float32)
        rec_u8 = np.clip(np.rint(rec), 0.0, 255.0).astype(np.float32)
        y_a = (0.2126 * rec_u8[..., 0] + 0.7152 * rec_u8[..., 1] + 0.0722 * rec_u8[..., 2]).astype(np.float32)
        agx, agy = _sobel_xy(y_a)
        pe_a = float(np.sum(agx[cont] ** 2 + agy[cont] ** 2)) + 1e-8
        ncc_a = float(np.sum(agx[cont] * tgx[cont] + agy[cont] * tgy[cont])) / math.sqrt(max(pe_a, 0.10 * pe_b) * t_en)
        er = pe_a / pe_b
        if abs(ncc_a) <= 0.25 and er <= 0.42:
            write_mask = (alpha_ref / max(ALPHA_PEAK, 1e-5)) > 0.008
            return {
                "bx": best_x,
                "by": best_y,
                "pad": pad,
                "out_sz": out_sz,
                "dx_f": 0.0,
                "dy_f": 0.0,
                "sz_f": float(sz),
                "sig_f": 0.0,
                "wm_rgb": (WM_WHITE, WM_WHITE, WM_WHITE),
                "w_luma": WM_WHITE,
                "grad_ncc_before": abs(ncc_b),
                "grad_ncc_after": ncc_a,
                "edge_ratio": er,
                "layout_tag": f"{tag}_white254",
                "rec_final_pad": rec,
                "rec_luma_final": y_a,
                "alpha_ref": alpha_ref,
                "write_mask": write_mask,
            }
    return None


def detect_and_remove_corner_mark(image: Image.Image) -> Tuple[Image.Image, CornerMarkResult]:
    """Automatically detect and remove translucent Gemini marks ANYWHERE in the image (v7).

    Supports opaque & transparent RGBA PNGs (exact Porter-Duff Source-Over inversion), all aspect
    ratios, busy textures, high-contrast line borders, white-paper text overlays, relocated corners,
    arbitrary crops/screenshots, non-standard scales (22..256px), and multi-mark collages (up to 3).
    """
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

    luma = (0.2126 * rgb_arr[..., 0] + 0.7152 * rgb_arr[..., 1] + 0.0722 * rgb_arr[..., 2]).astype(np.float32)
    min_rgb_full: Optional[np.ndarray] = None

    # ── Tier 1: Fast 4-corner & multi-ratio canonical placement check (evaluate TOP 4 distinct hits!) ──
    candidates = _candidate_layouts(w, h)
    tier1_scored: List[Tuple[float, int, int, int, str, bool, float, float]] = []
    best_rejected_ncc = 0.0

    for sz, x, y, tag, is_pri in candidates:
        ncc, d_luma, bg_m, _, _, _ = _score_int_patch(luma, x, y, sz)
        # Bright chromatic pastel fallback (cream/yellow/peach/cyan where Y ~ 235..252 but min(R,G,B) has crisp contrast)
        if bg_m >= 224.0 and ncc < 0.55 and not has_transparency:
            if min_rgb_full is None:
                min_rgb_full = np.min(rgb_arr, axis=-1).astype(np.float32)
            n_m, dl_m, _, _, _, _ = _score_int_patch(min_rgb_full, x, y, sz)
            if n_m > ncc + 0.06 and dl_m > d_luma + 2.0:
                ncc, d_luma = n_m, dl_m
        if ncc > best_rejected_ncc:
            best_rejected_ncc = ncc
        if ncc >= 0.22 and d_luma > 1.0:
            rank = ncc + (0.08 if is_pri else 0.0)
            tier1_scored.append((rank, sz, x, y, tag, is_pri, ncc, d_luma))

    tier1_scored.sort(key=lambda item: item[0], reverse=True)
    tier1_top: List[Tuple[int, int, int, str, bool, float, float]] = []
    for _, sz, x, y, tag, is_pri, ncc, d_luma in tier1_scored:
        cx, cy = x + sz * 0.5, y + sz * 0.5
        if any(math.hypot(cx - (tx + tsz * 0.5), cy - (ty + tsz * 0.5)) < max(sz, tsz) * 0.40 and abs(sz - tsz) <= 4 for tsz, tx, ty, *_ in tier1_top):
            continue
        # Local +-2px jitter refinement
        bx, by, best_ncc, best_dl = x, y, ncc, d_luma
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if nx < 0 or ny < 0 or nx + sz > w or ny + sz > h:
                    continue
                n2, dl2, _, _, _, _ = _score_int_patch(luma, nx, ny, sz)
                if n2 > best_ncc + 0.015:
                    best_ncc, best_dl, bx, by = n2, dl2, nx, ny
        tier1_top.append((sz, bx, by, tag, is_pri, best_ncc, best_dl))
        if len(tier1_top) >= 4:
            break

    removed_payloads: List[dict] = []

    for sz, bx, by, tag, is_pri, ncc, d_luma in tier1_top:
        min_t1 = 0.34 if is_pri else 0.44
        if ncc >= min_t1 and d_luma > 1.2:
            payload, score_b = _verify_and_extract_removal(rgb_arr, luma, bx, by, sz, tag, is_pri)
            best_rejected_ncc = max(best_rejected_ncc, score_b)
            if payload is not None:
                removed_payloads.append(payload)
                break

    # ── Tier 1b: Fast high-key white-paper ink-floor check (<1ms, catches stars stamped over dark/colored ink on white!) ──
    if not removed_payloads and not has_transparency:
        ink_pl = _detect_highkey_ink_mark(rgb_arr, candidates)
        if ink_pl is not None:
            removed_payloads.append(ink_pl)

    # ── Tier 1c: Pure-white 254-on-255 inverted-polarity detector (WM_WHITE=252.2 on pure 255 canvas) ──
    if not removed_payloads and not has_transparency:
        w254_pl = _detect_pure_white_inverted_mark(rgb_arr, luma, candidates)
        if w254_pl is not None:
            removed_payloads.append(w254_pl)

    # ── Tier 2: 100% FULL-IMAGE multi-scale pyramid scan (if Tier 1 didn't remove a canonical mark) ──
    if not removed_payloads:
        scan_planes = [luma]
        if not has_transparency:
            # On bright chromatic images (cream/yellow/cyan skies) where luma saturates near 245..252, also scan min(R,G,B)
            luma_sub = luma[::4, ::4]
            if float(np.percentile(luma_sub, 85.0)) >= 224.0:
                if min_rgb_full is None:
                    min_rgb_full = np.min(rgb_arr, axis=-1).astype(np.float32)
                if float(np.percentile(luma_sub - min_rgb_full[::4, ::4], 90.0)) >= 12.0:
                    scan_planes.append(min_rgb_full)

        for scan_plane in scan_planes:
            if removed_payloads:
                break
            full_peaks = _scan_full_image_multiscale(scan_plane, max_peaks=8)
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

                payload, score_b = _verify_and_extract_removal(rgb_arr, scan_plane, rx, ry, rsz, rtag, False)
                best_rejected_ncc = max(best_rejected_ncc, score_b)
                if payload is not None:
                    removed_payloads.append(payload)

    if not removed_payloads:
        return image, CornerMarkResult(detected=False, removed=False, grad_ncc_before=best_rejected_ncc)

    # Commit ALL verified removals (including exact Porter-Duff alpha un-blending for transparent RGBA/LA PNGs!)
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
                a_wm = np.clip(pl["alpha_ref"][sy0:sy1, sx0:sx1] * (WM_WHITE / 255.0), 0.0, MAX_ALPHA_CLAMP)
                a_bg = np.clip((a_out - a_wm) / np.maximum(1.0 - a_wm, 1.0 - MAX_ALPHA_CLAMP), 0.0, 1.0)
                a_bg = np.where(a_bg <= 0.015, 0.0, a_bg)
                is_op = a_out >= 0.996
                a_final = np.where(is_op, 1.0, a_bg)
                rgb_unpm = np.where(
                    is_op[..., None],
                    cleaned_pm,
                    np.where(a_bg[..., None] > 0.015, cleaned_pm / np.maximum(a_bg[..., None], 0.015), 0.0),
                )
                sub_rgb = out_arr[iy0:iy1, ix0:ix1, :3]
                sub_a = out_arr[iy0:iy1, ix0:ix1, 3]
                sub_rgb[wm_crop] = np.clip(np.rint(rgb_unpm), 0, 255).astype(np.uint8)[wm_crop]
                sub_a[wm_crop] = np.clip(np.rint(a_final * 255.0), 0, 255).astype(np.uint8)[wm_crop]
            else:
                sub = out_arr[iy0:iy1, ix0:ix1, :3]
                sub[wm_crop] = cleaned_u8[wm_crop]
        elif orig_mode == "L":
            l_u8 = np.clip(np.rint(pl["rec_luma_final"][sy0:sy1, sx0:sx1]), 0, 255).astype(np.uint8)
            sub = out_arr[iy0:iy1, ix0:ix1]
            sub[wm_crop] = l_u8[wm_crop]
        elif orig_mode == "LA":
            if has_transparency and img_alpha_f32 is not None:
                a_out = img_alpha_f32[iy0:iy1, ix0:ix1]
                a_wm = np.clip(pl["alpha_ref"][sy0:sy1, sx0:sx1] * (WM_WHITE / 255.0), 0.0, MAX_ALPHA_CLAMP)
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
                sub = out_arr[iy0:iy1, ix0:ix1, 0]
                sub[wm_crop] = l_u8[wm_crop]
        else:
            assert rgb_fallback_arr is not None
            sub = rgb_fallback_arr[iy0:iy1, ix0:ix1]
            sub[wm_crop] = cleaned_u8[wm_crop]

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
    )
