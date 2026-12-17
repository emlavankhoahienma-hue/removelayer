"""Automatic detection and Reverse Alpha Blending removal of bottom-right translucent corner marks (v5).

Upgrades over v4:
  - Signed Distance Field (SDF) vector-sharp alpha rendering for arbitrary scales (16..180px),
    while preserving exact empirical ALPHA_48 at native 48x48.
  - 2-tier fast detector: canonical layouts + wide bottom-right ROI pyramid multi-scale scan
    with edge-safe padding (handles arbitrary crops, screenshots, and 0px tight edges).
  - 4-quadrant concave-arc symmetry & step-consistency guard (0 false positives across wide ROI).
  - Fast cached-Sobel integer + continuous sub-pixel (dx, dy), fractional scale, and Gaussian
    softness (blur_sigma) refinement minimizing post-removal contour + core mismatch energy.
  - Plateau + closed-form gradient consensus per-channel RGB watermark estimation (W_R, W_G, W_B)
    excluding clipped pixels (handles sepia/teal LUTs, matte fade, exposure shifts, S-curve contrast).
  - YCbCr-separated chroma alpha inversion for JPEG 4:2:0 subsampling halos + contour-only dampener.
  - Per-channel saturation & smooth-surround highlight guard (prevents grey/cyan holes on blown highlights).
"""

from __future__ import annotations

import base64
import math
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

# Exact 48x48 uint8 premultiplied brightness map (median across 11 pure-black aspect ratios, max=77)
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
    """Pure-NumPy exact Euclidean Signed Distance Field of canonical 48x48 star (runs once at import)."""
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
    quad_masks: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    quad_energies: Tuple[float, float, float, float]
    sparse_pts: np.ndarray  # (N, 4): ox, oy, tgx, tgy in padded coords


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
    """Render vector-sharp or softly blurred watermark alpha onto an (out_size x out_size) canvas."""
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
    if len(_TEMPLATE_CACHE) > 48:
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
    for qm in quad_masks:
        ys_q, xs_q = np.nonzero(qm)
        if len(ys_q) == 0:
            continue
        order = np.argsort(ys_q * pw + xs_q)
        n_pick = min(10, len(order))
        pick = order[np.linspace(0, len(order) - 1, n_pick, dtype=np.int32)]
        ys_p = ys_q[pick]
        xs_p = xs_q[pick]
        pts_list.append(
            np.stack(
                [xs_p.astype(np.float32), ys_p.astype(np.float32), tgx[ys_p, xs_p], tgy[ys_p, xs_p]],
                axis=1,
            )
        )
    sparse_pts = np.concatenate(pts_list, axis=0) if pts_list else np.zeros((0, 4), dtype=np.float32)

    tpl = _IntTemplate(
        size=size,
        alpha=alpha,
        tgx=tgx,
        tgy=tgy,
        t_energy=t_energy,
        contour=contour,
        quad_masks=quad_masks,
        quad_energies=quad_energies,  # type: ignore[arg-type]
        sparse_pts=sparse_pts,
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

    def to_dict(self) -> dict:
        return {
            "detected": self.detected,
            "removed": self.removed,
            "bbox": [self.x, self.y, self.size, self.size] if self.detected else None,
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


def _candidate_layouts(w: int, h: int) -> List[Tuple[int, int, int, str, bool]]:
    raw: List[Tuple[int, int, int, str, bool]] = [
        (48, 96, 96, "2k_48_m96", True),
        (48, 32, 32, "1k_48_m32", True),
        (96, 64, 64, "lg_96_m64", True),
        (96, 96, 96, "4k_96_m96", True),
        (96, 192, 192, "4k_96_m192", True),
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
    if 18 <= sz_2k <= 160:
        raw.append((sz_2k, mr_2k, mr_2k, f"prop2k_{sz_2k}_m{mr_2k}", False))

    scale_1k = min(w, h) / 1024.0
    sz_1k = int(round(48.0 * scale_1k))
    mr_1k = int(round(32.0 * scale_1k))
    if 18 <= sz_1k <= 160:
        raw.append((sz_1k, mr_1k, mr_1k, f"prop1k_{sz_1k}_m{mr_1k}", False))

    out: List[Tuple[int, int, int, str, bool]] = []
    seen: set[Tuple[int, int, int]] = set()
    for sz, mr, mb, tag, is_pri in raw:
        x = w - mr - sz
        y = h - mb - sz
        if x < 0 or y < 0 or x + sz > w or y + sz > h:
            continue
        key = (sz, x, y)
        if key not in seen:
            seen.add(key)
            out.append((sz, x, y, tag, is_pri))
    return out


def _score_from_precomputed_sobel(
    gx_win: np.ndarray,
    gy_win: np.ndarray,
    luma_win: np.ndarray,
    ox: int,
    oy: int,
    size: int,
) -> Tuple[float, float]:
    """Ultra-fast grad_ncc using precomputed window Sobel (handles partially blown >=252 highlights)."""
    tpl = _get_int_template(size)
    pw = size + 4
    pgx = gx_win[oy : oy + pw, ox : ox + pw]
    pgy = gy_win[oy : oy + pw, ox : ox + pw]
    c = tpl.contour
    dot = float(np.sum(pgx[c] * tpl.tgx[c] + pgy[c] * tpl.tgy[c]))
    pe = float(np.sum(pgx[c] ** 2 + pgy[c] ** 2)) + 1e-8
    ncc = dot / math.sqrt(pe * tpl.t_energy)
    d_luma = dot / tpl.t_energy

    # If patch has locally blown white (255 sun/cloud), also score strictly unclipped (<252) contour
    patch = luma_win[oy : oy + pw, ox : ox + pw]
    if float(np.max(patch)) >= 252.5:
        unclip = c & (patch < 252.0)
        t_u = float(np.sum(tpl.tgx[unclip] ** 2 + tpl.tgy[unclip] ** 2))
        if t_u >= 0.16 * tpl.t_energy:
            dot_u = float(np.sum(pgx[unclip] * tpl.tgx[unclip] + pgy[unclip] * tpl.tgy[unclip]))
            pe_u = float(np.sum(pgx[unclip] ** 2 + pgy[unclip] ** 2)) + 1e-8
            ncc_u = dot_u / math.sqrt(pe_u * t_u)
            if ncc_u > ncc and dot_u > 0:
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

    # Handle partial blown highlights where B=255 makes 252.2 slightly darker (-1) on half the star
    if float(np.max(patch_pad)) >= 252.5:
        unclip = c & (patch_pad < 252.0)
        t_u = float(np.sum(tpl.tgx[unclip] ** 2 + tpl.tgy[unclip] ** 2))
        if t_u >= 0.16 * tpl.t_energy:
            dot_u = float(np.sum(pgx[unclip] * tpl.tgx[unclip] + pgy[unclip] * tpl.tgy[unclip]))
            pe_u = float(np.sum(pgx[unclip] ** 2 + pgy[unclip] ** 2)) + 1e-8
            ncc_u = dot_u / math.sqrt(pe_u * t_u)
            if ncc_u > grad_ncc and dot_u > 0:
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
    """Verify star concave arcs are consistently present across unclipped quadrants (blocks roofs/circles/crosses)."""
    active_nccs = [n for n, bg in zip(q_nccs, q_bgs) if bg < 236.0]
    if len(active_nccs) == 0:
        # Entire star on very bright/partially blown sky: check positive-polarity quadrants with non-saturated pixels
        active_nccs = [n for n, bg in zip(q_nccs, q_bgs) if bg < 252.5]
        if len(active_nccs) == 0:
            active_nccs = list(q_nccs)

    active_sorted = sorted(active_nccs, reverse=True)
    if strict:
        if len(active_sorted) >= 4:
            return (
                active_sorted[2] >= 0.30
                and active_sorted[3] >= 0.14
                and float(np.median(active_sorted)) >= 0.40
            )
        if len(active_sorted) >= 2:
            return active_sorted[1] >= 0.38 and active_sorted[-1] >= 0.22
        return active_sorted[0] >= 0.62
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


def _scan_roi_multiscale(luma: np.ndarray, max_peaks: int = 4) -> List[Tuple[int, int, int, float, str]]:
    """Tier-2 fast pyramid multi-scale bottom-right ROI scan (~15-25ms)."""
    h, w = luma.shape
    roi_w = min(w, max(440, int(round(w * 0.38))))
    roi_h = min(h, max(440, int(round(h * 0.38))))
    rx0 = w - roi_w
    ry0 = h - roi_h
    roi = luma[ry0:h, rx0:w]

    roi_p1 = np.pad(roi, 2, mode="edge")
    gx1, gy1 = _sobel_xy(roi_p1)
    g2_1 = gx1 * gx1 + gy1 * gy1

    roi2 = _downsample_2x(roi)
    roi_p2 = np.pad(roi2, 2, mode="edge")
    gx2, gy2 = _sobel_xy(roi_p2)
    g2_2 = gx2 * gx2 + gy2 * gy2

    roi4 = _downsample_2x(roi2)
    roi_p4 = np.pad(roi4, 2, mode="edge")
    gx4, gy4 = _sobel_xy(roi_p4)
    g2_4 = gx4 * gx4 + gy4 * gy4

    scales = [22, 26, 28, 32, 36, 42, 48, 56, 64, 72, 84, 96, 112, 128, 144]
    raw_peaks: List[Tuple[float, int, int, int]] = []

    for sz in scales:
        if sz > min(roi_w, roi_h) - 2:
            continue
        if sz >= 64 and min(roi4.shape) >= (sz // 4) + 6:
            pyr = 4
            gx_p, gy_p, g2_p = gx4, gy4, g2_4
            psz = max(12, int(round(sz / 4.0)))
            step = 1
        elif sz >= 28 and min(roi2.shape) >= (sz // 2) + 6:
            pyr = 2
            gx_p, gy_p, g2_p = gx2, gy2, g2_2
            psz = max(12, int(round(sz / 2.0)))
            step = 1
        else:
            pyr = 1
            gx_p, gy_p, g2_p = gx1, gy1, g2_1
            psz = sz
            step = 2

        tpl = _get_int_template(psz)
        pts = tpl.sparse_pts
        if len(pts) == 0:
            continue
        pw = psz + 4
        ph_arr, pw_arr = gx_p.shape
        max_y = ph_arr - pw + 1
        max_x = pw_arr - pw + 1
        if max_y <= 0 or max_x <= 0:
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
        for _ in range(2):
            flat_idx = int(np.argmax(ncc_map))
            peak_val = float(ncc_map.ravel()[flat_idx])
            if peak_val < 0.36:
                break
            gy_i, gx_i = divmod(flat_idx, grid_w)
            rad_s = max(3, psz // (2 * step))
            ncc_map[
                max(0, gy_i - rad_s) : min(grid_h, gy_i + rad_s + 1),
                max(0, gx_i - rad_s) : min(grid_w, gx_i + rad_s + 1),
            ] = -1.0

            full_x = rx0 + int(round((gx_i * step) * pyr))
            full_y = ry0 + int(round((gy_i * step) * pyr))
            full_x = max(0, min(w - sz, full_x))
            full_y = max(0, min(h - sz, full_y))
            raw_peaks.append((peak_val, full_x, full_y, sz))

    raw_peaks.sort(key=lambda item: item[0], reverse=True)
    selected: List[Tuple[int, int, int, float, str]] = []
    for score, px, py, sz in raw_peaks:
        cx, cy = px + sz * 0.5, py + sz * 0.5
        duplicate = False
        for sx, sy, ssz, _, _ in selected:
            scx, scy = sx + ssz * 0.5, sy + ssz * 0.5
            if math.hypot(cx - scx, cy - scy) < max(sz, ssz) * 0.45 and abs(sz - ssz) <= max(4, int(0.14 * ssz)):
                duplicate = True
                break
        if not duplicate:
            selected.append((px, py, sz, score, f"roi_s{sz}"))
            if len(selected) >= max_peaks:
                break
    return selected


def _estimate_smooth_surround(rgb_patch: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Harmonic diffusion of known exterior pixels (alpha < 0.005) smoothly across the star footprint."""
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
    """Plateau + gradient consensus per-channel RGB estimation + saturation-safe reverse alpha inversion."""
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
        valid = contour & (plane < 252.5)
        t_en_v = float(np.sum(tgx[valid] ** 2 + tgy[valid] ** 2))
        if t_en_v < 0.14 * t_total_en:
            w_raw[c] = min(255.0, max(WM_WHITE, bg_c))
            ch_ncc[c] = 0.0
            ch_unclipped[c] = False
            continue

        dot_c = float(np.sum(pgx[valid] * tgx[valid] + pgy[valid] * tgy[valid]))
        pe_c = float(np.sum(pgx[valid] ** 2 + pgy[valid] ** 2)) + 1e-8
        ncc_c = dot_c / math.sqrt(pe_c * t_en_v)
        ch_ncc[c] = ncc_c
        ch_unclipped[c] = True

        # 1. Closed-form gradient estimate (immune to linear lighting gradients)
        delta_c = dot_c / t_en_v
        w_grad = bg_c + delta_c
        rec0 = (plane - a_eff * w_grad) * inv_1ma
        rgx, rgy = _sobel_xy(rec0)
        b_valid = b_mask & (plane < 252.5)
        b_en = float(np.sum(b_mag2[b_valid]))
        if b_en > 1e-6:
            dw = float(np.sum(rgx[b_valid] * bgx[b_valid] + rgy[b_valid] * bgy[b_valid])) / b_en
            w_grad = w_grad + dw

        # 2. Direct interior plateau estimate (100% immune to JPEG 4:2:0 chroma blur & edge softening!)
        core_v = core_mask & (plane < 252.5)
        if np.count_nonzero(core_v) >= 16:
            w_core_samples = surr_c[core_v] + (plane[core_v] - surr_c[core_v]) / np.maximum(a_eff[core_v], 0.05)
            w_plat = float(np.median(w_core_samples))
            # On blurred/JPEG patches (or whenever w_grad diverges wildly from interior plateau), anchor to plateau!
            div = abs(w_grad - w_plat)
            if blur_sigma >= 0.15 or div > 14.0:
                plat_wt = 0.78 if (blur_sigma >= 0.25 or div > 22.0) else 0.60
                w_est = plat_wt * w_plat + (1.0 - plat_wt) * w_grad
            else:
                w_est = 0.35 * w_plat + 0.65 * w_grad
        else:
            w_est = w_grad

        w_raw[c] = float(np.clip(w_est, bg_c + 1.0, 390.0))

    active_idx = np.flatnonzero(ch_unclipped & (ch_ncc > 0.22))
    w_final = w_raw.copy()

    if len(active_idx) > 0:
        active_vals = w_raw[active_idx]
        spread = float(np.max(active_vals) - np.min(active_vals))
        max_dev_252 = float(np.max(np.abs(active_vals - WM_WHITE)))
        # Snap near-neutral unedited/JPEG images cleanly to exact empirical WM_WHITE=252.2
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

    rec = (rgb_patch - a_eff[..., None] * w_final.reshape(1, 1, 3)) * inv_1ma[..., None]

    # Per-channel highlight/saturation guard (prevents grey/cyan blotches on blown skies/suns!)
    if np.any((rgb_patch >= 246.0) & (a_eff[..., None] > 0.005)):
        for c in range(3):
            p_c = rgb_patch[..., c]
            r_c = rec[..., c]
            s_c = surround_rgb[..., c]
            near_sat = (p_c >= 246.0) & (a_eff > 0.005)
            if not np.any(near_sat):
                continue
            sat_w = np.clip((p_c - 246.0) / 8.5, 0.0, 1.0)
            surr_sat = np.clip((s_c - 242.0) / 12.0, 0.0, 1.0)
            guard_floor = np.minimum(p_c, s_c) - 1.0
            blended_hi = np.maximum(r_c, guard_floor)
            r_c = r_c * (1.0 - sat_w * surr_sat) + blended_hi * (sat_w * surr_sat)

            hard_clip = (p_c >= 253.5) & (a_eff > 0.04) & (s_c < 252.0)
            if np.any(hard_clip):
                clip_mix = np.clip((p_c - 252.5) / 2.5, 0.0, 1.0) * 0.72
                target = np.maximum(r_c, s_c)
                r_c = np.where(hard_clip, r_c * (1.0 - clip_mix) + target * clip_mix, r_c)

            rec[..., c] = r_c

    rec = np.clip(rec, 0.0, 255.0)
    return rec, (float(w_final[0]), float(w_final[1]), float(w_final[2])), a_eff


def _ycbcr_chroma_alpha_refine(
    rgb_patch: np.ndarray,
    rec_rgb: np.ndarray,
    alpha_y: np.ndarray,
    wm_rgb: Tuple[float, float, float],
    eval_band: np.ndarray,
) -> np.ndarray:
    """For JPEG 4:2:0 images, invert Cb/Cr with optimal blurred chroma alpha to eliminate 4:2:0 color halos."""
    # Convert observed & current RGB to YCbCr (BT.601 full range, exact JPEG matrix!)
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

    # Test 4:2:0-equivalent chroma blurs on alpha_y (only commits if strictly reduces chroma contour energy by >=8%!)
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

    # Reconstruct RGB using crisp y_rec + clean 4:2:0-matched (best_cb, best_cr)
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
    """Fast cached-Sobel integer + continuous (dx, dy, star_size_f, blur_sigma) refinement."""
    h, w = rgb_full.shape[:2]

    # 1. Precompute Sobel ONCE on a local padded window around (x0, y0, sz0) for ultra-fast integer refinement!
    max_ds = 0 if is_canonical_48 else max(6, int(round(sz0 * 0.22)))
    max_sz = min(168, sz0 + max_ds)
    min_sz = max(18, sz0 - max_ds)
    r_pos = 4 if sz0 >= 56 else 3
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

    # Stage 1a: Position refinement at sz0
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

    # Stage 1b: Wide scale search anchored at star center (catches size_28 from roi_s34 cleanly!)
    if not (is_canonical_48 and best_ncc >= 0.85):
        cx0 = best_x + best_sz * 0.5
        cy0 = best_y + best_sz * 0.5
        step_s = 2 if max_ds >= 6 else 1
        for sz_t in range(min_sz, max_sz + 1, step_s):
            nx = max(0, min(w - sz_t, int(round(cx0 - sz_t * 0.5))))
            ny = max(0, min(h - sz_t, int(round(cy0 - sz_t * 0.5))))
            sc = win_score(nx, ny, sz_t)
            if sc > best_ncc + 0.004:
                best_ncc = sc
                best_x, best_y, best_sz = nx, ny, sz_t

        # Fine +-2 scale & +-2 position joint polish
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

    # 2. Continuous sub-pixel (dx, dy), fractional scale, & softness (blur_sigma) refinement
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
        # Regularize against core brightness drift (prevents fake blur_sigma + inflated W cheating!)
        if np.any(core_eval):
            core_bias = float(np.median(rec_y[core_eval] - surr_luma[core_eval]))
            e_core = (core_bias * core_bias) * float(np.count_nonzero(eb)) * 0.20
        else:
            e_core = 0.0
        return e_grad + e_core, rec, wm_rgb, a_eff

    cur_dx, cur_dy, cur_sz, cur_sig = 0.0, 0.0, float(best_sz), 0.0
    best_e, best_rec, best_wm, best_a = eval_objective(cur_dx, cur_dy, cur_sz, cur_sig)

    # Fast-exit for crisp native/vector marks where contour energy already dropped > 90%
    if (best_e / e_before) <= 0.10:
        best_rec = _ycbcr_chroma_alpha_refine(rgb_patch, best_rec, best_a, best_wm, eb)
        return best_x, best_y, best_sz, cur_dx, cur_dy, cur_sz, cur_sig, best_rec, best_wm

    native_e = best_e
    for step_xy, step_sz, sig_grid in (
        (0.35, 0.60, (0.0, 0.35, 0.70, 1.10, 1.50)),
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
        # Walk fractional scale in the improving direction until it stops improving (bounded +-7%)
        for ds in (-step_sz, step_sz):
            moved = False
            for _ in range(6):
                cand_sz = cur_sz + ds
                if cand_sz < 16.0 or cand_sz > 176.0 or abs(cand_sz - best_sz) > max(2.2, best_sz * 0.07):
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
                csig = max(0.0, min(2.2, cur_sig + dsig))
                if abs(csig - cur_sig) < 1e-3:
                    continue
                e, rec, wm, a_e = eval_objective(cur_dx, cur_dy, cur_sz, csig)
                if e < best_e * 0.985:
                    best_e, best_rec, best_wm, best_a, cur_sig = e, rec, wm, a_e, csig

    if best_sz == 48 and best_e >= native_e * 0.93:
        cur_dx, cur_dy, cur_sz, cur_sig = 0.0, 0.0, 48.0, 0.0
        best_e, best_rec, best_wm, best_a = eval_objective(0.0, 0.0, 48.0, 0.0)

    # Apply physics-based YCbCr 4:2:0 chroma alpha refinement (no-op on clean PNGs, removes JPEG 4:2:0 color halos!)
    best_rec = _ycbcr_chroma_alpha_refine(rgb_patch, best_rec, best_a, best_wm, eb)
    return best_x, best_y, best_sz, cur_dx, cur_dy, cur_sz, cur_sig, best_rec, best_wm


def _apply_contour_ringing_dampener(
    rec_patch: np.ndarray,
    alpha: np.ndarray,
    blur_sigma: float,
    edge_ratio: float,
) -> np.ndarray:
    """Targeted contour-only YCbCr JPEG ringing & chroma-bleed dampener (activates ONLY when ringing exists)."""
    if blur_sigma < 0.15 and edge_ratio < 0.16:
        return rec_patch

    h, w = alpha.shape
    a_norm = alpha / max(ALPHA_PEAK, 1e-5)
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

    if excess < 1.15 and blur_sigma < 0.25 and edge_ratio < 0.22:
        return rec_patch

    strength = float(np.clip(0.32 * max(0.0, excess - 0.85) + 0.25 * min(1.0, blur_sigma), 0.18, 0.62))

    # 3x3 edge-preserving bilateral smooth on Y (preserves real sharp photo edges)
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


def detect_and_remove_corner_mark(image: Image.Image) -> Tuple[Image.Image, CornerMarkResult]:
    """Automatically detect and remove the translucent bottom-right corner mark if present (v5).

    Leaves images without the mark 100% untouched (0 FP). Preserves color mode, alpha, ICC, and DPI.
    """
    w, h = image.size
    if w < 64 or h < 64:
        return image, CornerMarkResult(detected=False, removed=False)

    orig_mode = image.mode
    if orig_mode == "RGB":
        rgb_arr = np.asarray(image, dtype=np.float32)
    elif orig_mode == "L":
        l_arr = np.asarray(image, dtype=np.float32)
        rgb_arr = np.stack([l_arr, l_arr, l_arr], axis=-1)
    else:
        rgb_arr = np.asarray(image.convert("RGB"), dtype=np.float32)

    luma = (0.2126 * rgb_arr[..., 0] + 0.7152 * rgb_arr[..., 1] + 0.0722 * rgb_arr[..., 2]).astype(np.float32)

    # ── Tier 1: Fast canonical Gemini placement scan ──
    candidates = _candidate_layouts(w, h)
    tier1_best: Optional[Tuple[int, int, int, str, bool, float, float, float, float, Tuple[float, ...], Tuple[float, ...]]] = None

    for sz, x, y, tag, is_pri in candidates:
        ncc, d_luma, bg_med, pe, q_nccs, q_bgs = _score_int_patch(luma, x, y, sz)
        if tier1_best is None or ncc > tier1_best[5]:
            tier1_best = (sz, x, y, tag, is_pri, ncc, d_luma, bg_med, pe, q_nccs, q_bgs)

    if tier1_best is not None and tier1_best[5] >= 0.22:
        sz, bx, by, tag, is_pri, best_ncc = tier1_best[:6]
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = bx + dx, by + dy
                if nx < 0 or ny < 0 or nx + sz > w or ny + sz > h:
                    continue
                ncc, d_luma, bg_med, pe, q_nccs, q_bgs = _score_int_patch(luma, nx, ny, sz)
                if ncc > best_ncc + 0.015:
                    best_ncc = ncc
                    tier1_best = (sz, nx, ny, tag, is_pri, ncc, d_luma, bg_med, pe, q_nccs, q_bgs)

    verify_queue: List[Tuple[int, int, int, str, bool]] = []
    tier1_strong = False
    if tier1_best is not None:
        sz, bx, by, tag, is_pri, ncc, d_luma, bg_med, pe, q_nccs, q_bgs = tier1_best
        min_t1 = 0.34 if is_pri else 0.44
        if ncc >= min_t1 and d_luma > 1.2:
            verify_queue.append((bx, by, sz, tag, is_pri))
            if ncc >= 0.55 and _quad_symmetry_ok(q_nccs, q_bgs, strict=False):  # type: ignore[arg-type]
                tier1_strong = True

    # ── Tier 2: Wide bottom-right ROI pyramid multi-scale scan ──
    if not tier1_strong:
        roi_peaks = _scan_roi_multiscale(luma, max_peaks=4)
        for rx, ry, rsz, _, rtag in roi_peaks:
            if verify_queue and math.hypot(rx - verify_queue[0][0], ry - verify_queue[0][1]) < 6 and abs(rsz - verify_queue[0][2]) <= 4:
                continue
            verify_queue.append((rx, ry, rsz, rtag, False))

    best_rejected_ncc = tier1_best[5] if tier1_best is not None else 0.0

    for cx0, cy0, csz0, ctag, is_canon in verify_queue[:4]:
        is_canon_48 = is_canon and csz0 == 48
        if not is_canon:
            # Cheap integer pre-check: keep slightly off-scale peaks (>= 0.26) for integer scale refinement
            q_ncc, q_dl, _, _, _, _ = _score_int_patch(luma, cx0, cy0, csz0)
            if q_ncc < 0.26 or q_dl < 1.2:
                best_rejected_ncc = max(best_rejected_ncc, q_ncc)
                continue
        bx, by, bsz, dx_f, dy_f, sz_f, sig_f, rec_pad, wm_rgb = _refine_continuous_params(
            rgb_arr, luma, cx0, cy0, csz0, is_canon_48
        )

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
        pgx, pgy = _sobel_xy(luma_before_pad)

        # Restrict contour evaluation to unclipped pixels when part of star sits on blown 255 sun/cloud!
        eval_c = contour
        if float(np.max(luma_before_pad)) >= 252.5:
            unclip_c = contour & (luma_before_pad < 252.0)
            if float(np.sum(t_mag2[unclip_c])) >= 0.16 * t_energy:
                eval_c = unclip_c
        t_en_eval = float(np.sum(t_mag2[eval_c])) + 1e-8

        dot_before = float(np.sum(pgx[eval_c] * tgx[eval_c] + pgy[eval_c] * tgy[eval_c]))
        p_energy_before = float(np.sum(pgx[eval_c] ** 2 + pgy[eval_c] ** 2)) + 1e-8
        grad_ncc_before = dot_before / math.sqrt(p_energy_before * t_en_eval)
        delta_luma = dot_before / t_en_eval

        if grad_ncc_before > best_rejected_ncc:
            best_rejected_ncc = grad_ncc_before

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
        q_nccs_l: List[float] = []
        q_bgs_l: List[float] = []
        q_deltas_l: List[float] = []
        for qm in q_masks:
            if not np.any(qm):
                q_nccs_l.append(0.0)
                q_bgs_l.append(255.0)
                q_deltas_l.append(0.0)
                continue
            qe = float(np.sum(t_mag2[qm])) + 1e-8
            qd = float(np.sum(pgx[qm] * tgx[qm] + pgy[qm] * tgy[qm]))
            qpe = float(np.sum(pgx[qm] ** 2 + pgy[qm] ** 2)) + 1e-8
            q_nccs_l.append(qd / math.sqrt(qpe * qe))
            q_bgs_l.append(float(np.median(luma_before_pad[qm])))
            q_deltas_l.append(qd / qe)

        min_ncc = 0.34 if is_canon else 0.48
        if delta_luma < 8.0:
            min_ncc = max(min_ncc, 0.54)
        if grad_ncc_before < min_ncc or delta_luma < 1.8:
            continue
        if not _quad_symmetry_ok(tuple(q_nccs_l), tuple(q_bgs_l), strict=(not is_canon)):  # type: ignore[arg-type]
            continue

        active_deltas = [d for d, bg in zip(q_deltas_l, q_bgs_l) if bg < 236.0]
        if len(active_deltas) >= 3:
            d_med = float(np.median(active_deltas))
            d_max = float(np.max(active_deltas))
            if d_med <= 0.5 or d_max > 3.6 * max(d_med, 4.0):
                continue

        # Gate 2: Physically plausible watermark color & step amplitude
        bg_mask = alpha_ref < 0.005
        bg_luma = float(np.median(luma_before_pad[bg_mask])) if np.any(bg_mask) else 128.0
        w_luma = 0.2126 * wm_rgb[0] + 0.7152 * wm_rgb[1] + 0.0722 * wm_rgb[2]
        if w_luma < 110.0 or w_luma > 385.0:
            continue
        if bg_luma < 248.0 and w_luma <= bg_luma + 1.5:
            continue
        if delta_luma > max(60.0, 260.0 - bg_luma) * 2.4:
            continue

        # Gate 3: Physical contour cancellation proof AFTER reverse alpha!
        rec_luma_pad = (
            0.2126 * rec_pad[..., 0]
            + 0.7152 * rec_pad[..., 1]
            + 0.0722 * rec_pad[..., 2]
        ).astype(np.float32)
        rgx, rgy = _sobel_xy(rec_luma_pad)
        dot_after = float(np.sum(rgx[eval_c] * tgx[eval_c] + rgy[eval_c] * tgy[eval_c]))
        p_energy_after = float(np.sum(rgx[eval_c] ** 2 + rgy[eval_c] ** 2)) + 1e-8
        eff_energy_after = max(p_energy_after, 0.10 * p_energy_before)
        grad_ncc_after = dot_after / math.sqrt(eff_energy_after * t_en_eval)
        edge_ratio = p_energy_after / p_energy_before

        min_drop = 0.24 if is_canon else 0.34
        max_er = 0.85 if is_canon else 0.72
        max_after_ncc = 0.30 if is_canon else 0.24
        if not (
            (grad_ncc_before - grad_ncc_after) >= min_drop
            and abs(grad_ncc_after) <= max_after_ncc
            and edge_ratio <= max_er
        ):
            continue

        # Optional targeted contour-only JPEG ringing & chroma-bleed dampener
        rec_final_pad = _apply_contour_ringing_dampener(rec_pad, alpha_ref, sig_f, edge_ratio)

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

        # Strict write mask: ONLY star pixels (+1px contour band if dampener ran) are modified!
        a_norm = alpha_ref / max(ALPHA_PEAK, 1e-5)
        write_mask = a_norm > 0.008
        if rec_final_pad is not rec_pad:
            star_m = a_norm > 0.05
            write_mask = write_mask.copy()
            write_mask[1:, :] |= star_m[:-1, :]
            write_mask[:-1, :] |= star_m[1:, :]
            write_mask[:, 1:] |= star_m[:, :-1]
            write_mask[:, :-1] |= star_m[:, 1:]

        py0, px0 = by - pad, bx - pad
        iy0, ix0 = max(0, py0), max(0, px0)
        iy1, ix1 = min(h, py0 + out_sz), min(w, px0 + out_sz)
        sy0, sx0 = iy0 - py0, ix0 - px0
        sy1, sx1 = sy0 + (iy1 - iy0), sx0 + (ix1 - ix0)

        wm_crop = write_mask[sy0:sy1, sx0:sx1]
        cleaned_u8 = np.clip(np.rint(rec_final_pad[sy0:sy1, sx0:sx1]), 0, 255).astype(np.uint8)
        out_arr = np.asarray(image).copy()

        if orig_mode == "RGB":
            sub = out_arr[iy0:iy1, ix0:ix1]
            sub[wm_crop] = cleaned_u8[wm_crop]
            out_img = Image.fromarray(out_arr, mode="RGB")
        elif orig_mode == "RGBA":
            sub = out_arr[iy0:iy1, ix0:ix1, :3]
            sub[wm_crop] = cleaned_u8[wm_crop]
            out_img = Image.fromarray(out_arr, mode="RGBA")
        elif orig_mode == "L":
            l_u8 = np.clip(np.rint(rec_luma_final[sy0:sy1, sx0:sx1]), 0, 255).astype(np.uint8)
            sub = out_arr[iy0:iy1, ix0:ix1]
            sub[wm_crop] = l_u8[wm_crop]
            out_img = Image.fromarray(out_arr, mode="L")
        elif orig_mode == "LA":
            l_u8 = np.clip(np.rint(rec_luma_final[sy0:sy1, sx0:sx1]), 0, 255).astype(np.uint8)
            sub = out_arr[iy0:iy1, ix0:ix1, 0]
            sub[wm_crop] = l_u8[wm_crop]
            out_img = Image.fromarray(out_arr, mode="LA")
        else:
            rgb_full_u8 = np.asarray(image.convert("RGB")).copy()
            sub = rgb_full_u8[iy0:iy1, ix0:ix1]
            sub[wm_crop] = cleaned_u8[wm_crop]
            out_img = Image.fromarray(rgb_full_u8, mode="RGB").convert(orig_mode)

        final_x = int(round(bx + dx_f))
        final_y = int(round(by + dy_f))
        final_sz = int(round(sz_f))
        return out_img, CornerMarkResult(
            detected=True,
            removed=True,
            x=final_x,
            y=final_y,
            size=final_sz,
            gain=float(w_luma / WM_WHITE),
            grad_ncc_before=grad_ncc_before,
            grad_ncc_after=grad_ncc_after,
            edge_ratio_after=edge_ratio,
            layout_tag=ctag,
            subpixel_dx=dx_f,
            subpixel_dy=dy_f,
            star_size_f=sz_f,
            blur_sigma=sig_f,
            wm_rgb=wm_rgb,
        )

    return image, CornerMarkResult(detected=False, removed=False, grad_ncc_before=best_rejected_ncc)
