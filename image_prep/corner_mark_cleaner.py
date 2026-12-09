"""Automatic detection and Reverse Alpha Blending removal of bottom-right translucent corner marks.

Alpha template and color constant (W = 252.2) were empirically extracted from 14 multi-aspect-ratio
reference samples (black, mid-grey, and white backgrounds).
"""

from __future__ import annotations

import base64
import zlib
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

# Exact 48x48 uint8 premultiplied brightness map (median across 11 pure-black aspect ratios, max=77)
_PREMULT_48_ZLIB_B64 = (
    "eNq1lqsagzAMhWMwiCHgBYbYRCeqK4ZIBYjz/q+zC99urKU5fNuvT9IkbZKKJFEVhhboGP0JcIxegZELhwrI3/TBLK9xp6bc"
    "A55zb85AH3pbBgc86Zloroy7slzf9NCqpD/jg2Ar5QvPyVcNqoAE59w9N4okmjboR+Q4fqu7gBWWR9QeBXxt9f20mJ9f50YY"
    "UdeJgkIjp4/SOrPJ5Np5HHiLOrRb63m3iFbfiT5cxr1Pt1bmiNjkenFIxlL9ql/4fhRZPL2hNB+qj6RjeeY205veMqL71T5c"
    "SyES24hZGOS+oPfRnIH/3z6VyVycbf8B9r8hMRfOBcE09Os="
)

# Empirically calibrated watermark white value minimizing recovery error across B=0, B=128, B=255
WM_WHITE = 252.2
MAX_ALPHA_CLAMP = 0.92


def _load_canonical_alpha_48() -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(_PREMULT_48_ZLIB_B64))
    u8 = np.frombuffer(raw, dtype=np.uint8).reshape((48, 48)).astype(np.float32)
    return np.clip(u8 / WM_WHITE, 0.0, MAX_ALPHA_CLAMP)


ALPHA_48: np.ndarray = _load_canonical_alpha_48()
_RESAMPLED_CACHE: dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}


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


def _get_template_for_size(size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    cached = _RESAMPLED_CACHE.get(size)
    if cached is not None:
        return cached
    if size == 48:
        alpha = ALPHA_48.copy()
    else:
        im = Image.fromarray((ALPHA_48 * 255.0).astype(np.uint8), mode="L")
        im_r = im.resize((size, size), resample=Image.Resampling.BILINEAR)
        alpha = np.asarray(im_r, dtype=np.float32) / 255.0
        alpha[alpha < 0.004] = 0.0
    # Pad template by 2px zeros so gradients at the star tips are captured accurately
    alpha_pad = np.pad(alpha, 2, mode="constant", constant_values=0.0)
    tgx, tgy = _sobel_xy(alpha_pad)
    t_energy = float(np.sum(tgx * tgx + tgy * tgy)) + 1e-8
    entry = (alpha, tgx, tgy, t_energy)
    _RESAMPLED_CACHE[size] = entry
    return entry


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
        }


def _candidate_layouts(w: int, h: int) -> List[Tuple[int, int, int, str, bool]]:
    """Return prioritized (size, margin_r, margin_b, tag, is_primary) candidates."""
    raw: List[Tuple[int, int, int, str, bool]] = [
        # Verified across all 14 multi-aspect 2K reference samples
        (48, 96, 96, "2k_48_m96", True),
        # Standard 1K (<= 1024px) placement
        (48, 32, 32, "1k_48_m32", True),
        # Standard large (> 1024px) 96px placement
        (96, 64, 64, "lg_96_m64", True),
        # Additional common export/scaled placements
        (96, 96, 96, "4k_96_m96", True),
        (96, 192, 192, "4k_96_m192", True),
        (48, 64, 64, "std_48_m64", False),
        (64, 64, 64, "std_64_m64", False),
        (64, 48, 48, "std_64_m48", False),
        (32, 32, 32, "sm_32_m32", False),
        (24, 48, 48, "half2k_24_m48", False),
    ]

    # Proportional scale candidates for resized images relative to 2K (2720x1530) and 1K (1024x1024)
    scale_2k = float(np.sqrt((w * h) / (2720.0 * 1530.0)))
    sz_2k = int(round(48.0 * scale_2k))
    mr_2k = int(round(96.0 * scale_2k))
    if 16 <= sz_2k <= 160:
        raw.append((sz_2k, mr_2k, mr_2k, f"prop2k_{sz_2k}_m{mr_2k}", False))

    scale_1k = min(w, h) / 1024.0
    sz_1k = int(round(48.0 * scale_1k))
    mr_1k = int(round(32.0 * scale_1k))
    if 16 <= sz_1k <= 160:
        raw.append((sz_1k, mr_1k, mr_1k, f"prop1k_{sz_1k}_m{mr_1k}", False))

    out: List[Tuple[int, int, int, str, bool]] = []
    seen: set[Tuple[int, int, int]] = set()
    for sz, mr, mb, tag, is_pri in raw:
        x = w - mr - sz
        y = h - mb - sz
        if x < 2 or y < 2 or x + sz + 2 > w or y + sz + 2 > h:
            continue
        key = (sz, x, y)
        if key not in seen:
            seen.add(key)
            out.append((sz, x, y, tag, is_pri))
    return out


def _score_patch(
    luma: np.ndarray,
    x: int,
    y: int,
    size: int,
) -> Tuple[float, float, float, float]:
    """Return (grad_ncc, g_est, bg_ring_mean, contour_edge_energy) for patch at (x, y, size)."""
    alpha, tgx, tgy, t_energy = _get_template_for_size(size)
    patch_pad = luma[y - 2 : y + size + 2, x - 2 : x + size + 2]
    pgx, pgy = _sobel_xy(patch_pad)

    # Restrict correlation to the star contour band (where template gradient is nonzero)
    contour = (tgx * tgx + tgy * tgy) > 1e-5
    dot = float(np.sum(pgx[contour] * tgx[contour] + pgy[contour] * tgy[contour]))
    p_energy = float(np.sum(pgx[contour] * pgx[contour] + pgy[contour] * pgy[contour])) + 1e-8
    grad_ncc = dot / float(np.sqrt(p_energy * t_energy))

    # Background ring mean outside star silhouette
    patch = patch_pad[2:-2, 2:-2]
    bg_mask = alpha < 0.005
    bg_ring_mean = float(np.median(patch[bg_mask])) if np.any(bg_mask) else float(np.median(patch))
    denom = max(8.0, WM_WHITE - bg_ring_mean) * t_energy
    g_est = dot / denom
    return grad_ncc, g_est, bg_ring_mean, p_energy


def _apply_reverse_alpha(
    rgb_patch: np.ndarray, alpha: np.ndarray, gain: float
) -> np.ndarray:
    a_eff = np.clip(alpha * gain, 0.0, MAX_ALPHA_CLAMP)
    a3 = a_eff[..., None]
    rec = (rgb_patch - a3 * WM_WHITE) / np.maximum(1.0 - a3, 1.0 - MAX_ALPHA_CLAMP)
    return np.clip(rec, 0.0, 255.0)


def detect_and_remove_corner_mark(image: Image.Image) -> Tuple[Image.Image, CornerMarkResult]:
    """Automatically detect and remove the translucent bottom-right corner mark if present.

    Leaves images without the mark 100% untouched. Preserves color mode and alpha channel.
    """
    w, h = image.size
    if w < 64 or h < 64:
        return image, CornerMarkResult(detected=False, removed=False)

    orig_mode = image.mode
    if orig_mode in ("RGBA", "LA"):
        rgb_arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    elif orig_mode == "RGB":
        rgb_arr = np.asarray(image, dtype=np.float32)
    elif orig_mode == "L":
        l_arr = np.asarray(image, dtype=np.float32)
        rgb_arr = np.stack([l_arr, l_arr, l_arr], axis=-1)
    else:
        rgb_arr = np.asarray(image.convert("RGB"), dtype=np.float32)

    luma = (0.2126 * rgb_arr[..., 0] + 0.7152 * rgb_arr[..., 1] + 0.0722 * rgb_arr[..., 2]).astype(np.float32)
    candidates = _candidate_layouts(w, h)
    if not candidates:
        return image, CornerMarkResult(detected=False, removed=False)

    best_score = -1.0
    best_cand: Optional[Tuple[int, int, int, str, bool, float, float, float]] = None

    for sz, x, y, tag, is_pri in candidates:
        grad_ncc, g_est, bg_mean, p_energy = _score_patch(luma, x, y, sz)
        if grad_ncc > best_score:
            best_score = grad_ncc
            best_cand = (sz, x, y, tag, is_pri, g_est, bg_mean, p_energy)

    if best_cand is None:
        return image, CornerMarkResult(detected=False, removed=False)

    sz, bx, by, tag, is_pri, g_est, bg_mean, p_energy_before = best_cand

    # Local +-2px sub-alignment refinement around best candidate
    if best_score >= 0.22:
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = bx + dx, by + dy
                if nx < 2 or ny < 2 or nx + sz + 2 > w or ny + sz + 2 > h:
                    continue
                sc, ge, bm, pe = _score_patch(luma, nx, ny, sz)
                if sc > best_score + 0.02:
                    best_score = sc
                    bx, by, g_est, bg_mean, p_energy_before = nx, ny, ge, bm, pe

    min_ncc = 0.34 if is_pri else 0.48
    if best_score < min_ncc:
        return image, CornerMarkResult(detected=False, removed=False, grad_ncc_before=best_score)

    # Skip near-white backgrounds where the mark is already invisible (< 8 gray levels)
    if (WM_WHITE - bg_mean) < 8.0:
        return image, CornerMarkResult(detected=False, removed=False, grad_ncc_before=best_score)

    if not (0.50 <= g_est <= 2.15):
        return image, CornerMarkResult(detected=False, removed=False, grad_ncc_before=best_score)

    # Snap near-unity gain to exact 1.000 so native 2K images use exact empirical alpha without noise bias
    gain = 1.0 if (0.85 <= g_est <= 1.15) else float(np.clip(g_est, 0.55, 2.00))

    alpha, tgx, tgy, t_energy = _get_template_for_size(sz)
    contour = (tgx * tgx + tgy * tgy) > 1e-5

    # Gate 3: Apply reverse alpha on candidate patch & verify contour energy strictly decreases!
    patch_rgb_pad = rgb_arr[by - 2 : by + sz + 2, bx - 2 : bx + sz + 2].copy()
    patch_rgb_pad[2:-2, 2:-2] = _apply_reverse_alpha(patch_rgb_pad[2:-2, 2:-2], alpha, gain)

    rec_luma_pad = (
        0.2126 * patch_rgb_pad[..., 0]
        + 0.7152 * patch_rgb_pad[..., 1]
        + 0.0722 * patch_rgb_pad[..., 2]
    ).astype(np.float32)
    rgx, rgy = _sobel_xy(rec_luma_pad)
    dot_after = float(np.sum(rgx[contour] * tgx[contour] + rgy[contour] * tgy[contour]))
    p_energy_after = float(np.sum(rgx[contour] * rgx[contour] + rgy[contour] * rgy[contour])) + 1e-8
    # Regularize denominator by 10% of pre-removal energy so near-zero residual (perfect removal on flat bg)
    # does not amplify sub-LSB rounding into a large normalized correlation score.
    eff_energy_after = max(p_energy_after, 0.10 * p_energy_before)
    grad_ncc_after = dot_after / float(np.sqrt(eff_energy_after * t_energy))
    edge_ratio = p_energy_after / p_energy_before

    # Strict physical proof: removing a true mark cancels the star gradient and reduces contour energy
    verified = (
        (best_score - grad_ncc_after) >= 0.24
        and abs(grad_ncc_after) <= 0.30
        and edge_ratio <= 0.85
    )
    if not verified:
        return image, CornerMarkResult(
            detected=False,
            removed=False,
            grad_ncc_before=best_score,
            grad_ncc_after=grad_ncc_after,
            edge_ratio_after=edge_ratio,
        )

    # Commit cleaned patch while strictly preserving exact original color mode and Alpha channel
    cleaned_patch_u8 = np.clip(np.rint(patch_rgb_pad[2:-2, 2:-2]), 0, 255).astype(np.uint8)
    out_arr = np.asarray(image).copy()
    if orig_mode == "RGB":
        out_arr[by : by + sz, bx : bx + sz] = cleaned_patch_u8
        out_img = Image.fromarray(out_arr, mode="RGB")
    elif orig_mode == "RGBA":
        out_arr[by : by + sz, bx : bx + sz, :3] = cleaned_patch_u8
        out_img = Image.fromarray(out_arr, mode="RGBA")
    elif orig_mode == "L":
        l_clean = np.clip(np.rint(rec_luma_pad[2:-2, 2:-2]), 0, 255).astype(np.uint8)
        out_arr[by : by + sz, bx : bx + sz] = l_clean
        out_img = Image.fromarray(out_arr, mode="L")
    elif orig_mode == "LA":
        l_clean = np.clip(np.rint(rec_luma_pad[2:-2, 2:-2]), 0, 255).astype(np.uint8)
        out_arr[by : by + sz, bx : bx + sz, 0] = l_clean
        out_img = Image.fromarray(out_arr, mode="LA")
    else:
        rgb_full = np.asarray(image.convert("RGB")).copy()
        rgb_full[by : by + sz, bx : bx + sz] = cleaned_patch_u8
        out_img = Image.fromarray(rgb_full, mode="RGB").convert(orig_mode)

    return out_img, CornerMarkResult(
        detected=True,
        removed=True,
        x=bx,
        y=by,
        size=sz,
        gain=gain,
        grad_ncc_before=best_score,
        grad_ncc_after=grad_ncc_after,
        edge_ratio_after=edge_ratio,
        layout_tag=tag,
    )
