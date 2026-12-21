"""Per-image content-adaptive detail-preserving multi-domain pixel signal conditioning (v6, R6, R7, C6, A4, A6).

5-Stage Architecture (preserves razor-sharp edges/details with zero smudging or banding):
  1. Gradient-budgeted smooth 7-mode elastic cubic phase warp (zero border displacement).
  2. YCbCr Coring Detail-Preserving Micro-Resample (DPR): scrubs low-amplitude hidden carrier
     while preserving high-contrast edges via smooth quadratic coring.
  3. O(1) Edge-Preserving Guided Filter carrier scrub on Y (r=2) and Cb/Cr (r=4).
  4. Crisp Structural Edge Detail Lock: restores real high-contrast structural edges (|hp| > 5)
     so fine hair/lines/foliage stay sharp (zero 'bệt ảnh'), never restoring low-amplitude carriers.
  5. Multi-scale Y + Cb/Cr smooth replacement texture + TPDF blue-noise dither + percentile-anchored
     YCbCr perceptual soft-cap and 6px smooth border taper.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from PIL import Image

from .capabilities import EngineCapabilities
from .presets import ProcessingPreset
from .quality_metrics import compute_texture_and_flat_masks, gaussian_blur_2d


@dataclass(frozen=True)
class ImageContentProfile:
    width: int
    height: int
    megapixels: float
    flat_ratio: float
    texture_median: float
    texture_p90: float
    edge_ratio: float
    dynamic_range: float
    content_class: str  # "smooth_gradient", "mixed_scene", "detailed_texture"
    flat_tex_floor: float = 1.35

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "megapixels": round(self.megapixels, 3),
            "flat_ratio": round(self.flat_ratio, 4),
            "texture_median": round(self.texture_median, 3),
            "texture_p90": round(self.texture_p90, 3),
            "edge_ratio": round(self.edge_ratio, 4),
            "dynamic_range": round(self.dynamic_range, 2),
            "content_class": self.content_class,
        }


@dataclass(frozen=True)
class ConditioningParams:
    strength_scale: float
    warp_px: float
    spectral_amp: float
    dither_amp: float
    filter_mix: float
    flat_floor: float
    chroma_ratio: float
    dpr_scale: float = 0.86
    dpr_mix_y: float = 0.65
    dpr_mix_c: float = 0.85
    guided_eps_y: float = 20.0
    guided_eps_c: float = 46.0
    guided_mix_c: float = 0.82
    edge_lock: float = 0.72
    cap_y_flat: float = 1.45
    cap_y_tex: float = 5.60
    cap_c_flat: float = 0.65
    cap_c_tex: float = 2.65
    flat_tex_floor: float = 1.35
    tex_p90: float = 6.0

    def to_dict(self) -> dict:
        return {
            "strength_scale": round(self.strength_scale, 4),
            "warp_px": round(self.warp_px, 4),
            "spectral_amp": round(self.spectral_amp, 4),
            "dither_amp": round(self.dither_amp, 4),
            "filter_mix": round(self.filter_mix, 4),
            "flat_floor": round(self.flat_floor, 4),
            "chroma_ratio": round(self.chroma_ratio, 4),
            "dpr_scale": round(self.dpr_scale, 3),
            "guided_mix_c": round(self.guided_mix_c, 3),
            "edge_lock": round(self.edge_lock, 3),
        }


def _extract_luma(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr.astype(np.float32)
    return (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.float32)


def _rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.stack([y, cb, cr], axis=-1).astype(np.float32)


def _ycbcr_to_rgb(ycc: np.ndarray) -> np.ndarray:
    y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def _box_filter_fast(arr: np.ndarray, radius: int, caps: EngineCapabilities) -> np.ndarray:
    """O(1)-per-pixel separable box filter (OpenCV SIMD in Enhanced tier, pure-NumPy cumsum in Core tier)."""
    r = max(1, int(radius))
    if caps.has_opencv:
        import cv2

        k = (2 * r + 1, 2 * r + 1)
        return cv2.boxFilter(arr.astype(np.float32, copy=False), -1, k, borderType=cv2.BORDER_REFLECT_101)

    a = arr.astype(np.float32, copy=False)
    ksize = float(2 * r + 1)
    # Horizontal O(1) cumsum pass
    pad_x = np.pad(a, ((0, 0), (r, r)) if a.ndim == 2 else ((0, 0), (r, r), (0, 0)), mode="reflect")
    csx = np.cumsum(pad_x, axis=1, dtype=np.float64)
    w = a.shape[1]
    tmp = np.empty_like(a, dtype=np.float32)
    tmp[:, 0] = (csx[:, 2 * r] / ksize).astype(np.float32)
    if w > 1:
        tmp[:, 1:] = ((csx[:, 2 * r + 1 : 2 * r + w] - csx[:, 0 : w - 1]) / ksize).astype(np.float32)
    # Vertical O(1) cumsum pass
    pad_y = np.pad(tmp, ((r, r), (0, 0)) if a.ndim == 2 else ((r, r), (0, 0), (0, 0)), mode="reflect")
    csy = np.cumsum(pad_y, axis=0, dtype=np.float64)
    h = a.shape[0]
    out = np.empty_like(a, dtype=np.float32)
    out[0, :] = (csy[2 * r, :] / ksize).astype(np.float32)
    if h > 1:
        out[1:, :] = ((csy[2 * r + 1 : 2 * r + h, :] - csy[0 : h - 1, :]) / ksize).astype(np.float32)
    return out


def _guided_filter(img: np.ndarray, radius: int, eps: float | np.ndarray, caps: EngineCapabilities) -> np.ndarray:
    """He et al. O(1) edge-preserving Guided Filter: scrubs low-variance carriers while keeping real edges sharp."""
    mI = _box_filter_fast(img, radius, caps)
    mII = _box_filter_fast(img * img, radius, caps)
    vI = np.maximum(mII - mI * mI, 0.0)
    if isinstance(eps, np.ndarray):
        eps_b = eps.reshape(1, 1, -1) if img.ndim == 3 else float(eps[0])
    else:
        eps_b = float(eps)
    a = vI / (vI + eps_b)
    b = (1.0 - a) * mI
    ma = _box_filter_fast(a, radius, caps)
    mb = _box_filter_fast(b, radius, caps)
    return (ma * img + mb).astype(np.float32)


def _resize_float_plane(plane: np.ndarray, dst_w: int, dst_h: int, caps: EngineCapabilities, down: bool) -> np.ndarray:
    if caps.has_opencv:
        import cv2

        interp = cv2.INTER_AREA if down else cv2.INTER_CUBIC
        return cv2.resize(plane.astype(np.float32, copy=False), (dst_w, dst_h), interpolation=interp)
    resamp = Image.Resampling.BILINEAR if down else Image.Resampling.BICUBIC
    if plane.ndim == 2:
        return np.array(Image.fromarray(plane.astype(np.float32), mode="F").resize((dst_w, dst_h), resample=resamp), dtype=np.float32)
    chans = [
        np.array(Image.fromarray(plane[..., c].astype(np.float32), mode="F").resize((dst_w, dst_h), resample=resamp), dtype=np.float32)
        for c in range(plane.shape[2])
    ]
    return np.stack(chans, axis=-1)


def analyze_image_profile(
    img: Image.Image, caps: EngineCapabilities
) -> Tuple[ImageContentProfile, np.ndarray]:
    """Profile image spatial complexity and produce a smooth continuous activity mask in [0..1] (R7)."""
    rgb = img.convert("RGB") if img.mode not in ("RGB", "L") else img
    arr = np.asarray(rgb, dtype=np.float32)
    luma = _extract_luma(arr)
    h, w = luma.shape

    texture_energy, flat_mask, _ = compute_texture_and_flat_masks(
        luma, use_scipy=caps.has_scipy, use_opencv=caps.has_opencv
    )
    flat_ratio = float(np.mean(flat_mask))
    tex_sample = texture_energy[::2, ::2]
    texture_median = float(np.median(tex_sample))
    texture_p90 = float(np.percentile(tex_sample, 90.0))
    flat_tex_floor = max(1.35, float(np.percentile(tex_sample, 13.0)))

    gx = np.zeros_like(luma)
    gy = np.zeros_like(luma)
    gx[:, 1:-1] = 0.5 * (luma[:, 2:] - luma[:, :-2])
    gy[1:-1, :] = 0.5 * (luma[2:, :] - luma[:-2, :])
    grad = np.sqrt(gx * gx + gy * gy)
    edge_ratio = float(np.mean(grad > 12.0))
    luma_sample = luma[::2, ::2]
    dynamic_range = float(np.percentile(luma_sample, 99.0) - np.percentile(luma_sample, 1.0))

    if flat_ratio >= 0.72 or texture_p90 < 1.8:
        content_class = "smooth_gradient"
    elif flat_ratio <= 0.28 and texture_median >= 2.2:
        content_class = "detailed_texture"
    else:
        content_class = "mixed_scene"

    # Percentile-anchored smooth continuous activity map: 0 on the quietest flat regions even in dense forests!
    span = max(2.8, texture_p90 - flat_tex_floor)
    norm_tex = np.clip((texture_energy - flat_tex_floor * 0.92) / span, 0.0, 1.0)
    raw_activity = np.tanh(1.65 * norm_tex).astype(np.float32)
    activity_map = gaussian_blur_2d(raw_activity, sigma=3.8, use_scipy=caps.has_scipy, use_opencv=caps.has_opencv)
    activity_map = np.clip(activity_map, 0.0, 1.0)

    profile = ImageContentProfile(
        width=w,
        height=h,
        megapixels=(w * h) / 1_000_000.0,
        flat_ratio=flat_ratio,
        texture_median=texture_median,
        texture_p90=texture_p90,
        edge_ratio=edge_ratio,
        dynamic_range=dynamic_range,
        content_class=content_class,
        flat_tex_floor=flat_tex_floor,
    )
    return profile, activity_map


def build_adaptive_params(
    profile: ImageContentProfile,
    preset: ProcessingPreset,
    strength_scale: float = 1.0,
    flat_guard_boost: float = 1.0,
    detail_guard_boost: float = 1.0,
) -> ConditioningParams:
    """Compute per-image adaptive v6 multi-domain parameters derived from image content + preset (R7, R8)."""
    pk = preset.key
    s = float(strength_scale)
    fg = max(0.35, float(flat_guard_boost))
    dg = max(1.0, float(detail_guard_boost))

    # Base preset profiles calibrated to pass strict Q1-Q5 while maximizing multi-band carrier disruption
    if pk == "high_fidelity":
        base_warp = 0.42
        dpr_s = 0.90
        dpr_y, dpr_c = 0.56, 0.78
        eps_y, eps_c = 15.0, 32.0
        gmix_y, gmix_c = 0.48, 0.74
        edge_lock = 0.76
        ny, nc, dith = 0.28, 0.20, 0.28
        cy_f, cy_t = 0.85, 3.40
        cc_f, cc_t = 0.36, 1.55
    elif pk in ("strong", "deep"):
        base_warp = 1.68 if pk == "deep" else 1.65
        dpr_s = 0.70
        dpr_y, dpr_c = 0.92, 0.98
        eps_y, eps_c = 58.0, 128.0
        gmix_y, gmix_c = 0.86, 0.96
        edge_lock = 0.90 if pk == "deep" else 0.88
        ny, nc, dith = 0.82, 0.64, 0.58
        cy_f, cy_t = 2.15, 10.50
        cc_f, cc_t = 0.96, 4.60
    else:  # balanced (or custom)
        base_warp = 0.95
        dpr_s = 0.80
        dpr_y, dpr_c = 0.80, 0.92
        eps_y, eps_c = 34.0, 72.0
        gmix_y, gmix_c = 0.72, 0.90
        edge_lock = 0.82
        ny, nc, dith = 0.52, 0.40, 0.42
        cy_f, cy_t = 1.40, 6.60
        cc_f, cc_t = 0.62, 2.95

    res_factor = float(np.clip(0.90 + 0.10 * np.log1p(profile.megapixels), 0.90, 1.22))

    if profile.content_class == "smooth_gradient":
        # Pure smooth gradients: keep subtle warp + smooth multi-scale dither, disable aggressive DPR/guided blur
        dpr_s = 0.96
        dpr_y *= 0.25
        dpr_c *= 0.45
        gmix_y *= 0.20
        gmix_c *= 0.40
        base_warp *= 0.65
        ny *= 0.88
        nc *= 0.45
        dith *= 1.25
        base_flat_floor = 0.56
    elif profile.content_class == "detailed_texture":
        # Dense texture photos (foliage/fabric): protect quietest 10% flat_mask tightly while scrubbing textured detail
        cy_f *= 0.82
        cc_f *= 0.78
        edge_lock = min(0.92, edge_lock * 1.08)
        base_flat_floor = 0.14
    else:
        base_flat_floor = 0.16

    flat_floor = float(np.clip(base_flat_floor / fg, 0.04, 0.90))
    # Detail guard tightens DPR/guided on Y and boosts structural edge lock if texture_detail_retention ever dipped
    dpr_scale_eff = float(np.clip(1.0 - (1.0 - dpr_s) * min(1.35, s) / np.sqrt(dg), 0.66, 0.97))
    dpr_y_eff = float(np.clip(dpr_y * min(1.25, s) / np.sqrt(dg), 0.0, 0.96))
    dpr_c_eff = float(np.clip(dpr_c * min(1.25, s), 0.0, 0.98))
    gmix_y_eff = float(np.clip(gmix_y * min(1.25, s) / np.sqrt(dg), 0.0, 0.90))
    gmix_c_eff = float(np.clip(gmix_c * min(1.25, s), 0.0, 0.97))
    edge_lock_eff = float(np.clip(edge_lock * (1.0 + 0.12 * (dg - 1.0)), 0.45, 0.96))

    warp_px = float(np.clip(base_warp * res_factor * s / np.sqrt(fg), 0.06, 2.20))
    spectral_amp = float(np.clip(ny * s / np.sqrt(fg), 0.08, 2.50))
    dither_amp = float(np.clip(dith * s / fg, 0.06, 1.60))
    chroma_ratio = float(np.clip((nc / max(ny, 0.05)) * (1.0 / np.sqrt(fg)), 0.10, 1.20))

    return ConditioningParams(
        strength_scale=s,
        warp_px=warp_px,
        spectral_amp=spectral_amp,
        dither_amp=dither_amp,
        filter_mix=gmix_y_eff,
        flat_floor=flat_floor,
        chroma_ratio=chroma_ratio,
        dpr_scale=dpr_scale_eff,
        dpr_mix_y=dpr_y_eff,
        dpr_mix_c=dpr_c_eff,
        guided_eps_y=float(eps_y * min(1.35, s)),
        guided_eps_c=float(eps_c * min(1.35, s)),
        guided_mix_c=gmix_c_eff,
        edge_lock=edge_lock_eff,
        cap_y_flat=float(cy_f * min(1.25, s) / fg),
        cap_y_tex=float(cy_t * min(1.35, s)),
        cap_c_flat=float(cc_f * min(1.25, s) / fg),
        cap_c_tex=float(cc_t * min(1.35, s)),
        flat_tex_floor=profile.flat_tex_floor,
        tex_p90=profile.texture_p90,
    )


def _derive_deterministic_seed(arr: np.ndarray, preset_key: str, tag: str) -> int:
    h = hashlib.sha256()
    flat = np.ascontiguousarray(arr).view(np.uint8)
    step = max(1, flat.size // 65536)
    h.update(flat[::step].tobytes())
    h.update(f"|{arr.shape}|{preset_key}|{tag}".encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "little")


def _build_smooth_warp_field(
    h: int,
    w: int,
    amp_px: float,
    activity_map: np.ndarray,
    luma: np.ndarray,
    rng: np.random.Generator,
    caps: EngineCapabilities,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gradient-budgeted zero-boundary 7-mode smooth elastic displacement field."""
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    border_window = np.sqrt(np.maximum(np.outer(np.sin(np.pi * ys), np.sin(np.pi * xs)), 0.0)).astype(np.float32)

    gx = np.zeros_like(luma, dtype=np.float32)
    gy = np.zeros_like(luma, dtype=np.float32)
    gx[:, 1:-1] = 0.5 * (luma[:, 2:] - luma[:, :-2])
    gy[1:-1, :] = 0.5 * (luma[2:, :] - luma[:-2, :])
    grad = np.sqrt(gx * gx + gy * gy)
    edge_guard = (1.0 / (1.0 + (grad / 9.5) ** 2)).astype(np.float32)
    edge_guard = gaussian_blur_2d(edge_guard, sigma=1.8, use_scipy=caps.has_scipy, use_opencv=caps.has_opencv)

    dx = np.zeros((h, w), dtype=np.float32)
    dy = np.zeros((h, w), dtype=np.float32)

    n_modes = 7
    for _ in range(n_modes):
        fx = float(rng.uniform(1.0, 5.2))
        fy = float(rng.uniform(1.0, 5.2))
        ph_x = float(rng.uniform(0.0, 2.0 * np.pi))
        ph_y = float(rng.uniform(0.0, 2.0 * np.pi))
        weight = float(rng.uniform(0.5, 1.0)) / n_modes
        ax = (2.0 * np.pi * fx * xs + ph_x).astype(np.float32)
        by = (2.0 * np.pi * fy * ys).astype(np.float32)
        dx += weight * (np.outer(np.cos(by), np.sin(ax)) + np.outer(np.sin(by), np.cos(ax)))
        cx = (2.0 * np.pi * fy * xs + ph_y).astype(np.float32)
        dy_b = (2.0 * np.pi * fx * ys).astype(np.float32)
        dy += weight * (np.outer(np.cos(dy_b), np.cos(cx)) + np.outer(np.sin(dy_b), np.sin(cx)))

    mag = float(np.sqrt(np.mean(dx * dx + dy * dy)) + 1e-6)
    dx = (dx / mag) * amp_px
    dy = (dy / mag) * amp_px

    mod = (0.42 + 0.58 * activity_map) * border_window * edge_guard
    return (dx * mod).astype(np.float32), (dy * mod).astype(np.float32)


def _remap_numpy_bilinear(arr: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    mx = np.clip(map_x, 0.0, float(w - 1))
    my = np.clip(map_y, 0.0, float(h - 1))
    x0 = np.floor(mx).astype(np.int32)
    y0 = np.floor(my).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (mx - x0).astype(np.float32)
    wy = (my - y0).astype(np.float32)
    if arr.ndim == 3:
        wx = wx[..., None]
        wy = wy[..., None]
    top = arr[y0, x0] * (1.0 - wx) + arr[y0, x1] * wx
    bot = arr[y1, x0] * (1.0 - wx) + arr[y1, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _apply_micro_warp(arr: np.ndarray, dx: np.ndarray, dy: np.ndarray, caps: EngineCapabilities) -> np.ndarray:
    h, w = arr.shape[:2]
    base_y, base_x = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    map_x = base_x + dx
    map_y = base_y + dy
    if caps.has_opencv:
        import cv2

        return cv2.remap(arr.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    return _remap_numpy_bilinear(arr, map_x, map_y)


def _multiscale_smooth_noise(h: int, w: int, rng: np.random.Generator, caps: EngineCapabilities) -> np.ndarray:
    acc = np.zeros((h, w), dtype=np.float32)
    for scale, wt in ((2, 0.42), (4, 0.35), (8, 0.25)):
        gh = max(2, h // scale)
        gw = max(2, w // scale)
        g = rng.standard_normal((gh, gw), dtype=np.float32)
        if caps.has_opencv:
            import cv2

            up = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            up = np.array(Image.fromarray(g, mode="F").resize((w, h), resample=Image.Resampling.BILINEAR), dtype=np.float32)
        acc += wt * up
    acc -= float(np.mean(acc))
    std = float(np.std(acc)) + 1e-6
    return np.clip(acc / std, -2.0, 2.0).astype(np.float32)


_DCT8_C = np.array(
    [
        [
            (np.sqrt(1.0 / 8.0) if u == 0 else np.sqrt(2.0 / 8.0))
            * np.cos(np.pi * (2 * x + 1) * u / 16.0)
            for x in range(8)
        ]
        for u in range(8)
    ],
    dtype=np.float32,
)
_DCT8_MID_MASK = np.array(
    [[1.0 if (2 <= u + v <= 9) else 0.0 for v in range(8)] for u in range(8)],
    dtype=np.float32,
)


def _shifted_dct_midband_coring(
    plane: np.ndarray,
    tau: float,
    mix_map: np.ndarray,
    ox: int,
    oy: int,
) -> np.ndarray:
    h, w = plane.shape
    bh = (h - oy) // 8
    bw = (w - ox) // 8
    if bh < 1 or bw < 1 or tau <= 0.1:
        return plane
    y1, x1 = oy + bh * 8, ox + bw * 8
    sub = plane[oy:y1, ox:x1].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)
    coeff = np.einsum("ij,abjk,lk->abil", _DCT8_C, sub, _DCT8_C, optimize=True)
    c2 = coeff * coeff
    tau2 = float(tau * tau)
    att = 1.0 - _DCT8_MID_MASK * (tau2 / (c2 + tau2))
    cored = np.einsum("ji,abjk,kl->abil", _DCT8_C, coeff * att, _DCT8_C, optimize=True)
    rec = cored.transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8)
    out = plane.copy()
    m = mix_map[oy:y1, ox:x1]
    out[oy:y1, ox:x1] = plane[oy:y1, ox:x1] * (1.0 - m) + rec * m
    return out


def apply_micro_geometric_desync(
    image: Image.Image,
    rotate_deg: float,
    zoom: float,
    preset_key: str,
    caps: EngineCapabilities,
) -> Image.Image:
    """Deterministic imperceptible micro-rotation + minimal circumscribing crop resampled to exact W x H."""
    if abs(rotate_deg) < 1e-4 and abs(zoom - 1.0) < 1e-4:
        return image
    w, h = image.size
    if w < 64 or h < 64:
        return image
    arr_u8 = np.asarray(image)
    seed = _derive_deterministic_seed(arr_u8, preset_key, "geo_v10")
    sign = 1.0 if (seed & 1) else -1.0
    angle_deg = sign * abs(float(rotate_deg))
    rad = float(np.deg2rad(abs(angle_deg)))
    min_zoom = (w * np.cos(rad) + h * np.sin(rad)) / max(1.0, float(w))
    min_zoom_h = (h * np.cos(rad) + w * np.sin(rad)) / max(1.0, float(h))
    eff_zoom = max(float(zoom), float(max(min_zoom, min_zoom_h)) + 0.002)

    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    if caps.has_opencv and image.mode in ("RGB", "RGBA", "L", "LA"):
        import cv2

        m = cv2.getRotationMatrix2D((cx, cy), angle_deg, eff_zoom)
        warped = cv2.warpAffine(
            arr_u8,
            m,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return Image.fromarray(warped, mode=image.mode)

    # Pure-Pillow fallback (Core tier, C6)
    cos_a = float(np.cos(np.deg2rad(angle_deg))) / eff_zoom
    sin_a = float(np.sin(np.deg2rad(angle_deg))) / eff_zoom
    a, b = cos_a, -sin_a
    d, e = sin_a, cos_a
    c = cx - a * cx - b * cy
    f = cy - d * cx - e * cy
    return image.transform((w, h), Image.Transform.AFFINE, (a, b, c, d, e, f), resample=Image.Resampling.BICUBIC)


def _condition_float_array(
    arr: np.ndarray,
    activity_map: np.ndarray,
    params: ConditioningParams,
    preset_key: str,
    caps: EngineCapabilities,
) -> np.ndarray:
    h, w = arr.shape[:2]
    is_rgb = arr.ndim == 3 and arr.shape[2] >= 3
    seed = _derive_deterministic_seed(
        np.clip(arr, 0, 255).astype(np.uint8),
        preset_key,
        f"v9|{params.strength_scale:.4f}|{params.flat_floor:.4f}|{params.filter_mix:.4f}|{params.dpr_scale:.3f}",
    )
    rng = np.random.default_rng(seed)

    # Smooth 6px border protection taper (prevents border_luma_shift & border_delta_e_p99!)
    by_i = np.minimum(np.arange(h, dtype=np.float32), np.arange(h - 1, -1, -1, dtype=np.float32))
    bx_i = np.minimum(np.arange(w, dtype=np.float32), np.arange(w - 1, -1, -1, dtype=np.float32))
    b_taper = np.minimum(np.clip(by_i / 6.0, 0.0, 1.0)[:, None], np.clip(bx_i / 6.0, 0.0, 1.0)[None, :]).astype(np.float32)

    orig_luma = _extract_luma(arr)
    luma_guard = np.clip((orig_luma - 28.0) / 48.0, 0.0, 1.0).astype(np.float32)

    # Stage 1: Gradient-budgeted smooth 7-mode elastic cubic warp + differential chroma phase offset
    dx, dy = _build_smooth_warp_field(h, w, params.warp_px, activity_map, orig_luma, rng, caps)
    warped = _apply_micro_warp(arr, dx, dy, caps)
    w_cap = params.cap_y_flat + params.cap_y_tex * activity_map
    if arr.ndim == 3:
        w_cap = w_cap[..., None]
    work = arr + w_cap * np.tanh((warped - arr) / np.maximum(w_cap, 1e-4))

    if is_rgb:
        ycc0 = _rgb_to_ycbcr(arr[..., :3])
        ycc = _rgb_to_ycbcr(work[..., :3])
        # Differential chroma elastic warp (decorrelates cross-channel RGB phase, invisible to human vision!)
        if params.warp_px >= 0.25:
            dxc, dyc = _build_smooth_warp_field(h, w, params.warp_px * 0.55, activity_map, orig_luma, rng, caps)
            c_mod = (activity_map * luma_guard * b_taper).astype(np.float32)
            cb_w = _apply_micro_warp(ycc[..., 1], dxc * c_mod, dyc * c_mod, caps)
            cr_w = _apply_micro_warp(ycc[..., 2], -dyc * c_mod, dxc * c_mod, caps)
            ycc[..., 1] = cb_w
            ycc[..., 2] = cr_w
        ycc_warped_y = ycc[..., 0].copy()
    else:
        ycc0 = arr.astype(np.float32, copy=False)
        ycc = work.astype(np.float32, copy=False)
        ycc_warped_y = ycc.copy()

    # Stage 2: Anisotropic YCbCr Coring Detail-Preserving Micro-Resample (non-harmonic x/y ratios!)
    if params.dpr_scale < 0.985 and min(h, w) >= 48 and (params.dpr_mix_y > 0.02 or params.dpr_mix_c > 0.02):
        nw = max(16, int(round(w * params.dpr_scale)))
        nh = max(16, int(round(h * max(0.62, params.dpr_scale * 0.94))))
        low = _resize_float_plane(_resize_float_plane(ycc, nw, nh, caps, down=True), w, h, caps, down=False)
        detail = ycc - low
        tau_y = 2.8 + 3.2 * min(1.35, params.strength_scale)
        tau_c = tau_y * 1.65
        if is_rgb:
            tau = np.array([tau_y, tau_c, tau_c], dtype=np.float32).reshape(1, 1, 3)
            w_edge = (detail * detail) / (detail * detail + tau * tau)
            restore = np.array([1.08, 1.0, 1.0], dtype=np.float32).reshape(1, 1, 3)
            dpr = low + restore * w_edge * detail
            flat_wt = np.clip(0.32 + 0.68 * activity_map, 0.25, 1.0)
            my_d = (params.dpr_mix_y * flat_wt * b_taper).astype(np.float32)
            mc_d = (params.dpr_mix_c * (0.48 + 0.52 * activity_map) * b_taper).astype(np.float32)
            ycc[..., 0] = ycc[..., 0] * (1.0 - my_d) + dpr[..., 0] * my_d
            ycc[..., 1] = ycc[..., 1] * (1.0 - mc_d) + dpr[..., 1] * mc_d
            ycc[..., 2] = ycc[..., 2] * (1.0 - mc_d) + dpr[..., 2] * mc_d
        else:
            w_edge = (detail * detail) / (detail * detail + tau_y * tau_y)
            dpr = low + 1.08 * w_edge * detail
            my_d = (params.dpr_mix_y * (0.32 + 0.68 * activity_map) * b_taper).astype(np.float32)
            ycc = ycc * (1.0 - my_d) + dpr * my_d

    # Stage 3: O(1) Edge-Preserving Guided Filter + Mid-Band (4..14px) Low-Amplitude Carrier Coring
    if params.filter_mix > 0.02 or params.guided_mix_c > 0.02:
        if is_rgb:
            gf_y = _guided_filter(ycc, 2, np.array([params.guided_eps_y, params.guided_eps_c, params.guided_eps_c], dtype=np.float32), caps)
            gf_c = _guided_filter(ycc, 5, np.array([params.guided_eps_y, params.guided_eps_c * 1.5, params.guided_eps_c * 1.5], dtype=np.float32), caps)
            my_g = (params.filter_mix * (0.38 + 0.62 * activity_map) * b_taper).astype(np.float32)
            mc_g = (params.guided_mix_c * (0.52 + 0.48 * activity_map) * b_taper).astype(np.float32)
            ycc[..., 0] = ycc[..., 0] * (1.0 - my_g) + gf_y[..., 0] * my_g
            ycc[..., 1] = ycc[..., 1] * (1.0 - mc_g) + gf_c[..., 1] * mc_g
            ycc[..., 2] = ycc[..., 2] * (1.0 - mc_g) + gf_c[..., 2] * mc_g

            # Mid-frequency DoG carrier coring (4..14px spatial band: suppresses low-amp mid-band carriers without touching DC or sharp edges!)
            if params.filter_mix >= 0.20:
                lp2_y = _box_filter_fast(ycc[..., 0], 2, caps)
                lp6_y = _box_filter_fast(ycc[..., 0], 6, caps)
                mid_y = lp2_y - lp6_y
                tm_y = 3.2 + 2.8 * min(1.3, params.strength_scale)
                keep_y = (mid_y * mid_y) / (mid_y * mid_y + tm_y * tm_y)
                ycc[..., 0] -= (mid_y * (1.0 - keep_y)) * (0.58 * params.filter_mix * activity_map * b_taper)

                tm_c = 4.2 + 3.6 * min(1.3, params.strength_scale)
                c_mid_wt = (0.68 * params.guided_mix_c * (0.25 + 0.75 * activity_map) * luma_guard * b_taper).astype(np.float32)
                for ch_i in (1, 2):
                    mid_c = _box_filter_fast(ycc[..., ch_i], 2, caps) - _box_filter_fast(ycc[..., ch_i], 7, caps)
                    keep_c = (mid_c * mid_c) / (mid_c * mid_c + tm_c * tm_c)
                    ycc[..., ch_i] -= (mid_c * (1.0 - keep_c)) * c_mid_wt

            # Shifted-grid 8x8 DCT mid-band soft-coring (off-grid origin prevents 8px seam while scrubbing DCT carriers!)
            if params.filter_mix >= 0.35 and min(h, w) >= 32:
                ox_dct = 2 + int(seed % 4)
                oy_dct = 2 + int((seed >> 3) % 4)
                tau_dct_y = 4.5 + 3.2 * min(1.35, params.strength_scale)
                mix_dct_y = (0.48 * params.filter_mix * activity_map * b_taper).astype(np.float32)
                ycc[..., 0] = _shifted_dct_midband_coring(ycc[..., 0], tau_dct_y, mix_dct_y, ox_dct, oy_dct)
                tau_dct_c = 5.5 + 3.5 * min(1.35, params.strength_scale)
                mix_dct_c = (0.55 * params.guided_mix_c * (0.20 + 0.80 * activity_map) * luma_guard * b_taper).astype(np.float32)
                ycc[..., 1] = _shifted_dct_midband_coring(ycc[..., 1], tau_dct_c, mix_dct_c, ox_dct, oy_dct)
                ycc[..., 2] = _shifted_dct_midband_coring(ycc[..., 2], tau_dct_c, mix_dct_c, ox_dct, oy_dct)
        else:
            gf_y = _guided_filter(ycc, 2, params.guided_eps_y, caps)
            my_g = (params.filter_mix * (0.38 + 0.62 * activity_map) * b_taper).astype(np.float32)
            ycc = ycc * (1.0 - my_g) + gf_y * my_g

    # Stage 4: Crisp Structural Edge Detail Lock anchored to WARPED luminance (keeps hair/lines sharp WITHOUT canceling Stage 1 warp!)
    if params.edge_lock > 0.05:
        yn_pl = ycc[..., 0] if is_rgb else ycc
        hp_ref = ycc_warped_y - gaussian_blur_2d(ycc_warped_y, 1.2, use_scipy=caps.has_scipy, use_opencv=caps.has_opencv)
        hp_now = yn_pl - gaussian_blur_2d(yn_pl, 1.2, use_scipy=caps.has_scipy, use_opencv=caps.has_opencv)
        real_edge = (hp_ref * hp_ref) / (hp_ref * hp_ref + 34.0)
        delta_lock = params.edge_lock * real_edge * (hp_ref - hp_now) * activity_map * b_taper
        if is_rgb:
            ycc[..., 0] += delta_lock
        else:
            ycc += delta_lock

    # Stage 5: Perceptually-masked multi-scale Y + Cb/Cr decorrelation + TPDF blue-noise dither
    spatial_y = (params.flat_floor + (1.0 - params.flat_floor) * activity_map) * b_taper

    if params.spectral_amp > 1e-4:
        ms_y = _multiscale_smooth_noise(h, w, rng, caps)
        if is_rgb:
            ycc[..., 0] += ms_y * params.spectral_amp * spatial_y
            nc_amp = params.spectral_amp * params.chroma_ratio
            if nc_amp > 1e-4:
                ms_cb = _multiscale_smooth_noise(h, w, rng, caps)
                ms_cr = _multiscale_smooth_noise(h, w, rng, caps)
                c_mask = (0.12 + 0.88 * activity_map) * luma_guard * b_taper
                ycc[..., 1] += ms_cb * (nc_amp * 1.25) * c_mask
                ycc[..., 2] += ms_cr * (nc_amp * 0.78) * c_mask
        else:
            ycc += ms_y * params.spectral_amp * spatial_y

    # TPDF high-pass blue-noise dither (prevents 8-bit banding on smooth gradients)
    if params.dither_amp > 1e-4:
        u = rng.uniform(-0.5, 0.5, size=(h, w)).astype(np.float32) + rng.uniform(-0.5, 0.5, size=(h, w)).astype(np.float32)
        hp_bn = u - gaussian_blur_2d(u, sigma=1.1, use_scipy=caps.has_scipy, use_opencv=caps.has_opencv)
        hp_bn = np.clip(hp_bn / (float(np.std(hp_bn)) + 1e-6), -2.0, 2.0)
        d_add = hp_bn * params.dither_amp * spatial_y
        if is_rgb:
            ycc[..., 0] += d_add
        else:
            ycc += d_add

    # Final perceptual YCbCr soft-cap (keeps flat ΔE, global ΔE, and border ΔE cleanly bounded!)
    cap_y = (params.cap_y_flat + params.cap_y_tex * activity_map) * (0.45 + 0.55 * b_taper)
    if is_rgb:
        cap_c = (params.cap_c_flat + params.cap_c_tex * activity_map) * (0.35 + 0.65 * luma_guard) * (0.45 + 0.55 * b_taper)
        ycc[..., 0] = ycc0[..., 0] + cap_y * np.tanh((ycc[..., 0] - ycc0[..., 0]) / np.maximum(cap_y, 1e-4))
        ycc[..., 1] = ycc0[..., 1] + cap_c * np.tanh((ycc[..., 1] - ycc0[..., 1]) / np.maximum(cap_c, 1e-4))
        ycc[..., 2] = ycc0[..., 2] + cap_c * np.tanh((ycc[..., 2] - ycc0[..., 2]) / np.maximum(cap_c, 1e-4))
        out = _ycbcr_to_rgb(ycc)
    else:
        out = ycc0 + cap_y * np.tanh((ycc - ycc0) / np.maximum(cap_y, 1e-4))

    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def apply_pixel_conditioning(
    image: Image.Image,
    activity_map: np.ndarray,
    params: ConditioningParams,
    preset_key: str,
    caps: EngineCapabilities,
) -> Image.Image:
    """Apply adaptive pixel signal conditioning while strictly preserving color mode and alpha (R3, R6, R7)."""
    mode = image.mode

    if mode == "RGB":
        arr = np.asarray(image, dtype=np.float32)
        out = _condition_float_array(arr, activity_map, params, preset_key, caps)
        return Image.fromarray(out, mode="RGB")

    if mode == "RGBA":
        arr = np.asarray(image, dtype=np.uint8)
        rgb_out = _condition_float_array(arr[..., :3].astype(np.float32), activity_map, params, preset_key, caps)
        rgba_out = np.concatenate([rgb_out, arr[..., 3:4]], axis=-1)
        return Image.fromarray(rgba_out, mode="RGBA")

    if mode == "L":
        arr = np.asarray(image, dtype=np.float32)
        out = _condition_float_array(arr, activity_map, params, preset_key, caps)
        return Image.fromarray(out, mode="L")

    if mode == "LA":
        arr = np.asarray(image, dtype=np.uint8)
        l_out = _condition_float_array(arr[..., 0].astype(np.float32), activity_map, params, preset_key, caps)
        la_out = np.stack([l_out, arr[..., 1]], axis=-1)
        return Image.fromarray(la_out, mode="LA")

    if mode == "CMYK":
        arr = np.asarray(image, dtype=np.float32)
        rgb_view = np.asarray(image.convert("RGB"), dtype=np.float32)
        rgb_cond = _condition_float_array(rgb_view, activity_map, params, preset_key, caps).astype(np.float32)
        delta_y = _extract_luma(rgb_cond) - _extract_luma(rgb_view)
        cmyk_out = arr.copy()
        cmyk_out[..., 0] -= delta_y * 0.55
        cmyk_out[..., 1] -= delta_y * 0.55
        cmyk_out[..., 2] -= delta_y * 0.55
        cmyk_out[..., 3] -= delta_y * 0.35
        return Image.fromarray(np.clip(np.rint(cmyk_out), 0, 255).astype(np.uint8), mode="CMYK")

    if mode == "P":
        has_trans = "transparency" in image.info
        conv = image.convert("RGBA" if has_trans else "RGB")
        cond = apply_pixel_conditioning(conv, activity_map, params, preset_key, caps)
        return cond.quantize(colors=256)

    rgb = image.convert("RGB")
    cond = apply_pixel_conditioning(rgb, activity_map, params, preset_key, caps)
    return cond.convert(mode)
