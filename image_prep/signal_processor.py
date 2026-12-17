"""Per-image content-adaptive pixel signal conditioning (R6, R7, C6, A4, A6)."""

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

    def to_dict(self) -> dict:
        return {
            "strength_scale": round(self.strength_scale, 4),
            "warp_px": round(self.warp_px, 4),
            "spectral_amp": round(self.spectral_amp, 4),
            "dither_amp": round(self.dither_amp, 4),
            "filter_mix": round(self.filter_mix, 4),
            "flat_floor": round(self.flat_floor, 4),
            "chroma_ratio": round(self.chroma_ratio, 4),
        }


def _extract_luma(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr.astype(np.float32)
    return (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.float32)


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

    # Smooth continuous activity map: 0 in flat/smooth regions, approaching 1 in textured areas
    # Heavy Gaussian smoothing guarantees zero visible seams between flat and textured regions (Q4)
    norm_tex = np.clip((texture_energy - 1.10) / 5.5, 0.0, 1.0)
    raw_activity = np.tanh(1.6 * norm_tex).astype(np.float32)
    activity_map = gaussian_blur_2d(raw_activity, sigma=4.0, use_scipy=caps.has_scipy, use_opencv=caps.has_opencv)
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
    )
    return profile, activity_map


def build_adaptive_params(
    profile: ImageContentProfile,
    preset: ProcessingPreset,
    strength_scale: float = 1.0,
    flat_guard_boost: float = 1.0,
    detail_guard_boost: float = 1.0,
) -> ConditioningParams:
    """Compute per-image adaptive parameters derived from image content + preset (R7, R8)."""
    # Content-driven multipliers: smooth images get tight flat protection & gentle smooth warp;
    # richly textured images safely absorb stronger mid/high-frequency conditioning.
    tex_factor = float(np.clip(0.65 + 0.10 * profile.texture_p90, 0.60, 1.45))
    res_factor = float(np.clip(0.85 + 0.12 * np.log1p(profile.megapixels), 0.85, 1.25))

    if profile.content_class == "smooth_gradient":
        warp_mult = 0.80
        spec_mult = 0.54
        dither_mult = 0.60
        filter_mult = 0.0  # never blur smooth gradients
        base_flat_floor = 0.40
        chroma_ratio = 0.10
    elif profile.content_class == "detailed_texture":
        warp_mult = 1.10
        spec_mult = 1.18 * tex_factor
        dither_mult = 1.10 * tex_factor
        filter_mult = 0.65  # protect fine texture detail retention
        base_flat_floor = 0.14
        chroma_ratio = 0.24
    else:
        warp_mult = 0.95
        spec_mult = 0.95 * tex_factor
        dither_mult = 0.92 * tex_factor
        filter_mult = 0.90
        base_flat_floor = 0.16
        chroma_ratio = 0.20

    # When flat_guard_boost > 1, tighten flat-region perturbations specifically
    flat_floor = float(np.clip(base_flat_floor / max(flat_guard_boost, 1.0), 0.04, 0.50))
    # When detail_guard_boost > 1, suppress smoothing filter to preserve crisp texture detail
    filter_mix = float(
        np.clip(
            preset.base_filter_mix * filter_mult * strength_scale / max(detail_guard_boost, 1.0),
            0.0,
            0.25,
        )
    )

    warp_px = float(np.clip(preset.base_warp_px * warp_mult * res_factor * strength_scale, 0.04, 1.25))
    spectral_amp = float(
        np.clip(preset.base_spectral_amp * spec_mult * strength_scale / np.sqrt(max(flat_guard_boost, 1.0)), 0.10, 5.5)
    )
    dither_amp = float(
        np.clip(preset.base_dither_amp * dither_mult * strength_scale / max(flat_guard_boost, 1.0), 0.08, 3.2)
    )

    return ConditioningParams(
        strength_scale=strength_scale,
        warp_px=warp_px,
        spectral_amp=spectral_amp,
        dither_amp=dither_amp,
        filter_mix=filter_mix,
        flat_floor=flat_floor,
        chroma_ratio=chroma_ratio,
    )


def _derive_deterministic_seed(arr: np.ndarray, preset_key: str, tag: str) -> int:
    """Deterministic seed from image pixels + preset + stage (guarantees A6 reproducibility)."""
    h = hashlib.sha256()
    # Sample evenly so hashing 4K images is instant yet sensitive to exact pixels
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
    """Construct zero-boundary, edge-guarded continuous sub-pixel displacement field (Q4: zero dark borders/seams/edge shift)."""
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)

    # Smooth boundary taper goes strictly to 0 at all 4 image edges
    win_y = np.sin(np.pi * ys)
    win_x = np.sin(np.pi * xs)
    border_window = np.sqrt(np.maximum(np.outer(win_y, win_x), 0.0)).astype(np.float32)

    # Smooth edge guard: attenuate warp across steep high-contrast edges to prevent edge shifts & ΔE spikes (Q2, Q4)
    gx = np.zeros_like(luma, dtype=np.float32)
    gy = np.zeros_like(luma, dtype=np.float32)
    gx[:, 1:-1] = 0.5 * (luma[:, 2:] - luma[:, :-2])
    gy[1:-1, :] = 0.5 * (luma[2:, :] - luma[:-2, :])
    grad = np.sqrt(gx * gx + gy * gy)
    edge_guard = (1.0 / (1.0 + (grad / 10.0) ** 2)).astype(np.float32)
    edge_guard = gaussian_blur_2d(edge_guard, sigma=2.0, use_scipy=caps.has_scipy, use_opencv=caps.has_opencv)

    dx = np.zeros((h, w), dtype=np.float32)
    dy = np.zeros((h, w), dtype=np.float32)

    # Low-frequency smooth harmonic sum -> completely continuous, zero seams, zero banding
    n_modes = 5
    for _ in range(n_modes):
        fx = float(rng.uniform(1.2, 4.2))
        fy = float(rng.uniform(1.2, 4.2))
        ph_x = float(rng.uniform(0.0, 2.0 * np.pi))
        ph_y = float(rng.uniform(0.0, 2.0 * np.pi))
        weight = float(rng.uniform(0.5, 1.0)) / n_modes
        # Separable trig identities: sin(a+b), cos(a-b) as outer products (same field, O(W+H) trig calls)
        ax = (2.0 * np.pi * fx * xs + ph_x).astype(np.float32)
        by = (2.0 * np.pi * fy * ys).astype(np.float32)
        dx += weight * (np.outer(np.cos(by), np.sin(ax)) + np.outer(np.sin(by), np.cos(ax)))
        cx = (2.0 * np.pi * fy * xs + ph_y).astype(np.float32)
        dy_b = (2.0 * np.pi * fx * ys).astype(np.float32)
        dy += weight * (np.outer(np.cos(dy_b), np.cos(cx)) + np.outer(np.sin(dy_b), np.sin(cx)))

    # Normalize field RMS to 1.0 before applying amp_px
    mag = float(np.sqrt(np.mean(dx * dx + dy * dy)) + 1e-6)
    dx = (dx / mag) * amp_px
    dy = (dy / mag) * amp_px

    mod = (0.35 + 0.65 * activity_map) * border_window * edge_guard
    return (dx * mod).astype(np.float32), (dy * mod).astype(np.float32)


def _remap_numpy_bilinear(arr: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Pure NumPy float32 reflect-bounded bilinear resampling (Core tier, C6/A4)."""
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


def _apply_micro_warp(
    arr: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    caps: EngineCapabilities,
) -> np.ndarray:
    h, w = arr.shape[:2]
    base_y, base_x = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    map_x = base_x + dx
    map_y = base_y + dy

    if caps.has_opencv:
        import cv2

        return cv2.remap(
            arr.astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
    return _remap_numpy_bilinear(arr, map_x, map_y)


def _apply_spectral_conditioning(
    luma: np.ndarray,
    amp: float,
    activity_map: np.ndarray,
    flat_floor: float,
    rng: np.random.Generator,
    caps: EngineCapabilities,
) -> np.ndarray:
    """Full-frame radial mid/high-frequency spectral perturbation (zero block seams, zero DC/low-freq drift)."""
    h, w = luma.shape
    if amp <= 1e-4 or h < 8 or w < 8:
        return np.zeros_like(luma, dtype=np.float32)

    if caps.has_scipy:
        from scipy.fft import dctn, idctn

        coeff = dctn(luma.astype(np.float32), type=2, norm="ortho")
        fy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        fx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        radius = np.sqrt(fx * fx + fy * fy)

        # Bandpass envelope: strictly 0 on DC and low frequencies (r < 0.14), smooth peak on mid/high band
        band = np.clip((radius - 0.14) / 0.18, 0.0, 1.0) * np.clip((1.15 - radius) / 0.25, 0.0, 1.0)
        band = (band * band).astype(np.float32)

        # Deterministic zero-mean multiplicative + additive spectral perturbation
        phase_noise = rng.standard_normal((h, w), dtype=np.float32)
        delta_coeff = band * (0.045 * coeff * phase_noise + phase_noise)
        delta_spatial = idctn(delta_coeff, type=2, norm="ortho").astype(np.float32)
    else:
        # Core tier: pure NumPy 2D real FFT (full-frame continuous, zero seams)
        spec = np.fft.rfft2(luma.astype(np.float32))
        fy = np.abs(np.fft.fftfreq(h, d=1.0)).astype(np.float32)[:, None] * 2.0
        fx = np.fft.rfftfreq(w, d=1.0).astype(np.float32)[None, :] * 2.0
        radius = np.sqrt(fx * fx + fy * fy)

        band = np.clip((radius - 0.14) / 0.18, 0.0, 1.0) * np.clip((1.15 - radius) / 0.25, 0.0, 1.0)
        band = (band * band).astype(np.float32)

        sh, sw = spec.shape
        n_real = rng.standard_normal((sh, sw), dtype=np.float32)
        n_imag = rng.standard_normal((sh, sw), dtype=np.float32)
        c_noise = n_real + 1j * n_imag
        delta_spec = band * (0.035 * np.abs(spec) * np.exp(1j * rng.uniform(-np.pi, np.pi, (sh, sw))) + c_noise)
        delta_spec[0, 0] = 0.0
        delta_spatial = np.fft.irfft2(delta_spec, s=(h, w)).astype(np.float32)

    # Normalize spatial perturbation to zero-mean unit-std before spatial masking
    delta_spatial -= float(np.mean(delta_spatial))
    std = float(np.std(delta_spatial))
    if std > 1e-6:
        delta_spatial /= std

    # Clip extreme spikes so max ΔE2000 stays strictly bounded (Q2, Q3)
    delta_spatial = np.clip(delta_spatial, -2.4, 2.4)
    spatial_weight = flat_floor + (1.0 - flat_floor) * activity_map
    return (delta_spatial * amp * spatial_weight).astype(np.float32)


def _apply_edge_preserving_pass(
    arr: np.ndarray,
    filter_mix: float,
    activity_map: np.ndarray,
    caps: EngineCapabilities,
) -> np.ndarray:
    if filter_mix <= 1e-4:
        return arr

    if caps.has_opencv and arr.ndim == 3 and arr.shape[2] == 3:
        import cv2

        smoothed = cv2.bilateralFilter(
            np.clip(arr, 0.0, 255.0).astype(np.float32),
            d=5,
            sigmaColor=14.0,
            sigmaSpace=1.5,
        )
    else:
        # Core tier: gentle edge-weighted Gaussian smoothing preserving strong edges & textures
        if arr.ndim == 2:
            blurred = gaussian_blur_2d(arr, sigma=0.75, use_scipy=False)
            diff = np.abs(arr - blurred)
            w_edge = np.exp(-((diff / 8.0) ** 2)).astype(np.float32)
            smoothed = arr * (1.0 - w_edge) + blurred * w_edge
        else:
            blurred = np.stack(
                [gaussian_blur_2d(arr[..., c], sigma=0.75, use_scipy=False) for c in range(arr.shape[2])],
                axis=-1,
            )
            diff = np.sqrt(np.mean((arr - blurred) ** 2, axis=-1, keepdims=True))
            w_edge = np.exp(-((diff / 8.0) ** 2)).astype(np.float32)
            smoothed = arr * (1.0 - w_edge) + blurred * w_edge

    # Apply strongest blend on mid-activity zones, minimal on flat/extreme fine texture
    mid_mask = activity_map * (1.0 - 0.35 * activity_map)
    if arr.ndim == 3:
        mid_mask = mid_mask[..., None]
    mix = filter_mix * mid_mask
    return (arr * (1.0 - mix) + smoothed * mix).astype(np.float32)


def _haar_dwt2(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a = x[0::2, 0::2]
    b = x[0::2, 1::2]
    c = x[1::2, 0::2]
    d = x[1::2, 1::2]
    ll = 0.5 * (a + b + c + d)
    lh = 0.5 * (a - b + c - d)
    hl = 0.5 * (a + b - c - d)
    hh = 0.5 * (a - b - c + d)
    return ll, lh, hl, hh


def _haar_idwt2(
    ll: np.ndarray, lh: np.ndarray, hl: np.ndarray, hh: np.ndarray
) -> np.ndarray:
    h2, w2 = ll.shape
    out = np.empty((h2 * 2, w2 * 2), dtype=np.float32)
    out[0::2, 0::2] = 0.5 * (ll + lh + hl + hh)
    out[0::2, 1::2] = 0.5 * (ll - lh + hl - hh)
    out[1::2, 0::2] = 0.5 * (ll + lh - hl - hh)
    out[1::2, 1::2] = 0.5 * (ll - lh - hl + hh)
    return out


def _apply_wavelet_detail_conditioning(
    luma: np.ndarray,
    amp: float,
    activity_map: np.ndarray,
    flat_floor: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Multi-scale 2-level Haar wavelet detail subband conditioning (LH/HL/HH only, LL untouched)."""
    h, w = luma.shape
    if amp <= 1e-4 or h < 16 or w < 16:
        return np.zeros_like(luma, dtype=np.float32)

    pad_h = (4 - (h % 4)) % 4
    pad_w = (4 - (w % 4)) % 4
    padded = np.pad(luma.astype(np.float32), ((0, pad_h), (0, pad_w)), mode="reflect")

    ll1, lh1, hl1, hh1 = _haar_dwt2(padded)
    ll2, lh2, hl2, hh2 = _haar_dwt2(ll1)

    def perturb_band(band: np.ndarray, scale: float) -> np.ndarray:
        n = rng.standard_normal(band.shape, dtype=np.float32)
        return band + scale * (0.04 * band * n + 0.35 * n)

    lh2_p = perturb_band(lh2, 0.75)
    hl2_p = perturb_band(hl2, 0.75)
    hh2_p = perturb_band(hh2, 0.85)
    ll1_p = _haar_idwt2(ll2, lh2_p, hl2_p, hh2_p)

    lh1_p = perturb_band(lh1, 0.65)
    hl1_p = perturb_band(hl1, 0.65)
    hh1_p = perturb_band(hh1, 0.80)
    rec = _haar_idwt2(ll1_p, lh1_p, hl1_p, hh1_p)[:h, :w]

    delta = rec - luma
    delta -= float(np.mean(delta))
    std = float(np.std(delta))
    if std > 1e-6:
        delta /= std
    delta = np.clip(delta, -2.2, 2.2)
    spatial_weight = flat_floor + (1.0 - flat_floor) * activity_map
    return (delta * (amp * 0.45) * spatial_weight).astype(np.float32)


def _apply_masked_blue_noise_dither(
    shape_hw: Tuple[int, int],
    amp: float,
    activity_map: np.ndarray,
    flat_floor: float,
    rng: np.random.Generator,
    caps: EngineCapabilities,
) -> np.ndarray:
    """High-pass TPDF blue-noise micro-dither: prevents 8-bit gradient banding without visible grain (Q3, Q4)."""
    if amp <= 1e-4:
        return np.zeros(shape_hw, dtype=np.float32)

    h, w = shape_hw
    # TPDF noise (sum of two uniforms) -> prevents quantization banding
    u = rng.uniform(-0.5, 0.5, size=(h, w)).astype(np.float32) + rng.uniform(-0.5, 0.5, size=(h, w)).astype(np.float32)
    hp = u - gaussian_blur_2d(u, sigma=1.1, use_scipy=caps.has_scipy)
    std = float(np.std(hp))
    if std > 1e-6:
        hp /= std
    hp = np.clip(hp, -2.2, 2.2)

    # Smooth boundary taper + strict flat-region floor
    spatial_weight = flat_floor + (1.0 - flat_floor) * activity_map
    return (hp * amp * spatial_weight).astype(np.float32)


def _condition_float_array(
    arr: np.ndarray,
    activity_map: np.ndarray,
    params: ConditioningParams,
    preset_key: str,
    caps: EngineCapabilities,
) -> np.ndarray:
    h, w = arr.shape[:2]
    seed = _derive_deterministic_seed(
        np.clip(arr, 0, 255).astype(np.uint8),
        preset_key,
        f"{params.strength_scale:.4f}|{params.flat_floor:.4f}|{params.filter_mix:.4f}",
    )
    rng = np.random.default_rng(seed)

    # 1. Zero-boundary, edge-guarded sub-pixel phase field (micro-warp)
    orig_luma = _extract_luma(arr)
    dx, dy = _build_smooth_warp_field(h, w, params.warp_px, activity_map, orig_luma, rng, caps)
    warped = _apply_micro_warp(arr, dx, dy, caps)
    # Soft-cap per-pixel warp displacement residual so steep transitions never cause visible ΔE spikes
    warp_cap = (1.6 + 4.4 * activity_map) * max(0.6, min(1.8, params.strength_scale))
    if arr.ndim == 3:
        warp_cap = warp_cap[..., None]
    warp_delta = warped - arr
    work = arr + warp_cap * np.tanh(warp_delta / np.maximum(warp_cap, 1e-4))

    # 2. Gentle edge-preserving conditioning
    work = _apply_edge_preserving_pass(work, params.filter_mix, activity_map, caps)

    # 3. Full-frame radial mid/high-frequency spectral perturbation + 2-level Haar wavelet detail conditioning
    luma = _extract_luma(work)
    spec_delta = _apply_spectral_conditioning(
        luma, params.spectral_amp * 0.82, activity_map, params.flat_floor, rng, caps
    )
    wavelet_delta = _apply_wavelet_detail_conditioning(
        luma, params.spectral_amp, activity_map, params.flat_floor, rng
    )

    # 4. Perceptually masked blue-noise TPDF dither
    dither_delta = _apply_masked_blue_noise_dither(
        (h, w), params.dither_amp, activity_map, params.flat_floor, rng, caps
    )

    total_luma_delta = spec_delta + wavelet_delta + dither_delta

    if work.ndim == 2:
        out = work + total_luma_delta
    else:
        channels = work.shape[2]
        out = work + total_luma_delta[..., None]
        # Tiny deterministic chroma decorrelation on well-lit textured regions only (avoids dark-pixel ΔE2000 spikes)
        if channels >= 3 and params.chroma_ratio > 0:
            luma_guard = np.clip((orig_luma - 28.0) / 48.0, 0.0, 1.0)
            chroma_mask = activity_map * luma_guard * (params.spectral_amp * params.chroma_ratio * 0.32)
            for c_idx in range(3):
                c_noise = rng.standard_normal((h, w), dtype=np.float32)
                c_hp = c_noise - gaussian_blur_2d(c_noise, sigma=1.2, use_scipy=caps.has_scipy)
                c_std = float(np.std(c_hp)) + 1e-6
                c_hp = np.clip(c_hp / c_std, -2.0, 2.0)
                out[..., c_idx] += c_hp * chroma_mask

    # Final soft-cap on total per-pixel delta so no single dark or edge pixel spikes CIEDE2000
    total_cap = (1.5 + 4.5 * activity_map) * max(0.55, min(1.8, params.strength_scale))
    if arr.ndim == 3:
        total_cap = total_cap[..., None]
    total_delta = out - arr
    out = arr + total_cap * np.tanh(total_delta / np.maximum(total_cap, 1e-4))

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
        # Preserve alpha channel bit-for-bit (R3)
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
        # Condition RGB preview equivalent and transfer luminance delta cleanly to CMYK K/CMY channels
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

    # Fallback for rare modes (e.g., I;16, RGBX): convert to RGB, condition, convert back
    rgb = image.convert("RGB")
    cond = apply_pixel_conditioning(rgb, activity_map, params, preset_key, caps)
    return cond.convert(mode)
