"""Objective image quality metrics and automated QA gate (Q1-Q5, works in both Core and Enhanced tiers)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from .capabilities import EngineCapabilities
from .presets import QualityThresholds


@dataclass
class QualityMetrics:
    ssim: float
    psnr: float
    signal_rms_diff: float
    delta_e_mean: float
    delta_e_p99: float
    delta_e_max: float
    flat_pixel_ratio: float
    flat_delta_e_mean: float
    flat_delta_e_p99: float
    flat_delta_e_max: float
    flat_noise_delta: float
    flat_banding_index: float
    border_luma_shift: float
    border_delta_e_p99: float
    seam_ratio: float
    texture_detail_retention: float
    has_texture_region: bool

    def to_dict(self) -> dict:
        return {
            "ssim": round(self.ssim, 5),
            "psnr_db": round(self.psnr, 2),
            "signal_rms_diff": round(self.signal_rms_diff, 4),
            "delta_e_mean": round(self.delta_e_mean, 4),
            "delta_e_p99": round(self.delta_e_p99, 4),
            "delta_e_max": round(self.delta_e_max, 4),
            "flat_pixel_ratio": round(self.flat_pixel_ratio, 4),
            "flat_delta_e_mean": round(self.flat_delta_e_mean, 4),
            "flat_delta_e_p99": round(self.flat_delta_e_p99, 4),
            "flat_delta_e_max": round(self.flat_delta_e_max, 4),
            "flat_noise_delta": round(self.flat_noise_delta, 4),
            "flat_banding_index": round(self.flat_banding_index, 4),
            "border_luma_shift": round(self.border_luma_shift, 4),
            "border_delta_e_p99": round(self.border_delta_e_p99, 4),
            "seam_ratio": round(self.seam_ratio, 4),
            "texture_detail_retention": round(self.texture_detail_retention, 4),
            "has_texture_region": bool(self.has_texture_region),
        }


@dataclass
class QualityGateResult:
    passed: bool
    metrics: QualityMetrics
    failed_checks: List[Dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "metrics": self.metrics.to_dict(),
            "failed_checks": list(self.failed_checks),
        }


def _gaussian_kernel_1d(sigma: float, truncate: float = 3.0) -> np.ndarray:
    radius = max(1, int(round(truncate * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return k


@dataclass
class ReferenceCache:
    orig_rgb: np.ndarray
    orig_luma: np.ndarray
    L1: np.ndarray
    a1: np.ndarray
    b1: np.ndarray
    texture_energy: np.ndarray
    flat_mask: np.ndarray
    texture_mask: np.ndarray
    has_texture_region: bool
    hp_orig: np.ndarray
    grad_orig: np.ndarray
    border_mask: np.ndarray
    mu_y: np.ndarray
    sig_y2: np.ndarray
    mu_rgb: Tuple[np.ndarray, np.ndarray, np.ndarray]
    sig_rgb2: Tuple[np.ndarray, np.ndarray, np.ndarray]


def gaussian_blur_2d(
    arr: np.ndarray, sigma: float, use_scipy: bool = False, use_opencv: bool = False
) -> np.ndarray:
    """Fast separable 2D Gaussian blur supporting OpenCV/SciPy (Enhanced) and pure NumPy (Core)."""
    if sigma <= 0:
        return arr.astype(np.float32, copy=True)

    if use_opencv:
        try:
            import cv2

            ksize = max(3, int(round(sigma * 3.0)) * 2 + 1)
            return cv2.GaussianBlur(
                arr.astype(np.float32, copy=False),
                (ksize, ksize),
                sigmaX=sigma,
                sigmaY=sigma,
                borderType=cv2.BORDER_REFLECT_101,
            )
        except Exception:
            pass

    if use_scipy:
        try:
            from scipy.ndimage import gaussian_filter

            return gaussian_filter(arr.astype(np.float32, copy=False), sigma=sigma, mode="reflect")
        except Exception:
            pass

    a = arr.astype(np.float32, copy=False)
    k = _gaussian_kernel_1d(sigma)
    r = len(k) // 2

    # Horizontal pass
    pad_x = np.pad(a, ((0, 0), (r, r)), mode="reflect")
    tmp = np.zeros_like(a, dtype=np.float32)
    w = a.shape[1]
    for i, weight in enumerate(k):
        tmp += weight * pad_x[:, i : i + w]

    # Vertical pass
    pad_y = np.pad(tmp, ((r, r), (0, 0)), mode="reflect")
    out = np.zeros_like(a, dtype=np.float32)
    h = a.shape[0]
    for i, weight in enumerate(k):
        out += weight * pad_y[i : i + h, :]
    return out


def _image_to_rgb_float(img: Image.Image) -> np.ndarray:
    rgb = img.convert("RGB") if img.mode != "RGB" else img
    return np.asarray(rgb, dtype=np.float32)


def _rgb_to_luma(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


_SRGB_TO_LIN_LUT = np.where(
    np.linspace(0.0, 1.0, 256, dtype=np.float32) <= 0.04045,
    np.linspace(0.0, 1.0, 256, dtype=np.float32) / 12.92,
    np.power((np.linspace(0.0, 1.0, 256, dtype=np.float32) + 0.055) / 1.055, 2.4),
).astype(np.float32)


def _rgb_to_lab(rgb: np.ndarray, use_opencv: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized sRGB [0..255] -> CIE L*a*b* (D65) using fast OpenCV float32 SIMD or precomputed LUT."""
    if use_opencv:
        try:
            import cv2

            lab = cv2.cvtColor(np.clip(rgb * (1.0 / 255.0), 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)
            return lab[..., 0].copy(), lab[..., 1].copy(), lab[..., 2].copy()
        except Exception:
            pass

    idx = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    linear = _SRGB_TO_LIN_LUT[idx]

    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 0.008856
    kappa = 903.3

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    L = (116.0 * fy - 16.0).astype(np.float32)
    a = (500.0 * (fx - fy)).astype(np.float32)
    b_ch = (200.0 * (fy - fz)).astype(np.float32)
    return L, a, b_ch


def ciede2000_from_lab(
    L1: np.ndarray,
    a1: np.ndarray,
    b1: np.ndarray,
    L2: np.ndarray,
    a2: np.ndarray,
    b2: np.ndarray,
) -> np.ndarray:
    """Fast vectorized CIEDE2000 (Sharma et al. 2005) from precomputed CIE L*a*b* planes."""
    C1 = np.sqrt(a1 * a1 + b1 * b1)
    C2 = np.sqrt(a2 * a2 + b2 * b2)
    C_bar = 0.5 * (C1 + C2)

    c2 = C_bar * C_bar
    C_bar7 = c2 * c2 * c2 * C_bar
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 6103515625.0)))  # 25^7 = 6103515625

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2

    C1p = np.sqrt(a1p * a1p + b1 * b1)
    C2p = np.sqrt(a2p * a2p + b2 * b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    h1p = np.where((C1p == 0.0), 0.0, h1p)
    h2p = np.where((C2p == 0.0), 0.0, h2p)

    dLp = L2 - L1
    dCp = C2p - C1p

    dh_raw = h2p - h1p
    dhp = np.where(
        (C1p * C2p) == 0.0,
        0.0,
        np.where(
            np.abs(dh_raw) <= 180.0,
            dh_raw,
            np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0),
        ),
    )
    dHp = 2.0 * np.sqrt(np.maximum(C1p * C2p, 0.0)) * np.sin(np.radians(0.5 * dhp))

    Lbp = 0.5 * (L1 + L2)
    Cbp = 0.5 * (C1p + C2p)

    h_sum = h1p + h2p
    h_diff = np.abs(h1p - h2p)
    Hbp = np.where(
        (C1p * C2p) == 0.0,
        h_sum,
        np.where(
            h_diff <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(Hbp - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * Hbp))
        + 0.32 * np.cos(np.radians(3.0 * Hbp + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * Hbp - 63.0))
    )

    d_theta = 30.0 * np.exp(-(((Hbp - 275.0) / 25.0) ** 2))
    cbp2 = Cbp * Cbp
    Cbp7 = cbp2 * cbp2 * cbp2 * Cbp
    RC = 2.0 * np.sqrt(Cbp7 / (Cbp7 + 6103515625.0))

    Lbp50_sq = (Lbp - 50.0) ** 2
    SL = 1.0 + (0.015 * Lbp50_sq) / np.sqrt(20.0 + Lbp50_sq)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -np.sin(np.radians(2.0 * d_theta)) * RC

    term_L = dLp / SL
    term_C = dCp / SC
    term_H = dHp / SH

    de_sq = term_L * term_L + term_C * term_C + term_H * term_H + RT * term_C * term_H
    return np.sqrt(np.maximum(de_sq, 0.0)).astype(np.float32)


def ciede2000_map(rgb1: np.ndarray, rgb2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 (Sharma et al. 2005) color difference map in float32."""
    L1, a1, b1 = _rgb_to_lab(rgb1)
    L2, a2, b2 = _rgb_to_lab(rgb2)
    return ciede2000_from_lab(L1, a1, b1, L2, a2, b2)


def _ssim_with_cached_x(
    x: np.ndarray,
    mu_x: np.ndarray,
    sig_x2: np.ndarray,
    y: np.ndarray,
    use_scipy: bool = False,
    use_opencv: bool = False,
) -> float:
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_y = gaussian_blur_2d(y, 1.5, use_scipy=use_scipy, use_opencv=use_opencv)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_y2 = np.maximum(gaussian_blur_2d(y * y, 1.5, use_scipy=use_scipy, use_opencv=use_opencv) - mu_y2, 0.0)
    sig_xy = gaussian_blur_2d(x * y, 1.5, use_scipy=use_scipy, use_opencv=use_opencv) - mu_xy
    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    ssim_map = num / np.maximum(den, 1e-8)
    h, w = ssim_map.shape
    if h > 12 and w > 12:
        ssim_map = ssim_map[4:-4, 4:-4]
    return float(np.clip(np.mean(ssim_map), 0.0, 1.0))


def prepare_reference(orig_img: Image.Image, caps: EngineCapabilities) -> ReferenceCache:
    """Precompute original image Lab/SSIM/flat-mask/gradient maps once across adaptive attempts."""
    use_scipy = caps.has_scipy
    use_opencv = caps.has_opencv
    orig_rgb = _image_to_rgb_float(orig_img)
    orig_luma = _rgb_to_luma(orig_rgb)
    L1, a1, b1 = _rgb_to_lab(orig_rgb, use_opencv=use_opencv)
    texture_energy, flat_mask, texture_mask = compute_texture_and_flat_masks(
        orig_luma, use_scipy=use_scipy, use_opencv=use_opencv
    )
    h, w = orig_luma.shape
    has_texture_region = bool(np.count_nonzero(texture_mask) >= max(64, int(0.01 * h * w)))
    hp_orig = orig_luma - gaussian_blur_2d(orig_luma, 1.2, use_scipy=use_scipy, use_opencv=use_opencv)
    grad_orig = _gradient_magnitude(orig_luma)

    border_w = min(4, max(1, min(h, w) // 8))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:border_w, :] = True
    border_mask[-border_w:, :] = True
    border_mask[:, :border_w] = True
    border_mask[:, -border_w:] = True

    def _stats(plane: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu = gaussian_blur_2d(plane, 1.5, use_scipy=use_scipy, use_opencv=use_opencv)
        sig2 = np.maximum(gaussian_blur_2d(plane * plane, 1.5, use_scipy=use_scipy, use_opencv=use_opencv) - mu * mu, 0.0)
        return mu, sig2

    mu_y, sig_y2 = _stats(orig_luma)
    mu_r, sig_r2 = _stats(orig_rgb[..., 0])
    mu_g, sig_g2 = _stats(orig_rgb[..., 1])
    mu_b, sig_b2 = _stats(orig_rgb[..., 2])

    return ReferenceCache(
        orig_rgb=orig_rgb,
        orig_luma=orig_luma,
        L1=L1,
        a1=a1,
        b1=b1,
        texture_energy=texture_energy,
        flat_mask=flat_mask,
        texture_mask=texture_mask,
        has_texture_region=has_texture_region,
        hp_orig=hp_orig,
        grad_orig=grad_orig,
        border_mask=border_mask,
        mu_y=mu_y,
        sig_y2=sig_y2,
        mu_rgb=(mu_r, mu_g, mu_b),
        sig_rgb2=(sig_r2, sig_g2, sig_b2),
    )


def compute_ssim_channel(x: np.ndarray, y: np.ndarray, use_scipy: bool = False) -> float:
    """Wang et al. (2004) SSIM on a single 2D [0..255] plane."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_x = gaussian_blur_2d(x, 1.5, use_scipy=use_scipy)
    mu_y = gaussian_blur_2d(y, 1.5, use_scipy=use_scipy)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = np.maximum(gaussian_blur_2d(x * x, 1.5, use_scipy=use_scipy) - mu_x2, 0.0)
    sig_y2 = np.maximum(gaussian_blur_2d(y * y, 1.5, use_scipy=use_scipy) - mu_y2, 0.0)
    sig_xy = gaussian_blur_2d(x * y, 1.5, use_scipy=use_scipy) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    ssim_map = num / np.maximum(den, 1e-8)

    h, w = ssim_map.shape
    if h > 12 and w > 12:
        ssim_map = ssim_map[4:-4, 4:-4]
    return float(np.clip(np.mean(ssim_map), 0.0, 1.0))


def _gradient_magnitude(y: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(y, dtype=np.float32)
    gy = np.zeros_like(y, dtype=np.float32)
    gx[:, 1:-1] = 0.5 * (y[:, 2:] - y[:, :-2])
    gy[1:-1, :] = 0.5 * (y[2:, :] - y[:-2, :])
    return np.sqrt(gx * gx + gy * gy)


def compute_texture_and_flat_masks(
    luma: np.ndarray, use_scipy: bool = False, use_opencv: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify flat/smooth regions (including smooth gradients) and high-texture regions (Q3, Q4)."""
    low_pass = gaussian_blur_2d(luma, 2.0, use_scipy=use_scipy, use_opencv=use_opencv)
    hp_abs = np.abs(luma - low_pass)
    texture_energy = gaussian_blur_2d(hp_abs, 3.0, use_scipy=use_scipy, use_opencv=use_opencv)
    grad = _gradient_magnitude(luma)

    h, w = luma.shape
    interior = np.ones((h, w), dtype=bool)
    if h > 10 and w > 10:
        interior[:3, :] = False
        interior[-3:, :] = False
        interior[:, :3] = False
        interior[:, -3:] = False

    # Smooth linear gradients have texture_energy ~ 0 and low grad -> cleanly captured as flat!
    flat_mask = interior & (texture_energy < 1.35) & (grad < 5.0)
    if np.count_nonzero(flat_mask) < max(32, int(0.005 * h * w)):
        thresh = float(np.percentile(texture_energy[interior], 10))
        flat_mask = interior & (texture_energy <= max(thresh, 1e-4))

    texture_mask = interior & (texture_energy >= 3.0)
    return texture_energy, flat_mask, texture_mask


def compute_quality_metrics(
    orig_img: Image.Image,
    proc_img: Image.Image,
    caps: EngineCapabilities,
    ref_cache: ReferenceCache | None = None,
) -> QualityMetrics:
    use_scipy = caps.has_scipy
    use_opencv = caps.has_opencv
    ref = ref_cache if ref_cache is not None else prepare_reference(orig_img, caps)
    orig_rgb = ref.orig_rgb
    proc_rgb = _image_to_rgb_float(proc_img)

    if orig_rgb.shape != proc_rgb.shape:
        raise ValueError(f"Dimension mismatch: original {orig_rgb.shape} vs processed {proc_rgb.shape}")

    diff = proc_rgb - orig_rgb
    mse = float(np.mean(diff * diff))
    signal_rms_diff = float(np.sqrt(mse))
    psnr = 99.0 if mse < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / mse))

    # Q1: Structural similarity (mean of RGB channels + luminance)
    orig_luma = ref.orig_luma
    proc_luma = _rgb_to_luma(proc_rgb)
    ssim_y = _ssim_with_cached_x(orig_luma, ref.mu_y, ref.sig_y2, proc_luma, use_scipy=use_scipy, use_opencv=use_opencv)
    ssim_rgb = float(
        np.mean(
            [
                _ssim_with_cached_x(
                    orig_rgb[..., c], ref.mu_rgb[c], ref.sig_rgb2[c], proc_rgb[..., c], use_scipy=use_scipy, use_opencv=use_opencv
                )
                for c in range(3)
            ]
        )
    )
    ssim = min(ssim_y, ssim_rgb)

    # Q2: Global CIEDE2000
    L2, a2, b2 = _rgb_to_lab(proc_rgb, use_opencv=use_opencv)
    de_map = ciede2000_from_lab(ref.L1, ref.a1, ref.b1, L2, a2, b2)
    delta_e_mean = float(np.mean(de_map))
    delta_e_p99 = float(np.percentile(de_map, 99.0))
    delta_e_max = float(np.max(de_map))

    # Q3: Flat-region analysis (sky, walls, smooth gradients)
    flat_mask = ref.flat_mask
    texture_mask = ref.texture_mask
    flat_pixel_ratio = float(np.mean(flat_mask))
    flat_de = de_map[flat_mask]
    flat_delta_e_mean = float(np.mean(flat_de))
    flat_delta_e_p99 = float(np.percentile(flat_de, 99.0))
    flat_delta_e_max = float(np.max(flat_de))

    # Q4a: Flat-region visible grain (high-pass residual delta)
    hp_orig = ref.hp_orig
    hp_proc = proc_luma - gaussian_blur_2d(proc_luma, 1.2, use_scipy=use_scipy, use_opencv=use_opencv)
    flat_noise_delta = float(np.sqrt(np.mean((hp_proc[flat_mask] - hp_orig[flat_mask]) ** 2)))

    # Q4b: Flat-region banding / false contour index (gradient discontinuity on smooth regions)
    grad_orig = ref.grad_orig
    grad_proc = _gradient_magnitude(proc_luma)
    grad_diff_flat = np.abs(grad_proc[flat_mask] - grad_orig[flat_mask])
    flat_banding_index = float(np.percentile(grad_diff_flat, 99.0))

    # Q4c: Border dark vignette / edge shift check (outer 4px ring)
    h, w = orig_luma.shape
    border_mask = ref.border_mask
    border_luma_shift = float(abs(np.mean(proc_luma[border_mask]) - np.mean(orig_luma[border_mask])))
    border_delta_e_p99 = float(np.percentile(de_map[border_mask], 99.0))

    # Q4d: Block / tile seam detector on difference luminance
    diff_luma = proc_luma - orig_luma
    seam_ratios: List[float] = []
    if w >= 24:
        col_jumps = np.abs(diff_luma[:, 1:] - diff_luma[:, :-1])
        b_cols = np.arange(7, w - 1, 8)
        all_cols = np.ones(w - 1, dtype=bool)
        all_cols[b_cols] = False
        if len(b_cols) > 0 and np.any(all_cols):
            b_mean = float(np.mean(col_jumps[:, b_cols]))
            i_mean = float(np.mean(col_jumps[:, all_cols]))
            seam_ratios.append((b_mean + 1.0) / (i_mean + 1.0))
    if h >= 24:
        row_jumps = np.abs(diff_luma[1:, :] - diff_luma[:-1, :])
        b_rows = np.arange(7, h - 1, 8)
        all_rows = np.ones(h - 1, dtype=bool)
        all_rows[b_rows] = False
        if len(b_rows) > 0 and np.any(all_rows):
            b_mean = float(np.mean(row_jumps[b_rows, :]))
            i_mean = float(np.mean(row_jumps[all_rows, :]))
            seam_ratios.append((b_mean + 1.0) / (i_mean + 1.0))
    seam_ratio = float(max(seam_ratios)) if seam_ratios else 1.0

    # Q4e: Dense texture detail retention
    has_texture_region = ref.has_texture_region
    if has_texture_region:
        rms_orig_tex = float(np.sqrt(np.mean(hp_orig[texture_mask] ** 2)))
        rms_proc_tex = float(np.sqrt(np.mean(hp_proc[texture_mask] ** 2)))
        texture_detail_retention = (rms_proc_tex + 1e-4) / (rms_orig_tex + 1e-4)
    else:
        texture_detail_retention = 1.0

    return QualityMetrics(
        ssim=ssim,
        psnr=psnr,
        signal_rms_diff=signal_rms_diff,
        delta_e_mean=delta_e_mean,
        delta_e_p99=delta_e_p99,
        delta_e_max=delta_e_max,
        flat_pixel_ratio=flat_pixel_ratio,
        flat_delta_e_mean=flat_delta_e_mean,
        flat_delta_e_p99=flat_delta_e_p99,
        flat_delta_e_max=flat_delta_e_max,
        flat_noise_delta=flat_noise_delta,
        flat_banding_index=flat_banding_index,
        border_luma_shift=border_luma_shift,
        border_delta_e_p99=border_delta_e_p99,
        seam_ratio=seam_ratio,
        texture_detail_retention=texture_detail_retention,
        has_texture_region=has_texture_region,
    )


def evaluate_quality_gate(
    metrics: QualityMetrics, thresholds: QualityThresholds
) -> QualityGateResult:
    """Automatic QA gate enforcing every Q1-Q5 and R6 threshold."""
    failed: List[Dict[str, object]] = []

    def check_min(name: str, label: str, value: float, limit: float) -> None:
        if value < limit:
            failed.append({"metric": name, "label": label, "measured": round(value, 5), "limit": f">= {limit}"})

    def check_max(name: str, label: str, value: float, limit: float) -> None:
        if value > limit:
            failed.append({"metric": name, "label": label, "measured": round(value, 5), "limit": f"<= {limit}"})

    check_min("ssim", "SSIM toàn ảnh (Q1)", metrics.ssim, thresholds.min_ssim)
    check_min("psnr", "PSNR toàn ảnh (Q1)", metrics.psnr, thresholds.min_psnr)
    check_min("signal_rms_diff", "Mức thay đổi tín hiệu pixel (R6)", metrics.signal_rms_diff, thresholds.min_signal_rms_diff)

    check_max("delta_e_mean", "Sai lệch màu ΔE2000 trung bình (Q2)", metrics.delta_e_mean, thresholds.max_delta_e_mean)
    check_max("delta_e_p99", "Sai lệch màu ΔE2000 P99 (Q2)", metrics.delta_e_p99, thresholds.max_delta_e_p99)
    check_max("delta_e_max", "Sai lệch màu ΔE2000 tối đa (Q2)", metrics.delta_e_max, thresholds.max_delta_e_max)

    check_max("flat_delta_e_mean", "Sai lệch màu vùng phẳng trung bình (Q3)", metrics.flat_delta_e_mean, thresholds.max_flat_delta_e_mean)
    check_max("flat_delta_e_p99", "Sai lệch màu vùng phẳng P99 (Q3)", metrics.flat_delta_e_p99, thresholds.max_flat_delta_e_p99)
    check_max("flat_delta_e_max", "Sai lệch màu vùng phẳng tối đa (Q3)", metrics.flat_delta_e_max, thresholds.max_flat_delta_e_max)

    check_max("flat_noise_delta", "Nhiễu hạt vùng trơn (Q4)", metrics.flat_noise_delta, thresholds.max_flat_noise_delta)
    check_max("flat_banding_index", "Chỉ số banding vùng phẳng (Q4)", metrics.flat_banding_index, thresholds.max_flat_banding_index)
    check_max("border_luma_shift", "Lệch sáng viền mép ảnh (Q4)", metrics.border_luma_shift, thresholds.max_border_luma_shift)
    check_max("border_delta_e_p99", "Sai màu viền mép ảnh (Q4)", metrics.border_delta_e_p99, thresholds.max_border_delta_e_p99)
    check_max("seam_ratio", "Chỉ số đường nối khối (Q4)", metrics.seam_ratio, thresholds.max_seam_ratio)

    if metrics.has_texture_region:
        check_min(
            "texture_detail_retention",
            "Bảo toàn chi tiết vùng texture (Q4)",
            metrics.texture_detail_retention,
            thresholds.min_texture_detail_retention,
        )
        check_max(
            "texture_detail_retention",
            "Giữ độ nét tự nhiên vùng texture (Q4)",
            metrics.texture_detail_retention,
            thresholds.max_texture_detail_retention,
        )

    return QualityGateResult(passed=(len(failed) == 0), metrics=metrics, failed_checks=failed)
