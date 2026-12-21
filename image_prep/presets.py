"""Quality presets and objective automated acceptance thresholds (R8, Q1-Q5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class QualityThresholds:
    # Q1: Structural similarity
    min_ssim: float
    min_psnr: float
    # Q2: Global color difference (CIEDE2000)
    max_delta_e_mean: float
    max_delta_e_p99: float
    max_delta_e_max: float
    # Q3: Flat-region color difference (strictly tighter than global)
    max_flat_delta_e_mean: float
    max_flat_delta_e_p99: float
    max_flat_delta_e_max: float
    # Q4: Artifact guards (banding, grain on smooth regions, dark border, seams, detail loss)
    max_flat_noise_delta: float
    max_flat_banding_index: float
    max_border_luma_shift: float
    max_border_delta_e_p99: float
    max_seam_ratio: float
    min_texture_detail_retention: float
    max_texture_detail_retention: float
    # R6: Ensure pixel conditioning actually occurred (non-zero signal modification)
    min_signal_rms_diff: float

    def to_dict(self) -> dict:
        return {
            "min_ssim": self.min_ssim,
            "min_psnr": self.min_psnr,
            "max_delta_e_mean": self.max_delta_e_mean,
            "max_delta_e_p99": self.max_delta_e_p99,
            "max_delta_e_max": self.max_delta_e_max,
            "max_flat_delta_e_mean": self.max_flat_delta_e_mean,
            "max_flat_delta_e_p99": self.max_flat_delta_e_p99,
            "max_flat_delta_e_max": self.max_flat_delta_e_max,
            "max_flat_noise_delta": self.max_flat_noise_delta,
            "max_flat_banding_index": self.max_flat_banding_index,
            "max_border_luma_shift": self.max_border_luma_shift,
            "max_border_delta_e_p99": self.max_border_delta_e_p99,
            "max_seam_ratio": self.max_seam_ratio,
            "min_texture_detail_retention": self.min_texture_detail_retention,
            "max_texture_detail_retention": self.max_texture_detail_retention,
            "min_signal_rms_diff": self.min_signal_rms_diff,
        }


@dataclass(frozen=True)
class ProcessingPreset:
    key: str
    name: str
    description: str
    base_warp_px: float
    base_spectral_amp: float
    base_dither_amp: float
    base_filter_mix: float
    max_strength_scale: float
    jpeg_quality: int
    thresholds: QualityThresholds
    geo_rotate_deg: float = 0.0
    geo_zoom: float = 1.0

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "name": self.name,
            "description": self.description,
            "jpeg_quality": self.jpeg_quality,
            "geo_rotate_deg": self.geo_rotate_deg,
            "geo_zoom": self.geo_zoom,
            "thresholds": self.thresholds.to_dict(),
        }


PRESETS: Dict[str, ProcessingPreset] = {
    "high_fidelity": ProcessingPreset(
        key="high_fidelity",
        name="Giữ giống gốc tối đa",
        description="Ngưỡng nghiệm thu chặt nhất, gần như không phân biệt được bằng mắt thường.",
        base_warp_px=0.22,
        base_spectral_amp=0.85,
        base_dither_amp=0.55,
        base_filter_mix=0.06,
        max_strength_scale=1.6,
        jpeg_quality=98,
        thresholds=QualityThresholds(
            min_ssim=0.990,
            min_psnr=40.0,
            max_delta_e_mean=0.55,
            max_delta_e_p99=2.10,
            max_delta_e_max=5.50,
            max_flat_delta_e_mean=0.30,
            max_flat_delta_e_p99=1.10,
            max_flat_delta_e_max=2.80,
            max_flat_noise_delta=0.95,
            max_flat_banding_index=1.35,
            max_border_luma_shift=0.65,
            max_border_delta_e_p99=1.80,
            max_seam_ratio=1.18,
            min_texture_detail_retention=0.93,
            max_texture_detail_retention=1.10,
            min_signal_rms_diff=0.20,
        ),
    ),
    "balanced": ProcessingPreset(
        key="balanced",
        name="Cân bằng",
        description="Cân bằng giữa chất lượng thị giác cao và cường độ làm nhiễu tín hiệu pixel.",
        base_warp_px=0.38,
        base_spectral_amp=1.45,
        base_dither_amp=0.90,
        base_filter_mix=0.12,
        max_strength_scale=2.0,
        jpeg_quality=97,
        thresholds=QualityThresholds(
            min_ssim=0.978,
            min_psnr=36.0,
            max_delta_e_mean=1.05,
            max_delta_e_p99=3.60,
            max_delta_e_max=8.50,
            max_flat_delta_e_mean=0.50,
            max_flat_delta_e_p99=1.70,
            max_flat_delta_e_max=4.00,
            max_flat_noise_delta=1.50,
            max_flat_banding_index=1.95,
            max_border_luma_shift=1.10,
            max_border_delta_e_p99=2.80,
            max_seam_ratio=1.22,
            min_texture_detail_retention=0.88,
            max_texture_detail_retention=1.14,
            min_signal_rms_diff=0.30,
        ),
    ),
    "strong": ProcessingPreset(
        key="strong",
        name="Ưu tiên xử lý tín hiệu mạnh",
        description="Tăng cường độ làm nhiễu tín hiệu pixel trong giới hạn không gây lỗi thị giác.",
        base_warp_px=0.55,
        base_spectral_amp=2.20,
        base_dither_amp=1.35,
        base_filter_mix=0.18,
        max_strength_scale=2.4,
        jpeg_quality=96,
        thresholds=QualityThresholds(
            min_ssim=0.955,
            min_psnr=32.5,
            max_delta_e_mean=1.75,
            max_delta_e_p99=5.50,
            max_delta_e_max=12.00,
            max_flat_delta_e_mean=0.80,
            max_flat_delta_e_p99=2.50,
            max_flat_delta_e_max=5.50,
            max_flat_noise_delta=2.25,
            max_flat_banding_index=2.70,
            max_border_luma_shift=1.60,
            max_border_delta_e_p99=4.00,
            max_seam_ratio=1.28,
            min_texture_detail_retention=0.82,
            max_texture_detail_retention=1.20,
            min_signal_rms_diff=0.45,
        ),
    ),
    "deep": ProcessingPreset(
        key="deep",
        name="Khử sâu (vi dịch hình học)",
        description="Kết hợp vi xoay ±0.45° + vi cắt 1.6% giữ nguyên kích thước W×H và khử miền tần số/DCT đa tầng.",
        base_warp_px=0.58,
        base_spectral_amp=2.25,
        base_dither_amp=1.35,
        base_filter_mix=0.20,
        max_strength_scale=2.4,
        jpeg_quality=96,
        geo_rotate_deg=0.45,
        geo_zoom=1.016,
        thresholds=QualityThresholds(
            min_ssim=0.955,
            min_psnr=32.5,
            max_delta_e_mean=1.75,
            max_delta_e_p99=5.50,
            max_delta_e_max=12.00,
            max_flat_delta_e_mean=0.80,
            max_flat_delta_e_p99=2.50,
            max_flat_delta_e_max=5.50,
            max_flat_noise_delta=2.25,
            max_flat_banding_index=2.70,
            max_border_luma_shift=1.60,
            max_border_delta_e_p99=4.00,
            max_seam_ratio=1.28,
            min_texture_detail_retention=0.82,
            max_texture_detail_retention=1.20,
            min_signal_rms_diff=0.45,
        ),
    ),
}


def get_preset(key: str) -> ProcessingPreset:
    if key not in PRESETS:
        raise ValueError(f"Unknown preset '{key}'. Available: {', '.join(PRESETS)}")
    return PRESETS[key]
