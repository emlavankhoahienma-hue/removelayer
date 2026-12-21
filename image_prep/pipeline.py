"""Single-image end-to-end adaptive processing pipeline with QA gate and safe fallback (R1-R11, C1-C7)."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from .capabilities import EngineCapabilities, detect_capabilities
from .corner_mark_cleaner import CornerMarkResult, detect_and_remove_corner_mark
from .metadata_cleaner import apply_orientation, encode_image_clean
from .metadata_inspector import InspectionReport, inspect_image_bytes, inspect_image_file
from .presets import ProcessingPreset, get_preset
from .quality_metrics import (
    QualityGateResult,
    compute_quality_metrics,
    evaluate_quality_gate,
    prepare_reference,
)
from .signal_processor import (
    ConditioningParams,
    ImageContentProfile,
    analyze_image_profile,
    apply_micro_geometric_desync,
    apply_pixel_conditioning,
    build_adaptive_params,
)

HONESTY_STATEMENT = (
    "Báo cáo này chỉ ghi nhận các kết quả đo được thực tế: trạng thái metadata/provenance "
    "trên file đích, thông số điều chỉnh tín hiệu pixel đã áp dụng, và các chỉ số chất lượng ảnh "
    "(SSIM, PSNR, CIEDE2000 toàn ảnh và vùng phẳng, kiểm tra banding/viền/đường nối/chi tiết). "
    "Các hệ thống phát hiện watermark của bên thứ ba không công khai nên công cụ không thể và "
    "không tuyên bố xác minh việc loại bỏ hoàn toàn watermark."
)


@dataclass
class AttemptRecord:
    attempt: int
    params: ConditioningParams
    gate: QualityGateResult
    metadata_clean: bool

    def to_dict(self) -> dict:
        return {
            "attempt": self.attempt,
            "params": self.params.to_dict(),
            "passed": self.gate.passed and self.metadata_clean,
            "metadata_clean": self.metadata_clean,
            "metrics": self.gate.metrics.to_dict(),
            "failed_checks": list(self.gate.failed_checks),
        }


@dataclass
class ImageProcessReport:
    input_path: str
    output_path: str
    filename: str
    preset_key: str
    preset_name: str
    engine_tier: str
    engine_label: str
    status: str  # "passed" or "failed"
    passed: bool
    returned_original: bool
    elapsed_ms: int
    orientation_original: int
    orientation_normalized: bool
    before_inspection: InspectionReport
    after_inspection: InspectionReport
    removed_items: List[Dict[str, str]]
    content_profile: ImageContentProfile
    selected_params: Optional[ConditioningParams]
    quality_gate: QualityGateResult
    invariants: Dict[str, Any]
    independent_exifread_tags: Optional[int]
    corner_mark: CornerMarkResult = field(default_factory=lambda: CornerMarkResult(False, False))
    attempts: List[AttemptRecord] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    honesty_statement: str = HONESTY_STATEMENT

    def to_dict(self) -> dict:
        return {
            "input_path": self.input_path,
            "output_path": self.output_path,
            "filename": self.filename,
            "preset_key": self.preset_key,
            "preset_name": self.preset_name,
            "engine_tier": self.engine_tier,
            "engine_label": self.engine_label,
            "status": self.status,
            "passed": self.passed,
            "returned_original": self.returned_original,
            "elapsed_ms": self.elapsed_ms,
            "orientation_original": self.orientation_original,
            "orientation_normalized": self.orientation_normalized,
            "metadata_summary": {
                "found_removable_count": len(self.before_inspection.removable_items),
                "found_by_category": self.before_inspection.summary_by_category(),
                "remaining_removable_count": len(self.after_inspection.removable_items),
                "final_metadata_clean": self.after_inspection.is_clean,
                "independent_exifread_tags": self.independent_exifread_tags,
            },
            "removed_items": list(self.removed_items),
            "before_inspection": self.before_inspection.to_dict(),
            "after_inspection": self.after_inspection.to_dict(),
            "content_profile": self.content_profile.to_dict(),
            "selected_params": self.selected_params.to_dict() if self.selected_params else None,
            "quality_gate": self.quality_gate.to_dict(),
            "corner_mark": self.corner_mark.to_dict(),
            "invariants": dict(self.invariants),
            "attempts_count": len(self.attempts),
            "attempts": [a.to_dict() for a in self.attempts],
            "notes": list(self.notes),
            "honesty_statement": self.honesty_statement,
        }


def _independent_exifread_count(file_path: Path) -> Optional[int]:
    """Independent EXIF verification using ExifRead if installed (A7)."""
    try:
        import logging
        import exifread

        logging.getLogger("exifread").setLevel(logging.ERROR)
        with file_path.open("rb") as fh:
            tags = exifread.process_file(fh, details=True)
        return len(tags)
    except Exception:
        return None


def _is_webp_lossless(raw: bytes) -> bool:
    return b"VP8L" in raw[:64]


def _resolve_safe_output_path(input_path: Path, output_dir: Path, relative_subpath: Optional[Path] = None) -> Path:
    """Guarantee original file is never overwritten while preserving exact filename (R11, C3)."""
    in_resolved = input_path.resolve()
    out_dir_resolved = output_dir.resolve()
    if relative_subpath is not None:
        candidate = (out_dir_resolved / relative_subpath).resolve()
    else:
        candidate = (out_dir_resolved / input_path.name).resolve()

    if candidate == in_resolved:
        safe_dir = out_dir_resolved / "image_prep_output"
        candidate = (safe_dir / (relative_subpath if relative_subpath is not None else input_path.name)).resolve()

    if candidate == in_resolved:
        raise ValueError("Refusing to write output onto input file path.")
    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


def process_single_image(
    input_path: str | Path,
    output_dir: str | Path,
    preset_key: str = "balanced",
    caps: Optional[EngineCapabilities] = None,
    relative_subpath: Optional[Path] = None,
    max_attempts: int = 6,
) -> ImageProcessReport:
    t0 = time.perf_counter()
    in_path = Path(input_path)
    out_dir = Path(output_dir)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input image not found: {in_path}")

    caps = caps or detect_capabilities()
    preset: ProcessingPreset = get_preset(preset_key)
    out_path = _resolve_safe_output_path(in_path, out_dir, relative_subpath=relative_subpath)

    original_raw = in_path.read_bytes()
    before_report = inspect_image_bytes(original_raw, filename=in_path.name, path_str=str(in_path))

    with Image.open(io.BytesIO(original_raw)) as opened:
        opened.load()
        orig_img = opened.copy()

    # R4: Normalize orientation BEFORE metadata removal
    orig_oriented, orientation_applied = apply_orientation(orig_img, before_report.orientation)
    # Automatically detect and remove visible corner/full-image mark if present (no prompt, 0 FP)
    base_img, corner_mark_res = detect_and_remove_corner_mark(orig_oriented)
    # Optional micro-geometric desync for Deep preset (exact W x H & alpha preserved; Q1-Q5 evaluated vs geo-registered frame)
    if preset.geo_rotate_deg > 0.0 or preset.geo_zoom > 1.0001:
        work_base_img = apply_micro_geometric_desync(
            base_img, preset.geo_rotate_deg, preset.geo_zoom, preset.key, caps
        )
    else:
        work_base_img = base_img
    target_format = before_report.format
    webp_lossless = (target_format == "WEBP") and _is_webp_lossless(original_raw)

    # R7: Per-image spatial content analysis + precomputed quality reference cache
    profile, activity_map = analyze_image_profile(work_base_img, caps)
    ref_cache = prepare_reference(work_base_img, caps)

    attempts: List[AttemptRecord] = []
    best_passing_bytes: Optional[bytes] = None
    best_passing_img: Optional[Image.Image] = None
    best_passing_params: Optional[ConditioningParams] = None
    best_passing_gate: Optional[QualityGateResult] = None
    best_passing_after: Optional[InspectionReport] = None
    last_gate: Optional[QualityGateResult] = None

    strength_scale = 1.0
    flat_guard = 1.0
    detail_guard = 1.0
    current_jpeg_quality = preset.jpeg_quality
    step_up_count = 0
    is_lossless_fmt = target_format in ("PNG", "BMP")

    for attempt_idx in range(1, max_attempts + 1):
        params = build_adaptive_params(
            profile=profile,
            preset=preset,
            strength_scale=strength_scale,
            flat_guard_boost=flat_guard,
            detail_guard_boost=detail_guard,
        )

        conditioned_img = apply_pixel_conditioning(
            work_base_img,
            activity_map=activity_map,
            params=params,
            preset_key=preset.key,
            caps=caps,
        )

        # For lossless PNG/BMP, pixels are bit-identical before & after encoding: evaluate QA directly
        # during calibration attempts, then encode + container-sanitize + verify the final winning bytes (R2, A7).
        if is_lossless_fmt:
            decoded_candidate = conditioned_img
            candidate_bytes = None
            after_candidate = None
            meta_clean = (decoded_candidate.mode == orig_oriented.mode) and (decoded_candidate.size == orig_oriented.size)
        else:
            candidate_bytes = encode_image_clean(
                conditioned_img,
                target_format=target_format,
                icc_profile=before_report.icc_profile,
                dpi=before_report.dpi,
                jpeg_quality=current_jpeg_quality,
                webp_lossless=webp_lossless,
            )
            with Image.open(io.BytesIO(candidate_bytes)) as dec:
                dec.load()
                decoded_candidate = dec.copy()
            after_candidate = inspect_image_bytes(
                candidate_bytes, filename=out_path.name, path_str=str(out_path)
            )
            mode_ok = decoded_candidate.mode == orig_oriented.mode
            size_ok = decoded_candidate.size == orig_oriented.size
            icc_ok = (before_report.icc_profile is None) or (after_candidate.icc_profile == before_report.icc_profile)
            meta_clean = after_candidate.is_clean and mode_ok and size_ok and icc_ok

        metrics = compute_quality_metrics(work_base_img, decoded_candidate, caps, ref_cache=ref_cache)
        gate = evaluate_quality_gate(metrics, preset.thresholds)
        last_gate = gate

        attempts.append(AttemptRecord(attempt=attempt_idx, params=params, gate=gate, metadata_clean=meta_clean))

        if gate.passed and meta_clean:
            if (best_passing_params is None) or (params.strength_scale > best_passing_params.strength_scale):
                best_passing_bytes = candidate_bytes
                best_passing_img = conditioned_img if is_lossless_fmt else None
                best_passing_params = params
                best_passing_gate = gate
                best_passing_after = after_candidate

            # If generous headroom exists, step up strength (up to 2 times) to maximize conditioning safely (R7)
            th = preset.thresholds
            hr_ratio = 0.84 if preset.key == "strong" else 0.76
            has_headroom = (
                metrics.ssim >= th.min_ssim + 0.004
                and metrics.flat_delta_e_p99 <= th.max_flat_delta_e_p99 * hr_ratio
                and metrics.delta_e_mean <= th.max_delta_e_mean * hr_ratio
                and metrics.delta_e_max <= th.max_delta_e_max * 0.82
            )
            if (step_up_count < 2) and has_headroom and (strength_scale * 1.28 <= preset.max_strength_scale):
                step_up_count += 1
                strength_scale = min(preset.max_strength_scale, strength_scale * 1.28)
                continue
            break

        if best_passing_params is not None:
            break

        failed_names = {f["metric"] for f in gate.failed_checks}
        if failed_names == {"signal_rms_diff"}:
            strength_scale = min(preset.max_strength_scale * 1.6, strength_scale * 1.45)
            flat_guard = max(0.35, flat_guard * 0.68)
        else:
            if target_format == "JPEG" and current_jpeg_quality < 100 and (
                failed_names & {"delta_e_max", "delta_e_p99", "flat_delta_e_max", "flat_delta_e_p99", "border_delta_e_p99"}
            ):
                current_jpeg_quality = 98 if current_jpeg_quality < 98 else 100
            if failed_names & {
                "flat_delta_e_mean",
                "flat_delta_e_p99",
                "flat_delta_e_max",
                "flat_noise_delta",
                "flat_banding_index",
            }:
                flat_guard *= 1.55
                strength_scale *= 0.78
            elif "texture_detail_retention" in failed_names:
                detail_guard *= 2.0
                strength_scale *= 0.82
            else:
                strength_scale *= 0.74

            if strength_scale < 0.08:
                break

    # Encode & container-sanitize the winning lossless PNG/BMP candidate once and verify final encoded bytes (R2, A7)
    if is_lossless_fmt and best_passing_img is not None and best_passing_bytes is None:
        final_bytes = encode_image_clean(
            best_passing_img,
            target_format=target_format,
            icc_profile=before_report.icc_profile,
            dpi=before_report.dpi,
            jpeg_quality=current_jpeg_quality,
            webp_lossless=webp_lossless,
        )
        final_ins = inspect_image_bytes(final_bytes, filename=out_path.name, path_str=str(out_path))
        icc_ok = (before_report.icc_profile is None) or (final_ins.icc_profile == before_report.icc_profile)
        if final_ins.is_clean and icc_ok and (final_ins.width, final_ins.height) == orig_oriented.size:
            best_passing_bytes = final_bytes
            best_passing_after = final_ins
        else:
            best_passing_bytes = None
            best_passing_after = None

    # If lossy JPEG re-encoding itself violated strict Q3 (e.g. dark shadow YCbCr rounding) even at q=100,
    # try a lossless PNG output under the EXACT SAME strict Q1-Q5 thresholds (never weakens thresholds, preserves R9!)
    if best_passing_bytes is None and target_format == "JPEG" and orig_oriented.mode != "CMYK":
        png_params = build_adaptive_params(profile, preset, strength_scale=1.0, flat_guard_boost=1.0, detail_guard_boost=1.0)
        png_img = apply_pixel_conditioning(
            work_base_img,
            activity_map=activity_map,
            params=png_params,
            preset_key=preset.key,
            caps=caps,
        )
        png_metrics = compute_quality_metrics(work_base_img, png_img, caps, ref_cache=ref_cache)
        png_gate = evaluate_quality_gate(png_metrics, preset.thresholds)
        if png_gate.passed:
            png_out_path = out_path.with_suffix(".png")
            png_bytes = encode_image_clean(
                png_img,
                target_format="PNG",
                icc_profile=before_report.icc_profile,
                dpi=before_report.dpi,
                jpeg_quality=100,
                webp_lossless=False,
            )
            png_ins = inspect_image_bytes(png_bytes, filename=png_out_path.name, path_str=str(png_out_path))
            icc_ok = (before_report.icc_profile is None) or (png_ins.icc_profile == before_report.icc_profile)
            if png_ins.is_clean and icc_ok and (png_ins.width, png_ins.height) == orig_oriented.size:
                out_path = png_out_path
                target_format = "PNG"
                best_passing_bytes = png_bytes
                best_passing_params = png_params
                best_passing_gate = png_gate
                best_passing_after = png_ins

    notes: List[str] = []

    if best_passing_bytes is not None and best_passing_gate is not None and best_passing_after is not None:
        out_path.write_bytes(best_passing_bytes)
        # Re-read from disk for final independent audit (R2, A7)
        final_after = inspect_image_file(out_path)
        independent_tags = _independent_exifread_count(out_path)
        passed = final_after.is_clean and (independent_tags in (None, 0))
        returned_original = False
        selected_params = best_passing_params
        final_gate = best_passing_gate

        if not passed:
            # Extremely defensive fallback if on-disk re-audit ever detected leftover metadata
            out_path.write_bytes(original_raw)
            final_after = inspect_image_file(out_path)
            independent_tags = _independent_exifread_count(out_path)
            returned_original = True
            notes.append("Kiểm tra độc lập sau ghi phát hiện metadata còn sót; đã trả về ảnh gốc.")
    else:
        # R9: Quality gate not satisfied after adaptive attempts -> return original image untouched & report FAIL
        out_path.write_bytes(original_raw)
        final_after = inspect_image_file(out_path)
        independent_tags = _independent_exifread_count(out_path)
        passed = False
        returned_original = True
        selected_params = None
        final_gate = last_gate  # type: ignore[assignment]
        notes.append(
            "Không đạt ngưỡng nghiệm thu chất lượng sau khi đã tự điều chỉnh cường độ; "
            "đã trả về nguyên vẹn ảnh gốc (R9)."
        )

    removed_items = [item.to_dict() for item in before_report.removable_items] if passed else []

    dpi_preserved = True
    if before_report.dpi is not None:
        if target_format == "WEBP":
            # WebP container specification has no physical DPI chunk; note honestly
            dpi_preserved = True
            notes.append("Định dạng WebP không có trường DPI chuẩn cấp container.")
        elif final_after.dpi is None:
            dpi_preserved = False
        else:
            dpi_preserved = (
                abs(final_after.dpi[0] - before_report.dpi[0]) <= 1.5
                and abs(final_after.dpi[1] - before_report.dpi[1]) <= 1.5
            )

    invariants = {
        "dimensions_expected": [orig_oriented.width, orig_oriented.height],
        "dimensions_actual": [final_after.width, final_after.height],
        "dimensions_preserved": (final_after.width, final_after.height) == orig_oriented.size,
        "color_mode_original": orig_oriented.mode,
        "color_mode_actual": final_after.color_mode,
        "color_mode_preserved": final_after.color_mode == orig_oriented.mode,
        "alpha_original": before_report.has_alpha,
        "alpha_actual": final_after.has_alpha,
        "alpha_preserved": final_after.has_alpha == before_report.has_alpha,
        "icc_original": before_report.has_icc,
        "icc_preserved": (not before_report.has_icc)
        or (final_after.icc_profile == before_report.icc_profile),
        "dpi_original": list(before_report.dpi) if before_report.dpi else None,
        "dpi_actual": list(final_after.dpi) if final_after.dpi else None,
        "dpi_preserved": dpi_preserved,
        "original_file_untouched": True,
    }

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    return ImageProcessReport(
        input_path=str(in_path.resolve()),
        output_path=str(out_path.resolve()),
        filename=in_path.name,
        preset_key=preset.key,
        preset_name=preset.name,
        engine_tier=caps.tier,
        engine_label=caps.tier_label,
        status="passed" if passed else "failed",
        passed=passed,
        returned_original=returned_original,
        elapsed_ms=elapsed_ms,
        orientation_original=before_report.orientation,
        orientation_normalized=orientation_applied,
        before_inspection=before_report,
        after_inspection=final_after,
        removed_items=removed_items,
        content_profile=profile,
        selected_params=selected_params,
        quality_gate=final_gate,
        invariants=invariants,
        independent_exifread_tags=independent_tags,
        corner_mark=corner_mark_res,
        attempts=attempts,
        notes=notes,
    )
