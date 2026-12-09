"""Batch processor, folder discovery, and per-image/batch report writers (R10, R11, A5)."""

from __future__ import annotations

import csv
import html
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from .capabilities import EngineCapabilities, detect_capabilities
from .metadata_inspector import SUPPORTED_EXTENSIONS, InspectionReport, inspect_image_file
from .pipeline import HONESTY_STATEMENT, ImageProcessReport, process_single_image


@dataclass
class BatchItemEntry:
    input_path: Path
    relative_subpath: Optional[Path] = None


@dataclass
class BatchSummary:
    started_at: str
    finished_at: str
    preset_key: str
    engine_tier: str
    engine_label: str
    output_dir: str
    total: int
    passed: int
    failed: int
    errors: int
    reports: List[ImageProcessReport] = field(default_factory=list)
    error_entries: List[dict] = field(default_factory=list)
    report_json_path: str = ""
    report_csv_path: str = ""
    report_html_path: str = ""
    honesty_statement: str = HONESTY_STATEMENT

    def to_dict(self) -> dict:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "preset_key": self.preset_key,
            "engine_tier": self.engine_tier,
            "engine_label": self.engine_label,
            "output_dir": self.output_dir,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "errors": self.errors,
            "report_json_path": self.report_json_path,
            "report_csv_path": self.report_csv_path,
            "report_html_path": self.report_html_path,
            "reports": [r.to_dict() for r in self.reports],
            "error_entries": list(self.error_entries),
            "honesty_statement": self.honesty_statement,
        }


def collect_image_paths(inputs: Sequence[str | Path]) -> List[BatchItemEntry]:
    """Expand files and folders deterministically into supported image entries."""
    entries: List[BatchItemEntry] = []
    seen: set[Path] = set()
    used_rel_names: set[str] = set()

    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            continue
        if p.is_file():
            if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    rel = Path(p.name)
                    if str(rel).lower() in used_rel_names:
                        # Avoid output collision across two folders while keeping exact filename (R11)
                        rel = Path(p.parent.name) / p.name
                    used_rel_names.add(str(rel).lower())
                    entries.append(BatchItemEntry(input_path=rp, relative_subpath=rel))
        elif p.is_dir():
            root = p.resolve()
            for child in sorted(root.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    rc = child.resolve()
                    if rc not in seen:
                        seen.add(rc)
                        rel = rc.relative_to(root)
                        if str(rel).lower() in used_rel_names:
                            rel = Path(root.name) / rel
                        used_rel_names.add(str(rel).lower())
                        entries.append(BatchItemEntry(input_path=rc, relative_subpath=rel))

    return entries


def inspect_batch(inputs: Sequence[str | Path]) -> List[Tuple[BatchItemEntry, Optional[InspectionReport], Optional[str]]]:
    entries = collect_image_paths(inputs)
    results: List[Tuple[BatchItemEntry, Optional[InspectionReport], Optional[str]]] = []
    for entry in entries:
        try:
            rep = inspect_image_file(entry.input_path)
            results.append((entry, rep, None))
        except Exception as exc:
            results.append((entry, None, str(exc)))
    return results


def _write_per_image_report(report: ImageProcessReport, reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(report.filename).stem
    out = reports_dir / f"{stem}_report.json"
    idx = 2
    while out.exists():
        out = reports_dir / f"{stem}_{idx}_report.json"
        idx += 1
    out.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _write_batch_csv(reports: List[ImageProcessReport], csv_path: Path) -> None:
    headers = [
        "filename",
        "status",
        "returned_original",
        "preset",
        "engine_tier",
        "found_metadata",
        "remaining_metadata",
        "independent_exifread_tags",
        "icc_preserved",
        "dpi_preserved",
        "orientation_original",
        "content_class",
        "strength_scale",
        "ssim",
        "psnr_db",
        "signal_rms_diff",
        "delta_e_mean",
        "delta_e_p99",
        "delta_e_max",
        "flat_delta_e_mean",
        "flat_delta_e_p99",
        "flat_delta_e_max",
        "flat_noise_delta",
        "flat_banding_index",
        "border_luma_shift",
        "seam_ratio",
        "texture_detail_retention",
        "elapsed_ms",
        "output_path",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for r in reports:
            m = r.quality_gate.metrics
            writer.writerow(
                [
                    r.filename,
                    r.status,
                    r.returned_original,
                    r.preset_key,
                    r.engine_tier,
                    len(r.before_inspection.removable_items),
                    len(r.after_inspection.removable_items),
                    r.independent_exifread_tags,
                    r.invariants.get("icc_preserved"),
                    r.invariants.get("dpi_preserved"),
                    r.orientation_original,
                    r.content_profile.content_class,
                    r.selected_params.strength_scale if r.selected_params else 0.0,
                    f"{m.ssim:.5f}",
                    f"{m.psnr:.2f}",
                    f"{m.signal_rms_diff:.4f}",
                    f"{m.delta_e_mean:.4f}",
                    f"{m.delta_e_p99:.4f}",
                    f"{m.delta_e_max:.4f}",
                    f"{m.flat_delta_e_mean:.4f}",
                    f"{m.flat_delta_e_p99:.4f}",
                    f"{m.flat_delta_e_max:.4f}",
                    f"{m.flat_noise_delta:.4f}",
                    f"{m.flat_banding_index:.4f}",
                    f"{m.border_luma_shift:.4f}",
                    f"{m.seam_ratio:.4f}",
                    f"{m.texture_detail_retention:.4f}",
                    r.elapsed_ms,
                    r.output_path,
                ]
            )


def _write_batch_html(summary: BatchSummary, html_path: Path) -> None:
    rows = []
    for r in summary.reports:
        m = r.quality_gate.metrics
        status_label = "Đạt" if r.passed else "Không đạt (trả về gốc)"
        status_cls = "pass" if r.passed else "fail"
        rows.append(
            f"<tr>"
            f"<td>{html.escape(r.filename)}</td>"
            f"<td class='{status_cls}'>{status_label}</td>"
            f"<td>{len(r.before_inspection.removable_items)} → {len(r.after_inspection.removable_items)}</td>"
            f"<td>{html.escape(r.content_profile.content_class)}</td>"
            f"<td>{m.ssim:.5f}</td>"
            f"<td>{m.delta_e_mean:.3f} / {m.delta_e_max:.2f}</td>"
            f"<td>{m.flat_delta_e_mean:.3f} / {m.flat_delta_e_p99:.3f}</td>"
            f"<td>{m.flat_banding_index:.3f}</td>"
            f"<td>{'Có' if r.invariants.get('icc_preserved') else 'Không'}</td>"
            f"</tr>"
        )

    doc = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<title>Báo cáo xử lý ảnh — Image Prep</title>
<style>
  body {{ font-family: -apple-system, 'Segoe UI', sans-serif; background: #141416; color: #f5f5f7; margin: 24px; }}
  h1 {{ font-size: 20px; font-weight: 600; margin: 0 0 8px; }}
  p.meta {{ color: rgba(255,255,255,0.62); font-size: 13px; margin: 0 0 18px; }}
  .notice {{ background: #1c1c1e; padding: 12px 14px; border-radius: 8px; font-size: 12.5px; color: rgba(255,255,255,0.72); margin-bottom: 18px; }}
  table {{ width: 100%; border-collapse: collapse; background: #1c1c1e; border-radius: 8px; overflow: hidden; font-size: 13px; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid rgba(255,255,255,0.08); }}
  th {{ color: rgba(255,255,255,0.62); font-weight: 500; }}
  .pass {{ color: #d4f5dd; font-weight: 600; }}
  .fail {{ color: #ffb4ab; font-weight: 600; }}
</style>
</head>
<body>
  <h1>Báo cáo xử lý ảnh</h1>
  <p class="meta">Preset: {html.escape(summary.preset_key)} · Engine: {html.escape(summary.engine_label)} · Tổng: {summary.total} · Đạt: {summary.passed} · Không đạt: {summary.failed}</p>
  <div class="notice">{html.escape(summary.honesty_statement)}</div>
  <table>
    <thead>
      <tr>
        <th>Tên file</th>
        <th>Trạng thái</th>
        <th>Metadata (trước → sau)</th>
        <th>Phân loại nội dung</th>
        <th>SSIM</th>
        <th>ΔE2000 (TB / Max)</th>
        <th>ΔE vùng phẳng (TB / P99)</th>
        <th>Banding vùng phẳng</th>
        <th>Giữ ICC</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows)}
    </tbody>
  </table>
</body>
</html>"""
    html_path.write_text(doc, encoding="utf-8")


def run_batch(
    inputs: Sequence[str | Path],
    output_dir: str | Path,
    preset_key: str = "balanced",
    caps: Optional[EngineCapabilities] = None,
    progress_callback: Optional[Callable[[int, int, str, Optional[ImageProcessReport]], None]] = None,
) -> BatchSummary:
    started_at = datetime.now().isoformat(timespec="seconds")
    caps = caps or detect_capabilities()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = out_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    entries = collect_image_paths(inputs)
    reports: List[ImageProcessReport] = []
    error_entries: List[dict] = []
    total = len(entries)

    for idx, entry in enumerate(entries, start=1):
        try:
            rep = process_single_image(
                input_path=entry.input_path,
                output_dir=out_dir,
                preset_key=preset_key,
                caps=caps,
                relative_subpath=entry.relative_subpath,
            )
            _write_per_image_report(rep, reports_dir)
            reports.append(rep)
            if progress_callback:
                progress_callback(idx, total, entry.input_path.name, rep)
        except Exception as exc:
            error_entries.append({"input_path": str(entry.input_path), "error": str(exc)})
            if progress_callback:
                progress_callback(idx, total, entry.input_path.name, None)

    finished_at = datetime.now().isoformat(timespec="seconds")
    passed_count = sum(1 for r in reports if r.passed)
    failed_count = sum(1 for r in reports if not r.passed)

    summary = BatchSummary(
        started_at=started_at,
        finished_at=finished_at,
        preset_key=preset_key,
        engine_tier=caps.tier,
        engine_label=caps.tier_label,
        output_dir=str(out_dir),
        total=total,
        passed=passed_count,
        failed=failed_count,
        errors=len(error_entries),
        reports=reports,
        error_entries=error_entries,
    )

    json_path = reports_dir / "batch_report.json"
    csv_path = reports_dir / "batch_report.csv"
    html_path = reports_dir / "batch_report.html"

    summary.report_json_path = str(json_path)
    summary.report_csv_path = str(csv_path)
    summary.report_html_path = str(html_path)

    json_path.write_text(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    _write_batch_csv(reports, csv_path)
    _write_batch_html(summary, html_path)

    return summary
