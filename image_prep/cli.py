"""Command-line interface for Image Prep."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .batch import inspect_batch, run_batch
from .capabilities import detect_capabilities
from .presets import PRESETS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="image-prep",
        description="Kiểm tra provenance, làm sạch metadata và điều chỉnh tín hiệu pixel cục bộ.",
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Đường dẫn ảnh hoặc thư mục ảnh cần kiểm tra / xử lý.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Thư mục xuất kết quả (mặc định: thư mục con image_prep_output cạnh ảnh đầu vào).",
    )
    parser.add_argument(
        "-p",
        "--preset",
        choices=list(PRESETS.keys()),
        default="balanced",
        help="Mức ưu tiên chất lượng: high_fidelity | balanced | strong (mặc định: balanced).",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Chỉ kiểm tra và liệt kê thông tin provenance trước xử lý, không ghi file.",
    )
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Chạy ở chế độ cơ bản (chỉ dùng NumPy + Pillow, không dùng OpenCV/SciPy).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Xuất kết quả dưới dạng JSON ra stdout.",
    )
    return parser


def _default_output_dir(inputs: List[str]) -> Path:
    first = Path(inputs[0]).resolve()
    base = first.parent if first.is_file() else first
    return base / "image_prep_output"


def run_cli(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    caps = detect_capabilities(force_core=True if args.core_only else None)

    if not args.inputs:
        parser.print_help()
        return 1

    if args.inspect_only:
        inspected = inspect_batch(args.inputs)
        if args.json:
            payload = {
                "engine": caps.to_dict(),
                "items": [
                    {
                        "input_path": str(entry.input_path),
                        "inspection": rep.to_dict() if rep else None,
                        "error": err,
                    }
                    for entry, rep, err in inspected
                ],
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"Engine: {caps.tier_label}")
            for entry, rep, err in inspected:
                if err or rep is None:
                    print(f"[LỖI] {entry.input_path}: {err}")
                    continue
                print(
                    f"\n{rep.filename} ({rep.width}x{rep.height}, {rep.color_mode}, "
                    f"Orientation={rep.orientation}, ICC={'Có' if rep.has_icc else 'Không'}, "
                    f"DPI={rep.dpi})"
                )
                print(f"  Tìm thấy {len(rep.removable_items)} trường provenance/metadata sẽ xóa:")
                for item in rep.removable_items:
                    print(f"    - [{item.category}] {item.source} :: {item.key} = {item.value}")
        return 0

    output_dir = Path(args.output).resolve() if args.output else _default_output_dir(args.inputs)

    def _on_progress(idx: int, total: int, name: str, rep) -> None:
        if args.json:
            return
        if rep is None:
            print(f"[{idx}/{total}] {name} -> LỖI")
        else:
            m = rep.quality_gate.metrics
            tag = "ĐẠT" if rep.passed else "KHÔNG ĐẠT (trả về gốc)"
            print(
                f"[{idx}/{total}] {name} -> {tag} | "
                f"Meta: {len(rep.before_inspection.removable_items)}->{len(rep.after_inspection.removable_items)} | "
                f"SSIM={m.ssim:.5f} | dE={m.delta_e_mean:.3f} | Flat dE={m.flat_delta_e_mean:.3f}"
            )

    summary = run_batch(
        inputs=args.inputs,
        output_dir=output_dir,
        preset_key=args.preset,
        caps=caps,
        progress_callback=_on_progress,
    )

    if args.json:
        print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"\nEngine: {summary.engine_label}")
        print(f"Hoàn tất: {summary.passed}/{summary.total} đạt, {summary.failed} không đạt, {summary.errors} lỗi.")
        print(f"Thư mục xuất: {summary.output_dir}")
        print(f"Báo cáo JSON: {summary.report_json_path}")
        print(f"Báo cáo CSV : {summary.report_csv_path}")
        print(f"Báo cáo HTML: {summary.report_html_path}")
        print(f"\nLưu ý: {summary.honesty_statement}")

    return 0 if (summary.failed == 0 and summary.errors == 0) else 2


if __name__ == "__main__":
    sys.exit(run_cli())
