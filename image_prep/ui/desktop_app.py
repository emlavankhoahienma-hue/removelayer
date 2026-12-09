"""Native desktop GUI using pywebview (with real file/folder drag-and-drop) and tkinter fallback."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..batch import inspect_batch, run_batch
from ..capabilities import EngineCapabilities, detect_capabilities
from ..presets import PRESETS


def _open_folder_in_os(path: str) -> None:
    p = Path(path)
    if not p.exists():
        return
    if sys.platform.startswith("win"):
        os.startfile(str(p))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p)])


def _default_output_for_paths(paths: List[str]) -> Path:
    first = Path(paths[0]).resolve()
    base = first.parent if first.is_file() else first
    return base / "image_prep_output"


def _inspect_paths_payload(paths: List[str]) -> List[Dict[str, Any]]:
    inspected = inspect_batch(paths)
    return [
        {
            "path": str(entry.input_path),
            "inspection": rep.to_dict() if rep else None,
            "error": err,
        }
        for entry, rep, err in inspected
    ]


class DesktopBridge:
    def __init__(self, caps: EngineCapabilities) -> None:
        self.caps = caps
        self.window = None

    def get_app_info(self) -> Dict[str, Any]:
        return {
            "capabilities": self.caps.to_dict(),
            "presets": {k: v.to_dict() for k, v in PRESETS.items()},
        }

    def pick_files(self) -> Dict[str, Any]:
        import webview

        if self.window is None:
            return {"items": []}
        result = self.window.create_file_dialog(
            webview.FileDialog.OPEN,
            allow_multiple=True,
            file_types=("Image Files (*.jpg;*.jpeg;*.png;*.webp;*.tif;*.tiff;*.bmp)",),
        )
        if not result:
            return {"items": []}
        return {"items": _inspect_paths_payload(list(result))}

    def pick_folder(self) -> Dict[str, Any]:
        import webview

        if self.window is None:
            return {"items": []}
        result = self.window.create_file_dialog(webview.FileDialog.FOLDER)
        if not result:
            return {"items": []}
        return {"items": _inspect_paths_payload(list(result))}

    def pick_output_dir(self) -> Optional[str]:
        import webview

        if self.window is None:
            return None
        result = self.window.create_file_dialog(webview.FileDialog.FOLDER)
        if not result:
            return None
        return str(result[0])

    def open_directory(self, path: str) -> bool:
        _open_folder_in_os(path)
        return True

    def start_batch(self, paths: List[str], output_dir: str, preset_key: str) -> bool:
        if not paths or self.window is None:
            return False
        out_path = Path(output_dir).resolve() if output_dir else _default_output_for_paths(paths)

        def worker() -> None:
            def on_progress(idx: int, total: int, name: str, rep) -> None:
                if self.window is None:
                    return
                rep_json = json.dumps(rep.to_dict(), ensure_ascii=False) if rep else "null"
                js = f"window.onBatchProgress({idx}, {total}, {json.dumps(name, ensure_ascii=False)}, {rep_json});"
                self.window.evaluate_js(js)

            summary = run_batch(
                inputs=paths,
                output_dir=out_path,
                preset_key=preset_key,
                caps=self.caps,
                progress_callback=on_progress,
            )
            if self.window is not None:
                sum_json = json.dumps(summary.to_dict(), ensure_ascii=False)
                self.window.evaluate_js(f"window.onBatchDone({sum_json});")

        threading.Thread(target=worker, daemon=True).start()
        return True


def _launch_tkinter_fallback(caps: EngineCapabilities) -> int:
    """Minimal fallback GUI using Python built-in tkinter if pywebview is unavailable (C6)."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title(f"Image Prep — {caps.tier_label}")
    root.geometry("920x620")
    root.configure(bg="#141416")

    selected_paths: List[str] = []
    preset_var = tk.StringVar(value="balanced")
    output_var = tk.StringVar(value="")

    top = tk.Frame(root, bg="#101012", pady=10, padx=14)
    top.pack(fill="x")
    tk.Label(top, text="Image Prep", fg="#f5f5f7", bg="#101012", font=("Segoe UI", 12, "bold")).pack(side="left")
    tk.Label(top, text=f"  {caps.tier_label}", fg="#a0a0a6", bg="#101012", font=("Segoe UI", 9)).pack(side="left")

    ctrl = tk.Frame(root, bg="#141416", pady=10, padx=14)
    ctrl.pack(fill="x")

    log_box = tk.Text(root, bg="#1c1c1e", fg="#f5f5f7", relief="flat", font=("Consolas", 9), padx=10, pady=10)
    log_box.pack(fill="both", expand=True, padx=14, pady=(0, 14))

    def append_log(text: str) -> None:
        log_box.insert("end", text + "\n")
        log_box.see("end")

    def add_paths(paths: List[str]) -> None:
        inspected = inspect_batch(paths)
        for entry, rep, err in inspected:
            p_str = str(entry.input_path)
            if p_str not in selected_paths:
                selected_paths.append(p_str)
            if err or rep is None:
                append_log(f"[LỖI] {p_str}: {err}")
            else:
                append_log(
                    f"[TRƯỚC XỬ LÝ] {rep.filename} ({rep.width}x{rep.height}, {rep.color_mode}, "
                    f"Orientation={rep.orientation}, ICC={'Có' if rep.has_icc else 'Không'}, "
                    f"Metadata sẽ xóa={len(rep.removable_items)})"
                )
                for item in rep.removable_items:
                    append_log(f"    - [{item.category}] {item.key}: {item.value}")

    def pick_files() -> None:
        files = filedialog.askopenfilenames(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp *.tif *.tiff *.bmp")]
        )
        if files:
            add_paths(list(files))

    def pick_folder() -> None:
        folder = filedialog.askdirectory()
        if folder:
            add_paths([folder])

    def pick_out() -> None:
        folder = filedialog.askdirectory()
        if folder:
            output_var.set(folder)

    def start_run() -> None:
        if not selected_paths:
            messagebox.showinfo("Image Prep", "Vui lòng chọn ảnh hoặc thư mục trước.")
            return
        out_dir = Path(output_var.get()) if output_var.get() else _default_output_for_paths(selected_paths)
        append_log(f"\n--- Bắt đầu xử lý ({preset_var.get()}) -> {out_dir} ---")

        def worker() -> None:
            summary = run_batch(selected_paths, out_dir, preset_key=preset_var.get(), caps=caps)
            for rep in summary.reports:
                m = rep.quality_gate.metrics
                tag = "ĐẠT" if rep.passed else "KHÔNG ĐẠT (trả về gốc)"
                line = (
                    f"[{tag}] {rep.filename} | Meta: {len(rep.before_inspection.removable_items)}"
                    f"->{len(rep.after_inspection.removable_items)} | SSIM={m.ssim:.5f} | "
                    f"ΔE={m.delta_e_mean:.3f} | Flat ΔE={m.flat_delta_e_mean:.3f}"
                )
                root.after(0, lambda s=line: append_log(s))
            root.after(
                0,
                lambda: append_log(
                    f"Hoàn tất: {summary.passed}/{summary.total} đạt. Báo cáo: {summary.report_html_path}\n"
                    f"Lưu ý: {summary.honesty_statement}"
                ),
            )

        threading.Thread(target=worker, daemon=True).start()

    tk.Button(ctrl, text="Chọn ảnh", command=pick_files, bg="#2c2c2e", fg="#ffffff", relief="flat", padx=12, pady=6).pack(side="left", padx=(0, 6))
    tk.Button(ctrl, text="Chọn thư mục", command=pick_folder, bg="#2c2c2e", fg="#ffffff", relief="flat", padx=12, pady=6).pack(side="left", padx=(0, 6))
    tk.Button(ctrl, text="Thư mục xuất", command=pick_out, bg="#2c2c2e", fg="#ffffff", relief="flat", padx=12, pady=6).pack(side="left", padx=(0, 12))
    ttk.Combobox(ctrl, textvariable=preset_var, values=list(PRESETS.keys()), state="readonly", width=15).pack(side="left", padx=(0, 12))
    tk.Button(ctrl, text="Xử lý tất cả", command=start_run, bg="#ffffff", fg="#000000", relief="flat", padx=14, pady=6).pack(side="right")

    append_log("Đang chạy giao diện dự phòng (tkinter). Cài pywebview để bật kéo-thả trực tiếp.")
    root.mainloop()
    return 0


def launch_desktop_app(force_core: Optional[bool] = None) -> int:
    caps = detect_capabilities(force_core=force_core)
    try:
        import webview
        from webview.dom import DOMEventHandler
    except Exception:
        return _launch_tkinter_fallback(caps)

    bridge = DesktopBridge(caps)
    project_root = Path(__file__).resolve().parents[2]
    html_path = project_root / "docs" / "index.html"
    if not html_path.is_file():
        html_path = Path(__file__).parent / "assets" / "index.html"

    window = webview.create_window(
        title="RemoveLayer",
        url=str(html_path),
        js_api=bridge,
        width=1160,
        height=800,
        min_size=(820, 620),
        background_color="#f6f7f8",
    )
    bridge.window = window

    def on_loaded() -> None:
        def on_dragover(_e) -> None:
            pass

        def on_drop(e) -> None:
            files = (e.get("dataTransfer") or {}).get("files") or []
            paths = [f.get("pywebviewFullPath") for f in files if f.get("pywebviewFullPath")]
            if not paths:
                return
            payload = _inspect_paths_payload(paths)
            window.evaluate_js(f"window.onNativeFilesDropped({json.dumps(payload, ensure_ascii=False)});")

        window.dom.document.events.dragover += DOMEventHandler(on_dragover, True, True)
        window.dom.document.events.drop += DOMEventHandler(on_drop, True, True)

    window.events.loaded += on_loaded
    webview.start(debug=False)
    return 0
