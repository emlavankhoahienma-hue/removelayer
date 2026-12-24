"""Localhost-only web server (127.0.0.1) for Image Prep using Python stdlib."""

from __future__ import annotations

import io
import json
import mimetypes
import os
import subprocess
import sys
import threading
import urllib.parse
import uuid
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..batch import BatchSummary, run_batch
from ..capabilities import EngineCapabilities, detect_capabilities
from ..metadata_inspector import SUPPORTED_EXTENSIONS, inspect_image_file
from ..presets import PRESETS


def _open_folder_in_os(path: Path) -> bool:
    if not path.exists():
        return False
    if sys.platform.startswith("win"):
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])
    return True


def _safe_rel_path(raw: str, fallback_name: str) -> Path:
    cleaned = raw.replace("\\", "/").strip("/")
    parts = [p for p in cleaned.split("/") if p not in ("", ".", "..")]
    if not parts:
        parts = [Path(fallback_name).name or "image.png"]
    return Path(*parts)


class WebAppState:
    def __init__(self, caps: EngineCapabilities, base_dir: Path) -> None:
        self.caps = caps
        self.base_dir = base_dir.resolve()
        self.staging_root = (self.base_dir / ".web_staging").resolve()
        self.default_output_dir = (self.base_dir / "web_output").resolve()
        self.staging_root.mkdir(parents=True, exist_ok=True)
        self.default_output_dir.mkdir(parents=True, exist_ok=True)
        self.allowed_output_roots: set[Path] = {self.default_output_dir}
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.Lock()


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    force_core: Optional[bool] = None,
) -> ThreadingHTTPServer:
    caps = detect_capabilities(force_core=force_core)
    project_root = Path(__file__).resolve().parents[2]
    state = WebAppState(caps=caps, base_dir=project_root)
    docs_dir = (project_root / "docs").resolve()
    static_files = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/index.html": ("index.html", "text/html; charset=utf-8"),
        "/legal.html": ("legal.html", "text/html; charset=utf-8"),
        "/styles.css": ("styles.css", "text/css; charset=utf-8"),
        "/app.js": ("app.js", "application/javascript; charset=utf-8"),
        "/engine.js": ("engine.js", "application/javascript; charset=utf-8"),
        "/corner_v8.js": ("corner_v8.js", "application/javascript; charset=utf-8"),
        "/starnet_model.js": ("starnet_model.js", "application/javascript; charset=utf-8"),
        "/halftone3d.js": ("halftone3d.js", "application/javascript; charset=utf-8"),
        "/worker.js": ("worker.js", "application/javascript; charset=utf-8"),
        "/zip.js": ("zip.js", "application/javascript; charset=utf-8"),
        "/i18n.js": ("i18n.js", "application/javascript; charset=utf-8"),
        "/logo.png": ("logo.png", "image/png"),
        "/favicon.png": ("favicon.png", "image/png"),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in static_files:
                fname, ctype = static_files[path]
                target = (docs_dir / fname).resolve()
                data = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/info":
                self._send_json(
                    {
                        "mode": "web",
                        "capabilities": state.caps.to_dict(),
                        "presets": {k: v.to_dict() for k, v in PRESETS.items()},
                        "default_output_dir": str(state.default_output_dir),
                    }
                )
                return

            if path.startswith("/api/jobs/"):
                job_id = path.rsplit("/", 1)[-1]
                with state.lock:
                    job = state.jobs.get(job_id)
                if job is None:
                    self._send_json({"error": "Job not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(job)
                return

            if path == "/api/file":
                qs = urllib.parse.parse_qs(parsed.query)
                req_path = qs.get("path", [""])[0]
                if not req_path:
                    self._send_json({"error": "Missing path"}, HTTPStatus.BAD_REQUEST)
                    return
                target = Path(req_path).resolve()
                with state.lock:
                    allowed = any(
                        target == root or root in target.parents
                        for root in state.allowed_output_roots
                    )
                if not allowed or not target.is_file():
                    self._send_json({"error": "Access denied or file not found"}, HTTPStatus.FORBIDDEN)
                    return
                ctype, _ = mimetypes.guess_type(target.name)
                raw = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                if qs.get("download", ["0"])[0] == "1":
                    self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
                self.end_headers()
                self.wfile.write(raw)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/api/inspect-upload":
                try:
                    length = int(self.headers.get("Content-Length", "0") or 0)
                    if length <= 0 or length > 200 * 1024 * 1024:
                        self._send_json({"error": "Invalid file size"}, HTTPStatus.BAD_REQUEST)
                        return
                    raw = self.rfile.read(length)
                    raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "image.jpg"))
                    raw_rel = urllib.parse.unquote(self.headers.get("X-Relative-Path", raw_name))
                    batch_id = urllib.parse.unquote(self.headers.get("X-Session-Id", uuid.uuid4().hex[:12]))
                    batch_id = "".join(ch for ch in batch_id if ch.isalnum() or ch in ("-", "_"))[:24] or "session"

                    rel = _safe_rel_path(raw_rel, raw_name)
                    if rel.suffix.lower() not in SUPPORTED_EXTENSIONS:
                        self._send_json(
                            {"skipped": True, "reason": f"Định dạng chưa hỗ trợ: {rel.suffix or 'unknown'}"},
                            HTTPStatus.OK,
                        )
                        return

                    staged_path = (state.staging_root / batch_id / rel).resolve()
                    if state.staging_root not in staged_path.parents:
                        self._send_json({"error": "Invalid relative path"}, HTTPStatus.BAD_REQUEST)
                        return
                    staged_path.parent.mkdir(parents=True, exist_ok=True)
                    staged_path.write_bytes(raw)

                    rep = inspect_image_file(staged_path)
                    self._send_json(
                        {
                            "path": str(staged_path),
                            "inspection": rep.to_dict(),
                            "error": None,
                        }
                    )
                except Exception as exc:
                    self._send_json({"path": "", "inspection": None, "error": str(exc)}, HTTPStatus.OK)
                return

            if path == "/api/process":
                try:
                    body = self._read_json_body()
                    paths: List[str] = body.get("paths") or []
                    preset_key: str = body.get("preset") or "balanced"
                    out_raw: str = (body.get("output_dir") or "").strip()
                    if not paths:
                        self._send_json({"error": "No input paths provided"}, HTTPStatus.BAD_REQUEST)
                        return
                    if preset_key not in PRESETS:
                        self._send_json({"error": f"Unknown preset: {preset_key}"}, HTTPStatus.BAD_REQUEST)
                        return

                    out_dir = Path(out_raw).resolve() if out_raw else state.default_output_dir
                    out_dir.mkdir(parents=True, exist_ok=True)
                    with state.lock:
                        state.allowed_output_roots.add(out_dir)

                    job_id = uuid.uuid4().hex[:12]
                    with state.lock:
                        state.jobs[job_id] = {
                            "job_id": job_id,
                            "status": "running",
                            "idx": 0,
                            "total": len(paths),
                            "current_file": "",
                            "reports": [],
                            "summary": None,
                            "error": None,
                        }

                    def worker() -> None:
                        try:
                            def on_progress(idx: int, total: int, name: str, rep) -> None:
                                with state.lock:
                                    job = state.jobs[job_id]
                                    job["idx"] = idx
                                    job["total"] = total
                                    job["current_file"] = name
                                    if rep is not None:
                                        job["reports"].append(rep.to_dict())

                            summary: BatchSummary = run_batch(
                                inputs=paths,
                                output_dir=out_dir,
                                preset_key=preset_key,
                                caps=state.caps,
                                progress_callback=on_progress,
                            )
                            with state.lock:
                                job = state.jobs[job_id]
                                job["status"] = "done"
                                job["summary"] = summary.to_dict()
                        except Exception as exc:
                            with state.lock:
                                job = state.jobs[job_id]
                                job["status"] = "error"
                                job["error"] = str(exc)

                    threading.Thread(target=worker, daemon=True).start()
                    self._send_json({"job_id": job_id})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/download-zip":
                try:
                    body = self._read_json_body()
                    req_paths: List[str] = body.get("paths") or []
                    if len(req_paths) < 2:
                        self._send_json({"error": "ZIP requires at least 2 files"}, HTTPStatus.BAD_REQUEST)
                        return
                    buf = io.BytesIO()
                    used_names: set[str] = set()
                    added = 0
                    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
                        for raw_p in req_paths:
                            target = Path(raw_p).resolve()
                            with state.lock:
                                allowed = any(
                                    target == root or root in target.parents
                                    for root in state.allowed_output_roots
                                )
                            if not allowed or not target.is_file():
                                continue
                            arc_name = target.name
                            if arc_name.lower() in used_names:
                                stem, suf = target.stem, target.suffix
                                k = 2
                                while f"{stem}_{k}{suf}".lower() in used_names:
                                    k += 1
                                arc_name = f"{stem}_{k}{suf}"
                            used_names.add(arc_name.lower())
                            zf.write(target, arcname=arc_name)
                            added += 1
                    if added < 2:
                        self._send_json({"error": "Not enough valid output files"}, HTTPStatus.BAD_REQUEST)
                        return
                    zip_bytes = buf.getvalue()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Length", str(len(zip_bytes)))
                    self.send_header("Content-Disposition", 'attachment; filename="removelayer_cleaned.zip"')
                    self.end_headers()
                    self.wfile.write(zip_bytes)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/open-output":
                try:
                    body = self._read_json_body()
                    target = Path(body.get("path") or state.default_output_dir).resolve()
                    with state.lock:
                        allowed = any(
                            target == root or root in target.parents
                            for root in state.allowed_output_roots
                        )
                    if not allowed:
                        self._send_json({"ok": False, "error": "Directory not allowed"}, HTTPStatus.FORBIDDEN)
                        return
                    ok = _open_folder_in_os(target)
                    self._send_json({"ok": ok})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


def serve_localhost(host: str = "127.0.0.1", port: int = 8765, force_core: Optional[bool] = None) -> int:
    server = create_server(host=host, port=port, force_core=force_core)
    actual_host, actual_port = server.server_address
    caps = detect_capabilities(force_core=force_core)
    print(f"Image Prep localhost web running at http://{actual_host}:{actual_port}", flush=True)
    print(f"Engine: {caps.tier_label}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
