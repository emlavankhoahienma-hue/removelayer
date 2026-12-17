"""Verify Python v5 vs JS (docs/engine.js) v5 parity on user image + held-out hard cases."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from image_prep.corner_mark_cleaner import detect_and_remove_corner_mark

OUT_DIR = Path(r"C:\Users\admin\.gemini\antigravity\brain\4721b92f-230b-4974-a560-0c6aa309b5bb\v5_verification")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ENGINE_JS = (REPO_ROOT / "docs" / "engine.js").as_posix()

NODE_SCRIPT = r"""
import fs from 'fs';
import { pathToFileURL } from 'url';
const [enginePath, inPath, outPath, wStr, hStr] = process.argv.slice(1);
const mod = await import(pathToFileURL(enginePath).href);
const buf = fs.readFileSync(inPath);
const rgba = new Uint8ClampedArray(buf.buffer, buf.byteOffset, buf.byteLength);
const t0 = performance.now();
const res = mod.detectAndRemoveCornerMarkInPlace(rgba, Number(wStr), Number(hStr));
const ms = Math.round(performance.now() - t0);
fs.writeFileSync(outPath, Buffer.from(rgba.buffer, rgba.byteOffset, rgba.byteLength));
console.log(JSON.stringify({ ms, res }));
"""


def run_js(im: Image.Image) -> tuple[Image.Image, dict, int]:
    rgba_im = im.convert("RGBA")
    w, h = rgba_im.size
    with tempfile.TemporaryDirectory() as td:
        p_in = Path(td) / "in.rgba"
        p_out = Path(td) / "out.rgba"
        np.asarray(rgba_im, dtype=np.uint8).tofile(p_in)
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", NODE_SCRIPT, ENGINE_JS, str(p_in), str(p_out), str(w), str(h)],
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(proc.stdout.strip().splitlines()[-1])
        arr = np.fromfile(p_out, dtype=np.uint8).reshape((h, w, 4))
        return Image.fromarray(arr, mode="RGBA"), info["res"], int(info["ms"])


def main() -> None:
    p0 = Path(r"C:\Users\admin\Downloads\oo09g1Ov_400x400.jpg_cd4bfb4c.png")
    im0 = Image.open(p0).convert("RGBA")
    w, h = im0.size

    t0 = time.perf_counter()
    out_py, res_py = detect_and_remove_corner_mark(im0)
    py_ms = int(round((time.perf_counter() - t0) * 1000))
    print(f"Python v5 ({py_ms}ms):", res_py.to_dict())

    out_js, res_js, js_ms = run_js(im0)
    print(f"JS v5     ({js_ms}ms):", res_js)

    a_py = np.asarray(out_py, dtype=np.int16)
    a_js = np.asarray(out_js, dtype=np.int16)
    diff = np.abs(a_py - a_js)
    print(f"Parity Py vs JS on oo09: max_diff={int(diff.max())}, mean_diff={float(diff.mean()):.5f}, alpha_diff={int(diff[...,3].max())}")

    x, y, sz, _ = res_js["bbox"]
    pad = 45
    box = (max(0, x - pad), max(0, y - pad), min(w, x + sz + pad), min(h, y + sz + pad))
    c0 = im0.convert("RGB").crop(box)
    c1 = out_py.convert("RGB").crop(box)
    c2 = out_js.convert("RGB").crop(box)
    comp = Image.new("RGB", (c0.width * 3 + 16, c0.height), (24, 24, 24))
    comp.paste(c0, (0, 0))
    comp.paste(c1, (c0.width + 8, 0))
    comp.paste(c2, (c0.width * 2 + 16, 0))
    comp.save(OUT_DIR / "oo09_before_py_js.png")
    out_js.save(OUT_DIR / "oo09_cleaned_v5.png")
    print("Saved visual comparison:", OUT_DIR / "oo09_before_py_js.png")


if __name__ == "__main__":
    main()
