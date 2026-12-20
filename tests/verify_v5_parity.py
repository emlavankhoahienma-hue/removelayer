"""Verify Python v6 vs JS (docs/engine.js) v6 full-image watermark parity + speed + 0 FP."""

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
from tests.benchmark_v5_hard_cases import make_synthetic_scene, stamp_watermark

OUT_DIR = Path(r"C:\Users\admin\.gemini\antigravity\brain\4721b92f-230b-4974-a560-0c6aa309b5bb\v6_verification")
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
    bg = make_synthetic_scene(1280, 960, seed=888, style="dark_forest")
    cases = [
        ("top_left_arb", [(85, 72, 54.0)]),
        ("dead_center_72", [(604, 444, 72.0)]),
        ("two_mark_collage", [(110, 120, 48.0), (1120, 810, 56.0)]),
        ("clean_full_check", []),
    ]
    for name, marks in cases:
        arr = bg.copy()
        for x, y, sz in marks:
            arr, _ = stamp_watermark(arr, x, y, size=sz)
        im = Image.fromarray(arr)
        t0 = time.perf_counter()
        out_p, rp = detect_and_remove_corner_mark(im)
        mp = int((time.perf_counter() - t0) * 1000)
        out_j, rj, mj = run_js(im)
        diff = int(np.max(np.abs(np.asarray(out_p.convert("RGB"), dtype=np.int16) - np.asarray(out_j.convert("RGB"), dtype=np.int16))))
        print(f"{name:20s} | Py({mp:4d}ms) cnt={rp.removed_count} {list(rp.all_bboxes)} | JS({mj:4d}ms) cnt={rj.get('removed_count')} {rj.get('all_bboxes')} | maxDiff={diff}")

    im_oo = Image.open(r"C:\Users\admin\Downloads\oo09g1Ov_400x400.jpg_cd4bfb4c.png").convert("RGBA")
    for tag, img_t in [
        ("oo09_orig", im_oo),
        ("oo09_flipped_bl", im_oo.transpose(Image.Transpose.FLIP_LEFT_RIGHT)),
    ]:
        t0 = time.perf_counter()
        out_p, rp = detect_and_remove_corner_mark(img_t)
        mp = int((time.perf_counter() - t0) * 1000)
        out_j, rj, mj = run_js(img_t)
        diff = int(np.max(np.abs(np.asarray(out_p, dtype=np.int16) - np.asarray(out_j, dtype=np.int16))))
        print(f"{tag:20s} | Py({mp:4d}ms) cnt={rp.removed_count} {list(rp.all_bboxes)} | JS({mj:4d}ms) cnt={rj.get('removed_count')} {rj.get('all_bboxes')} | maxDiff={diff}")
        if tag == "oo09_orig":
            out_j2, rj2, mj2 = run_js(out_j)
            print(f"oo09_clean_js_fp     | JS({mj2:4d}ms) removed={rj2.get('removed')} cnt={rj2.get('removed_count')} (MUST BE False)")


if __name__ == "__main__":
    main()
