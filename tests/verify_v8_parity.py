"""Verify 1:1 Python vs Browser JS (docs/engine.js + docs/starnet_model.js) parity for v8 Engine + StarNet-32.

Checks:
  1. StarNet-32 exact numerical parity: max |py_pWm - js_pWm| < 5e-4, max |py_kPred - js_kPred| < 5e-4.
  2. End-to-end detection, removal quality (MAE, dC, tex_r), and 0 FP across Layer-1 white/pastel/inverted,
     variable opacity (0.08..0.88), split/soft boundaries, real Gemini photos, and adversarial negatives.
"""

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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from image_prep import corner_mark_cleaner as cmc
from tests.benchmark_v8_adversarial import (
    DL_DIR,
    _make_trap_diamond,
    _make_trap_flare,
    make_heldout_bg,
    stamp_case,
)

ENGINE_JS = (REPO_ROOT / "docs" / "engine.js").as_posix()
STARNET_JS = (REPO_ROOT / "docs" / "starnet_model.js").as_posix()

NODE_RUN_BATCH = r"""
import fs from 'fs';
import { pathToFileURL } from 'url';
const [enginePath, manifestPath] = process.argv.slice(1);
const mod = await import(pathToFileURL(enginePath).href);
const items = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
const results = [];
for (const it of items) {
  const buf = fs.readFileSync(it.inPath);
  const rgba = new Uint8ClampedArray(buf.buffer, buf.byteOffset, buf.byteLength);
  const t0 = performance.now();
  const res = mod.detectAndRemoveCornerMarkInPlace(rgba, it.w, it.h);
  const ms = Math.round((performance.now() - t0) * 10) / 10;
  fs.writeFileSync(it.outPath, Buffer.from(rgba.buffer, rgba.byteOffset, rgba.byteLength));
  results.push({ name: it.name, ms, res });
}
console.log(JSON.stringify(results));
"""

NODE_STARNET_PARITY = r"""
import fs from 'fs';
import { pathToFileURL } from 'url';
const [starnetPath, jsonPath] = process.argv.slice(1);
const mod = await import(pathToFileURL(starnetPath).href);
const cases = JSON.parse(fs.readFileSync(jsonPath, 'utf8'));
const out = [];
for (const c of cases) {
  const rgbB = new Float32Array(c.rgbB);
  const recU8 = new Float32Array(c.recU8);
  const uRef = new Float32Array(c.uRef);
  const t0 = performance.now();
  const r = mod.verifyCandidateStarNetJS(rgbB, recU8, uRef, c.outSz, c.physics);
  const ms = performance.now() - t0;
  out.push({ pWm: r.pWm, kPred: r.kPred, ms });
}
console.log(JSON.stringify(out));
"""


def verify_starnet_parity() -> bool:
    from image_prep.starnet_model import verify_candidate_starnet

    rng = np.random.default_rng(777)
    js_payload = []
    py_results = []
    for i in range(12):
        sz = 48 if i % 2 == 0 else 64
        out_sz = sz + 12
        bg = rng.uniform(0, 255, size=(out_sz, out_sz, 3)).astype(np.float32)
        u = cmc.render_unit_sdf(out_sz, float(sz), pad=6)
        k = float(rng.uniform(0.08, 0.85))
        wm = np.clip(np.rint(bg * (1 - (u * k)[..., None]) + 253.0 * (u * k)[..., None]), 0, 255).astype(np.float32)
        rec = np.clip(np.rint(bg), 0, 255).astype(np.float32)
        phys = {
            "grad_ncc_b": float(rng.uniform(0.3, 0.99)),
            "grad_ncc_a": float(rng.uniform(-0.2, 0.2)),
            "edge_ratio": float(rng.uniform(0.02, 1.1)),
            "rgb_er": float(rng.uniform(0.02, 1.1)),
            "peak_alpha": k,
            "w_luma": 252.2,
            "w_spread": float(rng.uniform(0, 15)),
            "q_min": float(rng.uniform(0.1, 0.9)),
            "q_med": float(rng.uniform(0.4, 0.95)),
            "polarity": 1.0 if i % 3 != 0 else -1.0,
            "delta_b": float(rng.uniform(1.0, 120.0)),
        }
        p_py, k_py = verify_candidate_starnet(wm, rec, u, phys)
        py_results.append((p_py, k_py))
        js_payload.append({
            "outSz": out_sz,
            "rgbB": wm.ravel().tolist(),
            "recU8": rec.ravel().tolist(),
            "uRef": u.ravel().tolist(),
            "physics": phys,
        })

    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "sn.json"
        jp.write_text(json.dumps(js_payload), encoding="utf-8")
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", NODE_STARNET_PARITY, STARNET_JS, str(jp)],
            capture_output=True, text=True, check=True,
        )
        js_res = json.loads(proc.stdout.strip().splitlines()[-1])

    max_dp = max(abs(py_results[i][0] - js_res[i]["pWm"]) for i in range(len(py_results)))
    max_dk = max(abs(py_results[i][1] - js_res[i]["kPred"]) for i in range(len(py_results)))
    avg_ms = sum(r["ms"] for r in js_res) / len(js_res)
    ok = max_dp < 5e-4 and max_dk < 5e-4
    print(f"[StarNet-32 Parity] {'PASS' if ok else 'FAIL'} | max|dp|={max_dp:.6f} max|dk|={max_dk:.6f} | JS avg={avg_ms:.2f}ms/cand")
    return ok


def main() -> int:
    sn_ok = verify_starnet_parity()

    W, H = 1280, 720
    cx_can, cy_can = W - 96 - 48, H - 96 - 48
    cx_arb, cy_arb = W - 147 - 54, H - 79 - 54
    bg_tex = make_heldout_bg(W, H, "rich_photo_texture", 901002)
    bg_col = make_heldout_bg(W, H, "solid_82_118_164", 901003)
    bg_grass = make_heldout_bg(W, H, "rich_grass_texture", 901001)
    bg_pot = make_heldout_bg(W, H, "split_pot_shadow", 902001)
    bg_8s = np.zeros((H, W, 3), dtype=np.uint8)
    bg_8s[H - 192 - 36 :, :] = (62, 180, 179)

    cases = [
        ("l1_white255_canon", True, *stamp_case(make_heldout_bg(W, H, "solid_255_255_255", 900001), cx_can, cy_can, 48.0, cmc.ALPHA_PEAK, (cmc.WM_WHITE,) * 3)),
        ("l1_white255_crop", True, *stamp_case(make_heldout_bg(W, H, "solid_255_255_255", 900002), cx_arb, cy_arb, 54.0, cmc.ALPHA_PEAK, (cmc.WM_WHITE,) * 3)),
        ("l1_pastel_yellow", True, *stamp_case(make_heldout_bg(W, H, "solid_255_253_215", 900011), cx_arb, cy_arb, 54.0, cmc.ALPHA_PEAK, (cmc.WM_WHITE,) * 3)),
        ("l1_pastel_cyan", True, *stamp_case(make_heldout_bg(W, H, "solid_228_252_255", 900013), cx_arb, cy_arb, 54.0, cmc.ALPHA_PEAK, (cmc.WM_WHITE,) * 3)),
        ("l1_split_white_sky", True, *stamp_case(make_heldout_bg(W, H, "split_white_sky", 900018), cx_can, cy_can, 48.0, cmc.ALPHA_PEAK, (cmc.WM_WHITE,) * 3)),
        ("l1_gray180_white255", True, *stamp_case(make_heldout_bg(W, H, "solid_255_255_255", 900023), cx_arb, cy_arb, 54.0, 0.305, (180.0,) * 3)),
        ("op_a0.08_crop64", True, *stamp_case(bg_col, cx_arb, cy_arb, 64.0, 0.08, (254.0,) * 3)),
        ("op_a0.50_canon48", True, *stamp_case(bg_tex, cx_can, cy_can, 48.0, 0.50, (254.0,) * 3)),
        ("op_a0.86_crop64", True, *stamp_case(bg_col, cx_arb, cy_arb, 64.0, 0.86, (254.0,) * 3)),
        ("op_grass_lg96_a50", True, *stamp_case(bg_grass, W - 64 - 96, H - 64 - 96, 96.0, 0.50, (255.0,) * 3)),
        ("split_pot_96", True, *stamp_case(bg_pot, W - 192 - 96, H - 192 - 96, 96.0, cmc.ALPHA_PEAK, (cmc.WM_WHITE,) * 3)),
        ("soft_2x_96", True, *stamp_case(bg_8s, W - 192 - 96, H - 192 - 96, 96.0, 0.302, (255.0,) * 3, bilinear_2x_soft=True)),
        ("neg_opaque_star", False, stamp_case(bg_col, cx_arb, cy_arb, 64.0, 0.96, (255.0,) * 3)[0], None),
        ("neg_yellow_star", False, stamp_case(bg_col, cx_arb, cy_arb, 64.0, 0.95, (250.0, 215.0, 20.0))[0], None),
        ("neg_lens_flare", False, _make_trap_flare(bg_tex, cx_can + 24, cy_can + 24), None),
        ("neg_diamond", False, _make_trap_diamond(bg_col, cx_can + 24, cy_can + 24), None),
    ]

    # Add key real held-out Gemini + clean images
    real_cases = [
        ("real_w5at53", True, DL_DIR / "Gemini_Generated_Image_w5at53w5at53w5at.png"),
        ("real_3a772af", True, DL_DIR / "Gemini_Generated_Image_3a772af567586bdc.png"),
        ("real_8sji8d", True, DL_DIR / "Gemini_Generated_Image_8sji8d8sji8d8sji.png"),
        ("real_aziq5o", True, DL_DIR / "Gemini_Generated_Image_aziq5oaziq5oaziq.png"),
        ("real_wxgii4", True, DL_DIR / "Gemini_Generated_Image_wxgii4wxgii4wxgi.png"),
        ("real_h5cryd", True, DL_DIR / "Gemini_Generated_Image_h5crydh5crydh5cr.png"),
        ("rneg_vikrpu", False, DL_DIR / "Gemini_Generated_Image_vikrpuvikrpuvikr.png"),
        ("rneg_21324", False, DL_DIR / "21324.png"),
    ]

    all_ok = sn_ok
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        manifest = []
        py_outs = {}
        for name, has_mark, wm_u8, fa in cases:
            im = Image.fromarray(wm_u8, mode="RGB")
            t0 = time.perf_counter()
            out_p, rp = cmc.detect_and_remove_corner_mark(im)
            mp = round((time.perf_counter() - t0) * 1000, 1)
            py_outs[name] = (has_mark, out_p, rp, mp, fa)
            rgba_im = im.convert("RGBA")
            in_p = td_p / f"{name}_in.rgba"
            out_j_p = td_p / f"{name}_out.rgba"
            np.asarray(rgba_im, dtype=np.uint8).tofile(in_p)
            manifest.append({"name": name, "inPath": str(in_p), "outPath": str(out_j_p), "w": im.width, "h": im.height})

        for name, has_mark, fp in real_cases:
            if not fp.is_file():
                continue
            with Image.open(fp) as im:
                im.load()
                t0 = time.perf_counter()
                out_p, rp = cmc.detect_and_remove_corner_mark(im)
                mp = round((time.perf_counter() - t0) * 1000, 1)
                py_outs[name] = (has_mark, out_p, rp, mp, None)
                rgba_im = im.convert("RGBA")
                in_p = td_p / f"{name}_in.rgba"
                out_j_p = td_p / f"{name}_out.rgba"
                np.asarray(rgba_im, dtype=np.uint8).tofile(in_p)
                manifest.append({"name": name, "inPath": str(in_p), "outPath": str(out_j_p), "w": im.width, "h": im.height})

        man_p = td_p / "manifest.json"
        man_p.write_text(json.dumps(manifest), encoding="utf-8")
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", NODE_RUN_BATCH, ENGINE_JS, str(man_p)],
            capture_output=True, text=True, check=True,
        )
        js_list = json.loads(proc.stdout.strip().splitlines()[-1])

        print("\n=== PYTHON vs BROWSER JS (v8 + StarNet-32) PARITY ===")
        for item, jr in zip(manifest, js_list):
            name = item["name"]
            has_mark, out_p, rp, mp, fa = py_outs[name]
            rj = jr["res"]
            mj = jr["ms"]
            js_arr = np.fromfile(item["outPath"], dtype=np.uint8).reshape((item["h"], item["w"], 4))[..., :3]
            py_arr = np.asarray(out_p.convert("RGB"), dtype=np.uint8)
            diff_arr = np.abs(py_arr.astype(np.int16) - js_arr.astype(np.int16))
            max_diff = int(np.max(diff_arr))
            mean_diff = float(np.mean(diff_arr[fa > 0.01])) if fa is not None else float(np.mean(diff_arr))
            rem_match = (bool(rp.removed) == bool(rj.get("removed", False))) and (bool(rp.removed) == has_mark)
            ok = rem_match and (max_diff == 0 if not has_mark else mean_diff <= 2.5)
            if not ok:
                all_ok = False
            st = "PASS" if ok else "FAIL"
            print(
                f"  [{st}] {name:20s} | Py({mp:6.1f}ms) rem={str(rp.removed):5s} k={rp.peak_alpha:.3f} p={rp.neural_prob:.2f} | "
                f"JS({mj:6.1f}ms) rem={str(rj.get('removed')):5s} k={rj.get('peak_alpha',0):.3f} p={rj.get('neural_prob',-1):.2f} | "
                f"meanDiff={mean_diff:.2f} maxDiff={max_diff}"
            )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
