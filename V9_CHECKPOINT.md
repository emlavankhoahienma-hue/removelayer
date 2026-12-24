# RemoveLayer v9 Progress Checkpoint (Phase 1 Deployed as `?v=19`)

## Phase 1 Completed & Synced (Python `image_prep/corner_mark_cleaner.py` + Browser `docs/corner_v8.js`)
1. **Dual-Shape SDF (`SDF_48` + Native D4-Symmetric `UNIT_96` / `SDF_96`):**
   - Calibrated 8-fold D4-symmetric `UNIT_96` octant (`1,176 B` raw / `208` chars zlib+b64) from `75271008` + `6594c47b` (`rim_E` dropped 5.4x–5.6x on native `lg_96_m64` images; `e7ce98fd` held-out locked cleanly at exact `sz=96.0` without drifting to `95.4` or leaving tip outlines; `8sji8d` `4k_96_m192` keeps `SDF_48` automatically).
   - Fast exact 2-pass Felzenszwalb-Huttenlocher 2D EDT (`max_abs_diff = 0.0000000` vs brute-force).
2. **Solver Physics Fixes (`_solve_joint_alpha_and_color` & `_hp_rms_plane`):**
   - Fixed exposure-boosted `W > 255` guard so it only fires when `best_dir_loss > 0.20` (fixed `e7ce_jpg82` collapsing to fake `k=0.305, W=262`; now solves `k=0.49, W=255`).
   - Replaced raw L2 `_hp_rms_plane` with robust MAD-capped RMS so an isolated crossing background edge no longer inflates `k_tex` (fixed `wxgii4` solving fake `k=0.756, W=239.8` -> now exact `k=0.50, W=255` across all 4 variants).
3. **Tier 1.5 Dedicated Bottom-Right ROI Multiscale Scan (`_scan_br_corner_multiscale`):**
   - Huber-clipped gradients (`cap = 28.0`) in both Tier 1.5 and Tier 2 prevent crossing cartoon/object borders from crushing star NCC and prevent upper-page text/leaves from starving out cropped/resized bottom-right marks.
4. **Quadrant Symmetry & Gate 3 Neural Handoff:**
   - Fixed `_quad_symmetry_signed_ok` so bright-background quadrants that already correlate strongly (`>= 0.25`) are not discarded (`bg < 251.5 || aligned >= 0.25`).
   - Added Gate 3 `neural_er_rescue` handing textured/split-edge non-canonical marks with strong directional cancellation (`drop >= 0.44, |ncc_a| <= 0.18, w_spread <= 45`) to `StarNet-32` (`p >= 0.72` BR ROI / `>= 0.86` global).

## Verified Results (Phase 1)
- **Locked 100-case Adversarial Held-Out (`tests/benchmark_v8_adversarial.py`):** `95 / 100` (`0 / 35 FP` on clean images: `10/10` synth neg, `25/25` real neg, `17/17` real Gemini held-out).
- **40-variant Real Downloads Stress Test (`orig`, `jpg82`, `crop18`, `rs70` across 10 real Gemini images):** `30 / 40` (`75271008`, `6594c47b`, `3a772af5`, `wxgii4` all `4/4`; `e7ce98fd` `orig` + `jpg82` fixed).

## Phase 2 TODO (Resume Here Next Session)
1. **Retrain `StarNet-32 v2` (`tools/train_starnet.py`) — Strictly Zero Data Leakage:**
   - Add `shape_id = 1` (`SDF_96`, sizes `48..96`), synthetic `"cartoon_split"` (bright cream/white + bold cartoon border), post-composite Lanczos resize (`0.65..1.25x`) + JPEG Q72–Q92, low-SNR `254-on-255`, and Tier 1.5 + Tier 2 mined hard negatives (`4.0x` FP penalty).
   - Fixes low v1 confidence on `e7ce_crop18` (`p_nn=0.432`), `e7ce_rs70` (`p_nn=0.594`), `frjbgz_crop18` (`p_nn=0.558`), `b4xkxo` (`p_nn=0.569`).
2. **Fix Remaining 4 Specific Failure Modes from Forensic Trace:**
   - `8sji8d_j82`: failed `_check_4_notch_concavity` (`conc=False`, despite `ncc=0.80->-0.21, p_nn=0.974`) because dark top vs bright bottom split background raised `notch_step` relative to median `bg_med` -> make concavity compare each notch against its local outer neighbor instead of global median!
   - `frjbgz_crop18`, `frjbgz_rs70`, `aziq5o_crop18`: `verify(NN)=PASS` at true box, but Tier 1.5 missed peak (`BR_near=[]`) -> inspect why `48px`/`34px` star fell below Tier 1.5 top-8 on busy foliage/portraits (likely pre-filter or `pyr=2` sparse points).
   - `e7ce_rs70`: `67px` star missed in Tier 1.5 top-8 (`BR_near` picked `34px`/`26px` instead of `68px`) -> check scale scoring / unclipped-white weighting inside Tier 1.5.
   - `uym683_crop18` / `uym683_rs70`: white-paper ink-floor mark missed `_detect_highkey_ink_mark` non-canonical scan -> widen/tune non-canonical `doc` ink-lift scan for cropped/resized white documents.
3. **Final Verification:** Re-run full 40-variant real stress suite, `benchmark_v8_adversarial.py`, `benchmark_v5_hard_cases.py --split heldout`, `verify_v8_parity.py`, `verify_acceptance.py`, and Playwright live browser E2E, then deploy `?v=20`.
