# Data handling

## Dataset source and preprocessing

- **Source:** PingPong IoT dataset (UCI). See `references.md` [1] and `07_Documentation/dataset_report.md`.
- **Raw PCAPs:** `02_Datasets/raw/` (git-ignored). Never modified, and **not copied into `paper_assets/`**.
- **Processed build:** `02_Datasets/processed/pingpong_m1/`, containing `windows.npz`, `manifest.json` and `device_traces/`. Built by `04_Implementation/run_traffic_pipeline.py` (M1).
- **Window construction:**
  - window `[t − 1 s, t + 30 s)` around each scripted event, plus matched no-scripted-event windows;
  - 17 captures, 3,383 windows;
  - 256-packet sequences;
  - 39 summary features;
  - zero-packet windows excluded.

## Split protocols

- **Within-session:** contiguous time blocks inside every capture, train / val / test = 60 / 20 / 20, with a one-event guard.
- **Remote holdout** (M1–M4 only): train on local-phone captures, test on 6 remote-phone captures.
- **RL environment blocks** (M5 onwards): `rl/data.build_blocks` builds only `train` and `val` blocks, and raises an error for any other split.

## Use of test data (preserve this distinction exactly)

| Phase | Test data |
|---|---|
| M1–M2 | Evaluated on test (baselines), as approved |
| **M3–M4** | **Used**: transformed and evaluated on test, as approved |
| **M5 onwards** (Gate 3/4, M6, CC-PPO, v2, adaptive RF) | **Test portions were read from shared files but never used, transformed or evaluated** |

**Why "read".** `load_setup` reads `windows.npz` and the device-trace files, which also contain test-period rows and packets, and then keeps only the training and validation blocks.

**Earlier wording.** The M5-extension and M6 reports used to say "test data never / not loaded". That wording was inaccurate and was corrected on 2026-11-29.

**Adaptive-RF split guard.** The adaptive-RF experiment reads split labels and window timestamps, *only* to prove that every block, packet span and reward window lies inside its own split and is disjoint from every other split. Its result is in `05_Experiments/results/cc_adaptive_rf/20261129_arf_full/split_guard.json`:
- 14 training and 14 validation blocks;
- 0 overlap;
- 0 test rows used.

**No final test evaluation** of any RL policy was performed. A test evaluation would require separate approval after the design freeze.

## What is not in `paper_assets/`

The following stay in their original git-ignored locations and are referenced by path only:
- raw PCAPs and processed datasets;
- checkpoints;
- model files (`03_Models/`);
- experiment outputs (`05_Experiments/results/`);
- logs.
