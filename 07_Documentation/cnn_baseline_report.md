# Milestone 2 — 1D-CNN Device-Identification Baseline Report

Run `20261119_m2_cnn` · report written 2026-11-19 · status: **attacker baseline only**

All figures come from the stored result files in
`05_Experiments/results/cnn_baseline/20261119_m2_cnn/` (10 per-seed JSON files per mode plus
`<mode>__summary.json`), rounded to 3 decimals. They were cross-checked against those files when
this report was written. Nothing was re-run or retrained. Results, model weights and processed
data are git-ignored under the PingPong data-sharing agreement. This report contains only
aggregate figures, device-type names and file references.

**Scope statement.** This milestone evaluates a second **attacker** on unprotected traffic. No
LLM, TinyLlama, PPO/RL or obfuscation experiment has been performed, and nothing here measures
privacy protection.

---

## 1. Executive summary

A mask-aware 1D-CNN reads the first 256 packets of a traffic window (inter-arrival time, size,
direction) and identifies the device. It was run with five fixed seeds in the same two
evaluation modes and on the same rows as the Random Forest (RF) baseline
(`rf_baseline_report.md`).

| Mode | Classes | Window kind | Test n | CNN accuracy (mean ± sd, 5 seeds) | CNN macro-F1 | CNN weighted-F1 | RF acc / macro / weighted (1 seed) |
|---|---:|---|---:|---|---|---|---|
| A. Within-session | 11 | event | 278 | 0.956 ± 0.012 | 0.944 ± 0.015 | 0.955 ± 0.012 | 0.975 / 0.967 / 0.974 |
| A. Within-session | 11 | no-scripted-event | 214 | 0.895 ± 0.005 | 0.887 ± 0.006 | 0.890 ± 0.006 | 0.916 / 0.911 / 0.913 |
| B. Remote-phone holdout | 5 | event | 600 | 0.947 ± 0.058 | 0.935 ± 0.070 | 0.946 ± 0.058 | 1.000 / 1.000 / 1.000 |
| B. Remote-phone holdout | 5 | no-scripted-event | 499 | 0.943 ± 0.049 | 0.940 ± 0.053 | 0.940 ± 0.052 | 0.890 / 0.881 / 0.881 |

sd = sample standard deviation over the five seeds (ddof = 1).

* **Within-session:** every CNN seed scored below the single RF run on both window kinds.
* **Remote holdout:** results vary strongly by seed (event accuracy 0.855–0.997;
  no-scripted-event 0.890–0.990). The CNN mean is below the RF on event windows and above it
  on no-scripted-event windows.
* **Remote epoch selection was not informative:** local validation macro-F1 reached 1.000 for
  every seed after 5–10 epochs (§7).
* **Comparisons are descriptive.** The RF has one seed and the CNN five. No confidence
  intervals or significance tests were computed, and none of these numbers establishes that
  one attacker is better in general.

## 2. Research objective

Milestone 2 adds a sequence-based attacker to the unprotected baseline of Milestone 1 (D11:
device identification). Later milestones must measure attackers on obfuscated traffic against
these baselines. Decisions used here: D22 (CPU PyTorch 2.5.1), D23 (remote-holdout validation),
D24 (five seeds), D25 (normalisation inside the pipeline), recorded in
`00_Project_Management/research_decisions.md`.

## 3. Data, splits and evaluation protocols

Frozen Milestone 1 datasets, unchanged (window `[t − 1 s, t + 30 s)`, sequence length 256, no
truncated sequences). Rows are selected with the RF function
`attackers.random_forest.select_rows`: verified device mappings only, one window kind per model,
windows with zero device packets excluded. The class list and its order are identical to the
stored RF results (checked for all 20 runs).

### A. Within-session (`02_Datasets/processed/pingpong_m1`)
* 11 classes; frozen temporal-blocked split within each capture (60/20/20 by event order,
  1-event guard band).
* Rows: event train 826 / val 266 / test 278; no-scripted-event train 665 / val 214 /
  test 214.
* Protocol: train on train, early stopping on val, restore the best epoch, then evaluate val
  and test once.

### B. Remote-phone holdout (`02_Datasets/processed/pingpong_m1_remote_holdout`)
* 5 classes (amazon-plug, dlink-plug, rachio-sprinkler, ring-alarm, tplink-plug). Training
  uses local-phone captures (Nov 2018 – Apr 2019); test uses remote-phone captures (Dec 2019).
* The frozen dataset has no validation split. Decision D23 adds a two-stage protocol:
  1. **Epoch selection (local only).** Local rows are split by event order within each local
     capture, with the same 60/20/20 + guard rule (`sequence_data.local_validation_split`;
     the frozen split column is not modified). The model trains on the "train" part with
     early stopping on the "val" part.
     Rows: event 354 / 114; no-scripted-event 297 / 95. All 5 classes are present in both.
  2. **Final model.** The model is re-initialised with the same seed and trained on **all**
     eligible local rows (event 600, no-scripted-event 498) for exactly the selected number of
     epochs. The remote test rows (event 600, no-scripted-event 499) are then evaluated once.
* Remote rows are never used for training, validation, normalisation or epoch selection.
  Unit tests confirm this, and an independent inspection after the run did too: all training
  and validation rows are local-phone, normalisation recomputes from the claimed local rows,
  and the final-stage first-epoch loss (≈ 1.57) is that of a fresh 5-class model.

## 4. Input representation, masking and normalisation

Input tensor `(windows, 4, 256)`, built only from `sequence_X` and `sequence_mask`. No
identifier, capture, timestamp, scenario or split array enters it.

| Channel | Content | Normalisation |
|---|---|---|
| 0 | `log1p(iat_ms)` (gap to previous packet; the first packet's gap is measured from the window start) | standardised |
| 1 | `size / 1514` (captured frame length) | standardised |
| 2 | direction, +1 outbound / −1 inbound | none |
| 3 | mask, 1 real packet / 0 padding | none |

* Standardisation statistics are fitted **inside the pipeline** on real packet positions of
  the exact training rows of each run (D25). The stored `scalers.npz` files are not used.
* Padded positions are exactly 0 in every channel. The model multiplies its input by the mask,
  so values at padded positions cannot influence the output (tested).

## 5. Architecture and training configuration

`attackers/cnn1d.py` (`MaskedCNN1D`), configuration `05_Experiments/configs/cnn_baseline.yaml`:

* Conv1d 4→32 (kernel 5) → ReLU → re-mask; Conv1d 32→64 (kernel 5) → ReLU → re-mask; Conv1d 64→64
  (kernel 3) → ReLU → re-mask.
* Masked mean pooling and masked max pooling over real positions only (128 values). Empty
  windows would pool to zero; they are excluded by the protocol.
* Dropout 0.3 → Linear 128→64 → ReLU → Linear 64→classes. No BatchNorm.
  32,299 parameters (11 classes) / 31,909 (5 classes).
* Balanced cross-entropy (class weight n / (k · count), the RF's rule), Adam with learning
  rate 0.001 and weight decay 0.0001, batch size 64, at most 200 epochs.
* Early stopping on validation macro-F1, patience 20. Ties keep the earlier epoch.
* Hyperparameters were fixed in advance, with no search.
* Seeds 42, 43, 44, 45, 46. One torch thread, `torch.use_deterministic_algorithms(True)`.

## 6. Results

Per-seed figures are acc / macro-F1 / weighted-F1. "Selected epoch" is the early-stopping best
epoch (mode A) or the epoch count chosen on local validation (mode B). "Epochs run" is the
length of the early-stopping run. All 20 runs stopped early. No NaN or infinite values occurred.

### 6.1 Mode A — within-session, event (11 classes)

| Seed | val (n=266) | test (n=278) | Selected epoch | Epochs run |
|---|---|---|---:|---:|
| 42 | 0.996 / 0.995 / 0.996 | 0.964 / 0.954 / 0.964 | 65 | 85 |
| 43 | 0.992 / 0.990 / 0.992 | 0.971 / 0.963 / 0.971 | 64 | 84 |
| 44 | 0.992 / 0.990 / 0.992 | 0.946 / 0.930 / 0.945 | 58 | 78 |
| 45 | 0.985 / 0.981 / 0.985 | 0.957 / 0.945 / 0.956 | 34 | 54 |
| 46 | 0.992 / 0.990 / 0.992 | 0.942 / 0.926 / 0.942 | 66 | 86 |
| **mean ± sd** | 0.992 ± 0.004 / 0.989 ± 0.005 / 0.992 ± 0.004 | **0.956 ± 0.012 / 0.944 ± 0.015 / 0.955 ± 0.012** | | |
| RF (seed 42) | 0.996 / 0.995 / 0.996 | 0.975 / 0.967 / 0.974 | | |

| Device | Precision | Recall | F1 (mean ± sd) | Support | RF F1 |
|---|---:|---:|---:|---:|---:|
| amazon-plug | 0.953 | 1.000 | 0.976 ± 0.017 | 20 | 0.889 |
| blossom-sprinkler | 1.000 | 1.000 | 1.000 ± 0.000 | 38 | 1.000 |
| dlink-plug | 1.000 | 0.970 | 0.985 ± 0.014 | 20 | 1.000 |
| dlink-siren | 0.962 | 1.000 | 0.980 ± 0.011 | 20 | 1.000 |
| rachio-sprinkler | 1.000 | 1.000 | 1.000 ± 0.000 | 40 | 1.000 |
| ring-alarm | 1.000 | 1.000 | 1.000 ± 0.000 | 20 | 1.000 |
| sengled-bulb | 1.000 | 1.000 | 1.000 ± 0.000 | 40 | 1.000 |
| tplink-bulb | 1.000 | 1.000 | 1.000 ± 0.000 | 20 | 0.952 |
| tplink-plug | 1.000 | 1.000 | 1.000 ± 0.000 | 20 | 1.000 |
| wemo-insight-plug | 0.754 | 0.720 | 0.731 ± 0.081 | 20 | 0.974 |
| wemo-plug | 0.725 | 0.700 | 0.708 ± 0.065 | 20 | 0.824 |

Precision and recall are seed means.

### 6.2 Mode A — within-session, no-scripted-event (11 classes)

| Seed | val (n=214) | test (n=214) | Selected epoch | Epochs run |
|---|---|---|---:|---:|
| 42 | 0.944 / 0.935 / 0.942 | 0.893 / 0.885 / 0.886 | 27 | 47 |
| 43 | 0.958 / 0.956 / 0.956 | 0.888 / 0.880 / 0.882 | 30 | 50 |
| 44 | 0.958 / 0.956 / 0.957 | 0.902 / 0.896 / 0.897 | 42 | 62 |
| 45 | 0.963 / 0.962 / 0.962 | 0.897 / 0.883 / 0.892 | 49 | 69 |
| 46 | 0.949 / 0.945 / 0.945 | 0.897 / 0.891 / 0.892 | 28 | 48 |
| **mean ± sd** | 0.954 ± 0.008 / 0.951 ± 0.011 / 0.953 ± 0.009 | **0.895 ± 0.005 / 0.887 ± 0.006 / 0.890 ± 0.006** | | |
| RF (seed 42) | 0.925 / 0.923 / 0.924 | 0.916 / 0.911 / 0.913 | | |

| Device | Precision | Recall | F1 (mean ± sd) | Support | RF F1 |
|---|---:|---:|---:|---:|---:|
| amazon-plug | 0.989 | 0.947 | 0.968 ± 0.011 | 19 | 1.000 |
| blossom-sprinkler | 0.960 | 1.000 | 0.978 ± 0.050 | **4** | 1.000 |
| dlink-plug | 1.000 | 0.947 | 0.973 ± 0.000 | 19 | 0.974 |
| dlink-siren | 0.923 | 1.000 | 0.960 ± 0.013 | 19 | 1.000 |
| rachio-sprinkler | 1.000 | 0.990 | 0.995 ± 0.011 | 20 | 0.947 |
| ring-alarm | 1.000 | 1.000 | 1.000 ± 0.000 | 19 | 1.000 |
| sengled-bulb | 0.974 | 1.000 | 0.987 ± 0.000 | 38 | 1.000 |
| tplink-bulb | 0.704 | 1.000 | 0.826 ± 0.000 | 19 | 0.826 |
| tplink-plug | 1.000 | 1.000 | 1.000 ± 0.000 | 19 | 1.000 |
| wemo-insight-plug | 0.824 | 0.442 | 0.575 ± 0.033 | 19 | 0.743 |
| wemo-plug | 0.495 | 0.495 | 0.495 ± 0.024 | 19 | 0.529 |

### 6.3 Mode B — remote-phone holdout, event (5 classes)

| Seed | local select-val (n=114) | remote test (n=600) | Selected epochs | Epochs run (selection) |
|---|---|---|---:|---:|
| 42 | 1.000 / 1.000 / 1.000 | 0.855 / 0.825 / 0.855 | 5 | 25 |
| 43 | 1.000 / 1.000 / 1.000 | 0.942 / 0.929 / 0.941 | 6 | 26 |
| 44 | 1.000 / 1.000 / 1.000 | 0.997 / 0.996 / 0.997 | 5 | 25 |
| 45 | 1.000 / 1.000 / 1.000 | 0.997 / 0.996 / 0.997 | 6 | 26 |
| 46 | 1.000 / 1.000 / 1.000 | 0.943 / 0.930 / 0.942 | 6 | 26 |
| **mean ± sd** | 1.000 ± 0.000 (all metrics) | **0.947 ± 0.058 / 0.935 ± 0.070 / 0.946 ± 0.058** | | |
| RF (seed 42) | — | 1.000 / 1.000 / 1.000 | | |

| Device | Precision | Recall | F1 (mean ± sd) | Support | RF F1 |
|---|---:|---:|---:|---:|---:|
| amazon-plug | 0.812 | 1.000 | 0.887 ± 0.120 | 100 | 1.000 |
| dlink-plug | 0.984 | 0.878 | 0.922 ± 0.097 | 100 | 1.000 |
| rachio-sprinkler | 1.000 | 1.000 | 1.000 ± 0.000 | 200 | 1.000 |
| ring-alarm | 1.000 | 0.974 | 0.987 ± 0.009 | 100 | 1.000 |
| tplink-plug | 0.986 | 0.828 | 0.881 ± 0.163 | 100 | 1.000 |

### 6.4 Mode B — remote-phone holdout, no-scripted-event (5 classes)

| Seed | local select-val (n=95) | remote test (n=499) | Selected epochs | Epochs run (selection) |
|---|---|---|---:|---:|
| 42 | 1.000 / 1.000 / 1.000 | 0.956 / 0.955 / 0.956 | 9 | 29 |
| 43 | 1.000 / 1.000 / 1.000 | 0.986 / 0.986 / 0.986 | 9 | 29 |
| 44 | 1.000 / 1.000 / 1.000 | 0.892 / 0.887 / 0.888 | 7 | 27 |
| 45 | 1.000 / 1.000 / 1.000 | 0.890 / 0.882 / 0.883 | 9 | 29 |
| 46 | 1.000 / 1.000 / 1.000 | 0.990 / 0.990 / 0.990 | 10 | 30 |
| **mean ± sd** | 1.000 ± 0.000 (all metrics) | **0.943 ± 0.049 / 0.940 ± 0.053 / 0.940 ± 0.052** | | |
| RF (seed 42) | — | 0.890 / 0.881 / 0.881 | | |

| Device | Precision | Recall | F1 (mean ± sd) | Support | RF F1 |
|---|---:|---:|---:|---:|---:|
| amazon-plug | 0.961 | 0.984 | 0.972 ± 0.009 | 99 | 1.000 |
| dlink-plug | 0.969 | 1.000 | 0.983 ± 0.037 | 99 | 1.000 |
| rachio-sprinkler | 1.000 | 0.961 | 0.980 ± 0.000 | 103 | 0.995 |
| ring-alarm | 0.857 | 1.000 | 0.915 ± 0.108 | 99 | 0.783 |
| tplink-plug | 1.000 | 0.768 | 0.850 ± 0.166 | 99 | 0.625 |

### 6.5 Confusion matrices

Every per-seed test confusion matrix is stored in the `metrics.test.confusion_matrix` field of
`<mode>__<kind>__seed<k>.json` (rows = true class, columns = predicted, in the class order
listed in `labels`). The matrices below are summed over the five seeds.

Mode A (order: amazon-plug, blossom-sprinkler, dlink-plug, dlink-siren, rachio-sprinkler,
ring-alarm, sengled-bulb, tplink-bulb, tplink-plug, wemo-insight-plug, wemo-plug); only
non-zero off-diagonal cells are listed:

| Mode A | Misclassifications summed over 5 seeds (true → predicted: count) |
|---|---|
| event | wemo-insight-plug → wemo-plug: 28; wemo-plug → wemo-insight-plug: 24; wemo-plug → amazon-plug: 5; dlink-plug → dlink-siren: 3; wemo-plug → dlink-siren: 1 |
| no-scripted-event | wemo-insight-plug → wemo-plug: 48; wemo-plug → tplink-bulb: 35; wemo-plug → wemo-insight-plug: 9; amazon-plug → sengled-bulb: 5; dlink-plug → dlink-siren: 5; wemo-insight-plug → tplink-bulb: 5; wemo-plug → dlink-siren: 3; rachio-sprinkler → amazon-plug: 1; wemo-plug → blossom-sprinkler: 1 |

Mode B per seed (order: amazon-plug, dlink-plug, rachio-sprinkler, ring-alarm, tplink-plug):

| Seed | Event | No-scripted-event |
|---|---|---|
| 42 | `[[100,0,0,0,0],[28,72,0,0,0],[0,0,200,0,0],[1,3,0,96,0],[55,0,0,0,45]]` | `[[99,0,0,0,0],[0,99,0,0,0],[4,0,99,0,0],[0,0,0,99,0],[0,18,0,0,81]]` |
| 43 | `[[100,0,0,0,0],[0,100,0,0,0],[0,0,200,0,0],[0,4,0,95,1],[30,0,0,0,70]]` | `[[96,0,0,3,0],[0,99,0,0,0],[4,0,99,0,0],[0,0,0,99,0],[0,0,0,0,99]]` |
| 44 | `[[100,0,0,0,0],[0,99,0,0,1],[0,0,200,0,0],[0,0,0,99,1],[0,0,0,0,100]]` | `[[95,0,0,4,0],[0,99,0,0,0],[4,0,99,0,0],[0,0,0,99,0],[0,0,0,46,53]]` |
| 45 | `[[100,0,0,0,0],[0,100,0,0,0],[0,0,200,0,0],[1,0,0,99,0],[1,0,0,0,99]]` | `[[99,0,0,0,0],[0,99,0,0,0],[4,0,99,0,0],[0,0,0,99,0],[0,0,0,51,48]]` |
| 46 | `[[100,0,0,0,0],[29,68,0,0,3],[0,0,200,0,0],[1,0,0,98,1],[0,0,0,0,100]]` | `[[98,0,0,1,0],[0,99,0,0,0],[4,0,99,0,0],[0,0,0,99,0],[0,0,0,0,99]]` |

## 7. Validation saturation in the remote holdout

* For **every seed and both window kinds**, local validation macro-F1 reached **1.000**, and
  the first epoch reaching it was selected. Ties keep the earlier epoch, and training stopped
  20 epochs later.
* Selected epoch counts were therefore short: **5–6 (event)** and **7–10
  (no-scripted-event)**. The within-session runs selected epochs 27–66.
* The final models' training loss after the selected epochs was 0.036–0.200, compared with
  0.002–0.015 at the end of the selection runs.
* Remote test performance **varied substantially across seeds**: event accuracy 0.855–0.997
  (sd 0.058), no-scripted-event 0.890–0.990 (sd 0.049). Seeds with identical local
  validation scores produced very different remote results.

Interpretation, limited to what the data shows: the local validation part (in-session data
from the training captures) does **not discriminate** between candidate epochs or seeds once
it saturates. Epoch selection under D23 therefore carries little information about
cross-session performance. This is an observed weakness of the selection signal. It is
**not** evidence for any particular cause of the seed variance; candidates such as short
training, initialisation or the distribution shift were not tested. Any change to the
selection rule would be a new protocol decision.

## 8. Error analysis

* **WeMo plugs, within-session.** Most mode A errors are between the two WeMo plugs
  (event: 28 + 24 over five seeds; no-scripted-event: 48 + 9). In no-scripted-event windows,
  wemo-plug is also often classified as tplink-bulb (7 per seed, 35 in total). The RF made
  this tplink-bulb confusion with the same count (7). The CNN's WeMo F1 is below the RF's in
  both window kinds. The RF report noted that wemo-plug recall was lower on test than on
  validation. Behaviour changing within the capture would be consistent with this but was not
  tested.
* **Remote event.** tplink-plug → amazon-plug (55 in seed 42, 30 in seed 43) and dlink-plug →
  amazon-plug (28 in seed 42, 29 in seed 46). Seeds 44 and 45 made at most 1 error per
  class. The RF had no event errors on this test set.
* **Remote no-scripted-event, TP-Link / Ring.** tplink-plug → ring-alarm in seeds 44 (46 of
  99) and 45 (51 of 99). That is the same confusion the RF made (54 of 99). The other three
  seeds made none. rachio-sprinkler → amazon-plug occurs 4 times in every seed, and
  tplink-plug → dlink-plug 18 times in seed 42.
* **Feature attribution** was not computed for the CNN. No statement is made about which
  packet patterns drive the errors.

## 9. Limitations and threats to validity

1. **Within-session ≠ generalisation.** Mode A trains and tests on time-separated parts of the
   same capture per device. Validation is also in-session and was used for early stopping, so
   CNN validation scores are optimistic. The val→test drop is larger for the CNN than for the
   RF (event 0.992 → 0.956 vs 0.996 → 0.975).
2. **Mode B confounds changes.** Recording session, time period (7–13 months later),
   triggering method (remote phone via the cloud) and class count (5 vs 11) change together.
   Their effects cannot be isolated, and good remote results are not proof of generalisation.
3. **Seed variance and small supports.** Five seeds give one sample sd per metric. No
   confidence intervals or significance tests were computed. Per-class test supports are
   4–40 windows (mode A) and 99–200 (mode B). Blossom-sprinkler has only 4 no-scripted-event
   test windows.
4. **RF comparison.** The RF has one seed (42), so its variance is unknown. Every CNN–RF
   difference here is descriptive.
5. **Validation saturation (§7).** Epoch selection in mode B is weakly informative. The
   reported mode B CNN results depend on it.
6. **Sengled wired interface.** sengled-bulb is the only device captured on the wired `eth1`
   interface. Its near-perfect scores in mode A (event F1 1.000, no-scripted-event 0.987) may
   partly reflect interface artefacts.
7. **Empty-window exclusion** follows the frozen protocol (as for the RF). Results describe an
   attacker that only labels windows containing device traffic.
8. **Trigger-aligned windows.** Windows are anchored at logged trigger times. The first
   packet's gap encodes the response delay relative to the trigger, which a real passive
   attacker would not know. The RF shares this property through `first_pkt_offset`.
9. **Determinism scope.** Results are reproducible for the same torch version (2.5.1+cpu),
   thread count (1) and platform. Training time per seed was not recorded by the runner.
10. **Not yet done:** an optional Transformer attacker, IFTTT holdout, a multi-seed RF, and any
    defence. **No LLM, PPO/RL or obfuscation experiment has been performed.**

## 10. Reproducibility

| Item | Value |
|---|---|
| Run ID | `20261119_m2_cnn` (within-session run completed 2026-11-18 20:07 UTC, wall time 7 min 49 s; remote holdout completed 2026-11-19 04:18 UTC, wall time 3 min 57 s) |
| Commands | `.venv\Scripts\python.exe 04_Implementation\run_cnn_baseline.py --mode within_session --run-id 20261119_m2_cnn` and `--mode remote_holdout` |
| Environment | Python 3.10.11, NumPy 2.2.6, torch 2.5.1+cpu (CPU wheel index), scikit-learn 1.7.2; 1 torch thread; deterministic algorithms; platform `Windows-10-10.0.26300-SP0` |
| Seeds | 42, 43, 44, 45, 46 |
| Config | `05_Experiments/configs/cnn_baseline.yaml`, SHA-256 `9638eca767fac92878988773f0a9f4823355c83a1c607983ec5432fe8a57eff0` |
| Code | `run_cnn_baseline.py` `3fec918846254cabdc353ea16ff9f42678316891a05c818783cd2a29a3fcd889`; `attackers/cnn1d.py` `ee1e847c83d0dddf686b459d85c1325a027f3a4bc26580fe380290a9f43df31f`; `attackers/sequence_data.py` `fd70f1b24fda66cadc7de1094f4d706c8adfcb3b910454f99e6f84894ede1992` |
| Datasets | `pingpong_m1/windows.npz` `052d033c4e4332bc…`; `pingpong_m1_remote_holdout/windows.npz` `389e5dc2454a97cb…` (full hashes in each result JSON and in `rf_baseline_report.md`) |
| Results | `05_Experiments/results/cnn_baseline/20261119_m2_cnn/{within_session,remote_holdout}__{event,background}__seed{42..46}.json`, `{mode}__summary.json` |
| Models | `05_Experiments/checkpoints/cnn_baseline/20261119_m2_cnn/*.pt` (SHA-256 recorded in each result JSON) |
| Git | commit `df862c8`, `dirty: true` (implementation uncommitted; the file hashes above identify the code) |

Verification performed after the runs: re-inference with every saved model reproduced the
recorded test metrics exactly; the model and dataset hashes match their records; the summary
files agree with the per-seed files. Same seed, data and environment give identical weights
(test `test_same_seed_is_deterministic` in `tests/test_cnn_baseline.py`, synthetic data).

## 11. Conclusion

A compact mask-aware 1D-CNN identifies devices from unprotected packet sequences with high
accuracy, but:
* **Within-session**, it was consistently slightly below the single-seed RF on these rows
  (event test accuracy 0.956 ± 0.012 vs 0.975).
* **On the remote-phone holdout**, its results depend strongly on the seed (event
  0.947 ± 0.058; no-scripted-event 0.943 ± 0.049), and the local-only epoch selection
  saturated and could not discriminate between runs.

These numbers extend the unprotected attacker baseline. They are not evidence of cross-session
generalisation, of privacy protection, or of any benefit from LLM context. Neither the CNN nor
the RF has been evaluated against any defence.
