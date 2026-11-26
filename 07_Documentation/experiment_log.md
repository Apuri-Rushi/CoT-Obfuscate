# Experiment Log

Learning experiments so far: the Random Forest device-identification baseline
(EXP-2026-11-18-RF, below), the 1D-CNN baselines, the first NON-ADAPTIVE obfuscation evaluation
(EXP-2026-11-26-OBF) and the Milestone 4 adaptive-attacker evaluation with the validation-only
activity-aware scheduler selection (EXP-2026-11-26-ACTSEL, EXP-2026-11-26-ADAPT). No RL or LLM
experiments have been run.

## EXP-2026-11-26-ACTSEL — activity-aware dummy scheduler selection (validation only), run `20261126_m4_actsel`

* Command: `run_activity_selection.py --run-id 20261126_m4_actsel` (exit 0; log
  `05_Experiments/logs/20261126_m4_actsel.log`). Rule D37; transformation seed 1101, model seed 42.
  Only the train and val roles were transformed (`test_data_used: false` in `selection.json`).
* Reference constant-rate `dummy_medium`: pooled validation-window byte overhead 51.9 %,
  mean validation macro-F1 95.4 % (RF and CNN × event / background × both protocols).
  Budget = 0.5 × 51.9 % = 26.0 %.
* **Result: no candidate qualifies; `selected = null`; threshold not relaxed.** The 8 candidates
  had 31.0–97.4 % overhead (cheapest: λ_max 0.5/s, λ_min 0, W 10 s, k 5 at 31.0 %).
* Every candidate also had a **higher** mean validation macro-F1 (96.5–97.5 %) than the constant-rate
  reference (95.4 %), i.e. on validation data the activity-aware schedules made identification
  easier, not harder, while not halving the overhead.
* Consequence: `dummy_activity` and `combined_activity` (D38) were not evaluated on test data.
* Caveat: remote-holdout validation macro-F1 is saturated (1.0 for most candidates), so the
  selection metric is driven mainly by the within-session protocol.

## EXP-2026-11-26-ADAPT — adaptive vs frozen attackers, multi-seed, run `20261126_m4_adaptive`

**ADAPTIVE ATTACKER EVALUATION (D34–D40).** RF and CNN retrained on obfuscated training traffic
with the Milestone 1/2 pipelines and fixed hyperparameters; train / val / test transformed with
independent role-specific streams; CNN normalisation fitted on transformed training rows.
Frozen = Milestone 2 models (non-adaptive reference). Accuracy and macro-F1 are fingerprinting
performance, not privacy guarantees; simulation only.

* Commands (exit 0 for both; logs `05_Experiments/logs/20261126_m4_adaptive_{within,remote}.log`):
  `run_adaptive_eval.py --run-id 20261126_m4_adaptive --modes within_session --conditions <9>` and
  `... --modes remote_holdout --resume --conditions <9>`, where <9> = original, pad_uniform_medium,
  pad_block_medium, jitter_medium, dummy_low, dummy_medium, dummy_high, combined_medium_uniform,
  combined_medium_block. Report: `make_adaptive_report.py --run-id 20261126_m4_adaptive --selection
  .../20261126_m4_actsel/selection.json`.
* Design T: transformation seeds 1101–1105 × model seed 42 (8 non-identity conditions). Design M:
  transformation seed 1101 × model seeds 42–46 (original, dummy_medium, both combined). 57 cells per
  protocol (114 total), 82 transformation records, each cell = RF + CNN for event and background.
* Integrity: the `original` condition reproduced the Milestone 2 CNN test accuracy and macro-F1
  exactly for all five seeds and the RF (seed 42) exactly, in both protocols and both window kinds
  (runner aborts otherwise). 0 latency-bound violations; no window exceeded 256 packets; at most 5
  real packets left a test window per condition (remote-holdout event, jitter / combined).
* Outputs (git-ignored): `05_Experiments/results/adaptive_obfuscation/20261126_m4_adaptive/`
  (`summary.md`, `summary.json`, `per_class.md`, `plots/`, `cells/`, `transforms/`), CNN checkpoints
  in `05_Experiments/checkpoints/adaptive_obfuscation/20261126_m4_adaptive/`.

Test macro-F1 (%), paired Design M comparison (transformation seed 1101; CNN mean ± sd over model
seeds 42–46; frozen CNN = the five Milestone 2 models on the same transformed test traffic):

| Protocol / windows | Condition | Adaptive RF | Frozen CNN | Adaptive CNN | Window byte ovh (Design T) |
|---|---|---:|---:|---:|---:|
| within / event | original | 96.7 | 94.4 ± 1.5 | 94.4 ± 1.5 | 0 % |
| | dummy_medium | 92.0 ± 0.6 | 46.6 ± 10.1 | 92.3 ± 1.4 | 39.1 % |
| | combined_medium_uniform | 92.7 ± 0.5 | 40.4 ± 6.8 | 92.4 ± 0.7 | 48.7 % |
| within / background | original | 90.9 ± 0.2 | 88.7 ± 0.6 | 88.7 ± 0.6 | 0 % |
| | dummy_medium | 88.2 ± 0.3 | 26.1 ± 1.7 | 84.8 ± 2.3 | 106.1 % |
| | combined_medium_uniform | 87.6 ± 0.3 | 24.0 ± 2.9 | 82.5 ± 3.8 | 115.7 % |
| remote / event | original | 100.0 | 93.5 ± 7.0 | 93.5 ± 7.0 | 0 % |
| | dummy_medium | 100.0 | 79.8 ± 12.8 | 84.8 ± 10.4 | 39.2 % |
| | combined_medium_uniform | 98.0 ± 2.5 | 76.8 ± 14.3 | 81.9 ± 10.8 | 53.7 % |
| remote / background | original | 88.1 | 94.0 ± 5.3 | 94.0 ± 5.3 | 0 % |
| | dummy_medium | 73.3 ± 0.1 | 41.4 ± 4.9 | 71.3 ± 4.7 | 233.1 % |
| | combined_medium_uniform | 73.2 ± 0.1 | 38.5 ± 4.1 | 70.8 ± 4.2 | 254.5 % |

Observations (descriptive; no significance tests):
* **Adaptive attackers recover most of the frozen-attacker loss.** Within-session, retraining
  raises CNN macro-F1 under dummy_medium / combined obfuscation from 22–47 % (frozen, Design M) to
  82–92 %; across all dummy and combined conditions (Design T) the adaptive RF loses only 2.5–5.3
  points (event) and 2.5–3.8 points (background) of macro-F1 relative to original traffic. The large Milestone 3 drops were therefore mostly a train/test
  distribution mismatch, not robust protection.
* **Padding and jitter (medium) have no material effect on adaptive attackers** (all within
  3 points of original, except the seed-42 remote-event CNN, which is unstable, below).
* **Higher constant dummy rates buy almost nothing against adaptive attackers.** Within-session
  event adaptive RF macro-F1: 94.2 / 92.6 / 91.4 % at 0.1 / 0.5 / 1.0 dummies/s, while window byte
  overhead goes 7.9 → 39.1 → 77.8 %; remote background is flat at ≈ 73 % from dummy_low onwards.
* **Remote-holdout event: the adaptive RF keeps 97.6–100 % accuracy (macro-F1 ≥ 97.0 %) under every
  condition.**
* **The only sizeable adaptive reduction (remote-holdout background, 88.1 → 73 % RF, 94 → 71 % CNN)
  comes from a single class:** tplink-plug recall falls to 0–5 % while the other four devices
  stay at 88–100 % recall. It costs ≈ 47 % window bytes already at dummy_low and is not a general effect.
* **Adaptive CNN is not always the stronger attacker.** In remote-holdout event windows the
  adaptive RF reaches ≈ 100 % while the adaptive CNN varies strongly with the model seed
  (sd 9–11 points); validation macro-F1 there is saturated at 1.0, so epoch selection is
  uninformative. Privacy conclusions must use the strongest attacker per setting, and both
  attackers are only lower bounds on an adversary.
* **Sources of variation:** for the CNN, model-seed sd (0.7–10.8 points) is usually larger than
  transformation-seed sd (0.5–6.9 points); for the RF, transformation-seed sd is ≤ 2.4 points.
  Block padding is deterministic, so its results do not vary across transformation seeds.
* Wall-clock: two model fits recorded ≈ 16,800 s and finished within 3 minutes of each other
  (machine apparently suspended); medians are reported in `summary.md`. Results are unaffected.

## EXP-2026-11-26-OBF — padding / jitter / dummy injection vs FROZEN attackers, run `20261126_m3_obf`

**NON-ADAPTIVE ATTACKER EVALUATION.** Frozen RF (`20261118_m1_rf`) and five-seed CNN
(`20261119_m2_cnn`, each seed with its saved training normalisation); original protocols and
original test rows; nothing retrained or refitted. Accuracy drops here are NOT evidence of robust
privacy: an attacker retrained on obfuscated traffic (RQ4) has not been evaluated.

* Command: `run_obfuscation_eval.py --run-id 20261126_m3_obf` (exit 0). Config
  `05_Experiments/configs/obfuscation_eval.yaml` (D26–D33): 15 conditions × 2 protocols,
  transform_seed 20261126, link rate 10 Mbit/s, latency bound 50 ms, all mechanisms outbound only.
* Integrity guards (all passed; the runner aborts otherwise): identity transform reproduced the
  stored `summary_X` / `sequence_X` / `sequence_mask` / `sequence_truncated` exactly in both
  datasets; the `original` condition reproduced every stored RF and CNN (5 seeds) test accuracy
  and macro-F1 exactly; checkpoint and `windows.npz` SHA-256 matched the baseline records; no real
  packet lost or duplicated in any trace.
* Determinism: `--run-id 20261126_m3_obf_repro --modes within_session --conditions original
  combined_medium_uniform` gave identical transformed-window SHA-256, metrics and trace overheads.
* Outputs (git-ignored): `05_Experiments/results/obfuscation_eval/20261126_m3_obf/`
  (`summary.md` = full tables incl. window- and trace-level overhead; per-condition JSON with
  per-class metrics and confusion matrices), transformed windows in
  `02_Datasets/transformed/obfuscation_eval/20261126_m3_obf/`, log in `05_Experiments/logs/`.

Selected test accuracy (%; CNN mean ± sd over 5 seeds; byte overhead = added / original real bytes
in the evaluated windows):

| Protocol / windows | Condition | RF | CNN | Window byte ovh | Trace byte ovh |
|---|---|---:|---:|---:|---:|
| within-session / event | original | 97.5 | 95.6 ± 1.2 | 0 % | 0 % |
| | pad_uniform_high (P = 256) | 72.3 | 95.8 ± 1.5 | 19.2 % | 20.2 % |
| | jitter_high (J = 20 ms) | 97.5 | 92.8 ± 1.0 | 0 % | 0 % |
| | dummy_medium (0.5/s) | 63.3 | 54.2 ± 8.2 | 38.0 % | 97.0 % |
| | combined_medium_uniform | 60.1 | 49.9 ± 6.1 | 47.6 % | 107.1 % |
| within-session / background | original | 91.6 | 89.5 ± 0.5 | 0 % | 0 % |
| | jitter_high | 90.7 | 73.9 ± 2.3 | 0 % | 0 % |
| | dummy_medium | 50.5 | 36.3 ± 5.8 | 102.7 % | 97.0 % |
| remote-holdout / event | original | 100.0 | 94.7 ± 5.8 | 0 % | 0 % |
| | dummy_medium | 96.8 | 85.6 ± 7.7 | 38.5 % | 66.1 % |
| | combined_medium_uniform | 93.2 | 83.7 ± 8.8 | 53.0 % | 78.2 % |
| remote-holdout / background | original | 89.0 | 94.3 ± 4.9 | 0 % | 0 % |
| | pad_block_high (B = 256) | 48.7 | 98.9 ± 0.3 | 62.3 % | 31.9 % |
| | combined_medium_uniform | 24.8 | 46.1 ± 3.7 | 245.5 % | 78.2 % |

Observations (descriptive; not causal claims):
* Padding lowers frozen-RF accuracy but leaves the frozen CNN essentially unchanged; in
  remote-holdout background windows CNN accuracy *rises* (94.3 → 98.9 %). Padding moves the
  remote test inputs in a direction the frozen CNN happens to classify better; this shows that
  frozen-model accuracy is not a privacy measure.
* Jitter (≤ 20 ms, mean added latency ≤ 6.6 ms in windows) leaves the RF unchanged (its timing
  features are window-level IAT statistics) and lowers the within-session CNN, most in background
  windows; remote-holdout CNN is unchanged.
* Dummy injection gives the largest drops for both attackers but at the largest cost (trace-level
  +13 % to +194 % bytes; windows with little real traffic reach +458 %). Effects are not always
  monotone in the rate (remote background RF: 42.1 % at 0.5/s, 47.1 % at 1.0/s).
* Combined conditions are dominated by the dummy component; uniform vs block padding differ by
  ≤ 1.4 points.
* within-session background RF: pad_block_medium and pad_block_high give identical predictions
  although the feature vectors differ (checked): four classes have 0 % recall in both.
* Side effects: 0 latency-bound violations; max added latency = J (jitter) or ≤ 1.2 ms (queueing
  behind dummies); at most 5 real packets left and 3 entered a test window per condition and
  protocol/kind; no window exceeded 256 packets; no packet lost at trace level.
* One transformation seed per condition: variance due to transformation randomness not measured.


Milestone 2 report (both CNN runs, per-class results, validation saturation, limitations):
`07_Documentation/cnn_baseline_report.md` (written 2026-11-19 from the stored results; 82 report
items cross-checked against the JSON files).

## EXP-2026-11-19-CNN-RH — 1D-CNN device identification, remote-phone holdout, run `20261119_m2_cnn`

* Command: `run_cnn_baseline.py --mode remote_holdout --run-id 20261119_m2_cnn` (exit 0, 3 min 57 s;
  same config, seeds 42–46). Protocol D23: stage 1 early stopping on local-only validation
  selects the epoch count; stage 2 re-initialised, trained on all eligible local rows; remote
  test evaluated once. 5 classes, same order as the RF.
* Outputs (git-ignored): `remote_holdout__*` files in the same run directories (10 JSON + summary,
  10 `.pt`). Within-session outputs unchanged.

| Window kind | Test n | Accuracy mean ± sd (range) | Macro-F1 mean ± sd | Weighted-F1 mean ± sd | RF (seed 42) acc / macro / weighted |
|---|---:|---|---|---|---|
| event | 600 | 0.947 ± 0.058 (0.855–0.997) | 0.935 ± 0.070 | 0.946 ± 0.058 | 1.000 / 1.000 / 1.000 |
| no-scripted-event | 499 | 0.943 ± 0.049 (0.890–0.990) | 0.940 ± 0.053 | 0.940 ± 0.052 | 0.890 / 0.881 / 0.881 |

Behaviour: local validation macro-F1 reached 1.000 for every seed within 5–10 epochs, so the
selected epoch counts are short (event 5–6, no-scripted-event 7–10) and the validation
criterion cannot discriminate between seeds. Remote test results vary strongly by seed.
Recurring errors: event tplink-plug → amazon-plug and dlink-plug → amazon-plug (2 seeds each);
no-scripted-event tplink-plug → ring-alarm (seeds 44, 45; the same confusion as the RF) and
rachio-sprinkler → amazon-plug (4 in every seed). No NaN/inf. Re-inference from the saved
weights reproduces every recorded test metric. RF comparison descriptive only (RF single seed).

## EXP-2026-11-19-CNN-WS — 1D-CNN device identification, within-session only, run `20261119_m2_cnn`

* Command: `run_cnn_baseline.py --mode within_session --run-id 20261119_m2_cnn` (exit 0, 7 min 49 s,
  CPU, 1 torch thread, deterministic algorithms, torch 2.5.1+cpu). Remote holdout NOT run.
* Config `05_Experiments/configs/cnn_baseline.yaml` unchanged; seeds 42–46; same rows, class order
  and empty-window exclusion as the RF (11 classes). Early stopping on val macro-F1; test evaluated
  once after the best epoch was restored.
* Outputs (git-ignored): `05_Experiments/results/cnn_baseline/20261119_m2_cnn/` (10 per-seed JSON +
  summary) and `05_Experiments/checkpoints/cnn_baseline/20261119_m2_cnn/` (10 `.pt`).

| Window kind | Split | Accuracy mean ± sd | Macro-F1 mean ± sd | Weighted-F1 mean ± sd | RF (seed 42, single run) acc / macro / weighted |
|---|---|---|---|---|---|
| event | val (n=266) | 0.9917 ± 0.0041 | 0.9895 ± 0.0053 | 0.9917 ± 0.0041 | 0.9962 / 0.9952 / 0.9962 |
| event | test (n=278) | 0.9561 ± 0.0120 | 0.9436 ± 0.0154 | 0.9554 ± 0.0122 | 0.9748 / 0.9672 / 0.9740 |
| no-scripted-event | val (n=214) | 0.9542 ± 0.0077 | 0.9511 ± 0.0108 | 0.9525 ± 0.0087 | 0.9252 / 0.9226 / 0.9244 |
| no-scripted-event | test (n=214) | 0.8953 ± 0.0053 | 0.8869 ± 0.0064 | 0.8899 ± 0.0059 | 0.9159 / 0.9109 / 0.9128 |

sd = sample standard deviation over 5 seeds. All 10 runs stopped early (best epochs: event
34–66, no-scripted-event 27–49); no NaN/inf. Main errors: wemo-insight-plug ↔ wemo-plug
(event and no-scripted-event) and wemo-plug → tplink-bulb (no-scripted-event, 7 per seed, as in
the RF). Independent check: re-inference with the saved weights reproduces every recorded test
metric. The RF comparison is descriptive only: the RF has one seed and no variance estimate,
so no significance claim is made.

## EXP-2026-11-18-RF — Random Forest device identification (D21), run `20261118_m1_rf`

Final report with per-class results, error analysis and limitations:
`07_Documentation/rf_baseline_report.md` (finalised 2026-11-18; figures re-checked against the
stored result files).

* Commands: `run_rf_baseline.py --mode within_session --run-id 20261118_m1_rf` and
  `--mode remote_holdout --run-id 20261118_m1_rf`
* Config: `05_Experiments/configs/rf_baseline.yaml`. Seed 42; 500 trees, `max_features=sqrt`,
  `class_weight=balanced`, other scikit-learn 1.7.2 defaults. **Hyperparameters fixed in
  advance; no tuning on any split.**
* Inputs: the 39 summary features only (guarded in code; MAC/IP/capture/timestamp/scenario never
  used). No scaling (tree model). Windows with 0 device packets excluded and counted.
* Data: frozen Milestone 1 build (30 s windows), verified mappings only (11 device identities).
* Outputs: `05_Experiments/results/rf_baseline/20261118_m1_rf/*.json` (metrics, per-class
  support, confusion matrices, split metadata, config, feature names, seed, git state) and
  models `05_Experiments/checkpoints/rf_baseline/20261118_m1_rf/*.joblib` (both git-ignored).

### A. Within-session (temporal-blocked split of the same capture session) — 11 classes

**Not evidence of generalisation to unseen sessions.**

| window kind | split | n | accuracy | macro-F1 | weighted-F1 |
|---|---|---:|---:|---:|---:|
| event | val | 266 | 0.9962 | 0.9952 | 0.9962 |
| event | test | 278 | 0.9748 | 0.9672 | 0.9740 |
| no-scripted-event | val | 214 | 0.9252 | 0.9226 | 0.9244 |
| no-scripted-event | test | 214 | 0.9159 | 0.9109 | 0.9128 |

Event-window test errors: wemo-plug recall 0.70 (4 → amazon-plug, 2 → tplink-bulb),
wemo-insight-plug recall 0.95 (1 → amazon-plug); all other classes recall 1.00. Excluded empty
test windows: blossom-sprinkler 2 (incl. the 31.6 s late response). No-scripted-event test:
weakest wemo-plug F1 0.53 and wemo-insight-plug F1 0.74; blossom-sprinkler has only 4 non-empty
test windows (34 empty excluded) and rachio-sprinkler 20 (18 empty excluded).

### B. Held-out remote-phone — 5 classes (identities present in both scenarios)

Train: all local-phone windows of amazon-plug, dlink-plug, rachio-sprinkler, ring-alarm,
tplink-plug (Nov 2018 – Apr 2019). Test: their remote-phone captures (Dec 2019). The shift
**combines a new recording session, a ~7–13 month time gap and a different triggering method
(remote phone via cloud)**; their effects cannot be separated. The 6 other verified devices
have no remote-phone capture and were dropped (listed in the result JSON), not forced in.
Note: 6 remote captures, but only **5 device identities** (rachio has mode + quickrun).

| window kind | n | accuracy | macro-F1 | weighted-F1 |
|---|---:|---:|---:|---:|
| event | 600 | 1.0000 | 1.0000 | 1.0000 |
| no-scripted-event | 499 | 0.8898 | 0.8805 | 0.8815 |

No-scripted-event errors: tplink-plug recall 0.455 (54 of 99 → ring-alarm); rachio 1 → ring-alarm;
95 empty rachio test windows excluded.

**Comparability:** A (11 classes, same session) and B (5 classes, new session) differ in class
set and difficulty, so their numbers must not be compared as an improvement or a
degradation. The perfect B event score is on 5 dissimilar device types. A leakage test
(scrambled MAC/capture/timestamp arrays give identical predictions) and the feature guard
argue against identifier leakage. Top features are byte and size statistics.

## RUN-2026-11-18-02 — frozen-configuration rebuild

* Configs: `traffic_config.yaml` (30 s, 256, 14 accepted mappings) and the generated
  `traffic_config_remote_holdout.yaml`.
* Within-session build: 3,383 windows (train 2,006 / val 646 / test 663 / excluded 68).
  Remote-holdout build: 3,980 windows (train 2,786 / test 1,194).
* Checks (`check_processed_dataset.py`): all PASS except **responses: 1 of 1,700 events**
  (blossom-sprinkler-mode #87, first response at 31.6 s). Raw files: size+mtime of 1,089 files
  unchanged; SHA-256 of 34 (resp. 28) raw files identical to the previous build.

## RUN-2026-11-18-01 — traffic preprocessing (Milestone 1)

* Command: `.venv/Scripts/python.exe 04_Implementation/run_traffic_pipeline.py --config 05_Experiments/configs/traffic_config.yaml`
* Code: git `df862c8` + uncommitted Milestone 1 files (manifest records `dirty: true`)
* Environment: Python 3.10.11, NumPy 2.2.6, PyYAML 6.0.3, Windows 11
* Output: `02_Datasets/processed/pingpong_m1/` (1.4 MB; git-ignored), `manifest.json` inside
* Wall time: 8.5 s
* Raw data integrity: size + mtime of all 1,089 files under `02_Datasets/raw/` identical
  before and after; SHA-256 of the 34 raw files read is stored in the manifest.

Results (counts only, no model involved):

| split | event windows | background windows | total |
|---|---:|---:|---:|
| train | 1,003 | 1,003 | 2,006 |
| val | 323 | 323 | 646 |
| test | 340 | 323 | 663 |
| excluded (guard) | 34 | 34 | 68 |

All 17 device|event classes and all 13 devices are present in every split.
Warnings: 17/17 captures use unverified device MACs.

## VAL-2026-11-18 — Milestone 1 validation (descriptive analyses, no models)

| Run | Command | Data scope | Output | Wall time |
|---|---|---|---|---|
| MAC verification | `python 04_Implementation/validation/verify_device_macs.py <execute_signature_generation.sh>` | 55 of 57 official script rows matched to dataset pcaps (corrected from "56") | `07_Documentation/validation/mac_verification.json` (moved 2026-11-18 to git-ignored `validation/private/`; public redacted summary `validation/mac_verification_summary.json`) | 2 min 51 s (cold; cached afterwards) |
| Window/sequence sensitivity | `python 04_Implementation/validation/window_sensitivity.py` | train + val windows only | `validation/window_sensitivity.json` | 21 s |
| Packet sizes | `python 04_Implementation/validation/packet_size_report.py` | device frames before each capture's test period | `validation/packet_sizes.json` | 3.7 s |
| Pipeline re-run | `run_traffic_pipeline.py --overwrite` | 17 captures | `02_Datasets/processed/pingpong_m1/` | — |

Pipeline re-run result: all previously written arrays byte-identical; one new array
(`mac_verification`: 1,990 windows verified_same_capture, 796 verified_other_capture,
597 unverified). Raw data: size + mtime of 1,089 files unchanged.

Official source used: `uci-plrg/pingpong` commit `f3430ec`, file SHA-256
`ff3f56cb7c8ba6738ae39eb3afc778c7b46963c5330da33bb55ad5b38ff32fe5`.

## TEST-2026-11-18-02 — unit tests after validation changes

* Command: `.venv/Scripts/python.exe -m pytest -v`
* Result: **47 passed** (41 previous + 6 new replay tests). Without raw data
  (`-m "not real_data"`): 46 passed, 1 deselected.

## TEST-2026-11-18-01 — unit tests

* Command: `.venv/Scripts/python.exe -m pytest -v`
* Result: **41 passed** (first run: 40 passed, 1 failed due to an arithmetic error in a
  test expectation, not in the code; test corrected and re-run).
