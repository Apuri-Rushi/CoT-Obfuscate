# Milestone 1 — Random Forest Device-Identification Baseline Report

Run `20261118_m1_rf` · report finalised 2026-11-18 · status: **frozen baseline, attacker only**

All figures below come from the stored result files
`05_Experiments/results/rf_baseline/20261118_m1_rf/*.json` (rounded to 3 decimals) and were
re-checked against them when this report was written. Nothing was re-run. Result files,
models and processed data are git-ignored under the PingPong data-sharing agreement; this
report contains only aggregate figures, device-type names and file references.

---

## 1. Executive summary

A Random Forest (RF) attacker identifies which of the studied smart-home devices produced a
window of encrypted traffic, using 39 time/size/direction statistics. It was evaluated in two
**separate** modes that must not be compared with each other:

| Mode | Classes | Window kind | Split | n | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---|---|---:|---:|---:|---:|
| A. Within-session | 11 | event | test | 278 | 0.975 | 0.967 | 0.974 |
| A. Within-session | 11 | no-scripted-event | test | 214 | 0.916 | 0.911 | 0.913 |
| B. Remote-phone holdout | 5 | event | test | 600 | 1.000 | 1.000 | 1.000 |
| B. Remote-phone holdout | 5 | no-scripted-event | test | 499 | 0.890 | 0.881 | 0.881 |

What these results support: unprotected traffic from these devices is highly identifiable by
a simple attacker, which motivates obfuscation. What they **do not** support:
* generalisation to unseen sessions (mode A tests within one capture session per device);
* a clean cross-session claim (mode B changes session, time period, triggering method and
  class count simultaneously; its perfect event score must not be read as proof of
  generalisation);
* any claim about obfuscation, privacy protection or the value of LLM context. None of
  these has been implemented or evaluated.

The results come from a single random seed, so no confidence intervals or seed variance are
available.

## 2. Research objective

CoT-Obfuscate investigates whether LLM-generated contextual representations can improve
RL-based IoT traffic fingerprint obfuscation (research specification). Milestone 1 establishes
the **unprotected attacker baseline**: how well a passive observer identifies devices from
traffic metadata before any defence is applied. Later milestones must measure attacker
performance against obfuscated traffic relative to this baseline.

Approved task (D11): **device identification**, i.e. closed-world classification of which
device produced a traffic window. Event-category classification is deferred because of
session confounding (D12). ON/OFF classification is not supported by the ground truth (D20).

## 3. Dataset and evaluation modes

Dataset: PingPong (UCI), used under its Acceptable Use Agreement (non-profit research and
education; citation of Trimananda et al., NDSS 2020 required; see `dataset_report.md` §1).
Captures are standalone device recordings with 100 scripted triggers each, about 131 s apart.

Device labels come from the dataset directory structure. Device traffic is selected by MAC
address, using mappings verified against the official PingPong device-side IP evidence
(`validation/mac_verification_summary.json`; addresses are kept private). Three unverified
mappings (ecobee-thermostat fan/hvac, nest-thermostat) are present in the processed data but
excluded from training and evaluation.

### Mode A — within-session (`02_Datasets/processed/pingpong_m1`)
* 14 accepted local-phone captures, **11 device identities**: amazon-plug,
  blossom-sprinkler (2 captures), dlink-plug, dlink-siren, rachio-sprinkler (2),
  ring-alarm, sengled-bulb (2), tplink-bulb, tplink-plug, wemo-insight-plug, wemo-plug.
* Split: `temporal_blocked`. Within each capture, events are ordered in time and split
  60/20/20 into train/val/test, with a one-event guard band dropped at each boundary.
  Train, validation and test therefore come from the **same capture session**.
* Manifest totals (all 17 captures, including unverified): 3,383 windows; train 2,006,
  val 646, test 663, guard-excluded 68.

### Mode B — remote-phone holdout (`02_Datasets/processed/pingpong_m1_remote_holdout`)
* Train: **all** windows of the accepted local-phone captures (Nov 2018 – Apr 2019).
  Test: the 6 verified remote-phone captures (Dec 2019).
* Only identities present in both are evaluated: **5 classes**: amazon-plug, dlink-plug,
  rachio-sprinkler (mode + quickrun captures), ring-alarm, tplink-plug. Six identities with no
  remote-phone capture (blossom-sprinkler, dlink-siren, sengled-bulb, tplink-bulb,
  wemo-insight-plug, wemo-plug) were dropped, not forced into the evaluation.
* Note: "six remote captures" means 6 captures of **5** devices.
* Manifest totals: 3,980 windows; train 2,786, test 1,194; no validation split (no tuning).
* Mode B's training data overlaps mode A's test windows (both use the same local captures).
  This is expected, because they are independent protocols, but their results must not be
  pooled.

## 4. Frozen preprocessing and window settings

From both manifests (`manifest.json`, `config`), identical in both modes:

| Setting | Value | Decision |
|---|---|---|
| Event window | `[t − 1 s, t + 30 s)` around each logged trigger | D15 |
| No-scripted-event window | same length, centred midway between triggers (no overlap with event windows) | — |
| Sequence length (stored for sequence models; not used by RF) | 256 packets; 0 windows truncated (max 235 / 158 packets) | D16 |
| Packet size | captured Ethernet frame length, no cap or normalisation | D17 |
| Non-IP frames | dropped | — |
| Device↔LAN traffic | kept | — |
| Timezone of trigger stamps | America/Los_Angeles (inferred) | — |
| Seed recorded | 42 (preprocessing is deterministic) | — |

Post-build checks (`validation/processed_check_within_session.json`,
`processed_check_remote_holdout.json`): mappings, unverified flagging, sequence length, split
separation, train-only scalers and raw-file hashes **pass**. The response check **fails for 1
of 1,700 events**: blossom-sprinkler-mode event 87 (test split) responds at 31.6 s, outside
the 30 s window. This is a known, accepted outcome of the frozen setting, which was chosen
from train/val only. One further event had no device packet before the next trigger.

"No-scripted-event" means no **scripted** trigger, not device inactivity: about 75 % of such
windows contain device traffic.

## 5. RF methodology and features

* **Model:** scikit-learn 1.7.2 `RandomForestClassifier`, `n_estimators=500`,
  `max_features=sqrt`, `max_depth=None`, `min_samples_leaf=1`, `bootstrap=True`,
  `class_weight=balanced` (devices with two captures have twice the windows),
  `random_state=42` (`05_Experiments/configs/rf_baseline.yaml`).
* **Hyperparameters fixed in advance; no tuning on any split.** The validation split is
  reported for inspection only.
* **Features:** the 39 fit-free statistics of `traffic.feature_extractor.SUMMARY_FEATURE_NAMES`.
  These are packet count, bytes, size mean/std/min/max/quartiles and inter-arrival
  mean/std/max for all/outbound/inbound packets, plus first/last packet offset and outbound
  byte fraction. They are derived only from time, size and direction. MAC/IP addresses,
  capture names, timestamps, scenario and split are never model inputs (enforced by
  `attackers.random_forest.feature_matrix`; covered by tests).
* **No scaling** (tree model).
* **Separate models per window kind** (event / no-scripted-event), reported separately.
* **Empty windows** (0 device packets) are excluded from training and evaluation and counted
  per split and class, per the frozen protocol (`exclude_empty_windows: true`).
* **Metrics:** accuracy, macro-F1, weighted-F1, per-class precision/recall/F1 with support,
  confusion matrix (`evaluation.metrics.classification_metrics`).

## 6. Results

### 6.1 Mode A — within-session (11 classes)

| Window kind | Split | n | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|
| event | val | 266 | 0.996 | 0.995 | 0.996 |
| event | **test** | **278** | **0.975** | **0.967** | **0.974** |
| no-scripted-event | val | 214 | 0.925 | 0.923 | 0.924 |
| no-scripted-event | **test** | **214** | **0.916** | **0.911** | **0.913** |

Training windows: event 826, no-scripted-event 665.

Per-class test results:

| Device | Event P / R / F1 (support) | No-scripted-event P / R / F1 (support) |
|---|---|---|
| amazon-plug | 0.800 / 1.000 / 0.889 (20) | 1.000 / 1.000 / 1.000 (19) |
| blossom-sprinkler | 1.000 / 1.000 / 1.000 (38) | 1.000 / 1.000 / 1.000 (**4**) |
| dlink-plug | 1.000 / 1.000 / 1.000 (20) | 0.950 / 1.000 / 0.974 (19) |
| dlink-siren | 1.000 / 1.000 / 1.000 (20) | 1.000 / 1.000 / 1.000 (19) |
| rachio-sprinkler | 1.000 / 1.000 / 1.000 (40) | 1.000 / 0.900 / 0.947 (20) |
| ring-alarm | 1.000 / 1.000 / 1.000 (20) | 1.000 / 1.000 / 1.000 (19) |
| sengled-bulb | 1.000 / 1.000 / 1.000 (40) | 1.000 / 1.000 / 1.000 (38) |
| tplink-bulb | 0.909 / 1.000 / 0.952 (20) | 0.704 / 1.000 / 0.826 (19) |
| tplink-plug | 1.000 / 1.000 / 1.000 (20) | 1.000 / 1.000 / 1.000 (19) |
| wemo-insight-plug | 1.000 / 0.950 / 0.974 (20) | 0.812 / 0.684 / 0.743 (19) |
| wemo-plug | 1.000 / 0.700 / 0.824 (20) | 0.600 / 0.474 / 0.529 (19) |

### 6.2 Mode B — remote-phone holdout (5 classes)

| Window kind | n (test) | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|
| event | 600 | 1.000 | 1.000 | 1.000 |
| no-scripted-event | 499 | 0.890 | 0.881 | 0.881 |

Note: the stored weighted-F1 is 0.88146. Earlier summaries quoted it as 0.882 (rounded from
the four-decimal 0.8815); 0.881 is the correct 3-decimal value.

Training windows: event 600, no-scripted-event 498 (local-phone only).

| Device | Event P / R / F1 (support) | No-scripted-event P / R / F1 (support) |
|---|---|---|
| amazon-plug | 1.000 / 1.000 / 1.000 (100) | 1.000 / 1.000 / 1.000 (99) |
| dlink-plug | 1.000 / 1.000 / 1.000 (100) | 1.000 / 1.000 / 1.000 (99) |
| rachio-sprinkler | 1.000 / 1.000 / 1.000 (200) | 1.000 / 0.990 / 0.995 (103) |
| ring-alarm | 1.000 / 1.000 / 1.000 (100) | 0.643 / 1.000 / 0.783 (99) |
| tplink-plug | 1.000 / 1.000 / 1.000 (100) | 1.000 / **0.455** / 0.625 (99) |

### 6.3 Excluded empty windows (per frozen protocol)

| Mode / kind | Split | Excluded (class: count) |
|---|---|---|
| A event | test | blossom-sprinkler: 2 |
| A no-scripted-event | train / val / test | blossom-sprinkler 104 / 33 / 34; rachio-sprinkler 57 / 19 / 18 |
| B event | train / test | none |
| B no-scripted-event | train / test | rachio-sprinkler 96 / 95 |

## 7. Error analysis

* **Mode A, event:** 7 of 278 test windows misclassified. wemo-plug: 4 → amazon-plug,
  2 → tplink-bulb (recall 0.700); wemo-insight-plug: 1 → amazon-plug. All other classes have
  recall 1.000. On validation, wemo-plug recall was 0.947. The lower test recall is
  consistent with behaviour changing later within the same capture, but this was not tested.
* **Mode A, no-scripted-event:** the main confusion is between the two WeMo plugs and
  tplink-bulb: wemo-plug → tplink-bulb 7, → wemo-insight-plug 3; wemo-insight-plug →
  wemo-plug 5, → tplink-bulb 1. rachio-sprinkler: 1 → dlink-plug, 1 → wemo-plug. Validation
  showed the same WeMo confusion (F1 0.619 / 0.529).
* **Mode B, event:** no errors on 600 windows across 5 device types (three smart plugs from
  different vendors, a sprinkler controller and an alarm device). The top features are byte
  and size statistics (e.g. inbound bytes, 75th-percentile size). The model input is
  restricted in code to the 39 summary features, and a unit test on synthetic data confirms
  that scrambling identifier and timestamp arrays does not change predictions. This result
  shows that event traffic of these 5 devices kept distinctive size/byte profiles across this
  shift. It does not show general robustness: the class set is small and the shift factors
  are confounded (§8).
* **Mode B, no-scripted-event:** **54 of 99 tplink-plug windows were classified as
  ring-alarm** (tplink-plug recall 0.455; ring-alarm precision 0.643), and 1 rachio window
  → ring-alarm. Background traffic of tplink-plug in the December 2019 session therefore
  resembled ring-alarm's training profile, a sign that no-scripted-event traffic is less
  stable across sessions than event traffic.
* **Feature importance** (impurity-based, top features byte/size statistics in all four
  models) is descriptive only and does not establish causal relevance.

## 8. Limitations and threats to validity

1. **Within-session ≠ generalisation.** Mode A trains and tests on time-separated parts of the
   same ~4-hour capture per device. Session-constant factors (network state, cloud
   endpoints, firmware, date) are shared by train and test.
2. **Mode B confounds four changes.** Recording session, time period (7–13 months later),
   triggering method (remote phone via cloud vs local phone) and class count (5 vs 11)
   change together. Their individual effects cannot be isolated, and the perfect event score
   is not proof of generalisation.
3. **Single seed.** One RF seed (42); no confidence intervals, bootstrap estimates or seed
   variance. Small per-class test supports (4–40 windows in mode A) make per-class
   figures coarse.
4. **Empty-window exclusion.** Windows without device packets are excluded per the protocol.
   This raises scores relative to an attacker that must also label silent windows, and leaves
   blossom-sprinkler with only **4** no-scripted-event test windows (34 excluded) and
   rachio-sprinkler with 20 (18 excluded).
5. **Interface confound.** sengled-bulb is the only device captured on the wired `eth1`
   interface. Interface-specific artefacts may make it easy to identify; its perfect scores
   should be read with this in mind.
6. **Closed world.** Only the listed devices; no unknown-device or open-set evaluation.
7. **Excluded devices.** Three unverified mappings (ecobee fan/hvac, nest) and several
   PingPong devices without verified evidence are not represented.
8. **Late response.** One test event (blossom-sprinkler-mode #87) falls outside the 30 s
   window and is excluded as empty.
9. **Labels.** No-scripted-event windows are not guaranteed inactive; event timestamps have
   1 s resolution and are logged before the trigger tap.
10. **Not yet evaluated:** 1D-CNN and optional Transformer attackers, IFTTT holdout, multi-seed
    runs.
11. **Scope.** This baseline measures attacker performance on unprotected traffic only. It
    does **not** show that obfuscation works, that any privacy protection is achieved, or
    that LLM context improves privacy. No defence has been implemented or evaluated.
12. **Code provenance.** The run recorded git commit `df862c8` with `dirty: true` (the
    implementation was uncommitted). The commit ID alone does not identify the code. The
    file hashes below do.

## 9. Reproducibility information

| Item | Value |
|---|---|
| Environment | Python 3.10.11, NumPy 2.2.6, scikit-learn 1.7.2; platform recorded as `Windows-10-10.0.26300-SP0` (`requirements.txt`) |
| Run | `20261118_m1_rf`, created 2026-11-18 16:17 UTC |
| Commands | `.venv\Scripts\python.exe 04_Implementation\run_rf_baseline.py --mode within_session --run-id 20261118_m1_rf` and `--mode remote_holdout` |
| RF config | `05_Experiments/configs/rf_baseline.yaml`, SHA-256 `9e6abe71242c24267b3b28a6bac14954d1c7f1aae51f09f6a44490f4acd20acd` |
| Dataset A | `02_Datasets/processed/pingpong_m1/windows.npz`, SHA-256 `052d033c4e4332bc7f9052cd89a55a4fc76ae5ab8e69d313c5a3df746c81cdac` |
| Dataset B | `02_Datasets/processed/pingpong_m1_remote_holdout/windows.npz`, SHA-256 `389e5dc2454a97cb5681f97ce7b2468fb66bf0bc63c3193e9280eac064de4c21` |
| Results | `05_Experiments/results/rf_baseline/20261118_m1_rf/{within_session,remote_holdout}__{event,background}.json` |
| Models | `05_Experiments/checkpoints/rf_baseline/20261118_m1_rf/*.joblib` (SHA-256 recorded inside each result JSON) |

| Code file | SHA-256 |
|---|---|
| `04_Implementation/run_rf_baseline.py` | `670e712af6a78e1fe75ec6c915feada6bf7abca5463f5e75fd043b36a0e0f540` |
| `04_Implementation/attackers/random_forest.py` | `bfe52107d0d6811710660511c2e5e6f2f7da14f0fe69c9003c9eb05c5fcd64c4` |
| `04_Implementation/evaluation/metrics.py` | `f94d45577ba0444b4104ced66fc942da81291f8dc71af87ae975f6d1446cb45a` |
| `04_Implementation/traffic/feature_extractor.py` | `762d5d03598b8db7e5a3f47ed5a2692bbece1680136a69b00f2a406f4ce10918` |

Consistency verified for this report (2026-11-18): both `windows.npz` hashes equal the values
recorded in the result files; every model file matches its recorded hash; the stored RF
configuration equals `rf_baseline.yaml`; both manifests specify `[t − 1 s, t + 30 s)` windows
and sequence length 256. The processed datasets were later rebuilt from the
public/private-separated configs and were **byte-identical** (`implementation_log.md`). The RF
code and config above are unchanged since a snapshot taken after the run. A rerun with the
same seed and data gives identical predictions; this is shown on synthetic data in
`tests/test_rf_baseline.py`. The real run was not repeated for this report.

Recreating the private device mapping needed to rebuild the datasets is described in
`reproducibility.md` (bootstrap and manual promotion).

## 10. Conclusion and next milestone

On the PingPong captures used here, a 39-feature Random Forest identifies devices from
unprotected traffic windows with high accuracy within a session (event test accuracy 0.975)
and on the 5-device remote-phone holdout (event 1.000; no-scripted-event 0.890). These numbers
are the **unprotected baseline** against which defences must later be measured. They are not
evidence of cross-session generalisation, of privacy protection, or of any benefit from LLM
context.

Open items for the next attacker milestone (not started):
* 1D-CNN attacker on the stored 256-packet sequences (optional Transformer);
* IFTTT holdout (verified captures exist; not yet configured);
* multiple seeds with confidence intervals;
* reporting without empty-window exclusion as a sensitivity check.

Milestone 1 RF baseline: **finalised**.
