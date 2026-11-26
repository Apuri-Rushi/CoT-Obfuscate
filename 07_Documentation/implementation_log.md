# Implementation Log

## 2026-11-18 — Milestone 1: traffic pipeline

Scope: dataset loading, packet features, preprocessing, leakage-safe splitting, replay
simulator, tests. **Not in scope (not implemented): LLM, context encoder, PPO/RL, any
obfuscation policy, attackers.**

### Files

| File | Purpose |
|---|---|
| `04_Implementation/traffic/dataset_loader.py` | Read-only pcap parser (stdlib `struct`), timestamp parser, capture discovery |
| `04_Implementation/traffic/feature_extractor.py` | Fit-free window features (39-dim summary, N×3 sequence) |
| `04_Implementation/traffic/preprocessing.py` | Device filtering, windows, splits, train-only scalers, outputs, CLI |
| `04_Implementation/traffic/traffic_replay.py` | Replay simulator with pad / delay / dummy primitives |
| `04_Implementation/run_traffic_pipeline.py` | CLI entry point |
| `05_Experiments/configs/traffic_config.yaml` | All pipeline parameters and per-capture device MACs |
| `tests/` | 41 pytest tests (synthetic pcaps + 1 read-only real-data test) |
| `requirements.txt`, `pytest.ini` | Pinned deps; test config |

### Preprocessing decisions

| # | Decision | Rationale | Status |
|---|---|---|---|
| P1 | Parse pcaps with a stdlib reader, no scapy/dpkt | Avoid dependencies; format is simple and verified | Implemented |
| P2 | Identify device traffic by **MAC**, not IP | IPs change across sessions (DHCP); IPv6 traffic also covered | Implemented |
| P3 | Device MACs inferred heuristically, flagged `mac_verified: false` | Dataset gives no addresses | **Needs verification** |
| P4 | Timezone America/Los_Angeles; ambiguous/non-existent DST times rejected | All events fall inside capture windows under this zone | Inferred |
| P5 | Drop non-IP frames (ARP, EAPOL) by default | Not visible beyond the LAN; configurable | Provisional (threat model) |
| P6 | Keep device↔LAN traffic by default (`exclude_lan_peers: false`) | Attacker position not yet decided | Provisional (threat model) |
| P7 | Packet size = captured Ethernet frame length | Directly observed; `ip_len` available | Provisional |
| P8 | Sort device packets by timestamp | Raw pcaps contain out-of-order records | Implemented |
| P9 | Event window `[t−1 s, t+15 s)` | 1 s stamp resolution; 15 s is a placeholder | **Needs sensitivity analysis** |
| P10 | Background window of equal length midway between events | Gives a "no scripted event" class without fabricating labels | Implemented |
| P11 | Windows extending outside the capture are dropped and counted | Avoid partial windows | Implemented (0 dropped on real data) |
| P12 | Features use only time, size, direction | What an encrypted-traffic observer sees | Implemented |
| P13 | Summary: 12 stats × {all, out, in} + 3 = 39; population std; linear percentiles; zeros for empty direction | Standard, deterministic | Implemented |
| P14 | Sequence: first 100 packets, channels (iat, size, direction), zero-padded + mask | For 1D-CNN | 100 is provisional (truncation in wemo captures) |
| P15 | Split `temporal_blocked` 60/20/20 by event order within each capture, 1-event guard band | Prevents temporal leakage within a session; random window shuffling is not offered | Implemented |
| P16 | Optional `by_scenario` split | Cross-session generalisation | Implemented, not yet usable (needs MACs for other scenarios) |
| P17 | Standardisers fitted on train rows only (sequence scaler on unmasked positions) | Prevent leakage | Implemented + tested |
| P18 | Output refuses to overwrite a non-empty directory without `--overwrite` | Protect previous runs | Implemented |
| P19 | Manifest records config, git commit/dirty flag, versions, SHA-256 of every raw file used | Reproducibility | Implemented |

### Replay simulator assumptions (D08/D09 mechanics only)

* Padding adds bytes to the current packet; optional cap never shrinks a packet.
* Delay: per-direction FIFO, `emit = max(orig + delay, last_emit_same_direction)`.
* Dummies are emitted before the current packet at `max(orig_time, last_emit)` in their
  direction's queue.
* No TCP/transport feedback is modelled: delaying a packet does not change later packets
  from the remote endpoint. This is a known limitation of trace replay.
* No default cap on packet size (`max_packet_size=None`) because captured frames exceed
  the Ethernet MTU (offload); a cap needs a decision.

### Limitations

* Device MACs unverified (P3).
* Event-state (ON/OFF) labels do not exist; not generated.
* Only local-phone standalone captures processed; smarthome captures (multi-device
  concurrent traffic) not yet handled.
* Each device appears in one session in the processed subset (session confound).
* IPv6 extension headers are not walked (ports may be 0 for such packets; ports are not
  used as features).
* Pure-Python parsing: ~8.5 s for the 17 configured captures on this machine (warm cache).

## 2026-11-18 — Milestone 1 validation pass

No model training, RL, LLM or new experiments. Findings: `milestone1_validation.md`.

### Files

| File | Change |
|---|---|
| `04_Implementation/validation/verify_device_macs.py` | new: official `DEVICE_IP` → in-pcap MAC verification |
| `04_Implementation/validation/window_sensitivity.py` | new: train+val window/sequence statistics |
| `04_Implementation/validation/packet_size_report.py` | new: oversize-frame investigation (pre-test packets only) |
| `04_Implementation/traffic/preprocessing.py` | carries per-capture `mac_verification` / `mac_official_evidence` into the manifest and a per-window `mac_verification` array (no other behaviour change; previous arrays byte-identical) |
| `05_Experiments/configs/traffic_config.yaml` | added `mac_verification` + `mac_official_evidence` per capture; comments updated; **no parameter values changed** |
| `tests/test_traffic_replay.py` | +6 tests: seeded random-action invariants (5 seeds) and a test pinning the zero-gap FIFO limitation |
| `tests/test_preprocessing.py` | asserts default `mac_verification` |
| `07_Documentation/validation/*.json` | machine-readable validation outputs |

### Decisions taken during validation

* The verification script's first version treated "Has LAN signature" notes as marking phone
  IPs. That was wrong: the script uses this note with both the phone IP (wemo, tplink-bulb) and
  the device IP (tplink-plug). Fixed to rely only on explicit PHONE SIDE / Phone Signature
  annotations, then re-run. The first run had misclassified tplink-plug's device IP as a phone IP.
* `mac_verified` was deliberately **not** flipped to `true`; acceptance is left to the
  project owner.
* No size cap or normalisation added (no evidence of need; §5 of the validation report).
* Delay model kept as is; four realism issues documented and one pinned by a test.

## 2026-11-18 — Milestone 1 freeze and Random Forest baseline

| File | Change |
|---|---|
| `05_Experiments/configs/traffic_config.yaml` | `post_event_s` 15 → 30, `sequence_length` 100 → 256, `mac_verified: true` for 14 accepted mappings (3 unverified kept false), new `simulator.max_packet_size: 1514`; nothing else changed (diff checked) |
| `05_Experiments/configs/traffic_config_remote_holdout.yaml` | new, generated from the main config + 6 remote-phone captures (official same-capture IPs); `by_scenario` split |
| `05_Experiments/configs/rf_baseline.yaml` | new: fixed RF hyperparameters, seed, modes, output paths |
| `04_Implementation/traffic/traffic_replay.py` | `TrafficReplay.from_config` reads `simulator.max_packet_size` |
| `04_Implementation/attackers/random_forest.py` | new: feature guard, row selection per protocol, model builder |
| `04_Implementation/evaluation/metrics.py` | new: accuracy, macro/weighted F1, per-class P/R/F1 + support, confusion matrix |
| `04_Implementation/run_rf_baseline.py` | new: runner, saves model + result JSON, refuses overwrite |
| `04_Implementation/validation/check_processed_dataset.py` | new: post-build checks |
| `tests/test_rf_baseline.py` | new: 19 tests (metrics, leakage, splits, reproducibility, configs, real data) |
| `tests/test_traffic_replay.py` | +1 test for `from_config` |
| `requirements.txt` | + scikit-learn 1.7.2 (and its pinned dependencies) |

Notes:
* The 6 remote-phone mappings were marked `mac_verified: true` in the holdout config on
  the basis of official same-capture device IPs and the instruction to evaluate on "verified
  remote-phone captures". They are not among the 14 local mappings listed in D14a.
* A Python rewrite of the config converted line endings to CRLF; detected by diff and
  restored to LF before any build.

## 2026-11-18 — Public/private artifact separation (privacy Step 3)

Implements `validation/publication_privacy_audit.md`. No change to windows (30 s), sequence
length (256), splits, RF model or results; no raw data touched; nothing committed.

| File | Change |
|---|---|
| `.gitignore` | + `07_Documentation/validation/private/`, `05_Experiments/configs/private/`, `*.bindings_cache.json`, `*.joblib`, `01_Literature/Research_Papers/` |
| `07_Documentation/validation/private/` | **moved here (byte-identical, SHA-256 checked):** `mac_verification.json`, `mac_verification.bindings_cache.json`, `remote_holdout_mac_audit.md` |
| `05_Experiments/configs/private/device_mappings.yaml` | new, git-ignored: `device_mac` + `mac_official_evidence` for 23 captures (17 local + 6 remote) |
| `05_Experiments/configs/traffic_config.yaml`, `traffic_config_remote_holdout.yaml` | `device_mac` removed; `mac_official_evidence` replaced by redacted `mac_official_evidence_public`; new `private_mappings:` key; two comments de-identified |
| `04_Implementation/traffic/preprocessing.py` | `merge_private_mappings` / `PrivateMappingError`; `load_config` merges the private file and fails on missing file/entry/field or on MACs in public configs |
| `04_Implementation/validation/verify_device_macs.py` | default output now `validation/private/` |
| `04_Implementation/validation/make_public_mac_summary.py` | new: writes public `mac_verification_summary.json`, refuses to emit MAC/IP strings |
| `07_Documentation/validation/mac_verification_summary.json`, `remote_holdout_mac_audit_redacted.md` | new public artifacts |
| `dataset_report.md`, `milestone1_validation.md`, `implementation_log.md`, `experiment_log.md`, `reproducibility.md`, `publication_privacy_audit.md` | MAC/IP values and personal-device identifiers removed or paths updated; findings unchanged |
| `tests/test_dataset_loader.py` | real-data test reads the device MAC from the private mapping (skips without it) |
| `tests/test_privacy_separation.py` | new: 50 tests |

Verification: merged configs equal the pre-separation capture definitions (values and key
order).

## 2026-11-18 — Privacy separation hardening (fixes from the read-only audit)

| Finding | Fix |
|---|---|
| H1 circular recovery workflow | `verify_device_macs.py --bootstrap`: reads public configs only, proposes `candidate_*` MACs from official device-side evidence (single MAC, share 1.0), writes a `draft: true` file that the loader refuses; promotion is manual. Normal mode unchanged (same `classify` logic) |
| M1 duplicate YAML keys | `_UniqueKeyLoader` rejects duplicates at any level (private file and configs) |
| M2 inline fallback | `private_mappings` mandatory in `load_config`; inline configs only via explicit `allow_inline_for_tests=True` in `merge_private_mappings` |
| M3 path containment | `resolve_private_mapping_path`: must resolve inside `05_Experiments/configs/private/` (relative to repo root, not CWD) |
| M4 git rc handling | `traffic.privacy.git_check_ignore` raises unless rc ∈ {0, 1}; tests use it |
| M5 unsafe `--out` | `check_private_output`: output, bindings cache and draft must be inside a private dir and git-ignored; checked before any data is read |
| L1 malformed private file | clear `PrivateMappingError` for non-mapping top level / entries, empty or non-string fields, numeric (unquoted) MACs, invalid MACs, drafts, invalid YAML |
| L2 unimplemented consistency check | public redacted evidence must equal `redact(private evidence)`; duplicate captures rejected |
| L3 evidence-only inline capture | removed with M2 |
| L4/L5 summary generator | clear `SummaryError`s; commit read from evidence (`source.commit`, recorded by `--official-commit`); strict capture-ID parsing; status vs evidence checks (incl. bound MAC == private mapping MAC, in memory); leak scan covers MACs with/without separators and dotted form, IPv4, IPv6, partial octets and all identifiers found in the private files |
| console output | verification no longer prints MAC/IP values |

New module `04_Implementation/traffic/privacy.py` (shared redaction, leak detection, private
output checks). `pytest.ini` adds `04_Implementation/validation` to the test path.

Private evidence `private/mac_verification.json` was regenerated (from the unchanged
bindings cache) to record `source.commit`; it is otherwise identical to the previous file
(checked). The public summary regenerated **byte-identical**.

Deferred: L7 (synthetic fixtures in `tests/conftest.py` still use 192.168.1.x / well-known
public IPs; no collision with real identifiers, checked) and L8 (explaining `side_annotation:
null` would change the published summary).

### Follow-up (same day): fixes for the three MEDIUM findings of the final independent audit

| Finding | Fix (`verify_device_macs.py`) |
|---|---|
| Normal `--out` could overwrite the accepted mapping or a draft | `validate_verify_out`: `.json` inside `07_Documentation/validation/private/` only; accepted mapping, drafts, caches and other types refused; validated before any read or write |
| Bootstrap `--overwrite` could replace private evidence or the audit report | `validate_draft_out`: `*.draft.yaml` inside `05_Experiments/configs/private/` only; protected names always refused; `--overwrite` only replaces an existing file with `draft: true` |
| Verbatim promotion failed the loader check for 17/19 candidates | `fill_public_evidence` reconstructs `mac_official_evidence` from the public redacted text (each `<IP>` -> official `DEVICE_IP` of the cited device-side line), accepted only if its redaction equals the public text and it cites a line the candidate rests on; raw evidence kept as `bootstrap_evidence`; `public_evidence_match` flag |

Loader consistency check unchanged. Bootstrap re-run (cache only, no pcap rescan): 19/19
candidates match the public evidence; simulated promotion of all 19 passes the loader; 17/19
strings byte-identical to the accepted private evidence (2 use a full IP where the original
used a short octet form). wemo-insight-plug remains `no_candidate` (conflict). Tests:
`tests/test_bootstrap_promotion.py` (new); one test in `test_privacy_separation.py` updated
to the stricter error.

## 2026-11-19 — Milestone 2: 1D-CNN attacker (implementation only; no experiments run)

Decisions D22–D25. No change to frozen datasets, RF code/config/results/report or evaluation
protocols.

| File | Purpose |
|---|---|
| `04_Implementation/attackers/sequence_data.py` | Input tensor (n, 4, L) from `sequence_X`/`sequence_mask` only: log1p(iat ms), size/1514, direction ±1, mask; padding exactly 0. Train-only normalisation of channels 0–1 on real positions. RF-identical rows (`select_rows`), class order and empty-window exclusion. Deterministic local-only holdout validation (`temporal_split` per local capture) |
| `04_Implementation/attackers/cnn1d.py` | `MaskedCNN1D`: input re-masked; Conv1d 4→32 (k5), 32→64 (k5), 64→64 (k3), each ReLU + re-mask; masked mean + max pooling; Dropout 0.3 → Linear 128→64 → ReLU → Linear; no BatchNorm; 32,299 parameters for 11 classes |
| `04_Implementation/run_cnn_baseline.py` | Runner: balanced cross-entropy, Adam (1e-3, wd 1e-4), batch 64, ≤200 epochs, early stopping on validation macro-F1 (patience 20). Within-session: train / early-stop on val / test once. Remote holdout: stage 1 epoch selection on local-only validation, stage 2 retrain on all eligible local rows for that many epochs, remote test once. Seeds, determinism (`use_deterministic_algorithms`, 1 thread), per-seed JSON + `.pt` weights, mean ± sample std summary, refuses to overwrite |
| `05_Experiments/configs/cnn_baseline.yaml` | Fixed hyperparameters, seeds 42–46, holdout validation rule, output roots |
| `tests/test_cnn_baseline.py` | 19 synthetic-data tests |
| `requirements.txt` | + torch 2.5.1+cpu and its pinned dependencies |

Read-only check on the real datasets (no training): CNN rows equal RF rows for all four
mode/kind combinations; class order equals the stored RF results; holdout local validation
contains all 5 classes (event: 354 select-train / 114 select-val of 600 local rows;
no-scripted-event: 297 / 95 of 498).

Correction: earlier documents said "56 matched cases"; the evidence has 57 official rows, 55
matched to dataset pcaps (all with binding share 1.0). Fixed in `milestone1_validation.md` and
`experiment_log.md`. Rebuilding both datasets from the separated configs gave **byte-identical** files
(19 + 22 data files; manifests equal apart from per-build fields and `private_mappings`).

## 2026-11-26 — Milestone 3: traffic replay redesign and non-learned obfuscation (D26–D33)

Approved in the implementation audit of 2026-11-26. No PPO / LLM code. No change to raw data,
processed datasets, baseline checkpoints, baseline results, splits or attacker training code.

| File | Change |
|---|---|
| `04_Implementation/traffic/traffic_replay.py` | D27 options, all default `None` (old behaviour unchanged; the 13 existing replay test cases pass unmodified): `link_rate_bps` serialisation gap, `max_added_latency_s` (requests clipped, FIFO excess counted as `latency_bound_violations`, never dropped/reordered), `inject_at()` time-driven dummies with simulation-clock checks, `emitted_record()` with per-packet ground truth (`is_dummy`, `orig_index`, `orig_time`, `orig_size`). New overhead fields `real_packets`, `clipped_delay_requests`, `latency_bound_violations` |
| `04_Implementation/obfuscation/` (new) | `padding.py` (uniform 0..P / pad-to-multiple of B, outbound only), `jitter.py` (U[0, J], outbound only), `dummy.py` (Poisson schedule over the capture span; sizes from training-row outbound sizes), `seeding.py` (generator per (seed, capture, mechanism) via `SeedSequence` + SHA-256 keys), `transform.py` (`Condition`, `transform_trace`: whole-trace replay, asserts no real packet lost/duplicated and byte accounting) |
| `04_Implementation/traffic/rewindow.py` (new) | Re-cuts every window with the ORIGINAL `anchor_ts` and `[−1 s, +30 s)` boundaries from the transformed trace (emission times), using the unchanged `feature_extractor`; dummies get mask = 1 (D26); 16 `gt_*` ground-truth arrays incl. boundary crossings (`gt_real_left`, `gt_real_entered`); drops `device_mac` |
| `04_Implementation/attackers/random_forest.py` | `METADATA_KEYS` ∪ `GROUND_TRUTH_KEYS` |
| `04_Implementation/evaluation/frozen_attackers.py` (new) | Loads saved RF / CNN (SHA-256 verified against the result JSON, class order checked), CNN normalisation from the result JSON (within-session `normalisation`, remote-holdout `normalisation.final_stage`); test rows from the ORIGINAL data |
| `04_Implementation/run_obfuscation_eval.py` (new) | Runner; aborts unless the `original` condition reproduces `windows.npz` features and every stored baseline test metric exactly; refuses to overwrite; window- and trace-level overhead; `summary.json` + `summary.md` |
| `05_Experiments/configs/obfuscation_eval.yaml` (new) | 15 conditions, simulator parameters (D31), seed 20261126 |
| `.gitignore` | + `02_Datasets/transformed/*` |
| `tests/test_replay_extensions.py`, `test_obfuscation_mechanisms.py`, `test_obfuscation_pipeline.py` (new) | 27 tests (1 real-data) |

### Design notes

* **Whole-trace, then re-window.** Mechanisms act on the full capture trace, so jitter can move
  packets across window boundaries and dummies also fall in idle time; windows are then cut
  exactly as in preprocessing. Re-cutting the stored traces with the identity transform
  reproduces all 3,383 / 3,980 stored windows bit-exactly (checked on every run).
* **Serialisation rule.** A queued real packet keeps `min(serialisation time of the previous
  packet, original gap)` behind its predecessor; written as `t0 + queue lag` to avoid
  floating-point round-off (an earlier form `last_emit + gap` differed from `t0` by 1 ulp and was
  caught by `test_serialisation_keeps_untransformed_replay_exact`).
* **Dummies interleaving.** A dummy scheduled at the same instant as a real packet is processed
  first. Dummies scheduled after the last real packet are still emitted (whole capture span).
* **Dummy sizes** come from outbound packet sizes at real positions of the protocol's training
  rows (union of event + background training rows of the verified devices); pooled over devices.
* **Padding cap.** Block padding whose target exceeds 1,514 B is clipped to 1,514 B (then not a
  block multiple); frames already above 1,514 B (29 in the data, D17) are never shrunk.

### Limitations

* Simulation only; no packets are sent on a network. Dummy injection is simulation-level.
* Cross-direction causality is not modelled (inbound responses are not delayed with their
  outbound requests); no TCP / retransmission feedback.
* Link rate (10 Mbit/s) and latency bound (50 ms) are assumptions (D31).
* Outbound-only mechanisms model a device-side shaper; inbound traffic is unchanged.
* Frozen-model evaluation measures a NON-ADAPTIVE attacker only (D33).
* One transformation seed per condition: variance due to transformation randomness is not
  measured yet.

## 2026-11-26 — Milestone 4: adaptive attackers, multi-seed transformations, activity-aware dummies (D34–D40)

Branch `feature/adaptive-attacker-evaluation` (from the Milestone 3 commit `e18d2e6`). No PPO / LLM
code. No change to raw data, processed datasets, splits, Milestone 2 checkpoints or Milestone 3 results.

| File | Change |
|---|---|
| `04_Implementation/obfuscation/activity.py` (new) | D36 scheduler: `recent_real_packets` (strictly causal count in `[t − W, t)` via `searchsorted`), `activity_rate`, `activity_schedule` (thinning of a λ_max Poisson process; sizes from the training-only distribution; outbound only) |
| `04_Implementation/obfuscation/transform.py` | `dummy_activity` mechanism (mutually exclusive with constant-rate `dummy`); optional `role` key → generators keyed `(seed, role, capture, mechanism)`; `role=None` keeps the Milestone 3 keys (M3 results unchanged; tested); per-trace `dummy_schedule` stats |
| `04_Implementation/evaluation/adaptive.py` (new) | `protocol_parts` (protocol parts + rows per role, on ORIGINAL data; asserts test ∩ train/val = ∅), `transform_roles` (each role transformed with its own stream; full-length role windows with NaN features outside the role's rows so a wrong-role read fails loudly), `adaptive_rf`, `adaptive_cnn` (same steps as the baseline `run_protocol`, built from its functions, with role-specific inputs; remote holdout keeps stage-1 / stage-2 inputs separate) |
| `04_Implementation/evaluation/stats.py` (new) | mean, sample sd, two-sided t-interval |
| `04_Implementation/run_activity_selection.py` (new) | D37 validation-only selection (train + val roles only; `assert "test" not in W`); pure `select()` rule |
| `04_Implementation/run_adaptive_eval.py` (new) | Designs T and M; per (mode, condition, transformation seed): role transforms, frozen evaluation, window/trace overhead, timing; per model seed: adaptive RF + CNN; identity condition must reproduce Milestone 2 exactly; activity conditions only from a selection file (SHA-256 recorded); `--resume`; never overwrites |
| `04_Implementation/make_adaptive_report.py` (new) | aggregation, Design T / Design M statistics, variance-source table, overhead / timing tables, per-class report, plots |
| `05_Experiments/configs/adaptive_eval.yaml` (new) | seeds, designs, activity grid and rule, storage flags |
| `requirements.txt` | + matplotlib 3.10.0 and its pinned dependencies (approved) |
| `tests/test_activity_scheduler.py`, `tests/test_adaptive_pipeline.py` (new) | 23 tests (1 real-data) |

### Design notes

* **Why role windows instead of one merged dataset.** In the remote-holdout protocol the
  `select_val` rows are validation inputs in stage 1 but training inputs (part of `train_all`)
  in stage 2. They must therefore come from the val stream in stage 1 and from the train stream
  in stage 2, which a single merged windows array cannot represent.
* **Within-session independence.** Train, val and test windows come from the same capture; each
  role transforms the whole trace with its own stream, so the obfuscation noise in test windows is
  independent of the noise the attacker was trained on.
* **Activity estimate.** Uses the original (pre-shaping) times of real packets in both directions,
  i.e. when the device-side shaper observes them; never dummies, labels or device identity.
* **Smoke validation (real data, before the full run).** Adaptive pipeline, `original` condition,
  model seed 42: RF and CNN test accuracy / macro-F1 equal the Milestone 2 values exactly in all
  four protocol × window-kind combinations.

### Execution and post-run changes

* Runs: selection `20261126_m4_actsel` (no candidate eligible; see experiment log) and final run
  `20261126_m4_adaptive` (114 cells, 82 transformation records; identity checks passed).
  Activity conditions were not run on test data because nothing was selected.
* `run_adaptive_eval.py`: the run-meta file name gained the modes and a timestamp, so that two
  processes on the same run id (one per protocol) do not write the same file.
* `make_adaptive_report.py`, after inspecting the first generated summary (no results changed,
  only presentation): (1) the Design T frozen-CNN column and plots now use the seed-42 frozen model,
  the same model seed as the Design T adaptive CNN (previously the five-model mean was set against a
  single adaptive seed, which made the original remote-event row look like a 9-point adaptive
  loss); (2) the Design M table lists only conditions that have five model seeds and pairs the five
  frozen CNNs with the five adaptive CNNs on the same transformed test traffic; (3) wall-clock
  outliers (> 10× median) are listed and medians shown; (4) plot legends / labels repositioned.
* Tests: full suite 270 passed (247 earlier + 23 new, incl. the real-data reproduction test),
  `05_Experiments/logs/20261126_m4_pytest.log`.

### Limitations

* Two attackers (RF, CNN) with fixed Milestone 1/2 hyperparameters; no hyperparameter search on
  obfuscated data and no Transformer. Adaptive results are lower bounds on an adversary.
* Remote-holdout validation is saturated (macro-F1 1.0), so CNN epoch selection and the activity
  selection metric carry little information for that protocol.
* Small test sets (remote event: 600 windows, 5 classes); 5 seeds per design; t-intervals are
  descriptive.
* Activity-aware scheduler: only the approved 8-setting grid; no setting met the budget, so its
  test-set behaviour is unknown (deliberately not measured).
* Simulation only: outbound-only shaping, assumed 10 Mbit/s link, no TCP / cross-direction effects.
