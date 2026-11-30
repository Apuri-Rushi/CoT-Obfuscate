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

## 2026-11-26 — Milestone 5, Gate 2: RL environment, observations, actions and reward (D41–D46)

Branch `feature/ppo-traffic-shaping` from the M4 commit `681176e`. No PPO training performed. No
change to M1–M4 code or behaviour (all 270 earlier tests pass unchanged).

**Dependencies.** A dry run without constraints resolved stable-baselines3 2.9.2, which requires
torch >= 2.8 and would have upgraded torch 2.5.1 → 2.14.1; rejected. With torch held at 2.5.1 the
resolver chose stable-baselines3 2.8.0 (torch >= 2.3) and gymnasium 1.2.3. Installed exactly five
new packages (gymnasium 1.2.3, stable-baselines3 2.8.0, Farama-Notifications 0.0.6, pandas 2.3.3,
pytz 2026.6); `pip freeze` before / after differs only by these; `pip check` clean. Pinned in
`requirements.txt` together with the already-installed cloudpickle 3.1.3 and typing_extensions 4.16.0.

| File | Content |
|---|---|
| `04_Implementation/rl/actions.py` | D42 action table; strict `action_spec` validation |
| `04_Implementation/rl/observation.py` | D43 `TrafficObserver` (built from times / sizes / directions only), 28-value vector, `ObservationNormaliser` |
| `04_Implementation/rl/shaping.py` | `make_draws` (pre-drawn, action-independent random requests), `PolicyShaper` (per-interval actions through `TrafficReplay`) |
| `04_Implementation/rl/reward.py` | D44 components with units; `RewardConfig` |
| `04_Implementation/rl/proxy.py` | D45 cross-fitted RF proxy; temporal folds |
| `04_Implementation/rl/data.py` | train / val blocks with overlap assertions; reward windows; size distribution; B_ref; `load_setup` |
| `04_Implementation/rl/environment.py` | `Session` (shared step logic), `ShapingEnv` (Gymnasium), `rollout_block`, constant / uniform / marginal-matched policies |
| `05_Experiments/configs/ppo_shaping.yaml` | Gate 2 configuration |
| `tests/test_rl_environment.py` | 37 tests (1 real-data) |
| `07_Documentation/milestone5_audit.md` | Gate 1 audit, approved version |

### Design notes

* **One code path.** Training episodes and continuous whole-block rollouts both use `Session`;
  evaluation (Gate 5) will use the same `PolicyShaper`.
* **Structural leakage prevention.** A training environment receives only training blocks: the
  packets of `[capture start, first non-train window start)` (asserted to overlap no other
  split's window). Validation, guard and test traffic and the remote-phone captures are never
  loaded into it. `build_blocks` refuses `split="test"`.
* **Common random numbers.** Padding / jitter requests and dummy candidates are drawn before the
  episode, independently of the actions, so policies differ only through their decisions;
  the `none` action everywhere reproduces the original trace and stored window features exactly
  (tested on synthetic and real data).
* **Window scoring time.** A reward window is scored at the first decision time >= its end; at
  that time its emitted content is final (anything processed later is emitted later).

### Checks on real data (environment checks only; no training)

* 14 training blocks (verified-device captures), 30.5 h, 88,933 packets, 1,491 reward windows;
  14 validation blocks, 9.9 h, 480 windows. B_ref = 215.5 B/s (M4 trace-level dummy_medium: 215.3).
* Gymnasium and SB3 `check_env` pass. Throughput: about 2,660 steps/s without proxy, about 855
  steps/s with 500-tree proxy scoring (single process).
* With a proxy fitted only on UNSHAPED training windows, a uniform-random policy already earns a
  privacy term of 0.22–0.57 per episode (5 episodes): the frozen-attacker effect of M3. This is
  why D45 requires the round-0 proxy to be trained on random-policy-shaped traffic; it is a
  check of the reward pipeline, not a result.

### Unresolved / for Gate 3

* At episode start the agent's own history and rolling budget are zero; during continuous
  evaluation they carry over from earlier traffic. This train / evaluation difference is
  bounded by the 600 s budget window and will be examined in Gate 3.
* Reward component magnitudes for no-shaping, random and fixed-action policies are measured at
  Gate 3 (before any PPO run); the current weights are the approved values.
* Gate 2 tests: 37 passed; full suite 307 passed (`05_Experiments/logs/m5_gate2_pytest.log`).

## 2026-11-27 — Milestone 5, Gate 3 and corrections R1–R3 (D47)

* Gate 3 tooling: `run_gate3_validation.py`, `make_gate3_tables.py`, `make_gate3_revalidation_tables.py`;
  configs `ppo_gate3.yaml` (first run, unchanged) and `ppo_gate3_revalidation.yaml`. Added
  `rl.environment.shaped_window_features` and `ProxyAttacker.predict`.
* R1: `episode_s` 1,800 s (config and `RewardConfig` default). `Session(scored_from=…)` and
  `ShapingEnv(policy_warmup_s=…)` implement an optional same-policy warm-up on real traffic (default off;
  warm-up steps reward 0, excluded from metrics).
* R2: `reward.budget_term(excess_now, cfg) = -kappa * (E / B_max) / episode_steps`; `step_reward` no longer takes
  the previous excess. Session metrics add `integrated_excess_fraction_s` and `mean_excess_fraction`.
* R3: `ProxyAttacker.fit(..., rows=…)` rejects a window in both folds and records `train_rows`;
  `p_true` / `predict(..., rows=…)` refuse to score a window with a model trained on any version of it; the
  environment and `unshaped_p0` always pass the original rows.
* Tests: 45 in `tests/test_rl_environment.py` (hand-calculated R2 examples, R1 default, warm-up, R3 safeguard);
  full suite 315 passed. Synthetic tests use 600 s episodes for speed; the 1,800 s default is tested separately.
* Limitation: the remaining initial-state mismatch of zero-initialised episodes (first 600 s) is documented in the
  Gate 3 report §10.5; the warm-up's effect on PPO training is untested.

## 2026-11-27 — Milestone 5, Gate 4: PPO pilot (D48)

* `train_ppo_pilot.py`: adversarial rounds (train → checkpoint → evaluate vs P(k−1) → refit P(k) on accumulated
  cross-fitted data → held-out proxy check → re-evaluate vs P(k) → mismatch diagnostic → pre-registered stop
  checks). SB3 PPO with `DummyVecEnv` + `VecMonitor`; the same model continues across rounds; after each refit
  the new proxy is installed in every environment and all episodes restart.
* `make_pilot_report.py`: reward curves, PPO diagnostics, action-family shares, proxy refit, actions by activity;
  `tables.md`.
* `run_gate3_validation.py` extended without changing Gate 3 behaviour: `ppo` policy type (argmax, or sampling
  with the caller's seeded NumPy RNG so stochastic rollouts are reproducible), proxy file per worker pool,
  fitted normaliser in rollouts, recent-activity log.
* Smoke-run findings fixed before the pilot: argmax evaluation of a near-uniform policy shows one action
  (collapse check and refit traffic moved to the stochastic policy); SB3 writes the last update's `train/*`
  metrics only at the next dump (explicit `logger.dump` after each round).
* Tests: 47 in `tests/test_rl_environment.py`; full suite 317 passed.

## 2026-11-27 — Milestone 5, Gate 4 extension (D48.1–D48.6)

* `select_checkpoint.py`: D48.3 validation selection — paired dR_context (PPO stochastic − marginal-matched built
  from the checkpoint's own validation action frequencies, same segments and seeds), Student-t CI, eligibility
  (0 latency violations, 0 s over budget), explicit validation-unseen check against every proxy model's training
  rows; raw return and argmax reported but not used for selection.
* `diagnose_reward_snr.py`: read-only D48.4 diagnostic (GAE advantage statistics, per-action advantages,
  explained variance, window contributions, credit delay, constant actions vs P_0/P_3, context rules vs their
  marginal-matched controls, minimal detectable effect).
* `train_ppo_extension.py`: rebuilds the pilot refit data / proxies from recorded seeds and checks equality,
  continuation reproducibility check, adversarial rounds 4–6 resumed from the pilot checkpoint, D48.5
  comparisons, D48.6 stop checks (incl. stochastic budget violation), final validation selection.
* `make_extension_report.py`: combined pilot + extension tables and plots.
* `run_gate3_validation.py`: `activity_rule` policy; `_episodes` accepts a block key (train / val only, anything
  else raises).
* Tests: 4 new in `tests/test_rl_environment.py` (paired statistics, leakage detection, test-block refusal,
  activity rule on unnormalised counts).
* Limitation: round-4 training ran at ~380 steps/s (pilot ~1,000); cause not investigated.

## 2026-11-27 — Milestone 6: minimum viable LLM context pipeline (D49)

* Environment audit: Python 3.10.11, torch 2.5.1+cpu (unchanged), Intel i5-13420H (12 threads, AVX2, no
  AVX-512), 15.7 GB RAM, no GPU, 43 GB free disk. New packages installed with every existing package pinned
  (diff of `pip freeze`: additions only). llama-cpp-python 0.3.38 (prebuilt CPU wheel) fails at backend
  initialisation with Windows error 0xc000001d (illegal instruction; AVX-512 build on an AVX2-only CPU);
  0.3.2 and 0.2.90 prebuilt wheels load the model; 0.3.2 pinned.
* Models (git-ignored `03_Models/`): TinyLlama-1.1B-Chat-v1.0 GGUF Q4_K_M (TheBloke repo revision 52e7645b,
  file SHA-256 9fecc3b3…, 668,788,096 bytes); all-MiniLM-L6-v2 (revision 1110a243).
* `04_Implementation/context/`: `schema.py` (operator profile; allowed fields only; forbidden-name and
  unknown-field rejection; budget level must match an approved D44 fraction), `llm.py` (TinyLlama via
  llama.cpp, greedy, state reset before every call, model hash verified, no template fallback),
  `encoder.py` (MiniLM, L2-normalised 384-d), `pipeline.py` (content-addressed cache of descriptions and
  embeddings; cache hits are flagged, latencies are never invented).
* Determinism finding: without `reset()` two identical greedy calls gave different text (llama.cpp prompt-cache
  reuse changes the numerical path); with `reset()` outputs are identical across calls and processes.
* `rl/context_env.py`: `MultiBudgetContextEnv` (subclass; `ShapingEnv` and the 28-value observation are
  unchanged): per-episode budget level, context modes none / llm / shuffled / numeric, context vector constant
  per episode, both budget draws made in every mode so all modes share episode segments and shaping draws.
* `build_context_embeddings.py` (real inference, determinism and latency checks) and
  `run_context_experiment.py` (4 conditions trained in parallel, validation-only evaluation).
* Tests: `tests/test_context_pipeline.py` (21; 20 with mock models / synthetic traces, 1 `real_model` test with
  real TinyLlama + MiniLM inference); new pytest marker `real_model`.

## 2026-11-27 — CC-PPO (D50), branch `feature/cc-ppo`

* Backup before implementation: all 44 uncommitted files (byte-verified zip), the tracked diff, git status and HEAD in
  `../CoT-Obfuscate_backups/m6_wip_<timestamp>/` (outside the repository; SHA256SUMS recorded). Branch created with
  `git switch -c` (working tree unchanged; nothing committed or pushed).
* Dependency: `sb3-contrib==2.8.0` (dry run with every installed package pinned: only sb3-contrib added).
* `rl/safety.py`: remaining budget R_t, padding cost, `GuardedShaper` (event-level guard; asserts that simulator and
  guard byte accounting agree), causal outbound-rate bound, decision-time mask. `rl/cc_env.py`: `CCSession`
  (guarded; asserts zero excess), `CCEnv` (profiles, preference-conditioned overhead weight, projection of masked
  requests to `none` with requested / executed logging, context modes). `context/profiles.py`: 9-profile schema,
  structured / numeric encodings. M5 / M6 environments and reward code unchanged.
* `build_cc_context.py` (real TinyLlama paraphrases + MiniLM + PCA + distinguishability), `stage0_cc_rewards.py`
  (lambda calibration + analytic old-vs-new comparison), `run_cc_experiment.py` (MaskablePPO training, validation-only
  evaluation, every control through the same safety layer, peak-memory probe), `analyse_cc.py` (paired seed-level
  statistics, hierarchical bootstrap, Holm), `stage3_cc_refit.py` (criterion-7 proxy refit diagnostic).
* Stage 0 revision (before any policy result): TinyLlama `max_tokens` 48 -> 128 (96 % of v1 outputs truncated before
  the preference clause); v1 kept.
* Tests: `tests/test_cc_safety.py` (34, incl. 18 randomised zero-overspend property cases), `tests/test_cc_analysis.py`
  (5). One test expectation corrected during development (a zero-cost dummy step is correctly feasible at zero budget).
* Evaluation scheduling split by profile (rng keyed by the global profile index): verified byte-identical results.
* Post-Stage 2 fixes:
  * `stage3_cc_refit.py`: the trajectory-identity check compared rows by position, but the source rows are ordered by profile split. The smoke run reported a false mismatch, while all 18 trajectories were identical when matched by key. The check now matches by (segment, profile). This was fixed before the full Stage 3 run.
  * `make_cc_figures.py`: the y-axis starts at 0, and held-out profiles are labelled.
* Results and the verdict (pre-registered criteria not met: criteria 3 and 7 fail) are in `07_Documentation/cc_ppo_report.md` and EXP-2026-11-27-CC.

## 2026-11-29 — LLM-CC-PPO v2, Stages 0–2, branch `feature/llm-cc-ppo-v2`

* **Backup before branching:** `../CoT-Obfuscate_backups/v2_prebranch_20261129_122458/`.
  * Contents: 852 files (59 modified or untracked source/doc files, plus git-ignored results, checkpoints, logs and private configs); 844 MB, zipped to 190 MB.
  * Verification: every member re-read and compared by SHA-256, 0 mismatches. A binary tracked-diff patch was also saved; its reverse-apply check passed.
  * The branch was created with `git switch -c`. The working tree was unchanged, and nothing was committed.
* **Stage 0 audit:** `07_Documentation/llm_cc_ppo_v2_stage0_audit.md` (read-only).
* **New code:**
  * `context/grounded.py`: grounded prompt with slot prefill, deterministic validator (7 categories), deterministic fallback, audit record, E7 extraction prompt, extraction validator and rule baseline.
  * `context/corruptions.py`; `run_v2_context.py` (pilot, generate and analyse phases); `tests/test_v2_context.py` (27 tests).
  * Nothing existing was modified apart from the documentation logs.
* **Pilot-driven design changes** (development seeds only, before the freeze):
  * slot prefill, because TinyLlama could not emit the slot line;
  * first non-empty line kept, and the truncation flag applied to that line only;
  * a minimum of 3 guidance words.
* **Frozen hashes:** `grounded.py` a1ec3984…, `corruptions.py` 1f94551a….
* **Limitation:** the validator is lexicon- and rule-based. Measured recall on real errors is 0.60; garbled words and paraphrased invented semantics pass.

## 2026-11-29 — CC-PPO adaptive-RF privacy evaluation (approved R1–R4), branch `feature/llm-cc-ppo-v2`

**New files** (nothing existing modified apart from the documentation edits listed below):
- `04_Implementation/run_cc_adaptive_rf.py`, with three phases:
  - *rollout:* guarded continuous sessions per instance, profile and block;
  - *attack:* unshaped, adaptive and mixed RF;
  - *analyse:* the pre-registered paired statistics.
- `05_Experiments/configs/cc_adaptive_rf.yaml`.
- `tests/test_cc_adaptive_rf.py`, 13 tests:
  - 6 synthetic: instance matrix, seed independence, attacker isolation and determinism, leakage refusal, overhead weighting, analysis and claim rule;
  - 7 real-data: split guard plus tampering, and guarded rollouts of all 6 policy types on 600 s block slices (zero overspend, determinism, no-shaping features identical to the unshaped features).
- `07_Documentation/cc_adaptive_rf_feasibility.md` and `cc_adaptive_rf_preregistration.md` (frozen before the full run).

**Split-isolation guard** (`split_guard`):
- checks the block split, packet and window spans, and that window rows belong to their block's split and capture;
- checks that no window of another split (including test, timestamps only) overlaps a block, that blocks of one capture are disjoint, and that no train/val rows are shared;
- each attacker also asserts that no validation row is in its training data.

**Reused unchanged:** `rl/data.load_setup`, `rl/cc_env.CCSession`, `rl/environment.shaped_window_features`, `run_cc_experiment._init` / `_policy`, `run_gate3_validation._rollout_features` (uniform P₀ data), `attackers/random_forest.build_model` (Milestone 1 configuration), `evaluation/metrics.classification_metrics`, `analyse_cc.t_ci` / `holm`.

**Documentation corrections (approved).** In the M5-extension report (2 cells) and the M6 report (1 sentence), "test data never / not loaded" was replaced by "read from disk as part of shared files; never used, transformed or evaluated". The original line endings were kept, and the diff against the backup is limited to those lines.

**Not done (R4):** adaptive CNN evaluation of PPO traffic. It needs a packet-sequence export adapter.

**Tests:** full suite 421 passed (408 + 13).

## 2026-11-29 — Paper-readiness corrections, Phases 1–2 (audit S2, S3, T1, R4; S1, S4, S5, T2), branch `main`

Baseline `main` @ `f6c51bd`. Source: `07_Documentation/paper_readiness_audit.md`. Text and file-naming changes only: no experiment was run, no test data were used, and no archived result, table value or figure content was changed.

**Phase 1 (confirmed errors):**
- **S2** (§7.6): the M4 test-split *window byte overhead* (up to 78 %) and the adaptive-RF validation-split *session byte-overhead ratio* (0.38) are now named and defined separately and stated to be not directly comparable. The abstract and conclusion say "session byte overhead".
- **S3** (§4.2): "four attackers" became "five attacker roles", matching the five-row table.
- **T1:** figures renumbered by first appearance: old Fig. 5a/5b became Fig. 4a/4b (§7.4); old Fig. 4 became Fig. 5 (§7.6). Image tags, captions, file names (`git mv`, content unchanged) in `paper/figures/`, `paper_assets/02_figures/{final,previews}/`, both `make_paper_figures.py` scripts, `paper/figures/figure_data.json` keys, `figure_manifest.md` and `claim_to_evidence_mapping.md` were updated. `figure_data_200dpi_snapshot.json` is historical and keeps the old numbering (noted in the manifest).
- **R4** (Reproducibility): branch `main`, with `paper_assets` paths for the figure script, figure data and evidence inventory.

**Phase 2 (disclosures):**
- **S1:** §7.5 gains a "CI scope" paragraph, and the §9 CI-scope bullet is extended. The no-shaping baseline is deterministic and the RF seed is fixed at 42, so the CIs capture policy-replicate variation only. Robustness to attacker-seed variation is explicitly not claimed.
- **S4:** the Table 4 caption and a §9 bullet note that d_z from three seeds is unstable and should be read with the CI.
- **S5:** §2 and §9 state that Holm correction is applied within each study's secondary family (7 CC-PPO, 9 adaptive-RF), that primary tests are not adjusted, and that there is no correction across studies.
- **T2:** the Table 2 caption now names Design M for macro-F1 and Design T for window byte overhead, and explains that frozen = adaptive CNN for "original" by construction.

**Validation (each phase separately):**
- `generate_paper.py --split`, `--check-only` and `--figure-prefix`: the 9 sections reassemble identically to the manuscript; 7 figures referenced, none missing; 7 tables; citations [1]–[18].
- `make_paper_tables.py`: Tables 1–7 OK. Table CSVs, `table_check.json` and `statistical_results.md` are byte-identical. Only the captions of `table2.md` and `table4.md` changed (Phase 2).
- `make_paper_figures.py` (Phase 1; reads archived results only): plotted values for Figs 2, 3 and 6 are identical to the original figure data. All PNGs are byte-identical. The regenerated PDFs differed only in `/CreationDate`, so the committed PDF bytes were kept under the new names.
- Every image link resolves in `paper/` and in the build copy. `paper/` and `paper_assets/01_manuscript/` manuscripts are byte-identical. No table row changed, and no new numerical value was introduced (0.38 is the rounding of the archived 0.384).
- `pytest`: 421 passed (after Phase 1; Phase 2 changed documentation only).

**Not changed:** the reference [1] title, the DOIs, the release of results (R1–R3), venue formatting (P1–P3), and the `paper_assets/01_manuscript` image-link issue (T3). Nothing was committed or pushed.

## 2026-11-30 — Paper-readiness corrections, Phase 3: bibliography and citations (audit C1–C4), branch `main`

Baseline `main` @ `f6c51bd`; the Phase 1–2 changes are preserved and uncommitted. Bibliography and §2 text only: no experiment was run, and no result, table value or figure was changed.

**Verification sources:**
- Publisher-deposited **Crossref** records for [1], [3], [16] and [20]–[23]: DOI, title, every author, volume, issue and pages were compared string by string. These were **not** checked directly on IEEE Xplore or the ACM Digital Library.
- The official Hugging Face model card for [19].
- The official sb3-contrib repository (`CITATION.bib`, README) for the MaskablePPO citation.
- OpenAlex, for the KimeraPAD abstract.
- DBLP returned a bot-check page and was not used.

**Changes:**
- **C1:** [1] title corrected to "Packet-Level Signatures for Smart Home Devices" (NDSS 2020, DOI 10.14722/ndss.2020.24097); arXiv:1907.11797 is now listed as a separate technical report.
- **C2:** [3] DOI 10.1109/TMC.2018.2866249 added in place of the DBLP link; [16] DOI 10.1145/3571730 confirmed and the full author list given.
- **C3:**
  - §2: MaskablePPO is cited [11, 12]. The implementation is in `sb3-contrib` 2.8.0; [11] supports the masking method; [12] is the SB3 paper that the package maintainers ask users to cite.
  - The `all-MiniLM-L6-v2` description is cited to its model card [19] (revision `1110a243…`, as in the project configs); [15] now supports only the Sentence-BERT sentence.
- **C4:** a new §2 paragraph cites:
  - [20] Amoeba and [21] KimeraPAD (RL-based);
  - [22] Mockingbird (adversarial traces, not RL);
  - [23] PrivacyGuard (ACM TOIT 2024; smart-home IoT, GAN-assisted signature learning, LSTM injection, partial reshaping).

  The paragraph states that only [20] and [21] use RL, and that no experimental comparison was made.
- **Not added:** Surakav and DeTorrent (verified, but not needed); RUDOLF and FRUGAL (no verifiable record).
- **Files:**
  - both manuscripts and both `references.md` copies;
  - section working copies and build copies (regenerated);
  - `citation_audit.md` and `citation_mapping.md` (16 rows renumbered for the inserted paragraph, 7 rows added);
  - `final_submission_checklist.md` and `paper_assets/README.md`;
  - both evidence-inventory copies;
  - `paper_readiness_audit.md`.

**Validation:**
- `generate_paper.py --split`, `--check-only` and `--figure-prefix`: identical reassembly; 7 figures, none missing; 7 tables; citations [1]–[23] all used.
- The manuscript list and `references.md` both hold exactly [1]–[23].
- `make_paper_tables.py`: Tables 1–7 OK.
- SHA-256 of all figure files, figure data, table files, `table_check.json` and `statistical_results.md` is unchanged.
- No archived result file was written.
- Both manuscript copies, both reference copies and both evidence-inventory copies are byte-identical.
- All 33 citation-mapping rows point at lines that contain their citations.

Nothing was committed or pushed.

## 2026-11-30 — Paper-readiness corrections, Phase 4 (R1 data-availability statement), branch `main`

Baseline `main` @ `f6c51bd`; the Phase 1–3 changes, including the 12 staged figure renames, are preserved and uncommitted.

**Read-only audit (R1–R3, T3, T4):**
- **Private mapping:** `05_Experiments/configs/private/device_mappings.yaml` (git-ignored; 14 device MACs plus official evidence) is required by preprocessing. It can be rebuilt from the dataset, as documented in `reproducibility.md` under "Private device mapping".
- **Tracked files:** no tracked file contains a real device MAC. The MAC-like strings in 5 test files were compared in memory, without printing, and none match the mapping.
- **Results tree:** no text file in `05_Experiments/results/` contains a MAC, IP, local path or capture name.
- **Data-derived files:** `.npz` features and shaped windows, and `.joblib` models, are dataset-derived and remain private.
- **R2:** findings recorded, no change made yet.
- **R3:** findings recorded, no change made yet. Figs 4a, 4b and 5 have only source paths in `figure_data.json`.
- **T3, T4:** findings recorded, no change made yet. All 7 PDFs use Type 3 fonts.

**Change (R1, owner-worded):** in both manuscript copies, "## Reproducibility" was replaced by "## Reproducibility and data availability", covering data, code, evidence, figures and tables, traceability and scope. The statement says that aggregate analysis outputs are retained by the authors and are not in the public repository. No results were released.

**Validation:**
- `generate_paper.py --split`, `--check-only` and `--figure-prefix`: identical reassembly; 7 figures; 7 tables; citations [1]–[23].
- `make_paper_tables.py`: Tables 1–7 OK.
- Figure, table and statistics files are byte-identical.
- Both manuscript copies are byte-identical.

Nothing was committed or pushed.

## 2026-11-30 — Paper-readiness corrections, Phase 4 completed (R1–R3, T3, T4), branch `main`

Baseline `main` @ `f6c51bd`. Documentation, manuscript-text and file-copy changes only: no experiment was run, no figure was regenerated by these steps, and no result, metric or claim was changed.

**Decisions and status:**
- **R1, addressed by manuscript statement** (entry above): "Reproducibility and data availability", worded by the owner. It documents the PingPong AUA and the private-mapping restrictions. No aggregate analysis outputs were released.
- **R2, addressed:** §7.7 now quotes the archived v2 E4-T (template-only) between-profile cosine, **0.846–0.981, mean 0.918**, from `05_Experiments/results/llm_cc_ppo_v2/20261129_v2_ctx/metrics.json` → `representation.E4T_template_only_384.between_profile_cosine` (min 0.8463, max 0.9810, mean 0.9182; read only). The unarchived v1 value 0.968–0.995 was removed from the manuscript and remains only in the historical `llm_cc_ppo_v2_stage0_audit.md`. Updated: the `claim_to_evidence_mapping.md` row (now ✔ archived) and note, the `final_submission_checklist.md` item, and the README open item.
- **R3a, addressed:** a "What a fresh clone can and cannot regenerate" section was added to `paper_assets/README.md` and to both `reproducibility.md` copies (repository-relative paths). It covers each generation script's required inputs, the committed authoritative outputs, and the fact that full reruns need the dataset, the mapping and compute. The manuscript statement's pointer to `paper_assets/README.md` is now accurate. README accuracy fixes:
  - the stale manuscript SHA-256 was removed;
  - `figure_data.json` is described accurately (plotted values for Figs 2, 3 and 6; source paths only for 4a, 4b and 5);
  - a row was added for `01_manuscript/figures/`.
- **R3b, not implemented:** the aggregate analysis files remain private and are not released.
- **R3c, deferred:** no plotted values were added to `figure_data.json`.
- **T3, addressed:** the 7 final PNGs were copied to `paper_assets/01_manuscript/figures/`; all 7 are byte-identical to `02_figures/final/`. `generate_paper.py` is unchanged, and no `build/figures/` was created. The README documents the build copies:
  - `cot_obfuscate_paper_assembled.md` is a byte-for-byte verification artifact. It intentionally keeps its relative `figures/` paths and is not independently renderable from `build/`.
  - `cot_obfuscate_paper_with_figure_paths.md` is the render-ready copy, and its 7 links resolve.
- **T4, open:** camera-ready recommendations (Type 3 fonts in all 7 PDFs, sizing and readability, duplicate in-figure titles, Fig. 1 vector redraw, legends and panel layout, colour distinction) remain outstanding until the target venue and template are selected.

**Validation (before commit):**
- Both manuscript copies are byte-identical. Splitting and reassembly produce identical manuscript content, and the assembled build copy equals the manuscript byte for byte.
- Citations [1]–[23] are consistent across the text, the manuscript reference list and `references.md`.
- `make_paper_tables.py`: Tables 1–7 pass. Figure, table and statistics files are unchanged.
- Image links resolve in the authoritative manuscripts, the section files and the render-ready build copy.

**Snapshot incident:**
- On 2026-11-30, at a modification time of 01:21:47, all files in `07_Documentation/paper/figures/` were observed to have been regenerated: 7 PNGs and `figure_data.json`. Figs 1, 2, 3 and 6 were pixel-identical but carried different PNG metadata; the `figure_data.json` keys were reordered. None of the commands run in this work session wrote to that folder, and the origin of the regeneration is unknown.
- With the owner's approval, the committed bytes of the four affected PNGs were restored from `HEAD`, and `figure_data.json` was restored with the intended Phase 1 key order. All 8 snapshot files were verified against the hashes recorded at the start of Phase 4. `make_paper_figures.py` was not run.

**Privacy:** no dataset, PCAP, processed or shaped window, `.npz`, `.joblib`, model, checkpoint, private mapping, private validation file, experiment output or aggregate analysis file was released or committed.

## 2026-11-30 — Phase 5.2 scientific-consistency corrections (X1–X6, L1–L5) and title, branch `main`

Baseline `ce61cda`. Text corrections only: no experiment was run (Option 3, owner decision: archived results are frozen), and no result, metric, figure, table value or conclusion was changed.

- **Title** (owner-approved): "Budget-Guarded Adaptive Traffic Obfuscation for IoT Privacy: A Reinforcement Learning Approach", in both manuscripts, `abstract.md`, the build copies, `paper_assets/README.md` and `final_report_outline.md`.
- **X1:** the "83 of 91" Wemo errors are now stated as pooled over the three profiles, with per-profile counts read from the archived confusion matrices (31/34, 32/34, 20/23); the generous/privacy-first per-class F1 is kept separate; heuristic 38/41.
- **X2:** the background effect (−0.0011, Holm 1.000) and the mixed-RF event effect (−0.0373, Holm 0.090) are now two separate items.
- **X3:** §7.4 adds the heuristic comparison (P3 − heuristic −0.0115, Holm 0.019; P4 − heuristic +0.0004, Holm 0.863; equivalence not tested).
- **X4:** M3 38.0 % (transform seed 20261126) is reconciled with M4 Design T 38.7–40.4 %, mean 39.1 % (seeds 1101–1105): same `window_overhead()` scope, different random draws.
- **X5:** macro-F1 is stated as the primary metric; accuracy is labelled wherever it is used.
- **X6:** definitions added for the original M5 reward (D44), marginal(X), uniform-feasible and the 48 × 1,800 s validation segments. B_ref is defined as the training added-bytes rate of constant `dummy_medium`.
- **L1–L5:** CC-5 added to Table 7 as not discriminating; the mapping row updated to [1]–[23]; the stale date line removed; the abstract metric wording fixed; the data-processing-inequality sentence made precise.
- **Supporting files:** both evidence-inventory copies and 4 mapping changes in `claim_to_evidence_mapping.md` (X1 rows 33 and 94, L2, and 4 new rows for X2–X4).
- **Not changed:** `cc_adaptive_rf_results.md` (historical milestone report, preserved as evidence).

**Validation:**
- Split and reassembly are identical, and both manuscripts and both evidence copies are byte-identical.
- Citations [1]–[23] are consistent, and all 28 image links resolve.
- Tables 1–7 pass. Only `table7.md` changed (the CC-5 row).
- Figures, table CSVs, `table_check.json`, statistics and snapshot files are unchanged.
- Every number new to the manuscript is traced to the archive, a config or a pre-registration.

Nothing was committed or pushed.

## 2026-11-30 — Correction to the Phase 5.2 entry above: evidence files restored externally, then re-applied

The Phase 5.2 entry above is kept as written. It is accurate again only after the following correction.

- **What happened:** after the Phase 5.2 edits, at a modification time of 11:40:16, two files were found restored to their `ce61cda` (HEAD) content. The cause was not established, and it was not a command run in this work session. The files were `07_Documentation/paper/evidence_inventory_and_claim_audit.md` (X1 line lost) and `paper_assets/05_evidence/claim_to_evidence_mapping.md` (X1–X4 and L2 mapping updates lost). The `paper_assets` evidence copy kept its X1 line, so the two synchronized copies differed.
- **Re-applied (owner-approved, Option 1):**
  - Mapping: the exact Phase 5.2 edits (saved edit file `p52_map.json`): X1 rows 33 and 94; a new X2 row (background −0.0011, Holm 1.000; mixed-RF event −0.0373, Holm 0.090); L2 [1]–[23]; new X3 (P3 − heuristic / P4 − heuristic) and X4 (38.0 % against 38.7–40.4 %) rows. Row 94 additionally gives device-level F1.
  - Evidence inventory (`paper/` copy, then copied to `paper_assets/`): the X1 line now states that 83/91 is pooled over the three profiles, gives the per-profile counts 31/34, 32/34 and 20/23, and the generous/privacy-first per-class F1 (seed means): wemo-plug 0.713 and wemo-insight-plug 0.740, against 0.973 and 0.974 without shaping; the other nine devices 0.973–1.000. This is fuller wording than the first X1 line, which it replaces in both copies.
- **Verified against the archive before writing** (`cc_adaptive_rf/20261129_arf_full/attack_results.json`, read only): all counts and F1 values above, and the heuristic's 38/41.
- **Validation:** both evidence copies are byte-identical again, and both evidence copies and the mapping agree on X1–X4 and L2. No result, figure, table value or other asset was changed. Nothing was committed or pushed.
- **Open issue (found during this validation; not fixed, pending owner decision):** the same 11:40:16 event also rewrote the authoritative manuscript `07_Documentation/paper/cot_obfuscate_paper.md`. It is byte-identical to the pre-Phase-5.2 snapshot: new title, but none of the X1–X6 or L1–L5 corrections. The `paper_assets` manuscript copy and its section files still hold the validated corrected text (sha256 `ab15c9fe…`). The two manuscript copies therefore differ in 28 lines, and the `paper/` manuscript does not yet agree with the evidence files and mapping. The title-update report of the same day wrongly stated that the two manuscript copies were identical; the check it relied on compares the section files only with the `paper_assets` copy.

## 2026-11-30 — Authoritative manuscript restored (resolves the open issue above)

- **Restoration (owner-approved):** `07_Documentation/paper_assets/01_manuscript/cot_obfuscate_paper.md` (validated Phase 5.2 version, sha256 `ab15c9fe…`) was copied exactly over `07_Documentation/paper/cot_obfuscate_paper.md`, with no manual edits. A safety copy of the overwritten pre-Phase-5.2 text was kept in the session scratchpad. **The two manuscript copies are now byte-identical**, and the open issue in the entry above is resolved.
- **Validation (each check run separately):**
  - manuscripts byte-identical: pass;
  - split and reassembly (9 sections identical, sha256 `ab15c9fe…`): pass;
  - build copies regenerated, assembled copy == authoritative manuscript: pass;
  - figures in order 1, 2, 3, 4a, 4b, 5, 6; 28 must-resolve image links, 0 missing: pass;
  - Tables 1–7 OK; table captions 1–7 present; figures, table CSVs, `table_check.json`, statistics and snapshot unchanged (only `table7.md` differs from HEAD, by the approved CC-5 row): pass;
  - title exact in all 5 manuscript and build files: pass;
  - X1–X6 and L1–L5 consistent across the manuscript, both evidence copies (byte-identical) and the claim-to-evidence mapping: pass (14 checks);
  - citations [1]–[23] consistent across the text, the manuscript reference list and `references.md`: pass;
  - **`04_references/citation_mapping.md` line numbers: FAIL.** All 33 rows point to stale manuscript line numbers: 30 rows are off by −2 (L3 removed the date line and a blank line) and 3 rows by +3 or −1 (lines inserted by X3 and X6). The citation numbers and claims in the mapping are correct; only the line pointers are stale. This was introduced by the Phase 5.2 edits, not by the restoration, and was not caught then because this check was not run in Phase 5.2. **Not fixed; pending owner decision.**
- No experiment result, dataset, model, figure or numerical value was changed. Nothing was committed or pushed.

## 2026-11-30 — Citation-mapping line pointers fixed; Phase 5 paper assets finalized

- **Fix (owner-authorized):** in `paper_assets/04_references/citation_mapping.md`, the 33 stale manuscript line pointers (left over from the Phase 5.2 L3, X3 and X6 edits) were renumbered with an explicit per-row map, not a blanket offset. Each row was verified individually: the target line contains every cited number and the row's claim keywords. Where a citation appears on several lines ([1], [5, 7], [9], [11, 12], [18], [20, 21]), the row's claim decided the line. Only the line-number cells changed; the rest of every row is byte-identical.
- **Final audit (all pass):**
  - manuscripts byte-identical; the 9 section files match;
  - split, reassembly and build generation;
  - Tables 1–7 OK (`make_paper_tables.py`);
  - figures, table CSVs, `table_check.json`, statistics and snapshot unchanged;
  - the CC-5 row in Table 7 preserved;
  - the title exact in every manuscript, build and documentation file, and the old title nowhere;
  - citation-mapping pointers 33/33;
  - citations [1]–[23] consistent, and the reference copies identical;
  - X1–X6 and L1–L5 consistent across the manuscript, the synchronized evidence copies and the mapping (15/15);
  - figure captions 1, 2, 3, 4a, 4b, 5, 6; table captions 1–7; 28 image links, 0 missing.
- The open issue in the citation-mapping entry above is resolved. No experiment, result, dataset, model, figure or numerical value was changed.
