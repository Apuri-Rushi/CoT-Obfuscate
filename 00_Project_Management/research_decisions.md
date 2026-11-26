# Research Decisions

| ID | Decision | Status |
|---|---|---|
| D01 | TinyLlama 1.1B Chat | Proposed |
| D02 | GGUF Q4_K_M | Proposed |
| D03 | all-MiniLM-L6-v2 | Proposed |
| D04 | PPO primary algorithm | Proposed |
| D05 | DQN, A2C, discrete SAC comparisons | Proposed |
| D06 | PingPong dataset (obtained under the UCI PingPong Acceptable Use Agreement; inspected and validated 2026-11-18) | Approved for use (non-profit research/education; see 07_Documentation/dataset_report.md §1) |
| D07 | UNSW-IoTraffic | Assessed from documentation; see D19 |
| D08 | Python traffic replay simulator | Proposed |
| D09 | Dummy packets, padding and jitter | Proposed |
| D10 | Simulation-first evaluation | Approved direction |
| D11 | Device identification as the primary attacker task | **Approved** (2026-11-18) |
| D12 | Event-category classification (within-device) | **Deferred**: category is perfectly confounded with capture session in local-phone data |
| D13 | Event vs. no-scripted-event detection as optional task | Proposed |
| D14a | Accept 14 device MAC mappings supported by official PingPong device-side IP evidence: 10 verified in the same capture, 4 verified via another capture of the same device (dlink-siren, tplink-bulb, wemo-insight-plug, wemo-plug; evidence method recorded per capture) | **Approved** (2026-11-18) |
| D14b | ecobee-thermostat fan, ecobee-thermostat hvac, nest-thermostat mappings remain unverified and are excluded from reported results | **Approved** (2026-11-18); mappings stay unverified |
| D15 | Event window: 1 s before and 30 s after the trigger | **Approved** (2026-11-18; chosen from train/val statistics only) |
| D16 | Packet sequence length: 256 | **Approved** (2026-11-18; chosen from train/val statistics only) |
| D17 | No normalisation or cap on captured device packet sizes | **Approved** (2026-11-18) |
| D17b | Simulator padding maximum: 1,514 bytes | **Approved** (2026-11-18) |
| D18 | Existing delay model (per-direction FIFO) retained temporarily; 4 known limitations documented (07_Documentation/milestone1_validation.md §5) | **Approved as temporary**; redesign required before obfuscation experiments — redesign approved as D27 (2026-11-26) |
| D19 | UNSW-IoTraffic as complementary dataset | **Deferred**: no download until the first PingPong baseline is established |
| D20 | ON/OFF (event-state) classification | **Not supported**: no event-state ground truth in the dataset |
| D21 | First attacker baseline: Random Forest on the 39 summary features, device identification over the 11 verified device identities; within-session and held-out remote-phone evaluations reported separately | **Approved** (2026-11-18) |
| D22 | 1D-CNN attacker uses CPU-only PyTorch 2.5.1 (pinned) | **Approved** (2026-11-19) |
| D23 | Remote-holdout CNN validation: deterministic local-only split by event order within each local capture (60/20/20, 1-event guard) selects the epoch count; retrain on all eligible local rows; remote test evaluated once | **Approved** (2026-11-19) |
| D24 | CNN experiments use five fixed seeds (42–46), reported as mean ± sample std | **Approved** (2026-11-19) |
| D25 | CNN input normalisation fitted inside the pipeline on real packet positions of the exact training rows (stored `scalers.npz` not used) | **Approved** (2026-11-19) |
| D26 | Attackers observe dummy packets as ordinary traffic: real and dummy packets both have CNN mask = 1 and both enter the RF summary features; mask = 0 only for zero-filled sequence positions. `is_dummy` and all other ground-truth fields are metadata (`METADATA_KEYS`) and never model inputs | **Approved** (2026-11-26) |
| D27 | Replay redesign (supersedes the temporary status of D18): optional serialisation gap `size*8/link_rate` (a queued real packet keeps gap `min(serialisation time of the previous packet, its original gap)`, so the untransformed replay stays exact; a dummy occupies the link for its full serialisation time); optional maximum added latency (requested delays clipped; FIFO-induced excess is never dropped or reordered, only counted as a violation); time-driven dummy injection during idle gaps. Defaults (`None`) keep the previous behaviour. Cross-direction causality remains unmodelled (no TCP state in the traces) | **Approved** (2026-11-26) |
| D28 | Padding (outbound only): uniform random 0..P bytes, or pad-up-to-multiple of B bytes; cap 1,514 B (D17b; never shrinks). Levels P, B ∈ {64, 128, 256} B | **Approved** (2026-11-26); initial, not optimised |
| D29 | Timing jitter (outbound only): non-negative delay ~ U[0, J], J ∈ {5, 10, 20} ms | **Approved** (2026-11-26); initial, not optimised |
| D30 | Dummy injection: outbound only, homogeneous Poisson process over the whole capture span, λ ∈ {0.1, 0.5, 1.0}/s; sizes drawn from the outbound packet sizes of the protocol's training rows only (pooled over the verified devices) | **Approved** (2026-11-26); initial, not optimised |
| D31 | Simulator parameters for obfuscation runs: link rate 10 Mbit/s, maximum added latency 50 ms (violations counted) | **Approved** (2026-11-26); assumptions — PingPong does not document link rates |
| D32 | Combined condition = medium level of all three mechanisms; run twice, with uniform (P = 128) and block (B = 128) padding, because "medium padding" has two policies | Implementation choice (2026-11-26), open to review |
| D33 | First obfuscation evaluation is a NON-ADAPTIVE attacker evaluation: frozen RF (run 20261118_m1_rf) and five-seed CNN (run 20261119_m2_cnn, seeds 42–46, each with its own saved training normalisation), original protocols and original test rows; no refitting on transformed data. Accuracy drops are not evidence of robust privacy | **Approved** (2026-11-26) |
| D34 | Adaptive attackers: RF and CNN retrained on obfuscated training traffic with the baseline pipelines, fixed hyperparameters, original splits / protocols / class order; train, val and test transformed with independent role-specific random streams (remote holdout: select_train and train_all → train stream, select_val → val stream, remote test → test stream); CNN normalisation fitted on transformed training rows; validation only for early stopping / epoch selection; the identity condition must reproduce Milestone 2 exactly | **Approved** (2026-11-26) |
| D35 | Seeds: Design T = 5 transformation seeds (1101–1105) × model seed 42 for all non-identity conditions; Design M = transformation seed T0 (1101) × model seeds 42–46 for original, dummy_medium and both combined conditions; frozen attackers on every transformation seed; mean, sample sd and 95 % t-interval, sources of variation reported separately, no significance claims | **Approved** (2026-11-26) |
| D36 | Activity-aware dummies: causal variable-rate Poisson (thinning), λ(t) = λ_min + (λ_max − λ_min)·min(1, n_W(t)/k), n_W = real packets (both directions, original arrival times) in [t − W, t); outbound only; own dummies ignored; injected through the simulator | **Approved** (2026-11-26) |
| D37 | Activity-aware setting selected on validation data only: 8-setting grid (λ_max ∈ {0.5, 1}, λ_min ∈ {0, 0.05}, W ∈ {10, 60} s, k = 5); eligible if pooled validation-window byte overhead ≤ 0.5 × constant-rate dummy_medium; lowest mean validation macro-F1 (RF, CNN × kinds × protocols); no relaxation if none qualifies; frozen before testing | **Approved** (2026-11-26) |
| D38 | Milestone 4 conditions: original, pad_uniform_medium, pad_block_medium, jitter_medium, dummy_low/medium/high (constant rate), combined_medium_uniform/block, dummy_activity, combined_activity (selected scheduler + uniform P = 128 padding + J = 10 ms jitter) | **Approved** (2026-11-26) |
| D39 | Storage: CNN checkpoints and all seed-level JSON kept (git-ignored); RF models and transformed windows not stored by default (deterministically regenerable; array digests recorded) | **Approved** (2026-11-26) |
| D40 | Reporting: frozen vs adaptive tables, overhead and timing tables, privacy–overhead plots, confusion matrices; accuracy / macro-F1 described as fingerprinting performance, not privacy guarantees; matplotlib 3.10.0 added (pinned) | **Approved** (2026-11-26) |

No proposed decision should be treated as experimentally validated until implementation and testing are complete.
