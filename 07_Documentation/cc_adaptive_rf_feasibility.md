# Adaptive RF privacy evaluation of the CC-PPO policies: feasibility and proposed design

Date: 2026-11-29.

**Status:** assessment only. **No code has been written and no compute has been launched.** Implementation needs approval.

**Verdict:** **feasible.** It reuses existing, tested components. It needs no PPO training and no test data. The CNN is not recommended for this round (§8).

## 1. Question

Do the frozen-proxy privacy gains of the CC-PPO policies survive a **Random Forest attacker retrained on traffic shaped by the same policy**?

**Policies:**
- P4 (structured context, seeds 42–44);
- P5 (LLM context, seeds 42–44);
- the budget-aware heuristic.

**References:**
- no shaping;
- uniform-feasible;
- optionally P3 (feature-only), to separate "context" from "PPO".

**Prior evidence.** M4 showed that adaptive attackers recover most of the loss caused by fixed obfuscation schemes. CC Stage 3 showed that P4's gain over its marginal control shrinks to +0.0017, CI [−0.0055, +0.0089], against a once-refitted proxy.

## 2. Reusable components

All checkpoints and results are read-only inputs.

| Purpose | File / function |
|---|---|
| Train and validation blocks | `rl/data.py: load_setup`, `build_blocks` (refuses any split except `train` / `val`) |
| Guarded simulator (budget layer) | `rl/cc_env.py: CCSession` (level-1 mask, level-2 guard, asserts zero excess) |
| Policy rollout over a whole block | `stage3_cc_refit.py: _p4_rollout` (continuous masked rollout plus seeded sampling); to be generalised to any MaskablePPO checkpoint, context mode, and the heuristic |
| Policies | CC checkpoints `05_Experiments/checkpoints/cc_ppo/20261127_cc_stage2/P{3,4,5}_s{42,43,44}.zip`; heuristic, uniform and constant from `run_cc_experiment.py: _policy` |
| Worker initialisation | `run_cc_experiment.py: _init` (pilot normaliser, λ_bal, LLM PCA table) |
| Context vectors | `context/profiles.py: structured_vector` (P4); `cc_context_v2.json: llm_table_pca`, **paraphrase 5** (P5, the evaluation paraphrase) |
| Shaped window features | `rl/environment.py: shaped_window_features` (39 summary features, cut exactly as the reward windows) |
| RF attacker | `attackers/random_forest.py: build_model` with the M1 `rf_baseline.yaml` parameters (fixed, not tuned on any split); per window kind, as in `rl/proxy.py` |
| Mixed / refit attacker | `rl/proxy.py: ProxyAttacker` plus the Stage 3 recipe (P₀ data plus policy-shaped training windows) |
| Leakage checks | `select_checkpoint.py: assert_validation_unseen` |
| Metrics | `evaluation/metrics.py: classification_metrics` (accuracy, macro-F1, per-class) |
| Statistics | `analyse_cc.py: t_ci`, `hier_boot`, `holm` |
| Overhead and safety | `CCSession.metrics()`: added bytes/s, byte-overhead ratio, mean and max added latency, latency violations, `steps_over_budget`, refused events |

**New files, nothing existing modified:**
- `04_Implementation/run_cc_adaptive_rf.py`;
- `05_Experiments/configs/cc_adaptive_rf.yaml`;
- `tests/test_cc_adaptive_rf.py`;
- `07_Documentation/cc_adaptive_rf_preregistration.md`.

**Outputs:** `05_Experiments/results/cc_adaptive_rf/<run>/`. This is a new family; historical runs are never written to.

## 3. How shaped traffic is generated

- For each policy instance (policy × PPO seed) and each evaluation profile, run **one continuous guarded rollout over every training block (14) and every validation block**. This is the Stage 3 procedure, applied to validation blocks as well.
  - Training-block windows become the attacker's training data.
  - Validation-block windows are the attacker's test data.
- **The policy is fixed.** P4 and P5 are the frozen Stage 2 checkpoints; nothing is trained or selected on these rollouts.
- **Stochastic masked sampling** as in the CC evaluation protocol, with new rollout seeds (proposed 3701 + PPO seed, per block). For the heuristic, uniform and no-shaping references, 3 rollout seeds (3701–3703) give the same n = 3 as the PPO seeds.
- **The attacker sees the defence it faces.** The same profile and context are used on training and validation blocks.
- **Profiles (decision R1).** Rollouts per instance scale with the number of profiles. Proposed primary set (training profiles only, spanning the budget range and the preference extremes):
  - **tight/privacy-first**;
  - **generous/privacy-first** (largest spend; the best case for privacy);
  - **moderate/utility-first**.

  Alternatives: all 9 profiles (≈ 3× the cost), or one profile drawn per block (Stage 3 style; cheapest, but confounds profile with block).

**Protocol difference from the CC reward evaluation:** whole-block rollouts here, versus 1,800 s episodes from random starts in the reward evaluation. It will be stated explicitly.

## 4. Leakage prevention

1. **Splits.** Blocks are built only for `train` and `val` (`build_blocks` raises for any other split). Every attacker training row comes from training blocks, and every evaluation row from validation blocks. Both conditions are asserted on the window row ids (`win_row`).
   - **Caveat to disclose:** `load_setup` reads the whole `windows.npz` and the full device-trace files, including test-period rows and packets, into memory. It then slices out train/val only. Test rows and packets are never used, transformed or evaluated, but they are *read from disk*. Earlier reports say "test data never loaded" (M5 extension, M6). The accurate wording is "read from disk, never used". See the claims list in the final-report outline.
   - Proposed new guard: immediately after `load_setup`, assert that no block contains a test row or a packet outside its train/val span, and log the check.
2. **Attackers.**
   - Fitted only on training-block windows.
   - `assert_validation_unseen` must report 0 overlap with the 480 validation windows.
   - No hyperparameter tuning: the M1 RF parameters and seed are used as is.
3. **Policies.** Checkpoints were trained on training blocks only (CC Stage 2). The validation blocks are already used for CC evaluation; no new selection is made on them.
4. **Context.** P5 uses the paraphrase-5 embedding, which never appeared in PPO training. No labels, device identities or capture identifiers enter the observation (unchanged CC code).
5. **No test evaluation.** Any final test evaluation needs separate approval after the design freeze.

## 5. Attackers and metrics

For each policy instance, profile and window kind (event, background):

| Attacker | Trained on | Evaluated on |
|---|---|---|
| **Unshaped RF** (frozen reference) | unshaped training-block windows (`win_X0`), M1 config and seed | policy-shaped validation windows |
| **Adaptive RF** (primary) | policy-shaped training-block windows only | policy-shaped validation windows |
| **Mixed / refit RF** (secondary) | unshaped + uniform-shaped + policy-shaped training windows (Stage 3 recipe, without cross-fitting, because evaluation is on validation) | policy-shaped validation windows |
| No-shaping baseline | adaptive RF on no-shaping traffic, which equals the unshaped RF (consistency check) | unshaped validation windows |

**Reported per cell:** accuracy, macro-F1, per-class F1, the confusion matrix, and the change against the no-shaping baseline.

**Overhead, latency and budget compliance** come from the same rollouts:
- added B/s; byte-overhead ratio;
- mean and max added latency; latency violations;
- `steps_over_budget` (must be 0 under the guard, and the session asserts it); refused events;
- action shares, including the padding share.

## 6. Statistics (to be pre-registered before any run)

- **Unit.** The PPO seed is the independent unit for P4 and P5 (n = 3). For the references, the rollout seed (n = 3). Windows are *not* independent samples.
- **Primary comparison.** Adaptive-RF macro-F1 (event windows, primary profile generous/privacy-first) of P4 versus no shaping, paired by seed index. Seed-level t-CI, df = 2, plus Cohen's d_z.
- **Secondary comparisons (Holm):**
  - P4 − heuristic;
  - P5 − P4;
  - P4 − P3 (if P3 is included);
  - background windows;
  - the other two profiles;
  - the mixed attacker.
- **Sensitivity.** Bootstrap over validation blocks (captures) within each seed.
- **Claim rule (pre-registered).** A privacy improvement is claimed **only if** the adaptive-RF macro-F1 reduction against no shaping has a seed-level CI entirely below 0 **and** the overhead is reported next to it. Otherwise the conclusion is "no privacy improvement against an adaptive RF".

## 7. Cost estimate

Scaled from measured runs: the CC Stage 3 refit diagnostic took 2,666 s in total; CC Stage 2 evaluation took about 600 worker-seconds per policy spec.

| Item | Estimate |
|---|---|
| Implementation: generalised rollout, attacker fitting and scoring, leakage guards, config, about 8 tests, pre-registration | **3–4 h** |
| Rollouts, primary design: 3 profiles × about 13 instances (P4 ×3, P5 ×3, P3 ×3 optional, heuristic / uniform / none ×3 rollout seeds) × (14 training + about 14 validation blocks) | ≈ 1,100 block-rollouts at about 30–60 s each on 4 workers: **≈ 2.5–4.5 h** |
| RF fitting (2 kinds × 3 attackers × about 39 cells, a few thousand windows each) | **≈ 0.5–1 h** |
| Analysis, tables, figures | **1–2 h** |
| Smoke run (1 instance, 1 profile, 2 blocks) before the full run | about 10 min |

**Cheaper option:** primary profile only (generous/privacy-first) and no P3. About 1–1.5 h of compute.

**RAM:** about 0.5 GB per worker. Keep 4 workers, keep browser and Discord closed, and keep the 70 % stop rule.

**Per-block rollout time is an estimate.** The smoke run will measure it before the full run starts.

## 8. CNN adapter

**Feasibility:** possible, but not straightforward.
- The M4 CNN pipeline (`attackers/cnn1d.py`, `attackers/sequence_data.py`, `evaluation/adaptive.py`) builds packet sequences from **whole-role transformed traces** (`transform_mode` → `rewindow`).
- A PPO adapter would need to export each guarded session's emitted packet trace (times, sizes, directions), re-window it into 256-packet sequences consistent with `rewindow`, and train the M2 CNN on training-block sequences with validation-only early stopping. That raises a new issue: validation is also the evaluation set, so early stopping would need a split inside the training blocks.
- **Cost:** about 4–6 h of implementation plus several hours of CNN training (M4 trained 5 seeds per condition).

**Recommendation:** do not implement in this round. Record "CNN adaptive evaluation not performed for PPO policies; M4 CNN results apply to fixed schemes only." Revisit only if the RF result is positive and time permits.

## 9. Decisions needed

| ID | Decision | Recommendation |
|---|---|---|
| R1 | Profiles: primary 3; or 1; or all 9 | 3 (tight/privacy-first, generous/privacy-first, moderate/utility-first), with generous/privacy-first as the primary |
| R2 | Include P3 (feature-only) | Yes, if the 3-profile budget allows; otherwise drop it |
| R3 | Approve implementation, then a smoke run, then the full run, with a pre-registration frozen before the full run | — |
| R4 | CNN | Defer (document) |
