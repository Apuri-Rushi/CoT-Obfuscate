# CC-PPO adaptive-RF privacy evaluation: pre-registration

**Frozen 2026-11-29 14:07, before the full run.** Branch `feature/llm-cc-ppo-v2`; nothing committed. Approved design: `07_Documentation/cc_adaptive_rf_feasibility.md`, with approval decisions R1–R4.

This document will not be changed after the full run begins. Any deviation will be reported as a deviation.

## 1. Frozen inputs

| Item | Value |
|---|---|
| Code | `04_Implementation/run_cc_adaptive_rf.py`, SHA-256 `757c74ab…29063` |
| Config | `05_Experiments/configs/cc_adaptive_rf.yaml`, SHA-256 `1d100024…ba12ee` |
| Policies (frozen, no training) | CC Stage 2 checkpoints P3, P4 and P5 for seeds 42, 43, 44 (`05_Experiments/checkpoints/cc_ppo/20261127_cc_stage2/`); budget-aware heuristic (threshold 0.9, `dummy_medium` / `none`); uniform-feasible; no shaping |
| Context | P4: structured 7-d vector. P5: `cc_context_v2.json` PCA-8, **paraphrase 5** (the CC evaluation context). P3, heuristic, uniform and no shaping: no context |
| Profiles (R1) | generous/privacy-first (**primary**), tight/privacy-first, moderate/utility-first. CC reward configuration of each profile (λ_bal = 0.20327) |
| Safety | CCSession level-1 mask plus level-2 guard. Mask-violating requests are projected to `none` (counted). **Any overspend step or latency violation stops the run** |
| Rollouts | One continuous session per (instance, profile, block) over all 14 training blocks and all 14 validation blocks |
| Seeds | Session draws `SeedSequence([3701, replicate, profile, split, block])`, identical for all policies (common random numbers). Action sampling `default_rng([3801, replicate, profile, split, block])`. Replicate r ∈ {0, 1, 2} pairs PPO seed 42 + r with reference replicate r. No shaping is deterministic, so it has one replicate |
| RF attacker | Milestone 1 `rf_baseline.yaml` (SHA-256 `9e6abe71…`): 500 trees, `max_features` sqrt, balanced class weights, seed 42. **Not tuned.** One model per window kind (event, background) |
| Attackers | **unshaped_rf:** fit on unshaped training-block windows. **adaptive_rf (primary):** fit on the instance's policy-shaped training-block windows. **mixed_rf:** unshaped + uniform-shaped (the frozen proxy P₀'s rollout data, seed 1201) + policy-shaped training windows. All are scored on the instance's policy-shaped **validation** windows |
| Data | Training blocks for attacker fitting; validation blocks for scoring. **No test evaluation.** `load_setup` reads files that also contain test-period rows and packets. The split guard reads only the split labels and window timestamps, to prove disjointness. No test packet or feature is used |

## 2. Split-isolation guard

Run before any rollout and recorded in `split_guard.json`. It checks:
- every block's split;
- that all packets and reward windows lie inside their block;
- that every window row belongs to its block's split and capture;
- that no window of another split (train, val or test) overlaps a block;
- that blocks of the same capture are disjoint;
- that there are no train/val shared rows and no test rows used.

Additionally, each attacker asserts that **no validation window row is in its training data**.

**Smoke result:** 14 training blocks (1,491 window rows) and 14 validation blocks (480 rows); 0 overlap; 0 test rows used.

## 3. Primary hypothesis and comparison

- **H1:** under the generous/privacy-first profile, P4 reduces the **adaptive RF's macro-F1 on validation event windows** compared with no shaping.
- **Statistic:** D_r = F1(P4, replicate r) − F1(no shaping), for r = 0, 1, 2. The PPO seed is the independent unit, so n = 3. Report the mean, sd, Student-t 95 % CI (df = 2), two-sided p and Cohen's d_z.
- **Windows are not treated as independent observations.**

## 4. Secondary family (Holm–Bonferroni over these 9)

All use the adaptive RF and event windows unless stated otherwise.

| ID | Comparison | Profile | Kind / attacker |
|---|---|---|---|
| P4-heuristic | P4 − heuristic | generous/privacy-first | event / adaptive |
| P5-P4 | P5 − P4 | generous/privacy-first | event / adaptive |
| P4-P3 | P4 − P3 | generous/privacy-first | event / adaptive |
| P3-none | P3 − none | generous/privacy-first | event / adaptive |
| heuristic-none | heuristic − none | generous/privacy-first | event / adaptive |
| P4-none_background | P4 − none | generous/privacy-first | **background** / adaptive |
| P4-none_tight-privacy | P4 − none | **tight/privacy-first** | event / adaptive |
| P4-none_moderate-utility | P4 − none | **moderate/utility-first** | event / adaptive |
| P4-none_mixed | P4 − none | generous/privacy-first | event / **mixed** |

## 5. Reported without inference (descriptive)

For every (instance, profile, kind, attacker) cell:
- accuracy, macro-F1, weighted F1, per-class precision, recall and F1, the confusion matrix, and the classes never predicted;
- the unshaped-RF cells (non-adaptive reference).

Validation overhead per cell:
- added B/s, byte-overhead ratio;
- mean and max added latency, latency violations;
- steps over budget, refused events, projected requests;
- action shares and padding share.

## 6. Privacy claim rule (frozen)

A privacy improvement by P4 is claimed **only if** the primary comparison's 95 % CI lies entirely below 0 (that is, the CI upper bound is < 0), **and** it is reported together with P4's validation overhead (added B/s and byte-overhead ratio).

- Otherwise the conclusion is **"no demonstrated privacy improvement against an adaptive RF"**.
- Secondary comparisons are interpreted only with Holm-adjusted p < 0.05 and never upgrade the primary conclusion.
- Accuracy and macro-F1 measure fingerprinting performance in simulation. They are not a formal privacy guarantee.

## 7. Stop conditions

The run stops on any of:
- an overspend step;
- a latency violation;
- a non-finite feature;
- a failed split guard;
- a validation row in attacker training data;
- peak memory above 70 % of RAM.

## 8. Smoke test (engineering only; not used for any decision)

**Run `20261129_arf_smoke`:** P4_s42, generous/privacy-first, training block 0 plus the validation block of the same capture (amazon-plug).

- **Rollouts:** 13.3 s (training block 7,808 steps in 4.0 s; validation block 2,539 steps in 1.2 s).
- **Safety:** 0 over-budget steps, 0 latency violations, 0 refused events, 0 projected requests; maximum added latency 9.9 ms.
- **Spending:** P4 spent 88.9 B/s on validation (byte-overhead ratio 0.56), consistent with CC Stage 2 (≈ 87 B/s for this profile).
- **Outputs:** split guard, cell npz/json, uniform P₀ data and attack results were all produced.
- **Attacker phase:** 5.6 s. The smoke cell contains a single device class, so its F1 values are degenerate and meaningless. They are not reported as results.

**Runtime projection:** about 1,290 block rollouts (≈ 15–30 min on 4 workers) plus about 46 attacker cells (≈ 30–45 min).

## 9. Not performed (R4)

**Adaptive CNN evaluation of PPO-generated traffic was not performed.** It requires a separate packet-sequence export adapter (shaped session traces → 256-packet sequences consistent with the M4 `rewindow`), early stopping inside the training blocks, and additional compute. The M4 CNN results apply to fixed obfuscation schemes only.
