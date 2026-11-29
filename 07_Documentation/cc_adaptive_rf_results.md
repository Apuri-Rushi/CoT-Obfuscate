# CC-PPO adaptive-RF privacy evaluation: results

**Date:** 2026-11-29.
**Run:** `05_Experiments/results/cc_adaptive_rf/20261129_arf_full`.
**Pre-registration:** `07_Documentation/cc_adaptive_rf_preregistration.md` (frozen 14:07, SHA-256 `af5c4712…`, before the full run; unchanged since).
**Log:** `05_Experiments/logs/20261129_arf_full.log` (exit 0).

**Scope.** Validation blocks only. No PPO training, no test evaluation, no RF tuning. The PPO seed is the independent unit (n = 3). Accuracy and macro-F1 measure **fingerprinting performance in simulation**, not a formal privacy guarantee.

## 1. Integrity, safety and runtime

| Check | Result |
|---|---|
| Split guard | 14 training blocks (1,491 window rows) and 14 validation blocks (480 rows); 0 train/val overlap; 0 test rows used; no block overlapped by another split's window |
| Attacker isolation | Every attacker asserted that no validation row was in its training data. Passed for all 48 cells × 2 kinds × 3 attackers |
| Budget | **0 steps over budget** across all 1,344 block rollouts (training and validation) |
| Latency | **0 latency-bound violations**; maximum added latency 10.0 ms (bound 50 ms) |
| Reproduction check | No shaping + adaptive RF on validation event windows: macro-F1 0.995, accuracy 0.996 (n = 266). This **reproduces the Milestone 1 RF validation result exactly** (0.9952 / 0.9962) |
| Rollouts | 1,344 block rollouts plus 14 uniform-P₀ rollouts: 1,543 s on 4 workers; main-process peak RSS 359 MB |
| Attackers | 48 cells: 436 s; peak RSS 375 MB |
| Smoke run | `20261129_arf_smoke` (engineering only; not used) |

## 2. Primary result (pre-registered)

**P4 − no shaping**, generous/privacy-first profile, adaptive RF, validation event windows, macro-F1:

| Mean | sd | 95 % t CI (df = 2) | p (two-sided) | Cohen's d_z | Per PPO seed (42 / 43 / 44) |
|---:|---:|---|---:|---:|---|
| **−0.0498** | 0.0058 | **[−0.0642, −0.0354]** | 0.0045 | −8.58 | −0.0527 / −0.0536 / −0.0431 |

**Claim rule:** satisfied (CI upper bound < 0).

P4's validation overhead under this profile:
- 89.4 B/s, byte-overhead ratio 0.384;
- padding share 0.16;
- mean added latency below 1 ms; maximum 10 ms.

**Pre-registered conclusion.** Against an RF attacker retrained on P4-shaped traffic, P4 lowers device-identification macro-F1 on validation event windows **from 0.995 to 0.945** (−0.050), at **89 B/s (38 % byte overhead)**, in simulation.

## 3. Secondary family (Holm over 9)

| ID | Mean | 95 % CI | p | **Holm p** | Per replicate |
|---|---:|---|---:|---:|---|
| heuristic − none | −0.0608 | [−0.0787, −0.0429] | 0.0047 | **0.042** | −0.053 / −0.067 / −0.062 |
| P4 − none, mixed RF | −0.0373 | [−0.0545, −0.0201] | 0.0113 | 0.090 | −0.043 / −0.039 / −0.030 |
| P3 − none | −0.0323 | [−0.0577, −0.0070] | 0.0317 | 0.222 | −0.024 / −0.044 / −0.029 |
| P4 − none, tight/privacy-first | −0.0502 | [−0.1136, +0.0133] | 0.077 | 0.460 | −0.079 / −0.043 / −0.029 |
| P4 − P3 | −0.0175 | [−0.0415, +0.0066] | 0.089 | 0.460 | −0.028 / −0.010 / −0.014 |
| P4 − none, moderate/utility-first | −0.0322 | [−0.0892, +0.0248] | 0.136 | 0.544 | −0.058 / −0.014 / −0.024 |
| P4 − heuristic | +0.0110 | [−0.0131, +0.0351] | 0.188 | 0.563 | +0.000 / +0.014 / +0.019 |
| P5 − P4 | +0.0042 | [−0.0289, +0.0374] | 0.640 | 1.000 | +0.019 / −0.007 / 0.000 |
| P4 − none, background windows | −0.0011 | [−0.0452, +0.0430] | 0.927 | 1.000 | −0.018 / −0.002 / +0.017 |

**Only heuristic − none survives Holm.** After correction there is no evidence that:
- P4 beats the heuristic, P3 or P5;
- P4 reduces identification on background windows;
- the reduction holds against the mixed attacker;
- it holds in the other two profiles.

## 4. All cells

Validation, generous/privacy-first profile. Macro-F1 is the mean over 3 replicates; no shaping is deterministic.

| Policy | Event: adaptive RF | Event: mixed RF | Event: unshaped RF (frozen) | Background: adaptive RF | Background: unshaped RF | Added B/s | Byte-overhead ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| no shaping | 0.995 | 0.990 | 0.995 | 0.923 | 0.923 | 0.0 | 0.000 |
| P3 feature-only | 0.963 | 0.960 | 0.875 | 0.925 | 0.772 | 28.0 | 0.120 |
| P4 structured | 0.945 | 0.953 | 0.788 | 0.922 | 0.667 | 89.4 | 0.384 |
| P5 LLM | 0.950 | 0.950 | 0.857 | 0.917 | 0.732 | 46.7 | 0.201 |
| heuristic | 0.934 | 0.939 | 0.662 | 0.920 | 0.477 | 188.0 | 0.808 |
| uniform | 0.958 | 0.955 | 0.872 | 0.935 | 0.690 | 44.3 | 0.190 |

**Event adaptive-RF macro-F1 and spending in the other two profiles:**

| Policy | tight / privacy-first: F1 | B/s | moderate / utility-first: F1 | B/s |
|---|---:|---:|---:|---:|
| none | 0.995 | 0 | 0.995 | 0 |
| P3 | 0.963 | 27 | 0.966 | 28 |
| P4 | 0.945 | 49 | 0.963 | 26 |
| P5 | 0.954 | 38 | 0.963 | 25 |
| heuristic | 0.974 | 53 | 0.960 | 99 |
| uniform | 0.958 | 42 | 0.966 | 45 |

Figure: `plots/fig_arf_privacy_vs_overhead.png` (adaptive-RF event macro-F1 against added B/s, three profiles, range over replicates). Full per-class tables and confusion matrices: `attack_results.json`.

## 5. Interpretation and caveats

1. **The frozen (unshaped) RF greatly overstates protection.** For P4, unshaped-RF event F1 is 0.788 but adaptive-RF F1 is 0.945; for the heuristic, 0.662 against 0.934. This repeats M4: most apparent protection disappears once the attacker retrains.
2. **The remaining reduction is narrow.** **83 of P4's 91 event-window errors (91 %)** are confusions between the two Wemo plugs (wemo-plug ↔ wemo-insight-plug; per-class F1 0.97 → 0.71–0.74). The other 9 devices stay at F1 0.97–1.00.
   - Under the adaptive RF, P4 mainly makes two near-identical devices from the same vendor hard to tell apart. Device type and vendor remain identifiable.
   - The heuristic shows the same error pattern.
3. **No evidence of a context- or PPO-specific benefit.** Across policies and profiles, the reduction tracks the amount of cover traffic spent:
   - generous/privacy-first: P3 28 B/s (−0.032), uniform 44 B/s (−0.037), P5 47 B/s (−0.045), P4 89 B/s (−0.050), heuristic 188 B/s (−0.061);
   - P4 − P3 and P4 − heuristic are not significant after Holm.
   - This spending–reduction relation is descriptive, not a pre-registered test.
   - Under the adaptive RF, P4 reaches about the heuristic's reduction at about half its spending (89 vs 188 B/s). However, P4 − heuristic is not significant, so no efficiency claim is made.
4. **Background windows:** no reduction for any policy (adaptive F1 0.917–0.935 against 0.923 for no shaping).
5. **Mixed attacker:** P4 − none is −0.037 (Holm-adjusted p 0.09). An attacker that also trains on unshaped and uniform-shaped traffic is affected slightly less.

## 6. Limitations

- **Variance sources.** n = 3 PPO seeds; the CI covers policy-seed and rollout variance only. The RF model seed is fixed at 42 (pre-registered; M1 configuration), so RF training variance is not in the CI. M4 reported adaptive-RF spreads of about 0.1–0.6 macro-F1 points (EXP-2026-11-26-ADAPT). The no-shaping baseline is a single deterministic value.
- **Sample size.** 266 validation event windows, 19–38 per class, so per-class F1 is coarse (one window ≈ 0.03–0.05 of a class's recall).
- **Scope.**
  - Within-session protocol only. Simulation only.
  - Whole-block rollouts, which differ from the 1,800 s episodes of the CC reward evaluation.
  - RF on 39 summary features. **The adaptive CNN on packet sequences was not evaluated for the PPO policies** (R4: it needs a sequence export adapter); a sequence model may recover more.
  - Validation blocks were already used in the CC evaluation, but not for any choice in this experiment.
- **One attacker family.** The attacker is retrained once per policy and profile with fixed hyperparameters. A stronger adaptive attacker (tuned, ensemble or sequence-based) could reduce the effect further.
- **No formal privacy guarantee.**

## 7. Claim, as worded for the report

> In simulation on the PingPong within-session validation split, the structured-context CC-PPO policy (P4) reduced the macro-F1 of a Random Forest attacker retrained on P4-shaped traffic from 0.995 to 0.945 on event windows (−0.050, 95 % CI [−0.064, −0.035], 3 PPO seeds) under the generous/privacy-first profile, at 89 B/s (38 %) byte overhead. The reduction is almost entirely confusion between two same-vendor plugs. It was not significant against the heuristic, P3 or P5 after Holm correction, was absent on background windows, and was not established for the mixed attacker or the other two profiles. An adaptive CNN was not evaluated.
