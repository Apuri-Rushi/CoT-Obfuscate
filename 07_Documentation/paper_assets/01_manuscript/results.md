## 7. Results and discussion

### 7.1 Attacker baselines (RQ1)

![Figure 2](figures/fig2_attacker_baselines.png)

**Figure 2.** Test macro-F1 of the M1 RF (seed 42) and the M2 1D-CNN (mean ± sd over 5 seeds) on unshaped traffic. n = number of test windows. Source: `rf_baseline/20261118_m1_rf/*.json`, `cnn_baseline/20261119_m2_cnn/*__summary.json`.

**Table 1.** Unshaped-traffic baselines, test split.

| Protocol / windows | n | RF accuracy | RF macro-F1 | CNN macro-F1 (mean ± sd) |
|---|---:|---:|---:|---:|
| within-session / event | 278 | 0.975 | 0.967 | 0.944 ± 0.015 |
| within-session / background | 214 | 0.916 | 0.911 | 0.887 ± 0.006 |
| remote-holdout / event | 600 | 1.000 | 1.000 | 0.935 ± 0.070 |
| remote-holdout / background | 499 | 0.890 | 0.881 | 0.940 ± 0.053 |

Devices are highly identifiable from 30 s windows, especially event windows. The remote-holdout validation split is saturated (macro-F1 1.0), so CNN model selection there could not discriminate between seeds.

### 7.2 Frozen versus adaptive attackers (RQ2)

**Frozen attackers.** Fixed defences cut frozen-attacker accuracy. In the within-session event setting, medium-rate dummy injection (`dummy_medium`, 0.5 per s) lowers frozen RF **accuracy** from 97.5 % to 63.3 % and frozen CNN **accuracy** (mean of 5 seeds) from 95.6 % to 54.2 % (M3; Tables 1–2 report macro-F1), at 38.0 % window byte overhead (M3, one transformation seed). M4 Design T repeats the same transformation with five other transformation seeds and gives 38.7–40.4 % (mean 39.1 %, Table 2); the difference reflects only the random dummy draws.

Frozen results are not a privacy measure:
- Padding lowered RF accuracy but not CNN accuracy.
- In one remote background setting (`pad_block_high`), padding *raised* frozen CNN accuracy (mean of 5 seeds) from 94.3 % to 98.9 %.

![Figure 3](figures/fig3_frozen_vs_adaptive.png)

**Figure 3.**
- *(a) M4, within-session test macro-F1 for fixed schemes:* frozen M2 CNN, adaptive CNN (mean ± sd, 5 model seeds), adaptive RF. For "original", frozen and adaptive coincide by construction.
- *(b) CC-PPO policies, validation event windows, generous/privacy-first:* unshaped (frozen-type) RF against adaptive RF, mean of 3 replicates.

Sources: `adaptive_obfuscation/20261126_m4_adaptive/summary.json`, `cc_adaptive_rf/20261129_arf_full/attack_results.json`.

**Table 2.** M4 within-session test macro-F1 (%). Macro-F1 columns: Design M (transform seed 1101, model seeds 42–46). Window byte overhead: Design T (mean over 5 transformation seeds). For "original", the frozen and adaptive CNN values are identical by construction: no shaping is applied, so both are the M2 models evaluated on the same unshaped windows.

| Windows | Condition | Adaptive RF | Frozen CNN | Adaptive CNN | Window byte overhead |
|---|---|---:|---:|---:|---:|
| event | original | 96.7 | 94.4 ± 1.5 | 94.4 ± 1.5 | 0 % |
| event | dummy_medium | 92.0 ± 0.6 | 46.6 ± 10.1 | 92.3 ± 1.4 | 39.1 % |
| event | combined_medium_uniform | 92.7 ± 0.5 | 40.4 ± 6.8 | 92.4 ± 0.7 | 48.7 % |
| background | original | 90.9 ± 0.2 | 88.7 ± 0.6 | 88.7 ± 0.6 | 0 % |
| background | dummy_medium | 88.2 ± 0.3 | 26.1 ± 1.7 | 84.8 ± 2.3 | 106.1 % |

**Adaptive attackers.** Retraining recovers most of the loss (RQ2). Higher constant dummy rates buy little: within-session event adaptive-RF macro-F1 is 94.2 / 92.6 / 91.4 % at 0.1 / 0.5 / 1.0 dummies per second, while window overhead grows 7.9 → 39.1 → 77.8 %.

**Activity-aware schedules.** No candidate met the pre-stated selection rule. All 8 candidates cost 31.0–97.4 % overhead, and all had *higher* validation macro-F1 than the constant-rate reference.

This pattern matches the website-fingerprinting literature [5, 7].

### 7.3 PPO under a reward proxy and LLM context (RQ3; M5–M6)

**M5.** PPO did not beat its marginal-matched control:
- Pilot returns: PPO 0.028 / 0.020 / 0.019 against marginal 0.028 / 0.018 / 0.017 over rounds 1–3. The differences are within 1.5 SE.
- The budget-aware heuristic earned 0.082 / 0.073 / 0.069.
- The extension was stopped at round 4 by a pre-registered rule: stochastic PPO went over budget in 10 of 64 evaluation episodes (up to 538 s).
- Gate 5: **NO-GO**.

**M6.** LLM context was not supported: llm − none = +0.0130, CI [−0.0167, +0.0428]. No PPO variant scaled its spending with the budget, and 19–22 of 48 tight-budget episodes went over budget for every PPO variant. These failures motivated the hard safety layer and the preference-conditioned reward of CC-PPO.

### 7.4 CC-PPO (RQ3–RQ4)

![Figure 4a](figures/fig4a_cc_paired_differences.png)

**Figure 4a.** Pre-registered CC-PPO paired return differences: validation, seed-level mean, 95 % t-CI, 3 seeds; training profiles. The last row is P4 − marginal(P4) against the refitted proxy. Source: `cc_ppo/20261127_cc_stage2/analysis_stage2.json`.

![Figure 4b](figures/fig4b_cc_spending_by_profile.png)

**Figure 4b.** Added bytes per second by operator profile for P3, P4, P5 and the heuristic, against each profile's budget (validation means). Held-out profiles are marked.

**Table 3.** CC-PPO pre-registered comparisons (CC return; validation; 3 seeds; Holm over 7 secondary tests).

| Comparison | Mean | 95 % CI | Holm-adjusted p |
|---|---:|---|---:|
| **P4 − P3 (primary)** | **+0.0119** | [+0.0030, +0.0208] | — (p = 0.029) |
| P4 − marginal(P4) | +0.0042 | [+0.0023, +0.0062] | 0.069 |
| P3 − marginal(P3) | +0.0041 | [+0.0012, +0.0070] | 0.088 |
| P5 − P4 | −0.0122 | [−0.0205, −0.0040] | 0.088 |
| P5 − P5s | +0.0041 | [+0.0015, +0.0066] | 0.088 |
| P3 − P2 | +0.0042 | [+0.0018, +0.0067] | 0.088 |
| P3 − heuristic | −0.0115 | [−0.0141, −0.0089] | 0.019 |
| P4 − heuristic | +0.0004 | [−0.0094, +0.0102] | 0.863 |
| P4 − marginal(P4), **refitted proxy** | +0.0017 | [−0.0055, +0.0089] | (criterion 7) |
| P4 − P3, **held-out profiles** (descriptive) | −0.0024 | [−0.0204, +0.0156] | — |

**What holds:**
- **Safety:** 0 overspend steps and 0 latency violations for every guarded policy and control. The M6 PPO run without the layer (P1) overspent on 20,148 steps.
- **Context use:** P4 uses structured context to change its spending. For privacy-first profiles it spends about 50, 62 and 87 B/s at the tight, moderate and generous budgets, whereas P3 stays near 25 B/s.

**What does not hold:**
- **Criterion 3 failed:** P4 does not significantly beat its own action frequencies after Holm correction.
- **Criterion 7 failed:** the gain over the marginal control vanishes against a refitted proxy.
- **No generalisation** to held-out profiles.
- **Utility-first profiles:** every PPO policy scored below "no shaping", meaning none learned to stay idle.
- **Heuristic comparison.** On CC return, the budget-aware heuristic significantly outperformed the feature-only PPO (P3 − heuristic = −0.0115, CI [−0.0141, −0.0089], Holm p 0.019). P4 was not significantly different from the heuristic (+0.0004, CI [−0.0094, +0.0102], Holm p 0.863); equivalence was not tested. Structured context therefore brought PPO level with a simple rule on this metric, not beyond it.

Because the preference changes the reward, P4 > P3 shows that the agent **can use** context. It is not evidence of a novel context benefit.

### 7.5 Adaptive-RF evaluation of the CC-PPO policies (RQ4)

**Integrity checks:**
- The split guard found 0 overlap and 0 test rows used.
- Attacker isolation (no validation window in any attacker's training data) was asserted for every attacker.
- 1,344 block rollouts with 0 overspend and 0 latency violations; maximum added latency 10 ms.
- No shaping reproduces the M1 RF validation result exactly (event macro-F1 0.995, accuracy 0.996).

**Table 4.** Primary result (pre-registered): P4 − no shaping, adaptive RF, validation event windows, generous/privacy-first. The PPO seed is the unit. Cohen's d_z from three seeds is highly unstable; interpret it alongside the CI.

| Mean Δ macro-F1 | sd | 95 % t-CI (df = 2) | p | d_z | Per seed (42 / 43 / 44) |
|---:|---:|---|---:|---:|---|
| **−0.0498** | 0.0058 | **[−0.0642, −0.0354]** | 0.0045 | −8.58 | −0.053 / −0.054 / −0.043 |

**The claim rule is satisfied**: P4 lowers adaptive-RF macro-F1 from 0.995 to 0.945, at 89.4 B/s (byte-overhead ratio 0.384).

**CI scope.** The no-shaping baseline is deterministic (a single value, macro-F1 0.995), and every adaptive RF was trained with the fixed M1 seed 42. The CIs in Tables 4 and 5 therefore capture variation across the three policy replicates only, not attacker-training variance, and may be narrower than CIs that included it. Robustness of the effect to attacker-seed variation was not tested, and we do not claim it.

**Table 5.** Secondary family, adaptive RF, event windows, generous/privacy-first unless stated. Holm correction over 9 tests.

| Comparison | Mean Δ | 95 % CI | Holm-adjusted p |
|---|---:|---|---:|
| heuristic − none | −0.0608 | [−0.0787, −0.0429] | **0.042** |
| P4 − none, mixed RF | −0.0373 | [−0.0545, −0.0201] | 0.090 |
| P3 − none | −0.0323 | [−0.0577, −0.0070] | 0.222 |
| P4 − none, tight/privacy-first | −0.0502 | [−0.1136, +0.0133] | 0.460 |
| P4 − P3 | −0.0175 | [−0.0415, +0.0066] | 0.460 |
| P4 − none, moderate/utility-first | −0.0322 | [−0.0892, +0.0248] | 0.544 |
| P4 − heuristic | +0.0110 | [−0.0131, +0.0351] | 0.563 |
| P5 − P4 | +0.0042 | [−0.0289, +0.0374] | 1.000 |
| P4 − none, background windows | −0.0011 | [−0.0452, +0.0430] | 1.000 |

**Table 6.** Validation, generous/privacy-first: macro-F1 by attacker, and overhead (mean of 3 replicates; no shaping is deterministic).

| Policy | Event, adaptive RF | Event, mixed RF | Event, unshaped RF | Background, adaptive RF | Added B/s | Byte-overhead ratio |
|---|---:|---:|---:|---:|---:|---:|
| no shaping | 0.995 | 0.990 | 0.995 | 0.923 | 0.0 | 0.000 |
| P3 | 0.963 | 0.960 | 0.875 | 0.925 | 28.0 | 0.120 |
| P4 | 0.945 | 0.953 | 0.788 | 0.922 | 89.4 | 0.384 |
| P5 | 0.950 | 0.950 | 0.857 | 0.917 | 46.7 | 0.201 |
| heuristic | 0.934 | 0.939 | 0.662 | 0.920 | 188.0 | 0.808 |
| uniform | 0.958 | 0.955 | 0.872 | 0.935 | 44.3 | 0.190 |

**Interpretation:**
1. **The frozen-type RF strongly overstates protection.** Unshaped-RF F1 against P4 is 0.788, against 0.945 for the adaptive RF; for the heuristic, 0.662 against 0.934. This repeats M4.
2. **The remaining reduction is narrow.** Pooled over the three evaluated profiles and three seeds, **83 of P4's 91 adaptive-RF event-window errors are confusions between wemo-plug and wemo-insight-plug** (generous/privacy-first 31 of 34; tight/privacy-first 32 of 34; moderate/utility-first 20 of 23). In the primary generous/privacy-first profile, the per-class F1 of the two Wemo plugs falls from 0.97 to 0.71–0.74 (seed means), while the other nine devices stay at F1 0.97–1.00, so device type and vendor remain identifiable. The heuristic shows the same pattern (generous/privacy-first: 38 of 41 errors).
3. **No evidence that PPO or context beats simpler shaping.** P4 − P3, P4 − heuristic and P5 − P4 are all non-significant after Holm. Descriptively, the reduction rises with spending (P3 28 B/s: −0.032; uniform 44: −0.037; P5 47: −0.045; P4 89: −0.050; heuristic 188: −0.061). This relation was not a pre-registered test.
4. **No detectable effect on background windows.** P4 − no shaping on background windows is −0.0011 (CI [−0.0452, +0.0430], Holm p 1.000).
5. **Mixed attacker.** On event windows, against the mixed RF, P4 − no shaping is −0.0373 (CI [−0.0545, −0.0201]); it is not significant after Holm (p 0.090).

