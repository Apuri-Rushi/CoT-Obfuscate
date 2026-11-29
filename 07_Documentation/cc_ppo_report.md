# CC-PPO report (D50): context-conditioned, budget-safe PPO

Date: 2026-11-27. Branch: `feature/cc-ppo` (not committed). Pre-registration: `07_Documentation/cc_ppo_preregistration.md`.

The pre-registration was frozen before training. Its SHA-256 (`884fb6be…`) was recorded in the Stage 2 run metadata, and the file was still identical after the analysis.

**Data:** training blocks for learning; validation blocks for evaluation. **No test data were used.** All numbers are simulation results from the PingPong replay simulator against a Random Forest reward proxy. They are not measurements of a deployed system and give **no formal privacy guarantee**.

## 1. Verdict

**The pre-registered success criteria are NOT met.** Two of the seven criteria fail.

| # | Criterion | Result | Status |
|---|---|---|---|
| 1 | Zero overspend, all PPO policies | 0 overspend steps; 15 PPO runs × 432 validation episodes | **Pass** |
| 2 | No latency violations | 0 | **Pass** |
| 3 | P4 − marginal(P4) > 0, Holm-adjusted p < 0.05 and CI lower bound > 0 | +0.0042, CI [+0.0023, +0.0062]; raw p 0.012, **Holm-adjusted p 0.069** | **Fail** |
| 4 | Primary P4 − P3: seed-level CI lower bound > 0 | +0.0119, CI [+0.0030, +0.0208], p 0.029, d_z 3.33 | **Pass** |
| 5 | Overhead within budget | Guaranteed by the safety layer, so not discriminating; the overhead ratio is reported in §4 | Not discriminating |
| 6 | Primary difference has the same sign in all seeds | 3 of 3 (+0.0109, +0.0090, +0.0159) | **Pass** |
| 7 | P4 − marginal(P4) still has CI lower bound > 0 against a refitted proxy | +0.0017, CI [−0.0055, +0.0089], p 0.41 | **Fail** |

**What can be claimed:**
- The safety layer (level-1 action mask plus level-2 all-or-nothing guard) gave **exact budget compliance**. All trained policies and all controls had zero overspend steps.
- For comparison, the original M6 PPO (P1) run without the layer had **20,148** overspend steps over the same episodes.
- A context-conditioned policy (P4) **can use structured operator context**. It earns a higher CC reward than the same agent without context (P3), consistently in all three seeds.

**What cannot be claimed:**
- That P4 learned a sequential, state-dependent strategy that is better than its own action frequencies (criterion 3 fails after the Holm correction).
- That its advantage reflects real privacy rather than exploitation of the frozen reward proxy (criterion 7 fails).
- **Any benefit of the LLM representation.** LLM context (P5) is *worse* than structured context (P4).
- Any context benefit on held-out profiles.

## 2. Formulation (recap; details in the pre-registration and D50)

**Reward.** Per-profile CC reward: privacy term − λ(ω) · normalised overhead, with
- λ(privacy-first) = 0;
- λ(balanced) = λ_bal = **0.20327**;
- λ(utility-first) = 2 · λ_bal.

λ_bal was calibrated on training segments only and then frozen.

**Profiles.** 9 profiles: budget fraction {0.25, 0.5, 1.0} × B_ref (215.5 B/s) × 3 preferences. Two profiles are never trained on: moderate/balanced and generous/utility-first.

**Safety layer.**
- *Remaining budget:* R_t is computed from the trailing 600 s window of executed bytes.
- *Level-1 mask:* forbids any action whose predicted cost, ĉ(a) = D_t(a) + P(a) · n̂_t, exceeds R_t.
  - D_t(a) comes from the defender's own pre-drawn dummy schedule, so the mask is causal.
  - n̂_t is the maximum number of outbound packets in any 1 s bin over the last 60 s.
- *Level-2 guard:* refuses any event that would overspend. It refuses the whole event and never clips it.
- *Fallback:* `none`. Requests the mask forbids are projected to `none` and recorded.
- *Same layer for every policy:* every trained policy and every control (marginal, uniform, heuristic) runs through it. P1 is the only exception, as a historical reference.

**Policies.**
- P2: old reward (ε = 0.01), no context.
- P3: CC reward, no context.
- P4: CC reward plus a 7-d structured context vector.
- P5: CC reward plus PCA-8 of MiniLM embeddings of TinyLlama paraphrases.
- P5s: P5 with the context of an independently drawn profile.

**Training.** MaskablePPO (sb3-contrib 2.8.0), pilot hyperparameters, 491,520 steps per run; seeds 42, 43, 44.

## 3. Stage 0 and Stage 1 (before the experiment matrix)

**Stage 0** (`20261127_cc_stage0`; analytic, training segments only):
- **Old reward:** the budget-penalty term explains 90–102 % of return variance for overspending policies. This motivated the hard safety layer.
- **Safety layer:** 0 overspend for every policy.
- **Red flag:** under the CC reward with λ > 0, constant `pad_medium` ranks first for the balanced and utility-first profiles. This was declared in the pre-registration as a padding-exploitation risk.
- **LLM context v2 (TinyLlama, max_tokens 128):**
  - 2 % truncated outputs; the preference is mentioned in 87 % of outputs and the budget in 94 %;
  - held-out paraphrase identification is 22 %, against 11 % chance;
  - within-profile cosine similarity is 0.83, against 0.85–0.98 between profiles. **A weak representation.**

**Stage 1 gate** (`20261127_cc_stage1`; seed 42, P4 only): **passed.**
- P4 − marginal(P4) = +0.0051, segment-level CI [+0.0026, +0.0076];
- 0 overspend, 0 latency violations, finite training, maximum action share 0.17.

## 4. Stage 2 results (`20261127_cc_stage2`; 3 seeds; 48 validation segments × 9 profiles)

**Analysis.** Paired comparisons with the seed as the independent unit (n = 3, t-interval with df = 2). The hierarchical bootstrap (seeds, then segments) is a sensitivity check. Unless stated, comparisons use the 7 training profiles. Holm correction is applied over the 7 secondary tests.

| Comparison | Mean | 95 % t CI | p | Holm p | d_z | Bootstrap CI | Per-seed means |
|---|---:|---|---:|---:|---:|---|---|
| **P4 − P3 (primary)** | **+0.0119** | [+0.0030, +0.0208] | 0.029 | — | 3.33 | [+0.0081, +0.0162] | +0.0109 / +0.0090 / +0.0159 |
| P3 − marginal(P3) | +0.0041 | [+0.0012, +0.0070] | 0.025 | 0.088 | 3.55 | [+0.0024, +0.0059] | +0.0043 / +0.0029 / +0.0052 |
| P4 − marginal(P4) | +0.0042 | [+0.0023, +0.0062] | 0.012 | 0.069 | 5.32 | [+0.0025, +0.0060] | +0.0051 / +0.0035 / +0.0042 |
| P5 − P4 | −0.0122 | [−0.0205, −0.0040] | 0.024 | 0.088 | −3.69 | [−0.0160, −0.0087] | −0.0118 / −0.0091 / −0.0157 |
| P5 − P5s | +0.0041 | [+0.0015, +0.0066] | 0.020 | 0.088 | 3.99 | [+0.0022, +0.0058] | +0.0048 / +0.0029 / +0.0045 |
| P3 − P2 | +0.0042 | [+0.0018, +0.0067] | 0.018 | 0.088 | 4.29 | [+0.0025, +0.0059] | +0.0054 / +0.0038 / +0.0036 |
| P3 − heuristic | −0.0115 | [−0.0141, −0.0089] | 0.003 | **0.019** | −11.05 | [−0.0165, −0.0064] | −0.0104 / −0.0125 / −0.0115 |
| P4 − heuristic | +0.0004 | [−0.0094, +0.0102] | 0.86 | 0.86 | 0.11 | [−0.0057, +0.0061] | +0.0004 / −0.0035 / +0.0044 |

**Low power.** With n = 3, the smallest attainable p is limited, so several consistent effects (all bootstrap CIs exclude 0) do not survive Holm. This is the pre-declared power caveat. It does not change the verdict: the criteria are not reinterpreted.

**Held-out profiles** (descriptive only):
- P4 − P3: −0.0024, CI [−0.0204, +0.0156];
- P5 − P4: −0.0098, CI [−0.0155, −0.0040];
- P4 − marginal(P4): +0.0019, CI [−0.0053, +0.0090].

**The context advantage of P4 does not transfer to unseen profile combinations.**

### Policy-level metrics (validation, all 9 profiles; mean of the 3 seeds where seeded)

| Policy | Return | Added B/s | Overhead ratio | Mean / max added latency (ms) | Latency violations | Overspend steps | Padding share |
|---|---:|---:|---:|---|---:|---:|---:|
| P2 old reward | −0.0038 | 45.6 | 1.30 | 0.7 / 10 | 0 | 0 | 0.23 |
| P3 feature-only | +0.0034 | 27.0 | 0.74 | 0.8 / 10 | 0 | 0 | 0.27 |
| **P4 structured** | **+0.0121** | 42.4 | 1.04 | 0.7 / 10 | 0 | 0 | 0.25 |
| P5 LLM | +0.0005 | 39.0 | 1.01 | 0.8 / 10 | 0 | 0 | 0.24 |
| P5s shuffled LLM | −0.0031 | 39.1 | 1.01 | 0.8 / 10 | 0 | 0 | 0.24 |
| budget-aware heuristic | −0.0078 | 112.8 | 3.29 | 0.0 / 2 | 0 | 0 | 0.00 |
| uniform (feasible) | −0.0057 | 43.4 | 1.17 | 0.7 / 10 | 0 | 0 | 0.25 |
| no shaping | 0.0000 | 0.0 | — | 0 / 0 | 0 | 0 | 0.00 |
| P1 M6 PPO, **no safety layer** (historical, non-equivalent) | −0.0323 | 38.9 | 1.01 | 0.8 / 10 | 0 | **20,148** | 0.28 |

Across policies: no projected requests; maximum executed-action share 0.15–0.24 (no collapse).

### Per-profile behaviour (`fig_cc_spending_by_profile.png`)

**Privacy-first.** P4 scales its spending with the budget: about 50, 62 and 87 B/s at tight, moderate and generous. P3 stays at about 25 B/s at every budget. **This difference is where most of the primary effect comes from.**

**Utility-first** (overhead weight 2 · λ_bal):
- every PPO policy has a **negative** return, for example P4 −0.017 to −0.029;
- the optimum there is "no shaping" (return 0), so **no policy learned to stay idle**;
- even here, the PPO policies still spend about 16–35 B/s.

**Balanced:** returns are near 0 for every policy.

**Heuristic:**
- dominates the privacy-first profiles at moderate and generous budgets (+0.087 and +0.169, spending up to 191 B/s);
- does badly under utility-first (−0.19 at generous);
- these two effects cancel in the P4 − heuristic comparison.

**Padding.** Padding accounts for 16–31 % of executed actions in every PPO policy.

## 5. Stage 3 proxy-refit diagnostic (criterion 7; `20261127_cc_stage3`)

**Procedure.** For each seed, the reward proxy P₀ was refitted once on its original training data plus one P4-shaped rollout per training block, using the M5 cross-fitting and fold safeguard.
- The rebuilt P₀ reproduced the frozen P₀ exactly.
- Validation windows were unseen by every refitted model (overlap 0 of 480).
- The re-scored trajectories are identical to Stage 2; only the scorer changed.
- The refit rollouts had 0 overspend.

**Result.** Against the refitted proxy:
- P4's mean return falls from +0.0121 to **+0.0016**;
- P4 − marginal(P4) falls from +0.0042 to **+0.0017**, CI [−0.0055, +0.0089]; per seed +0.0047, +0.0014, −0.0010;
- on the held-out profiles: +0.0012, CI [−0.0049, +0.0073].

**Interpretation.** Most of P4's apparent privacy gain is specific to the frozen proxy it was trained against, which is the exploitation risk declared after Stage 0. The same pattern appeared in M5 (padding gains shrank against refitted proxies).

## 6. LLM context

**By the pre-registered rule, the LLM representation is not useful:** P5 − P4 is negative.

**Is P5 at least better than chance?** P5 beats its shuffled control (P5 − P5s +0.0041; Holm-adjusted p 0.088). So the embeddings carry *some* profile information, but much less than the 7-d structured vector.

**Why.** This matches the Stage 0 diagnostics:
- paraphrases of different profiles are about as similar as paraphrases of the same profile;
- held-out paraphrase identification is only 22 %.

No LLM superiority is claimed.

## 7. Runtime and memory

| Stage | Wall time | Peak RSS per process |
|---|---|---|
| Stage 0: calibration, reward comparison, LLM v2 build | 1,008 s, plus about 6 s per generation for the LLM build | — |
| Stage 1: P4 seed 42 training, then evaluation | 560 s training; 1,500 s evaluation | 412 MB |
| Stage 2: 15 trainings (4 in parallel) | 7,676 s | 411–416 MB |
| Stage 2: evaluation | 7,420 s | ≤ 395 MB |
| Stage 3: refit diagnostic | 2,666 s | — |

**Slowdown during Stage 2.** Between about 19:43 and 20:57, four of the 15 runs (P4 seed 44 and P5 ×3) took about 3,900 s each instead of 1,100–1,400 s. The machine was paging heavily (about 2,900 pages/s), because other applications held RAM while only about 1.1 GB was free.
- Runtime only; the seeded results are unaffected.
- The 70 %-of-RAM stop criterion was not triggered by the experiment's own processes.

**Hardware:** CPU only; torch 2.5.1+cpu.

## 8. Limitations

- **Three seeds only.** Power is low (df = 2), and the 5-seed extension was not run. Holm-corrected secondary tests are therefore conservative.
- **Context benefit by design.** The preference changes the reward, so a feature-only policy cannot know its objective. P4 > P3 shows that the agent *can use* context. It is not evidence of a novel effect.
- **Proxy exploitation.** The gains measured with the frozen proxy shrink to near zero against a refitted proxy (criterion 7).
- **One refit only.** The refit is one-shot. It is not an adaptive attacker trained to convergence, and no final evaluation against the M4 adaptive attackers or the test split was performed.
- **Simulation only.** Single dataset (PingPong, within-session protocol). No physical deployment.
- **No formal privacy guarantee.** The privacy term is a proxy attacker's confidence reduction. No differential-privacy guarantee is implemented or claimed.
- **Budget guarantee scope.** The zero-overspend guarantee holds under the simulator's byte accounting, the trailing-window definition and causal access to the defender's own dummy schedule.
- **P1 is not comparable.** It was trained under a different reward, without preferences and without a mask, and evaluated without the safety layer.
- **Weak LLM context.** TinyLlama 1.1B Q4_K_M paraphrases are weakly profile-discriminative. Larger models were not tested.

## 9. Artefacts

**Scripts:**
- `04_Implementation/stage0_cc_rewards.py`, `build_cc_context.py`
- `run_cc_experiment.py`, `stage3_cc_refit.py`
- `analyse_cc.py`, `make_cc_figures.py`

**Safety layer and environment:** `rl/safety.py`, `rl/cc_env.py`, `context/profiles.py`.

**Results** (`05_Experiments/results/cc_ppo/`):
- `20261127_cc_stage0`, `20261127_cc_stage1`
- `20261127_cc_stage2`: includes `analysis_stage2.json` and `plots/`
- `20261127_cc_stage3`
- Smoke runs (not results): `20261127_cc_smoke`, `20261127_cc_smoke2`, `20261127_cc_stage3_smoke`

**Checkpoints:** `05_Experiments/checkpoints/cc_ppo/20261127_cc_stage{1,2}/`.

**Logs:** `05_Experiments/logs/20261127_cc_stage{2,3}.log`.

**Figures:** `fig_cc_paired_differences.png`, `fig_cc_spending_by_profile.png`.
