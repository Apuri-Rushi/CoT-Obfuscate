# CC-PPO pre-registration (D50)

Frozen 2026-11-27, **before any CC-PPO training**. Branch: `feature/cc-ppo`. Config: `05_Experiments/configs/cc_ppo.yaml`.

Stage 0 run: `20261127_cc_stage0`.

These thresholds and analyses will not be changed after results are seen. Any deviation will be reported as a deviation.

## 1. Frozen inputs

| Item | Value |
|---|---|
| λ_bal | **0.20327**: privacy 0.2044 / normalised overhead 1.0053 of constant `dummy_medium`, unguarded, against P₀, on the 64 fixed **training** segments (`calibration.json`, sha256 e2d7466c…) |
| Overhead weights | privacy-first 0, balanced λ_bal, utility-first 2·λ_bal |
| Profiles | 3 budget levels × 3 preferences = 9 |
| Held-out profiles | moderate/balanced and generous/utility-first (never trained on) |
| LLM context | `cc_context_v2.json` (sha256 6228dfca…): TinyLlama paraphrases 0–4 for training, paraphrase 5 for evaluation only; MiniLM-384 → centred PCA-8 fitted on training profiles |
| Reward proxy | P₀ of the pilot (training-only, frozen) |
| Normaliser | pilot normaliser |
| PPO | MaskablePPO (sb3-contrib 2.8.0), pilot hyperparameters, 8 environments, 491,520 steps per run |
| Data | training blocks for learning; validation blocks for evaluation. **Test data are not used.** |

## 2. Policies

**Trained policies:** all use the safety layer (level-1 mask and level-2 guard).
- **P2:** original reward (ε = 0.01), feature-only.
- **P3:** CC reward, feature-only.
- **P4:** CC reward, structured context. **This is the primary policy.**
- **P5:** CC reward, LLM context.
- **P5s:** CC reward, LLM context of an independently drawn training profile.

**Controls:** all evaluated through the same safety layer.
- **marginal(X):** X's executed-action frequencies per profile, drawn independently each step, restricted to feasible actions and renormalised.
- **uniform:** uniform over the feasible actions.
- **budget-aware heuristic:** `dummy_medium` while budget use < 0.9, otherwise `none`; requests are projected through the mask.
- **no shaping.**

**P1 (historical reference only):** the M6 feature-only PPO, seed 42, evaluated **without** the safety layer. It was trained under the old reward, without preferences and without masking. **It is non-equivalent and is not part of any inferential comparison.**

**Evaluation protocol:**
- 48 validation segments (seed 20261128) × 9 profiles.
- Stochastic PPO actions, sampled with a seeded RNG (seed 3401, per segment and profile) from the masked distribution.
- Every policy is scored with the CC reward of the profile.

## 3. Stage 1 gate (single seed 42; P4 only)

The run passes only if **all** of the following hold:
1. P4 − marginal(P4), over the 7 training profiles: segment-level Student-t 95 % CI (n = 48 segments; each segment's difference is averaged over the profiles) has a **lower bound > 0**.
2. 0 overspend steps.
3. 0 latency-bound violations.
4. No NaN, and all parameters finite.
5. The largest executed-action share is < 0.99.

**If the gate fails:** stop, and report the negative result. Stage 2 is not run.

## 4. Stage 2 analysis (seeds 42, 43, 44; 45–46 only if time permits)

**Unit of analysis.** Within seed s, the difference for segment e is the mean over the training profiles of the paired return difference, R_X − R_Y. The seed-level effect D_s is the mean of these over segments, and **the seed is the independent unit**.

**Statistics reported for every comparison:**
- Student-t 95 % CI over seeds (df = n − 1);
- Cohen's d_z;
- a hierarchical bootstrap (seeds, then segments; 10,000 resamples) as a sensitivity check;
- per-seed segment-level CIs;
- the segment-pooled effect size.

**Primary comparison:** P4 − P3, on the training profiles, at α = 0.05. No multiplicity correction.

**Secondary family (Holm–Bonferroni):**
- P3 − marginal(P3)
- P4 − marginal(P4)
- P5 − P4
- P5 − P5s
- P3 − P2
- P3 − heuristic
- P4 − heuristic

**Descriptive only:** held-out profiles (P4 − P3, P5 − P4, P4 − marginal(P4)), and P1.

**Reported per policy:**
- return (mean, sd, CI), added B/s, byte-overhead ratio;
- mean and maximum added latency, latency violations;
- overspend steps and budget-violation rate;
- refused and projected events;
- action shares, including the **padding share** per profile.

## 5. Success criteria (all required; not to be weakened)

1. **Zero overspend:** 0 overspend steps for all PPO policies under the safety layer's accounting.
2. **No latency violations:** 0 latency-bound violations.
3. **Beats its control:** P4 − marginal(P4) is positive with Holm-adjusted p < 0.05 and a CI lower bound > 0.
4. **Primary comparison:** P4 − P3 has a seed-level 95 % CI lower bound > 0.
5. **Overhead within budget:** mean overhead ≤ the profile budget. The safety layer guarantees this by construction, so it is **not discriminating**; the overhead ratio is reported instead.
6. **Seed consistency:** the primary difference has the same sign in all 3 seeds (≥ 4 of 5 if extended).
7. **No proxy exploitation:** after refitting P₀ once on P4-shaped training traffic (cross-fitting and fold safeguard as in M5), P4 − marginal(P4) on validation still has a CI lower bound > 0.

If the Stage 3 refit diagnostic is not run, criterion 7 is reported as *not assessed*, and **overall success is not claimed**.

**LLM claim rule.** The LLM representation is described as useful **only if** P5 − P4 > 0 with a Holm-adjusted p < 0.05. Otherwise: no LLM benefit over structured context.

## 6. Pre-declared caveats (from Stage 0, before training)

**Context benefit by design.** The preference changes the reward, so a feature-only policy cannot know the objective. P4 > P3 therefore tests whether CC-PPO **can exploit** operator context. It is not evidence of a novel context benefit.

**Padding exploitation risk.** Under the CC reward with λ > 0, constant `pad_medium` is the best fixed action for the balanced and utility-first profiles:
- it gives privacy 0.081 at 20 B/s;
- `dummy_medium` breaks even, by calibration.

The M5 refits showed that padding gains shrink against refitted proxies (0.0825 → 0.0519). Any P4 advantage that rests on padding must survive criterion 7.

**Weak LLM representation.** LLM context v2 identifies held-out paraphrases at 22 %, against 11 % chance. Within-profile cosine (0.83) is about the same as between-profile cosine (0.85–0.98). **P5 is therefore expected to carry little profile information.**

**Statistical power.** With 3 seeds, the seed-level t-interval (df = 2, t = 4.30) is wide. A null primary result may reflect low power.

## 7. Stop criteria

The run stops on any of:
- NaN;
- any overspend step (treated as a safety-layer bug);
- latency violations;
- Stage 1 gate failure;
- peak memory that would exceed 70 % of RAM.

Thresholds will not be modified.
