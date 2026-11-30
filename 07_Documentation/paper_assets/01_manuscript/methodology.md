## 4. Dataset and threat model

### 4.1 Data

We use the PingPong local-phone/standalone captures [1]:
- **17 captures, 13 physical devices, 17 device|event classes.**
- **Windows** are `[t − 1 s, t + 30 s)` around scripted events, plus matched no-scripted-event ("background") windows: 3,383 windows in total, with up to 256 packets per sequence.
- **Within-session protocol:** each capture is split in time into 60/20/20 train/validation/test blocks, with a one-event guard between them.
- **Remote-holdout protocol** (M1–M4 only): training on local-phone captures, testing on 6 remote-phone captures.
- **Attacker labels:** 11 verified device identities. Device MAC mappings were verified for 14 captures; 597 windows from unverified mappings are flagged (`dataset_report.md`).

**Data handling.**
- M3 and M4 evaluated on the test split, as approved at the time.
- From M5 onwards, no experiment used, transformed or evaluated test data. However, the shared loader reads files that also contain test-period rows and packets, and then keeps only the training and validation blocks.
- Earlier documents said test data were "never loaded". That wording was inaccurate and was corrected on 2026-11-29.
- The adaptive-RF experiment adds an explicit split guard. It reads only split labels and window timestamps, to prove that every block and window is disjoint from every other split.

### 4.2 Threat model

A passive on-path observer sees the shaped packet trace of one device (sizes, directions, times) and classifies the device per window. We distinguish five attacker roles:

| Attacker | Trained on | Used for |
|---|---|---|
| **Frozen** (M1 RF, M2 CNN; "unshaped RF" in the adaptive-RF study) | unshaped training traffic | M3; reference |
| **Reward proxy** P₀ | cross-fitted RF on unshaped plus uniformly shaped training windows | RL reward only, never as the evaluation attacker |
| **Refitted proxy** P₀′ | P₀'s data plus policy-shaped training windows, fitted once | CC Stage 3 robustness check |
| **Adaptive** RF/CNN | traffic shaped by the same defence | M4; the adaptive-RF study (RF only) |
| **Mixed** RF | unshaped + uniformly shaped + policy-shaped training windows | adaptive-RF study, secondary |

**What the defender knows:**
- its own past traffic (28 causal features);
- its own pre-drawn dummy schedule;
- the operator profile.

It never sees labels, device identities or future packets.

**Metrics.** **Macro-F1** (the unweighted mean of per-class F1) is the primary metric throughout; accuracy is reported only where explicitly labelled. Both measure **fingerprinting performance in simulation**. They are not a formal privacy guarantee, and no differential privacy is implemented.

---

## 5. System architecture

![Figure 1](figures/fig1_architecture.png)

**Figure 1.** System architecture.
- *Offline:* the trusted operator profile becomes a context vector, either directly (structured, 7-d) or through TinyLlama, the validator and MiniLM. The LLM is never called inside the 1 s decision loop.
- *Online:* a replay simulator feeds 28 causal features (plus context) to a MaskablePPO policy with 8 actions. The safety layer masks infeasible actions and refuses any event that would overspend.
- *Evaluation:* attackers score the shaped validation windows.

**Simulator and actions.** The replay simulator applies 8 discrete actions at 1 s decisions: none; padding (low, medium); jitter (low, medium); dummy packets (low, medium); combined. The added latency is bounded (50 ms). Budgets are defined against B_ref = 215.5 B/s, the training-data added-bytes rate of constant `dummy_medium` (0.5 dummies per second), averaged over a trailing 600 s window.

**Reward (CC-PPO).** Privacy term − λ(ω) × normalised overhead, where:
- the privacy term is the reduction in the proxy's true-class probability;
- λ(privacy-first) = 0, λ(balanced) = λ_bal = 0.20327, λ(utility-first) = 2λ_bal;
- λ_bal was calibrated on training data only and frozen.

**Safety layer:**
- *Remaining budget:* R_t is computed from the trailing-window history.
- *Level-1 mask:* forbids any action whose predicted cost exceeds R_t. The predicted cost uses the defender's own dummy schedule and a causal bound on the outbound packet rate.
- *Level-2 guard:* refuses any event that would overspend. It refuses the whole event and never clips it.
- *Projection:* requests that the mask forbids (possible only for policies that ignore the mask) are mapped to `none` and counted.

**Operator profiles.** 3 budget levels (25 / 50 / 100 % of B_ref) × 3 preferences (privacy-first, balanced, utility-first) = 9 profiles. Two are held out from training: moderate/balanced and generous/utility-first.

**Context modes:**
- none (P3);
- structured 7-d (P4): one-hot level, one-hot preference, λ multiple;
- LLM (P5): MiniLM embeddings of TinyLlama paraphrases, reduced by PCA to 8 dimensions;
- shuffled LLM (P5s).

---

## 6. Methodology and experimental setup

### 6.1 Attackers and fixed defences (M1–M4)

- **RF:** 500 trees, `max_features = sqrt`, balanced class weights, seed 42, **fixed in advance with no tuning**, on 39 summary features [9].
- **1D-CNN:** 256-packet sequences; 5 seeds; early stopping on validation.
- **M3** applied the fixed defences to the test split and scored the frozen M1/M2 models.
- **M4** retrained the RF and CNN on transformed training data (adaptive), using:
  - Design T: 5 transformation seeds;
  - Design M: 5 model seeds.
- **Activity-aware dummy schedules** were selected on validation data only, by a pre-stated rule: the candidate must at most halve the overhead of constant-rate dummies.

### 6.2 PPO under a reward proxy (M5) and LLM context (M6)

- **M5:** PPO [10, 12] with seed 42 and budget fraction 0.5, against a cross-fitted RF proxy, in adversarial rounds (proxy refitted each round), compared with marginal-matched, uniform and heuristic controls.
- **M6:** added TinyLlama/MiniLM context, comparing four context modes, with one seed.

### 6.3 CC-PPO (pre-registered)

- **Training:** MaskablePPO [11, 12] with the safety layer, 491,520 steps per run; seeds 42, 43 and 44.
- **Policies:**

  | Policy | Reward | Context |
  |---|---|---|
  | P2 | original M5 reward | none |
  | P3 | CC reward | none |
  | P4 | CC reward | structured |
  | P5 | CC reward | LLM |
  | P5s | CC reward | shuffled LLM |

- **Controls**, all through the same safety layer: marginal(X), which uses X's action frequencies drawn independently; uniform-feasible; a budget-aware heuristic (`dummy_medium` while budget use < 0.9, otherwise `none`); and no shaping.
- **Definitions:**
  - **Original M5 reward (P2).** The per-step sum of a privacy term (reduction in the proxy's true-class probability), a budget penalty on increments of budget excess (κ = 10), a waste term (ε = 0.01 per full episode of constant `dummy_medium` bytes), a latency term (λ_L = 0.01 per 10 ms mean added latency) and a latency-violation term (c_v = 1), with no operator preference. The CC reward replaces the overhead terms with the preference-weighted term of §5.
  - **marginal(X).** X's executed-action frequencies per profile, drawn independently at each step, restricted to the feasible actions and renormalised: it matches X's action mix but has no state dependence.
  - **Uniform-feasible.** Uniform choice among the actions that the level-1 mask allows at each step.
  - **Validation segments.** 48 segments of 1,800 s each, drawn from the 14 validation blocks with a fixed seed (20261128) and shared by every policy and control.
- **Evaluation:** 48 validation segments × 9 profiles, stochastic masked actions.
- **Statistics:** paired by (segment, profile), with the **seed as the independent unit**; seed-level Student-t CIs (df = 2); Holm correction [18] over 7 secondary tests.
- **Stage 3:** refitted the proxy once on P4-shaped training traffic.

### 6.4 LLM-CC-PPO v2 (pre-registered, Stages 1–2)

**Grounded generation.**
- The prompt was developed on development seeds only.
- TinyLlama could not reliably produce the required slot line, so the assistant turn is **pre-filled** with the budget level and preference taken from the configuration. TinyLlama writes only the guidance sentence.

**Validator.** Deterministic rules check:
- malformed output, truncation and missing fields;
- contradiction with the configuration;
- numbers not derivable from the configuration;
- latency misstatements;
- a closed lexicon of unsupported topics.

Rejected outputs fall back to a template sentence, and every decision is logged.

**Arms compared:**
- E1: existing LLM context, PCA-8;
- E2: existing LLM context, 384-d;
- E3: grounded TinyLlama output, raw;
- E4: E3 plus validation plus fallback;
- E4-T: template only, no LLM;
- E6: structured 7-d.

**Metric.** Nearest-centroid identification of 90 held-out paraphrases (9 profiles × seeds 5–14).

**E7: free-text extraction.**
- TinyLlama extracts a configuration from 60 **author-written** operator statements. This is a controlled benchmark, not a user study.
- Ambiguous, incomplete or contradictory statements must be rejected.

**Gates (pre-registered):**
- **S1 (validator):** recall ≥ 0.9 on every corruption type, and false rejection ≤ 0.1.
- **S2 (representation):** E4 identification ≥ 0.9, E4 > E1, and E4 accepted rate ≥ 0.5.
- **E7 (safety):** wrong-accept rate ≤ 0.05.
- **If S2 failed, no PPO training of E4 would take place.**

### 6.5 Adaptive-RF evaluation of CC-PPO (pre-registered)

**Policy instances:**
- P3, P4 and P5 (CC Stage 2 checkpoints, seeds 42–44);
- heuristic and uniform (3 rollout replicates each);
- no shaping.

**Profiles:** generous/privacy-first (primary), tight/privacy-first, moderate/utility-first.

**Rollouts.** Each instance and profile was run as one continuous guarded session over all 14 training blocks and all 14 validation blocks. Session random draws are shared across policies (common random numbers).

**Attackers.** For each instance, profile and window kind:
- an **unshaped RF**;
- an **adaptive RF**, fitted on that policy's shaped training windows;
- a **mixed RF**.

All use the M1 configuration and seed, and are scored on the policy-shaped **validation** windows.

**Primary comparison:** P4 − no shaping, adaptive RF, event windows, generous/privacy-first.

**Claim rule:** a privacy improvement is claimed only if the seed-level CI lies entirely below 0, reported together with the overhead.

**Secondary family:** 9 comparisons, with Holm correction.

---

