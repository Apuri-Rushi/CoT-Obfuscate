# Budget-Guarded Adaptive Traffic Obfuscation for IoT Privacy: A Reinforcement Learning Approach

All results are from simulation on the PingPong IoT dataset. Every number is traceable to an archived run listed in `evidence_inventory_and_claim_audit.md`.

---

## Abstract

Smart-home devices can be identified from the size and timing of their encrypted traffic. We study whether a reinforcement-learning (RL) traffic shaper can reduce such fingerprinting under a hard bandwidth budget, and whether operator context, given either as a structured vector or as a description from a small language model, helps it.

**Setup.** On the PingPong dataset (17 local captures, 13 devices) we:
1. establish Random Forest (RF) and 1D-CNN attacker baselines;
2. evaluate padding, timing-jitter and dummy-packet defences against frozen and adaptive attackers;
3. train Proximal Policy Optimization (PPO) shapers against a cross-fitted RF reward proxy;
4. build a context-conditioned MaskablePPO with a causal budget safety layer (CC-PPO);
5. test TinyLlama-1.1B/MiniLM operator context, including a grounded, deterministically validated variant;
6. evaluate the CC-PPO policies against an RF attacker retrained on their shaped traffic.

The main confirmatory experiments were pre-registered.

**Findings.**
- **Fixed defences.** They substantially lower the macro-F1 of frozen attackers, but attackers retrained on shaped traffic recover most of it: within-session event macro-F1 with medium-rate dummies is 0.466 for the frozen CNN against 0.923 for the adaptive CNN.
- **Safety layer.** It kept every guarded policy at zero budget overspend.
- **Structured context.** It raised CC-PPO return against the frozen proxy (P4 − P3 = +0.0119, 95 % CI [+0.0030, +0.0208], 3 seeds). The gain was not robust to a proxy refit, and two of seven pre-registered success criteria failed.
- **Adaptive RF.** On validation event windows, the structured-context policy lowered device-identification macro-F1 from 0.995 to 0.945 (−0.050, CI [−0.064, −0.035]) at 89 B/s (38 %) session byte overhead. This reduction is almost entirely confusion between two same-vendor plugs. It is not significantly larger than that of a budget-aware heuristic, the feature-only PPO, or the LLM-context PPO.
- **LLM context.** It did not help. Grounded and validated TinyLlama context identified the operator profile in only 38.9 % of held-out cases (pre-registered gate: 90 %). For free-text configuration extraction, TinyLlama was outperformed by a keyword baseline.

We report these negative results in full, and make no claim of a formal privacy guarantee or of physical deployment.

---

## 1. Introduction

Encrypted traffic still leaks metadata: packet sizes, directions and inter-arrival times. For smart-home devices, these leaks reveal which device is present and which event it is performing [1, 2, 3]. Shaping defences pad packets, delay them, or inject cover (dummy) traffic. A long line of work on traffic analysis shows, however, that defences which look effective against one classifier can fail against a retrained or differently designed one [5, 7].

This project asked whether **reinforcement learning** can learn a better shaping policy than fixed rules, under three constraints:
- a hard bandwidth budget;
- a latency bound;
- an operator's stated preference between privacy and overhead.

It also asked whether a **small language model** can supply that operator context usefully.

The project ran as a sequence of gated milestones:
- **M1–M2:** attacker baselines.
- **M3–M4:** fixed obfuscation against frozen and adaptive attackers.
- **M5:** PPO against an RF reward proxy.
- **M6:** LLM context.

These were followed by three pre-registered studies: CC-PPO, LLM-CC-PPO v2, and an adaptive-RF evaluation of the CC-PPO policies. Several gates failed. We treat those failures as results.

**Contributions** (each bounded by its evidence; see §8 for the outcome table):
1. A reproducible evaluation of fixed padding, jitter and dummy defences on PingPong, showing that **adaptive attackers recover most of the apparent protection** seen against frozen attackers (M3–M4).
2. A **causal budget safety layer** for RL shaping: an action mask plus an event-level guard. It produced zero overspend steps in every guarded run, whereas an unguarded PPO overspent on 20,148 steps.
3. A pre-registered, three-seed **CC-PPO** study. Structured operator context changes spending and raises proxy return. The gain did not survive a proxy refit.
4. A pre-registered **adaptive-RF evaluation** of the CC-PPO policies. It found a small, narrow reduction in device-identification macro-F1, with no evidence that PPO or context beats a simple heuristic.
5. A **negative result on small-LLM operator context**, with a deterministic, auditable validator whose recall on real errors was measured (0.60; 0.55–0.71 depending on the label definition) rather than assumed.

---

## 2. Related work

This section describes only what the cited works report. Our own findings are in §§6–7.

**IoT traffic fingerprinting.**
- IoT Sentinel identifies device types from network traffic for security enforcement [2].
- Sivanathan et al. instrumented a smart environment with 28 IoT devices and classified them from statistical traffic attributes, such as activity cycles, port numbers, signalling patterns and cipher suites, reporting over 99 % accuracy [3].
- PingPong extracts packet-level signatures of smart-home device events (for example, a bulb turning on or off) from encrypted traffic [1]. Its public captures are the dataset used here.

**Traffic shaping and its limits.**
- Apthorpe et al. study traffic shaping to keep smart-home activity private [4].
- In website fingerprinting, Dyer et al. showed that nine known countermeasures can be defeated by simple attacks using coarse features such as total time and bandwidth. They conclude that bandwidth-efficient, general-purpose countermeasures are unlikely to provide the intended security [5].
- WTF-PAD adapts adaptive padding to Tor. It reported reducing a state-of-the-art attack's closed-world accuracy from 91 % to 20 % with zero latency overhead [6].
- Deep Fingerprinting showed that deep-learning attacks undermine such website-fingerprinting defences [7].
- Nasr et al. evade DNN-based traffic classifiers with "blind" adversarial perturbations that change packet timing and sizes and insert dummy packets [8].

Together, these motivate the distinction we draw between frozen and **adaptive** (retrained) attackers.

**Learned traffic defences.** These works differ in method, and only [20] and [21] use reinforcement learning:
- *RL-based shaping and defence.* Amoeba trains a reinforcement-learning agent, using only a flow classifier's decisions, to reshape flows so that ML-based censorship classifiers misclassify them [20]. KimeraPAD trains a deep-RL agent to generate perturbations that confuse a website-fingerprinting classifier, and injects dummy packets in real time with randomness intended to resist adversarial training [21].
- *Adversarial traces (not RL).* Mockingbird generates adversarial traces against deep-learning website fingerprinting, and is evaluated against an attacker hardened by adversarial training [22].
- *Smart-home IoT traffic privacy.* PrivacyGuard combines GAN-assisted IoT traffic-signature learning, LSTM-based artificial signature injection and partial traffic reshaping to obfuscate smart-home traffic, balancing data utility against the user's privacy preference [23].

CC-PPO, like [20] and [21], learns a shaping policy against a classifier. Our evaluation concentrates on a hard byte budget, operator-profile conditioning and attackers retrained on the shaped traffic. We did not compare against any of these methods experimentally, so we make no claim about relative performance.

**Learning methods.**
- **Random Forests** combine tree predictors built on independent random vectors [9].
- **PPO** optimises a clipped surrogate objective that allows several updates per batch [10].
- **Invalid-action masking** corresponds to a valid policy gradient, and scales better than penalising invalid actions [11]. We use the MaskablePPO implementation in `sb3-contrib` 2.8.0, the companion package of Stable-Baselines3 [11, 12]: [11] supports the invalid-action-masking method, and [12] is the Stable-Baselines3 paper, which the package maintainers ask users to cite.

**Language models as context.**
- TinyLlama is a 1.1B-parameter model pretrained on about one trillion tokens for roughly three epochs [13].
- MiniLM distils self-attention to compress Transformers [14]. Sentence-BERT produces sentence embeddings comparable by cosine similarity [15]. The `all-MiniLM-L6-v2` encoder is a sentence-transformers model that starts from the pretrained `nreimers/MiniLM-L6-H384-uncased` checkpoint, is fine-tuned with a contrastive objective on more than one billion sentence pairs, and maps text to a 384-dimensional vector [19].
- Hallucination, meaning generated content unsupported by the source, is surveyed by Ji et al. [16].
- Retrieval-augmented generation grounds generation in an external, non-parametric memory [17].

Our grounded generation is a much simpler analogue: the trusted configuration is the only source, and deterministic rules check the output.

**Multiple testing.** We use Holm's sequentially rejective procedure [18] within each study's secondary family; there is no correction across studies.

---

## 3. Research questions

- **RQ1.** How identifiable are PingPong devices from short traffic windows (RF, 1D-CNN)?
- **RQ2.** How much do padding, jitter and dummy injection reduce identification for **frozen** and **adaptive** attackers, and at what overhead?
- **RQ3.** Can PPO learn a shaping policy that beats simple controls under a reward proxy and a budget?
- **RQ4.** Does operator context, structured or LLM-derived, change or improve the learned policy? Does any improvement survive a **refitted** proxy and an **adaptive** attacker?
- **RQ5.** Can small-LLM context be made reliable through grounding and deterministic validation, and is it worth its cost?

---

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

![Figure 1](../../02_figures/final/fig1_architecture.png)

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

## 7. Results and discussion

### 7.1 Attacker baselines (RQ1)

![Figure 2](../../02_figures/final/fig2_attacker_baselines.png)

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

![Figure 3](../../02_figures/final/fig3_frozen_vs_adaptive.png)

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

![Figure 4a](../../02_figures/final/fig4a_cc_paired_differences.png)

**Figure 4a.** Pre-registered CC-PPO paired return differences: validation, seed-level mean, 95 % t-CI, 3 seeds; training profiles. The last row is P4 − marginal(P4) against the refitted proxy. Source: `cc_ppo/20261127_cc_stage2/analysis_stage2.json`.

![Figure 4b](../../02_figures/final/fig4b_cc_spending_by_profile.png)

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

### 7.6 Privacy versus overhead

![Figure 5](../../02_figures/final/fig5_overhead_vs_adaptive_rf.png)

**Figure 5.** Adaptive-RF macro-F1 on validation event windows (lower = harder to fingerprint) against added bytes per second, for the three evaluated profiles. Points are means over 3 replicates; bars show the range. Source: `cc_adaptive_rf/20261129_arf_full/attack_results.json`.

Across the M4 fixed schemes and the CC-PPO policies, reductions against adaptive attackers are small relative to the overhead paid. The two studies report different overhead metrics on different splits, so their percentages are not directly comparable:
- In M4 (**test** split, within-session event windows), adaptive-RF macro-F1 fell by only 2.5–5.3 points across all dummy and combined conditions, at **window byte overheads** (added bytes relative to the real bytes of the evaluated window) of up to 78 %.
- In the adaptive-RF study (**validation** split, generous/privacy-first), 89 B/s, a **session byte-overhead ratio** of 0.38 (added bytes relative to the real bytes of whole blocks), bought 5 points, concentrated in one pair of devices.

No policy dominates the heuristic on both axes with statistical support, so we do not claim a Pareto improvement.

### 7.7 LLM context investigation: negative findings (RQ5)

![Figure 6](../../02_figures/final/fig6_llm_context.png)

**Figure 6.**
- *(a)* Held-out-paraphrase profile identification (nearest centroid; 90 items; chance 0.111; S2 gate 0.9). The asterisked arms have one fixed vector per profile, so their identification is trivially 1.
- *(b)* Share of 135 grounded TinyLlama outputs flagged by each validator category. Overall fallback rate 0.370.

Source: `llm_cc_ppo_v2/20261129_v2_ctx/metrics.json`.

**Reliability.**
- Without validation, the archived TinyLlama context (E1) contained:
  - omitted budget levels;
  - misstated latency bounds ("average latency of 108 bytes per second");
  - invented technical details ("Linux kernel 4.15.0", "DDOS").
- Author labels marked 25 of 54 archived outputs as erroneous.
- The v2 validator rejected 37 % of grounded outputs and detected **60 %** of the real errors the author labelled, with no false rejections on error-free grounded outputs.
- **Errors it missed:** garbled mechanism names ("timing jippe") and paraphrased invented semantics ("to avoid detection"). Gate S1 passed under the pre-registered author labels. However, under two plausible alternative label definitions, the false-rejection rate rises to 0.125, above the 0.1 threshold. S1 should therefore be read as **fragile**.

**Representation.** Held-out identification was:

| E1 | E2 | E3 | **E4** | E4-T | E6 |
|---|---|---|---|---|---|
| 0.267 | 0.322 | 0.533 | **0.389** | 1 (trivial) | 1 (trivial) |

**S2 failed**, and E4 was not trained with PPO, as pre-registered.
- **MiniLM barely separates the profile texts.** Even the deterministic v2 template text (E4-T, no LLM) has between-profile cosine 0.846–0.981 (mean 0.918). In the LLM outputs, the varying guidance sentence dominates the embedding.
- **Validation plus fallback *lowered* identification** (0.533 → 0.389), because template fallbacks and accepted LLM texts occupy different regions of embedding space. More reliable context did not mean more separable context.

**E7 (author-written benchmark; not a user study).**
- TinyLlama mostly answered with the first listed options ("tight; privacy-first") regardless of the statement.
- With the validator, it correctly extracted 1 of 36 clear statements, and the wrong-accept rate was 0.067 (gate 0.05): **failed**.
- A deterministic keyword baseline extracted 16 of 36, with a wrong-accept rate of 0.017.

**Cost:**
- TinyLlama generation averaged 7.5 s per context on CPU (MiniLM: 0.027 s).
- The models occupy 638 MB + 87 MB.
- Generation is offline, so the per-decision cost is zero.

**Answer to RQ5.** With TinyLlama 1.1B in this design, LLM context was **less informative than a 7-d structured vector, less reliable, and costlier**. Because the grounded context is generated from the configuration alone, it cannot carry more information about the operator profile than the configuration itself (data-processing inequality); at best it re-encodes that information, and in practice it lost part of it. These conclusions concern this model and this design. Larger models and constrained decoding were not tested.

---

## 8. Hypothesis outcomes

**Table 7.** Outcome of each hypothesis and gate.

| Hypothesis / gate | Outcome |
|---|---|
| Fixed defences lower frozen-attacker accuracy (M3) | Supported |
| Fixed defences remain effective against adaptive attackers (M4) | **Not supported** |
| Activity-aware dummies halve overhead at equal or better protection (M4) | **Not supported** |
| PPO beats its marginal-matched control (M5) | **Not supported** (NO-GO) |
| LLM context improves PPO (M6) | **Not supported** |
| CC-1 zero overspend; CC-2 no latency violations; CC-4 P4 − P3 > 0; CC-6 sign consistency | Supported |
| CC-5 overhead within budget | **Not discriminating** (guaranteed by the safety layer) |
| CC-3 P4 > marginal (Holm); CC-7 survives proxy refit; CC LLM rule P5 > P4 | **Not supported** |
| v2 S1 validator gate | Supported under author labels; **fragile** |
| v2 S2 representation gate; v2 E7 extraction safety | **Not supported** |
| Adaptive RF: P4 lowers macro-F1 against no shaping (primary) | Supported (narrow) |
| Adaptive RF: P4 better than heuristic / P3 / P5; effect on background windows, mixed RF, other profiles | **Not supported / not established** |

---

## 9. Limitations and threats to validity

**Internal validity:**
- **Small samples.** Three PPO seeds (df = 2), and only one seed in M5–M6.
- **CI scope.** In the adaptive-RF study the RF seed was fixed at 42 and the no-shaping baseline is a single deterministic value, so comparisons against no shaping are effectively one-sample tests against 0.995. The CIs capture policy-replicate variation only, not attacker-training variance, and may be anti-conservative. Robustness to attacker-seed variation was not tested.
- **Proxy exploitation.** Rewards come from an RF proxy, which policies can exploit (CC criterion 7).
- **Authorship.** The context labels are single-annotator author annotations made by the validator's designer. The E7 benchmark and its keyword lexicon have the same author. The prompt and validator rules were developed on development seeds by the same author.

**Construct validity:**
- **Proxy is not privacy.** The privacy proxy and all attack metrics measure device-identification performance on summary features or sequences. They are not privacy guarantees.
- **Narrow reduction.** The only significant adaptive-RF reduction is confusion between two same-vendor plugs.

**External validity:**
- **One dataset.** PingPong only (17 local captures, 13 devices, unverified MACs for some captures); the within-session protocol for RL (remote holdout only in M1–M4).
- **Simulation only.** No physical deployment.
- **Models tested.** Only TinyLlama 1.1B and MiniLM. No adaptive CNN or sequence attacker was evaluated against the PPO policies.

**Statistical:**
- Windows are not independent and were never used as independent units.
- Cohen's d_z is estimated from three seeds and is therefore unstable; it should be read alongside the confidence intervals, not on its own.
- The validation blocks were reused across CC analyses, but no selection was made on them in the adaptive-RF study.
- Holm correction is applied only within each study's pre-registered secondary family (7 tests in CC-PPO, 9 in the adaptive-RF study). Primary tests are not adjusted, and there is no family-wise correction across the separate studies.
- 266 validation event windows (19–38 per class) make per-class F1 coarse.

**Data handling:**
- M3 and M4 used test data, as approved.
- From M5 onwards, test portions were read from disk but never used, transformed or evaluated.
- No final test evaluation of the RL policies was performed.

---

## 10. Conclusion and future work

**Fixed obfuscation.** On PingPong, fixed obfuscation looks strong against frozen classifiers but weak against attackers retrained on shaped traffic.

**RL shaping.**
- A context-conditioned, budget-safe PPO **can** use structured operator context and keeps every guarded run within budget.
- Its proxy gains did not survive a refitted proxy.
- Against an adaptive RF, its only significant effect is a 5-point macro-F1 reduction that comes almost entirely from two same-vendor plugs, at 38 % session byte overhead. That is not better than a simple heuristic.

**LLM context.** Small-LLM context did not help, even with grounding and deterministic validation. It was less separable than a 7-d vector, and a keyword baseline outperformed it at free-text extraction.

**Overall.** The evidence supports caution. In this setting RL and LLM context did not outperform simple, budgeted shaping, and adaptive evaluation is essential.

**Future work:**
- An adaptive CNN or sequence attacker against the PPO policies.
- RF model-seed replication.
- A single, separately approved test-split confirmation.
- Independent annotation of the context outputs.
- Constrained-choice decoding or larger instruction-tuned models.
- Adversarial training against attackers refitted every round.
- Further datasets (UNSW-IoTraffic, Deakin).
- A physical testbed.

---

## Reproducibility and data availability

- **Data.** The PingPong dataset [1] is available from its authors under an Acceptable Use Agreement whose terms do not allow us to share it. We therefore do not redistribute raw captures, processed or shaped windows, trained models or the device-address mapping. The mapping is rebuilt from the dataset with the official PingPong scripts (`07_Documentation/reproducibility.md`, "Private device mapping").
- **Code.** Code, configurations, pre-registrations and seeds are in the repository (branch `main`). Run commands: `07_Documentation/reproducibility.md`.
- **Evidence.** Aggregate analysis outputs are retained by the authors and are not included in the public repository. Their availability to other researchers is subject to the dataset's use agreement and applicable permissions.
- **Figures and tables.** Committed figures, table Markdown and CSV files are provided in `07_Documentation/paper_assets/`. The paper-generation scripts in `07_Documentation/paper_assets/07_paper_generation/` require archived experiment results to regenerate all outputs. See `paper_assets/README.md` for details.
- **Traceability.** Every reported number is traced in `07_Documentation/paper_assets/05_evidence/evidence_inventory_and_claim_audit.md`.
- **Scope.** All results come from simulation on recorded traffic; nothing was deployed on a physical network.

## References

See `references.md`. Each entry was verified against a publisher, proceedings, arXiv or official software record, and DOIs are given where confirmed.

1. Trimananda et al., NDSS 2020.
2. Miettinen et al., ICDCS 2017.
3. Sivanathan et al., IEEE TMC 2019.
4. Apthorpe et al., PoPETs 2019.
5. Dyer et al., IEEE S&P 2012.
6. Juárez et al., ESORICS 2016.
7. Sirinam et al., ACM CCS 2018.
8. Nasr et al., USENIX Security 2021.
9. Breiman, Machine Learning 2001.
10. Schulman et al., arXiv 2017.
11. Huang & Ontañón, FLAIRS 2022.
12. Raffin et al., JMLR 2021.
13. Zhang et al., arXiv 2024.
14. Wang et al., NeurIPS 2020.
15. Reimers & Gurevych, EMNLP-IJCNLP 2019.
16. Ji et al., ACM CSUR 2023.
17. Lewis et al., NeurIPS 2020.
18. Holm, Scandinavian Journal of Statistics 1979.
19. sentence-transformers, all-MiniLM-L6-v2 model card (Hugging Face).
20. Liu et al., Proc. ACM Netw. (CoNEXT) 2023.
21. Jiang et al., IEEE TNSM 2024.
22. Rahman et al., IEEE TIFS 2021.
23. Yu et al., ACM TOIT 2024.
