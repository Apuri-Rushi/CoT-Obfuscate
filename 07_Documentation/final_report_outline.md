# CoT-Obfuscate: final report outline (M1–M6, CC-PPO, LLM-CC-PPO v2)

Date: 2026-11-29.

**Status:** outline only. Every number quoted here is taken from an archived run or report named next to it. Nothing new has been computed. Sections marked **[pending]** depend on experiments that have not been approved or run.

**Title:** *Budget-Guarded Adaptive Traffic Obfuscation for IoT Privacy: A Reinforcement Learning Approach* (adopted 2026-11-30; earlier working title: *Context-aware reinforcement learning for budget-constrained IoT traffic-fingerprint obfuscation: a pre-registered evaluation with negative results*).

## 1. Introduction and research objectives

- **Problem.** Encrypted IoT traffic reveals the device and its events through packet sizes and timing (fingerprinting).
- **Objective (CLAUDE.md §1).** Develop and evaluate a context-aware RL framework for traffic-fingerprint obfuscation:
  - under a hard bandwidth budget and a latency bound;
  - optionally conditioned on operator context, including LLM-derived context.
- **Research questions:**
  - RQ1: How identifiable are PingPong IoT devices from traffic windows (RF, 1D-CNN)?
  - RQ2: How much do padding, jitter and dummy injection reduce identification for frozen versus adaptive attackers, at what overhead?
  - RQ3: Can PPO learn a shaping policy that beats simple baselines under a reward proxy, within a budget?
  - RQ4: Does operator context (structured or LLM-derived) improve the policy, and does any improvement survive stronger attackers?
  - RQ5: Can LLM context be made reliable (grounding, validation) and is it worth its cost?

## 2. Contributions

Phrased conservatively; each must be supported by the evidence listed.

1. **A reproducible evaluation pipeline** for PingPong within-session and remote-holdout protocols: RF and 1D-CNN baselines; frozen and adaptive attacker evaluation of fixed obfuscation schemes. Evidence: M1–M4 runs, identity-condition reproduction checks.
2. **An empirical finding that adaptive attackers recover most of the apparent protection of fixed schemes** (M4), with overhead quantified.
3. **A hard, causal budget safety layer for RL shaping** (action mask plus event-level guard), with **zero overspend** in every evaluated guarded policy. The unguarded M6 PPO, by contrast, had 20,148 overspend steps (CC Stage 2). Evidence: randomised property tests; CC Stages 1–3.
4. **A pre-registered, multi-seed CC-PPO study** showing that a context-conditioned policy can *use* structured operator context: P4 − P3 = +0.0119, CI [+0.0030, +0.0208], 3 seeds.
   - Pre-registered success criteria 3 and 7 failed.
   - The gain is largely specific to the proxy (refit +0.0017, CI [−0.0055, +0.0089]).
5. **A negative result on LLM-derived context** (M6, CC P5, v2):
   - TinyLlama 1.1B context underperforms structured context (P5 − P4 = −0.0122).
   - Grounding and validation do not make it separable enough (E4 identification 0.389 < 0.9).
   - Free-text extraction is beaten by a keyword baseline.
6. **A deterministic, auditable context validator** with measured (not assumed) recall on real errors (about 0.55–0.71, depending on the label definition).
   - Wording: a *detection and control* contribution. It does not eliminate hallucinations.

**Not claimed:**
- robust privacy improvement by RL;
- LLM superiority;
- any formal or differential-privacy guarantee;
- physical deployment.

## 3. Background and related work

**[to be written from verified sources only; no citation may be added without checking it]**
- Traffic fingerprinting of IoT devices; the PingPong dataset (dataset report).
- Obfuscation defences: padding, timing jitter, cover traffic; the cost of adaptive attackers.
- RL for traffic shaping and adversarial privacy; PPO and maskable PPO.
- LLMs as context generators; hallucination detection by grounding and rule checks.

## 4. Data and threat model

- **Data:**
  - PingPong IoT dataset; within-session temporal-blocked train/val/test protocol (11 classes in M1; 17 device|event classes overall); remote-phone holdout.
  - Window construction, guards and exclusions (`dataset_report.md`; RUN-2026-11-18-01/02).
  - Device MAC verification: 55 of 57 official rows matched; unverified captures disclosed.
- **Threat model.** A passive on-path observer classifies devices from per-window traffic features or packet sequences.
  - *Frozen attacker:* trained on unshaped traffic.
  - *Adaptive attacker:* retrained on shaped traffic.
  - *Proxy attacker:* a cross-fitted RF used only as a reward signal.
- **Defender knowledge.** Its own traffic (causal features only), the operator profile and its own dummy schedule. No labels, identities or future packets.

## 5. Methodology and evaluation protocols

1. **Baseline attackers (M1–M2).** RF (D21; fixed hyperparameters, not tuned) and 1D-CNN (5 seeds; early stopping on validation).
2. **Fixed obfuscation schemes (M3–M4).** Simulator (D31 latency bound, 50 ms); frozen evaluation (M3); adaptive evaluation with Design T (transform seeds) and Design M (model seeds) (M4); activity-aware scheduler selection on validation only.
3. **RL environment and reward (M5).** 28 causal features; 8 actions; D44 reward components; cross-fitted proxy (D45); Gate 3 validation; pilot and extension (Gate 4).
4. **Context pipeline (M6).** TinyLlama 1.1B Q4_K_M plus MiniLM-L6-v2 plus PCA; context modes.
5. **CC-PPO (D50).**
   - CC reward with λ(ω) from a training-only calibration; 9 operator profiles (2 held out).
   - Safety layer; MaskablePPO; controls (marginal-matched, uniform, heuristic).
   - Pre-registration; Stages 0–3.
6. **LLM-CC-PPO v2.** Grounded slot-prefilled generation; deterministic validator; fallback; representation metrics; E7 free-text extraction; pre-registered gates.
7. **[pending]** Adaptive RF evaluation of the CC-PPO policies (`cc_adaptive_rf_feasibility.md`).
8. **Statistics.**
   - Paired comparisons, with the seed as the independent unit; t-CIs (df = n − 1); Cohen's d_z.
   - Hierarchical bootstrap; Holm correction.
   - Windows and packets are never treated as independent.
   - Validation for selection. Test data used only in M1–M4 (as approved then); none from M5 onwards.

## 6. Results

### 6.1 Attackers (M1–M2)

**RF test (within-session):**

| Window kind | Accuracy | Macro-F1 |
|---|---|---|
| event | 0.975 | 0.967 |
| no-scripted-event | 0.916 | 0.911 |

Remote-holdout RF: event 1.000; no-scripted-event 0.890. The CNN has 5-seed results, with validation saturation noted (EXP-2026-11-18-RF, EXP-2026-11-19-CNN-*).

### 6.2 Fixed obfuscation (M3–M4)

**Frozen attackers degrade strongly; adaptive attackers recover.** Within-session event, dummy_medium, macro-F1 (Design M):

| Attacker | Macro-F1 |
|---|---|
| Frozen CNN | 46.6 ± 10.1 |
| Adaptive CNN | 92.3 ± 1.4 |
| Adaptive RF | 92.0 ± 0.6 |

- Window byte overhead for dummy_medium: 39.1 %.
- Padding and jitter: no material effect on adaptive attackers.
- Activity-aware selection: no candidate qualified (`selected = null`).

### 6.3 PPO (M5)

The pilot did not beat its marginal-matched control. The extension was stopped at round 4 (over budget; argmax mismatch). **Gate 5: NO-GO.**

### 6.4 M6

LLM context benefit not supported: llm − none +0.0130, CI [−0.0167, +0.0428]. No PPO variant scaled its spending with the budget.

### 6.5 CC-PPO

- **Safety:** 0 overspend and 0 latency violations for all guarded policies.
- **Primary:** P4 − P3 +0.0119, CI [+0.0030, +0.0208].
- **Criterion 3:** P4 − marginal +0.0042, Holm-adjusted p 0.069.
- **Criterion 7:** refit +0.0017, CI [−0.0055, +0.0089].
- **Other comparisons:** P5 − P4 −0.0122; P4 − heuristic +0.0004.
- **Held-out profiles:** no context benefit.
- **Utility-first profiles:** all PPO policies below no-shaping.

### 6.6 LLM-CC-PPO v2

| Gate | Outcome |
|---|---|
| S1 | passed under the author labels, but not robust to the label definition (label audit) |
| S2 | failed: E4 0.389 versus E1 0.267 and E3 0.533 |
| E7 | failed: wrong-accept 0.067; TinyLlama + validator 1/36 clear statements versus 16/36 for the rule baseline |

- **Cost:** about 7.5 s of offline generation per context; 725 MB of model storage; no online cost.
- **Pre-registered consequence:** no E4 PPO training.

### 6.7 Adaptive RF evaluation of the CC-PPO policies (`cc_adaptive_rf_results.md`, run `20261129_arf_full`)

- **Pre-registered primary result** (validation, generous/privacy-first, event windows): P4 − no shaping, adaptive-RF macro-F1 **−0.050, CI [−0.064, −0.035]**, 3 PPO seeds. The claim rule is satisfied, at 89 B/s (38 %) overhead.
- **Narrow mechanism:** 91 % of the errors are confusions between the two Wemo plugs.
- **No significant difference after Holm** for P4 against the heuristic, P3 or P5; none on background windows; none for the mixed attacker; none in the other profiles.
- **The frozen RF strongly overstates protection.**
- **The adaptive CNN was not evaluated.**

## 7. Trade-offs

1. **Privacy versus overhead.**
   - M4 shows overhead rising while adaptive F1 barely changes.
   - CC per-profile spending versus return.
   - **Pareto plot only from archived values. Privacy axis = adaptive attacker macro-F1, once available; the frozen proxy is not used as the privacy axis.**
2. **Frozen proxy versus adaptive robustness.** M4 (fixed schemes); CC Stage 3 refit; **[pending]** adaptive RF for the PPO policies.
3. **Semantic flexibility versus cost and reliability.** The LLM adds 7.5 s per context and 725 MB of storage. It delivers lower separability than the structured context and fails E7.
4. **Reliability versus separability.** Validation plus fallback improved reliability but lowered profile identification (E3 0.533 → E4 0.389).

## 8. Negative findings and failed gates (consolidated table)

| Item | Pre-registered or planned criterion | Outcome | Source |
|---|---|---|---|
| M4 activity-aware selection | ≤ 0.5 × reference overhead | no candidate | EXP-2026-11-26-ACTSEL |
| M5 Gate 4 pilot / extension | beat controls; within budget | NO-GO | M5 reports |
| M6 context benefit | CI > 0 | not supported | M6 report |
| CC criterion 3 | Holm-adjusted p < 0.05 | 0.069 | CC report |
| CC criterion 7 | refit CI > 0 | [−0.0055, +0.0089] | CC report |
| CC LLM claim rule | P5 − P4 > 0 (Holm) | −0.0122 | CC report |
| v2 S2 | E4 identification ≥ 0.9 | 0.389 | v2 Stage 1–2 results |
| v2 E7 | wrong-accept ≤ 0.05 | 0.067 | v2 Stage 1–2 results |
| v2 S1 robustness | false rejection ≤ 0.1 | 0.000 as labelled; 0.125 under alternative definitions | label audit |

## 9. Threats to validity and limitations

**Internal validity:**
- Reward proxy exploitation (CC criterion 7).
- 3 seeds (df = 2), so low power.
- Single-annotator labels written by the validator's designer.
- Author-written E7 benchmark.
- Prompt developed on dev seeds by the same author.
- Pilot-driven validator rules.

**Construct validity:**
- The privacy proxy is the true-class probability of an RF on summary features, not privacy.
- Accuracy and macro-F1 are fingerprinting performance, not formal privacy.
- No differential privacy.

**External validity:**
- One dataset (PingPong), with unverified MACs for some captures.
- Simulation only; no physical deployment.
- TinyLlama 1.1B only; MiniLM only.

**Statistical:**
- Windows are not independent.
- Validation blocks are reused across several CC analyses.
- Holm correction only within the declared families.

**Data handling:**
- M1–M4 used test data, as approved at the time. From M5 onwards there is no test evaluation.
- However, `load_setup` reads files that also contain test rows (see C14 in §10).

**Engineering:**
- One Stage 2 runtime slowdown (memory paging) that affected runtime only.
- The Stage 3 trajectory check was fixed before the full run.

## 10. Claims that need additional evidence (or rewording) before publication

| # | Claim (where it appears) | Status | What is needed |
|---|---|---|---|
| C1 | Any "privacy improvement" from PPO or CC-PPO | **Narrowly supported** against an adaptive RF: P4 − none −0.050, CI [−0.064, −0.035] on validation event windows, generous/privacy-first; mostly Wemo↔Wemo confusion. **Not supported** as a PPO- or context-specific benefit (P4 − heuristic, P4 − P3: not significant after Holm), nor for background windows | Use the exact §7 wording of `cc_adaptive_rf_results.md`. An adaptive CNN or sequence attacker, RF model-seed variance, and test-split confirmation (needs separate approval) |
| C2 | "P4 uses operator context" | Supported for the frozen proxy only | Report as "uses context to change spending"; the per-profile spending figure plus the counterfactual context-swap analysis (not yet run) |
| C3 | "Safety layer guarantees zero overspend" | Supported within simulator accounting (property tests, all runs) | State the scope: the simulator's byte accounting, the trailing-window definition and causal knowledge of its own dummy schedule |
| C4 | "Validator detects hallucinations" | Partially | Independent annotation (κ); stricter detection-reason recall; report 0.55–0.71, not a single number |
| C5 | "S1 passed" | Fragile | Report together with the label-definition sensitivity (0.125 under alternative definitions) |
| C6 | "TinyLlama extraction is worse than keywords" | Supported on the author benchmark only | Independently written statements (a different author, or a public corpus) |
| C7 | "LLM context is not worth its cost" | Supported for TinyLlama 1.1B in this design | Do not generalise to LLMs; a larger model or constrained-choice decoding is untested |
| C8 | "Adaptive attackers recover most protection" | Supported for fixed schemes (M4, test data) | Same for the PPO policies (pending) |
| C9 | Held-out profile generalisation | Not supported (P4 − P3 on held-out profiles −0.0024, CI includes 0) | — |
| C10 | "Context benefit" (M6, CC) | By design for CC (the preference changes the reward) | Present as "can exploit context", not as a novel benefit |
| C11 | Remote-holdout conclusions | Validation saturated (macro-F1 1.0) | State the limitation |
| C12 | Overhead within budget | True by construction | Report the overhead ratio, not "meets budget", as evidence |
| C13 | "Deterministic and reproducible" | Supported: identical regeneration; analysis re-run byte-identical | — |
| C14 | **"Test data were never loaded"** (M5 extension report, M6 report) | **Inaccurate wording** | `load_setup` reads the full `windows.npz` and the device traces (including test rows and packets) from disk, then keeps only train/val. Reword as "test rows and packets were read from disk but never used, transformed or evaluated", and add an explicit guard for future runs |
| C15 | Citations | None verified yet | Literature section must be written from checked sources; no invented citations |

## 11. Future work

- Adaptive RF and CNN evaluation of the PPO policies (if not completed).
- Independent annotation of the context outputs.
- Constrained-choice (log-likelihood) decoding for extraction.
- Larger instruction-tuned models.
- Multi-dataset validation (UNSW-IoTraffic, Deakin).
- Learned attackers inside the training loop (adversarial training with refitted attackers each round).
- Physical testbed.

## 12. Appendices

- Pre-registrations: CC-PPO, v2.
- Decision log D1–D50.
- Reproducibility: environment, seeds and commands (`reproducibility.md`).
- Full per-class tables.
- Audit logs.
- The E7 benchmark.
- Label files with the label audit.
