# Evidence inventory and claim audit (source of truth for the paper)

**Date:** 2026-11-29. **Branch:** `feature/llm-cc-ppo-v2` (nothing committed).

**Scope.** Every number in `cot_obfuscate_paper.md` must appear in this inventory with its archived source. Results live under `05_Experiments/results/` and are git-ignored; logs and configs are in `05_Experiments/`; reports are in `07_Documentation/`.

**Method.** No new results were computed for this document. Figure values are read directly from the archived JSON files by `07_Documentation/paper/make_paper_figures.py`, and are recorded with their source paths in `figures/figure_data.json`.

## 1. Evidence inventory

The dataset is the same for all experiments: the PingPong local-phone/standalone captures (17 captures, 13 devices). "Within" is the within-session temporal-blocked 60/20/20 split with a 1-event guard. "Remote" is the remote-phone holdout.

### Attacker baselines and fixed obfuscation (M1–M4)

**M1: RF baseline (`20261118_m1_rf`)**
- **RQ:** How identifiable are devices from 30 s windows?
- **Split:** within (train → test); remote (train → remote test).
- **Attacker:** RF, 39 summary features, untuned, seed 42. **Defence:** none.
- **Primary metrics:** test accuracy and macro-F1.
- **Result:** within event 0.9748 / **0.9672**; within background 0.9159 / 0.9109; remote event 1.000 / 1.000; remote background 0.8898 / 0.8805. Validation event 0.9962 / 0.9952.
- **Limitations:** 11 verified identities; one session; remote validation saturated.
- **Sources:** `rf_baseline/20261118_m1_rf/*.json`; EXP-2026-11-18-RF; `rf_baseline_report.md`.

**M2: 1D-CNN baseline (`20261119_m2_cnn`)**
- **RQ:** As M1, with packet sequences.
- **Split:** within, remote.
- **Attacker:** 1D-CNN with 256-packet sequences, seeds 42–46 (5).
- **Primary metrics:** test accuracy and macro-F1 (mean ± sd).
- **Result:** within event macro-F1 **0.944 ± 0.015** (accuracy 0.956 ± 0.012); within background 0.887 ± 0.006; remote event 0.935 ± 0.070; remote background 0.940 ± 0.053.
- **Limitations:** validation saturates at 1.0; seed instability (remote).
- **Sources:** `cnn_baseline/20261119_m2_cnn/*__summary.json`; EXP-2026-11-19-CNN-*.

**M3: fixed obfuscation against frozen attackers (`20261126_m3_obf`)**
- **RQ:** Do padding, jitter and dummies reduce frozen-attacker accuracy?
- **Split:** test (transformed).
- **Attacker:** frozen M1 RF and M2 CNNs. **Defence:** padding, jitter, dummies, combined.
- **Primary metrics:** test accuracy; window and trace byte overhead.
- **Result:** within event, original → dummy_medium: RF 97.5 → **63.3 %**, CNN 95.6 → 54.2 %, at 38.0 % window overhead. Padding lowers RF but not CNN accuracy. Remote background pad_block_high: CNN *rises* 94.3 → 98.9 %.
- **Limitations:** frozen attackers only; not evidence of robust protection.
- **Sources:** `obfuscation_eval/20261126_m3_obf/`; EXP-2026-11-26-OBF.

**M4: adaptive attackers (`20261126_m4_adaptive`, `_actsel`)**
- **RQ:** Does protection survive retraining?
- **Split:** test (transformed train/val/test); activity-aware selection on validation only.
- **Attacker:** frozen CNN; adaptive RF and CNN retrained on transformed training data. **Defence:** same as M3, plus activity-aware candidates.
- **Seeds:** Design T: transform seeds 1101–1105. Design M: model seeds 42–46.
- **Primary metric:** test macro-F1.
- **Result:** within event dummy_medium: frozen CNN **46.6 ± 10.1**, adaptive CNN **92.3 ± 1.4**, adaptive RF **92.0 ± 0.6** (39.1 % window overhead). Background: frozen CNN 26.1, adaptive CNN 84.8, adaptive RF 88.2 (106.1 %). Within-event adaptive RF at dummy rates 0.1 / 0.5 / 1.0 per s: 94.2 / 92.6 / 91.4 at 7.9 / 39.1 / 77.8 % overhead. Activity-aware: **no candidate qualified**.
- **Limitations:** test data were used (approved for M3/M4).
- **Sources:** `adaptive_obfuscation/20261126_m4_adaptive/summary.json`; EXP-2026-11-26-ADAPT / ACTSEL.

### Reinforcement learning (M5–M6)

**M5 Gate 3/4: PPO pilot and extension (`20261127_m5_pilot`, `_ext`)**
- **RQ:** Can PPO beat simple shaping under a cross-fitted RF reward proxy?
- **Split:** training blocks (64 segments); validation for selection.
- **Attacker:** reward proxy RF (cross-fitted), refitted per round. **Defence:** PPO, b = 0.5, 8 actions; seed 42.
- **Primary metric:** episode return against marginal-matched, uniform and heuristic controls.
- **Result (pilot, rounds 1–3):** PPO 0.028 / 0.020 / 0.019 against marginal 0.028 / 0.018 / 0.017 (within 1.5 SE), and heuristic 0.082 / 0.073 / 0.069.
- **Result (extension):** stopped at round 4 (over budget, 10 of 64 episodes; maximum 538 s); round 4 − heuristic −0.0496. **NO-GO.**
- **Limitations:** one seed; proxy reward.
- **Sources:** `ppo_shaping/…`; EXP-2026-11-27-M5PILOT / M5EXT; M5 reports.

**M6: LLM context PPO (`20261127_m6_ctx`)**
- **RQ:** Does TinyLlama/MiniLM context help PPO?
- **Split:** train; validation (48 segments × 3 budgets).
- **Attacker:** frozen round-0 proxy. **Defence:** PPO with none / llm / shuffled / numeric context; seed 42.
- **Primary metric:** return difference.
- **Result:** llm − none **+0.0130**, CI [−0.0167, +0.0428] (not supported). No PPO variant scaled spending with the budget. 19–22 of 48 tight-budget episodes went over budget for every PPO variant (heuristic: 1).
- **Limitations:** one seed; no safety layer.
- **Sources:** EXP-2026-11-27-M6CTX; `milestone6_llm_context_report.md`.

### CC-PPO, LLM-CC-PPO v2 and the adaptive-RF evaluation

**CC-PPO, Stages 0–3 (`20261127_cc_stage0` – `stage3`)**
- **RQ:** Can a context-conditioned, budget-safe PPO use operator context, and does the gain survive a proxy refit?
- **Split:** train; validation (48 segments × 9 profiles).
- **Attacker:** frozen proxy P₀; one-shot refit P₀′ (Stage 3).
- **Defence:** MaskablePPO plus safety layer. P2 (old reward), P3 (no context), P4 (structured), P5 (LLM), P5s (shuffled); controls marginal(X), uniform, heuristic, none; P1 unguarded (historical).
- **Seeds:** 42, 43, 44.
- **Primary metrics:** paired return difference with the seed as the unit; Holm over 7 secondary tests.
- **Result:**
  - P4 − P3 **+0.0119**, CI [+0.0030, +0.0208], p 0.029, d_z 3.33.
  - P4 − marginal(P4) +0.0042, CI [+0.0023, +0.0062], Holm-adjusted p **0.069** (criterion 3 failed).
  - Refit: +0.0017, CI [−0.0055, +0.0089] (criterion 7 failed).
  - P5 − P4 −0.0122 (Holm-adjusted p 0.088). P4 − heuristic +0.0004.
  - Held-out profiles: P4 − P3 −0.0024, CI [−0.0204, +0.0156].
  - 0 overspend and 0 latency violations for guarded policies. P1 (unguarded): **20,148** overspend steps.
  - λ_bal = 0.20327.
- **Limitations:** n = 3; proxy-specific; the context benefit exists by design.
- **Sources:** `cc_ppo/20261127_cc_stage2/analysis_stage2.json`; `cc_ppo_report.md`; `cc_ppo_preregistration.md`.

**LLM-CC-PPO v2, Stages 1–2 (`20261129_v2_ctx`)**
- **RQ:** Can grounded, validated TinyLlama context become reliable and separable? Can TinyLlama extract configurations from free text (E7)?
- **Data:** no traffic data. 9 profiles × seeds 0–14 of TinyLlama output; 60 author-written statements.
- **Validator:** deterministic, rule- and lexicon-based. **Defence:** none; no PPO (S2 failed).
- **Primary metrics:** S1, S2 and E7 gates.
- **Result:**
  - **S1 passed** under author labels: corruption recall 1.00; false rejection 0/27 and 0/28. Real-output recall 0.60. False rejection becomes 0.125 under alternative label definitions.
  - **S2 failed:** E4 identification **0.389** (35/90). E1 0.267, E2 0.322, E3 0.533; E4 accepted rate 0.630.
  - **E7 failed:** wrong-accept **0.067**. TinyLlama + validator: 1/36 clear statements correct; rule baseline 16/36.
  - Generation 7.48 s mean per context; storage 638 + 87 MB.
- **Limitations:** single-annotator author labels; author-written benchmark; TinyLlama only.
- **Sources:** `llm_cc_ppo_v2/20261129_v2_ctx/metrics.json`; `llm_cc_ppo_v2_stage12_results.md`; `llm_cc_ppo_v2_label_audit.md`; v2 pre-registration.

**Adaptive-RF evaluation of CC-PPO (`20261129_arf_full`)**
- **RQ:** Do the CC-PPO policies reduce fingerprinting by an RF retrained on their shaped traffic?
- **Split:** training blocks (attacker fit); **validation** blocks (scoring).
- **Attacker:** unshaped RF (frozen-type), adaptive RF (primary), mixed RF; M1 configuration, seed 42.
- **Defence:** P3, P4, P5 (seeds 42–44); heuristic and uniform (3 replicates each); none. Three profiles.
- **Primary metric:** adaptive-RF event macro-F1 difference; the PPO seed is the unit; Holm over 9.
- **Result:**
  - P4 − none **−0.0498**, CI [−0.0642, −0.0354], p 0.0045, d_z −8.58 (claim rule met). P4 overhead 89.4 B/s (0.384).
  - Only heuristic − none survives Holm: −0.0608, adjusted p 0.042.
  - P4 − P3 −0.0175 (adjusted p 0.46); P4 − heuristic +0.0110 (0.56); P5 − P4 +0.0042 (1.0); background −0.0011; mixed −0.0373 (0.090).
  - 83 of 91 P4 event errors are Wemo ↔ Wemo confusions, **pooled over the three evaluated profiles** (generous/privacy-first 31 of 34; tight/privacy-first 32 of 34; moderate/utility-first 20 of 23). Generous/privacy-first per-class F1 (seed means): wemo-plug 0.713 and wemo-insight-plug 0.740, against 0.973 and 0.974 without shaping; the other nine devices 0.973–1.000.
  - 0 overspend, 0 latency violations. No shaping = M1 validation result (0.995).
- **Limitations:** n = 3; fixed RF seed; 266 event windows; within-session only; no adaptive CNN.
- **Sources:** `cc_adaptive_rf/20261129_arf_full/{analysis,attack_results}.json`; `cc_adaptive_rf_results.md`; `cc_adaptive_rf_preregistration.md`.

## 2. Hypothesis outcomes

| Hypothesis / gate | Outcome | Evidence |
|---|---|---|
| Fixed obfuscation lowers **frozen**-attacker accuracy (M3) | **Supported** | dummy_medium RF 97.5 → 63.3 % |
| The reduction survives **adaptive** attackers (M4) | **Not supported** | adaptive RF 92.0, CNN 92.3 (from 96.7 / 94.4) |
| Activity-aware dummies halve overhead at equal or better protection (M4) | **Not supported** | no candidate qualified |
| PPO beats its marginal-matched control (M5 Gate 4) | **Not supported** | within 1.5 SE; NO-GO |
| LLM context improves PPO (M6) | **Not supported** | CI includes 0 |
| CC criterion 1: zero overspend | **Supported** | 0 steps |
| CC criterion 2: no latency violations | **Supported** | 0 |
| CC criterion 3: P4 > marginal (Holm) | **Not supported** | Holm-adjusted p 0.069 |
| CC criterion 4: P4 − P3 CI > 0 | **Supported** | [+0.0030, +0.0208] |
| CC criterion 5: overhead ≤ budget | Not discriminating | guaranteed by construction |
| CC criterion 6: sign consistent in 3 seeds | **Supported** | 3/3 |
| CC criterion 7: survives proxy refit | **Not supported** | [−0.0055, +0.0089] |
| CC LLM claim rule: P5 > P4 | **Not supported** | −0.0122 |
| v2 S1: validator | **Supported under author labels; fragile** | 0.125 under alternatives |
| v2 S2: E4 identification ≥ 0.9 | **Not supported** | 0.389 |
| v2 E7: wrong-accept ≤ 0.05 | **Not supported** | 0.067 |
| ARF primary: P4 lowers adaptive-RF macro-F1 vs none | **Supported (narrow)** | −0.050, CI [−0.064, −0.035] |
| ARF: P4 better than heuristic / P3 / P5 | **Not supported** | all not significant after Holm |
| ARF: P4 effect on background windows / mixed RF / other profiles | **Not supported** (not established) | see above |

## 3. Claim audit

Each entry: the claim as it appears or could appear, the verdict, and the action taken.

**C-A: "P4 improves privacy."**
- **Verdict:** overstated.
- **Action:** use the bounded ARF wording, which states:
  - adaptive RF only; validation event windows; one profile; simulation;
  - −0.050, at 89 B/s;
  - Wemo-only mechanism;
  - not better than the heuristic or P3.

**C-B: "P4 is better than P3 / the heuristic."**
- **Verdict:** **unsupported for privacy** (adaptive RF, not significant after Holm). For CC *return*, P4 − P3 is supported against the frozen proxy only, and P4 − heuristic is +0.0004 (no difference).
- **Action:** say "P4 earns higher CC return than P3 against the frozen proxy". Do not say "P4 is superior".

**C-C: "LLM context improves the policy or privacy."**
- **Verdict:** unsupported. M6 and CC show the opposite tendency; v2 S2 and E7 failed; ARF P5 − P4 is +0.004 (not significant after Holm).
- **Action:** report it as a negative finding.

**C-D: "Validator detects or eliminates hallucinations."**
- **Verdict:** partly supported. It detects some errors: recall 0.60, and 0.55–0.71 depending on the label definition. It does not eliminate them. The labels are author annotations.
- **Action:** say "detects and controls a subset".

**C-E: "S1 passed."**
- **Verdict:** true under the pre-registered labels, but fragile.
- **Action:** always report the 0.125 sensitivity alongside it.

**C-F: "Safety layer guarantees zero overspend."**
- **Verdict:** supported within scope.
- **Action:** state the scope: simulator byte accounting; trailing 600 s window; causal knowledge of the defender's own dummy schedule; observed 0 in every guarded run, plus property tests.

**C-G: "Reduced macro-F1 = privacy."**
- **Verdict:** overstated.
- **Action:** use "fingerprinting performance in simulation". There is no formal or differential-privacy guarantee.

**C-H: "Test data never loaded" (old M5 and M6 wording).**
- **Verdict:** inaccurate; corrected on 2026-11-29.
- **Action:** use "files containing test-period rows and packets are read from disk; M5 onwards never used, transformed or evaluated them; M3/M4 evaluated on test as approved".

**C-I: "Results generalise to IoT devices or deployments."**
- **Verdict:** unsupported.
- **Action:** restrict to PingPong (17 local captures, 13 devices), the within-session protocol (plus remote for M1–M4), and simulation.

**C-J: "The heuristic gives privacy."**
- **Verdict:** narrowly supported in the same sense as P4: −0.061 (adjusted p 0.042), at 188 B/s (0.81 overhead), with the same Wemo pattern.
- **Action:** report with the overhead.

**C-K: "Adaptive attackers recover the protection."**
- **Verdict:** supported for the M4 fixed schemes (test split) and for the PPO policies under the RF (validation), not under the CNN.
- **Action:** state which attacker and which split.

**C-L: "Spending explains the reduction."**
- **Verdict:** descriptive only; not a pre-registered test.
- **Action:** label it as descriptive.

**C-M: "P4 matches the heuristic at half the spending."**
- **Verdict:** not established, because P4 − heuristic is not significant.
- **Action:** do not claim efficiency.

**C-N: Citations.**
- **Verdict:** 18 references verified via publisher, ACL, NeurIPS, JMLR, USENIX, arXiv or DOI records (see `references.md`).
- **Action:** literature claims are paraphrased from the verified abstract-level descriptions, and kept separate from our findings.

## 4. Final quality audit (performed after writing the paper)

| Check | Status |
|---|---|
| Every table number matches §1 and the archived files | Checked against `analysis_stage2.json`, `metrics.json`, `analysis.json`, `attack_results.json`, `figure_data.json` and the experiment-log tables |
| Figures have axis labels, units and captions | Yes. Captions are in the paper; units are B/s, ratio and macro-F1 |
| Every hypothesis has an explicit outcome | §2 above; Table 7 of the paper |
| Limitations are visible | §9 of the paper, plus caveats beside each result |
| No generalisation beyond the dataset and threat model | Checked in the abstract, discussion and conclusion |
| Abstract agrees with the conclusion | Checked |
| Citations are real | 23 entries, each with a verified link or DOI. [1], [3], [16] and [20]–[23] were checked against publisher-deposited Crossref records on 2026-11-30; [19] is the official model card |
