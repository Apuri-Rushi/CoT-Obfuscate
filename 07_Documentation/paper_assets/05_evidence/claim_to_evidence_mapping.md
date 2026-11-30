# Claim-to-evidence mapping

Every quantitative claim in `01_manuscript/cot_obfuscate_paper.md`, mapped to its archived experiment result. Result paths are relative to `05_Experiments/results/` (git-ignored; not copied here). "Log" = `07_Documentation/experiment_log.md`.

**Evidence status:**

| Status | Meaning |
|---|---|
| ✔ archived | The value is read from the archived file; tables are cross-checked automatically by `make_paper_tables.py` |
| ✔ log | The value comes from an archived log or report table that was itself written from the result files |
| ◐ bounded | Supported only with the stated scope or caveat |
| ✖ not supported | The paper reports it as **not** supported |

**Distinctions kept throughout:**
- frozen ≠ adaptive attacker;
- reward proxy ≠ evaluation attacker;
- frozen proxy P₀ ≠ refitted proxy P₀′;
- validation ≠ test;
- RF ≠ CNN;
- P3 / P4 / P5;
- structured ≠ LLM context.

## Abstract

| Paper claim | Section | Experiment | Result file | Figure / table | Status |
|---|---|---|---|---|---|
| 17 local captures, 13 devices | Abstract, §4.1 | M1 data build | `dataset_report.md` §6 | — | ✔ log |
| Medium-rate dummies: within-session event macro-F1, frozen CNN 0.466 vs adaptive CNN 0.923 (**test**) | Abstract, §7.2 | M4 Design M | `adaptive_obfuscation/20261126_m4_adaptive/summary.json` | Fig. 3a, Table 2 | ✔ archived |
| Safety layer: zero overspend for every guarded policy | Abstract, §7.4–7.5 | CC Stage 2; ARF | `cc_ppo/20261127_cc_stage2/analysis_stage2.json` (metrics); `cc_adaptive_rf/20261129_arf_full/analysis.json` (safety) | — | ◐ bounded (simulator accounting; scope in §5) |
| P4 − P3 = +0.0119, CI [+0.0030, +0.0208], 3 seeds (**CC return, frozen proxy, validation**) | Abstract, §7.4 | CC Stage 2 | `analysis_stage2.json` → `primary` | Table 3, Fig. 4a | ✔ archived |
| Not robust to proxy refit; 2 of 7 criteria failed | Abstract, §7.4 | CC Stage 3 | `analysis_stage2.json` → `refit_criterion7`; `cc_ppo_report.md` | Table 3 | ✔ archived |
| Adaptive RF, validation event windows: 0.995 → 0.945 (−0.050, CI [−0.064, −0.035]), 89 B/s (38 %) | Abstract, §7.5 | ARF | `cc_adaptive_rf/20261129_arf_full/analysis.json`, `attack_results.json` | Tables 4 and 6, Fig. 5 | ◐ bounded (adaptive RF only; one profile; simulation) |
| Almost entirely confusion between two same-vendor plugs | Abstract, §7.5 | ARF | `attack_results.json` (confusion matrices: 83/91 errors, pooled over 3 profiles) | — | ✔ archived |
| Not significantly larger than heuristic / P3 / P5 | Abstract, §7.5 | ARF | `analysis.json` → `secondary` (Holm) | Table 5 | ✔ archived (✖ superiority) |
| Grounded, validated context identifies the profile in 38.9 % of held-out cases (gate 90 %) | Abstract, §7.7 | v2 Stage 2 | `llm_cc_ppo_v2/20261129_v2_ctx/metrics.json` → `representation`, `gates` | Fig. 6a | ✔ archived (✖ S2) |
| Keyword baseline outperforms TinyLlama for free-text extraction | Abstract, §7.7 | v2 E7 | `metrics.json` → `e7` | — | ✔ archived (author benchmark) |

## §1 and §2

| Paper claim | Section | Experiment | Result file | Figure / table | Status |
|---|---|---|---|---|---|
| Unguarded PPO overspent on 20,148 steps | §1, §7.4 | CC Stage 2 (P1, M6 PPO, unguarded) | `analysis_stage2.json` → `metrics.P1_m6_feature_only_s42_unguarded.overspend_steps` | — | ✔ archived |
| Validator recall on real errors 0.60 (0.55–0.71 by label definition) | §1, §7.7 | v2 Stage 1; label audit | `metrics.json` → `real_grounded_detection`, `archived_v2_content_audit`; `llm_cc_ppo_v2_label_audit.md` §4 | — | ◐ bounded (author labels) |
| Literature statements [1]–[23] | §2 | — | `04_references/citation_mapping.md` | — | literature, not our evidence |

## §4 and §5 Data, threat model, architecture

| Paper claim | Section | Experiment | Result file | Figure / table | Status |
|---|---|---|---|---|---|
| Windows `[t − 1 s, t + 30 s)`; 3,383 windows; 256 packets; 60/20/20 split with 1-event guard; 6 remote-phone test captures | §4.1 | M1 build | `dataset_report.md` §6–7a | — | ✔ log |
| 11 verified identities; 14 verified MAC captures; 597 unverified windows | §4.1 | M1 | `dataset_report.md` §6; EXP-2026-11-18-RF | — | ✔ log |
| Test data: M3/M4 used; from M5 on read from disk but never used | §4.1, §9 | all | `06_reproducibility/data_handling.md`; `cc_adaptive_rf/20261129_arf_full/split_guard.json` | — | ✔ log / archived |
| B_ref 215.5 B/s; 600 s window; 50 ms bound; λ_bal 0.20327 | §5 | CC Stage 0 | `cc_ppo/20261127_cc_stage0/calibration.json`; `cc_ppo_preregistration.md` | — | ✔ archived |

## §6 Methods

| Paper claim | Section | Experiment | Result file | Figure / table | Status |
|---|---|---|---|---|---|
| RF: 500 trees, sqrt, balanced, seed 42, untuned; CNN: 5 seeds | §6.1 | M1/M2 | `05_Experiments/configs/rf_baseline.yaml`, `cnn_baseline.yaml` | — | ✔ config |
| 491,520 steps; seeds 42–44; 48 segments × 9 profiles; Holm over 7 | §6.3 | CC | `cc_ppo.yaml`; `cc_ppo_preregistration.md` | — | ✔ config |
| v2 gates S1 / S2 / E7; 90 held-out items | §6.4 | v2 | `llm_cc_ppo_v2.yaml`; `llm_cc_ppo_v2_preregistration.md` | — | ✔ config |
| ARF design: 14 + 14 blocks, 3 profiles, 3 attackers, claim rule | §6.5 | ARF | `cc_adaptive_rf.yaml`; `cc_adaptive_rf_preregistration.md` | — | ✔ config |

## §7.1–7.3 Results for M1–M6

| Paper claim | Section | Experiment | Result file | Figure / table | Status |
|---|---|---|---|---|---|
| Table 1 values (RF and CNN test accuracy / macro-F1) | §7.1 | M1, M2 | `rf_baseline/20261118_m1_rf/*__*.json`; `cnn_baseline/20261119_m2_cnn/*__summary.json` | Table 1, Fig. 2 | ✔ archived (auto-checked) |
| Remote validation saturated (macro-F1 1.0) | §7.1 | M2 | EXP-2026-11-19-CNN-RH | — | ✔ log |
| M3 (**frozen**, test): dummy_medium RF 97.5 → 63.3 %, CNN 95.6 → 54.2 %, 38.0 % overhead; padding raised CNN 94.3 → 98.9 % | §7.2 | M3 | `obfuscation_eval/20261126_m3_obf/`; EXP-2026-11-26-OBF table | — | ✔ log |
| Table 2 (M4 Design M, **test**) | §7.2 | M4 | `adaptive_obfuscation/20261126_m4_adaptive/summary.json` | Table 2, Fig. 3a | ✔ archived (auto-checked) |
| Dummy rates 0.1 / 0.5 / 1.0 per s → adaptive RF 94.2 / 92.6 / 91.4 %; overhead 7.9 / 39.1 / 77.8 % | §7.2 | M4 Design T | EXP-2026-11-26-ADAPT | — | ✔ log |
| Activity-aware: no candidate qualified; 31.0–97.4 % overhead; higher validation macro-F1 | §7.2 | M4 ACTSEL | `adaptive_obfuscation/20261126_m4_actsel/selection.json`; EXP-2026-11-26-ACTSEL | — | ✔ log |
| M5: PPO 0.028 / 0.020 / 0.019 vs marginal 0.028 / 0.018 / 0.017; heuristic 0.082 / 0.073 / 0.069; stopped at round 4 (10 / 64 episodes, 538 s); NO-GO | §7.3 | M5 | `ppo_shaping/20261127_m5_pilot`, `_ext`; EXP-2026-11-27-M5PILOT / M5EXT | — | ✔ log (✖ PPO > control) |
| M6: llm − none +0.0130, CI [−0.0167, +0.0428]; 19–22 / 48 tight-budget episodes over budget | §7.3 | M6 | `llm_context/20261127_m6_ctx`; EXP-2026-11-27-M6CTX | — | ✔ log (✖ benefit) |

## §7.4 CC-PPO

| Paper claim | Section | Experiment | Result file | Figure / table | Status |
|---|---|---|---|---|---|
| Table 3 (all rows) | §7.4 | CC Stages 2–3 | `analysis_stage2.json` | Table 3, Fig. 4a | ✔ archived (auto-checked) |
| P4 privacy-first spending about 50 / 62 / 87 B/s; P3 about 25 B/s | §7.4 | CC Stage 2 | `analysis_stage2.json` → `per_profile` | Fig. 4b | ✔ archived |
| Utility-first: all PPO below no shaping | §7.4 | CC Stage 2 | `analysis_stage2.json` → `per_profile` | Fig. 4b | ✔ archived |

## §7.5 Adaptive RF

| Paper claim | Section | Experiment | Result file | Figure / table | Status |
|---|---|---|---|---|---|
| Split guard: 0 overlap, 0 test rows; 1,344 rollouts; 0 overspend; 0 latency violations; max latency 10 ms | §7.5 | ARF | `split_guard.json`; `analysis.json` → `safety`; `attack_results.json` (overhead) | — | ✔ archived |
| No shaping reproduces M1 validation (0.995 / 0.996) | §7.5 | ARF vs M1 | `attack_results.json` (`none_r0`); `rf_baseline/20261118_m1_rf/within_session__event.json` | Table 6 | ✔ archived |
| Table 4 primary | §7.5 | ARF | `analysis.json` → `primary` | Table 4 | ✔ archived (auto-checked) |
| Table 5 secondary (Holm) | §7.5 | ARF | `analysis.json` → `secondary` | Table 5 | ✔ archived (auto-checked) |
| Table 6 macro-F1 and overhead | §7.5 | ARF | `attack_results.json` | Table 6, Fig. 3b | ✔ archived (auto-checked) |
| 83 / 91 P4 event errors Wemo ↔ Wemo (pooled over 3 profiles; generous 31 / 34, tight 32 / 34, moderate 20 / 23); generous per-class F1 (seed means): wemo-plug 0.973 → 0.713, wemo-insight-plug 0.974 → 0.740; other nine devices 0.973–1.000 | §7.5 | ARF | `attack_results.json` (confusion matrices, per_class) | — | ✔ archived |
| Background effect −0.0011 (Holm 1.000) and mixed-RF event effect −0.0373 (Holm 0.090) reported separately | §7.5 | ARF | `analysis.json` → secondary | Table 5 | ✔ archived |
| Spending trend (P3 28 → −0.032 … heuristic 188 → −0.061) | §7.5 | ARF | `attack_results.json` | Fig. 5 | ◐ descriptive, not pre-registered |

## §7.6–7.7 Trade-offs and LLM

| Paper claim | Section | Experiment | Result file | Figure / table | Status |
|---|---|---|---|---|---|
| M4: adaptive-RF loss 2.5–5.3 points; overhead up to 78 % | §7.6 | M4 Design T | EXP-2026-11-26-ADAPT | — | ✔ log |
| P3 − heuristic −0.0115 (Holm 0.019); P4 − heuristic +0.0004 (Holm 0.863) | §7.4 | CC Stage 2 | `analysis_stage2.json` → secondary | Table 3 | ✔ archived |
| dummy_medium window byte overhead: M3 38.0 % (transform seed 20261126); M4 Design T 38.7–40.4 %, mean 39.1 % (seeds 1101–1105); same `window_overhead()` scope | §7.2 | M3, M4 | M3 `within_session__dummy_medium.json` → `window_overhead`; M4 `summary.json` → `overhead_T` | Table 2 | ✔ archived |
| No Pareto claim | §7.6 | ARF | Table 5 (P4 − heuristic not significant) | Fig. 5 | ✔ (✖ dominance) |
| 25 / 54 archived outputs erroneous (author labels); examples | §7.7 | v2 | `metrics.json` → `archived_v2_content_audit`; `labels_archived_v2.yaml` | — | ◐ author labels |
| Validator rejects 37 %; recall 60 %; 0 false rejections; S1 fragile (0.125) | §7.7 | v2 Stage 1; label audit | `metrics.json`; `llm_cc_ppo_v2_label_audit.md` §4 | Fig. 6b | ◐ author labels |
| Held-out ID: E1 0.267, E2 0.322, E3 0.533, E4 0.389 | §7.7 | v2 Stage 2 | `metrics.json` → `representation` | Fig. 6a | ✔ archived (✖ S2) |
| Template text (E4-T, no LLM): between-profile cosine 0.846–0.981, mean 0.918 | §7.7 | v2 Stage 2 | `metrics.json` → `representation.E4T_template_only_384.between_profile_cosine` (min 0.8463, max 0.9810, mean 0.9182) | — | ✔ archived |
| E7: 1 / 36 vs 16 / 36; wrong-accept 0.067 vs 0.017 | §7.7 | v2 E7 | `metrics.json` → `e7`; `e7_rows.json` | — | ✔ archived (author benchmark; ✖ E7) |
| Cost: 7.5 s per context; MiniLM 0.027 s; 638 + 87 MB | §7.7 | v2 | `metrics.json` → `cost` | — | ✔ archived |

## §8–10

| Paper claim | Section | Experiment | Result file | Figure / table | Status |
|---|---|---|---|---|---|
| Table 7 hypothesis outcomes | §8 | all | `05_evidence/hypothesis_outcomes.md` | Table 7 | ✔ |
| 266 validation event windows; 19–38 per class | §9 | ARF | `attack_results.json` (per-class support) | — | ✔ archived |
| Conclusion: 5-point reduction at 38 % overhead; not better than heuristic | §10 | ARF | as above | Tables 4–6 | ◐ bounded |

## Not converted into privacy guarantees

Macro-F1 reductions are always described as **fingerprinting performance in simulation**. Neither the paper nor these assets claim a formal or differential-privacy guarantee.

**Note (template cosine, resolved 2026-11-30).** §7.7 previously quoted 0.968–0.995, a read-only Stage 0 audit check of the v1 profile text (`render_cc_profile`) that was never archived. It now quotes the archived v2 E4-T value, 0.846–0.981 with mean 0.918 (`metrics.json` → `representation.E4T_template_only_384.between_profile_cosine`). That is the template text studied in §7.7. The v1 value is kept only in the historical `llm_cc_ppo_v2_stage0_audit.md`.
