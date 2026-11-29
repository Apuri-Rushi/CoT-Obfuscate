# Experiment Log

Learning experiments so far: the Random Forest device-identification baseline
(EXP-2026-11-18-RF, below), the 1D-CNN baselines, the first NON-ADAPTIVE obfuscation evaluation
(EXP-2026-11-26-OBF) and the Milestone 4 adaptive-attacker evaluation with the validation-only
activity-aware scheduler selection (EXP-2026-11-26-ACTSEL, EXP-2026-11-26-ADAPT). No RL or LLM
experiments have been run before Milestone 5; M5–M6 and CC-PPO entries are listed below.

## EXP-2026-11-29-ARF — CC-PPO adaptive-RF privacy evaluation (validation only), run `20261129_arf_full`

* Commands: `run_cc_adaptive_rf.py --phase rollout|attack|analyse --run-id 20261129_arf_full`, exit 0. Log `05_Experiments/logs/20261129_arf_full.log`.
  * Pre-registration `cc_adaptive_rf_preregistration.md`, frozen before the run (sha `af5c4712…`).
  * Smoke run `20261129_arf_smoke`: engineering only.
* Matrix:
  * P3, P4, P5 at seeds 42–44; heuristic and uniform with 3 replicates; no shaping;
  * 3 profiles (generous/privacy-first primary, tight/privacy-first, moderate/utility-first);
  * 1,344 block rollouts.
  * Attackers: unshaped, adaptive and mixed RF (Milestone 1 configuration, seed 42, not tuned), scored on validation windows.
* Integrity:
  * Split guard: 0 overlap, 0 test rows used. Attacker isolation asserted.
  * **0 steps over budget, 0 latency violations.**
  * No shaping reproduces the M1 RF validation macro-F1 (0.995) and accuracy (0.996).
  * Runtime: rollouts 1,543 s (4 workers), attackers 436 s; peak RSS ≤ 375 MB.
* **Primary** (P4 − none, generous/privacy-first, adaptive RF, event macro-F1): **−0.0498, CI [−0.0642, −0.0354]**, p 0.0045. The claim rule is satisfied. P4 overhead: 89.4 B/s (38.4 %).
* **Secondary:** only heuristic − none survives Holm (−0.061, Holm-adjusted p 0.042). Not significant after Holm:
  * P4 − heuristic +0.011; P4 − P3 −0.018; P5 − P4 +0.004;
  * background windows −0.001; mixed RF −0.037 (Holm-adjusted p 0.09);
  * the tight and moderate/utility profiles.
* **Mechanism:** 91 % of P4's event errors are wemo-plug ↔ wemo-insight-plug confusions. The unshaped (frozen) RF overstates protection (P4 0.788 against adaptive 0.945).
* Report: `07_Documentation/cc_adaptive_rf_results.md`. Figure: `.../plots/fig_arf_privacy_vs_overhead.png`.
* Adaptive CNN evaluation of PPO traffic was not performed (R4).

## TEST-2026-11-29-ARF — regression suite before the adaptive-RF run

* Command: `.venv/Scripts/python.exe -m pytest -q`
* Result: **421 passed** (408 previous + 13 in `tests/test_cc_adaptive_rf.py`, 7 of them on real data), 60 s.

## EXP-2026-11-29-V2CTX — LLM-CC-PPO v2 Stages 1–2: context reliability, representation, E7 (no PPO; no traffic data)

* Pilot: `run_v2_context.py --phase pilot`, runs `20261129_v2_pilot`, `_pilot2`, `_pilot3`. Development seeds 100–102 of the training profiles only; no metric uses them.
  * Outcome: the slot prefill and the parsing rules (pre-registration A1).
* Generation: `--phase generate --run-id 20261129_v2_ctx`, exit 0, 2,001 s, peak RSS 689 MB.
  * 144 grounded generations, 90 with the old prompt, 60 E7 extractions.
  * All regenerations identical. The old prompt reproduces all 9 archived seed-5 outputs.
* Analysis: `--phase analyse --run-id 20261129_v2_ctx`, exit 0, 30 s, 401 MB.
  * Labels were written before the validator was run (sha `70cfd3a6…` archived, `4854a7f2…` grounded).
* Gates (pre-registered):
  * **S1 PASSED**: corruption recall 1.00 for all types; false rejection 0 / 27 on valid variants and 0 / 28 on real outputs.
  * **S2 FAILED**: E4 held-out identification **0.389** (35 / 90), threshold 0.9. E1 0.267, E3 0.533; E4 accepted rate 0.630.
  * **E7 FAILED**: wrong-accept 0.067 (threshold 0.05).
* Other results:
  * Recall on real labelled errors: 0.60 (grounded, 21 / 35) and 0.60 (archived, 15 / 25).
  * E7 clear-statement correct rate: TinyLlama + validator 1 / 36; rule baseline 16 / 36.
* Consequence: **no PPO training of E4** (pre-registered stop). Report: `07_Documentation/llm_cc_ppo_v2_stage12_results.md`.

## TEST-2026-11-29-V2 — regression suite after the v2 context modules

* Command: `.venv/Scripts/python.exe -m pytest -q`
* Result: **408 passed** (381 previous + 27 in `tests/test_v2_context.py`), 14 library deprecation warnings, 69 s.

## EXP-2026-11-27-CC — CC-PPO (D50): Stages 0–3 (pre-registered; report `07_Documentation/cc_ppo_report.md`)

Pre-registration: `07_Documentation/cc_ppo_preregistration.md`, sha256 `884fb6be…`. Frozen before training; still identical after the analysis. No test data.

* **Stage 0** — `stage0_cc_rewards.py`, run `20261127_cc_stage0`, 1,008 s, training segments only.
  * λ_bal = 0.20327 (calibration sha `e2d7466c…`). The safety layer gives 0 overspend for every policy.
  * Red flag: `pad_medium` is the best constant action for balanced and utility-first.
  * LLM context v2 (`build_cc_context.py`, max_tokens 128; v1 truncated 96 % of outputs at 48 tokens):
    2 % truncated; held-out paraphrase identification 22 % (chance 11 %).
* **Stage 1 gate** — run `20261127_cc_stage1`, seed 42, P4 only. **PASSED.**
  * P4 − marginal(P4) +0.0051, segment CI [+0.0026, +0.0076].
  * 0 overspend, 0 latency violations. Training 560 s, 412 MB.
* **Stage 2** — `run_cc_experiment.py --run-id 20261127_cc_stage2 --stage0 20261127_cc_stage0 --configs P2 P3 P4 P5 P5s --seeds 42 43 44 --parallel 4 --include-p1`.
  * Exit 0. Training 7,676 s; evaluation 7,420 s; peak RSS ≤ 416 MB. Log `05_Experiments/logs/20261127_cc_stage2.log`.
  * Four runs were about 3× slower because of system-wide memory paging from other applications (runtime only).
  * Analysis: `analyse_cc.py --runs 20261127_cc_stage2 --stage 2 --refit-run 20261127_cc_stage3`.
  * Results:
    * primary P4 − P3 **+0.0119**, seed CI [+0.0030, +0.0208], 3/3 seeds positive;
    * P4 − marginal(P4) +0.0042, CI [+0.0023, +0.0062], **Holm-adjusted p 0.069**;
    * P5 − P4 −0.0122 (Holm-adjusted p 0.088); P4 − heuristic +0.0004 (p 0.86);
    * held-out P4 − P3 −0.0024, CI includes 0;
    * 0 overspend and 0 latency violations for every safety-layer policy;
    * P1 (M6 PPO, no safety layer): 20,148 overspend steps.
* **Stage 3** — `stage3_cc_refit.py --run-id 20261127_cc_stage3 --stage0 20261127_cc_stage0 --source-run 20261127_cc_stage2 --seeds 42 43 44`, exit 0, 2,666 s.
  * Smoke run `20261127_cc_stage3_smoke` (2 segments; not a result) exposed a row-order bug in the trajectory-identity check. It was fixed to match by (segment, profile) before the full run.
  * Rebuilt P₀ equals the frozen P₀; validation overlap 0/480; trajectories identical to Stage 2.
  * Against the refitted proxy, P4 − marginal(P4) **+0.0017, CI [−0.0055, +0.0089]**.
* **Verdict against the pre-registered criteria: NOT met.**
  * Criteria 1, 2, 4 and 6 pass; criterion 5 does not discriminate.
  * Criterion 3 fails (Holm) and criterion 7 fails (proxy refit).
  * No LLM benefit.
* Figures: `05_Experiments/results/cc_ppo/20261127_cc_stage2/plots/`.

## TEST-2026-11-27-CC — regression suite before CC-PPO training

* Command: `.venv/Scripts/python.exe -m pytest -q`
* Result: **381 passed**. That is 342 previous, plus 34 in `tests/test_cc_safety.py` (including randomized zero-overspend property tests) and 5 in `tests/test_cc_analysis.py`.
* The CC tests were re-run after the Stage 3 fix to the check and the figure change: 39 passed.

## EXP-2026-11-27-M6CTX — Milestone 6 LLM context pipeline and minimum experiment (D49)

* Context build (REAL inference): `build_context_embeddings.py --run-id 20261127_m6_context` (exit 0, 151 s;
  log `05_Experiments/logs/20261127_m6_context.log`). TinyLlama 1.1B Chat Q4_K_M (llama-cpp-python 0.3.2, CPU,
  greedy) + all-MiniLM-L6-v2: 3 operator profiles (budget 0.25 / 0.5 / 1.0) -> 3 descriptions -> 384-d embeddings.
  Generation 2.9–5.6 s per profile (64 tokens, truncated at the limit), encoding 19–45 ms; regeneration and
  re-encoding identical; cosine similarity between the three embeddings 0.965–0.987. Outputs contain a
  hallucination ("duplex packets") and misstate the latency bound as an average.
* Experiment: `run_context_experiment.py --run-id 20261127_m6_ctx --context-run 20261127_m6_context` (exit 0;
  training 1,263 s, validation 443 s; log `05_Experiments/logs/20261127_m6_ctx.log`); smoke run
  `20261127_m6_ctx_smoke` (16,384 steps, 2 segments; not a result). Conditions none / llm / shuffled / numeric,
  PPO seed 42, 491,520 steps each, budget drawn per episode, frozen training-only round-0 proxy of the pilot;
  validation: 48 segments × 3 budgets, stochastic policies, validation windows in proxy training data 0/480;
  no test data.
* Result (pre-registered rule): **context benefit not supported**. llm − none +0.0130 ± 0.0148 (95 % CI
  [−0.0167, +0.0428]); llm − shuffled +0.1222 ± 0.0474 (driven only by the shuffled policy's budget failures at
  b = 0.25; at b = 0.5 / 1.0 llm is slightly below shuffled); llm − numeric +0.0330 ± 0.0197 (CI includes 0);
  llm − heuristic −0.0889 ± 0.0095. No PPO variant scales its spending with the budget (36–49 B/s at all
  budgets); 19–22 of 48 tight-budget episodes over budget for every PPO variant (heuristic: 1). 0 latency
  violations. Report: `07_Documentation/milestone6_llm_context_report.md`.

## TEST-2026-11-27-M6 — regression suite after the LLM context pipeline

* Command: `.venv/Scripts/python.exe -m pytest -q`
* Result: **342 passed** (321 previous + 21 new in `tests/test_context_pipeline.py`, of which 1 runs real
  TinyLlama / MiniLM inference and 20 use mocks or synthetic traces), 14 library deprecation warnings, 65 s.

## EXP-2026-11-27-M5EXT — Milestone 5 Gate 4 extension (D48.1–D48.6), run `20261127_m5_ext`

* Command: `train_ppo_extension.py --run-id 20261127_m5_ext` (exit 0, 5,333 s; config
  `05_Experiments/configs/ppo_extension.yaml`; log `05_Experiments/logs/20261127_m5_ext.log`); report
  `make_extension_report.py --run-id 20261127_m5_ext --pilot 20261127_m5_pilot --diagnostic 20261127_m5_ext_diagnostic`.
  Preceded by smoke run `20261127_m5_ext_smoke` and the read-only SNR diagnostic `20261127_m5_ext_diagnostic` (894 s).
* Resumed from pilot `ppo_round3.zip` (seed 42, b = 0.5, all settings frozen); planned rounds 4–6 × 999,424 steps.
* Integrity: rebuilt pilot proxies P_0–P_3 identical; continuation reproducible; no non-finite values; 0 latency
  violations; validation windows in proxy training data 0/480; no test data.
* **Stopped after round 4** (pre-registered D48.6): stochastic PPO over budget (538 s max, 10/64 evaluation episodes);
  argmax mismatch flag (budget-use diff +0.257, over-budget share diff +0.213). Rounds 5–6 not run.
* Result (one seed, RF proxy, simulation): round-4 PPO (stochastic) − marginal-matched −0.0111 ± 0.0113 (vs P_3),
  − heuristic −0.0496 ± 0.0124; policy drifted to dummy_medium (22.6 % stochastic, 46.4 % argmax); entropy 1.69;
  explained variance 0.86 → 0.27.
* Validation selection (frozen P_4, 48 segments): dR_context +0.0005 / −0.0011 / +0.0008 / −0.0132 for checkpoints
  1–4, all CIs include 0; checkpoint 4 ineligible (1,780 s over budget); **selected checkpoint 3**.
* Recommendation: NO-GO for Gate 5. Report: `07_Documentation/milestone5_gate4_extension_report.md`.

## TEST-2026-11-27-EXT — regression suite after the Gate 4 extension code

* Command: `.venv/Scripts/python.exe -m pytest -q`
* Result: **321 passed** (317 previous + 4 new extension tests), 14 warnings (library deprecation warnings), 171 s.

## EXP-2026-11-27-M5PILOT — Milestone 5 Gate 4 PPO pilot, run `20261127_m5_pilot`

* Command: `train_ppo_pilot.py --run-id 20261127_m5_pilot` (exit 0, 2,306 s; config
  `05_Experiments/configs/ppo_pilot.yaml`; log `05_Experiments/logs/20261127_m5_pilot.log`); report
  `make_pilot_report.py --run-id 20261127_m5_pilot`. Preceded by two smoke runs. Training blocks only.
* b = 0.5, PPO seed 42, 3 adversarial rounds × 98,304 steps (144 training episodes); evaluation on 64 fixed
  1,800 s training segments, stochastic and argmax, against P(k−1) and the refitted P(k).
* Integrity: PPO reproducibility (identical parameters), normaliser identical to Gate 3 re-validation, no NaN,
  0 latency-bound violations, 0 s over budget, no stop condition, mismatch inside the Gate 3 range.
* Result (descriptive, one seed): entropy 2.08 → 1.93; PPO (stochastic) return 0.028 / 0.020 / 0.019 vs
  marginal-matched 0.028 / 0.018 / 0.017 (paired difference within 1.5 SE), uniform random 0.036 / 0.023 / 0.020,
  budget-aware heuristic 0.082 / 0.073 / 0.069. Argmax policy drifts to padding (60 % in round 3).
* Recommendation: NO-GO for the full Gate 5 campaign as configured; approve a longer pilot and decide the
  evaluation mode and validation selection metric first. Report: `07_Documentation/milestone5_gate4_report.md`.

## VAL-2026-11-27-M5G3R — Milestone 5 Gate 3 re-validation after R1–R3 (no PPO), run `20261127_m5_gate3_reval`

* Command: `run_gate3_validation.py --config 05_Experiments/configs/ppo_gate3_revalidation.yaml --run-id
  20261127_m5_gate3_reval` (exit 0, 2,904 s; log `05_Experiments/logs/20261127_m5_gate3_reval.log`); tables:
  `make_gate3_revalidation_tables.py --before 20261127_m5_gate3 --after 20261127_m5_gate3_reval`. Training blocks only.
* Same seeds / policies / 64 episodes as the first run; episodes 1,800 s (R1); time-integrated budget penalty (R2);
  union round-0 proxy with per-window folds (R3); warm-up variant measured in the mismatch phase.
* No shaping exactly 0 (64/64); 0 latency-bound violations; labels shuffled → observations identical; fresh-process
  re-runs and proxy refit identical; 0 windows with conflicting folds.
* Round-0 proxy on unshaped event windows: 0.942 → 0.990 (unshaped-trained reference 0.994).
* Mismatch (continuous − episode): budget use reduced by about two-thirds; the budget-aware heuristic's privacy
  shortfall 14–22 % → 2.5–5 % (within noise), confined to the first 600 s; the same-policy warm-up removes it.
* Recommendation: GO for the Gate 4 pilot with conditions (mismatch check per checkpoint; padding-exploitation
  monitoring). Report: `07_Documentation/milestone5_gate3_report.md` §10.

## VAL-2026-11-27-M5G3 — Milestone 5 Gate 3: environment and reward validation (no PPO), run `20261127_m5_gate3`

* Command: `run_gate3_validation.py --run-id 20261127_m5_gate3` (exit 0, 1,237 s; config
  `05_Experiments/configs/ppo_gate3.yaml`; log `05_Experiments/logs/20261127_m5_gate3.log`).
  Training blocks only; no validation or test data read. Preceded by a 2-episode smoke run.
* 64 fixed training segments × (no shaping, uniform random, marginal example, 8 constant actions,
  budget-aware heuristic) × budgets 0.25 / 0.5 / 1.0 × B_ref; round-0 proxy on uniform-random-shaped
  training windows (cross-fitted); continuous-vs-episode mismatch on the same segments.
* No shaping: return exactly 0 in 64/64 episodes. 0 latency-bound violations. Labels shuffled:
  observations identical (real data). Cross-fitting: in-fold accuracy 1.000 vs held-out 0.952 /
  0.896 (event / background).
* Issues: zero-initialised episodes understate the budget state (≈ half) and violations (up to 12×);
  the incremental budget penalty is noise-driven in continuous operation; round-0 proxy biased on
  unshaped traffic (event acc 0.942 vs 0.994); RF proxy credits padding (risk).
* Recommendation: NO-GO for the PPO pilot until corrections R1–R3 are approved and re-validated.
  Full report: `07_Documentation/milestone5_gate3_report.md`.

## EXP-2026-11-26-ACTSEL — activity-aware dummy scheduler selection (validation only), run `20261126_m4_actsel`

* Command: `run_activity_selection.py --run-id 20261126_m4_actsel` (exit 0; log
  `05_Experiments/logs/20261126_m4_actsel.log`). Rule D37; transformation seed 1101, model seed 42.
  Only the train and val roles were transformed (`test_data_used: false` in `selection.json`).
* Reference constant-rate `dummy_medium`: pooled validation-window byte overhead 51.9 %,
  mean validation macro-F1 95.4 % (RF and CNN × event / background × both protocols).
  Budget = 0.5 × 51.9 % = 26.0 %.
* **Result: no candidate qualifies; `selected = null`; threshold not relaxed.** The 8 candidates
  had 31.0–97.4 % overhead (cheapest: λ_max 0.5/s, λ_min 0, W 10 s, k 5 at 31.0 %).
* Every candidate also had a **higher** mean validation macro-F1 (96.5–97.5 %) than the constant-rate
  reference (95.4 %), i.e. on validation data the activity-aware schedules made identification
  easier, not harder, while not halving the overhead.
* Consequence: `dummy_activity` and `combined_activity` (D38) were not evaluated on test data.
* Caveat: remote-holdout validation macro-F1 is saturated (1.0 for most candidates), so the
  selection metric is driven mainly by the within-session protocol.

## EXP-2026-11-26-ADAPT — adaptive vs frozen attackers, multi-seed, run `20261126_m4_adaptive`

**ADAPTIVE ATTACKER EVALUATION (D34–D40).** RF and CNN retrained on obfuscated training traffic
with the Milestone 1/2 pipelines and fixed hyperparameters; train / val / test transformed with
independent role-specific streams; CNN normalisation fitted on transformed training rows.
Frozen = Milestone 2 models (non-adaptive reference). Accuracy and macro-F1 are fingerprinting
performance, not privacy guarantees; simulation only.

* Commands (exit 0 for both; logs `05_Experiments/logs/20261126_m4_adaptive_{within,remote}.log`):
  `run_adaptive_eval.py --run-id 20261126_m4_adaptive --modes within_session --conditions <9>` and
  `... --modes remote_holdout --resume --conditions <9>`, where <9> = original, pad_uniform_medium,
  pad_block_medium, jitter_medium, dummy_low, dummy_medium, dummy_high, combined_medium_uniform,
  combined_medium_block. Report: `make_adaptive_report.py --run-id 20261126_m4_adaptive --selection
  .../20261126_m4_actsel/selection.json`.
* Design T: transformation seeds 1101–1105 × model seed 42 (8 non-identity conditions). Design M:
  transformation seed 1101 × model seeds 42–46 (original, dummy_medium, both combined). 57 cells per
  protocol (114 total), 82 transformation records, each cell = RF + CNN for event and background.
* Integrity: the `original` condition reproduced the Milestone 2 CNN test accuracy and macro-F1
  exactly for all five seeds and the RF (seed 42) exactly, in both protocols and both window kinds
  (runner aborts otherwise). 0 latency-bound violations; no window exceeded 256 packets; at most 5
  real packets left a test window per condition (remote-holdout event, jitter / combined).
* Outputs (git-ignored): `05_Experiments/results/adaptive_obfuscation/20261126_m4_adaptive/`
  (`summary.md`, `summary.json`, `per_class.md`, `plots/`, `cells/`, `transforms/`), CNN checkpoints
  in `05_Experiments/checkpoints/adaptive_obfuscation/20261126_m4_adaptive/`.

Test macro-F1 (%), paired Design M comparison (transformation seed 1101; CNN mean ± sd over model
seeds 42–46; frozen CNN = the five Milestone 2 models on the same transformed test traffic):

| Protocol / windows | Condition | Adaptive RF | Frozen CNN | Adaptive CNN | Window byte ovh (Design T) |
|---|---|---:|---:|---:|---:|
| within / event | original | 96.7 | 94.4 ± 1.5 | 94.4 ± 1.5 | 0 % |
| | dummy_medium | 92.0 ± 0.6 | 46.6 ± 10.1 | 92.3 ± 1.4 | 39.1 % |
| | combined_medium_uniform | 92.7 ± 0.5 | 40.4 ± 6.8 | 92.4 ± 0.7 | 48.7 % |
| within / background | original | 90.9 ± 0.2 | 88.7 ± 0.6 | 88.7 ± 0.6 | 0 % |
| | dummy_medium | 88.2 ± 0.3 | 26.1 ± 1.7 | 84.8 ± 2.3 | 106.1 % |
| | combined_medium_uniform | 87.6 ± 0.3 | 24.0 ± 2.9 | 82.5 ± 3.8 | 115.7 % |
| remote / event | original | 100.0 | 93.5 ± 7.0 | 93.5 ± 7.0 | 0 % |
| | dummy_medium | 100.0 | 79.8 ± 12.8 | 84.8 ± 10.4 | 39.2 % |
| | combined_medium_uniform | 98.0 ± 2.5 | 76.8 ± 14.3 | 81.9 ± 10.8 | 53.7 % |
| remote / background | original | 88.1 | 94.0 ± 5.3 | 94.0 ± 5.3 | 0 % |
| | dummy_medium | 73.3 ± 0.1 | 41.4 ± 4.9 | 71.3 ± 4.7 | 233.1 % |
| | combined_medium_uniform | 73.2 ± 0.1 | 38.5 ± 4.1 | 70.8 ± 4.2 | 254.5 % |

Observations (descriptive; no significance tests):
* **Adaptive attackers recover most of the frozen-attacker loss.** Within-session, retraining
  raises CNN macro-F1 under dummy_medium / combined obfuscation from 22–47 % (frozen, Design M) to
  82–92 %; across all dummy and combined conditions (Design T) the adaptive RF loses only 2.5–5.3
  points (event) and 2.5–3.8 points (background) of macro-F1 relative to original traffic. The large Milestone 3 drops were therefore mostly a train/test
  distribution mismatch, not robust protection.
* **Padding and jitter (medium) have no material effect on adaptive attackers** (all within
  3 points of original, except the seed-42 remote-event CNN, which is unstable, below).
* **Higher constant dummy rates buy almost nothing against adaptive attackers.** Within-session
  event adaptive RF macro-F1: 94.2 / 92.6 / 91.4 % at 0.1 / 0.5 / 1.0 dummies/s, while window byte
  overhead goes 7.9 → 39.1 → 77.8 %; remote background is flat at ≈ 73 % from dummy_low onwards.
* **Remote-holdout event: the adaptive RF keeps 97.6–100 % accuracy (macro-F1 ≥ 97.0 %) under every
  condition.**
* **The only sizeable adaptive reduction (remote-holdout background, 88.1 → 73 % RF, 94 → 71 % CNN)
  comes from a single class:** tplink-plug recall falls to 0–5 % while the other four devices
  stay at 88–100 % recall. It costs ≈ 47 % window bytes already at dummy_low and is not a general effect.
* **Adaptive CNN is not always the stronger attacker.** In remote-holdout event windows the
  adaptive RF reaches ≈ 100 % while the adaptive CNN varies strongly with the model seed
  (sd 9–11 points); validation macro-F1 there is saturated at 1.0, so epoch selection is
  uninformative. Privacy conclusions must use the strongest attacker per setting, and both
  attackers are only lower bounds on an adversary.
* **Sources of variation:** for the CNN, model-seed sd (0.7–10.8 points) is usually larger than
  transformation-seed sd (0.5–6.9 points); for the RF, transformation-seed sd is ≤ 2.4 points.
  Block padding is deterministic, so its results do not vary across transformation seeds.
* Wall-clock: two model fits recorded ≈ 16,800 s and finished within 3 minutes of each other
  (machine apparently suspended); medians are reported in `summary.md`. Results are unaffected.

## EXP-2026-11-26-OBF — padding / jitter / dummy injection vs FROZEN attackers, run `20261126_m3_obf`

**NON-ADAPTIVE ATTACKER EVALUATION.** Frozen RF (`20261118_m1_rf`) and five-seed CNN
(`20261119_m2_cnn`, each seed with its saved training normalisation); original protocols and
original test rows; nothing retrained or refitted. Accuracy drops here are NOT evidence of robust
privacy: an attacker retrained on obfuscated traffic (RQ4) has not been evaluated.

* Command: `run_obfuscation_eval.py --run-id 20261126_m3_obf` (exit 0). Config
  `05_Experiments/configs/obfuscation_eval.yaml` (D26–D33): 15 conditions × 2 protocols,
  transform_seed 20261126, link rate 10 Mbit/s, latency bound 50 ms, all mechanisms outbound only.
* Integrity guards (all passed; the runner aborts otherwise): identity transform reproduced the
  stored `summary_X` / `sequence_X` / `sequence_mask` / `sequence_truncated` exactly in both
  datasets; the `original` condition reproduced every stored RF and CNN (5 seeds) test accuracy
  and macro-F1 exactly; checkpoint and `windows.npz` SHA-256 matched the baseline records; no real
  packet lost or duplicated in any trace.
* Determinism: `--run-id 20261126_m3_obf_repro --modes within_session --conditions original
  combined_medium_uniform` gave identical transformed-window SHA-256, metrics and trace overheads.
* Outputs (git-ignored): `05_Experiments/results/obfuscation_eval/20261126_m3_obf/`
  (`summary.md` = full tables incl. window- and trace-level overhead; per-condition JSON with
  per-class metrics and confusion matrices), transformed windows in
  `02_Datasets/transformed/obfuscation_eval/20261126_m3_obf/`, log in `05_Experiments/logs/`.

Selected test accuracy (%; CNN mean ± sd over 5 seeds; byte overhead = added / original real bytes
in the evaluated windows):

| Protocol / windows | Condition | RF | CNN | Window byte ovh | Trace byte ovh |
|---|---|---:|---:|---:|---:|
| within-session / event | original | 97.5 | 95.6 ± 1.2 | 0 % | 0 % |
| | pad_uniform_high (P = 256) | 72.3 | 95.8 ± 1.5 | 19.2 % | 20.2 % |
| | jitter_high (J = 20 ms) | 97.5 | 92.8 ± 1.0 | 0 % | 0 % |
| | dummy_medium (0.5/s) | 63.3 | 54.2 ± 8.2 | 38.0 % | 97.0 % |
| | combined_medium_uniform | 60.1 | 49.9 ± 6.1 | 47.6 % | 107.1 % |
| within-session / background | original | 91.6 | 89.5 ± 0.5 | 0 % | 0 % |
| | jitter_high | 90.7 | 73.9 ± 2.3 | 0 % | 0 % |
| | dummy_medium | 50.5 | 36.3 ± 5.8 | 102.7 % | 97.0 % |
| remote-holdout / event | original | 100.0 | 94.7 ± 5.8 | 0 % | 0 % |
| | dummy_medium | 96.8 | 85.6 ± 7.7 | 38.5 % | 66.1 % |
| | combined_medium_uniform | 93.2 | 83.7 ± 8.8 | 53.0 % | 78.2 % |
| remote-holdout / background | original | 89.0 | 94.3 ± 4.9 | 0 % | 0 % |
| | pad_block_high (B = 256) | 48.7 | 98.9 ± 0.3 | 62.3 % | 31.9 % |
| | combined_medium_uniform | 24.8 | 46.1 ± 3.7 | 245.5 % | 78.2 % |

Observations (descriptive; not causal claims):
* Padding lowers frozen-RF accuracy but leaves the frozen CNN essentially unchanged; in
  remote-holdout background windows CNN accuracy *rises* (94.3 → 98.9 %). Padding moves the
  remote test inputs in a direction the frozen CNN happens to classify better; this shows that
  frozen-model accuracy is not a privacy measure.
* Jitter (≤ 20 ms, mean added latency ≤ 6.6 ms in windows) leaves the RF unchanged (its timing
  features are window-level IAT statistics) and lowers the within-session CNN, most in background
  windows; remote-holdout CNN is unchanged.
* Dummy injection gives the largest drops for both attackers but at the largest cost (trace-level
  +13 % to +194 % bytes; windows with little real traffic reach +458 %). Effects are not always
  monotone in the rate (remote background RF: 42.1 % at 0.5/s, 47.1 % at 1.0/s).
* Combined conditions are dominated by the dummy component; uniform vs block padding differ by
  ≤ 1.4 points.
* within-session background RF: pad_block_medium and pad_block_high give identical predictions
  although the feature vectors differ (checked): four classes have 0 % recall in both.
* Side effects: 0 latency-bound violations; max added latency = J (jitter) or ≤ 1.2 ms (queueing
  behind dummies); at most 5 real packets left and 3 entered a test window per condition and
  protocol/kind; no window exceeded 256 packets; no packet lost at trace level.
* One transformation seed per condition: variance due to transformation randomness not measured.


Milestone 2 report (both CNN runs, per-class results, validation saturation, limitations):
`07_Documentation/cnn_baseline_report.md` (written 2026-11-19 from the stored results; 82 report
items cross-checked against the JSON files).

## EXP-2026-11-19-CNN-RH — 1D-CNN device identification, remote-phone holdout, run `20261119_m2_cnn`

* Command: `run_cnn_baseline.py --mode remote_holdout --run-id 20261119_m2_cnn` (exit 0, 3 min 57 s;
  same config, seeds 42–46). Protocol D23: stage 1 early stopping on local-only validation
  selects the epoch count; stage 2 re-initialised, trained on all eligible local rows; remote
  test evaluated once. 5 classes, same order as the RF.
* Outputs (git-ignored): `remote_holdout__*` files in the same run directories (10 JSON + summary,
  10 `.pt`). Within-session outputs unchanged.

| Window kind | Test n | Accuracy mean ± sd (range) | Macro-F1 mean ± sd | Weighted-F1 mean ± sd | RF (seed 42) acc / macro / weighted |
|---|---:|---|---|---|---|
| event | 600 | 0.947 ± 0.058 (0.855–0.997) | 0.935 ± 0.070 | 0.946 ± 0.058 | 1.000 / 1.000 / 1.000 |
| no-scripted-event | 499 | 0.943 ± 0.049 (0.890–0.990) | 0.940 ± 0.053 | 0.940 ± 0.052 | 0.890 / 0.881 / 0.881 |

Behaviour: local validation macro-F1 reached 1.000 for every seed within 5–10 epochs, so the
selected epoch counts are short (event 5–6, no-scripted-event 7–10) and the validation
criterion cannot discriminate between seeds. Remote test results vary strongly by seed.
Recurring errors: event tplink-plug → amazon-plug and dlink-plug → amazon-plug (2 seeds each);
no-scripted-event tplink-plug → ring-alarm (seeds 44, 45; the same confusion as the RF) and
rachio-sprinkler → amazon-plug (4 in every seed). No NaN/inf. Re-inference from the saved
weights reproduces every recorded test metric. RF comparison descriptive only (RF single seed).

## EXP-2026-11-19-CNN-WS — 1D-CNN device identification, within-session only, run `20261119_m2_cnn`

* Command: `run_cnn_baseline.py --mode within_session --run-id 20261119_m2_cnn` (exit 0, 7 min 49 s,
  CPU, 1 torch thread, deterministic algorithms, torch 2.5.1+cpu). Remote holdout NOT run.
* Config `05_Experiments/configs/cnn_baseline.yaml` unchanged; seeds 42–46; same rows, class order
  and empty-window exclusion as the RF (11 classes). Early stopping on val macro-F1; test evaluated
  once after the best epoch was restored.
* Outputs (git-ignored): `05_Experiments/results/cnn_baseline/20261119_m2_cnn/` (10 per-seed JSON +
  summary) and `05_Experiments/checkpoints/cnn_baseline/20261119_m2_cnn/` (10 `.pt`).

| Window kind | Split | Accuracy mean ± sd | Macro-F1 mean ± sd | Weighted-F1 mean ± sd | RF (seed 42, single run) acc / macro / weighted |
|---|---|---|---|---|---|
| event | val (n=266) | 0.9917 ± 0.0041 | 0.9895 ± 0.0053 | 0.9917 ± 0.0041 | 0.9962 / 0.9952 / 0.9962 |
| event | test (n=278) | 0.9561 ± 0.0120 | 0.9436 ± 0.0154 | 0.9554 ± 0.0122 | 0.9748 / 0.9672 / 0.9740 |
| no-scripted-event | val (n=214) | 0.9542 ± 0.0077 | 0.9511 ± 0.0108 | 0.9525 ± 0.0087 | 0.9252 / 0.9226 / 0.9244 |
| no-scripted-event | test (n=214) | 0.8953 ± 0.0053 | 0.8869 ± 0.0064 | 0.8899 ± 0.0059 | 0.9159 / 0.9109 / 0.9128 |

sd = sample standard deviation over 5 seeds. All 10 runs stopped early (best epochs: event
34–66, no-scripted-event 27–49); no NaN/inf. Main errors: wemo-insight-plug ↔ wemo-plug
(event and no-scripted-event) and wemo-plug → tplink-bulb (no-scripted-event, 7 per seed, as in
the RF). Independent check: re-inference with the saved weights reproduces every recorded test
metric. The RF comparison is descriptive only: the RF has one seed and no variance estimate,
so no significance claim is made.

## EXP-2026-11-18-RF — Random Forest device identification (D21), run `20261118_m1_rf`

Final report with per-class results, error analysis and limitations:
`07_Documentation/rf_baseline_report.md` (finalised 2026-11-18; figures re-checked against the
stored result files).

* Commands: `run_rf_baseline.py --mode within_session --run-id 20261118_m1_rf` and
  `--mode remote_holdout --run-id 20261118_m1_rf`
* Config: `05_Experiments/configs/rf_baseline.yaml`. Seed 42; 500 trees, `max_features=sqrt`,
  `class_weight=balanced`, other scikit-learn 1.7.2 defaults. **Hyperparameters fixed in
  advance; no tuning on any split.**
* Inputs: the 39 summary features only (guarded in code; MAC/IP/capture/timestamp/scenario never
  used). No scaling (tree model). Windows with 0 device packets excluded and counted.
* Data: frozen Milestone 1 build (30 s windows), verified mappings only (11 device identities).
* Outputs: `05_Experiments/results/rf_baseline/20261118_m1_rf/*.json` (metrics, per-class
  support, confusion matrices, split metadata, config, feature names, seed, git state) and
  models `05_Experiments/checkpoints/rf_baseline/20261118_m1_rf/*.joblib` (both git-ignored).

### A. Within-session (temporal-blocked split of the same capture session) — 11 classes

**Not evidence of generalisation to unseen sessions.**

| window kind | split | n | accuracy | macro-F1 | weighted-F1 |
|---|---|---:|---:|---:|---:|
| event | val | 266 | 0.9962 | 0.9952 | 0.9962 |
| event | test | 278 | 0.9748 | 0.9672 | 0.9740 |
| no-scripted-event | val | 214 | 0.9252 | 0.9226 | 0.9244 |
| no-scripted-event | test | 214 | 0.9159 | 0.9109 | 0.9128 |

Event-window test errors: wemo-plug recall 0.70 (4 → amazon-plug, 2 → tplink-bulb),
wemo-insight-plug recall 0.95 (1 → amazon-plug); all other classes recall 1.00. Excluded empty
test windows: blossom-sprinkler 2 (incl. the 31.6 s late response). No-scripted-event test:
weakest wemo-plug F1 0.53 and wemo-insight-plug F1 0.74; blossom-sprinkler has only 4 non-empty
test windows (34 empty excluded) and rachio-sprinkler 20 (18 empty excluded).

### B. Held-out remote-phone — 5 classes (identities present in both scenarios)

Train: all local-phone windows of amazon-plug, dlink-plug, rachio-sprinkler, ring-alarm,
tplink-plug (Nov 2018 – Apr 2019). Test: their remote-phone captures (Dec 2019). The shift
**combines a new recording session, a ~7–13 month time gap and a different triggering method
(remote phone via cloud)**; their effects cannot be separated. The 6 other verified devices
have no remote-phone capture and were dropped (listed in the result JSON), not forced in.
Note: 6 remote captures, but only **5 device identities** (rachio has mode + quickrun).

| window kind | n | accuracy | macro-F1 | weighted-F1 |
|---|---:|---:|---:|---:|
| event | 600 | 1.0000 | 1.0000 | 1.0000 |
| no-scripted-event | 499 | 0.8898 | 0.8805 | 0.8815 |

No-scripted-event errors: tplink-plug recall 0.455 (54 of 99 → ring-alarm); rachio 1 → ring-alarm;
95 empty rachio test windows excluded.

**Comparability:** A (11 classes, same session) and B (5 classes, new session) differ in class
set and difficulty, so their numbers must not be compared as an improvement or a
degradation. The perfect B event score is on 5 dissimilar device types. A leakage test
(scrambled MAC/capture/timestamp arrays give identical predictions) and the feature guard
argue against identifier leakage. Top features are byte and size statistics.

## RUN-2026-11-18-02 — frozen-configuration rebuild

* Configs: `traffic_config.yaml` (30 s, 256, 14 accepted mappings) and the generated
  `traffic_config_remote_holdout.yaml`.
* Within-session build: 3,383 windows (train 2,006 / val 646 / test 663 / excluded 68).
  Remote-holdout build: 3,980 windows (train 2,786 / test 1,194).
* Checks (`check_processed_dataset.py`): all PASS except **responses: 1 of 1,700 events**
  (blossom-sprinkler-mode #87, first response at 31.6 s). Raw files: size+mtime of 1,089 files
  unchanged; SHA-256 of 34 (resp. 28) raw files identical to the previous build.

## RUN-2026-11-18-01 — traffic preprocessing (Milestone 1)

* Command: `.venv/Scripts/python.exe 04_Implementation/run_traffic_pipeline.py --config 05_Experiments/configs/traffic_config.yaml`
* Code: git `df862c8` + uncommitted Milestone 1 files (manifest records `dirty: true`)
* Environment: Python 3.10.11, NumPy 2.2.6, PyYAML 6.0.3, Windows 11
* Output: `02_Datasets/processed/pingpong_m1/` (1.4 MB; git-ignored), `manifest.json` inside
* Wall time: 8.5 s
* Raw data integrity: size + mtime of all 1,089 files under `02_Datasets/raw/` identical
  before and after; SHA-256 of the 34 raw files read is stored in the manifest.

Results (counts only, no model involved):

| split | event windows | background windows | total |
|---|---:|---:|---:|
| train | 1,003 | 1,003 | 2,006 |
| val | 323 | 323 | 646 |
| test | 340 | 323 | 663 |
| excluded (guard) | 34 | 34 | 68 |

All 17 device|event classes and all 13 devices are present in every split.
Warnings: 17/17 captures use unverified device MACs.

## VAL-2026-11-18 — Milestone 1 validation (descriptive analyses, no models)

| Run | Command | Data scope | Output | Wall time |
|---|---|---|---|---|
| MAC verification | `python 04_Implementation/validation/verify_device_macs.py <execute_signature_generation.sh>` | 55 of 57 official script rows matched to dataset pcaps (corrected from "56") | `07_Documentation/validation/mac_verification.json` (moved 2026-11-18 to git-ignored `validation/private/`; public redacted summary `validation/mac_verification_summary.json`) | 2 min 51 s (cold; cached afterwards) |
| Window/sequence sensitivity | `python 04_Implementation/validation/window_sensitivity.py` | train + val windows only | `validation/window_sensitivity.json` | 21 s |
| Packet sizes | `python 04_Implementation/validation/packet_size_report.py` | device frames before each capture's test period | `validation/packet_sizes.json` | 3.7 s |
| Pipeline re-run | `run_traffic_pipeline.py --overwrite` | 17 captures | `02_Datasets/processed/pingpong_m1/` | — |

Pipeline re-run result: all previously written arrays byte-identical; one new array
(`mac_verification`: 1,990 windows verified_same_capture, 796 verified_other_capture,
597 unverified). Raw data: size + mtime of 1,089 files unchanged.

Official source used: `uci-plrg/pingpong` commit `f3430ec`, file SHA-256
`ff3f56cb7c8ba6738ae39eb3afc778c7b46963c5330da33bb55ad5b38ff32fe5`.

## TEST-2026-11-18-02 — unit tests after validation changes

* Command: `.venv/Scripts/python.exe -m pytest -v`
* Result: **47 passed** (41 previous + 6 new replay tests). Without raw data
  (`-m "not real_data"`): 46 passed, 1 deselected.

## TEST-2026-11-18-01 — unit tests

* Command: `.venv/Scripts/python.exe -m pytest -v`
* Result: **41 passed** (first run: 40 passed, 1 failed due to an arithmetic error in a
  test expectation, not in the code; test corrected and re-run).
