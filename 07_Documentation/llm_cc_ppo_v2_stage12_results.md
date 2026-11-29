# LLM-CC-PPO v2: Stage 1–2 results (context reliability, representation, E7)

**Date:** 2026-11-29.
**Branch:** `feature/llm-cc-ppo-v2` (nothing committed).
**Run:** `05_Experiments/results/llm_cc_ppo_v2/20261129_v2_ctx`.
**Pre-registration:** `07_Documentation/llm_cc_ppo_v2_preregistration.md` (Part A frozen before generation).

**Scope.** No traffic data were loaded (training, validation or test). **No PPO training was run.** All numbers come from real TinyLlama 1.1B Q4_K_M and MiniLM-L6-v2 inference on CPU.

## 1. Gate outcome

| Gate | Criterion | Result | Status |
|---|---|---|---|
| **S1 validator** | corruption recall ≥ 0.9 for every type | 1.00 for all 10 types (9 each) | pass |
| | false rejection ≤ 0.1 on valid variants | 0 / 27 | pass |
| | false rejection ≤ 0.1 on author-labelled error-free real outputs | 0 / 28 | pass |
| | **S1 overall** | | **PASSED** |
| **S2 representation** | E4 held-out-seed identification ≥ 0.9 | **0.389** (35 / 90) | **fail** |
| | E4 > E1 | 0.389 > 0.267 | pass |
| | E4 accepted rate ≥ 0.5 | 0.630 (85 / 135) | pass |
| | **S2 overall** | | **FAILED** |
| **E7 safety** | LLM + validator wrong-accept ≤ 0.05 | **0.067** (4 / 60) | **FAILED** |

**Consequence (pre-registered).** S2 failed, so **E4 is not trained with PPO**. The negative result is reported, and the thresholds are not changed. E7 also failed its safety gate, and TinyLlama extraction is close to unusable (§5), so evaluating E7 through the existing P4 checkpoints would test the validator's rejections rather than any LLM benefit.

## 2. Context reliability

### 2.1 Grounded generation (E3 raw)

**Prompt design and its limits.** The prompt was developed on development seeds of the training profiles only. TinyLlama could not reliably produce the slot line (it wrote "PREREFERENCE", invented keys and was truncated), so the assistant turn is **pre-filled** with `BUDGET=<level>; PREFERENCE=<pref>; GUIDANCE=` from the trusted configuration. **TinyLlama writes only the guidance sentence.** The level and preference words in E3/E4 texts therefore come from the template, not from the LLM.

**Validator results on 135 sampled outputs** (9 profiles × seeds 0–14):

| Measure | Count / 135 | Rate |
|---|---:|---:|
| Accepted | 85 | 0.630 |
| Fallback | 50 | 0.370 |
| MALFORMED | 26 | 0.193 |
| TRUNCATED | 19 | 0.141 |
| UNSUPPORTED_NUMBER | 6 | 0.044 |
| UNSUPPORTED_DETAIL | 5 | 0.037 |
| MISSING, CONTRADICTION, LATENCY_MISSTATEMENT | 0 each | 0 |

- MISSING and CONTRADICTION are zero by construction, because the slots are pre-filled.
- The fallback rate is 0.333 on training seeds 0–4 and 0.333 on evaluation seed 5.
- **Greedy decoding:** 6 of 9 accepted. Rejected: tight/balanced and generous/balanced (bare "Mechanisms:"), and generous/privacy-first ("timing jitter;").

### 2.2 Validator against author labels

There is one annotator (the author), and the labels were written before the validator was run. Error-free means an empty error list.

| Set | Erroneous | Detected | Recall | Error-free | Falsely rejected | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Grounded v2 outputs (greedy + seeds 0–5, n = 63) | 35 | 21 | **0.60** | 28 | 0 | 1.00 |
| Archived CC-PPO v2 outputs (content mode, n = 54) | 25 | 15 | **0.60** | 29 | 2 | 0.88 |

**Recall by category, grounded outputs:**

| Category | Recall |
|---|---|
| TRUNCATED | 8 / 8 |
| UNSUPPORTED_NUMBER | 1 / 1 |
| UNSUPPORTED_DETAIL | 7 / 10 |
| LATENCY_MISSTATEMENT | 2 / 3 |
| MALFORMED | **12 / 23** |

**Missed errors (14):**
- garbled mechanism names: "timing jippe", "jeitter", "Dummymaybe", "DuMont";
- garbled guidance: "accpetable-traffic-hide";
- latency called "overhead";
- invented semantics outside the lexicon: "to avoid detection", "delaying jammer responses".

**Interpretation.**
- The 1.00 recall on the corruption suite only shows that the rules are **implemented** correctly.
- On real TinyLlama errors the validator detects **60 %**, with almost no false rejections.
- It **controls** some unsupported context. It does **not** eliminate it: 14 of 35 erroneous grounded outputs passed into E4.

**Archived CC-PPO v2 outputs.** The author labels 46 % of them as erroneous. Most common errors: MISSING in 12 (no level word), UNSUPPORTED_DETAIL in 7, LATENCY_MISSTATEMENT in 3, CONTRADICTION in 2.

### 2.3 Reproducibility

- Greedy and seed-0 regeneration are identical for all 9 profiles.
- The old (E1) prompt reproduces all 9 archived seed-5 outputs exactly.
- Re-encoding the archived texts reproduces the archived PCA-8 table (maximum absolute difference 6.1 × 10⁻⁷).
- Re-encoding the same text gives an identical vector.

## 3. Representation comparison (Stage 2)

**Setup.** 90 held-out items per arm (9 profiles × seeds 5–14). Centroids come from seeds 0–4. Chance level is 0.111. The linear probe is trained on the 7 training profiles (seeds 0–4) and tested on seeds 5–14.

| Arm | Dim | Within-profile cos | Between-profile cos (mean / max) | **Held-out-seed ID** | LOO ID (seeds 0–4) | Probe: level (held-out profiles) | Probe: preference (held-out profiles) |
|---|---:|---:|---|---:|---:|---:|---:|
| E1 existing LLM, PCA-8 | 8 | 0.153 | −0.102 / 0.858 | 0.267 | 0.200 | 0.15 | 0.80 |
| E2 existing LLM, 384 | 384 | 0.826 | 0.928 / 0.978 | 0.322 | 0.267 | 0.00 | 0.25 |
| E3 grounded raw, 384 | 384 | 0.781 | 0.871 / 0.968 | **0.533** | 0.289 | 0.10 | 0.60 |
| E4 grounded + validator + fallback, 384 | 384 | 0.800 | 0.854 / 0.973 | **0.389** | 0.356 | 0.05 | 0.40 |
| E4-T template only (no LLM), 384 | 384 | 1 (fixed) | 0.918 / 0.981 | 1 (trivial) | 1 (trivial) | 0.50 | 1.00 |
| E6 structured | 7 | 1 (fixed) | 0.362 / 0.833 | 1 (trivial) | 1 (trivial) | 1.00 | 1.00 |

**Probe on training profiles, held-out seeds** (level / preference):
- E1: 0.57 / 0.80
- E2: 0.39 / 0.67
- E3: 0.51 / 0.93
- E4: 0.54 / 0.90
- E4-T: 0.71 / 1.00
- E6: 1.00 / 1.00

**Findings.**
1. **Grounding helps, but far from enough.** Even though the slots carry the exact level and preference words, E3 reaches only 0.53. MiniLM's mean-pooled embedding is dominated by the variable guidance sentence. Within-profile cosine (0.78) is below between-profile cosine (0.87), the same signal-to-noise problem found in the audit.
2. **Validation plus fallback lowered identification** (E3 0.53 → E4 0.39). Fallback replaces rejected texts with the template sentence, which sits in a different region of embedding space from that profile's accepted LLM texts. This adds within-profile variance. A more reliable context is therefore **not** a more separable one. This was not anticipated, and is reported as observed.
3. **Most of the profile information comes from the template, not from TinyLlama.** Even the deterministic template (E4-T) does not support linear decoding of the budget level for unseen profile combinations (0.50); the structured vector does (1.00).
4. **Dimension: 384-d did not beat PCA-8 for the existing outputs.** E2 (384-d) scores 0.322 against E1 (PCA-8) at 0.267 on identification, but lower on the probes.

## 4. Cost (measured)

| Item | Value |
|---|---|
| Grounded generation (TinyLlama, CPU, 4 threads) | mean 7.48 s, max 14.97 s, n = 144 |
| Old-prompt generation | mean 6.28 s, max 9.12 s, n = 90 |
| E7 extraction | mean 3.84 s, max 4.91 s, n = 60 |
| MiniLM encoding | mean 0.027 s, max 0.19 s, n = 541 |
| Validation | 0.33 ms per text |
| End-to-end offline context preparation | ≈ 7.5 s per context |
| Generate phase | 2,001 s; peak RSS 689 MB |
| Analyse phase | 30 s; peak RSS 401 MB |
| Model storage | TinyLlama GGUF 638 MB; MiniLM 87 MB |
| Online cost per PPO decision | none from the LLM. Context vectors are precomputed per episode, and the LLM is never called in the 1 s loop. |

## 5. E7: free-text operator input (author-written benchmark, 60 statements; not a user study)

| Arm | Clear correct (n = 36) | Clear accept rate | Accuracy among accepted | Correct rejection (n = 24) | Wrong accepts |
|---|---:|---:|---:|---:|---:|
| TinyLlama raw (in-vocabulary parse) | 0.028 (1) | 0.389 | 0.071 | 0.542 | **24 / 60 (0.400)** |
| TinyLlama + validator | 0.028 (1) | 0.028 | 1.00 | 0.833 | **4 / 60 (0.067)** |
| Deterministic rule baseline (lexicon) | **0.444 (16)** | 0.444 | 1.00 | 0.958 | 1 / 60 (0.017) |

**Failure analysis** (raw outputs in `e7_rows.json`):
- **Position bias.** TinyLlama answers "BUDGET=tight; PREFERENCE=privacy-first" (the first option of each list in the prompt) for most statements, whatever they say.
- **Broken format.** "PREREFERENCE", copying the template `<tight|moderate|…>`, and free-form chat ("Sure, …").
- **What the validator caught and missed.** It removed 20 of the 24 raw wrong accepts. The 4 that passed are ambiguous or incomplete statements for which TinyLlama produced its default and the statement contained no conflicting cue.
- **The rule baseline beats the LLM clearly.** On this benchmark, TinyLlama adds no extraction capability over keywords.

**Caveat.** The lexicon and the benchmark have the same author. The lexicon was frozen first (SHA-256 recorded), but the rule baseline may still be favoured.

## 6. Answer to the research question, so far

"Can hallucination-controlled LLM-derived operator context improve PPO-based traffic shaping?"

**Not with TinyLlama 1.1B in this design.**
- *Reliability:* deterministic validation catches about 60 % of real errors and rejects 37 % of outputs.
- *Representation:* the validated representation identifies the operator profile in only 39 % of held-out cases. The structured context is lossless.
- *Free-text extraction:* TinyLlama is outperformed by a keyword baseline and fails the safety gate.
- *Cost:* the added cost is about 7.5 s of offline generation per context and 725 MB of model storage.

No PPO benefit, privacy benefit or LLM superiority is claimed.

## 7. Files

**New:**
- `04_Implementation/context/grounded.py`: grounded prompt, slot prefill, validator, fallback, audit record, E7 extraction and validation, rule baseline.
- `04_Implementation/context/corruptions.py`: corruption suite and valid variants.
- `04_Implementation/run_v2_context.py`: pilot, generate and analyse phases.
- `05_Experiments/configs/llm_cc_ppo_v2.yaml`.
- `05_Experiments/configs/llm_cc_ppo_v2/e7_benchmark.yaml`.
- `05_Experiments/configs/llm_cc_ppo_v2/labels_archived_v2.yaml`.
- `05_Experiments/configs/llm_cc_ppo_v2/labels_grounded.yaml`.
- `tests/test_v2_context.py` (27 tests).
- `07_Documentation/llm_cc_ppo_v2_stage0_audit.md`, `llm_cc_ppo_v2_preregistration.md`, this file.

**Outputs** (git-ignored), in `05_Experiments/results/llm_cc_ppo_v2/`:
- pilot runs `20261129_v2_pilot`, `_pilot2`, `_pilot3`;
- `20261129_v2_ctx/`: `generations.json`, `audit_log.jsonl` (144 records), `metrics.json`, `representation_summary.csv`, `e7_rows.json`, `context_tables.npz`.

**Logs:** `05_Experiments/logs/20261129_v2_ctx_{generate,analyse}.log`.

**Unchanged:** all M1–M6 and CC-PPO code, configs, results, checkpoints and pre-registrations, and the reward and safety layer.

**Tests:** full suite 408 passed (381 existing plus 27 new).
