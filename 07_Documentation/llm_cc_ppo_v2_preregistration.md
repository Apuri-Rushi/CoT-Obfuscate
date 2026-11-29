# LLM-CC-PPO v2 pre-registration

Branch: `feature/llm-cc-ppo-v2`. Config: `05_Experiments/configs/llm_cc_ppo_v2.yaml`. Audit: `07_Documentation/llm_cc_ppo_v2_stage0_audit.md`.

**Part A** was frozen on 2026-11-29, before any Stage 1–2 metric was computed. **Part B** is a draft. It will be frozen, and any change recorded as an amendment, **before any PPO training**, after the Stage 1–2 review.

Historical CC-PPO results and the CC-PPO pre-registration are unchanged. **No test data are used.** Any final test evaluation needs separate approval after the whole design is frozen.

## Part A: Stages 1–2 (context reliability, representation, E7)

### A1. Frozen design

**Prompt development before the freeze.** The prompt was developed only on **development seeds 100–102 of the 7 training profiles** (pilot runs `20261129_v2_pilot`, `_pilot2` and `_pilot3`). These seeds are never used for any metric. The pilot led to four design changes:

1. **Slot prefill.** In the first pilot, TinyLlama could not reliably produce the slot line: it wrote "PREREFERENCE", invented keys such as "BACKOFF=" and was cut off at the token limit. The assistant turn is therefore **pre-filled** with `BUDGET=<level>; PREFERENCE=<pref>; GUIDANCE=`, copied from the trusted configuration, and **TinyLlama writes only the guidance sentence**. The slots in E3/E4 texts are therefore template-derived; only the guidance is LLM-generated.
2. **First line only.** Generation stops at `</s>`, and the first non-empty line is kept.
3. **Truncation flag.** A kept line counts as truncated only if the token limit was hit before a second line started.
4. **Minimum guidance length.** The guidance must have at least 3 words (a bare "Mechanisms:" header is malformed).

**Frozen modules** (SHA-256 recorded at 2026-11-29 12:42, before the E7 benchmark was written and before any generation):

| File | SHA-256 |
|---|---|
| `04_Implementation/context/grounded.py` | `a1ec3984f0d030684e2ebe1467d50e24904c35653f3df4f25fbc2742524708db` |
| `04_Implementation/context/corruptions.py` | `1f94551a9246c8c8be14bcdf7c75d39cd43c92757b3c49e65ad40ef7f8eafed4` |

**Decoding:**
- E3/E4: temperature 0.7, top-k 40, max_tokens 64, seeds 0–14, plus greedy decoding.
- E1 prompt: unchanged (temperature 0.7, top-k 40, max_tokens 128). Seed 5 must reproduce the archive; seeds 6–14 are new.
- E7: greedy, max_tokens 32.
- TinyLlama settings are pinned: n_threads 4, n_ctx 512, n_batch 512, `reset()` before every call.

**Fallback.** Any rejected output is replaced by `canonical_text(profile)`. This is the same text as the E4-T context.

### A2. Metric definitions (denominators are reported with every metric)

**Reliability (E3 raw grounded outputs).** The validator is run on the 135 sampled outputs (9 profiles × seeds 0–14) and on the 9 greedy outputs, reported separately.
- *Category rate:* the share of the 135 sampled outputs flagged with each category (MALFORMED, TRUNCATED, MISSING, CONTRADICTION, UNSUPPORTED_NUMBER, LATENCY_MISSTATEMENT, UNSUPPORTED_DETAIL). One output can carry several categories.
- *Fallback rate:* rejected outputs / 135. **Accepted rate** = 1 − fallback rate.

**Validator detection.**
- *Corruption suite (implementation check):* 10 corruption types × 9 profiles, labelled by construction.
  - Per-type recall = rejected / 9.
  - False rejection on 27 valid variants (3 per profile).
  - Corruptions and validator have the same author, so this checks the implementation only.
- *Real outputs:* the author labels the greedy and seeds 0–5 grounded outputs of all 9 profiles (63 texts) **before the validator results are viewed**. Each label is a list of error categories; an empty list means error-free.
  - Recall = rejected erroneous / erroneous.
  - False-rejection rate = rejected error-free / error-free.
  - Precision is also reported.
- *Archived CC-PPO v2 outputs (54):* audited in content mode against author labels. Descriptive only.

**Representation.** Each arm gives vector E[k][s] for profile k and seed s. Arms:
- E1: archived prompt, PCA-8 (the archived fit);
- E2: the same texts, MiniLM-384;
- E3: grounded raw text, 384-d;
- E4: grounded text after validation and fallback, 384-d;
- E4-T: canonical template, 384-d;
- E6: structured 7-d.

Metrics:
- *Within-profile cosine:* mean over pairs of training seeds 0–4.
- *Between-profile cosine:* off-diagonal cosine of the profile centroids over seeds 0–4.
- *Held-out-seed identification (gate metric):* each item (profile k, seed s ∈ 5–14, so 90 items) is assigned to the nearest centroid (cosine) of seeds 0–4 of all 9 profiles; the metric is the share assigned correctly.
- *Leave-one-out identification* on training seeds.
- *Linear probe:* logistic regression (C = 1) trained on seeds 0–4 of the 7 training profiles; level and preference accuracy on seeds 5–14 of the training profiles and of the 2 held-out profiles, reported separately.
- *Consistency:* regenerating seed 0 and greedy output gives identical text; re-encoding gives an identical vector.
- *Cost:* generation, encoding and validation latency; peak RSS; model storage.
- **E4-T and E6 have one fixed vector per profile.** Their identification is trivially perfect; they are references.

**E7 (author-written benchmark, 60 statements; not a user study).**
- *Arms:* LLM raw (in-vocabulary extraction accepted); LLM + validator (`validate_extraction`); deterministic rule baseline (`rule_baseline`).
- *On the 36 clear statements:* accept rate, correct rate, and accuracy among accepted.
- *On the 24 should-reject statements:* correct-rejection rate.
- *Wrong-accept rate* = (clear statements accepted with a wrong configuration + should-reject statements accepted) / 60.
- Per-kind correctness is also reported.

### A3. Gates (thresholds from the approved Stage 0 audit; one stricter rule added before any result)

**S1, validator.** All of the following must hold:
- corruption-suite recall ≥ 0.9 for **every** type;
- false-rejection rate ≤ 0.1 on the valid variants;
- false-rejection rate ≤ 0.1 on the author-labelled error-free real grounded outputs.

**S2, representation.** All of the following must hold:
- E4 held-out-seed identification ≥ 0.9;
- E4 held-out-seed identification > E1 held-out-seed identification;
- **E4 accepted rate ≥ 0.5.** This rule was added at the freeze, before any result. Below 0.5, E4 is dominated by the template fallback and does not test an LLM representation.

**E7 safety.** LLM + validator wrong-accept rate ≤ 0.05.

**If S2 fails, no PPO training of E4 takes place, and the negative result is reported.** Thresholds will not be changed after the results are seen.

## Part B: Stages 3–4, PPO (DRAFT; to be frozen before training)

**Unchanged from CC-PPO:**
- MaskablePPO (sb3-contrib 2.8.0) with the pilot hyperparameters, 491,520 steps;
- the CC reward with λ_bal = 0.20327 (frozen), the 9 profiles with 2 held out, the hard safety layer;
- 48 validation segments (seed 20261128), the stochastic masked evaluation (seed 3401);
- training on training blocks only; validation only for selection; no test data.

**Context protocol:** paraphrase seeds 0–4 for training, seed 5 for evaluation, exactly as in E1.

**Arms.**
- *Historical, reused, not re-run:* E1 = CC P5, E1s = CC P5s, E6 = CC P4.
- *New:*
  - E2 (384-d archived paraphrases);
  - E4 (validated grounded, 384-d);
  - E4s (shuffled E4);
  - E4-T (template-only, 384-d);
  - E3 only if the E3 and E4 representations differ materially;
  - E5 (context encoder) only if E4 passes Stage 3.
- *E7* uses the existing P4 checkpoints, with no retraining.

**Primary comparison:** E4 − E1, on the training profiles, paired on (segment, profile), with the seed as the independent unit.

**Secondary comparisons (Holm):**
- E4 − E6, expected ≤ 0 by the data-processing argument in the audit;
- E4 − E4s; E4 − E4-T; E2 − E1;
- E4 − marginal(E4);
- E5 − E4, if run.

**Robustness:** proxy refit as in CC Stage 3 for E4 and E6; adaptive RF on validation blocks; CNN only if the adapter is feasible.

**Stage 3 gate (seed 42):**
- E4 − E1 segment-level CI lower bound > 0;
- 0 overspend and 0 latency violations;
- maximum action share < 0.99;
- E4 fallback rate reported.

**Stage 4:** seeds 42–44; seeds 45–46 only if time permits.

**Stop criteria:** NaN, any overspend, any latency violation, a failed gate, or peak memory above 70 % of RAM.
