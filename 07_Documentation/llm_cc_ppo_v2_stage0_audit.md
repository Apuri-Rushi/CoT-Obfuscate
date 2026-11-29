# LLM-CC-PPO v2: Stage 0 audit and proposed plan

Date: 2026-11-29.

**Status:** audit only. No code was modified, nothing was trained, and nothing was committed or pushed. No branch has been created yet. Every number below comes from archived results or from read-only analyses run in a scratch directory; the analyses are described in §2.

## 1. Repository state

| Item | Finding |
|---|---|
| Current branch | `feature/cc-ppo` (created from `681176e`). Nothing has been committed on it. |
| Working tree | 43 entries: 6 modified tracked files and 37 untracked files or directories. They hold the M5, M6 and CC-PPO work (scripts, configs, tests, reports). |
| Results and checkpoints | Git-ignored, so not in the status list. They are present under `05_Experiments/results/{ppo_shaping,llm_context,cc_ppo}` and `05_Experiments/checkpoints/`. |
| Backup | `../CoT-Obfuscate_backups/m6_wip_<timestamp>/` was taken before the CC-PPO work. It does **not** contain the CC-PPO files. |
| Safe branch operation | `git switch -c feature/llm-cc-ppo-v2` carries the uncommitted work over unchanged and is non-destructive. Recommendation: first take a fresh backup zip of the uncommitted files (as before), then switch. See decision D6. |
| Machine | i5-13420H (12 logical CPUs), 15.7 GB RAM, CPU only. Model files: TinyLlama 638 MB, MiniLM 88 MB. |

## 2. Why P5 (LLM context) underperformed: evidence

The evidence comes from:
- the archived `cc_context_v2.json` (54 TinyLlama outputs: 9 profiles × 6 paraphrases);
- a read-only MiniLM check on the trusted profile texts.

The causes are ranked by how strong the evidence is.

### R1. MiniLM does not separate long, mostly shared profile texts, even without an LLM

I encoded the **trusted rendered profile text** directly, with no LLM, using the pinned MiniLM. Between-profile cosine similarity is **0.968–0.995**:
- same-preference pairs: 0.994;
- different-preference pairs: 0.976.

For a **minimal canonical sentence** ("Budget level: tight. Preference: privacy-first."), between-profile cosine is **0.636–0.971**:
- same-preference pairs: 0.925;
- different-preference pairs: 0.777.

**Why.** Mean pooling dilutes the few tokens that differ between profiles: the level word, the preference clause and three numbers. The rest of the text, about 40 tokens, is shared. Part of the P5 failure therefore comes from the **encoder and the input format**, not from TinyLlama.

### R2. TinyLlama mostly copies the template, so it adds noise rather than information

Most of the 54 outputs are near-verbatim copies of the user prompt with spelling corruption: "defencene", "averageed", "duMMY", "accpetable", "de-feincer". Their profile-specific content is therefore no richer than the template's (R1), while the sampling noise is large:
- mean within-profile cosine is **0.83**, with a minimum of 0.56;
- between-profile cosine is **0.85–0.98**.

Within-profile variation is as large as the between-profile signal.

### R3. Stochastic paraphrases cause a mismatch between training and evaluation

- **Training:** the context for each episode is one of paraphrases 0–4, sampled at temperature 0.7 with top-k 40.
- **Evaluation:** only paraphrase 5, never seen in training.
- **Identification:** nearest-centroid identification of the held-out paraphrase is **22 %** (chance 11 %) in both 384-d and PCA-8.

The policy therefore usually sees a context it cannot map to the right profile.

### R4. Omissions and hallucinations

Content errors found in the 54 outputs (all from the archived texts):

| Failure type | Examples (profile / paraphrase) |
|---|---|
| Required field missing | tight/balanced p0 and p3: no budget level at all (and no numbers). |
| Budget and latency conflated | moderate/privacy-first p4: "the operator budget allows for an acceptable amount of added **latency** per packet". |
| Wrong preference | generous/balanced p3: "Operator preference: **Latency guarantee**". |
| Unsupported technical detail | generous/privacy-first p1: "Operating system: Linux (kernel version 4.15.0) Traffic type: **DDOS**". |
| Wrong unit or quantity | moderate/utility-first p1: "average **latency** of 108 bytes per second". moderate/privacy-first p1: "average **packet size** of 108 bytes". |
| Latency limit misstated | tight/privacy-first p0 and moderate/balanced p4: "**average** packet latency of 50 ms" (the limit is a per-packet **maximum**). |
| Invented semantics | generous/utility-first p1: "willingness to spend large amounts of **money**". tight/utility-first p5: "minimize latency and conserve resources". |
| Garbled or invented tokens | tight/utility-first p1 "tihrt"; p4 "TiHF-25%/54bps". |
| Truncated | 1 of 54 (moderate/utility-first p5). |

**Detector coverage.** The existing keyword check found budget mentioned in 94 % and preference in 87 % of outputs. A simple number check flags only **1 of 54** outputs. **Most errors are semantic, not numeric**, so a number check alone would not be enough.

### R5. PCA-8 is fitted to paraphrase style

- PCA-8 is fitted on 35 vectors (7 training profiles × 5 paraphrases), with explained variance 0.80.
- Because within-profile variance is about as large as between-profile variance, the leading components mostly encode paraphrase style.

### Not a main cause: concatenation

P4 uses **the same concatenation** with a 7-d structured vector and learns to use it: P4 − P3 = +0.0119, CI [+0.0030, +0.0208]. The bottleneck is the **representation**, not the way PPO is conditioned. A dedicated context encoder or a context-conditioned actor–critic (Part 3D) is therefore not expected to fix P5. It can still be tested, but at low priority.

## 3. A design caveat that must be addressed before implementation

In the proposed design, TinyLlama receives the **trusted structured configuration**. Its output is validated against that configuration, and rejected outputs fall back to the structured context. Two consequences follow:

1. **The LLM context can carry no more information than the configuration that produced it** (data-processing inequality).
   - E3 and E4 can at best *match* E6 (P4, structured context). They cannot exceed it in profile information.
   - Any E4 − E6 > 0 would come from representation or optimisation effects, not from extra knowledge.
   - The pre-registration should state this, and the primary hypothesis should be "close the gap to structured context, at what cost", not "beat structured context".
2. **With deterministic grounded generation, there is one fixed embedding per profile.**
   - The context then works as a 9-entry lookup table.
   - If the fallback is used often, E4 degenerates into "MiniLM of the template", which says nothing about the LLM.
   - The fallback rate must therefore be reported, together with an E4 variant that has no fallback.

**Where an LLM can add something the structured vector cannot: free-text operator input.**
- Example: "I don't mind extra traffic, just keep it under about a quarter of normal."
- An E7 arm would have TinyLlama *extract* a configuration (level and preference) from free text.
- The same deterministic validator would check it against the schema. If extraction is ambiguous or invalid, the system rejects it or asks for clarification.
- The validated configuration is fed to the **existing P4 policies**, so **no PPO retraining is needed**.
- This directly tests "semantic flexibility" and "operator-profile understanding", and it keeps TinyLlama in the loop as the context generator.
- **Caveat:** the free-text operator statements would need a test set written by the project. I can write a set of paraphrased statements with known target configurations, and you should review it. It must be described as author-written, not as user-study data.

## 4. Other constraints found

**Even the oracle context did not deliver robust privacy.**
- In CC-PPO, P4 failed criterion 7: its gain fell to +0.0017, CI [−0.0055, +0.0089], against a refitted proxy.
- P4 did not beat the budget-aware heuristic (+0.0004).

Any LLM variant is bounded by this. A robust privacy gain against adaptive attackers is unlikely, and the report must say so whatever the result.

**Attacker compatibility (Part 5D).**
- The proxy and the M4 attackers solve the same task: device identification, on the same 39 window features (RF) and packet sequences (CNN).
- **However, M4 transforms entire roles** (train, val and **test**) with fixed obfuscation conditions. The PPO policies act on 1,800 s episodes inside blocks.
- Evaluating PPO against adaptive attackers needs a new adapter: run the policy (under the safety layer) over complete training and validation blocks, re-cut windows, retrain the adaptive RF/CNN on the PPO-shaped training windows, and score on the PPO-shaped validation windows.
- The Stage 3 refit already does the RF half in a one-shot form. The CNN half needs packet sequences exported from shaped sessions. This is feasible but not yet verified, and is the largest implementation item.

**Test data.**
- The CC-PPO rule was "do not access test data".
- This brief allows the test set only after the design is frozen.
- Proposal: all development and model selection on validation; at most **one** final test evaluation, and only after your explicit approval (decision D3).

**Reward.** The CC reward and λ_bal = 0.20327 stay frozen and unchanged. No reward change is planned.

**Hardware.** Stage 2 slowed down about 3× when other applications pushed free RAM down to about 1 GB. Each training process uses about 415 MB. Recommendation: 3–4 parallel runs, with the browser and Discord closed.

## 5. Proposed architecture (minimal changes)

PPO (MaskablePPO), TinyLlama 1.1B Q4_K_M, MiniLM-L6-v2, the 8 actions, the 28 causal features, the simulator, the safety layer, the CC reward and the evaluation protocol are all unchanged. **All generation happens offline and is cached. The LLM is never called inside the 1 s decision loop.**

**A. Grounded generation.**
- **Input:** the trusted configuration as compact key–value text.
- **Output:** a fixed slot format, then one guidance sentence:
  `BUDGET=<tight|moderate|generous>; PREFERENCE=<privacy-first|balanced|utility-first>; GUIDANCE=<≤ 20 words>`.
- **Decoding:** greedy (canonical, reproducible) for the policy context. Seeded sampling (temperature 0.7) is used **only** for the robustness and paraphrase analyses.
- `max_tokens` 64.
- The LLM never enforces anything: budget and latency stay with the safety layer.

**B. Deterministic validator** (between TinyLlama and MiniLM; no generative verifier):

| Check | Rule |
|---|---|
| Malformed | Slot format not parseable, non-printable or garbled tokens, or `finish_reason = length` |
| Missing | The BUDGET or PREFERENCE slot is absent, or not in the allowed vocabulary |
| Contradiction | The slot value differs from the config; or the guidance text mentions a different level or preference (lexicons, including synonyms) |
| Unsupported number | A number not in the allowed set derived from the config: 25 / 50 / 100 %, 54 / 108 / 216 (also 215.5) B/s, 10 min / 600 s, 50 ms |
| Latency misstatement | Latency described as average or mean, or a latency number that does not belong to latency |
| Unsupported technical detail | A closed lexicon of topics absent from the config: OS or kernel, attack types, encryption, money or cost-in-currency, VPN, protocols, and similar |

- **Fallback:** a deterministic canonical sentence rendered from the configuration.
- **Audit log (JSONL, one record per generation):** configuration, prompt, raw output, each check's result, rejection reasons, whether the fallback was used, the final accepted text, its SHA-256 and the embedding SHA-256.

**Validator evaluation.**
- *Injected corruptions with labels known by construction:* wrong budget, wrong latency, wrong preference, invented detail, contradiction, truncation, malformed output.
- *The 54 archived real outputs:* labelled by me per the R4 categories. These are author annotations, listed for you to check.
- *Reported:* precision, recall and false-rejection rate per failure type, with denominators.
- **We will claim detection and control, not elimination.** Errors outside the lexicons can pass, and the report will list this limitation.

**C. Representation arms (Stage 2, no PPO):**

| ID | Representation |
|---|---|
| R-E1 | Existing archived v2 paraphrases, PCA-8 (historical) |
| R-E2 | Same archived texts, full 384-d MiniLM (re-encoded from the saved texts; no regeneration) |
| R-E3 | Grounded slot-format TinyLlama output, 384-d (and PCA-8) |
| R-E4 | R-E3 plus validator plus fallback |
| **R-T** | **MiniLM of the canonical template sentence, no LLM (new ablation)**: needed to tell the LLM's contribution apart from the encoder's |
| R-E6 | Structured 7-d (reference) |

**Metrics per arm:**
- within- and between-profile cosine; leave-one-paraphrase-out nearest-centroid accuracy;
- linear-probe accuracy for level and for preference separately; held-out paraphrase accuracy;
- embedding consistency (determinism);
- generation, encoding and end-to-end latency; peak RAM; model storage.

**D. Conditioning (E5).** A separate context MLP (k → 16) whose output is concatenated with the 28 traffic features, inside a custom SB3 features extractor for MaskablePPO. Same actor and critic heads. FiLM is optional, only if E5 is run at all.

**Measuring adaptation.** "Does the same traffic state lead to different decisions under different preferences?" will be measured by *counterfactual context swaps*: re-query each policy's action distribution on identical recorded observations, under each of the 9 contexts, and report the KL or total-variation divergence between preferences.

## 6. Experimental matrix and gates

| ID | Policy | Context | Status |
|---|---|---|---|
| E1 | MaskablePPO concat | existing LLM PCA-8 | **Historical:** CC P5, seeds 42–44 (same protocol; reused, not re-run) |
| E1s | MaskablePPO concat | shuffled existing LLM | **Historical:** CC P5s |
| E6 | MaskablePPO concat | structured 7-d | **Historical:** CC P4 |
| E2 | MaskablePPO concat | 384-d MiniLM of the archived paraphrases | new |
| E3 | MaskablePPO concat | grounded TinyLlama, no validation | new, only if R-E3 differs materially from R-E4 |
| E4 | MaskablePPO concat | grounded plus validated plus fallback | **new; primary** |
| E4s | MaskablePPO concat | shuffled E4 context | new control |
| E4-T | MaskablePPO concat | template-only MiniLM, no LLM (R-T) | new ablation |
| E5 | MaskablePPO with context encoder | E4 context | new, only if E4 passes its diagnostic |
| E7 | **existing E6 (P4) checkpoints, no retraining** | free-text input → TinyLlama extraction → validator → structured vector | new, optional (decision D1) |

**Proposed primary hypothesis** (to be frozen in a new pre-registration): E4 − E1 > 0, meaning validated grounded LLM context improves on the existing LLM context. The comparison is paired on (segment, profile), with the seed as the unit.

**Secondary comparisons, Holm-corrected:**
- E4 − E6 (expected ≤ 0; equivalence margin to be pre-registered);
- E4 − E4s;
- E4 − E4-T (does the LLM add anything over the template?);
- E2 − E1;
- E5 − E4;
- E4 − marginal(E4) against the frozen and the refitted proxy.

**Gates (thresholds proposed, frozen before results):**
- **Stage 1 (validator):** recall ≥ 0.9 on every injected corruption type; false rejection ≤ 0.1 on valid outputs. Otherwise iterate on the validator (rules only, not data), then freeze.
- **Stage 2 (representation):** R-E4 held-out-paraphrase profile identification ≥ 0.9 and greater than R-E1. If not met, no PPO training: report the negative result.
- **Stage 3 (one-seed diagnostic, seed 42):**
  - E4 − E1 segment CI lower bound > 0;
  - 0 overspend and 0 latency violations;
  - maximum action share < 0.99;
  - E4 fallback rate reported.
  - **If the gate fails, stop.**
- **Stage 4:** 3 seeds (42–44) for screening, extended to 5 (45, 46) only if runtime permits. Seeds stay the independent unit. Proxy refit (criterion 7 style) for E4 and E6.
- **Privacy (Part 5D):**
  - Frozen M2 RF; refitted RF (Stage 3 machinery); adaptive RF retrained on PPO-shaped training blocks; CNN if the sequence export works.
  - Evaluated on validation blocks; one optional final test run after approval (D3).
  - Reported per attacker: accuracy, macro-F1 and per-class F1, before and after shaping, plus overhead.

## 7. Cost estimates

These are estimates, scaled from measured CC-PPO timings. Actual runtimes will be reported.

| Stage | Implementation | Compute |
|---|---|---|
| 1. Grounded prompt, validator, fallback, audit log, tests, corruption suite, labels for the 54 real outputs | 4–5 h | about 15 min: 9 profiles × (1 greedy + 20 sampled) generations at about 3–6 s, plus a MiniLM cold load of about 90 s |
| 2. Representation metrics (R-E1, E2, E3, E4, T, E6) | 1–2 h | < 30 min |
| 3. One-seed diagnostic (E4, E4s, E4-T, E2; plus E5 only if justified) | 1–2 h (custom extractor for E5) | about 25 min training (4 parallel), about 45 min evaluation including marginals, about 15 min refit |
| 4. 3-seed screening (about 5 configs × 3) | — | about 1.5 h training, about 2.5 h evaluation, about 45 min refit. 5 seeds: about +3 h |
| Privacy adapter (adaptive RF; CNN if feasible) | 4–6 h | about 1–3 h (CNN training dominates; to be measured) |
| E7 free-text extraction (optional) | 2–3 h | about 15 min generation, plus evaluation of the existing P4 checkpoints, about 1 h |
| 5. Analysis, 8 figures, CSV/JSON summaries, report | 3–4 h | — |

**Totals:** about 15–22 h of implementation and about 8–12 h of compute for the 3-seed version. The 5-seed extension and the CNN attacker are the main optional items.

## 8. Risks and dependencies

1. **Upper bound (§3).** The most likely honest outcome is that E4 recovers part of the E1 → E6 gap at an added offline cost, with no privacy gain against adaptive attackers.
2. **Fallback confound.** A high fallback rate makes E4 equivalent to the template ablation. Mitigation: report the fallback rate and run the E4-T ablation.
3. **Lexicon validator.** It can only detect the categories it encodes. Unknown error types pass, so recall on real outputs is measured, not assumed.
4. **Low power** with 3 seeds (df = 2). Holm correction is conservative.
5. **Determinism.** Greedy llama.cpp output is deterministic with `reset()` and fixed threads (verified in M6). Changing `n_threads` may change outputs, so it is pinned and logged.
6. **No new dependencies expected.** Everything needed is already pinned: llama-cpp-python 0.3.2, sentence-transformers, sb3-contrib 2.8.0. A custom features extractor uses SB3 itself.
7. **RAM pressure** from other applications. Monitored, with the 70 % stop criterion kept.
8. **Test data** stay untouched unless D3 is approved.

## 9. Decisions needed before Stage 1

- **D1. Free-text arm.** Add E7 (TinyLlama extracts the configuration from free-text operator statements, evaluated through the existing P4 policies)?
  - Recommended. It is the only arm where the LLM can add information the structured vector lacks.
- **D2. Template ablation.** Include E4-T (MiniLM of the template without the LLM) and frame the primary hypothesis as E4 − E1, with E4 vs E6 as expected ≤ 0?
  - Recommended. Without it, gains cannot be attributed to the LLM.
- **D3. Test split.**
  - Option (a), recommended: validation only.
  - Option (b): one final test evaluation after the design freeze, with separate approval.
- **D4. Adaptive attacker scope.** RF only, or RF and CNN?
  - RF is cheap and reuses existing code.
  - The CNN needs a sequence export adapter, about 3 extra hours plus compute.
- **D5. Seeds.** 3 seeds for screening, with 5 only if runtime permits (as in CC-PPO)?
- **D6. Branch.** Take a fresh backup of the uncommitted files, then `git switch -c feature/llm-cc-ppo-v2` (carries the M5, M6 and CC-PPO work unchanged)?
  - Alternatively, first commit the CC-PPO work on `feature/cc-ppo` (only with your explicit approval) so that v2 starts from a clean base.
