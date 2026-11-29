# Milestone 6: LLM contextual representation pipeline (D49)

Date: 2026-11-27.

Runs:
- `20261127_m6_context`: real LLM inference.
- `20261127_m6_ctx`: experiment.
- `20261127_m6_ctx_smoke`: smoke test only, not used for results.

Config: `05_Experiments/configs/llm_context.yaml`, written before the runs, with the decision rule pre-registered.

Data: training blocks for learning; validation blocks for evaluation. **Test data were not used, transformed or evaluated.** (Correction 2026-11-29: the earlier wording "Test data were not loaded" was inaccurate. `load_setup` reads `windows.npz` and the device-trace files, which also contain test-period rows and packets, from disk, then keeps only the training and validation blocks.)

Scope: everything here is simulation against an RF proxy. **Nothing here is a privacy guarantee.**

## Summary

- **Implemented and working with real models:**
  - TinyLlama 1.1B Chat (GGUF Q4_K_M, llama.cpp, CPU) writes a one-sentence description of a defender-known operator profile;
  - all-MiniLM-L6-v2 encodes it into a **384-dimensional** unit-norm embedding;
  - the embedding is cached and appended once per episode to the unchanged 28-value RL observation.
  - Outputs are byte-identical across repeated calls and processes.
- **Pre-registered result: no measurable context benefit.**
  - LLM-context PPO minus feature-only PPO: **+0.013 ± 0.015, 95 % CI [−0.017, +0.043]**, pooled over three budgets on 48 validation segments.
  - Under the pre-registered rule, a context benefit is **not supported**.
- None of the four PPO variants learned to adapt its spending to the budget. All stayed close to uniform random behaviour.
- The hand-written budget-aware heuristic beats every PPO variant at every budget.

## 1. Architecture

```
operator profile (defender-chosen settings; schema-validated, no labels / identifiers)
      │  render_profile(): deterministic text
      ▼
TinyLlama 1.1B Chat  (GGUF Q4_K_M, llama-cpp-python 0.3.2, CPU, greedy, state reset per call)
      │  one-sentence operating guidance          ── cached (key = model hash + settings + prompt)
      ▼
all-MiniLM-L6-v2     (sentence-transformers 3.3.1, CPU, L2-normalised)
      │  384-d embedding                          ── cached (key = encoder revision + text)
      ▼
MultiBudgetContextEnv: observation = [28 unchanged traffic / budget features | 384-d context]
      │  context fixed for the whole 1,800 s episode; no LLM call in the 1 s decision loop
      ▼
PPO MlpPolicy (64×64; input 412 instead of 28 → retrained from scratch)
```

**Code**
- `04_Implementation/context/`: `schema.py`, `llm.py`, `encoder.py`, `pipeline.py`.
- `04_Implementation/rl/context_env.py`.
- `04_Implementation/build_context_embeddings.py`, `04_Implementation/run_context_experiment.py`.
- `ShapingEnv`, the 28-value observation and all M1–M5 code are unchanged.

## 2. Context input: what the defender legitimately knows

The context is the **operator profile**: settings that the home-network operator chooses.

| Field | Values |
|---|---|
| budget level | tight / moderate / generous (the approved D44 fractions 0.25 / 0.5 / 1.0) |
| budget rate | b × B_ref = 54 / 108 / 216 B/s. B_ref = 215.5 B/s, computed from training data only. |
| budget window | 600 s |
| maximum added latency | 50 ms (D31) |
| enabled mechanisms | padding, jitter, dummies |

**What the schema rejects:**
- unknown fields;
- any field whose name contains device, label, class, capture, event, address, attacker, prediction, test, truth, user, name, location, future and similar terms;
- a budget level that does not match its fraction.

**Information used:** no device labels, classes, capture identifiers, attacker outputs, future packets, test information or personal data.

**Why this context:** the feature-only observation contains budget *use* (the fraction of the current budget spent), but **not the budget level itself**. The budget level is therefore genuinely new, defender-known information. These profiles are researcher-specified operating scenarios. They are not a property of the PingPong dataset.

## 3. Model configuration and inference cost (measured on this machine)

Machine: Intel i5-13420H, 12 threads, AVX2 (no AVX-512); 15.7 GB RAM; no GPU; Python 3.10.11; torch 2.5.1+cpu (unchanged).

| Item | Value |
|---|---|
| TinyLlama model | `TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF` @ 52e7645b, `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`, 668,788,096 B, SHA-256 9fecc3b3… (verified at load) |
| Runtime | llama-cpp-python **0.3.2** prebuilt CPU wheel. 0.3.38 crashes with an illegal instruction (0xc000001d) on this CPU. |
| Decoding | greedy: temperature 0, top_k 1; seed 0; n_ctx 512; 4 threads; batch 512; max 64 new tokens; `reset()` before every call |
| Model load | 0.21 s (file already in the OS cache) |
| **Generation latency** | **2.9–5.6 s per profile**, 178 prompt tokens and 64 completion tokens. 15 timed uncached repeats took 5.2–5.6 s; the first call per profile took 2.9–3.2 s. |
| MiniLM | `sentence-transformers/all-MiniLM-L6-v2` @ 1110a243; load 0.17 s |
| **Encoding latency** | **19–45 ms per description** (15 timed repeats: 24.8–45.3 ms) |
| **Embedding dimension** | **384**, L2 norm 1.0 |
| Determinism | 3 regenerations per profile gave identical text; re-encoding gave a maximum absolute difference of 0.0. Also identical across two separate processes. |
| Per-episode cost in the policy loop | 0: the embedding comes from the cache. Context is generated once per profile, offline. |

**Finding:** without `reset()`, two identical greedy calls returned **different** text, because llama.cpp's prompt-cache reuse changes the numerical path. The reset is required for reproducibility.

## 4. TinyLlama outputs (real, verbatim; truncated at the 64-token limit)

- **tight:** "The configuration assistant for a home-network privacy defense that shapes IoT traffic with padding, timing jitter, and duplex packets is responsible for setting up a cover traffic budget of 25% of the reference dummy-traffic rate, with an average latency of 50 ms per packet"
- **moderate:** "… is responsible for setting up a cover traffic bandwidth budget of moderate (50% of the reference dummy-traffic rate, at most 108 bytes per"
- **generous:** "… is responsible for setting up a cover traffic budget of generous (100% of the reference dummy-traffic rate, at most 216 bytes per second"

**Quality issues (reported, not corrected):**
- "duplex packets" is a hallucination of "dummy packets".
- "average latency" misstates the latency *bound*.
- All three outputs hit the 64-token limit and stop mid-sentence (finish reason `length`).
- The budget percentage, the decision-relevant fact, is preserved in all three.

**Embedding similarity:** cosine 0.965 (tight–moderate), 0.975 (tight–generous), 0.987 (moderate–generous). The three contexts are close together in embedding space. Most of each description is shared boilerplate.

## 5. Policy integration

`MultiBudgetContextEnv` draws a budget level for each training episode and sets the reward's budget accordingly. It then appends one of four context vectors:

| Condition | Observation | PPO parameters |
|---|---|---:|
| **none** (feature-only baseline) | the unchanged 28 values | 12,617 |
| **llm** | 28 + 384 (embedding of the true profile) | 61,769 |
| **shuffled** (ablation) | 28 + 384 (embedding of an independently drawn profile: same inputs, no information) | 61,769 |
| **numeric** (ablation) | 28 + 1 (the budget fraction b itself) | 12,745 |

All conditions share:
- PPO hyperparameters (pilot config), seed 42, 491,520 steps, 8 environments;
- the frozen training-only round-0 RF proxy of the pilot (no adversarial refits);
- identical episode segments and shaping draws (tested).

The observation dimension changes, so the existing M5 checkpoints cannot be reused, and every condition was trained from scratch.

## 6. Experiment results (validation; stochastic policies; 48 segments × 3 budgets; paired)

**Pre-registered comparisons** (per-segment mean over the three budgets; n = 48; mean ± SE, 95 % CI):

| Comparison | Difference | 95 % CI |
|---|---:|---:|
| **llm − none (primary)** | **+0.0130 ± 0.0148** | **[−0.0167, +0.0428]** |
| llm − shuffled (ablation) | +0.1222 ± 0.0474 | [+0.0268, +0.2176] |
| llm − numeric | +0.0330 ± 0.0197 | [−0.0066, +0.0726] |
| numeric − none | −0.0200 ± 0.0153 | [−0.0508, +0.0109] |
| llm − marginal-matched(llm) | −0.0145 ± 0.0104 | [−0.0355, +0.0065] |
| llm − budget-aware heuristic | −0.0889 ± 0.0095 | [−0.1080, −0.0698] |

**Decision (pre-registered rule): context benefit NOT supported.** The primary CI includes 0.

**The llm − shuffled result is not evidence of a benefit.**
- It comes entirely from the tight budget, where the *shuffled* policy had a heavy-tailed budget failure: return sd 1.07, against 0.21 for llm.
- At budgets 0.5 and 1.0, llm is slightly *below* shuffled: −0.008 ± 0.003 and −0.004 ± 0.003.

**Per budget** (mean return; added B/s; episodes over budget out of 48; 0 latency violations everywhere):

| Policy | b = 0.25 | b = 0.5 | b = 1.0 |
|---|---|---|---|
| PPO none | −0.089; 38.8; **22** | 0.029; 37.7; 0 | 0.031; 38.5; 0 |
| PPO llm | −0.054; 36.1; **19** | 0.031; 41.5; 0 | 0.033; 45.3; 0 |
| PPO shuffled | −0.433; 42.4; **22** | 0.039; 41.7; 0 | 0.037; 42.0; 0 |
| PPO numeric | −0.166; 42.4; **21** | 0.039; 45.5; 0 | 0.038; 48.5; 0 |
| marginal-matched (llm) | −0.009; 35.3; 14 | 0.030; 40.9; 0 | 0.033; 45.0; 0 |
| uniform random | −0.088; 43.4; **29** | 0.034; 43.9; 0 | 0.031; 43.7; 0 |
| budget-aware heuristic | **0.036; 49.7; 1** | **0.082; 97.9; 0** | **0.160; 188.6; 0** |
| no shaping | 0; 0; 0 | 0; 0; 0 | 0; 0; 0 |

**Interpretation**
- **No PPO variant adapts its spending to the budget.**
  - Added traffic stays at 36–49 B/s whatever the budget.
  - The llm policy shows a small monotone trend (36 → 42 → 45 B/s). This is descriptive only, and no test was run on it. The marginal-matched control of the same policy shows the same trend (35 → 41 → 45 B/s), so it reflects the action mix per budget, not timing.
  - The heuristic scales from 50 to 189 B/s.
  - At the tight budget (54 B/s), every PPO variant and uniform random overspend in about 40–60 % of episodes.
- **Training diagnostics:** final entropies 1.83–1.97 against a maximum of 2.08; explained variance 0.53–0.80; no NaN; all parameters finite. Training took 1,148–1,225 s per condition with four running in parallel, about 400 steps/s each.
- **Why this is a negative result:** it repeats the M5 finding. With this reward (small, delayed, noisy signal; see the Gate 4 extension report §3), PPO does not learn context-dependent behaviour within about 0.5M steps. **Adding a 384-dimensional LLM embedding does not change that**, and neither does the raw budget value. So the bottleneck is the learning signal, not the representation of the context.

## 7. Tests

| Test set | Result | Kind |
|---|---|---|
| `tests/test_context_pipeline.py` | 21 passed | 20 use **mock** generator / encoder or synthetic traces. 1 (`real_model`) runs **real** TinyLlama + MiniLM inference: determinism, 384-d, unit norm. |
| Full regression suite | **342 passed** (321 earlier + 21 new) | TEST-2026-11-27-M6 |

What the mock tests cover:
- schema validation, including forbidden fields;
- cache behaviour;
- no template fallback on empty output, and refusal of a model file with the wrong hash;
- observation dimensions per mode, and identical baseline observations and returns across modes;
- per-episode budget draws, with context constant within an episode;
- Gymnasium and SB3 environment checks;
- refusal of test blocks.

## 8. Limitations

- **One PPO seed**, about 0.5M steps, a frozen round-0 proxy with no adversarial refits, an RF proxy only, and validation data only. No final test evaluation was performed.
- Only **three distinct contexts**, which differ in one setting. The LLM therefore paraphrases information that a single scalar can carry; the `numeric` ablation shows the scalar performs no better.
- The TinyLlama descriptions contain factual errors and are truncated. A 1.1B model is weak at faithful summarisation, and the output was not quality-filtered or tuned.
- Embeddings of the three contexts are highly similar (cosine ≥ 0.965), which weakens the signal the policy can pick up.
- CPU-only inference latency is 3–6 s per description. That is acceptable only because generation happens offline, once per profile. Per-decision LLM use would be infeasible at the 1 s decision interval on this hardware.
- Simulation only; outbound shaping only; no deployment.

## 9. What would be needed for a positive result (not done; each requires a decision)

1. Fix the learning signal first, for example hard budget masking and reward normalisation (Gate 4 extension §10). Without it, no context representation can be exploited.
2. Richer and more varied context, for example more profile dimensions or a natural-language preference that changes the objective, with held-out paraphrases to test generalisation.
3. A larger or instruction-tuned LLM, or constrained output, for faithful descriptions; plus a faithfulness check of each description against its profile.
4. More seeds, adversarial refits and a pre-registered final test evaluation.
