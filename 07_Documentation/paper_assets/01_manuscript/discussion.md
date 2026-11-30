### 7.6 Privacy versus overhead

![Figure 5](figures/fig5_overhead_vs_adaptive_rf.png)

**Figure 5.** Adaptive-RF macro-F1 on validation event windows (lower = harder to fingerprint) against added bytes per second, for the three evaluated profiles. Points are means over 3 replicates; bars show the range. Source: `cc_adaptive_rf/20261129_arf_full/attack_results.json`.

Across the M4 fixed schemes and the CC-PPO policies, reductions against adaptive attackers are small relative to the overhead paid. The two studies report different overhead metrics on different splits, so their percentages are not directly comparable:
- In M4 (**test** split, within-session event windows), adaptive-RF macro-F1 fell by only 2.5–5.3 points across all dummy and combined conditions, at **window byte overheads** (added bytes relative to the real bytes of the evaluated window) of up to 78 %.
- In the adaptive-RF study (**validation** split, generous/privacy-first), 89 B/s, a **session byte-overhead ratio** of 0.38 (added bytes relative to the real bytes of whole blocks), bought 5 points, concentrated in one pair of devices.

No policy dominates the heuristic on both axes with statistical support, so we do not claim a Pareto improvement.

### 7.7 LLM context investigation: negative findings (RQ5)

![Figure 6](figures/fig6_llm_context.png)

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

