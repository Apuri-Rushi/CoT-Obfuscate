# Table manifest

**Files:**
- `final/tableN.md`: the table **exactly as it appears in the manuscript** (verbatim extract).
- `final/tableN.csv`: full-precision values regenerated from the archived results, with the source file on every row.
- `source/table_check.json`: cell-by-cell check that each number printed in the manuscript equals the archived value at its printed precision.

**Regenerate and check:**

```
.venv/Scripts/python.exe 07_Documentation/paper_assets/07_paper_generation/make_paper_tables.py
```

The script exits non-zero on any mismatch. The last run on 2026-11-29 reported **all 7 tables OK**. It also writes `05_evidence/statistical_results.md`.

**Rounding policy (unchanged from the manuscript):**
- Return differences: 4 decimals.
- Macro-F1: 3 decimals, or % with 1 decimal for M4.
- p-values: 3–4 decimals.
- Statistical notation: mean; sd; 95 % Student-t CI over seeds (df = 2); Holm-adjusted p within the declared family.
- In Tables 3–5, Unicode minus signs and explicit "+" signs are as printed.

| Table | Content | Units / notation | Source experiment | Source file (`05_Experiments/results/…`) |
|---|---|---|---|---|
| 1 | Unshaped-traffic attacker baselines (test split) | accuracy, macro-F1 (0–1); CNN mean ± sd over 5 seeds; n windows | M1 RF, M2 CNN | `rf_baseline/20261118_m1_rf/*__*.json`, `cnn_baseline/20261119_m2_cnn/*__summary.json` |
| 2 | M4 within-session test macro-F1: frozen CNN, adaptive CNN, adaptive RF; window byte overhead | %; mean ± sd over model seeds 42–46 (Design M); overhead = Design T mean | M4 | `adaptive_obfuscation/20261126_m4_adaptive/summary.json` |
| 3 | CC-PPO pre-registered comparisons, refit, held-out | CC return difference; 95 % t-CI; Holm-adjusted p (7 tests) | CC Stages 2–3 | `cc_ppo/20261127_cc_stage2/analysis_stage2.json` |
| 4 | Adaptive-RF primary result | Δ macro-F1; sd; 95 % t-CI (df = 2); p; d_z; per seed | ARF | `cc_adaptive_rf/20261129_arf_full/analysis.json` |
| 5 | Adaptive-RF secondary family | Δ macro-F1; 95 % CI; Holm-adjusted p (9 tests) | ARF | same |
| 6 | Adaptive-RF macro-F1 by attacker, and overhead (generous/privacy-first) | macro-F1 (0–1); added B/s; byte-overhead ratio; mean of 3 replicates | ARF | `cc_adaptive_rf/20261129_arf_full/attack_results.json` |
| 7 | Hypothesis outcomes | qualitative | all | `05_evidence/hypothesis_outcomes.md` |

**Status:** all 7 tables are present. Tables 1–6 were cross-checked against the archived data; Table 7 is qualitative.
