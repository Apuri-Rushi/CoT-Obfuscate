# Figure manifest

**Final files:** `final/<name>.png` (300 DPI) and `final/<name>.pdf` (vector). **Previews:** `previews/<name>.png` (80 DPI).

**Regenerate all:**

```
.venv/Scripts/python.exe 07_Documentation/paper_assets/07_paper_generation/make_paper_figures.py
```

The script reads archived results only, and re-checks that the plotted values equal the original paper figure data. Plotted values with their source paths are in `source/figure_data.json`. `source/figure_data_200dpi_snapshot.json` is the snapshot from the original 200-DPI figures; it is historical and keeps the figure numbering in use before the 2026-11-29 renumbering (old Fig. 4 = new Fig. 5; old Fig. 5a/5b = new Fig. 4a/4b).

The **authoritative drawing code** is unchanged and reused:
- `07_Documentation/paper/make_paper_figures.py` (Figures 1, 2, 3, 6);
- `04_Implementation/make_cc_figures.py` (Figure 4a/b);
- `04_Implementation/make_arf_figures.py` (Figure 5; its drawing code is ported verbatim because that script writes only into the results folder).

**Typography and labels:** all figures use the same validated categorical palette and grey ink, plus marker or hatch redundancy. Every axis is labelled with its quantity and unit.

## Fig. 1: system architecture (`fig1_architecture`)

- **Purpose:** overview of offline context, online shaping and evaluation.
- **Caption:** see manuscript §5.
- **Data:** none (schematic).
- **Units:** n/a.

## Fig. 2: attacker baselines (`fig2_attacker_baselines`)

- **Purpose:** RQ1 baselines on unshaped traffic.
- **Caption:** §7.1.
- **Data:**
  - `05_Experiments/results/rf_baseline/20261118_m1_rf/{within_session,remote_holdout}__{event,background}.json`
  - `cnn_baseline/20261119_m2_cnn/*__summary.json`
- **Units:** test macro-F1 (0–1); n = windows.

## Fig. 3: frozen vs adaptive attackers (`fig3_frozen_vs_adaptive`)

- **Purpose:** RQ2 and the adaptive-RF study.
- **Caption:** §7.2.
- **Data:**
  - (a) `adaptive_obfuscation/20261126_m4_adaptive/summary.json` (`design_M`, `frozen_M`; **test** split; within-session)
  - (b) `cc_adaptive_rf/20261129_arf_full/attack_results.json` (**validation**; generous/privacy-first; event windows)
- **Units:** macro-F1 (0–1); error bars = sd over 5 model seeds in (a).
- **Note:** for "original", frozen = adaptive by construction.

## Fig. 4a: CC-PPO paired differences (`fig4a_cc_paired_differences`)

- **Purpose:** pre-registered CC comparisons.
- **Caption:** §7.4.
- **Data:** `cc_ppo/20261127_cc_stage2/analysis_stage2.json` (including `refit_criterion7`).
- **Units:** paired CC-return difference; seed-level mean and 95 % t-CI (3 seeds).

## Fig. 4b: CC-PPO spending by profile (`fig4b_cc_spending_by_profile`)

- **Purpose:** whether policies use context.
- **Caption:** §7.4.
- **Data:** `analysis_stage2.json` → `per_profile`.
- **Units:** added bytes per second (validation mean); horizontal line = profile budget (B_ref = 215.5 B/s).

## Fig. 5: privacy vs overhead (`fig5_overhead_vs_adaptive_rf`)

- **Purpose:** the overhead / fingerprinting trade-off under the adaptive RF.
- **Caption:** §7.6.
- **Data:** `cc_adaptive_rf/20261129_arf_full/attack_results.json`.
- **Units:**
  - x: added bytes per second (validation);
  - y: adaptive-RF macro-F1, event windows;
  - points = mean of 3 replicates; bars = range.

## Fig. 6: LLM context results (`fig6_llm_context`)

- **Purpose:** RQ5, representation and validator flags.
- **Caption:** §7.7.
- **Data:** `llm_cc_ppo_v2/20261129_v2_ctx/metrics.json`.
- **Units:**
  - (a) held-out identification accuracy (90 items; chance 0.111; gate 0.9);
  - (b) share of 135 outputs flagged per category.

**Status:** all 7 figures are present as PNG (300 DPI) and PDF. None are missing.

**Known presentation notes:**
- Fig. 4a/4b keep their original styling from `make_cc_figures.py`.
- Fig. 1 is a schematic drawn with matplotlib. Replace it with a hand-drawn vector diagram if the venue prefers.
