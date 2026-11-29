# CoT-Obfuscate: paper assets

This is the self-contained workspace for preparing, reviewing and submitting the paper *"CoT-Obfuscate: An Empirical Study of Context-Aware Reinforcement Learning for Budget-Constrained IoT Traffic Fingerprint Obfuscation"*.

- **Created:** 2026-11-29, from the authoritative sources listed below.
- **Scope:** documentation, scripts, tables and figures only. No experiment was run, and no result, config, dataset or checkpoint was copied or changed.

## What is where

| Folder | Contents | Authoritative? |
|---|---|---|
| `01_manuscript/cot_obfuscate_paper.md` | **The complete manuscript.** Byte-identical copy of `07_Documentation/paper/cot_obfuscate_paper.md` (checked with `cmp` after every edit; the SHA-256 changes with each revision) | **Authoritative** (single document) |
| `01_manuscript/figures/` | Byte-identical copies of the 7 PNGs in `02_figures/final/`, so the manuscript's `figures/…` image links resolve. Re-copy after regenerating figures | Copies |
| `01_manuscript/{abstract,introduction,related_work,research_questions,methodology,results,discussion,limitations,conclusion}.md` | Section working copies, split at exact headings. Concatenation = the complete manuscript | Working copies |
| `02_figures/final/` | 7 figures, PNG (300 DPI) + PDF | Generated from archived results |
| `02_figures/previews/` | 80-DPI previews | Convenience |
| `02_figures/source/` | `figure_data.json` (plotted values for Figs 2, 3 and 6, with source paths; source paths only for Figs 4a, 4b and 5); 200-DPI snapshot data | Generated |
| `02_figures/figure_manifest.md` | Caption, purpose, data source, units and command for each figure | Documentation |
| `03_tables/final/` | `tableN.md` (verbatim from the manuscript) + `tableN.csv` (full precision with source) | `.md` = manuscript text; `.csv` = archived values |
| `03_tables/source/table_check.json` | Cell-by-cell check, manuscript against archived data | Generated |
| `03_tables/table_manifest.md` | Table sources, units, rounding policy | Documentation |
| `04_references/references.md` | Verified reference list [1]–[23] (identical to the source copy) | **Authoritative** |
| `04_references/citation_audit.md` | Verification status and sources; corrections to [1], [3], [16] applied 2026-11-30 | Review document |
| `04_references/citation_mapping.md` | Each in-text citation → the claim it supports → the verification basis | Review document |
| `05_evidence/evidence_inventory_and_claim_audit.md` | Source-of-truth inventory (identical copy) | **Authoritative** |
| `05_evidence/statistical_results.md` | Full-precision statistics, generated from archived analysis JSON | Generated; do not edit |
| `05_evidence/hypothesis_outcomes.md` | Every hypothesis and gate with its outcome | Documentation |
| `05_evidence/claim_to_evidence_mapping.md` | Every quantitative claim → experiment → result file → figure or table → status | Documentation |
| `06_reproducibility/reproducibility.md` | Repository-wide reproducibility guide (copy of `07_Documentation/reproducibility.md`) | Copy; the original stays authoritative |
| `06_reproducibility/{software_versions,experiment_configuration,data_handling}.md` | Versions, config hashes and seeds, data and split handling | Documentation |
| `07_paper_generation/` | `make_paper_figures.py`, `make_paper_tables.py`, `generate_paper.py`, `requirements.txt`; `build/` holds the assembled outputs | Scripts |
| `08_submission/` | Formatting guidelines (venue TBD), final checklist, author-information placeholders | To be completed |
| `09_archive/README.md` | Which repository files are intermediate or superseded (referenced, not moved) | Documentation |

**Experiment evidence** lives outside this folder and is referenced by path only:
- `05_Experiments/results/` (git-ignored archived outputs);
- `05_Experiments/configs/`;
- pre-registrations and milestone reports in `07_Documentation/`;
- `07_Documentation/experiment_log.md`.

## Commands (run from the repository root)

```
# figures: 300-DPI PNG + PDF + previews, from archived results; checks plotted values against the original figure data
.venv/Scripts/python.exe 07_Documentation/paper_assets/07_paper_generation/make_paper_figures.py

# tables: verbatim manuscript tables + full-precision CSVs + manuscript-vs-archive check (+ 05_evidence/statistical_results.md)
.venv/Scripts/python.exe 07_Documentation/paper_assets/07_paper_generation/make_paper_tables.py

# manuscript: assemble the sections, verify against the complete manuscript, write build/ copies
.venv/Scripts/python.exe 07_Documentation/paper_assets/07_paper_generation/generate_paper.py --figure-prefix ../../02_figures/final/
.venv/Scripts/python.exe 07_Documentation/paper_assets/07_paper_generation/generate_paper.py --check-only
# (re)split the complete manuscript into section files (overwrites the section working copies)
.venv/Scripts/python.exe 07_Documentation/paper_assets/07_paper_generation/generate_paper.py --split
```

`generate_paper.py` uses the standard library only. It never changes wording, numbers, citations or captions. `--figure-prefix` rewrites only the image paths, and only in the separate `build/` copy.

**The two build copies, and which image links must resolve:**

| File | Role | Image links |
|---|---|---|
| `07_paper_generation/build/cot_obfuscate_paper_assembled.md` | **Byte-for-byte verification artifact.** The section files concatenated unchanged; it must equal `01_manuscript/cot_obfuscate_paper.md` | Its relative `figures/…` paths are **intentionally unchanged** and are **not expected to resolve** from `build/` (there is deliberately no `build/figures/`). Do not render this copy |
| `07_paper_generation/build/cot_obfuscate_paper_with_figure_paths.md` | **Render-ready build copy** (written by `--figure-prefix ../../02_figures/final/`) | All 7 image links **must resolve**, to `02_figures/final/` |
| `01_manuscript/cot_obfuscate_paper.md`, the section files in `01_manuscript/`, and `07_Documentation/paper/cot_obfuscate_paper.md` | **Authoritative** manuscript and its working copies | All image links **must resolve**: to `01_manuscript/figures/` (byte-identical copies of `02_figures/final/*.png`) and to `07_Documentation/paper/figures/` respectively |

## What a fresh clone can and cannot regenerate

A public clone of the repository contains the code, configurations, pre-registrations and the committed paper assets. It does **not** contain:
- `05_Experiments/results/` (git-ignored). The aggregate analysis outputs are retained by the authors and are not in the public repository; see the manuscript section "Reproducibility and data availability".
- The PingPong dataset, which is available from its authors under their Acceptable Use Agreement.
- Processed, transformed or shaped data, trained models and checkpoints, and model weights.
- The private device mapping (`05_Experiments/configs/private/`).

### Generation scripts and their inputs

| Script (run from the repository root) | Required inputs | Writes | Fresh clone |
|---|---|---|---|
| `07_Documentation/paper_assets/07_paper_generation/generate_paper.py` (`--split`, `--check-only`, `--figure-prefix`) | Committed only: `01_manuscript/*.md` and `02_figures/final/*.png`. Python standard library | Section files in `01_manuscript/`; `07_paper_generation/build/` | **Runs** |
| `07_Documentation/paper_assets/07_paper_generation/make_paper_tables.py` | The manuscript, plus git-ignored archived results: `rf_baseline/20261118_m1_rf/*__*.json`, `cnn_baseline/20261119_m2_cnn/*__summary.json`, `adaptive_obfuscation/20261126_m4_adaptive/summary.json`, `cc_ppo/20261127_cc_stage2/analysis_stage2.json`, `cc_adaptive_rf/20261129_arf_full/{analysis,attack_results}.json`, `llm_cc_ppo_v2/20261129_v2_ctx/metrics.json` | `03_tables/final/*`, `03_tables/source/table_check.json`, `05_evidence/statistical_results.md` | **Cannot run** (needs archived results) |
| `07_Documentation/paper_assets/07_paper_generation/make_paper_figures.py` | Git-ignored archived results: the M1, M2, M4, CC Stage 2, adaptive-RF and v2 files listed above. Drawing code (committed): `07_Documentation/paper/make_paper_figures.py`, `04_Implementation/make_cc_figures.py`, `04_Implementation/make_arf_figures.py`. Identity check against the committed `07_Documentation/paper/figures/figure_data.json` | `02_figures/final/*`, `02_figures/previews/*`, `02_figures/source/figure_data.json` | **Cannot run** (needs archived results) |
| `07_Documentation/paper/make_paper_figures.py` (original 200-DPI snapshot) | The M1, M2, M4, adaptive-RF and v2 result files above, plus three archived plot PNGs in `cc_ppo/20261127_cc_stage2/plots/` and `cc_adaptive_rf/20261129_arf_full/plots/` | `07_Documentation/paper/figures/*` | **Cannot run** (needs archived results) |
| `04_Implementation/make_cc_figures.py`, `04_Implementation/make_arf_figures.py` (run directly) | CC Stage 2 or adaptive-RF archived results | Plots inside the archived results folder | **Cannot run** (needs archived results) |
| Experiments (M1–M6, CC-PPO, LLM-CC-PPO v2, adaptive RF; see `07_Documentation/reproducibility.md`) | The PingPong dataset (under its AUA); the private device mapping, rebuilt as described in `07_Documentation/reproducibility.md`, "Private device mapping"; processed data; model weights (TinyLlama GGUF, MiniLM); compute (CPU; PPO runs take hours) | `05_Experiments/results/` | **Cannot run** without the dataset, the mapping and compute |

All archived-result paths are relative to `05_Experiments/results/`.

### Committed outputs (authoritative; inspect without regenerating)

| Output | What it is |
|---|---|
| `01_manuscript/cot_obfuscate_paper.md` | The complete manuscript, byte-identical to `07_Documentation/paper/cot_obfuscate_paper.md` |
| `02_figures/final/*.png` and `*.pdf` | The 7 final figures (PNG at 300 DPI, plus PDF). `01_manuscript/figures/` holds byte-identical PNG copies so that the manuscript's image links resolve |
| `02_figures/source/figure_data.json` | Plotted values for Figs 2, 3 and 6. **Figs 4a, 4b and 5 have source paths only**; adding their plotted values is deferred |
| `03_tables/final/table1–7.md` and `table1–6.csv` | The tables as in the manuscript, plus full-precision values with their source paths |
| `03_tables/source/table_check.json` | The cell-by-cell manuscript-vs-archive check, recorded when the archived results were available |
| `05_evidence/statistical_results.md`, `claim_to_evidence_mapping.md`, `evidence_inventory_and_claim_audit.md` | Full-precision statistics and the trace from each claim to its result file |

A reader without the archived results can inspect and cite these committed outputs, and can re-run `generate_paper.py`. They cannot regenerate the tables or figures, or re-check them against the archive.

## Workflow for the final submission

1. **Edit** in `01_manuscript/` section files, or in the complete manuscript, but **not both at once**.
   - After editing sections, run `generate_paper.py`, review `build/cot_obfuscate_paper_assembled.md`, and then copy it over `cot_obfuscate_paper.md` deliberately.
   - After editing the complete manuscript, run `generate_paper.py --split`.
2. **Re-run** `make_paper_tables.py` and `make_paper_figures.py`. Both must report OK or identical.
3. **Update** `05_evidence/claim_to_evidence_mapping.md` for any new or changed quantitative statement.
4. **Resolve** the open items in `08_submission/final_submission_checklist.md`: venue format and author information (the reference items were resolved on 2026-11-30).
5. **Convert** to the venue format (for example pandoc or a LaTeX template) from `build/cot_obfuscate_paper_with_figure_paths.md`.
6. **Commit** only with the owner's approval. Stage only `07_Documentation/paper_assets/` (no data, results, checkpoints or models).

## Scientific guard-rails (do not change in editing)

- **Keep all negative findings and failed gates:** M4 adaptive recovery; M5 NO-GO; M6; CC criteria 3 and 7; CC LLM rule; v2 S2 and E7; S1 fragility; the adaptive-RF secondary comparisons.
- **Keep the distinctions:**
  - frozen vs adaptive vs mixed attacker, and reward proxy vs refitted proxy;
  - validation vs test;
  - RF vs CNN;
  - P3 vs P4 vs P5;
  - structured vs LLM context.
- **Macro-F1 reductions** are fingerprinting performance in simulation, **not** a formal privacy guarantee.
- **Data handling:** M3/M4 used test data, as approved. From M5 onwards, test portions were read from shared files but never used, transformed or evaluated.

## Missing or open items (recorded, not invented)

- **References:** resolved on 2026-11-30. The [1] title was corrected, and the DOIs of [3] and [16] were confirmed from publisher-deposited Crossref records, not directly on IEEE Xplore or the ACM Digital Library. See `04_references/citation_audit.md`.
- **Template-text cosine (§7.7):** resolved on 2026-11-30. The paper now cites the archived v2 E4-T value 0.846–0.981, mean 0.918 (`metrics.json` → `representation.E4T_template_only_384.between_profile_cosine`). The v1 value 0.968–0.995 remains only in the historical `llm_cc_ppo_v2_stage0_audit.md`.
- **Regeneration on a fresh clone:** see "What a fresh clone can and cannot regenerate" above.
- **Not yet set:** venue, template and author details.
- **No Word, PDF or LaTeX build** was produced: there is no template, and pandoc is not in the environment.

**Missing figures or tables:** none. All 7 figures and all 7 tables are present.
