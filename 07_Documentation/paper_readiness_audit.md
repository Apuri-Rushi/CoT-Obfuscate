# Paper readiness audit

**Date:** 2026-11-29. **Repository state:** `main` @ `f6c51bd` (after PR #3).

**Scope.** Read-only audit of `07_Documentation/paper_assets/`:
- the manuscript and its 9 section files;
- references and citation audit;
- the evidence inventory and claim-to-evidence mapping;
- tables and figures;
- reproducibility documentation;
- the submission checklist.

**Method.** Every finding below was checked against the manuscript text, the archived result files (read only) or the repository. No experiment was run, no test data were used, and no manuscript or result file was modified.

**Labels used:**

| Label | Meaning |
|---|---|
| **[ERROR]** | Confirmed error: the text is factually or internally inconsistent |
| **[GAP]** | Confirmed gap: something needed is missing |
| **[REC]** | Recommendation: the text is not wrong, but could mislead or could be stronger |

**Part A (GitHub) outcome.** PRs #1 and #2 were found **already closed and marked merged** by GitHub (state `closed`, `merged: true`). All of their commits (5 and 9) are ancestors of `origin/main`. No closing comment or action was needed or taken, no branch was deleted, and `gh` is not installed. The PR checks were read-only, using GitHub's public API.

## Summary

| Priority | Count | Items |
|---|---|---|
| Critical | 0 | No issue found that invalidates a reported research claim. Every number in Tables 1–6 matches the archived results (automated cross-check, `03_tables/source/table_check.json`), and every failed gate is reported. |
| High | 5 | S1, S2, C1, R1, P1 |
| Medium | 11 | S3, S4, S5, C2, C3, T1, T2, T3, R2, R3, P2 |
| Low | 7 | S6, C4, T4, R4, P3, P4, P5 |

## 1. Critical issues that could invalidate a research claim

**None found.**

- **Primary results:** both reported primary results reproduce exactly from the archived analyses:
  - CC-PPO P4 − P3 = +0.011939, CI [0.003032, 0.020846];
  - adaptive RF P4 − none = −0.049773, CI [−0.064188, −0.035358].
- **Claims are bounded:** every claim is limited to the PingPong dataset, simulation and the stated attacker, and every negative result and failed gate is reported.
- **Closest to critical:** the statistical-precision issues S1 and S2 below. They could make one CI anti-conservative, but they do not reverse a conclusion, because the paper already states that P4 is not better than the heuristic, P3 or P5.

## 2. Statistical inconsistencies or unsupported claims

### S1. Adaptive-RF CI ignores attacker-training variance and treats the baseline as a constant — High [REC]

- **Where:** Manuscript §7.5, Table 4; §9 (statistical limitations).
- **Problem.** The primary CI (df = 2) comes only from the variance across the 3 P4 replicates.
  - The **no-shaping baseline is a single deterministic value** (F1 0.995), and the RF seed is fixed at 42 for every cell. RF training variance therefore affects neither side of the comparison's CI.
  - §9 mentions the fixed RF seed. It does **not** say that the baseline is a constant, nor that this makes the test effectively a one-sample test against 0.995.
  - Reported d_z = −8.58 with n = 3.
- **Why it matters.** The CI is likely too narrow. M4 measured adaptive-RF spreads of about 0.1–0.6 macro-F1 points across seeds; that is much smaller than the 5-point effect, so the sign is unlikely to change, but the CI width is overstated.
- **Recommended correction.**
  - Add one sentence to §7.5 and §9: "The no-shaping baseline is deterministic and the RF seed was fixed; the CI reflects policy-replicate variance only and is therefore likely anti-conservative."
  - Optionally (as a new, pre-registered sensitivity run, not done here), repeat with RF seeds 42–46.

### S2. §7.6 compares two different overhead metrics, from two different splits — High [ERROR]

- **Where:** Manuscript §7.6, bullets 1–2.
- **Problem.**
  - "In M4 … at window overheads of up to 78 %" uses the **window byte overhead** (`overhead_T.window_byte_overhead`: added bytes inside attack windows over the window's original bytes) on the **test** split.
  - "In the adaptive-RF study, 89 B/s (38 %)" uses the **session byte-overhead ratio** (`overhead_val.byte_overhead_ratio`: total added bytes over total real bytes of whole validation blocks; `run_cc_adaptive_rf.py:306`) on the **validation** split.
  - The two percentages are not comparable, yet they are placed side by side as one trade-off statement.
- **Why it matters.** Readers will compare 78 % with 38 %. The definitions differ, so the comparison could mislead about relative cost.
- **Recommended correction.** Name each metric and split explicitly:
  - "window byte overhead (test, M4)";
  - "session byte-overhead ratio (validation, adaptive-RF study)".

  Either drop the direct comparison, or state that the metrics differ.

### S3. "We distinguish four attackers", but the table lists five — Medium [ERROR]

- **Where:** Manuscript §4.2, line 126 and the table that follows.
- **Problem.** The table has five rows: Frozen, Reward proxy, Refitted proxy, Adaptive, Mixed.
- **Why it matters.** Attacker terminology is central to the paper's argument.
- **Recommended correction.** Change to "five attacker roles". Alternatively, say "four evaluation attackers plus the reward proxy", and mark the proxy as not an evaluation attacker (the table already says so).

### S4. Effect sizes with n = 3 — Medium [REC]

- **Where:** Tables 3–5 (d_z); `statistical_results.md`.
- **Problem.** d_z values such as −8.58, −11.05 and 5.32 come from 3 seeds. Their sampling error is very large.
- **Why it matters.** These values can be read as enormous, stable effects.
- **Recommended correction.** Add a note: "d_z with n = 3 is highly unstable; interpret the CIs, not d_z." Keep the values; do not remove them.

### S5. No family-wise control across studies — Medium [REC]

- **Where:** §6 statistics; §8.
- **Problem.** Each study (CC-PPO, v2, adaptive RF) has its own primary test at α = 0.05, with Holm correction only inside each secondary family. Primary tests are not corrected across studies.
- **Why it matters.** This is standard practice, but it should be explicit.
- **Recommended correction.** Add to §6 or §9: "Each pre-registered study controls error only within its own primary and secondary family. There is no correction across studies."

### S6. Validation split reused across studies — Low [REC]

- **Where:** §9.
- **Problem.** The paper already says validation blocks were reused across CC analyses and the adaptive-RF study, and that no selection was made on them. No RL result is on test.
- **Recommended correction.** None required. Optionally repeat this in the abstract or conclusion: "all RL results are validation-split results".

## 3. Citation and bibliography issues

### C1. Reference [1] title is probably wrong — High [ERROR, pending owner decision]

- **Where:** `04_references/references.md` [1]; `citation_audit.md` note 1.
- **Problem.** The entry reads "Packet-Level Signatures for Smart Home **Device Events**" (NDSS 2020). The NDSS paper page is titled "Packet-Level Signatures for Smart Home **Devices**". The "…Device Events" title belongs to the arXiv technical report.
- **Why it matters.** A wrong title in the primary dataset citation.
- **Recommended correction.** Use "Packet-Level Signatures for Smart Home Devices", *NDSS 2020*, DOI 10.14722/ndss.2020.24097 (confirm at doi.org), and keep arXiv:1907.11797 as the technical report.

### C2. DOIs for [3] and [16] unconfirmed — Medium [GAP]

- **Where:** `references.md` [3] and [16]; `citation_audit.md`.
- **Problem.**
  - [3] (Sivanathan et al., IEEE TMC 2019) has no DOI; only a DBLP link.
  - The DOI of [16] (10.1145/3571730) comes from a Crossref record shown by CiNii, not from the ACM page.
- **Recommended correction.** Look up [3] on IEEE Xplore and [16] on the ACM Digital Library, then record the confirmed DOIs.

### C3. Statements attributed to citations that the citations do not support — Medium [REC]

- **Where:** Manuscript §2, lines 83 and 87.
- **Problem.**
  - "MaskablePPO implementation from the Stable-Baselines3 ecosystem [12]": MaskablePPO is in `sb3-contrib`, which the JMLR paper does not describe.
  - "the `all-MiniLM-L6-v2` encoder belongs to this family [15]": this comes from the model card, not from the SBERT paper.
- **Recommended correction.** Add software citations (sb3-contrib documentation or repository; the sentence-transformers model card), or reword the sentences so that they are not attributed to [12] and [15].

### C4. Related work is thin on learned or RL-based traffic defences — Low [REC]

- **Where:** Manuscript §2.
- **Problem.** There is no cited work on RL-based or learned traffic-shaping defences, apart from adversarial perturbations [8].
- **Why it matters.** Reviewers may question how the work is positioned. The paper makes no novelty claim, so this is not an error.
- **Recommended correction.** Optionally add verified references on learned or RL traffic obfuscation. **Verify each before adding; do not add unverified citations.**

## 4. Figure and table issues

### T1. Figures numbered out of order of appearance — Medium [ERROR]

- **Where:** Manuscript §7.4–7.6.
- **Problem.** Figure 5a/5b appears (§7.4, lines 338–342) before Figure 4 (§7.6, line 422).
- **Why it matters.** Most venues require figures to be numbered in order of first appearance.
- **Recommended correction.** Renumber: the CC figures become Fig. 4a/4b and privacy vs overhead becomes Fig. 5. Alternatively, move Fig. 4 into §7.5. Update `figure_manifest.md` and the file names to match. This is formatting only; no figure content changes.

### T2. Table 2 caption incomplete — Medium [REC]

- **Where:** Manuscript §7.2, Table 2.
- **Problem.**
  - The overhead column comes from **Design T** (5 transformation seeds), while the macro-F1 columns come from Design M. The caption names only Design M.
  - For "original", the frozen CNN equals the adaptive CNN by construction. This is stated in Figure 3's caption, but not in Table 2's.
- **Recommended correction.** Extend the caption: "window byte overhead: Design T mean; for 'original', frozen = adaptive (same M2 models)".

### T3. Image links break in the `paper_assets` manuscript copy — Medium [ERROR, rendering]

- **Where:** `paper_assets/01_manuscript/cot_obfuscate_paper.md` (image links `figures/…`).
- **Problem.** `01_manuscript/` has no `figures/` folder, so the images do not render there (for example on GitHub). They do render in the original `07_Documentation/paper/` and in `07_paper_generation/build/cot_obfuscate_paper_with_figure_paths.md`.
- **Recommended correction.** Point readers to the build copy for viewing. If you decide to edit the manuscript, change the links to `../02_figures/final/…`, then re-run `generate_paper.py --split`.

### T4. Fig. 4 has an embedded title that duplicates the caption; Fig. 1 is a matplotlib schematic — Low [REC]

- **Where:** `02_figures/final/fig4_*`, `fig1_*`.
- **Recommended correction.** For the camera-ready version, remove in-figure titles (the captions carry the information), and consider redrawing Fig. 1 as a vector diagram. No data change.

## 5. Reproducibility gaps

### R1. Paper numbers cannot be verified from the public repository alone — High [GAP]

- **Where:** `06_reproducibility/data_handling.md`, `reproducibility.md`, and the manuscript's Reproducibility section.
- **Problem.**
  - All result files (`05_Experiments/results/`), processed data and checkpoints are git-ignored. Regenerating the processed data needs the **private device mapping** (`reproducibility.md` §"Private device mapping (required to run the pipeline)"; `05_Experiments/configs/private/`, ignored).
  - The committed `figure_data.json`, table CSVs and `statistical_results.md` contain the plotted and statistical values, but not the underlying per-episode data.
- **Why it matters.** External readers or reviewers cannot reproduce or audit the results.
- **Recommended correction.** Decide on an artefact-release policy, then do one of the following:
  - publish the analysis-level results (analysis JSON, attack results, metrics) to an archival service, provided licence and privacy checks pass;
  - document exactly how a third party can rebuild the private mapping from public PingPong metadata (`reproducibility.md` already describes a bootstrap; link it from the paper);
  - state the limitation explicitly in the paper's Reproducibility section.

### R2. One quoted number has no archived result file — Medium [GAP]

- **Where:** Manuscript §7.7 (template-text between-profile cosine 0.968–0.995).
- **Problem.** The value exists only in `llm_cc_ppo_v2_stage0_audit.md` (a read-only analysis). This is already flagged in `claim_to_evidence_mapping.md`.
- **Recommended correction.** Either cite the audit document as its source in the paper, or archive the computation as a result file. Re-running is a lightweight MiniLM encoding of 9 template texts with no test data, but it needs approval as a new computation.

### R3. Paper-generation scripts depend on git-ignored results — Medium [REC]

- **Where:** `07_paper_generation/make_paper_figures.py`, `make_paper_tables.py`.
- **Problem.** On a fresh clone the scripts fail because they read `05_Experiments/results/`. The committed outputs (figures, CSVs) are present.
- **Recommended correction.** State in `paper_assets/README.md` that regeneration needs the archived results, and that the committed outputs are the reference. Optionally add a fallback that reads the committed `figure_data.json`.

### R4. The manuscript's Reproducibility section points to a branch and an old path — Low [ERROR]

- **Where:** Manuscript, "Reproducibility" section.
- **Problem.**
  - It says "branch `feature/llm-cc-ppo-v2`", but the work is now on `main` (`f6c51bd`).
  - It names `07_Documentation/paper/make_paper_figures.py` and `figures/figure_data.json`, while the paper-assets equivalents are in `paper_assets/07_paper_generation/` and `02_figures/source/`.
- **Recommended correction.** Point to `main` (or a release tag) and the `paper_assets` paths.

## 6. Formatting and submission readiness

### P1. Venue, template, author block and front matter missing — High (submission blocker) [GAP]

- **Where:** Manuscript front matter; `08_submission/formatting_guidelines.md`; `author_information.md`.
- **Problem.** The manuscript has none of the following:
  - author names or affiliations;
  - keywords;
  - acknowledgements;
  - data or code availability statements;
  - an AI-assistance statement, if required.

  The venue and template are not chosen.
- **Recommended correction.** Choose the venue, fill in `author_information.md`, then add the front matter and back matter in the template. Do this without changing scientific content.

### P2. Abstract length — Medium [REC]

- **Where:** Manuscript, Abstract (342 words).
- **Problem.** Typical limits are 150–250 words.
- **Recommended correction.** Shorten while keeping:
  - the adaptive-attacker finding;
  - the bounded P4 result, with its Wemo and no-superiority caveats;
  - the LLM negative result;
  - "simulation, no formal guarantee".

### P3. No conversion to submission format yet — Low [GAP]

- **Problem.** The paper exists only in Markdown; pandoc is not installed.
- **Recommended correction.** Convert once the template is known, from `build/cot_obfuscate_paper_with_figure_paths.md`, then repeat the table cross-check on the converted document.

### P4. Section files end with a blank line (git whitespace check) — Low [by design]

- **Problem.** The 8 section files end with a blank line, which git's whitespace check flags.
- **Why it is kept.** It is needed so the sections reassemble byte-identically. No action needed. Do not "fix" it, or the reassembly check will fail.

### P5. Submission checklist items still open — Low [GAP]

- **Where:** `08_submission/final_submission_checklist.md`.
- **Problem.** These open items remain: C1, C2, C3, R2, P1, and independent annotation of the context labels.
- **Recommended correction.** Work through them in the priority order of this report.

## 7. Verified as correct (no action)

- **Tables 1–6:** every printed number equals the archived value at its printed precision (`make_paper_tables.py`: all OK).
- **Figures:** all 7 figures are present (PNG 300 DPI + PDF). The plotted values of Figs. 2, 3 and 6 are identical to the original figure data.
- **Manuscript copy:** the copy in `paper_assets` is byte-identical to the original, and the 9 sections reassemble exactly.
- **Citations:** numbering [1]–[18] is continuous and all are cited.
- **Data handling:** the statement is exact and consistent across the manuscript and `data_handling.md`. M3/M4 used test data; from M5 onwards test portions were read from disk but never used, transformed or evaluated.
- **Negative findings present:**
  - M4 adaptive recovery; M5 NO-GO; M6;
  - CC criteria 3 and 7; the CC LLM rule;
  - v2 S2 and E7; S1 fragility;
  - adaptive-RF secondary comparisons not significant.
- **Wording:** no claim of LLM superiority, of P4 being better than P3 or the heuristic, or of a formal privacy guarantee.
- **Evidence map:** the P1 overspend count (20,148) matches `analysis_stage2.json`.

## 8. Suggested order of work

| Step | Items |
|---|---|
| 1 | **S2, S3, T1, R4** (confirmed text errors). Edit the manuscript, then run `generate_paper.py --split` and `make_paper_tables.py` |
| 2 | **S1, S4, S5, T2** (one or two sentences each, no new analysis) |
| 3 | **C1, C2, C3** (bibliography) |
| 4 | **R1, R2, R3** (release and reproducibility decisions) |
| 5 | **P1, P2, P3** (venue formatting) |

## 9. Correction status (updated 2026-11-29, after validation)

**Summary-table correction.** The High row originally listed "F1" and a count of 6. No item F1 exists in the body (figure and table items are numbered T1–T4); it was a summary-table typo, not an omitted finding. The High count is 5 and the total is 23 (5 High, 11 Medium, 7 Low).

| Item | Status | What changed |
|---|---|---|
| S2 | **Fixed** (Phase 1) | §7.6 names and defines the M4 test-split window byte overhead and the adaptive-RF validation-split session byte-overhead ratio separately, and states that they are not directly comparable; the abstract and conclusion say "session byte overhead" |
| S3 | **Fixed** (Phase 1) | §4.2: "five attacker roles" |
| T1 | **Fixed** (Phase 1) | Figures renumbered 1, 2, 3, 4a, 4b, 5, 6 in order of appearance, with files, scripts, manifest and evidence mapping updated |
| R4 | **Fixed** (Phase 1) | Reproducibility section points to `main` and the `paper_assets` paths |
| S1 | **Addressed by disclosure** (Phase 2) | §7.5 "CI scope" paragraph and §9 bullet: deterministic baseline, fixed RF seed 42, CI = policy-replicate variation only, no robustness claim. The optional RF-seed sensitivity run was **not** done |
| S4 | **Addressed** (Phase 2) | Table 4 caption and §9 note that d_z from three seeds is unstable |
| S5 | **Addressed** (Phase 2) | §2 and §9: Holm only within each study's secondary family; no correction across studies |
| T2 | **Addressed** (Phase 2) | Table 2 caption: Design M macro-F1, Design T overhead, frozen = adaptive for "original" by construction |
| C1 | **Fixed** (Phase 3, 2026-11-30) | [1] is titled "Packet-Level Signatures for Smart Home Devices" (NDSS 2020; DOI 10.14722/ndss.2020.24097, Internet Society Crossref record); arXiv:1907.11797 is listed as a separate technical report |
| C2 | **Fixed** (Phase 3) | [3] DOI 10.1109/TMC.2018.2866249 added; [16] DOI 10.1145/3571730 confirmed, with the full author list. Source: publisher-deposited Crossref records, **not** direct IEEE Xplore or ACM Digital Library checks |
| C3 | **Fixed** (Phase 3) | MaskablePPO is cited [11, 12]: the implementation is in `sb3-contrib` 2.8.0, [11] supports the method, and [12] is the SB3 paper the maintainers ask users to cite (repository `CITATION.bib`). The `all-MiniLM-L6-v2` description is cited to its official model card [19]; [15] supports only the Sentence-BERT sentence |
| C4 | **Addressed** (Phase 3) | New §2 paragraph with [20] Amoeba and [21] KimeraPAD (RL-based), [22] Mockingbird (adversarial traces, not RL) and [23] PrivacyGuard (smart-home IoT; GAN/LSTM). It states that only [20] and [21] use RL, and that no experimental comparison was made. All entries were checked against Crossref |

**Validation:**
- The split and reassembly are identical.
- 7/7 figure links resolve, and Tables 1–7 are OK.
- Table data, `table_check.json` and `statistical_results.md` are unchanged.
- PNGs are byte-identical.
- The two manuscript copies are synchronized.
- 421 tests pass.

Details are in `implementation_log.md`.

**Phase 4 items (2026-11-30):**

| Item | Status | What changed |
|---|---|---|
| R1 | **Addressed by manuscript statement** (Phase 4, 2026-11-30) | The manuscript section is now "Reproducibility and data availability", worded by the owner. It documents the dataset and mapping restrictions: the PingPong AUA prevents sharing, so raw captures, processed or shaped windows, trained models and the device mapping are not redistributed, and the mapping is rebuilt with the official scripts. **No aggregate analysis outputs were released**; they are retained by the authors and are not in the public repository. Phase 4 audit: no tracked file contains a real device MAC; result text files contain no MAC, IP, local path or capture name; `.npz` and `.joblib` files are dataset-derived and stay private |
| R2 | **Addressed** (Phase 4) | §7.7 now uses the archived v2 E4-T (template-only) between-profile cosine, 0.846–0.981 with mean 0.918, from `metrics.json` → `representation.E4T_template_only_384.between_profile_cosine` (0.8463 / 0.9810 / 0.9182). The outdated, unarchived v1 value (0.968–0.995) was removed from the manuscript; it is preserved only as a historical result in `llm_cc_ppo_v2_stage0_audit.md` (and mentioned as superseded in the evidence-mapping note). The evidence-mapping row is now ✔ archived |
| R3a | **Addressed** (Phase 4) | A "What a fresh clone can and cannot regenerate" section in `paper_assets/README.md` lists each generation script's inputs, the committed authoritative outputs, and the fact that full reruns need the dataset, mapping and compute. The same table is in both `reproducibility.md` copies. The manuscript's "Reproducibility and data availability" section points to `paper_assets/README.md`, which now contains it |
| R3b | **Not implemented** (owner decision) | Rebuilding tables and figures from released results was not implemented: the aggregate analysis files remain private and are not released |
| R3c | **Deferred** | No plotted values were added to `figure_data.json`. Figs 4a, 4b and 5 still have source paths only |
| T3 | **Addressed** (Phase 4) | Seven final PNGs are present in `01_manuscript/figures/`, all byte-identical to their counterparts in `02_figures/final/`, so the manuscript and section-file image links resolve. The README distinguishes the build copies: `cot_obfuscate_paper_assembled.md` is a byte-for-byte verification artifact whose `figures/` paths intentionally do not resolve from `build/`; `cot_obfuscate_paper_with_figure_paths.md` is the render-ready copy, and its 7 links resolve. `generate_paper.py` is unchanged, and there is no `build/figures/` |
| T4 | **Open**: camera-ready recommendations outstanding until the target venue and template are selected | Recommendations from the Phase 4 audit are preserved and not yet applied: (1) **Type 3 fonts**: all 7 PDFs embed Type 3; use TrueType (`pdf.fonttype = 42`) for IEEE PDF eXpress / ACM; (2) **sizing and readability**: native widths are 6.4–11 in, so redraw at column width (3.5 or 7.16 in) with text of at least 7 pt; Fig. 5 shrinks to 65 % at 7.16 in; (3) remove in-figure titles that repeat captions (Figs 2, 4a, 4b, 5); (4) **Fig. 1**: replace with a vector diagram (crossing arrows, overlapping inline label); (5) **legends and panel layout**: Fig. 3 legends overlap bars; separate the criterion-7 row in Fig. 4a and use a true minus sign; add "budget" to the Fig. 4b legend and separate overlapping markers; state or align the per-panel x ranges in Fig. 5; fix the Fig. 6 gate-label overlap and the category-name case; (6) the P4 orange vs heuristic amber pair is hard to tell apart under colour blindness (Figs 3b, 4b, 5) |

**Phase 3 validation (2026-11-30):**
- The split and reassembly are identical.
- Citations [1]–[23] are each cited in the text, listed in the manuscript and present in `references.md`.
- Tables 1–7 are OK.
- Figures, table files, statistics and archived results are unchanged.
- Both manuscript copies and both reference copies are synchronized.
- All 33 citation-mapping rows point at lines that contain their citations.

**Phase 4 R1 validation (2026-11-30):**
- The split and reassembly are identical.
- Citations [1]–[23] are all used, and Tables 1–7 are OK.
- Figure, table and statistics files are byte-identical.
- Both manuscript copies are synchronized.

**Phase 4 final validation (2026-11-30, before commit):**
- **Manuscripts:** both copies are byte-identical; the split and reassembly are byte-identical; the assembled build copy equals the manuscript byte for byte.
- **Citations:** [1]–[23] are consistent across the text, the manuscript list and `references.md`.
- **Tables and figures:** Tables 1–7 pass. Figure, table, statistics and snapshot files are unchanged from the validated Phase 4 state.
- **Image links:** all expected links resolve: both manuscripts, the section files and the render-ready build copy. The 7 copied PNGs are byte-identical.
- **Snapshot incident:** on 2026-11-30 at 01:21:47, the files in `07_Documentation/paper/figures/` were found regenerated. The PNGs were written with Matplotlib 3.10.8; the project `.venv` has 3.10.0. The cause was not established. The committed bytes of the four affected PNGs and the intended Phase 1 key order of `figure_data.json` were restored and verified against the Phase 4 start hashes.
- **Privacy:** no dataset, model, checkpoint, experiment output, private file or aggregate analysis file was released.

**Still open:** S6 (optional), T4 (camera-ready, pending venue and template), R3c (deferred), R3b (not implemented by decision), P1–P5 (venue, front matter, abstract length, conversion, checklist).
