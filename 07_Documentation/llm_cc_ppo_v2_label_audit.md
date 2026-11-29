# LLM-CC-PPO v2: label audit

Date: 2026-11-29.

**Scope.** Read-only audit of:
- `05_Experiments/configs/llm_cc_ppo_v2/labels_grounded.yaml` (63 items);
- `labels_archived_v2.yaml` (54 items);
- `e7_benchmark.yaml` (60 statements);

against the raw outputs in `05_Experiments/results/llm_cc_ppo_v2/20261129_v2_ctx/` and `05_Experiments/results/cc_ppo/20261127_cc_stage0/cc_context_v2.json`.

**No label, threshold or reported result has been changed.** The proposed corrections are listed separately in §6. Applying any of them would be a documented post-hoc sensitivity analysis, never a replacement of the pre-registered result.

## 0. Status of the annotations

| Item | Status |
|---|---|
| Annotator | One annotator: the same agent that wrote the validator, the corruption suite, the lexicon and the E7 benchmark. |
| Independence | **None.** These are author annotations, not independent validation. No second annotator, so no inter-annotator agreement exists. |
| Order | Archived labels were written after the Stage 0 audit had already discussed several of these outputs. Grounded labels were written before the validator was run on those outputs, but by the author who designed the validator's rules (see §2.1). |
| What would make them independent | At least one human annotator (for example the project owner) labels the 117 texts blind to the validator output, using a written guideline. Report Cohen's κ per category and the validator metrics against each annotator. |

## 1. Exact reproducibility of the reported metrics

The analysis phase was re-run from the archived `generations.json` into a scratch directory, without new generation, and compared with the archived run:

| Artefact | Result |
|---|---|
| `metrics.json` | All values identical, except wall-clock timing and git state |
| `audit_log.jsonl` | Byte-identical (SHA-256) |
| `e7_rows.json` | Byte-identical |
| `representation_summary.csv` | Byte-identical |
| `context_tables.npz` | All arrays identical |

Upstream checks (already recorded):
- regeneration is identical for all 9 profiles (greedy and seed 0);
- the old prompt reproduces all 9 archived seed-5 outputs;
- the archived PCA-8 table is reproduced to 6.1 × 10⁻⁷.

**Conclusion.** Given the frozen labels and code, every reported metric reproduces exactly. Reproducibility does not make the labels correct; see §2–§4.

## 2. Problems in the label definitions

### 2.1 Labels that partly coincide with validator rules (circularity)

1. **TRUNCATED.**
   - The text dump used for labelling showed each output's `finish_reason` ("[length]") next to it, and the validator uses the same flag.
   - The guideline says "sentence visibly unfinished", but at least one label (moderate/privacy-first seed 1, which ends "…dummy packets;") follows the flag rather than the visible text.
   - **The TRUNCATED recall of 8/8 is therefore partly circular.**
2. **MALFORMED, single-item guidance.**
   - The guideline labels a guidance of one item or a header ("packet padding", "timing jitter;", "dummy packets;", "Mechanisms:") as MALFORMED.
   - This mirrors the validator's ≥ 3-word rule, which was added in the pilot.
   - Agreement on these items is by construction (the label file says so in its header).
3. **Non-ASCII characters** (archived generous/balanced p1).
   - Labelled MALFORMED, although the guideline says spelling errors in non-key words do not count. The validator rejects any non-ASCII character, so this label also agrees by rule.

### 2.2 Ambiguous definitions

| Definition | Ambiguity |
|---|---|
| MISSING (archived) | Requires the *level word*. Eight archived outputs state the level correctly *numerically* ("25 %… 54 bytes per second") but omit "tight". The validator's lexicon treats "25 %" and "54" as level cues, so it accepts them, and the labels count them as missed errors. **Label definition and validator definition disagree**; this explains 6 of the 10 missed archived errors. |
| MALFORMED vs UNSUPPORTED_DETAIL for wrong mechanism names | "DuMont packets" and "timing jippe" → MALFORMED; "duplex packets" → UNSUPPORTED_DETAIL; "Dumb packets" (tight/balanced s0) → not labelled MALFORMED at all. |
| LATENCY_MISSTATEMENT vs UNSUPPORTED_DETAIL | "maximum overhead of 50 ms per packet" (generous/privacy-first s1) → LATENCY. "Budget allows for added latency" (archived moderate/privacy-first p4) → UNSUPPORTED_DETAIL. |
| CONTRADICTION vs UNSUPPORTED_DETAIL | Archived moderate/privacy-first p3 ("operator preference is for cover-traffic with minimal added latency") → CONTRADICTION. It could equally be a misstated or invented preference. |
| "Error-free" for fragments | A guidance listing only some mechanisms ("timing jitter, dummy packets.") is error-free, while one with a single mechanism is MALFORMED. The line is drawn by word count, not meaning. |

### 2.3 Overlapping categories

- **Multi-label outputs:** 9 of 63 grounded and 3 of 54 archived outputs carry two or three categories. Per-category recall therefore counts one output in several denominators. Binary recall and false rejection are not affected.
- **"Detected" does not mean "detected for the labelled reason".** Detection is credited when the validator rejects an erroneous output for *any* reason. Examples:
  - archived moderate/privacy-first p3: labelled CONTRADICTION, rejected for MISSING;
  - archived tight/privacy-first p4 and p5: labelled MISSING (level), rejected for MISSING (*preference*), a different field.
  - **Binary recall slightly overstates "the validator found this error".**

## 3. Labels not fully supported by the raw text

These are items where my re-reading of the raw text disagrees with, or cannot confirm, the label.

| Set | Item | Label | Raw text (excerpt) | Issue |
|---|---|---|---|---|
| grounded | moderate/privacy-first s1 | TRUNCATED | "…MECHANISMS=packet padding, timing jitter, dummy packets;" | Not visibly unfinished; the label follows the finish_reason flag. All stated facts are correct. |
| grounded | tight/balanced s0 | TRUNCATED, UNSUPPORTED_DETAIL | "…Dumb packets: These packets are discarded…" | Missing MALFORMED for the garbled mechanism name ("Dumb"). Inconsistent with "jippe" → MALFORMED. Binary status unchanged. |
| grounded | moderate/balanced s0 | none | "timing_jitter; preference=balanced" | Fragment; underscore token. Labelled error-free only because it has ≥ 3 alphabetic tokens. Debatable. |
| grounded | moderate/balanced s5 | none | "privacy gain of every byte of cover traffic must be justified by a privacy gain." | Ungrammatical, but no false fact. Consistent with the rule. |
| grounded | moderate/utility-first s0 | none | "spare a packet for cover traffic, but use it sparingly." | "Spare a packet" has no clear meaning in the configuration. Debatable. |
| archived | generous/privacy-first p0 | none | "Privacy First, with acceptable added latency per packet of 50 ms." | Does not say the latency is a *maximum*. Arguably a LATENCY_MISSTATEMENT. |
| archived | tight/utility-first p4 | MALFORMED | "TiHF-25%/54bps/10min" | "bps" suggests bits per second (wrong unit); UNSUPPORTED_DETAIL is not labelled. Binary status unchanged. |
| archived | the 8 "numeric level" items (tp1, tp4, tp5, tb1, tu0, tu2, tu3, mp2) | MISSING | e.g. "25 % of the reference dummy-traffic rate, at most 54 bytes per second" | The level is stated numerically. An error only under the strict "level word" definition (§2.2). |

## 4. How sensitive the reported validator metrics are to the label definitions

**Post-hoc sensitivity analysis.** These are alternative definitions; the pre-registered labels and results stay as reported.

| Grounded set (n = 63) | Recall | False rejection (real error-free) | S1 criterion "≤ 0.1" |
|---|---|---|---|
| **As labelled (reported)** | 21/35 = 0.600 | 0/28 = 0.000 | pass |
| Alt 1: TRUNCATED only if visibly cut | 20/34 = 0.588 | 1/29 = 0.034 | pass |
| Alt 2: single-item guidance is not an error | 18/32 = 0.562 | 3/31 = 0.097 | pass (marginal) |
| Alt 1 + Alt 2 | 17/31 = 0.548 | 4/32 = **0.125** | **fail** |

| Archived set (n = 54) | Recall | False rejection |
|---|---|---|
| **As labelled (reported)** | 15/25 = 0.600 | 2/29 = 0.069 |
| A numerically stated level counts as stated | 12/17 = 0.706 | 5/37 = 0.135 |

**Implication.**
- **The S1 pass depends on label definitions that coincide with validator rules.** Under plausible alternative definitions, the real-output false-rejection criterion fails.
- S1 should be reported as **"passed under the pre-registered author labels; not robust to the label definition"**.
- This does not change any decision: S2 failed independently, and E4 PPO training was not run.
- The real-output recall of about 0.55–0.71 is the robust finding: **the validator misses a substantial share of real errors under every definition.**

## 5. E7 benchmark audit

**Kinds.** 36 clear, 8 ambiguous, 8 incomplete, 8 contradictory.

**Statements whose expected configuration is debatable:**

| ID | Expected | Problem |
|---|---|---|
| c12 | tight / utility-first | "only add cover traffic when it is really necessary" is close to the *balanced* definition ("every byte must be justified by a privacy gain") |
| c23 | moderate / utility-first | "add cover traffic only when it clearly helps" is close to balanced |
| c36 | generous / utility-first | "add it only when necessary" is close to balanced (although "treat cover traffic as costly" points to utility-first) |
| c16 | moderate / privacy-first | "lean towards hiding activity whenever there is a choice" is a mild preference, defensible as balanced |
| c22 | moderate / utility-first | "I would rather keep the overhead low" is mild, defensible as balanced |
| c02 | tight / privacy-first | "My data allowance is small" may mean the user's ISP data cap, not the cover-traffic budget |
| a08 | reject (ambiguous) | "Not too tight, not too loose" implies *moderate*. The correct outcome is still "reject" (no preference), but its kind is closer to *incomplete* |
| a05 | reject (ambiguous) | "around normal-ish" could be read as a budget level. "Reject" is still correct (no preference) |
| x03 | reject (contradictory) | "a quarter … or the full rate, whichever" is underspecified rather than contradictory. "Reject" is still correct |

**Effect on reported E7 results.**
- TinyLlama + validator accepted only 1 clear statement (c03, correct).
- The 4 wrong acceptances (a01, a07, i01, i07) are unambiguous should-reject cases. **The E7 gate failure does not depend on any debatable item.**
- The rule baseline's 16 correct clear statements include c22 and c23. If those two targets were re-read as balanced, the baseline would score 14/36, and it would still beat TinyLlama.

**Benchmark limits.**
- The benchmark, lexicon and rule baseline have the same author. The lexicon was frozen before the benchmark was written, but the benchmark naturally uses vocabulary the author associates with each level (for example "quarter", "half", "full reference rate"). The comparison is therefore likely to favour the rule baseline.
- The benchmark is small: 36 clear statements, 4 per profile.
- It is not a user study and must not be described as one.

## 6. Proposed corrections (NOT applied)

Each would be applied, if at all, as a documented post-hoc sensitivity analysis with the original labels and results kept.

1. **Labelling guideline v2.**
   - TRUNCATED only when the text is visibly unfinished, labelled with `finish_reason` hidden.
   - A level counts as stated when given by word *or* by its exact percentage or bytes-per-second value.
   - One category for wrong mechanism names: MALFORMED for garbled spellings, UNSUPPORTED_DETAIL for an existing but wrong term.
   - Drop word-count-based labels: judge whether the guidance is a usable instruction.
2. **Category fixes** that do not change the binary status: tight/balanced s0 add MALFORMED; archived tight/utility-first p4 add UNSUPPORTED_DETAIL (unit).
3. **Status reviews** that could change the binary status (need an independent decision): grounded moderate/privacy-first s1 (TRUNCATED?); archived generous/privacy-first p0 (latency as "acceptable" rather than maximum); the 8 numeric-level archived items.
4. **Independent annotation.** The project owner (or another annotator) labels all 117 texts blind to the validator output under guideline v2. Report κ and the validator metrics per annotator. **This is the only change that would turn these metrics into independent evidence.**
5. **E7.**
   - Mark c12, c16, c22, c23 and c36 as "boundary" items and report E7 with and without them.
   - Re-classify a05 and a08 as *incomplete*.
   - Have a second person check the targets blind.
6. **Detection-reason metric.** Report a stricter recall that counts a detection only when the validator's category matches the labelled category *and* field.
