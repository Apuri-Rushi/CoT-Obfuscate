# Final submission checklist

## Content integrity

- [ ] `python 07_paper_generation/generate_paper.py --check-only` reports "identical: True". If sections were edited, the full manuscript was updated deliberately and the change log below was filled in.
- [ ] `make_paper_tables.py` reports all 7 tables OK.
- [ ] `make_paper_figures.py` reports that the plotted values are identical.
- [ ] Every quantitative claim appears in `05_evidence/claim_to_evidence_mapping.md`.
- [ ] Negative findings and failed gates are still present:
  - [ ] M4 adaptive recovery
  - [ ] M5 NO-GO
  - [ ] M6
  - [ ] CC criteria 3 and 7
  - [ ] CC LLM rule
  - [ ] v2 S2 and E7
  - [ ] S1 fragility
  - [ ] adaptive-RF secondary comparisons
- [ ] No claim that LLM context improves privacy, that P4 beats P3 or the heuristic, or that macro-F1 is a formal privacy guarantee.
- [ ] The data-handling sentence is exact: M3/M4 used test; from M5 on, test portions were read from disk but never used.
- [ ] The abstract matches the conclusion.

## References

- [ ] Decide on the proposed title correction for [1] (`04_references/citation_audit.md`, note 1).
- [ ] Add the IEEE DOI for [3] if available; confirm the DOI for [16] on the ACM Digital Library.
- [ ] Add software citations (sb3-contrib, the sentence-transformers model card) if the venue requires them.
- [ ] Numbering is still [1]–[18], all cited.

## Figures and tables

- [ ] 7 figures present (PNG 300 DPI + PDF); captions with units.
- [ ] 7 tables present; captions state the split (test or validation) and the attacker type.

## Open items recorded during asset preparation

- [ ] The template-text cosine 0.968–0.995 (§7.7) is sourced from the Stage 0 audit document only. Archive it as a result file, or cite the audit.
- [ ] Context-output labels are single-annotator author labels; independent annotation is not done (stated as a limitation).
- [ ] Author information: `author_information.md` placeholders.
- [ ] Venue formatting: `formatting_guidelines.md`.

## Repository

- [ ] Nothing in `paper_assets/` contains raw data, checkpoints, models or secrets.
- [ ] The commit (if and when approved by the owner) stages only documentation, scripts and figures.

## Change log (edits after 2026-11-29)

| Date | File | Change | Reason | Numbers affected? |
|---|---|---|---|---|
| | | | | |
