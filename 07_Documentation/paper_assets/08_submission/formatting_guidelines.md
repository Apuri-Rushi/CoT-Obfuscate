# Formatting guidelines

**Target venue:** not yet chosen. Fill this in once the institute or venue template is known. Until then the manuscript stays in Markdown, and no Word, PDF or LaTeX conversion has been made.

## Venue requirements (fill in once known)

| Item | Requirement | Status |
|---|---|---|
| Template (LaTeX class / Word template) | TBD | — |
| Page or word limit | TBD | — |
| Citation style | The manuscript uses numeric [n]; keep the numbering in `04_references/references.md` | — |
| Figure format | PNG 300 DPI and PDF available in `02_figures/final/` | ready |
| Table format | Markdown + CSV in `03_tables/final/` | ready |
| Anonymisation (double-blind?) | TBD | — |
| Supplementary material / artefact | TBD (candidate: code, configs, pre-registrations; not raw data) | — |

## House rules for any conversion (all venues)

- **Do not change numbers, rounding, CIs, p-values or the citation numbering.** If a template forces different rounding, document the change in `03_tables/table_manifest.md`.
- **Keep the scope wording intact:**
  - every negative finding and failed gate;
  - "fingerprinting performance in simulation", never "privacy guarantee";
  - "adaptive RF" vs "frozen" vs "refitted proxy" vs "mixed";
  - validation vs test.
- **Captions:** keep each figure's units and source sentence.
- **Pandoc** (if available later), from the `07_paper_generation/build/` copy with resolved figure paths:

  ```
  pandoc cot_obfuscate_paper_with_figure_paths.md -o paper.docx
  ```

  Not run here, because pandoc is not part of the project environment.
