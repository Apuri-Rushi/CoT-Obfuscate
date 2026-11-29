# Hypothesis outcomes

Sources: Table 7 of the manuscript (verbatim in `03_tables/final/table7.md`) and §2 of `evidence_inventory_and_claim_audit.md`. Every failed gate stays visible.

| # | Hypothesis / gate | Pre-registered? | Outcome | Key evidence |
|---|---|---|---|---|
| H1 | Fixed defences lower **frozen**-attacker accuracy (M3) | no (milestone) | **Supported** | dummy_medium: RF 97.5 → 63.3 % (test) |
| H2 | Fixed defences stay effective against **adaptive** attackers (M4) | no | **Not supported** | adaptive RF 92.0, adaptive CNN 92.3 (from 96.7 / 94.4) |
| H3 | Activity-aware dummies halve overhead at equal or better protection (M4) | rule stated in advance | **Not supported** | no candidate qualified |
| H4 | PPO beats its marginal-matched control (M5, Gate 4) | gate | **Not supported** (NO-GO) | within 1.5 SE |
| H5 | LLM context improves PPO (M6) | rule stated in advance | **Not supported** | +0.0130, CI [−0.0167, +0.0428] |
| CC-1 | Zero overspend | yes | Supported | 0 steps |
| CC-2 | No latency violations | yes | Supported | 0 |
| CC-3 | P4 > marginal(P4) (Holm) | yes | **Not supported** | Holm-adjusted p 0.069 |
| CC-4 | P4 − P3 CI > 0 (primary) | yes | Supported | [+0.0030, +0.0208] |
| CC-5 | Overhead ≤ budget | yes | Not discriminating | by construction |
| CC-6 | Same sign in all seeds | yes | Supported | 3/3 |
| CC-7 | Survives proxy refit | yes | **Not supported** | [−0.0055, +0.0089] |
| CC-LLM | P5 > P4 (Holm) | yes | **Not supported** | −0.0122 |
| V2-S1 | Validator gate | yes | Supported under author labels; **fragile** | 0.000 → 0.125 under alternative definitions |
| V2-S2 | E4 identification ≥ 0.9 | yes | **Not supported** | 0.389 |
| V2-E7 | Wrong-accept ≤ 0.05 | yes | **Not supported** | 0.067 |
| ARF-1 | P4 lowers adaptive-RF macro-F1 vs none (primary) | yes | Supported (narrow) | −0.050, CI [−0.064, −0.035]; Wemo ↔ Wemo |
| ARF-2 | P4 better than heuristic / P3 / P5 | yes (secondary) | **Not supported** | Holm-adjusted p 0.56 / 0.46 / 1.0 |
| ARF-3 | Effect on background windows / mixed RF / other profiles | yes (secondary) | **Not established** | Holm-adjusted p 1.0 / 0.090 / 0.46, 0.54 |
