## 10. Conclusion and future work

**Fixed obfuscation.** On PingPong, fixed obfuscation looks strong against frozen classifiers but weak against attackers retrained on shaped traffic.

**RL shaping.**
- A context-conditioned, budget-safe PPO **can** use structured operator context and keeps every guarded run within budget.
- Its proxy gains did not survive a refitted proxy.
- Against an adaptive RF, its only significant effect is a 5-point macro-F1 reduction that comes almost entirely from two same-vendor plugs, at 38 % byte overhead. That is not better than a simple heuristic.

**LLM context.** Small-LLM context did not help, even with grounding and deterministic validation. It was less separable than a 7-d vector, and a keyword baseline outperformed it at free-text extraction.

**Overall.** The evidence supports caution. In this setting RL and LLM context did not outperform simple, budgeted shaping, and adaptive evaluation is essential.

**Future work:**
- An adaptive CNN or sequence attacker against the PPO policies.
- RF model-seed replication.
- A single, separately approved test-split confirmation.
- Independent annotation of the context outputs.
- Constrained-choice decoding or larger instruction-tuned models.
- Adversarial training against attackers refitted every round.
- Further datasets (UNSW-IoTraffic, Deakin).
- A physical testbed.

---

## Reproducibility

- Code, configurations and pre-registrations are in the repository (branch `feature/llm-cc-ppo-v2`).
- Run commands and seeds: `07_Documentation/reproducibility.md`.
- Archived outputs: `05_Experiments/results/` (git-ignored).
- Figures: `07_Documentation/paper/make_paper_figures.py`, which reads archived results only; plotted values are in `figures/figure_data.json`.
- Every number above is traced in `evidence_inventory_and_claim_audit.md`.

## References

See `references.md`. Each entry was verified against a publisher, proceedings or arXiv record, and DOIs are given where confirmed.

1. Trimananda et al., NDSS 2020.
2. Miettinen et al., ICDCS 2017.
3. Sivanathan et al., IEEE TMC 2019.
4. Apthorpe et al., PoPETs 2019.
5. Dyer et al., IEEE S&P 2012.
6. Juárez et al., ESORICS 2016.
7. Sirinam et al., ACM CCS 2018.
8. Nasr et al., USENIX Security 2021.
9. Breiman, Machine Learning 2001.
10. Schulman et al., arXiv 2017.
11. Huang & Ontañón, FLAIRS 2022.
12. Raffin et al., JMLR 2021.
13. Zhang et al., arXiv 2024.
14. Wang et al., NeurIPS 2020.
15. Reimers & Gurevych, EMNLP-IJCNLP 2019.
16. Ji et al., ACM CSUR 2023.
17. Lewis et al., NeurIPS 2020.
18. Holm, Scandinavian Journal of Statistics 1979.
