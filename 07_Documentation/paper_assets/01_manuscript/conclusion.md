## 10. Conclusion and future work

**Fixed obfuscation.** On PingPong, fixed obfuscation looks strong against frozen classifiers but weak against attackers retrained on shaped traffic.

**RL shaping.**
- A context-conditioned, budget-safe PPO **can** use structured operator context and keeps every guarded run within budget.
- Its proxy gains did not survive a refitted proxy.
- Against an adaptive RF, its only significant effect is a 5-point macro-F1 reduction that comes almost entirely from two same-vendor plugs, at 38 % session byte overhead. That is not better than a simple heuristic.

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

## Reproducibility and data availability

- **Data.** The PingPong dataset [1] is available from its authors under an Acceptable Use Agreement whose terms do not allow us to share it. We therefore do not redistribute raw captures, processed or shaped windows, trained models or the device-address mapping. The mapping is rebuilt from the dataset with the official PingPong scripts (`07_Documentation/reproducibility.md`, "Private device mapping").
- **Code.** Code, configurations, pre-registrations and seeds are in the repository (branch `main`). Run commands: `07_Documentation/reproducibility.md`.
- **Evidence.** Aggregate analysis outputs are retained by the authors and are not included in the public repository. Their availability to other researchers is subject to the dataset's use agreement and applicable permissions.
- **Figures and tables.** Committed figures, table Markdown and CSV files are provided in `07_Documentation/paper_assets/`. The paper-generation scripts in `07_Documentation/paper_assets/07_paper_generation/` require archived experiment results to regenerate all outputs. See `paper_assets/README.md` for details.
- **Traceability.** Every reported number is traced in `07_Documentation/paper_assets/05_evidence/evidence_inventory_and_claim_audit.md`.
- **Scope.** All results come from simulation on recorded traffic; nothing was deployed on a physical network.

## References

See `references.md`. Each entry was verified against a publisher, proceedings, arXiv or official software record, and DOIs are given where confirmed.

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
19. sentence-transformers, all-MiniLM-L6-v2 model card (Hugging Face).
20. Liu et al., Proc. ACM Netw. (CoNEXT) 2023.
21. Jiang et al., IEEE TNSM 2024.
22. Rahman et al., IEEE TIFS 2021.
23. Yu et al., ACM TOIT 2024.
