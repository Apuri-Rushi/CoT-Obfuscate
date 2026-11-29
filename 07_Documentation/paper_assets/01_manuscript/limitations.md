## 9. Limitations and threats to validity

**Internal validity:**
- **Small samples.** Three PPO seeds (df = 2), and only one seed in M5–M6.
- **CI scope.** In the adaptive-RF study the RF seed was fixed at 42 and the no-shaping baseline is a single deterministic value, so comparisons against no shaping are effectively one-sample tests against 0.995. The CIs capture policy-replicate variation only, not attacker-training variance, and may be anti-conservative. Robustness to attacker-seed variation was not tested.
- **Proxy exploitation.** Rewards come from an RF proxy, which policies can exploit (CC criterion 7).
- **Authorship.** The context labels are single-annotator author annotations made by the validator's designer. The E7 benchmark and its keyword lexicon have the same author. The prompt and validator rules were developed on development seeds by the same author.

**Construct validity:**
- **Proxy is not privacy.** The privacy proxy and all attack metrics measure device-identification performance on summary features or sequences. They are not privacy guarantees.
- **Narrow reduction.** The only significant adaptive-RF reduction is confusion between two same-vendor plugs.

**External validity:**
- **One dataset.** PingPong only (17 local captures, 13 devices, unverified MACs for some captures); the within-session protocol for RL (remote holdout only in M1–M4).
- **Simulation only.** No physical deployment.
- **Models tested.** Only TinyLlama 1.1B and MiniLM. No adaptive CNN or sequence attacker was evaluated against the PPO policies.

**Statistical:**
- Windows are not independent and were never used as independent units.
- Cohen's d_z is estimated from three seeds and is therefore unstable; it should be read alongside the confidence intervals, not on its own.
- The validation blocks were reused across CC analyses, but no selection was made on them in the adaptive-RF study.
- Holm correction is applied only within each study's pre-registered secondary family (7 tests in CC-PPO, 9 in the adaptive-RF study). Primary tests are not adjusted, and there is no family-wise correction across the separate studies.
- 266 validation event windows (19–38 per class) make per-class F1 coarse.

**Data handling:**
- M3 and M4 used test data, as approved.
- From M5 onwards, test portions were read from disk but never used, transformed or evaluated.
- No final test evaluation of the RL policies was performed.

---

