# CoT-Obfuscate Progress Tracker

## Infrastructure
- [x] Git repository initialized.
- [x] Project folder structure created.
- [x] .gitignore created.
- [x] CLAUDE.md created.
- [x] Initial Git commit (df862c8).

## Literature Research
- [ ] Consensus account configured.
- [ ] Literature collection created.
- [ ] Literature matrix prepared.
- [ ] Novelty matrix prepared.
- [ ] Verified bibliography prepared.

## AI Tools
- [ ] Claude Code verified.
- [ ] Claude Pro project configured.
- [ ] Prism workspace configured.

## Implementation
- [x] Initial dataset inspection (PingPong; 2026-11-18; 07_Documentation/dataset_report.md).
- [x] Initial traffic pipeline implemented (04_Implementation/traffic/; not committed yet).
- [x] Tests passed (67 passed after the freeze, 2026-11-18; 07_Documentation/experiment_log.md).
- [x] Dataset validation (Milestone 1 freeze, 2026-11-18):
  - [x] MAC verification against official PingPong scripts (14/17 verified, 3 unverified).
  - [x] Owner acceptance of the 14 verified MAC mappings (D14a); 3 stay unverified and excluded (D14b).
  - [x] Window 1 s + 30 s, sequence length 256 (D15, D16); dataset rebuilt.
  - [x] Packet sizes: no cap (D17); simulator padding max 1,514 B (D17b).
  - [x] Delay model retained temporarily with documented limitations (D18).
  - [x] Remote-phone captures added (separate holdout config, 6 captures / 5 devices).
  - [x] PingPong data-sharing agreement documented (dataset_report.md §1).
  - [ ] Open: blossom-sprinkler-mode event 87 responds at 31.6 s (outside the 30 s window; 1 of 1,700 events).
  - [ ] UNSW-IoTraffic: deferred until the PingPong baseline is reviewed (D19).
- [ ] Attacker baselines:
  - [x] Random Forest, device identification, within-session and remote-phone holdout (run 20261118_m1_rf).
  - [x] 1D-CNN — five seeds, within-session and remote-phone holdout (run 20261119_m2_cnn).
  - [ ] Optional Transformer.
  - [ ] IFTTT holdout (verified captures available, not yet configured).
- [ ] Traditional obfuscation:
  - [x] Replay redesign D27 (serialisation, latency bound, time-driven dummies) — 2026-11-26.
  - [x] Padding / jitter / dummy mechanisms, whole-trace transform, re-windowing (D26–D32).
  - [x] NON-ADAPTIVE evaluation vs frozen RF + 5-seed CNN (run 20261126_m3_obf; 247 tests passed).
  - [x] Adaptive attackers retrained on obfuscated traffic (RQ4; D34) — run 20261126_m4_adaptive.
  - [x] Five transformation seeds (Design T) and five model seeds (Design M); mean, sd, 95 % t-intervals (D35).
  - [x] Activity-aware dummy scheduler implemented (D36); validation-only selection (D37, run
        20261126_m4_actsel): no candidate met the overhead budget, so not evaluated on test data.
  - [x] Privacy–overhead tables and plots; Milestone 4 report (07_Documentation/milestone4_report.md); 270 tests passed.
  - [ ] Obfuscation that withstands adaptive attackers (open: current mechanisms do not).
- [ ] PPO implementation.
- [ ] TinyLlama integration.
- [ ] Full system integration.
- [ ] Ablation experiments.

## Manuscript
- [ ] Abstract.
- [ ] Introduction.
- [ ] Related Work.
- [ ] Threat Model.
- [ ] Proposed Solution.
- [ ] Implementation.
- [ ] Evaluation.
- [ ] Discussion.
- [ ] Conclusion.