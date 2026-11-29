# CoT-Obfuscate: An Empirical Study of Context-Aware Reinforcement Learning for Budget-Constrained IoT Traffic Fingerprint Obfuscation

*B.Tech Project report. Draft, 2026-11-29.*

All results are from simulation on the PingPong IoT dataset. Every number is traceable to an archived run listed in `evidence_inventory_and_claim_audit.md`.

---

## Abstract

Smart-home devices can be identified from the size and timing of their encrypted traffic. We study whether a reinforcement-learning (RL) traffic shaper can reduce such fingerprinting under a hard bandwidth budget, and whether operator context, given either as a structured vector or as a description from a small language model, helps it.

**Setup.** On the PingPong dataset (17 local captures, 13 devices) we:
1. establish Random Forest (RF) and 1D-CNN attacker baselines;
2. evaluate padding, timing-jitter and dummy-packet defences against frozen and adaptive attackers;
3. train Proximal Policy Optimization (PPO) shapers against a cross-fitted RF reward proxy;
4. build a context-conditioned MaskablePPO with a causal budget safety layer (CC-PPO);
5. test TinyLlama-1.1B/MiniLM operator context, including a grounded, deterministically validated variant;
6. evaluate the CC-PPO policies against an RF attacker retrained on their shaped traffic.

The main confirmatory experiments were pre-registered.

**Findings.**
- **Fixed defences.** They lower frozen-attacker accuracy substantially. Attackers retrained on shaped traffic recover most of it: within-session event macro-F1 with medium-rate dummies is 0.466 for the frozen CNN against 0.923 for the adaptive CNN.
- **Safety layer.** It kept every guarded policy at zero budget overspend.
- **Structured context.** It raised CC-PPO return against the frozen proxy (P4 − P3 = +0.0119, 95 % CI [+0.0030, +0.0208], 3 seeds). The gain was not robust to a proxy refit, and two of seven pre-registered success criteria failed.
- **Adaptive RF.** On validation event windows, the structured-context policy lowered device-identification macro-F1 from 0.995 to 0.945 (−0.050, CI [−0.064, −0.035]) at 89 B/s (38 %) session byte overhead. This reduction is almost entirely confusion between two same-vendor plugs. It is not significantly larger than that of a budget-aware heuristic, the feature-only PPO, or the LLM-context PPO.
- **LLM context.** It did not help. Grounded and validated TinyLlama context identified the operator profile in only 38.9 % of held-out cases (pre-registered gate: 90 %). For free-text configuration extraction, TinyLlama was outperformed by a keyword baseline.

We report these negative results in full, and make no claim of a formal privacy guarantee or of physical deployment.

---

