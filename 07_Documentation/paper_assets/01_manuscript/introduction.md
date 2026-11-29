## 1. Introduction

Encrypted traffic still leaks metadata: packet sizes, directions and inter-arrival times. For smart-home devices, these leaks reveal which device is present and which event it is performing [1, 2, 3]. Shaping defences pad packets, delay them, or inject cover (dummy) traffic. A long line of work on traffic analysis shows, however, that defences which look effective against one classifier can fail against a retrained or differently designed one [5, 7].

This project asked whether **reinforcement learning** can learn a better shaping policy than fixed rules, under three constraints:
- a hard bandwidth budget;
- a latency bound;
- an operator's stated preference between privacy and overhead.

It also asked whether a **small language model** can supply that operator context usefully.

The project ran as a sequence of gated milestones:
- **M1–M2:** attacker baselines.
- **M3–M4:** fixed obfuscation against frozen and adaptive attackers.
- **M5:** PPO against an RF reward proxy.
- **M6:** LLM context.

These were followed by three pre-registered studies: CC-PPO, LLM-CC-PPO v2, and an adaptive-RF evaluation of the CC-PPO policies. Several gates failed. We treat those failures as results.

**Contributions** (each bounded by its evidence; see §8 for the outcome table):
1. A reproducible evaluation of fixed padding, jitter and dummy defences on PingPong, showing that **adaptive attackers recover most of the apparent protection** seen against frozen attackers (M3–M4).
2. A **causal budget safety layer** for RL shaping: an action mask plus an event-level guard. It produced zero overspend steps in every guarded run, whereas an unguarded PPO overspent on 20,148 steps.
3. A pre-registered, three-seed **CC-PPO** study. Structured operator context changes spending and raises proxy return. The gain did not survive a proxy refit.
4. A pre-registered **adaptive-RF evaluation** of the CC-PPO policies. It found a small, narrow reduction in device-identification macro-F1, with no evidence that PPO or context beats a simple heuristic.
5. A **negative result on small-LLM operator context**, with a deterministic, auditable validator whose recall on real errors was measured (0.60; 0.55–0.71 depending on the label definition) rather than assumed.

---

