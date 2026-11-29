# Milestone 5 — Gate 4 Report: PPO Pilot Training

Run `20261127_m5_pilot` (exit 0, 2,306 s), 2026-11-27. One budget, one PPO seed, three adversarial
rounds. **This is a pilot, not the experimental campaign.** Training blocks only: no validation or
test data were loaded, used for proxy fitting or evaluated. Accuracy, macro-F1 and the privacy term
are fingerprinting proxies, **not privacy guarantees**; simulation only.

Outputs (git-ignored):
- results: `05_Experiments/results/ppo_shaping/20261127_m5_pilot/` — `run_meta.json`, `pilot_summary.json`, `round_k/` (SB3 `progress.csv`, training episodes, evaluations, mismatch), `tables.md` (every table in full), `plots/`;
- checkpoints: `05_Experiments/checkpoints/ppo_shaping/20261127_m5_pilot/ppo_round{1,2,3}.zip` (SHA-256 in `pilot_summary.json`);
- log: `05_Experiments/logs/20261127_m5_pilot.log`.

## Recommendation: **NO-GO for the full Gate 5 campaign as currently configured**; GO for a short, approved Gate 4 extension (§9)

The pilot ran cleanly. No stop condition fired, the constraints held, reproducibility held, and the
continuous-operation mismatch stayed inside the Gate 3 noise range. **But it shows no evidence that
PPO learned to adapt to traffic in ~300k steps:**
- **Marginal-matched control:** a random policy with the same action mix, which ignores the traffic, earns the same reward.
- **Uniform random:** PPO earns slightly less than a uniform-random policy.
- **Budget-aware heuristic:** PPO earns far less than the simple heuristic.

Running the 3-budget × 3-seed grid now would most likely repeat this at about 9× the cost, without
separating "PPO cannot help here" from "PPO was under-trained". Section 9 lists the decisions that
should come first.

## 1. Frozen configuration

| Item | Value |
|---|---|
| Environment | 1,800 s episodes; 600 s rolling budget window; `policy_warmup_s = 0`; Δ = 1 s; 8 actions (D42); 28-value causal observation (D43); training blocks only |
| Reward | D44 weights unchanged (κ = 10, ε = 0.01, λ_L = 0.01, c_v = 1); R2 time-integrated budget penalty; privacy = proxy true-class probability reduction per window / N_w |
| Budget | **b = 0.5 × B_ref** = 107.8 B/s (pilot choice: the middle approved level) |
| Proxy | R3 union-trained (unshaped + uniform random), cross-fitted RF (M1 configuration); fold fixed per original window; refitted after each round |
| PPO | SB3 2.8.0, MlpPolicy (64 × 64, tanh), seed 42, 8 in-process environments (`DummyVecEnv` + `VecMonitor`), n_steps 2,048, batch 64, 10 epochs, lr 3e-4, γ 0.99, λ 0.95, clip 0.2, **ent_coef 0.01** (only change from defaults), vf 0.5, max-grad-norm 0.5, 1 torch thread, CPU |
| Training | 3 rounds × 98,304 steps (6 rollouts × 2,048 × 8) = 294,912 steps, 144 episodes; one model continues across rounds |
| Evaluation | the 64 fixed 1,800 s training segments of the Gate 3 re-validation; policies evaluated **stochastically** (sampled with seeded RNGs) **and by argmax**; baselines: uniform random, budget-aware heuristic, marginal-matched (PPO's stochastic action frequencies, i.i.d.) |
| Config | `05_Experiments/configs/ppo_pilot.yaml`; code `04_Implementation/train_ppo_pilot.py`, report `make_pilot_report.py` |

### Choices made during implementation (open to your review)

1. **Pilot budget b = 0.5**: one level is required for a pilot; I took the middle one.
2. **Refit traffic shaped by the stochastic policy.** I originally planned argmax.
   - **Why it changed:** the first smoke run showed that a still near-uniform policy evaluated by argmax picks a single action 99.9 % of the time, which is not the policy PPO trains.
   - **What was kept:** the audit's deterministic (argmax) evaluation is still reported alongside.
3. **Collapse stop check on the stochastic policy**, for the same reason; the argmax shares are reported only.
4. **Stop and mismatch thresholds fixed in the config before the run**: mismatch flagged if
   |privacy difference| > 2 SE and > 5 % of episode privacy, budget-use difference > 0.16, or
   over-budget share difference > 0.09 (the Gate 3 ranges).
5. **Validation not used.** The checkpoint-selection metric has not been specified yet, so the pilot
   did not touch validation data.
6. **Smoke runs.** Two smoke runs (`20261127_m5_pilot_smoke`, `_smoke2`) preceded the pilot and found
   the argmax artefact above and an unflushed SB3 log line; both were fixed before the run.

## 2. Integrity and stop checks

| Check | Result |
|---|---|
| Normaliser identical to the Gate 3 re-validation (same recipe and seeds) | **yes** |
| PPO reproducibility (two fresh 16,384-step trainings) | **parameters identical** |
| NaN / non-finite rewards, losses or parameters | none |
| Latency-bound violations (all evaluations) | **0** |
| Budget violations (PPO, all evaluations) | **0 s over budget**; PPO spends 27–33 B/s of the 107.8 B/s budget |
| Collapse of the stochastic policy (≥ 99 % one action) | no (max share 0.15–0.17) |
| Severe deterioration after refit (return < 0 by > 2 SE) | no (0.018 ± 0.004, 0.016 ± 0.004, 0.017 ± 0.005) |
| Continuous-operation mismatch outside the Gate 3 range | **no** (§7) |
| Fold safeguard (R3): window scored by a model trained on any version of it | never (row check active in every proxy call) |

## 3. PPO learning

`plots/reward_curves.png`, `plots/ppo_diagnostics.png`

| Round | Training return (mean ± sd, 48 episodes) | Last quarter | Entropy (last update) | Approx. KL | Explained variance | Clip fraction |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.0215 ± 0.0367 | 0.0135 ± 0.0266 | 1.997 | 0.0094 | 0.86 | 0.097 |
| 2 | 0.0125 ± 0.0242 | 0.0116 ± 0.0208 | 1.966 | 0.0093 | 0.87 | 0.094 |
| 3 | 0.0241 ± 0.0387 | 0.0336 ± 0.0551 | 1.927 | 0.0104 | 0.86 | 0.121 |

- **Stability:** training was numerically stable. KL stayed around 0.01 and the clip fraction around 0.1, and the value loss fell to about 0.
- **Entropy:** it decreased only slowly, from ln 8 = 2.079 to 1.93, so the policy is still close to uniform.
- **Episode returns:** these are noisy (sd ≈ 0.03–0.05 against means ≈ 0.01–0.03) and show no clear upward trend.
- **Reward composition:** almost all of the return is the privacy term. The budget term is 0 throughout, because the budget was never exceeded, and waste and latency are about −0.0015.

## 4. Policy behaviour

`plots/action_shares.png`, `plots/actions_by_activity.png`; full table in `tables.md` §4–§5.

| Round | Mode | none | padding | jitter | dummy | combined |
|---|---|---:|---:|---:|---:|---:|
| 1 | stochastic eval | 0.164 | 0.261 | 0.301 | 0.172 | 0.101 |
| 1 | argmax eval | 0.010 | 0.032 | **0.958** | 0.000 | 0.000 |
| 2 | stochastic eval | 0.139 | 0.291 | 0.279 | 0.182 | 0.109 |
| 2 | argmax eval | 0.126 | 0.405 | 0.361 | 0.088 | 0.020 |
| 3 | stochastic eval | 0.131 | 0.327 | 0.236 | 0.188 | 0.118 |
| 3 | argmax eval | 0.146 | **0.596** | 0.094 | 0.110 | 0.054 |

(uniform = 0.125 / 0.25 / 0.25 / 0.25 / 0.125)

- **Drift towards padding.** Padding is the largest family and growing: stochastic 0.26 → 0.33, argmax 0.03 → 0.60.
- **Less dummy traffic than uniform.** dummy_medium fell to 0.06–0.09, against 0.125 under uniform.
- **Budget mostly unused.** PPO spends about 30 % of its budget. The heuristic shows that spending the budget on dummies earns roughly 3–4× the privacy (0.069–0.086 vs 0.019–0.030), and PPO has not found this.
- **Activity dependence is weak.**
  - Round 3, stochastic: the dummy share rises from 0.156 (no packets in the previous 10 s) to 0.262 (≥ 10 packets), and the jitter share falls from 0.252 to 0.175.
  - Padding and jitter during idle periods cost nothing (there are no packets to pad or delay), so that part of the pattern carries no information.
  - §5 shows that this state dependence does not translate into reward.

## 5. Comparison with baselines (same 64 segments, paired)

Return of PPO (stochastic) minus the baseline, mean ± SE over 64 segments:

| Round | vs marginal-matched (P(k−1) / P(k)) | vs uniform random | vs budget-aware heuristic | vs PPO argmax |
|---|---:|---:|---:|---:|
| 1 | +0.0002 ± 0.0010 / +0.0007 ± 0.0009 | −0.0078 ± 0.0022 / −0.0057 ± 0.0022 | −0.053 ± 0.005 / −0.055 ± 0.004 | +0.032 ± 0.007 |
| 2 | +0.0018 ± 0.0014 / +0.0009 ± 0.0014 | −0.0032 ± 0.0020 / −0.0042 ± 0.0019 | −0.053 ± 0.004 / −0.053 ± 0.004 | +0.010 ± 0.004 |
| 3 | +0.0025 ± 0.0016 / +0.0022 ± 0.0017 | −0.0006 ± 0.0018 / −0.0010 ± 0.0018 | −0.050 ± 0.004 / −0.048 ± 0.004 | −0.007 ± 0.003 |

Absolute evaluation returns against P(k−1) (`tables.md` §3a):

| Round | PPO stochastic | PPO argmax | Marginal-matched | Uniform random | Heuristic |
|---|---:|---:|---:|---:|---:|
| 1 | 0.028 | −0.004 | 0.028 | 0.036 | 0.082 |
| 2 | 0.020 | 0.010 | 0.018 | 0.023 | 0.073 |
| 3 | 0.019 | 0.027 | 0.017 | 0.020 | 0.069 |

**Interpretation (descriptive; one seed, one budget):**
- **Against the marginal-matched control** (same action frequencies, ignores the traffic), the
  difference is within 1.5 SE in every round. **There is no evidence that the learned state
  dependence adds anything.**
- **Against the heuristic:** PPO is below uniform random in rounds 1–2, level in round 3, and about 0.05 below the budget-aware heuristic.

## 6. Adversarial refits and padding exploitation

`plots/proxy_refit.png`; `tables.md` §3b, §6

| Round | PPO stoch. privacy vs P(k−1) → P(k) | PPO argmax privacy | Heuristic privacy | Uniform privacy | Proxy event acc on PPO-shaped windows, before → after | background |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.030 → 0.019 | −0.004 → −0.003 | 0.086 → 0.078 | 0.038 → 0.025 | 0.961 → 0.961 | 0.905 → 0.905 |
| 2 | 0.022 → 0.017 | 0.011 → 0.007 | 0.078 → 0.074 | 0.025 → 0.022 | 0.969 → 0.970 | 0.907 → 0.901 |
| 3 | 0.021 → 0.018 | 0.028 → 0.025 | 0.074 → 0.069 | 0.022 → 0.020 | 0.959 → 0.959 | 0.901 → 0.902 |

- **Every refit lowers every policy's privacy, by about 5–37 %.** Each refit adds shaped training
  data, which makes the proxy generally stronger; it is not specific to PPO. The PPO policy's
  apparent gain shrinks from 0.030 to 0.017–0.019 but does not vanish. It stays level with its
  marginal-matched control.
- **Refits barely change held-out proxy accuracy** on PPO-shaped traffic (≤ 0.006). The stochastic
  PPO traffic resembles the uniform-random traffic already in P₀'s training data.
- **Padding exploitation (I4) is visible in the argmax policy.**
  - **What happens:** by round 3 it pads 60 % of the time, and earns 0.028 privacy at a per-episode mean byte overhead of about 28 %.
  - **Why the refits don't erase it:** refits use stochastic-policy traffic (≈ 30 % padding), so the padding-heavy argmax behaviour is under-represented in the proxy's training data, and its privacy falls only 0.028 → 0.025.
  - **Likely explanation:** M4 found padding ineffective against retrained attackers, so this is most likely an RF-proxy weakness, not real protection.
  - **Status:** unresolved; it depends on the evaluation-mode decision in §9.

## 7. Training / evaluation mismatch (every checkpoint)

Continuous whole-block runs vs zero-initialised episodes on the same 64 segments, scored against
the proxy each policy was trained with:

| Round | Policy | Privacy difference (± SE) | Episode privacy | Budget-use difference | Over-budget share difference | Flag |
|---|---|---:|---:|---:|---:|---|
| 1 | stochastic | +0.0003 ± 0.0015 | 0.030 | +0.040 | 0 | no |
| 1 | argmax | −0.0015 ± 0.0010 | −0.004 | 0.000 | 0 | no |
| 2 | stochastic | +0.0005 ± 0.0014 | 0.022 | +0.051 | 0 | no |
| 2 | argmax | −0.0009 ± 0.0018 | 0.011 | +0.020 | 0 | no |
| 3 | stochastic | +0.0023 ± 0.0018 | 0.021 | +0.052 | 0 | no |
| 3 | argmax | +0.0022 ± 0.0013 | 0.028 | +0.037 | 0 | no |

All values are inside the Gate 3 noise range: budget-use differences 0.02–0.05 against a threshold of
0.16, and privacy differences within 2 SE. Because PPO uses only about 30 % of its budget, the budget
state hardly matters yet. **This check will matter again once a policy uses its budget.** The
internal-reset warm-up was not enabled.

## 8. Budget and latency

- **PPO spending:** 27–33 B/s (stochastic) and 0–20 B/s (argmax), against a budget of 107.8 B/s.
- **Budget violations:** zero time over budget in every evaluation.
- **Latency:** mean added latency 0.64–0.76 ms (stochastic) and 0.20–1.39 ms (argmax), maximum 10 ms (medium jitter), 0 latency-bound violations.
- **Waste and latency penalties:** about −0.0015 and −0.0001 per episode, tie-breakers as documented at Gate 3.

## 9. Limitations, unresolved issues and what Gate 5 needs first

| # | Issue | Evidence | Proposed next step (needs your approval) |
|---|---|---|---|
| U1 | **No evidence of learning beyond a frequency-matched random policy** | §5: PPO − marginal-matched within 1.5 SE in all rounds; entropy 1.93 vs 2.08 | **Pilot extension:** same frozen configuration, more steps only, e.g. 3 rounds × 1M steps. Training is cheap (≈ 75 s per 100k steps after round 1; evaluation dominates). This tests whether learning appears with sample size. No reward or weight changes |
| U2 | Low reward signal-to-noise | per-episode return sd ≈ 0.03–0.05 against differences between policies ≈ 0.005; privacy arrives only when a window closes (~1 per 65 s) | Diagnose first (advantage statistics, per-window credit); any reward change would be a new decision for you |
| U3 | **Evaluation / deployment mode undecided** | stochastic and argmax policies behave very differently (argmax: 60 % padding in round 3) | Decide whether the deployed policy is stochastic or argmax. The proxy refit traffic should then use the **same** mode (currently stochastic) |
| U4 | RF-specific padding exploitation | §6 | Keep monitoring; refit on traffic of the deployed mode; Gate 5 adaptive RF / CNN decide |
| U5 | Budget not binding at b = 0.5 | PPO spends ~30 % of budget; heuristic at 91 % earns ~3–4× the privacy | Expected to matter at b = 0.25; the pilot cannot show it |
| U6 | Validation checkpoint-selection metric unspecified | — | Specify it before Gate 5 (e.g. mean episode return on validation blocks against the final proxy, for each budget) |
| U7 | One seed, one budget, 144 training episodes | — | Pilot by design |

**Recommendation:**
- **NO-GO** for the full Gate 5 campaign now.
- **GO** for an approved Gate 4 extension (U1), together with decisions on U3 and U6.
- If PPO still does not beat its marginal-matched control after the extension, that is a
  legitimate negative result. Gate 5 should then run as a confirmatory evaluation and report that
  outcome honestly.

## 10. Changed files at Gate 4

| File | Change |
|---|---|
| `04_Implementation/train_ppo_pilot.py` (new) | adversarial PPO pilot |
| `04_Implementation/make_pilot_report.py` (new) | plots and tables |
| `05_Experiments/configs/ppo_pilot.yaml` (new) | frozen pilot configuration and pre-registered stop thresholds |
| `04_Implementation/run_gate3_validation.py` | `ppo` policy type (argmax, or sampling with the caller's seeded RNG); proxy file per worker pool; normaliser in rollouts when available; recent-activity log. Gate 3 behaviour unchanged |
| `tests/test_rl_environment.py` | +2 tests: PPO argmax = SB3 deterministic predict, seeded stochastic sampling reproducible; mismatch-flag rule and activity bins |

Regression suite: **317 passed** (`05_Experiments/logs/m5_gate4_pytest.log`). Nothing committed or
pushed; all earlier outputs preserved.
