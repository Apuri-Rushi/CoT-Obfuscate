# Milestone 5 — Gate 4 extension report (D48.1–D48.6)

Run `20261127_m5_ext`. It continues the pilot run `20261127_m5_pilot`. The read-only diagnostic is run `20261127_m5_ext_diagnostic`.

Every number below was read from the run outputs in `05_Experiments/results/ppo_shaping/20261127_m5_ext/`, mainly `tables.md`, `extension_summary.json` and `validation_selection.json`; the plots are in `plots/`. All results are from simulation against an RF proxy. **None of them is a privacy guarantee.**

**Outcome in brief**
- The extension **stopped after round 4** of the planned rounds 4–6, on pre-registered D48.6 conditions:
  - the primary stochastic policy went over budget (538 s in one episode; 10 of 64 evaluation episodes affected);
  - the argmax (secondary) policy was flagged for train/evaluation mismatch.
- No checkpoint shows a context benefit that can be distinguished from zero:
  - On validation, ΔR_context is within ±0.0013 for checkpoints 1–3, and every 95 % CI includes 0.
  - Checkpoint 4 is ineligible because it overspends its budget.
- Validation selects **checkpoint 3**, the last pilot checkpoint. Its CI does not exclude zero.
- **Recommendation: NO-GO for Gate 5** (see §10).

## 1. Configuration

| Item | Value |
|---|---|
| Configs | `ppo_extension.yaml` (SHA-256 330e65c4…), `ppo_pilot.yaml` (04ff53d2…), `ppo_shaping.yaml` (8bad3070…), `ppo_gate3_revalidation.yaml` (4847c484…) |
| Resume point | `ppo_round3.zip` of the pilot (294,912 steps); seed 42 re-applied with `set_random_seed` |
| Planned rounds | rounds 4, 5, 6 × 999,424 steps (61 rollouts × 2,048 × 8 environments) |
| Rounds run | round 4 only (stop condition) |
| Budget | b = 0.5 × B_ref = 107.75 B/s, with B_ref = 215.5 B/s |
| Episode | 1,800 s episodes; 600 s rolling budget window; Δ = 1 s; observation warm-up 60 s; policy warm-up 0 s |
| Reward | D44 weights unchanged: κ = 10, ε = 0.01, λ_L = 0.01, c_v = 1; R2 time-integrated budget penalty |
| PPO | Unchanged: MlpPolicy 64×64, lr 3e-4, n_steps 2048, batch 64, 10 epochs, γ 0.99, λ 0.95, clip 0.2, ent 0.01, vf 0.5, grad-norm 0.5 |
| Proxy | Cross-fitted RF; accumulated adversarial refits; refit traffic from the **stochastic** policy (seed 1401 + k) |
| Evaluation | The same 64 fixed 1,800 s training segments as the pilot |
| Evaluation policies | PPO stochastic (primary, seeded sampling); PPO argmax (secondary); marginal-matched; uniform random; budget-aware heuristic; no shaping |
| Validation | 48 fixed 1,800 s segments of the 14 validation blocks (seed 20261128); one frozen proxy (`proxy_r4.joblib`); checkpoints 1–4 |
| Data | Training blocks for learning, refits and evaluation. Validation blocks for selection only. Test data were not used, transformed or evaluated. (Correction 2026-11-29: `load_setup` reads `windows.npz` and the device-trace files, which also contain test-period rows and packets, from disk; only training and validation blocks are kept. The earlier wording "No test data loaded" was inaccurate.) |
| Code state | Commit 681176e plus uncommitted M5 changes (working tree dirty; recorded in `run_meta.json`) |
| Wall time | 5,333 s in total: rebuild 218 s, reproducibility 116 s, round-4 training 2,624 s, evaluation before refit 1,187 s, refit 228 s, evaluation after refit 266 s, validation 688 s |

Round-4 training ran at about 380 steps/s, far below the earlier estimate of about 1,000 steps/s. The likely cause is longer per-step proxy scoring once episodes contain more dummies; I have not verified this. The configuration was not changed.

## 2. Training and PPO diagnostics

| Round | Steps (total) | Episodes | Return | Last-quarter return | Privacy | Budget term | Entropy | Explained var. | Approx. KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 98,304 | 48 | 0.0215 ± 0.0367 | 0.0135 ± 0.0266 | 0.0234 | 0.0000 | 1.997 | 0.862 | 0.0094 |
| 2 | 196,608 | 48 | 0.0125 ± 0.0242 | 0.0116 ± 0.0208 | 0.0141 | 0.0000 | 1.966 | 0.871 | 0.0093 |
| 3 | 294,912 | 48 | 0.0241 ± 0.0387 | 0.0336 ± 0.0551 | 0.0258 | 0.0000 | 1.927 | 0.859 | 0.0104 |
| 4 | 1,294,336 | 552 | 0.0139 ± 0.0419 | 0.0142 ± 0.0685 | 0.0187 | −0.0027 ± 0.0300 | 1.693 | 0.271 | 0.0120 |

Values are mean ± sd over training episodes; the update diagnostics come from the last update of each round (`plots/ppo_diagnostics.png`).

- **Entropy** fell steadily from 1.93 to 1.69; the maximum is ln 8 = 2.08. The policy is becoming more deterministic, but it has not collapsed:
  - largest stochastic action share: 0.226 in evaluation and 0.155 in training;
  - collapse threshold: 0.99.
- **Explained variance** fell from about 0.86 to about 0.2–0.4 during round 4. **Value loss** stays close to 0 throughout, because per-step rewards are of order 10⁻³. **Clip fraction** rose from about 0.10 to about 0.14, and **approx. KL** rose from about 0.009 to about 0.012. All updates stayed finite.
- **Training return did not improve.** Round-4 mean 0.0139, against pilot rounds of 0.012–0.024.
- **Budget overspending began late in training.** 13 of 552 round-4 training episodes went over budget (3,105 steps in total):
  - 0 % of episodes in the first quarter of the round;
  - 8.7 % of episodes in the last quarter.

## 3. Signal-to-noise findings (D48.4, read-only)

Analysed: pilot checkpoint 3 against P₂, 32 training segments, 57,600 steps.

**Advantages**
- GAE advantages: mean −6.5e-4, sd 2.27e-3.
- Largest per-action normalised mean advantage: 0.124 sd.
  - Positive: combined_low +0.104, pad_medium +0.097.
  - Negative: jitter_medium −0.124.

**Value function and reward variance**
- Explained variance of the λ-returns: 0.705.
- Episode return 0.0230 ± 0.0425.
- Per-window privacy contribution 0.0277 ± 0.1023; 42 % of windows contribute zero and 13 % contribute a negative amount.

**Delayed credit**
- Only 0.72 % of steps carry a privacy reward.
- 38.4 % of decisions lie inside a scored window.
- Mean delay to the end of the window: 15.5 s (discount 0.856; 0.732 at the maximum delay).

**Detectability**
- A hand-written context rule (the budget-aware heuristic) beats its own marginal-matched control by **+0.104 ± 0.017 (95 % CI [0.071, 0.138])**.
- Minimum paired effect detectable for PPO vs marginal (80 % power): 0.0027–0.0046.
- So the reward and the evaluation protocol can detect a context benefit when one exists. The problem is that PPO has not found one.

**Padding and RF exploitation**
- Constant padding gains shrink after the refits:
  - pad_medium privacy: 0.0825 against P₀, 0.0519 against P₃;
  - pad_low: 0.0578 against P₀, 0.0329 against P₃.
- The adversarial refits are therefore eroding part of the padding gain. Padding still scores positive privacy against P₃ at 20 B/s.
- This is an RF-proxy effect and must not be read as robust privacy.

**Not recommended within this gate:** no reward, observation, hyperparameter or dynamics change was made. Options for a separate decision are listed in §10.

## 4. Checkpoint-by-checkpoint comparisons (64 training segments; paired mean ± SE)

**Against P(k−1), before refit**

| Round | Mode | − marginal-matched | − uniform | − heuristic | − no shaping |
|---|---|---:|---:|---:|---:|
| 1 | stochastic | +0.0002 ± 0.0010 | −0.0078 ± 0.0022 | −0.0533 ± 0.0049 | — |
| 2 | stochastic | +0.0018 ± 0.0014 | −0.0032 ± 0.0020 | −0.0529 ± 0.0042 | — |
| 3 | stochastic | +0.0025 ± 0.0016 | −0.0006 ± 0.0018 | −0.0496 ± 0.0041 | — |
| 4 | stochastic | −0.0111 ± 0.0113 | −0.0030 ± 0.0114 | −0.0496 ± 0.0124 | +0.0147 ± 0.0123 |
| 1 | argmax | −0.0319 ± 0.0068 | −0.0400 ± 0.0078 | −0.0855 ± 0.0051 | — |
| 2 | argmax | −0.0085 ± 0.0033 | −0.0136 ± 0.0039 | −0.0633 ± 0.0038 | — |
| 3 | argmax | +0.0100 ± 0.0033 | +0.0068 ± 0.0032 | −0.0422 ± 0.0059 | — |
| 4 | argmax | −1.806 ± 0.233 | −1.798 ± 0.233 | −1.844 ± 0.235 | −1.780 ± 0.234 |

The no-shaping comparison was added in the extension, so pilot rounds have no value.

**Against the refitted P(k)**

| Round | Mode | − marginal-matched | − uniform | − heuristic | − no shaping |
|---|---|---:|---:|---:|---:|
| 1 | stochastic | +0.0007 ± 0.0009 | −0.0057 ± 0.0022 | −0.0554 ± 0.0041 | — |
| 2 | stochastic | +0.0009 ± 0.0014 | −0.0042 ± 0.0019 | −0.0532 ± 0.0038 | — |
| 3 | stochastic | +0.0022 ± 0.0017 | −0.0010 ± 0.0018 | −0.0476 ± 0.0042 | — |
| 4 | stochastic | −0.0171 ± 0.0115 | −0.0113 ± 0.0116 | −0.0361 ± 0.0118 | +0.0035 ± 0.0126 |
| 4 | argmax | −1.834 ± 0.235 | −1.829 ± 0.236 | −1.853 ± 0.236 | −1.814 ± 0.237 |

Stochastic and argmax are reported in separate rows and never pooled (D48.2).

**Interpretation**
- The stochastic policy never beats the marginal-matched control by more than about 1.6 SE.
- It is about 0.05 below the budget-aware heuristic at every checkpoint.
- In round 4 it got **worse and noisier**: the return sd rose from 0.036 to 0.098, driven by episodes that overspend the budget.
  - Its privacy term rose: 0.0380, against 0.0287 for the marginal-matched control.
  - The budget penalty cancelled that gain: budget term −0.0203 ± 0.0917.
- Round-4 argmax concentrates on dummy_medium (46 %). The budget penalty then dominates its return (mean −1.78).

## 5. Validation checkpoint selection (D48.3)

Setup: frozen training-only proxy `proxy_r4.joblib`; 48 validation segments; the paired marginal-matched control uses each checkpoint's own stochastic validation action frequencies.

| Checkpoint | ΔR_context ± SE | 95 % CI | PPO stochastic return | Added B/s | Over budget (s) | Latency viol. | Eligible | Argmax − marginal (secondary) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | +0.0005 ± 0.0006 | [−0.0008, +0.0017] | 0.0093 | 26.8 | 0 | 0 | yes | −0.0115 ± 0.0030 |
| 2 | −0.0011 ± 0.0008 | [−0.0027, +0.0004] | 0.0096 | 30.5 | 0 | 0 | yes | −0.0058 ± 0.0022 |
| 3 | +0.0008 ± 0.0013 | [−0.0019, +0.0035] | 0.0115 | 31.1 | 0 | 0 | yes | +0.0085 ± 0.0040 |
| 4 | −0.0132 ± 0.0103 | [−0.0340, +0.0075] | 0.0034 | 60.0 | 1,780 | 0 | **no** | −1.379 ± 0.237 |

- **Selected: checkpoint 3.** Its CI includes zero, so this is selection among checkpoints that are statistically indistinguishable from the action-mix control. It is not evidence of a context-aware policy.
- Raw return was not used for selection.
- Checkpoint 4 would also have ranked last on ΔR_context. The argmax of checkpoint 4 spent 28,636 s over budget on validation.

**Leakage safeguards**
- Validation-unseen check: 480 validation windows checked against the training rows of all 4 proxy models; **0 overlap**.
- The proxy was neither fitted nor refitted on validation data.
- `_episodes` refuses any block key other than train / val, so test blocks cannot be evaluated.

## 6. Actions and activity dependence

**Evaluation action frequencies against P(k−1)**

| Round | Mode | none | pad_low | pad_med | jit_low | jit_med | dum_low | dum_med | comb_low |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | stochastic | 0.131 | 0.160 | 0.167 | 0.109 | 0.127 | 0.113 | 0.075 | 0.118 |
| 4 | stochastic | 0.110 | 0.143 | 0.095 | 0.113 | 0.095 | 0.100 | **0.226** | 0.117 |
| 3 | argmax | 0.146 | 0.282 | 0.314 | 0.037 | 0.057 | 0.084 | 0.026 | 0.054 |
| 4 | argmax | 0.099 | 0.178 | 0.040 | 0.079 | 0.043 | 0.040 | **0.464** | 0.057 |

**Round-4 stochastic family shares by recent activity**

| Real packets in last 10 s | Steps | none | padding | jitter | dummy | combined |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 65,695 | 0.130 | 0.244 | 0.176 | 0.348 | 0.102 |
| 1–2 | 6,884 | 0.072 | 0.249 | 0.303 | 0.254 | 0.122 |
| 3–9 | 21,241 | 0.076 | 0.206 | 0.284 | 0.298 | 0.136 |
| ≥10 | 21,380 | 0.095 | 0.249 | 0.200 | 0.311 | 0.145 |

**What changed in round 4**
- The policy moved from padding (the argmax drift seen in the pilot) towards **medium-rate dummies**.
- Dummy-medium is the constant action with the largest privacy effect against P₃ (0.168). On its own it costs about 216 B/s, twice the budget rate.

**Activity dependence**
- Weak dependence on activity appears: more dummies when idle (0.35 vs 0.25–0.31), and more jitter when there is a little recent traffic.
- This is not the same as useful context dependence. The validation ΔR_context does not distinguish it from the marginal-matched control.

**Budget awareness**
- The policy does not condition dummy use on budget use the way the heuristic does.
- The heuristic spends 98 B/s with no violations.
- PPO stochastic spends 64 B/s on average, yet goes over budget in 10 of 64 episodes.

## 7. Refit results (held-out folds)

| Round | Scored windows | Event acc. before → after | Background acc. | Mean p_true (event) |
|---|---|---:|---:|---:|
| 4 | policy-shaped (stochastic) | 0.956 → 0.953 | 0.902 → 0.898 | 0.917 → 0.927 |
| 4 | argmax-shaped | 0.960 → 0.955 | 0.892 → 0.898 | 0.866 → 0.898 |
| 4 | unshaped | 0.984 → 0.982 | 0.896 → 0.896 | 0.957 → 0.955 |

Pilot rounds 1–3 are in `tables.md` §6.

**Effect of the refit**
- P₄ recovers part of the gain against PPO-shaped traffic: p_true +0.010 for stochastic-shaped and +0.032 for argmax-shaped.
- Accuracy on unshaped traffic is essentially unchanged.
- After the refit, the stochastic return fell from 0.0147 to 0.0035 ± 0.0126. That is not significantly below 0, so the severe-deterioration condition (< −2 SE) was not triggered.

**Proxy reproducibility**
- The rebuilt pilot proxies P₀–P₃ matched the saved ones exactly.
- P₄ is accumulated: P₀ training data plus all policy-shaped refit data.

## 8. Budget, latency and overhead

**Round-4 evaluation against P₃, 64 segments**

| Policy | Added B/s | Padding B / episode | Dummy B / episode | Episodes over budget | Max over budget (s) | Total over budget (s) | Mean added latency (ms) | Latency viol. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO stochastic | 64.3 ± 14.4 | 9,251 | 106,565 | **10** | **538** | 2,014 | 0.63 | 0 |
| PPO argmax | 110.1 ± 47.8 | 8,368 | 189,838 | **45** | **1,461** | 43,825 | 0.47 | 0 |
| marginal-matched | 62.4 ± 7.2 | 8,112 | 104,203 | 0 | 0 | 0 | 0.58 | 0 |
| uniform random | 42.9 ± 6.6 | 9,114 | 68,124 | 0 | 0 | 0 | 0.73 | 0 |
| budget-aware heuristic | 98.1 ± 0.5 | 0 | 176,512 | 0 | 0 | 0 | 0.00 | 0 |
| no shaping | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 0 |

- There were **no latency-bound violations** in any PPO evaluation.
- The marginal-matched control spends the same amount on average as PPO (62 B/s) and never overspends. The violations therefore come from **when** PPO chooses dummies: it bunches dummy-medium into stretches of an episode. They do not come from the overall action mix.

## 9. Reproducibility and integrity

| Check | Result |
|---|---|
| Rebuilding the pilot refit data and P₀–P₃ from recorded seeds | identical: P₀ ✓, P₁ ✓, P₂ ✓, P₃ ✓ |
| Continuation reproducibility: two resumes from `ppo_round3.zip`, seed 42, 16,384 steps | identical parameters |
| Non-finite parameters or metrics | none |
| Validation windows in the proxy training data | 0 / 480 |
| Test data | read from disk as part of the shared files, never used, transformed or evaluated (corrected 2026-11-29; was "never loaded") |
| Mixing stochastic and argmax results | never pooled; stochastic is primary everywhere |
| Pilot outputs | preserved: `20261127_m5_pilot` results and checkpoints not modified; P₃ was rebuilt (shown identical) and saved into the extension run |
| Stop thresholds | used as pre-registered; not modified |
| Regression suite | 321 passed (317 + 4 new), TEST-2026-11-27-EXT |

**Note on the mismatch stop condition**
- The mismatch check flagged the **argmax** policy, not the stochastic one:
  - argmax: budget-use difference +0.257 against a threshold of 0.16; over-budget-share difference +0.213 against 0.09;
  - stochastic: +0.128 and −0.007, privacy diff +0.0027 ± 0.0022, not flagged.
- The stop check as implemented covers both modes. That was not changed after the fact.
- The budget-violation condition on the stochastic policy would have stopped the run by itself.

## 10. Limitations and GO / NO-GO for Gate 5

**Limitations**
- Results come from one seed and one budget (b = 0.5). They cover 1.29M steps in total; the planned 3M extension stopped after 1M.
- The attacker is an RF proxy on simulated replay of the PingPong within-session protocol. Gains against the proxy are not robust privacy. No CNN or Transformer attacker was evaluated, and no physical deployment was tested.
- Validation uses a single frozen proxy (P₄). Rankings could differ against other proxies.
- Activity bins are coarse, and the activity analysis is descriptive.
- The cause of the slower round-4 training was not investigated.

**Recommendation: NO-GO for the full Gate 5 campaign.**
- No checkpoint shows a context benefit over its marginal-matched control. On validation, checkpoints 1–3 are within ±0.0013, and every CI includes 0.
- The budget-aware heuristic stays ahead by about 0.05 per episode.
- Training for longer made things worse. The policy drifted towards dummy-medium and violated the budget, which is a hard D48.6 stop condition, and value-function quality degraded.
- Running the 3×3 grid with this setup would mostly measure noise around the marginal-matched control.

**Options for a separate decision.** None of these is implemented, and each changes an approved research decision:
1. **Hard budget enforcement:** mask dummy and padding actions when budget use exceeds a threshold, instead of relying on the soft R2 penalty. This would remove the failure mode seen here.
2. **Reward scale and credit:** normalise the reward (for example a running return scale) and/or give per-window privacy credit spread over the window's decisions. Advantages are currently about 1e-3, and only 0.7 % of steps are rewarded.
3. **Budget-use emphasis in the observation:** for example, include budget-use headroom explicitly with a forecast. The observation already contains budget use, so this needs justification.
4. **Use the selected checkpoint 3** only as a pilot baseline, together with the heuristic as the context-aware reference, and report PPO as not beating the marginal-matched control under the current design.

Nothing was committed or pushed. Gate 5 was not started.
