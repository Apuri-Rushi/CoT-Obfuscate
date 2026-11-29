# Milestone 5 — Gate 1 Audit and Approved Design (PPO-based adaptive traffic shaping)

Audit performed 2026-11-26 on `feature/adaptive-attacker-evaluation` @ `681176e` (read-only).
Reviewed and approved by the project owner with modifications (D41–D46); this document records
the approved version. Corrections relative to the presented audit are marked **[revised]**.

## 1. Repository state at audit time

| Item | Finding |
|---|---|
| Branches (origin) | `feature/adaptive-attacker-evaluation` `681176e` (M4), `feature/traffic-replay-obfuscation` `e18d2e6` (M3), `main` `df862c8` |
| Merge status | M3 and M4 not merged; `main` holds only the initial commit. M5 branch `feature/ppo-traffic-shaping` created from `681176e`. |
| Dependencies | torch 2.5.1+cpu, scikit-learn 1.7.2, numpy 2.2.6, scipy 1.15.3; Gymnasium / Stable-Baselines3 not installed at audit time |
| Placeholders | `04_Implementation/rl/` and `04_Implementation/context/` existed and were empty |
| Hardware | 12 logical CPUs, no GPU |

## 2. Reusable components (verified)

| Need | Component | Use in M5 |
|---|---|---|
| Packet replay | `traffic/traffic_replay.py` `TrafficReplay` | `step(pad, delay)` per real packet, `inject_at(t, size, dir)` per dummy; serialisation (10 Mbit/s), latency clipping (50 ms), violation counting and overhead accounting reused unchanged |
| Mechanism draws | `obfuscation/padding.py`, `jitter.py`, `dummy.py`, `seeding.py` | per-packet requests per level; Poisson candidates; training-only size distribution (D30); keyed generators |
| Thinning | `obfuscation/activity.py` (D36) | same method for per-interval dummy rates |
| Windows / features | `traffic/rewindow.py`, `traffic/feature_extractor.py` | identical summary features for the proxy; rewindow for evaluation |
| Attackers | `attackers/random_forest.py`, `cnn1d.py`, `sequence_data.py`, `evaluation/frozen_attackers.py` | proxy RF (same configuration); frozen references |
| Adaptive evaluation | `evaluation/adaptive.py`, `run_adaptive_eval.py`, `make_adaptive_report.py`, `evaluation/stats.py` | final evaluation (Gate 5) with unchanged protocols and seeds |

## 3. Data flow and the central leakage constraint

PCAP → `run_traffic_pipeline.py` → `windows.npz` + per-capture `device_traces` → transformation →
`rewindow` with original anchors → features → RF / CNN → metrics and overhead.

Within-session splits are **contiguous time blocks inside each capture** (e.g. train anchors
22–7,743 s, val 7,941–10,379 s, test 10,577–13,082 s, with guard events between). A PPO episode
touching the later part of a capture would see test traffic.

## 4. Approved design

### D41 — environment
Gymnasium environment over `TrafficReplay`; decisions every Δ = 1 s; 600 s episodes drawn only
from **training blocks** (`[capture start, start of the first non-train window)`, checked to
overlap no window of another split; only the block's packets are copied into it). Start time
uniform over `[block start + 60 s, block end − 600 s]`, independent of event / window times.
**[revised]** The first observation uses 60 s of causal warm-up history: real packets of the same
training block before the episode start.

### D42 — actions (8, existing M3/M4 levels only)
none; uniform padding 0–64 B / 0–128 B; jitter U[0, 5 ms] / U[0, 10 ms]; dummies 0.1/s, 0.5/s;
combined low (64 B + 5 ms + 0.1/s). Outbound only. Dummies by thinning one λ_max = 0.5/s stream.

### D43 — observation **[revised: 28 values]**
12 (in/out counts and bytes over 1, 10, 60 s) + 4 (size mean/sd, log-IAT mean/sd over 60 s)
+ 1 (time since last real packet) + 3 (own added bytes 10 s / 60 s, rolling budget use)
+ 8 (previous action one-hot) = **28**. Real packets strictly before the decision time only. No
identity, labels, future traffic, anchor / window information, ground-truth dummy metadata or
episode clock. Z-score normalisation of features 0–18 fitted on training-block rollouts only.

### D44 — reward (budget-constrained) **[revised]**
Per step, five dimensionless components (formulas and units in `04_Implementation/rl/reward.py`):

| Component | Definition | Unit |
|---|---|---|
| privacy | Σ over windows closing in the step of (p₀ − p_π) / N_w | true-class probability (episode mean over windows) |
| budget | −κ · max(0, E_t − E_{t−1}) / B_max, with **E_t = max(0, B_t − B_max)** | fraction of budget exceeded; **only increments are penalised** |
| waste | −ε · added bytes / (B_ref · T) | episode bytes / full-episode dummy_medium bytes |
| latency | −λ_L · (mean added latency / 10 ms) / (T/Δ) | fraction of medium jitter, averaged over steps |
| violation | −c_v · latency-bound violations | count |

B_t = added bytes in the rolling 600 s window; B_max = b · B_ref · 600 s; B_ref = training
added-bytes rate of constant dummy_medium (measured: 215.5 B/s); b ∈ {0.25, 0.5, 1.0}; κ = 10,
ε = 0.01, λ_L = 0.01, c_v = 1. No shaping scores exactly 0. **Budget violation duration and
magnitude are reported separately** (steps over budget, maximum and final excess fraction).
Component magnitudes are checked with no-shaping, random and fixed-action policies on training
data before PPO training. **Weights are never changed using test results.**

### D45 — attackers
* **Reward proxy (training only):** RF with the M1 configuration on the 39 summary features,
  cross-fitted over two temporal folds of each capture's training windows (a window is never
  scored by a model trained on it), refit over adversarial rounds on policy-shaped training
  traffic; round 0 is trained on random-policy-shaped traffic.
* **The reward uses ground-truth labels internally** (to read the proxy's true-class
  probability); **labels, device identity and ground-truth metadata are never part of the
  policy observation.**
* **Frozen M2 attackers:** reference only.
* **Final evaluation:** RF and CNN retrained independently on PPO-shaped training traffic with
  the M4 pipeline. Possible RF-specific reward exploitation will be reported.

### D46 — PPO
Stable-Baselines3 2.8.0 PPO, MlpPolicy, defaults except `ent_coef = 0.01`; 8 environments; 3 PPO
seeds (42–44); checkpoint selection on validation blocks only.

### Baselines
Original; M3/M4 fixed mechanisms (same seeds and code, results reused); uniform-random policy;
**marginal-matched random policy** (PPO action frequencies drawn independently of the traffic);
M4 activity-aware scheduler not applicable (no setting qualified under D37).

## 5. Leakage risks and mitigations

| # | Risk | Mitigation |
|---|---|---|
| L1 | test blocks share captures with train blocks | environment holds train-block packets only; overlap asserted; val only for selection |
| L2 | episode aligned with event triggers | random start; no anchor-relative feature |
| L3 | proxy scoring its own training windows | two-fold temporal cross-fitting |
| L4 | fooling only a frozen / unshaped-trained attacker | proxy round 0 on random-policy traffic; adversarial refits |
| L5 | device identity | shared policy; no identity input |
| L6 | normalisation, sizes, selection | training rows / blocks only; selection on val; test never read before freezing |
| L7 | `is_dummy` | policy knows only its own aggregate added bytes; attackers never get `gt_*` keys |

## 6. Compute estimate (from the audit; measured values in the implementation log)

About 131k decision steps per pass over the training blocks; 3 rounds × about 300k steps per run;
9 runs; final adaptive evaluation of about 30–40 cells. Estimated 6–12 h in total; to be replaced
by measurements at Gate 3.

## 7. Known limitations carried forward

Simulation only (outbound shaping, assumed link rate, no TCP dynamics); attackers are lower
bounds; remote-holdout validation is saturated; small test sets; M4 indicates that the available
mechanisms barely affect adaptive attackers, so a modest or negative PPO result is plausible;
the LLM / context component is out of scope for M5.
