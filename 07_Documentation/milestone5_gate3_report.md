# Milestone 5 — Gate 3 Report: Environment and Reward Validation

Run `20261127_m5_gate3` (exit 0, 1,237 s), 2026-11-27. **No PPO training was performed.**
Only TRAINING blocks of the within-session protocol were used; no validation or test data were
read. Machine-readable results (git-ignored): `05_Experiments/results/ppo_shaping/20261127_m5_gate3/`
(`run_meta.json` incl. episode list and config hashes, `episodes.json`, `summary.json`,
`proxy_check.json`, `mismatch.json`, `normaliser.json`, `proxy_round0.joblib`, `tables.md` with
every table in full). Log: `05_Experiments/logs/20261127_m5_gate3.log`.

> **Update after re-validation (run `20261127_m5_gate3_reval`, §10):** corrections R1–R3 were
> approved and implemented, and the gate was re-run. **Current recommendation: GO for the Gate 4
> PPO pilot**, under the conditions in §10.6. Sections 1–9 below are the original Gate 3 analysis,
> kept unchanged for the record.

## Original recommendation (before R1–R3): **NO-GO** for the PPO pilot with the environment as it stood; **GO** once corrections R1–R3 (§8) were approved, implemented and re-validated.

The environment, accounting and leakage controls behave as specified. However, the
zero-initialised training episodes differ materially from continuous deployment in the budget
state. Under the approved incremental penalty, the budget signal is also driven by noise in
continuous operation. Both would distort what PPO learns about the overhead constraint. A third,
smaller issue: the round-0 proxy is biased on unshaped traffic.

## 1. Methodology

| Item | Setting |
|---|---|
| Code | `04_Implementation/run_gate3_validation.py`, tables `make_gate3_tables.py`; config `05_Experiments/configs/ppo_gate3.yaml` |
| Data | 14 within-session training blocks (30.5 h, 1,491 reward windows) |
| Round-0 proxy | RF (M1 configuration), cross-fitted over two temporal folds, trained on windows of a uniform-random-policy rollout over all training blocks (seed 1201) |
| Normaliser | fitted on the raw observations of the same rollout (109,934 decisions) |
| Episode set | 64 fixed 600 s segments (seed 20261127): block chosen in proportion to admissible length, start uniform; identical segments, per-episode draw seeds and policy seeds (1301) for every policy and budget |
| Policies | no shaping; uniform random; marginal-matched example (none 0.5, dummy_low 0.25, dummy_medium 0.25)*; the 8 constant actions; plus a diagnostic budget-aware heuristic (dummy_medium while budget use < 0.9, else none) |
| Budgets | 0.25, 0.5, 1.0 × B_ref (B_ref = 215.5 B/s) |
| Statistics | mean ± sample sd over the 64 episodes |

\* The real marginal-matched baseline uses the trained policy's action frequencies (Gate 5). Here
a fixed, pre-specified distribution exercises the same code path.

## 2. Policy comparison and reward decomposition (b = 0.5; per-episode sums)

| Policy | Total | Privacy | Budget | Waste | Latency | Violation | Pooled byte ovh | Dummies / ep. | Mean / max latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no shaping | **0 (64/64 exactly)** | 0 | 0 | 0 | 0 | 0 | 0 % | 0 | 0 / 0 |
| uniform random | 0.0004 ± 0.079 | 0.0025 ± 0.079 | 0 | −0.0021 | −0.0001 | 0 | 21.6 % | 55.0 | 0.74 / 10.0 |
| marginal example | 0.0085 ± 0.073 | 0.0115 ± 0.073 | 0 | −0.0030 | 0 | 0 | 31.6 % | 90.6 | 0 / 0 |
| pad_low | 0.0191 ± 0.093 | 0.0195 ± 0.093 | 0 | −0.0005 | 0 | 0 | 5.0 % | 0 | 0 / 0 |
| pad_medium | 0.0443 ± 0.116 | 0.0453 ± 0.116 | 0 | −0.0010 | 0 | 0 | 10.1 % | 0 | 0 / 0 |
| jitter_low | −0.0001 ± 0.002 | 0.0001 | 0 | 0 | −0.0002 | 0 | 0 % | 0 | 1.42 / 5.0 |
| jitter_medium | −0.0004 ± 0.003 | −0.0000 | 0 | 0 | −0.0004 | 0 | 0 % | 0 | 2.80 / 10.0 |
| dummy_low | 0.0039 ± 0.074 | 0.0059 ± 0.074 | 0 | −0.0020 | 0 | 0 | 21.2 % | 62.1 | 0 / 0 |
| dummy_medium | −9.66 ± 1.83 | 0.1647 ± 0.104 | −9.82 ± 1.85 | −0.0099 | 0 | 0 | 103.9 % | 300.3 | 0 / 0.05 |
| combined_low | 0.0317 ± 0.116 | 0.0344 ± 0.116 | 0 | −0.0025 | −0.0002 | 0 | 26.2 % | 62.1 | 1.42 / 5.0 |
| *budget-aware heuristic* | 0.0720 ± 0.049 | 0.0766 ± 0.049 | 0 | −0.0045 | 0 | 0 | 47.7 % | 136.7 | 0 / 0.05 |

Byte overhead is pooled (total added / total real bytes over the 64 episodes). The per-episode mean
is far larger (e.g. dummy_medium 677 %) because quiet devices have very few real bytes per segment.
Padding bytes per episode: pad_low 6,187, pad_medium 12,473. **Latency-bound violations: 0 in every
policy and budget.** `no_shaping` and `const_none` are identical (both exactly 0).

### Budget comparison (total return; the budget term is the only budget-dependent component)

| Policy | b = 0.25 | b = 0.5 | b = 1.0 |
|---|---:|---:|---:|
| uniform random | −0.230 (budget −0.231) | 0.000 | 0.000 |
| marginal example | −2.188 (budget −2.197) | 0.009 | 0.009 |
| pad_medium | −0.435 (budget −0.479) | 0.044 | 0.044 |
| dummy_low | −0.093 (budget −0.096) | 0.004 | 0.004 |
| dummy_medium | −29.48 (budget −29.63) | −9.66 (−9.82) | −0.180 (−0.335) |
| combined_low | −0.942 (budget −0.974) | 0.032 | 0.032 |
| *budget-aware heuristic* | 0.034 | 0.072 | 0.140 |

Budget violations (episodes over budget / 64; mean duration; mean max excess / B_max):

| Policy | b | episodes | duration (s) | max excess |
|---|---:|---:|---:|---:|
| dummy_medium | 0.25 | 64 | 449 ± 31 | 2.96 |
| dummy_medium | 0.5 | 64 | 298 ± 41 | 0.98 |
| dummy_medium | 1.0 | 31 | 21 ± 29 | 0.03 |
| marginal example | 0.25 | 56 | 101 ± 69 | 0.22 |
| combined_low | 0.25 | 28 | 48 ± 73 | 0.10 |
| uniform random | 0.25 | 12 | 13 ± 40 | 0.02 |
| pad_medium / dummy_low | 0.25 | 7 each | 20 / 6 | 0.05 / 0.01 |

No other policy and budget combination exceeded its budget. In episodes the budget term equals
−κ × final excess fraction exactly (dummy_medium, b = 0.25: 10 × 2.963 = 29.63).

## 3. Reward sanity checks

| Check | Result |
|---|---|
| No shaping gives exactly zero | **Pass**: 64/64 episodes, every component exactly 0, at every budget |
| More overhead does not automatically give more reward | **Pass**: dummy_low (21 % overhead) earns 0.006 privacy, less than pad_medium (10 %, 0.045); uniform random (22 %) ≈ 0; dummy_medium (104 %) has the largest privacy (0.165) but a strongly negative return at b ≤ 0.5 |
| Budget violations penalised as intended | **Pass in episodes** (penalty = κ · final excess). **Issue in continuous operation**, see §4 |
| Privacy not dominating for numerical reasons | **Pass**: privacy is the mean change in true-class probability, bounded in [−1, 1]. Observed episode means are 0–0.165, with per-episode sd 0.07–0.12 |
| Waste and latency scales interpretable | Interpretable (a full episode of dummy_medium costs exactly ε = 0.01; mean latency equal to 10 ms costs λ_L = 0.01). **But they are small**: waste ≤ 0.010 and latency ≤ 0.0004 per episode, against privacy sd ≈ 0.08. They act as tie-breakers only; overhead is controlled by the budget term. Weights unchanged |
| Proxy-specific weaknesses | **Documented risk**, see §5: the round-0 RF proxy credits padding (pad_medium 0.045 at 10 % overhead), whereas M4 found that padding does not affect adaptive attackers |

Signal-to-noise: per-episode privacy sd (0.07–0.12) is of the same order as the differences
between policies (≤ 0.17). PPO will need many episodes; learning curves must be read with this in
mind.

## 4. Training / evaluation mismatch

Each of the 64 segments was evaluated twice: as a zero-initialised training episode, and inside a
continuous run over the whole training block (history and rolling budget carried over). Paired
differences (continuous − episode); full table in `tables.md` §6.

| Policy | b | Mean budget use (obs. 19): ep → cont | Steps over budget: ep → cont | Budget penalty: ep → cont | Privacy: ep → cont |
|---|---:|---:|---:|---:|---:|
| uniform random | 0.5 | 0.21 → 0.40 | 0 → 0 | 0 → 0 | 0.003 → 0.009 |
| uniform random | 0.25 | 0.42 → 0.79 | 13 → 59 | −0.23 → −0.80 | 0.003 → 0.009 |
| marginal example | 0.25 | 0.61 → 1.23 | 101 → 528 | −2.20 → −10.55 | 0.011 → 0.015 |
| dummy_medium | 1.0 | 0.50 → 0.99 | 21 → 256 | −0.33 → −3.68 | 0.165 → 0.163 |
| dummy_medium | 0.5 | 1.00 → 1.98 | 297 → 600 | −9.82 → −16.66 | 0.165 → 0.163 |
| *heuristic* | 1.0 | 0.49 → 0.86 | 0 → 0 | 0 → 0 | **0.149 → 0.128** |
| *heuristic* | 0.5 | 0.70 → 0.89 | 0 → 0 | 0 → 0 | **0.077 → 0.060** |
| *heuristic* | 0.25 | 0.82 → 0.90 | 0 → 0 | 0 → 0 | 0.036 → 0.029 |

Findings:

1. **Observations.** Traffic features 0–16 are identical in both modes by construction. The
   budget-use feature roughly **doubles** in continuous operation (e.g. 0.21 → 0.40). The
   added-bytes features shift moderately (own-60 s: +0.13 to +1.31 log units). A trained policy
   would see budget states in deployment that it rarely saw in training.
2. **Budget violations and penalties.** For budget-unaware policies, time over budget increases
   up to 12× (dummy_medium, b = 1.0: 21 → 256 s per 600 s) and the penalty up to 11×.
3. **Actions and reward of an observation-dependent policy.** The only adaptive policy (the
   heuristic) shifts its action mix (dummy_medium 0.902 → 0.862 at b = 1.0). It earns 14–22 % less
   privacy in continuous operation, because a training episode starts with a fresh budget. A
   PPO policy would inherit this optimism.
4. **The approved incremental penalty is noise-driven in continuous operation.** Within an episode
   the rolling sum only grows, so Σ max(0, ΔE) equals the final excess. In continuous operation
   the rolling sum fluctuates, so the penalty sums the *upward fluctuations*. For dummy_medium at
   b = 1.0 (max excess 8 %), the penalty is −3.68 per 600 s. A time-integrated excess, computed
   offline from the same logs, gives −0.29. A policy hovering just below the budget can be
   penalised more than one that is steadily over it.

**Conclusion: the mismatch is material** for the budget state, the budget penalty and the
achievable privacy of a budget-aware policy. Corrections R1 and R2 are proposed below. The
environment has **not** been modified.

## 5. Proxy validation

| Requirement | Evidence |
|---|---|
| Round-0 proxy trained on random-policy-shaped training traffic | `proxy_check.json` `round0_source`: "round 0: uniform-random-shaped training windows, seed 1201"; 1,491 windows (event 419 + 407, background 325 + 340 per fold) |
| Cross-fitting applied | on its own training rollouts: in-fold accuracy **1.000** (event and background) vs held-out fold **0.952** (event) / **0.896** (background). Without cross-fitting the reward would compare against memorised windows |
| No window scored by a proxy trained on it | `ProxyAttacker.p_true` / `predict` always use the other fold's model (unit tests with stub models); fold assignment fixed per window |
| Labels used only inside the reward | labels enter only `Session._score_windows` / `unshaped_p0`; the observer is built from times, sizes and directions only |
| Observations independent of labels and identity | real-data check (phase E): relabelling every reward window (cyclic class shift) left the observations of 4 episodes (2,404 vectors) **identical**, while the rewards changed; synthetic test likewise |

Held-out-fold performance (training blocks, independent shaping seed 1202):

| Scored windows | Round-0 proxy event acc / mF1 | background acc / mF1 | Proxy trained on unshaped windows: event / bg acc |
|---|---:|---:|---:|
| unshaped | 0.942 / 0.921 | 0.914 / 0.909 | **0.994** / 0.914 |
| uniform random | 0.954 / 0.943 | 0.910 / 0.908 | 0.860 / 0.740 |
| pad_medium | 0.943 / 0.927 | 0.872 / 0.865 | 0.814 / 0.630 |
| jitter_medium | 0.942 / 0.921 | 0.914 / 0.909 | 0.994 / 0.928 |
| dummy_low | 0.956 / 0.946 | 0.908 / 0.907 | 0.877 / 0.753 |
| dummy_medium | 0.924 / 0.903 | 0.908 / 0.900 | 0.607 / 0.514 |
| combined_low | 0.944 / 0.928 | 0.872 / 0.864 | 0.787 / 0.629 |

* The round-0 proxy is robust to the shaping it was trained on. A proxy trained only on unshaped
  traffic collapses under dummies (event 0.994 → 0.607). This confirms the D45 design choice.
* **Bias on unshaped traffic:** the round-0 proxy is 5.2 points less accurate on unshaped event
  windows (0.942) than an unshaped-trained proxy (0.994), because unshaped windows are rare in its
  training data. This lowers p₀, the reference of the privacy term (correction R3).
* **Padding:** the round-0 proxy loses 4 points of background accuracy under pad_medium. M4 found
  that padding leaves adaptive attackers unaffected, so PPO may exploit this RF-specific weakness.
  Adversarial refits (Gate 4) and the independent adaptive RF and CNN evaluation (Gate 5) are the
  safeguards; this will be reported.
* Validation and test data were not used for any proxy check.

## 6. Other observations

* B_ref = 215.5 B/s. Constant dummy_medium exceeds b = 0.5 by design, and sits at the b = 1.0
  boundary (31/64 episodes briefly over, by random dummy sizes).
* The budget-aware heuristic earns the highest return at every budget (0.034 / 0.072 / 0.140),
  roughly in proportion to the budget. A policy can gain proxy privacy by spending its budget on
  dummies. This is the behaviour PPO is expected to find first, and whether it beats the
  marginal-matched baseline is the key question for Gate 5.
* Throughput (8 workers): 64 episodes × 36 policy-budget pairs in 380 s.

## 7. Identified issues

| # | Issue | Severity |
|---|---|---|
| I1 | Zero-initialised episodes: budget state ≈ half its deployment value; violations and penalties underestimated up to 12×; budget-aware policy overestimates deployable privacy by 14–22 % | **High** |
| I2 | Incremental-excess penalty is driven by fluctuations of the rolling sum in continuous operation, not by the size or duration of the violation | **High** |
| I3 | Round-0 proxy biased on unshaped traffic (p₀ too low; event accuracy 0.942 vs 0.994) | Medium |
| I4 | RF proxy credits padding, which M4 showed to be ineffective against adaptive attackers | Medium (documented risk) |
| I5 | Waste and latency terms are tie-breakers only (≤ 0.010 and ≤ 0.0004 per episode vs privacy sd ≈ 0.08) | Low (documented; weights unchanged) |
| I6 | Noisy privacy signal (per-episode sd 0.07–0.12, about 9 windows per episode) | Low (monitor in pilot) |

## 8. Recommended corrections (not implemented; awaiting approval)

**R1 — reduce the zero-initialisation effect (I1).** Lengthen training episodes to **1,800 s
(3 × the 600 s budget window)**, keeping W = 600 s. After the first 600 s the rolling state equals
the continuous state, so the fresh-budget fraction of training steps drops from 100 % to 33 %.
Evaluation remains continuous. Causality is unaffected (same observation; longer horizon), and
blocks are long enough (shortest 7,796 s).
*Alternative R1′:* pre-fill the rolling history at reset with virtual bytes (not emitted), drawn
uniformly in [0, B_max]. That removes the bias but adds a fictitious state, so I prefer R1.

**R2 — measure violations by magnitude × duration (I2).** Replace the increment term with a
time-integrated excess:
r_budget = −κ · (E_t / B_max) / (T / Δ), with E_t = max(0, B_t − B_max) unchanged.
- A violation of size x lasting the whole episode then costs κ·x; one lasting 10 % of it costs 0.1·κ·x.
- E_t is the *current* excess over a rolling window, not an accumulated total, so it does not
  "repeatedly penalise accumulated excess".
- It is invariant to noise in the rolling sum, and it matches the separately reported violation
  duration and magnitude.
- **This reverses part of your D44 modification, so it needs your explicit decision.**
- Evidence: dummy_medium at b = 1.0, continuous: increments −3.68 vs time-integrated −0.29 per 600 s,
  for an 8 % maximum excess.

**R3 — unbiased reference for the privacy term (I3).** Train the round-0 proxy on the **union of
unshaped and uniform-random-shaped** training windows, i.e. an attacker that has seen both. Later
rounds add policy-shaped windows as planned. Cross-fitting unchanged.

**R4 — keep and document (I4, I5, I6).**
- Leave weights unchanged.
- Report padding usage and RF vs CNN outcomes in Gate 5.
- Monitor reward noise in the pilot. If waste and latency should matter more than as tie-breakers, that is a separate decision for you.

After R1–R3: re-run phases C–E of this gate (about 20 min) and confirm that the paired mismatch in
budget use, violations and heuristic privacy has fallen. Only then start the Gate 4 pilot.

## 9. Changed files at Gate 3

| File | Change |
|---|---|
| `04_Implementation/run_gate3_validation.py` (new) | Gate 3 experiments (phases A–E) |
| `04_Implementation/make_gate3_tables.py` (new) | tables from the stored results |
| `05_Experiments/configs/ppo_gate3.yaml` (new) | seeds, episode set, policies |
| `04_Implementation/rl/environment.py` | + `shaped_window_features` (new function; no behaviour change) |
| `04_Implementation/rl/proxy.py` | + `ProxyAttacker.predict` (new method; no behaviour change) |
| `tests/test_rl_environment.py` | + 2 tests (39 in total) |
| `07_Documentation/milestone5_gate3_report.md` (new) | this report |

Regression suite after Gate 3: **309 passed** (`05_Experiments/logs/m5_gate3_pytest.log`).
A 2-episode smoke run (`20261127_m5_gate3_smoke`, git-ignored) preceded the full run; two
script bugs found there were fixed before the full run (config hashing of paths outside the
repository; a YAML key `on:` parsed as boolean).

## 10. Re-validation after corrections R1–R3 (approved 2026-11-27)

Run `20261127_m5_gate3_reval` (exit 0, 2,904 s; config
`05_Experiments/configs/ppo_gate3_revalidation.yaml`; log `05_Experiments/logs/20261127_m5_gate3_reval.log`;
all tables in `05_Experiments/results/ppo_shaping/20261127_m5_gate3_reval/tables.md`, produced by
`make_gate3_revalidation_tables.py`). Settings are the same as the first run: seeds, 64 episodes,
policies, budgets, and training blocks only. Episodes are 1,800 s and start at least 660 s into a
block, so the same segments also serve the warm-up variant. Preceded by a 2-episode smoke run
(`20261127_m5_gate3_reval_smoke`). The first Gate 3 run and its outputs are unchanged.
**No PPO training; no validation or test data read; D44 weights unchanged.**

### 10.1 What changed

| Correction | Implementation | Rationale |
|---|---|---|
| **R1** episode length | `environment.episode_s` 600 → **1,800 s** (`RewardConfig` default too); rolling budget window stays 600 s; sampling still restricted to training blocks; deterministic per seed | after the first 600 s the rolling budget state is the same as in continuous operation |
| R1 investigation: same-policy warm-up | optional `policy_warmup_s` (default **0**, off): the same policy acts for 600 s before the scored episode on **real** traffic (no fictitious bytes); warm-up steps return reward 0 and are excluded from the metrics; reward windows only inside the scored part | tests whether the residual initial-state mismatch can be removed without virtual history |
| **R2** budget penalty | `r_budget,t = −κ · (E_t / B_max) / (T / Δ)`, `E_t = max(0, B_t − B_max)` with `B_t` the current rolling-window bytes; no increments, no accumulation | the penalty now measures magnitude × duration; a constant excess fraction x for a whole episode costs κ·x |
| **R3** round-0 proxy | trained on the **union** of unshaped and uniform-random-shaped training windows (2 versions of each of 1,491 windows); cross-fitting retained | removes the bias of the reference p₀ on unshaped traffic |
| **R3 safeguard** | the fold is a property of the ORIGINAL window (row in `windows.npz`). `ProxyAttacker.fit(rows=…)` rejects any window placed in both folds and records the rows behind each model. `p_true` / `predict(rows=…)` refuse to score a window with a model trained on any version of it. The environment always passes the original rows | an unshaped version of a window can never train the model that scores a shaped version of the same window |

New and changed tests (all pass), with hand-calculated R2 examples:
- **Episode penalty:** B_max = 60,000 B, excess fractions 0 / 0.1 / 0.5 for 1,000 / 500 / 300 steps → −10 · 200 / 1,800 = −1.111.
- **Constant excess:** a constant 0.25 excess fraction costs −2.5.
- **Magnitude × duration:** 0.2 × 900 steps = 0.4 × 450 steps.
- **Oscillation:** an excess oscillating between 0 and 0.1 costs the same as a steady 0.05 (−0.5), whereas the old incremental form gave −90.
- **R1 and warm-up:** a default 1,800 s episode; a warm-up that is real, unscored and carries its bytes into the budget.
- **R3 fold safeguard:** fit-time rejection and score-time refusal.
- **Union proxy in the environment:** runs with the row checks active.

### 10.2 Proxy validation after R3

Fold assignment: 1,491 distinct original windows, 2 versions each, **0 windows with conflicting
folds**. Each round-0 model is trained on 650–838 examples covering 325–419 distinct windows.
The runtime row check was active for every proxy call of the run and never fired.

| Scored windows (held-out folds) | R3 union: event acc / bg acc | v1 random-only: event / bg | unshaped-trained: event / bg |
|---|---:|---:|---:|
| unshaped | **0.990** / 0.905 | 0.942 / 0.914 | 0.994 / 0.914 |
| uniform random | 0.948 / 0.907 | 0.954 / 0.910 | 0.860 / 0.740 |
| pad_medium | 0.938 / 0.866 | 0.943 / 0.872 | 0.814 / 0.630 |
| jitter_medium | 0.990 / 0.916 | 0.942 / 0.914 | 0.994 / 0.928 |
| dummy_low | 0.966 / 0.907 | 0.956 / 0.908 | 0.877 / 0.753 |
| dummy_medium | 0.937 / 0.908 | 0.924 / 0.908 | 0.607 / 0.514 |

- **Bias removed:** the I3 bias is gone. Event accuracy on unshaped windows rose from 0.942 to
  0.990, close to the unshaped-trained proxy (0.994), and robustness to shaping is kept.
- **Background:** background accuracy on unshaped windows is 0.9 points lower (0.905 vs 0.914).
- **Cross-fitting:** on the round-0 training data, in-fold accuracy is 1.000, against 0.990 / 0.965 (event) and
  0.905 / 0.904 (background) on held-out unshaped / random-shaped windows.

### 10.3 Before / after: reward decomposition (b = 0.5; episode-normalised means)

| Policy | Privacy before → after | Return before → after |
|---|---:|---:|
| no shaping | 0 → 0 (64/64 exact) | 0 → 0 |
| uniform random | 0.003 → 0.038 | 0.000 → 0.036 |
| marginal example | 0.012 → 0.049 | 0.009 → 0.046 |
| pad_low | 0.020 → 0.058 | 0.019 → 0.057 |
| pad_medium | 0.045 → **0.083** | 0.044 → 0.082 |
| jitter_low / medium | 0.000 / 0.000 → −0.003 / −0.005 | ≈ 0 → −0.004 / −0.005 |
| dummy_low | 0.006 → 0.034 | 0.004 → 0.032 |
| dummy_medium | 0.165 → 0.201 | −9.66 → −7.37 (budget −9.82 → −7.56) |
| combined_low | 0.034 → 0.078 | 0.032 → 0.075 |
| budget-aware heuristic | 0.077 → 0.086 | 0.072 → 0.082 |

- **Privacy terms are larger** because p₀ is now unbiased (higher), so reductions against it are
  larger. The ranking of the policies is unchanged.
- **Jitter** now scores slightly negative: the union proxy is marginally *more* accurate on jittered background windows (0.916 vs 0.905).
- **Pooled byte overhead is unchanged** (e.g. uniform random 21.1 %, dummy_medium 106.5 %).
- **Latency-bound violations:** 0.
- **Reproducibility:** fresh-process re-runs of 8 episodes × 2 policies are identical, and so is a proxy refit.
- **Labels:** relabelling left all observations identical (4 episodes of 1,800 s).

### 10.4 Before / after: budget penalty (R2)

Same continuous segments, after run. The old incremental form was computed offline:

| Policy | b | incremental (Gate 2) | time-integrated (R2) |
|---|---:|---:|---:|
| dummy_medium | 1.0 | −11.35 | −0.29 |
| dummy_medium | 0.5 | −50.01 | −9.78 |
| marginal example | 0.25 | −30.02 | −2.41 |
| uniform random | 0.25 | −3.41 | −0.12 |

In episodes, the budget term now equals −κ × the mean excess fraction (unit test). Violations are
reported separately as duration, maximum excess and time-integrated excess (`tables.md` §4). For
example, dummy_medium at b = 0.5 is over budget for 1,498 s of 1,800 s, with a maximum excess of 1.27
and a mean excess of 0.756, giving a budget term of −7.56.

### 10.5 Before / after: training / evaluation mismatch

Paired difference (continuous − episode) on the same segments; mean over 64 segments:

| Policy | b | Quantity | Before: 600 s zero-init | After: 1,800 s zero-init | After: 1,800 s + 600 s warm-up |
|---|---:|---|---:|---:|---:|
| uniform random | 0.5 | budget use | +0.186 | +0.063 | −0.005 |
| dummy_medium | 1.0 | budget use | +0.492 | +0.154 | −0.012 |
| dummy_medium | 1.0 | over-budget share | +0.392 | +0.087 | −0.064 |
| dummy_medium | 1.0 | budget term (κ·mean excess) | −0.269 | −0.035 | +0.078 |
| marginal example | 0.25 | budget term | −2.084 | −0.920 | −0.273 |
| heuristic | 1.0 | budget use | +0.370 | +0.131 | +0.009 |
| heuristic | 1.0 | **privacy** | **−0.021 (−14 %)** | **−0.004 (−2.5 %)** | +0.001 |
| heuristic | 0.5 | **privacy** | **−0.017 (−22 %)** | **−0.004 (−4.7 %)** | −0.008 |
| heuristic | 1.0 | dummy_medium share | 0.902 → 0.862 | 0.877 → 0.855 | 0.871 → 0.855 |

Findings:

1. **R1 removes most of the mismatch.** The paired difference in budget use falls by about
   two-thirds. The heuristic's privacy shortfall falls from 14–22 % to 2.5–5 %. That is now within
   noise: sd of the paired difference ≈ 0.025–0.03, so the standard error over 64 segments is ≈ 0.0035.
2. **The residual is confined to the first 600 s.** After that point the episode and continuous
   states agree (e.g. heuristic b = 1.0 budget use 0.853 vs 0.863; uniform b = 0.5 0.400 vs
   0.396). In the first 600 s the budget use is still about half its deployment value (heuristic
   b = 1.0: 0.49 vs 0.87). **Remaining initial-state mismatch: one third of the steps of every
   training episode start with a fresher budget than in deployment.**
3. **The same-policy warm-up removes the residual state mismatch.** Budget-use differences are
   ≤ 0.024 in magnitude, and the heuristic privacy differences (+0.001, −0.008, +0.003) are within noise.
   It uses real traffic and the same policy, so it introduces no fictitious bytes.
   Its costs:
   - **Compute:** 33 % more environment steps per episode.
   - **Unscored steps visible to PPO:** as implemented here, the warm-up steps are visible with
     reward 0. Because the observation has no clock, they look like scored states, which can bias
     the value function.
   - **Cleaner alternative:** run the warm-up inside `reset()` with the current policy (possible
     with in-process vector environments, D46). That keeps it out of the PPO buffer, but couples
     the environment to the model.

   Its effect on PPO training could not be validated without training.

### 10.6 Recommendation: **GO for the Gate 4 PPO pilot**

The approved design R1–R3 is implemented and re-validated, without the warm-up. Conditions:

1. **Episode design:** 1,800 s zero-initialised episodes (approved R1). The residual
   initial-state mismatch (first 600 s, ≈ 2.5–5 % of a budget-aware policy's privacy, within noise)
   is documented, not hidden.
2. **Mismatch check on every pilot checkpoint:** run the §10.5 diagnostic on the training blocks
   for each pilot checkpoint. If the policy's privacy or budget violations in continuous
   operation differ from episode mode by more than the noise level, switch to the same-policy
   warm-up. The internal `reset()` variant is recommended, and it would need your approval.
3. **Monitor padding exploitation (I4, now more visible):**
   - **Why:** with an unbiased p₀ the round-0 proxy credits pad_medium with 0.083 privacy at
     10 % overhead, about the same as the budget-aware heuristic at 48 %. M4 found padding
     ineffective against adaptive attackers, so a policy that learns to pad may be exploiting an
     RF-proxy weakness.
   - **What to track:** the padding share of the pilot's actions, and the change in privacy after
     each adversarial refit.
   - **Final check:** Gate 5's adaptive RF and CNN remain the deciding evaluation.
4. **Unchanged rules:** D44 weights unchanged; no test or validation data in the pilot beyond the
   approved validation-only checkpoint selection.

### 10.7 Files changed in the re-validation

| File | Change |
|---|---|
| `04_Implementation/rl/reward.py` | R2 time-integrated budget term; `episode_s` default 1,800 |
| `04_Implementation/rl/environment.py` | `Session` scored / warm-up split, R2 call, time-integrated excess metrics, original rows passed to the proxy; `ShapingEnv(policy_warmup_s=…)` (default 0) |
| `04_Implementation/rl/proxy.py` | R3 safeguard: `rows` in `fit`, `p_true`, `predict`; `train_rows` record |
| `05_Experiments/configs/ppo_shaping.yaml` | episode 1,800 s, `policy_warmup_s: 0`, R2 / R3 notes |
| `05_Experiments/configs/ppo_gate3_revalidation.yaml` (new) | re-validation configuration (the original `ppo_gate3.yaml` is unchanged) |
| `04_Implementation/run_gate3_validation.py` | union proxy plus v1 / naive comparisons, warm-up variant, phase-split mismatch, reproducibility phase |
| `04_Implementation/make_gate3_revalidation_tables.py` (new) | tables and before / after comparison |
| `tests/test_rl_environment.py` | R1–R3 tests (45 in the file) |

Regression suite: **315 passed** (`05_Experiments/logs/m5_gate3_reval_pytest.log`).
