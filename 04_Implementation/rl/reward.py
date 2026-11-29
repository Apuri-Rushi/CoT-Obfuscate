"""Budget-constrained reward (D44, approved 2026-11-26 with modifications).

Per decision step ``t`` (interval ``[t, t + dt)``) the reward is the sum of five dimensionless
components. ``T`` = episode length in seconds, ``B_ref`` = reference added-bytes rate
(bytes / s) of the constant-rate ``dummy_medium`` condition on TRAINING data
(= 0.5 / s x mean training outbound dummy size), ``B_max`` = ``b * B_ref * W`` (bytes) is the
budget over the rolling window ``W`` for budget fraction ``b``.

1. privacy (unit: true-class probability, averaged over the episode's windows)
       r_priv = sum over windows w closing in this step of (p0(w) - p_pi(w)) / N_w
   p0 = proxy true-class probability of the UNSHAPED window, p_pi = of the shaped window,
   N_w = number of reward windows in the episode. The episode sum is the mean reduction of the
   proxy's true-class probability, in [-1, 1]; with no shaping it is exactly 0.
   The true class is used only here (environment side); it is never part of the observation.
2. budget (unit: budget-excess fraction, time-averaged over the episode; correction R2,
   approved 2026-11-27, replaces the incremental form of Gate 2)
       B_t = added bytes in the rolling window (t + dt - W, t + dt]   (current, not accumulated)
       E_t = max(0, B_t - B_max)
       r_budget = -kappa * (E_t / B_max) / (T / dt)
   The penalty integrates magnitude x duration: an excess fraction x held for the whole episode
   costs kappa * x, held for 10 % of it costs 0.1 * kappa * x. Upward fluctuations of the rolling
   sum are not accumulated. The per-step definition is the same for training episodes and
   continuous evaluation runs (T is the training-episode length, a fixed normaliser).
3. waste (unit: episode added bytes / bytes of a full-episode dummy_medium)
       r_waste = -eps * added_bytes_t / (B_ref * T)
   A full episode of constant dummy_medium costs eps; discourages spending inside the budget.
4. latency (unit: mean added latency / L_ref, averaged over steps)
       r_lat = -lam * (latency_sum_t / n_real_t) / L_ref / (T / dt)   (0 if no real packet)
   L_ref = 10 ms (medium jitter, D29). Latency is hard-bounded at 50 ms by the simulator.
5. constraint (unit: count)
       r_viol = -c_viol * (latency-bound violations in the step)

No-shaping baseline: every component is exactly 0, so its return is 0.
Weights (kappa = 10, eps = 0.01, lam = 0.01, c_viol = 1) are fixed in the configuration; they
are checked against no-shaping, random and fixed-action policies on TRAINING data before PPO
training and are never changed using test results.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

COMPONENTS = ("privacy", "budget", "waste", "latency", "violation")


@dataclass(frozen=True)
class RewardConfig:
    budget_fraction: float          # b
    b_ref_bytes_per_s: float        # B_ref
    budget_window_s: float = 600.0  # W
    episode_s: float = 1800.0       # T (R1; Gate 2 used 600 s)
    decision_s: float = 1.0         # dt
    kappa: float = 10.0
    eps: float = 0.01
    lam_latency: float = 0.01
    latency_ref_s: float = 0.010
    c_violation: float = 1.0

    def __post_init__(self) -> None:
        for k in ("budget_fraction", "b_ref_bytes_per_s", "budget_window_s", "episode_s", "decision_s",
                  "latency_ref_s"):
            if not float(getattr(self, k)) > 0:
                raise ValueError(f"{k} must be > 0")
        for k in ("kappa", "eps", "lam_latency", "c_violation"):
            if not float(getattr(self, k)) >= 0:
                raise ValueError(f"{k} must be >= 0")
        steps = self.episode_s / self.decision_s
        if abs(steps - round(steps)) > 1e-9 or abs(self.budget_window_s / self.decision_s
                                                    - round(self.budget_window_s / self.decision_s)) > 1e-9:
            raise ValueError("episode_s and budget_window_s must be multiples of decision_s")

    @property
    def budget_bytes(self) -> float:
        return self.budget_fraction * self.b_ref_bytes_per_s * self.budget_window_s

    @property
    def episode_steps(self) -> int:
        return int(round(self.episode_s / self.decision_s))

    @property
    def window_steps(self) -> int:
        return int(round(self.budget_window_s / self.decision_s))

    def as_dict(self) -> dict:
        return {**asdict(self), "budget_bytes": self.budget_bytes}


def privacy_term(p0, p_pi, n_windows: int) -> float:
    p0, p_pi = np.asarray(p0, dtype="f8"), np.asarray(p_pi, dtype="f8")
    if p0.shape != p_pi.shape:
        raise ValueError("p0 and p_pi must have the same shape")
    if p0.size == 0 or n_windows <= 0:
        return 0.0
    if np.any((p0 < 0) | (p0 > 1) | (p_pi < 0) | (p_pi > 1)):
        raise ValueError("probabilities must lie in [0, 1]")
    return float((p0 - p_pi).sum() / n_windows)


def excess(rolling_bytes: float, cfg: RewardConfig) -> float:
    return max(0.0, float(rolling_bytes) - cfg.budget_bytes)


def budget_term(excess_now: float, cfg: RewardConfig) -> float:
    if excess_now < 0:
        raise ValueError("excess must be >= 0")
    return -cfg.kappa * (float(excess_now) / cfg.budget_bytes) / cfg.episode_steps


def waste_term(added_bytes: float, cfg: RewardConfig) -> float:
    return -cfg.eps * float(added_bytes) / (cfg.b_ref_bytes_per_s * cfg.episode_s)


def latency_term(latency_sum_s: float, n_real: int, cfg: RewardConfig) -> float:
    if n_real <= 0:
        return 0.0
    return -cfg.lam_latency * (float(latency_sum_s) / n_real) / cfg.latency_ref_s / cfg.episode_steps


def violation_term(violations: int, cfg: RewardConfig) -> float:
    return -cfg.c_violation * float(violations)


def step_reward(*, p0, p_pi, n_windows: int, excess_now: float, added_bytes: float,
                latency_sum_s: float, n_real: int, violations: int, cfg: RewardConfig) -> tuple[float, dict]:
    comp = {"privacy": privacy_term(p0, p_pi, n_windows),
            "budget": budget_term(excess_now, cfg),
            "waste": waste_term(added_bytes, cfg),
            "latency": latency_term(latency_sum_s, n_real, cfg),
            "violation": violation_term(violations, cfg)}
    total = float(sum(comp.values()))
    if not np.isfinite(total):
        raise FloatingPointError(f"non-finite reward {comp}")
    return total, comp
