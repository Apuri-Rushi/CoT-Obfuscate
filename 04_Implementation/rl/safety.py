"""CC-PPO action safety layer (approved 2026-11-27). The budget DEFINITION is unchanged (D44/R2):

    h_k   = added bytes (padding + dummy) in decision step k
    B_t   = sum_{k = t - W/dt + 1}^{t} h_k             (Session.history after step t)
    B_max = b * B_ref * W

Remaining budget at the start of step t (causal; uses completed steps only; step t - W/dt expires):

    R_t = B_max - sum_{k = t - W/dt + 1}^{t - 1} h_k

Level 1 - decision-time mask: action a is feasible iff  c_hat_t(a) <= R_t, with
    c_hat_t(a) = D_t(a) + P(a) * n_hat_t
    D_t(a)  = bytes of the defender's OWN pre-drawn dummy candidates in [t, t + dt) that a would accept
              (thinning variate < rate(a) / LAMBDA_MAX) - own randomness, not traffic information;
    P(a)    = padding maximum of a (0, 64, 128 B);
    n_hat_t = max number of outbound real packets in any 1 s bin of [t - 60, t) (original arrivals, < t).
  none and the jitter actions add no bytes and are always feasible; fallback action = none.

Level 2 - event-level hard guard inside the shaper: a dummy of size c (or the padding of one packet, cost
    c = min(size + req, max(size, cap)) - size) is executed only if  c <= R_t - (bytes already added in step t);
  otherwise the dummy is skipped / the packet is sent unpadded (all-or-nothing, never clipped).
  Hence B_t <= B_max after every step, under exactly the accounting above. Latency handling (50 ms clipping,
  violation count) is unchanged.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .actions import ACTIONS, LAMBDA_MAX, N_ACTIONS, NOOP, action_spec
from .shaping import PolicyShaper, StepStats

ALWAYS_FEASIBLE = tuple(a.index for a in ACTIONS if not a.pad_max_bytes and not a.dummy_rate_hz)


def remaining_budget(history: deque, window_steps: int, budget_bytes: float) -> float:
    """R_t from the per-step history BEFORE the current step is appended."""
    h = list(history)
    prev = h[-(window_steps - 1):] if window_steps > 1 else []
    return float(budget_bytes) - float(sum(prev))


def padding_cost(size: int, request: int, cap: int | None) -> int:
    new = int(size) + int(request)
    if cap is not None:
        new = min(new, max(int(size), int(cap)))
    return new - int(size)


class GuardedShaper(PolicyShaper):
    """``PolicyShaper`` with the level-2 guard. ``allowance`` (bytes, = R_t) must be set before each step."""

    def __init__(self, times, sizes, directions, draws, sim_cfg: dict):
        super().__init__(times, sizes, directions, draws, sim_cfg)
        self.cap = sim_cfg.get("max_packet_size")
        self.allowance = np.inf
        self.refused_bytes = 0
        self.refused_events = 0

    def dummy_cost(self, t: float, t_next: float, action) -> int:
        """D_t(a): bytes of own pre-drawn candidates in [t, t_next) that ``action`` would accept."""
        spec = action_spec(action)
        if not spec.dummy_rate_hz:
            return 0
        dr = self.draws
        lo = self.j
        hi = int(np.searchsorted(dr.cand_time, t_next, side="left"))
        acc = dr.cand_u[lo:hi] < spec.dummy_rate_hz / LAMBDA_MAX
        return int(dr.cand_size[lo:hi][acc].sum())

    def advance(self, t_end: float, action) -> StepStats:
        spec = action_spec(action)
        t_end = float(t_end)
        if t_end < self.clock:
            raise ValueError("decision times must be non-decreasing")
        r, dr = self.replay, self.draws
        ov = r.overhead
        pad0, dum0, dumb0 = ov.padding_bytes, ov.dummy_packets, ov.dummy_bytes
        vio0, clip0 = ov.latency_bound_violations, ov.clipped_delay_requests
        accept = spec.dummy_rate_hz / LAMBDA_MAX
        allow = float(self.allowance)
        used = 0
        st = StepStats()
        n, nc = len(self.times), dr.n_candidates
        while True:
            ti = self.times[self.i] if self.i < n else np.inf
            cj = dr.cand_time[self.j] if self.j < nc else np.inf
            if cj < t_end and cj <= ti:
                if dr.cand_u[self.j] < accept:
                    c = int(dr.cand_size[self.j])
                    if used + c <= allow + 1e-9:
                        r.inject_at(cj, c, 1)
                        used += c
                    else:
                        self.refused_bytes += c
                        self.refused_events += 1
                self.j += 1
            elif ti < t_end:
                pad = int(dr.pad[spec.pad_max_bytes][self.i]) if spec.pad_max_bytes else 0
                if pad:
                    c = padding_cost(self.sizes[self.i], pad, self.cap)
                    if used + c <= allow + 1e-9:
                        used += c
                    else:
                        self.refused_bytes += c
                        self.refused_events += 1
                        pad = 0
                delay = float(dr.jitter[spec.jitter_max_s][self.i]) if spec.jitter_max_s else 0.0
                out = r.step(pad_bytes=pad, delay_s=delay)
                lat = float(out[-1].time - ti)
                st.real_packets += 1
                st.latency_sum_s += lat
                st.latency_max_s = max(st.latency_max_s, lat)
                self.i += 1
            else:
                break
        st.padding_bytes = ov.padding_bytes - pad0
        st.dummy_packets = ov.dummy_packets - dum0
        st.dummy_bytes = ov.dummy_bytes - dumb0
        st.violations = ov.latency_bound_violations - vio0
        st.clipped_requests = ov.clipped_delay_requests - clip0
        if st.added_bytes != used:
            raise AssertionError(f"guard accounting mismatch: simulator {st.added_bytes} B vs guard {used} B")
        self.clock = t_end
        self.action_counts[spec.index] += 1
        return st


def outbound_rate_bound(times: np.ndarray, directions: np.ndarray, t: float, horizon_s: float = 60.0) -> int:
    """n_hat_t: max outbound real packets in any 1 s bin of [t - horizon, t) (original arrivals before t)."""
    lo, hi = np.searchsorted(times, [t - horizon_s, t], side="left")
    tt = times[lo:hi][directions[lo:hi] == 1]
    if tt.size == 0:
        return 0
    k = np.floor((tt - (t - horizon_s))).astype(int)
    return int(np.bincount(np.clip(k, 0, int(horizon_s) - 1)).max())


def action_mask(shaper: GuardedShaper, remaining: float, t: float, t_next: float, n_hat: int) -> np.ndarray:
    m = np.zeros(N_ACTIONS, dtype=bool)
    for a in ACTIONS:
        if a.index in ALWAYS_FEASIBLE:
            m[a.index] = True
            continue
        cost = shaper.dummy_cost(t, t_next, a.index) + (a.pad_max_bytes or 0) * n_hat
        m[a.index] = cost <= remaining + 1e-9
    m[NOOP] = True
    return m
