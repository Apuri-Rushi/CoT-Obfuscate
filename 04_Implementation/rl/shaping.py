"""Policy-driven shaping of one device trace through ``TrafficReplay``.

The policy chooses an action at every decision time ``t_k = t0 + k * dt``; the action governs
``[t_k, t_k + dt)``:

* real packets whose ORIGINAL time is in the interval get the action's padding / jitter request
  (pre-drawn per packet and per level, see ``ShapingDraws``; outbound only);
* dummy candidates (one Poisson stream of rate ``LAMBDA_MAX``, outbound, sizes from the
  training-only size distribution, D30) in the interval are accepted with probability
  ``rate(action) / LAMBDA_MAX`` and injected with ``TrafficReplay.inject_at``.

Ordering inside an interval is the one of ``obfuscation.transform.transform_trace``: a dummy
scheduled at or before a real packet's original time is injected first. All requests go through
the existing simulator, so the 10 Mbit/s serialisation, 1514-byte padding cap, 50 ms clipping of
requested delays and the latency-violation count (D27, D31) apply unchanged. With the ``none``
action everywhere the emitted trace equals the original trace exactly.

Randomness is pre-drawn and independent of the actions (common random numbers): two policies run
on the same draws differ only through their decisions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from obfuscation.dummy import SizeDistribution, poisson_schedule
from obfuscation.jitter import JitterConfig, jitter_requests
from obfuscation.padding import PaddingConfig, padding_requests
from obfuscation.seeding import generator
from traffic.traffic_replay import TrafficReplay

from .actions import DIRECTIONS, JITTER_LEVELS_S, LAMBDA_MAX, N_ACTIONS, PAD_LEVELS_BYTES, action_spec


@dataclass(frozen=True)
class ShapingDraws:
    pad: dict            # {P: int64 request per packet (0 for inbound)}
    jitter: dict         # {J: float64 request per packet (0 for inbound)}
    cand_time: np.ndarray
    cand_size: np.ndarray
    cand_u: np.ndarray   # U[0, 1) thinning variates

    @property
    def n_candidates(self) -> int:
        return len(self.cand_time)


def make_draws(sizes, directions, t_start: float, t_end: float, size_dist: SizeDistribution,
               seed: int, keys: tuple) -> ShapingDraws:
    """All random requests for one trace segment; streams keyed ``(seed, *keys, mechanism)``."""
    keys = tuple(str(k) for k in keys)
    sizes = np.asarray(sizes, dtype="i8")
    directions = np.asarray(directions, dtype="i1")
    pad = {P: padding_requests(sizes, directions, PaddingConfig("uniform", max_bytes=P, directions=DIRECTIONS),
                               generator(seed, *keys, f"pad{P}"))
           for P in PAD_LEVELS_BYTES}
    jit = {J: jitter_requests(directions, JitterConfig(J, directions=DIRECTIONS),
                              generator(seed, *keys, f"jitter{J}"))
           for J in JITTER_LEVELS_S}
    rng = generator(seed, *keys, "dummy_candidates")
    ct = poisson_schedule(t_start, t_end, LAMBDA_MAX, rng)
    if len(DIRECTIONS) != 1 or DIRECTIONS[0] != 1:
        raise NotImplementedError("dummy candidates are outbound only (D30)")
    cs = size_dist.sample(1, len(ct), rng) if len(ct) else np.zeros(0, dtype="i8")
    cu = rng.uniform(0.0, 1.0, len(ct))
    return ShapingDraws(pad, jit, ct, cs, cu)


@dataclass
class StepStats:
    real_packets: int = 0
    padding_bytes: int = 0
    dummy_packets: int = 0
    dummy_bytes: int = 0
    latency_sum_s: float = 0.0
    latency_max_s: float = 0.0
    violations: int = 0
    clipped_requests: int = 0

    @property
    def added_bytes(self) -> int:
        return self.padding_bytes + self.dummy_bytes


class PolicyShaper:
    """Step-wise shaping of one trace segment (real packets with times in ``[t_start, t_end)``)."""

    def __init__(self, times, sizes, directions, draws: ShapingDraws, sim_cfg: dict):
        self.times = np.asarray(times, dtype="f8")
        self.sizes = np.asarray(sizes, dtype="i8")
        self.directions = np.asarray(directions, dtype="i1")
        if len(draws.pad[PAD_LEVELS_BYTES[0]]) != len(self.times):
            raise ValueError("draws do not match the trace")
        self.draws = draws
        self.replay = TrafficReplay.from_config(self.times, self.sizes, self.directions, {"simulator": sim_cfg})
        self.i = 0                      # next real packet
        self.j = 0                      # next dummy candidate
        self.clock = -np.inf            # end of the last processed interval
        self.action_counts = np.zeros(N_ACTIONS, dtype="i8")

    def advance(self, t_end: float, action) -> StepStats:
        """Apply ``action`` to everything scheduled before ``t_end`` that is not yet processed."""
        spec = action_spec(action)
        t_end = float(t_end)
        if t_end < self.clock:
            raise ValueError("decision times must be non-decreasing")
        r, dr = self.replay, self.draws
        ov = r.overhead
        pad0, dum0, dumb0 = ov.padding_bytes, ov.dummy_packets, ov.dummy_bytes
        vio0, clip0 = ov.latency_bound_violations, ov.clipped_delay_requests
        accept = spec.dummy_rate_hz / LAMBDA_MAX
        st = StepStats()
        n, nc = len(self.times), dr.n_candidates
        while True:
            ti = self.times[self.i] if self.i < n else np.inf
            cj = dr.cand_time[self.j] if self.j < nc else np.inf
            if cj < t_end and cj <= ti:                      # dummy first at equal times (as transform_trace)
                if dr.cand_u[self.j] < accept:
                    r.inject_at(cj, int(dr.cand_size[self.j]), 1)
                self.j += 1
            elif ti < t_end:
                pad = int(dr.pad[spec.pad_max_bytes][self.i]) if spec.pad_max_bytes else 0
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
        self.clock = t_end
        self.action_counts[spec.index] += 1
        return st

    @property
    def done(self) -> bool:
        return self.i >= len(self.times) and self.j >= self.draws.n_candidates

    def emitted_record(self) -> dict:
        return self.replay.emitted_record()
