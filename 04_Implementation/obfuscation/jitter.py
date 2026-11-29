"""Timing-jitter requests (decision D29).

delay_i ~ Uniform[0, max_delay_s] for packets whose direction is in ``directions`` (default
outbound only), 0 otherwise. Delays are non-negative by construction: a shaper cannot emit a
packet before it exists. TrafficReplay turns requests into emission times (per-direction FIFO,
serialisation gap, latency bound), so the realised added latency can exceed the request when
packets queue; original timestamps are kept by the replay (``orig_time``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JitterConfig:
    max_delay_s: float
    directions: tuple[int, ...] = (1,)

    def __post_init__(self) -> None:
        if not float(self.max_delay_s) >= 0:
            raise ValueError("max_delay_s must be >= 0")
        if not self.directions or not set(self.directions) <= {1, -1}:
            raise ValueError("directions must be a non-empty subset of {+1, -1}")

    @classmethod
    def from_dict(cls, d: dict) -> "JitterConfig":
        return cls(max_delay_s=float(d["max_delay_s"]),
                   directions=tuple(int(x) for x in d.get("directions", (1,))))


def jitter_requests(directions: np.ndarray, cfg: JitterConfig,
                    rng: np.random.Generator) -> np.ndarray:
    """Requested delay (seconds, float64 >= 0) for every packet of a trace."""
    directions = np.asarray(directions)
    delay = rng.uniform(0.0, float(cfg.max_delay_s), size=len(directions))
    return np.where(np.isin(directions, cfg.directions), delay, 0.0)
