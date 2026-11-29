"""Dummy-packet injection schedule (decision D30).

Timing: a homogeneous Poisson process with rate ``rate_hz`` per direction in ``directions``
(default outbound only) over a time span (the whole capture). Generated as
``N ~ Poisson(rate * T)`` followed by ``N`` sorted uniform times, which is the same process.
Timing is independent of the real packets, so dummies also fall in idle gaps
(TrafficReplay.inject_at).

Sizes: drawn with replacement from an empirical size distribution fitted on the protocol's
*training rows only* (``fit_size_distribution``), pooled over all training devices so the
dummy sizes carry no information about the device being protected.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DummyConfig:
    rate_hz: float
    directions: tuple[int, ...] = (1,)

    def __post_init__(self) -> None:
        if not float(self.rate_hz) >= 0:
            raise ValueError("rate_hz must be >= 0")
        if not self.directions or not set(self.directions) <= {1, -1}:
            raise ValueError("directions must be a non-empty subset of {+1, -1}")

    @classmethod
    def from_dict(cls, d: dict) -> "DummyConfig":
        return cls(rate_hz=float(d["rate_hz"]),
                   directions=tuple(int(x) for x in d.get("directions", (1,))))


@dataclass(frozen=True)
class SizeDistribution:
    """Empirical packet-size distribution per direction (sizes in bytes, with multiplicity)."""
    sizes: dict          # {direction: np.ndarray of int64}
    source: str          # human-readable provenance

    def sample(self, direction: int, n: int, rng: np.random.Generator) -> np.ndarray:
        pool = self.sizes.get(int(direction))
        if pool is None or len(pool) == 0:
            raise ValueError(f"no training sizes for direction {direction}")
        return rng.choice(pool, size=int(n), replace=True).astype("i8")

    def describe(self) -> dict:
        return {"source": self.source,
                **{f"dir{d:+d}": {"n": int(len(v)), "mean": float(np.mean(v)) if len(v) else None,
                                  "min": int(np.min(v)) if len(v) else None,
                                  "max": int(np.max(v)) if len(v) else None}
                   for d, v in sorted(self.sizes.items())}}


def fit_size_distribution(data: dict, train_rows: np.ndarray, source: str) -> SizeDistribution:
    """Packet sizes at real positions of ``sequence_X`` in ``train_rows`` only, per direction.

    Reads only ``sequence_X`` and ``sequence_mask``. Windows are disjoint in time within a
    capture (event and background windows never overlap), so no packet is counted twice."""
    rows = np.asarray(train_rows, dtype=bool)
    if not rows.any():
        raise ValueError("no training rows")
    seq = np.asarray(data["sequence_X"])[rows]
    mask = np.asarray(data["sequence_mask"], dtype=bool)[rows]
    size = seq[..., 1][mask].astype("i8")
    dirs = seq[..., 2][mask].astype("i1")
    return SizeDistribution({1: size[dirs == 1], -1: size[dirs == -1]}, source)


def poisson_schedule(t_start: float, t_end: float, rate_hz: float,
                     rng: np.random.Generator) -> np.ndarray:
    """Sorted event times of a homogeneous Poisson process on ``[t_start, t_end)``."""
    span = float(t_end) - float(t_start)
    if span < 0:
        raise ValueError("t_end must be >= t_start")
    n = int(rng.poisson(float(rate_hz) * span)) if rate_hz > 0 and span > 0 else 0
    return np.sort(float(t_start) + rng.uniform(0.0, span, size=n)) if n else np.zeros(0)


def dummy_schedule(t_start: float, t_end: float, cfg: DummyConfig, dist: SizeDistribution,
                   rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(times, sizes, directions) of all dummies, sorted by time (stable over directions)."""
    ts, ss, ds = [], [], []
    for d in sorted(cfg.directions, reverse=True):          # +1 first, fixed order
        t = poisson_schedule(t_start, t_end, cfg.rate_hz, rng)
        ts.append(t)
        ss.append(dist.sample(d, len(t), rng) if len(t) else np.zeros(0, dtype="i8"))
        ds.append(np.full(len(t), d, dtype="i1"))
    t, s, d = np.concatenate(ts), np.concatenate(ss).astype("i8"), np.concatenate(ds)
    order = np.argsort(t, kind="stable")
    return t[order], s[order], d[order]
