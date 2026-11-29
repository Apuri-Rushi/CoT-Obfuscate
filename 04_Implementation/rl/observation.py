"""Causal observation vector for the shaping policy (D43).

At decision time ``t`` the policy receives 28 values computed ONLY from

* the device's REAL packets whose original time is strictly before ``t`` (both directions;
  the shaper sits on the device's path, so it sees them when they are produced), and
* its own shaping history (bytes it added; its rolling budget use; its previous action).

It never receives device identity, capture id, labels, event / window / anchor times,
ground-truth (``gt_*``, ``is_dummy``) arrays, future packets or an episode clock.
``TrafficObserver`` is constructed from ``times, sizes, directions`` only, so it cannot
access any of those.

======  ======================================================================  =========
index   feature                                                                 transform
======  ======================================================================  =========
0-11    for h in (1, 10, 60) s: out count, in count, out bytes, in bytes in      log1p
        ``[t - h, t)``  (order: h=1 [out_n, in_n, out_b, in_b], h=10 ..., h=60)
12-13   mean, sd (ddof=0) of real packet sizes in ``[t - 60, t)`` (0 if none)    bytes
14-15   mean, sd of log(IAT + 1e-4 s) between consecutive real packets in        log-s
        ``[t - 60, t)`` (0 if fewer than 2 packets)
16      log1p(min(time since last real packet before t, 600 s)); 600 if none     log1p-s
17-18   bytes this shaper added in the last 10 s and 60 s                        log1p
19      rolling ``budget_window_s`` added bytes / budget ``B_max`` (clipped 0..3)  ratio
20-27   previous action, one-hot (``none`` at the start)                         0/1
======  ======================================================================  =========

Normalisation: features 0-18 are z-scored with mean / sd fitted on training-block rollouts
only (``ObservationNormaliser.fit``); 19 (already a dimensionless ratio) and 20-27 (one-hot)
are passed unchanged. Normalised values are clipped to [-10, 10].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .actions import N_ACTIONS

HORIZONS_S: tuple[float, ...] = (1.0, 10.0, 60.0)
STATS_HORIZON_S = 60.0
GAP_CAP_S = 600.0
IAT_FLOOR_S = 1e-4
BUDGET_CLIP = 3.0
N_TRAFFIC = 4 * len(HORIZONS_S) + 4 + 1          # 17
N_OWN = 3
OBS_DIM = N_TRAFFIC + N_OWN + N_ACTIONS          # 28
N_ZSCORED = N_TRAFFIC + 2                        # 19: features 0..18
CLIP = 10.0

FEATURE_NAMES: tuple[str, ...] = tuple(
    f"{q}_{int(h)}s" for h in HORIZONS_S for q in ("out_n", "in_n", "out_bytes", "in_bytes")
) + ("size_mean_60s", "size_sd_60s", "log_iat_mean_60s", "log_iat_sd_60s", "since_last_pkt",
     "added_bytes_10s", "added_bytes_60s", "budget_used") + tuple(f"prev_action_{i}" for i in range(N_ACTIONS))
assert len(FEATURE_NAMES) == OBS_DIM == 28


class TrafficObserver:
    """Causal statistics of one real-packet trace (original times; sorted)."""

    def __init__(self, times, sizes, directions):
        t = np.asarray(times, dtype="f8")
        s = np.asarray(sizes, dtype="f8")
        d = np.asarray(directions, dtype="i1")
        if len(t) != len(s) or len(t) != len(d):
            raise ValueError("times, sizes and directions must have equal length")
        if len(t) and np.any(np.diff(t) < 0):
            raise ValueError("times must be sorted")
        self._t, self._s = t, s
        self._dir = {}
        for k in (1, -1):
            m = d == k
            self._dir[k] = (t[m], np.concatenate([[0.0], np.cumsum(s[m])]))
        self._cs = np.concatenate([[0.0], np.cumsum(s)])
        self._cs2 = np.concatenate([[0.0], np.cumsum(s * s)])
        li = np.log(np.diff(t) + IAT_FLOOR_S) if len(t) > 1 else np.zeros(0)
        self._li = li                                         # li[k] = gap between packet k and k+1
        self._cl = np.concatenate([[0.0], np.cumsum(li)])
        self._cl2 = np.concatenate([[0.0], np.cumsum(li * li)])

    def features(self, t: float) -> np.ndarray:
        """The 17 traffic features at decision time ``t`` (uses packets with time < t only)."""
        t = float(t)
        out = np.zeros(N_TRAFFIC, dtype="f8")
        j = 0
        for h in HORIZONS_S:
            for k in (1, -1):
                tk, cb = self._dir[k]
                lo, hi = np.searchsorted(tk, [t - h, t], side="left")
                out[j] = np.log1p(hi - lo)
                out[j + 2] = np.log1p(cb[hi] - cb[lo])
                j += 1
            j += 2
        lo, hi = np.searchsorted(self._t, [t - STATS_HORIZON_S, t], side="left")
        n = hi - lo
        if n:
            mean = (self._cs[hi] - self._cs[lo]) / n
            var = max((self._cs2[hi] - self._cs2[lo]) / n - mean * mean, 0.0)
            out[12], out[13] = mean, np.sqrt(var)
        if n >= 2:                                    # gaps between packets lo..hi-1: li[lo:hi-1]
            m = n - 1
            mean = (self._cl[hi - 1] - self._cl[lo]) / m
            var = max((self._cl2[hi - 1] - self._cl2[lo]) / m - mean * mean, 0.0)
            out[14], out[15] = mean, np.sqrt(var)
        gap = (t - self._t[hi - 1]) if hi > 0 else GAP_CAP_S
        out[16] = np.log1p(min(gap, GAP_CAP_S))
        return out


def own_features(added_10s: float, added_60s: float, rolling_bytes: float, budget_bytes: float) -> np.ndarray:
    used = rolling_bytes / budget_bytes if budget_bytes > 0 else 0.0
    return np.array([np.log1p(max(added_10s, 0.0)), np.log1p(max(added_60s, 0.0)),
                     min(max(used, 0.0), BUDGET_CLIP)], dtype="f8")


def raw_observation(traffic: np.ndarray, own: np.ndarray, prev_action: int) -> np.ndarray:
    onehot = np.zeros(N_ACTIONS, dtype="f8")
    onehot[int(prev_action)] = 1.0
    v = np.concatenate([traffic, own, onehot])
    assert v.shape == (OBS_DIM,)
    return v


@dataclass(frozen=True)
class ObservationNormaliser:
    mean: np.ndarray        # (N_ZSCORED,)
    std: np.ndarray         # (N_ZSCORED,)
    n_samples: int
    source: str

    @classmethod
    def identity(cls) -> "ObservationNormaliser":
        return cls(np.zeros(N_ZSCORED), np.ones(N_ZSCORED), 0, "identity (no normalisation)")

    @classmethod
    def fit(cls, raw: np.ndarray, source: str) -> "ObservationNormaliser":
        """Fit on raw observations collected from TRAINING-block rollouts only."""
        raw = np.asarray(raw, dtype="f8")
        if raw.ndim != 2 or raw.shape[1] != OBS_DIM or len(raw) < 2:
            raise ValueError("need an (n >= 2, 28) array of raw observations")
        x = raw[:, :N_ZSCORED]
        mean, std = x.mean(0), x.std(0)
        std = np.where(std > 1e-8, std, 1.0)          # constant features stay centred, not scaled
        return cls(mean, std, int(len(raw)), source)

    def apply(self, raw: np.ndarray) -> np.ndarray:
        v = np.array(raw, dtype="f8", copy=True)
        v[..., :N_ZSCORED] = (v[..., :N_ZSCORED] - self.mean) / self.std
        return np.clip(v, -CLIP, CLIP).astype("f4")

    def as_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "n_samples": self.n_samples,
                "source": self.source, "feature_names": list(FEATURE_NAMES[:N_ZSCORED])}

    @classmethod
    def from_dict(cls, d: dict) -> "ObservationNormaliser":
        return cls(np.asarray(d["mean"], dtype="f8"), np.asarray(d["std"], dtype="f8"),
                   int(d["n_samples"]), str(d["source"]))
