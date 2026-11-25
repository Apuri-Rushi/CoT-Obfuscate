"""Fit-free feature extraction for traffic windows.

Inputs are only what a passive observer of encrypted traffic can see per packet:
time, size and direction (relative to the device). No payload, port or address
information enters the features.

Nothing here is fitted to data, so these functions cannot leak information between
splits. Any normalisation is done later in ``preprocessing`` and fitted on the
training split only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OUTBOUND, INBOUND = 1, -1
_DIRECTIONS = (("all", None), ("out", OUTBOUND), ("in", INBOUND))
_PER_DIRECTION = (
    "count", "bytes", "size_mean", "size_std", "size_min", "size_max",
    "size_p25", "size_p50", "size_p75", "iat_mean", "iat_std", "iat_max",
)
SUMMARY_FEATURE_NAMES: tuple[str, ...] = tuple(
    f"{d}_{name}" for d, _ in _DIRECTIONS for name in _PER_DIRECTION
) + ("first_pkt_offset", "last_pkt_offset", "out_byte_fraction")
SEQUENCE_CHANNELS: tuple[str, ...] = ("iat", "size", "direction")


@dataclass(frozen=True)
class Window:
    """Packets of one device inside one time window.

    times       seconds relative to the window start, non-decreasing
    sizes       packet sizes in bytes
    directions  +1 outbound (device -> network), -1 inbound
    duration    window length in seconds
    """
    times: np.ndarray
    sizes: np.ndarray
    directions: np.ndarray
    duration: float

    def __post_init__(self) -> None:
        n = len(self.times)
        if len(self.sizes) != n or len(self.directions) != n:
            raise ValueError("times, sizes and directions must have equal length")
        if n and np.any(np.diff(self.times) < 0):
            raise ValueError("times must be non-decreasing")
        if n and not np.isin(self.directions, (OUTBOUND, INBOUND)).all():
            raise ValueError("directions must be +1 or -1")


def _direction_stats(times: np.ndarray, sizes: np.ndarray) -> list[float]:
    """12 statistics; all zeros for an empty direction (``count`` disambiguates)."""
    n = len(sizes)
    if n == 0:
        return [0.0] * len(_PER_DIRECTION)
    s = sizes.astype("f8")
    p25, p50, p75 = np.percentile(s, [25, 50, 75])
    iat = np.diff(times) if n > 1 else np.zeros(0)
    return [
        float(n), float(s.sum()), float(s.mean()), float(s.std()), float(s.min()),
        float(s.max()), float(p25), float(p50), float(p75),
        float(iat.mean()) if iat.size else 0.0,
        float(iat.std()) if iat.size else 0.0,
        float(iat.max()) if iat.size else 0.0,
    ]


def summary_features(w: Window) -> np.ndarray:
    """Fixed-length vector in ``SUMMARY_FEATURE_NAMES`` order (for RF-style attackers).

    std is the population std (ddof=0); percentiles use NumPy's default linear
    interpolation. Offsets for an empty window are 0.
    """
    out: list[float] = []
    for _, d in _DIRECTIONS:
        m = slice(None) if d is None else (w.directions == d)
        out += _direction_stats(w.times[m], w.sizes[m])
    n = len(w.times)
    total = float(w.sizes.sum()) if n else 0.0
    out_bytes = float(w.sizes[w.directions == OUTBOUND].sum()) if n else 0.0
    out += [
        float(w.times[0]) if n else 0.0,
        float(w.times[-1]) if n else 0.0,
        out_bytes / total if total > 0 else 0.0,
    ]
    return np.asarray(out, dtype="f8")


def sequence_features(w: Window, max_len: int) -> tuple[np.ndarray, np.ndarray, int]:
    """First ``max_len`` packets as a ``(max_len, 3)`` float32 array (for 1D-CNN attackers).

    Channels: ``iat`` (gap to previous packet; the first packet's gap is measured from
    the window start), ``size`` (bytes) and ``direction`` (+1/-1). Rows past the end are
    zero-padded. Returns ``(sequence, mask, n_truncated)``.
    """
    if max_len <= 0:
        raise ValueError("max_len must be positive")
    n = min(len(w.times), max_len)
    seq = np.zeros((max_len, len(SEQUENCE_CHANNELS)), dtype="f4")
    mask = np.zeros(max_len, dtype=bool)
    if n:
        t = w.times[:n]
        seq[:n, 0] = np.diff(t, prepend=0.0)
        seq[:n, 1] = w.sizes[:n]
        seq[:n, 2] = w.directions[:n]
        mask[:n] = True
    return seq, mask, max(len(w.times) - max_len, 0)
