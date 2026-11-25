"""Sequence inputs for the 1D-CNN attacker (Milestone 2).

Model input is built ONLY from ``sequence_X`` (n, L, 3: iat seconds, size bytes, direction ±1)
and ``sequence_mask`` (n, L). No metadata array (device, MAC, capture, timestamps, scenario,
split, position, ...) enters the input tensor.

Channels of the input tensor (n, 4, L):
    0  log1p(iat_ms)        standardised with training-row statistics (real positions only)
    1  size / 1514          standardised with training-row statistics (real positions only)
    2  direction            raw ±1
    3  mask                 1 real packet, 0 padding
Padded positions are exactly 0 in every channel.

Row selection reuses ``attackers.random_forest.select_rows`` so the CNN sees exactly the RF
rows (verified devices, one window kind, empty windows excluded) and the same class order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from attackers.random_forest import select_rows
from traffic.preprocessing import temporal_split

SIZE_DIVISOR = 1514.0
INPUT_CHANNELS = ("log1p_iat_ms", "size_div_1514", "direction", "mask")
_NORMALISED = (0, 1)


def sequence_inputs(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Fit-free transform of the stored sequences. Returns (x (n,4,L) float32, mask (n,L) bool).
    Reads only ``sequence_X`` and ``sequence_mask``."""
    seq = np.asarray(data["sequence_X"], dtype="f8")
    mask = np.asarray(data["sequence_mask"], dtype=bool)
    if seq.ndim != 3 or seq.shape[2] != 3 or mask.shape != seq.shape[:2]:
        raise ValueError("expected sequence_X (n,L,3) and sequence_mask (n,L)")
    if np.any(seq[..., 0][mask] < 0):
        raise ValueError("negative inter-arrival time")
    x = np.zeros((seq.shape[0], 4, seq.shape[1]), dtype="f8")
    x[:, 0, :] = np.log1p(seq[..., 0] * 1000.0)
    x[:, 1, :] = seq[..., 1] / SIZE_DIVISOR
    x[:, 2, :] = seq[..., 2]
    x[:, 3, :] = 1.0
    x *= mask[:, None, :]                     # padding exactly zero in every channel
    return x.astype("f4"), mask


@dataclass(frozen=True)
class NormStats:
    mean: tuple[float, float]
    std: tuple[float, float]
    n_positions: int

    def as_dict(self) -> dict:
        return {"channels": [INPUT_CHANNELS[c] for c in _NORMALISED], "mean": list(self.mean),
                "std": list(self.std), "n_real_positions": self.n_positions}


def fit_norm(x: np.ndarray, mask: np.ndarray, rows: np.ndarray) -> NormStats:
    """Mean/std of channels 0 and 1 over real packet positions of ``rows`` only."""
    rows = np.asarray(rows, dtype=bool)
    if not rows.any():
        raise ValueError("cannot fit normalisation on zero rows")
    m = mask[rows]
    if not m.any():
        raise ValueError("training rows contain no real packets")
    vals = x[rows][:, list(_NORMALISED), :].transpose(0, 2, 1)[m]        # (positions, 2)
    mean = vals.mean(axis=0)
    std = vals.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    return NormStats(tuple(float(v) for v in mean), tuple(float(v) for v in std), int(m.sum()))


def apply_norm(x: np.ndarray, mask: np.ndarray, stats: NormStats) -> np.ndarray:
    """Standardise channels 0/1 at real positions; padding stays exactly 0."""
    out = x.copy()
    for i, c in enumerate(_NORMALISED):
        out[:, c, :] = (out[:, c, :] - stats.mean[i]) / stats.std[i]
    out *= mask[:, None, :]
    return out.astype("f4")


def encode_labels(devices: np.ndarray, labels: list[str]) -> np.ndarray:
    index = {lab: i for i, lab in enumerate(labels)}
    unknown = sorted(set(devices.tolist()) - set(index))
    if unknown:
        raise ValueError(f"labels not in class list: {unknown}")
    return np.array([index[d] for d in devices], dtype="i8")


def balanced_class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """n / (k * count_c), identical to scikit-learn's class_weight='balanced'."""
    counts = np.bincount(y, minlength=n_classes).astype("f8")
    if np.any(counts == 0):
        raise ValueError("a class has no training rows")
    return (len(y) / (n_classes * counts)).astype("f4")


def local_validation_split(data: dict, local_rows: np.ndarray, fractions, guard: int
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic local-only train/validation split for the remote-holdout mode.

    Within every capture, windows are ordered by event position and assigned with
    ``traffic.preprocessing.temporal_split`` (the same rule as the frozen within-session split).
    Returns boolean masks (train_part, val_part), both subsets of ``local_rows`` and disjoint.
    The number of events per capture is counted over ALL event windows of that capture in the
    dataset (including excluded empty ones), so the cut points match the frozen rule.
    Only ``capture_id``, ``kind`` and ``position`` are read; nothing is modified.
    """
    local_rows = np.asarray(local_rows, dtype=bool)
    train_part = np.zeros_like(local_rows)
    val_part = np.zeros_like(local_rows)
    for cid in np.unique(data["capture_id"][local_rows]):
        in_cap = data["capture_id"] == cid
        n_events = int((in_cap & (data["kind"] == "event")).sum())
        sel = in_cap & local_rows
        parts = temporal_split(data["position"][sel], n_events, tuple(fractions), int(guard))
        idx = np.flatnonzero(sel)
        train_part[idx[parts == "train"]] = True
        val_part[idx[parts == "val"]] = True
    assert not (train_part & val_part).any()
    return train_part, val_part


def protocol_rows(data: dict, mode: str, kind: str, exclude_empty: bool = True,
                  holdout_validation: dict | None = None) -> dict:
    """Row masks for one protocol, built on the RF selection.

    within_session : train / val / test from the frozen split.
    remote_holdout : 'train_all' (all eligible local rows), 'test' (remote rows) and the
                     local-only 'select_train' / 'select_val' parts used for epoch selection.
    """
    sel = select_rows(data, mode, kind, exclude_empty)
    masks = dict(sel["masks"])
    out = {"labels": sel["labels"], "excluded_empty": sel["excluded_empty"],
           "dropped_classes": sel["dropped_classes"]}
    if mode == "within_session":
        out["masks"] = {"train": masks["train"], "val": masks["val"], "test": masks["test"]}
    else:
        hv = holdout_validation or {"fractions": [0.6, 0.2, 0.2], "guard_events": 1}
        tr, va = local_validation_split(data, masks["train"], hv["fractions"], hv["guard_events"])
        out["masks"] = {"train_all": masks["train"], "select_train": tr, "select_val": va,
                        "test": masks["test"]}
        if (masks["test"] & masks["train"]).any() or (data["scenario"][tr | va] != "local-phone").any():
            raise AssertionError("remote test rows leaked into local training/validation rows")
    return out
