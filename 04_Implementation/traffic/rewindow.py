"""Re-cut windows from transformed device traces (obfuscation evaluation).

For every row of a processed ``windows.npz`` the window ``[anchor_ts - pre, anchor_ts + post)``
is cut again, with the ORIGINAL anchor and boundaries, from the transformed trace of the same
capture (packets selected by their *emission* time). Features come from the unchanged
``feature_extractor`` functions, so model inputs have exactly the original format:

* ``summary_X`` (39 features, RF) and ``sequence_X`` / ``sequence_mask`` (L x 3, CNN).
* Dummy packets are observed traffic: they enter both feature sets and have mask = 1 (D26).
  mask = 0 only marks zero-filled positions after the end of the window's packets.

Ground truth is stored in ``gt_*`` arrays (all listed in ``GROUND_TRUTH_KEYS``; they are in
``attackers.random_forest.METADATA_KEYS`` and are never model inputs). Boundary effects are
counted, never silently discarded: ``gt_real_left`` (real packets whose original time is inside
the window but whose emission is not) and ``gt_real_entered`` (the reverse). These packets are
not lost; they are emitted in the trace, just outside this window.

Metadata arrays are copied unchanged except ``device_mac``, which is dropped (private mapping,
PingPong AUA; not needed downstream).
"""
from __future__ import annotations

import numpy as np

from .feature_extractor import Window, sequence_features, summary_features

GROUND_TRUTH_KEYS = frozenset({
    "gt_seq_is_dummy", "gt_seq_orig_size", "gt_seq_added_delay",
    "gt_n_real", "gt_n_dummy", "gt_bytes", "gt_real_orig_bytes", "gt_padding_bytes",
    "gt_dummy_bytes", "gt_orig_n", "gt_orig_bytes", "gt_real_left", "gt_real_entered",
    "gt_added_latency_sum", "gt_added_latency_max", "gt_n_delayed",
})
FEATURE_KEYS = ("summary_X", "sequence_X", "sequence_mask", "sequence_truncated")
DROPPED_KEYS = ("device_mac",)


def rewindow(data: dict, transformed: dict[str, dict], original: dict[str, tuple],
             pre: float, post: float, seq_len: int) -> dict[str, np.ndarray]:
    """``transformed[capture_id]`` = emitted record from ``transform_trace``;
    ``original[capture_id]`` = (times, sizes, directions) of the untransformed trace."""
    n = len(data["anchor_ts"])
    L = int(seq_len)
    out = {k: v.copy() for k, v in data.items()
           if k not in FEATURE_KEYS and k not in DROPPED_KEYS and not k.startswith("gt_")}
    summ = np.zeros((n, np.asarray(data["summary_X"]).shape[1]), dtype="f8")
    seq = np.zeros((n, L, 3), dtype="f4")
    mask = np.zeros((n, L), dtype=bool)
    trunc = np.zeros(n, dtype="i8")
    g = {"gt_seq_is_dummy": np.zeros((n, L), dtype=bool),
         "gt_seq_orig_size": np.zeros((n, L), dtype="i8"),
         "gt_seq_added_delay": np.zeros((n, L), dtype="f8")}
    for k in ("gt_n_real", "gt_n_dummy", "gt_bytes", "gt_real_orig_bytes", "gt_padding_bytes",
              "gt_dummy_bytes", "gt_orig_n", "gt_orig_bytes", "gt_real_left", "gt_real_entered",
              "gt_n_delayed"):
        g[k] = np.zeros(n, dtype="i8")
    g["gt_added_latency_sum"] = np.zeros(n, dtype="f8")
    g["gt_added_latency_max"] = np.zeros(n, dtype="f8")

    for i in range(n):
        cid = str(data["capture_id"][i])
        rec, (ot, os_, _) = transformed[cid], original[cid]
        start = float(data["anchor_ts"][i]) - pre
        end = float(data["anchor_ts"][i]) + post
        a, b = np.searchsorted(rec["time"], [start, end], side="left")
        w = Window(times=rec["time"][a:b] - start, sizes=rec["size"][a:b],
                   directions=rec["direction"][a:b], duration=end - start)
        s, m, t = sequence_features(w, L)
        summ[i], seq[i], mask[i], trunc[i] = summary_features(w), s, m, t
        dummy = rec["is_dummy"][a:b]
        real = ~dummy
        k = min(b - a, L)
        g["gt_seq_is_dummy"][i, :k] = dummy[:k]
        g["gt_seq_orig_size"][i, :k] = rec["orig_size"][a:a + k]
        lat = rec["time"][a:b] - rec["orig_time"][a:b]           # NaN for dummies
        g["gt_seq_added_delay"][i, :k] = np.where(dummy[:k], 0.0, lat[:k])
        sizes = rec["size"][a:b]
        g["gt_n_real"][i] = int(real.sum())
        g["gt_n_dummy"][i] = int(dummy.sum())
        g["gt_bytes"][i] = int(sizes.sum())
        g["gt_real_orig_bytes"][i] = int(rec["orig_size"][a:b][real].sum())
        g["gt_padding_bytes"][i] = int(sizes[real].sum() - g["gt_real_orig_bytes"][i])
        g["gt_dummy_bytes"][i] = int(sizes[dummy].sum())
        k0, k1 = np.searchsorted(ot, [start, end], side="left")
        g["gt_orig_n"][i] = int(k1 - k0)
        g["gt_orig_bytes"][i] = int(os_[k0:k1].sum())
        oi = rec["orig_index"][a:b][real]
        inside = int(((oi >= k0) & (oi < k1)).sum())
        g["gt_real_left"][i] = int(k1 - k0) - inside
        g["gt_real_entered"][i] = len(oi) - inside
        rl = lat[real]
        g["gt_added_latency_sum"][i] = float(rl.sum()) if len(rl) else 0.0
        g["gt_added_latency_max"][i] = float(rl.max()) if len(rl) else 0.0
        g["gt_n_delayed"][i] = int((rl > 0).sum())

    out.update({"summary_X": summ, "sequence_X": seq, "sequence_mask": mask,
                "sequence_truncated": trunc, **g})
    return out
