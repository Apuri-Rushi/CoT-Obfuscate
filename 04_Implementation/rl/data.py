"""Training / validation blocks and reward windows for the shaping environment (D41, L1).

Within-session splits are contiguous time blocks inside every capture (train, guard, val, guard,
test). A *block* is the part of one capture's trace that belongs to ONE split:

* train block: ``[capture start, start of the first non-train window)``
* val block:   ``[end of the last window before the first val window, start of the first
  non-val window after it)``

Every block is checked so that no window of another split overlaps it, and only the packets
inside the block are copied into it. A training environment built from train blocks therefore
never holds validation, guard or test traffic, and never holds remote-phone captures.

Reward windows are the protocol rows (``evaluation.adaptive.protocol_parts``: verified devices,
non-empty windows, both window kinds) of the block's split. Their labels and unshaped features
are kept for the environment-side reward only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from evaluation.adaptive import protocol_parts
from obfuscation.dummy import SizeDistribution, fit_size_distribution

from .proxy import temporal_folds

MODE = "within_session"


@dataclass(frozen=True)
class Block:
    capture_id: str
    split: str
    start: float
    end: float
    times: np.ndarray            # real packets with start <= time < end (original order)
    sizes: np.ndarray
    directions: np.ndarray
    win_start: np.ndarray        # reward windows fully inside the block
    win_end: np.ndarray
    win_kind: np.ndarray
    win_label: np.ndarray
    win_fold: np.ndarray
    win_row: np.ndarray          # row index in the processed windows.npz (provenance only)
    win_X0: np.ndarray           # unshaped summary features (39)

    @property
    def duration(self) -> float:
        return self.end - self.start


def split_rows(data: dict, split: str, kinds, exclude_empty: bool) -> tuple[np.ndarray, dict]:
    rows = np.zeros(len(data["anchor_ts"]), dtype=bool)
    labels = {}
    for k in kinds:
        info = protocol_parts(data, MODE, k, exclude_empty, None)
        rows |= info["parts"][split]
        labels[k] = list(info["labels"])
    return rows, labels


def block_range(data: dict, spans: dict, cid: str, split: str, pre: float, post: float) -> tuple[float, float]:
    cap = data["capture_id"] == cid
    starts = data["anchor_ts"][cap].astype("f8") - pre
    ends = data["anchor_ts"][cap].astype("f8") + post
    ins = data["split"][cap] == split
    if not ins.any():
        raise ValueError(f"{cid}: no {split} windows")
    first = starts[ins].min()
    other_s, other_e = starts[~ins], ends[~ins]
    if split == "train":
        lo = float(spans[cid][0])
    else:
        before = other_e[other_s < first]
        lo = float(before.max()) if before.size else float(spans[cid][0])
    after = other_s[other_s > first]
    hi = float(after.min()) if after.size else float(spans[cid][1])
    if not (starts[ins].min() >= lo and ends[ins].max() <= hi):
        raise AssertionError(f"{cid}: {split} windows are not contained in [{lo}, {hi})")
    if np.any((other_e > lo) & (other_s < hi)):
        raise AssertionError(f"{cid}: a non-{split} window overlaps the {split} block")
    return lo, hi


def build_blocks(data: dict, traces: dict, spans: dict, split: str, kinds, exclude_empty: bool,
                 pre: float, post: float) -> tuple[list[Block], dict]:
    if split not in ("train", "val"):
        raise ValueError("blocks are built for 'train' or 'val' only; test data is never used by the environment")
    rows, labels = split_rows(data, split, kinds, exclude_empty)
    blocks = []
    for cid in sorted(set(data["capture_id"][rows].tolist())):
        lo, hi = block_range(data, spans, cid, split, pre, post)
        t, s, d = traces[cid]
        a, b = np.searchsorted(t, [lo, hi], side="left")
        r = np.flatnonzero(rows & (data["capture_id"] == cid))
        ws = data["anchor_ts"][r].astype("f8") - pre
        we = data["anchor_ts"][r].astype("f8") + post
        if np.any(ws < lo) or np.any(we > hi):
            raise AssertionError(f"{cid}: reward window outside its block")
        blocks.append(Block(
            capture_id=str(cid), split=split, start=lo, end=hi,
            times=np.array(t[a:b], dtype="f8"), sizes=np.array(s[a:b], dtype="i8"),
            directions=np.array(d[a:b], dtype="i1"),
            win_start=ws, win_end=we, win_kind=data["kind"][r].astype(str),
            win_label=data["device"][r].astype(str),
            win_fold=temporal_folds(np.full(len(r), cid), data["anchor_ts"][r]),
            win_row=r, win_X0=np.asarray(data["summary_X"][r], dtype="f8")))
    return blocks, labels


def training_size_distribution(data: dict, kinds, exclude_empty: bool) -> SizeDistribution:
    rows, _ = split_rows(data, "train", kinds, exclude_empty)
    return fit_size_distribution(data, rows, f"{MODE}: outbound sizes of training rows (D30)")


def reference_rate(size_dist: SizeDistribution, rate_hz: float = 0.5) -> float:
    """B_ref (bytes / s) of constant-rate dummy_medium: rate x mean training outbound size."""
    pool = size_dist.sizes[1]
    if len(pool) == 0:
        raise ValueError("empty outbound size distribution")
    return float(rate_hz * np.mean(pool))


def load_setup(cfg: dict, repo) -> dict:
    """Train / val blocks, class lists, dummy-size distribution, B_ref and simulator settings."""
    import json
    from pathlib import Path

    import yaml

    from run_obfuscation_eval import load_mode

    repo = Path(repo)
    obf = yaml.safe_load((repo / cfg["base"]["obfuscation_config"]).read_text(encoding="utf-8"))
    rf = yaml.safe_load((repo / cfg["base"]["rf_config"]).read_text(encoding="utf-8"))
    pdir = repo / cfg["base"]["processed_dir"]
    data, manifest, traces, spans = load_mode(pdir)
    w = manifest["config"]["windows"]
    pre, post = float(w["pre_event_s"]), float(w["post_event_s"])
    kinds, ex = cfg["data"]["window_kinds"], bool(cfg["data"]["exclude_empty_windows"])
    train, labels = build_blocks(data, traces, spans, "train", kinds, ex, pre, post)
    val, labels_v = build_blocks(data, traces, spans, "val", kinds, ex, pre, post)
    if labels_v != labels:
        raise AssertionError("class lists differ between train and val rows")
    sd = training_size_distribution(data, kinds, ex)
    return {"train_blocks": train, "val_blocks": val, "labels": labels, "size_dist": sd,
            "b_ref": reference_rate(sd, cfg["reward"]["reference_rate_hz"]),
            "sim_cfg": dict(obf["simulator"]), "rf_params": dict(rf["model"]), "pre": pre, "post": post,
            "manifest_config": json.loads(json.dumps(manifest["config"]))}
