"""Random Forest device-identification attacker (decision D21).

Input features: exactly the 39 fit-free window statistics in
``traffic.feature_extractor.SUMMARY_FEATURE_NAMES`` (time / size / direction derived; all
times relative to the window start). Metadata arrays (MAC, IP, capture id, timestamps,
scenario, split, ...) are never model inputs; ``feature_matrix`` enforces this.

No feature scaling: tree ensembles are invariant to monotone per-feature transforms, so
the train-fit standardiser from preprocessing is not needed. (It exists and is fitted on
training rows only; see preprocessing.)

Row selection
* ``within_session``: temporal-blocked split from the processed dataset, verified mappings
  only; train on ``train``, report ``val`` and ``test`` (val is for inspection only; there
  is no hyperparameter search).
* ``remote_holdout``: train on local-phone windows, test on remote-phone windows; the class
  set is the intersection of device identities present in both.
Windows with zero device packets are excluded (their feature vector is all zeros and
carries no device information) and counted per split and class.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from traffic.feature_extractor import SUMMARY_FEATURE_NAMES
from traffic.rewindow import GROUND_TRUTH_KEYS

# Arrays in the processed dataset that must never become model inputs. The ``gt_*`` arrays of
# transformed datasets (dummy flags, original sizes, added delays, ...) are ground truth only
# (decision D26): an attacker never learns which packets were injected or modified.
METADATA_KEYS = frozenset({
    "device", "event_type", "scenario", "setting", "interface", "capture_id", "kind",
    "device_mac", "mac_verified", "mac_verification", "anchor_ts", "position", "split",
    "sequence_truncated", "sequence_X", "sequence_mask",
}) | GROUND_TRUTH_KEYS
COUNT_IDX = SUMMARY_FEATURE_NAMES.index("all_count")


def feature_matrix(data: dict, feature_names: tuple[str, ...] = SUMMARY_FEATURE_NAMES) -> np.ndarray:
    """Return ``summary_X`` columns for ``feature_names``; refuse anything else."""
    names = tuple(feature_names)
    illegal = [n for n in names if n not in SUMMARY_FEATURE_NAMES or n in METADATA_KEYS]
    if illegal:
        raise ValueError(f"not an allowed model input feature: {illegal}")
    X = np.asarray(data["summary_X"], dtype="f8")
    if X.shape[1] != len(SUMMARY_FEATURE_NAMES):
        raise ValueError("summary_X does not match SUMMARY_FEATURE_NAMES")
    return X[:, [SUMMARY_FEATURE_NAMES.index(n) for n in names]]


def select_rows(data: dict, mode: str, window_kind: str, exclude_empty: bool = True) -> dict:
    """Boolean masks + class list for one protocol. Returns
    ``{"masks": {part: mask}, "labels": [...], "excluded_empty": {part: {class: n}},
    "dropped_classes": {...}}``."""
    kind_ok = data["kind"] == window_kind
    verified = data["mac_verified"].astype(bool)
    nonempty = data["summary_X"][:, COUNT_IDX] > 0 if exclude_empty else np.ones(len(kind_ok), bool)
    base = kind_ok & verified
    if mode == "within_session":
        parts = {p: base & (data["split"] == p) for p in ("train", "val", "test")}
        labels = sorted(set(data["device"][parts["train"]]))
        dropped = {}
    elif mode == "remote_holdout":
        tr = base & (data["scenario"] == "local-phone")
        te = base & (data["scenario"] == "remote-phone")
        common = sorted(set(data["device"][tr]) & set(data["device"][te]))
        dropped = {"train_only": sorted(set(data["device"][tr]) - set(common)),
                   "test_only": sorted(set(data["device"][te]) - set(common))}
        in_common = np.isin(data["device"], common)
        parts = {"train": tr & in_common, "test": te & in_common}
        labels = common
    else:
        raise ValueError(f"unknown mode {mode!r}")
    excluded = {p: {lab: int((m & ~nonempty & (data["device"] == lab)).sum()) for lab in labels}
                for p, m in parts.items()}
    masks = {p: m & nonempty for p, m in parts.items()}
    if not masks["train"].any():
        raise ValueError("empty training set")
    return {"masks": masks, "labels": labels, "excluded_empty": excluded, "dropped_classes": dropped}


def build_model(params: dict, seed: int) -> RandomForestClassifier:
    if "random_state" in params:
        raise ValueError("set the seed via 'seed', not random_state")
    return RandomForestClassifier(random_state=seed, **params)
