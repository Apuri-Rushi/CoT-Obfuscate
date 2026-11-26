"""Adaptive attackers: RF and CNN retrained on obfuscated traffic (decision D34).

For one condition and one transformation seed, every role (train / val / test) is transformed
with its own random stream (``transform_trace(role=...)``), so the obfuscation noise seen in
training, model selection and testing is independent. Windows are re-cut with the original
anchors; row selection, class order, protocols and fixed hyperparameters are those of the
baselines (rows always computed on the ORIGINAL data, exactly as in Milestones 2-3).

Role of each protocol part:

    within_session   train -> train    val -> val (early stopping)          test -> test
    remote_holdout   select_train, train_all -> train    select_val -> val    test -> test

so in the remote-holdout protocol a ``select_val`` row is seen through the *val* stream during
stage-1 epoch selection and through the *train* stream when it is part of ``train_all`` in
stage 2 -- the two stages therefore need separate role windows, not one merged dataset.

Each role's windows are a full-length dict; rows that the role does not need hold NaN features
(mask False), so any accidental use of a wrong role propagates NaN and fails loudly.
Normalisation (CNN) is fitted on transformed TRAINING rows only. Model inputs are built by the
unchanged ``feature_matrix`` / ``sequence_inputs``, which read only feature arrays (the ``gt_*``
ground truth, incl. ``gt_seq_is_dummy``, is in METADATA_KEYS and never read).
"""
from __future__ import annotations

import hashlib
import time

import numpy as np

from attackers.cnn1d import build_model as build_cnn
from attackers.random_forest import build_model as build_rf
from attackers.random_forest import feature_matrix
from attackers.sequence_data import (apply_norm, balanced_class_weights, encode_labels, fit_norm,
                                     protocol_rows, sequence_inputs)
from evaluation.metrics import classification_metrics
from obfuscation.transform import Condition, transform_trace
from run_cnn_baseline import _tensors, predict, set_determinism, train_model
from traffic.rewindow import rewindow

ROLES = ("train", "val", "test")
_FEATURE_KEYS = frozenset({"summary_X", "sequence_X", "sequence_mask", "sequence_truncated"})


# ------------------------------------------------------------------------------- rows
def protocol_parts(original: dict, mode: str, kind: str, exclude_empty: bool, hv: dict | None) -> dict:
    """Protocol parts and the rows each role must provide (computed on the ORIGINAL data)."""
    pr = protocol_rows(original, mode, kind, exclude_empty, hv)
    m = pr["masks"]
    if mode == "within_session":
        parts = {"train": m["train"], "val": m["val"], "test": m["test"]}
        roles = {"train": m["train"], "val": m["val"], "test": m["test"]}
    elif mode == "remote_holdout":
        parts = {"select_train": m["select_train"], "select_val": m["select_val"],
                 "train_all": m["train_all"], "test": m["test"]}
        roles = {"train": m["train_all"], "val": m["select_val"], "test": m["test"]}
    else:
        raise ValueError(f"unknown mode {mode!r}")
    if (roles["test"] & (roles["train"] | roles["val"])).any():
        raise AssertionError("test rows overlap training/validation rows")
    return {"labels": pr["labels"], "parts": parts, "roles": roles,
            "excluded_empty": pr["excluded_empty"]}


# ------------------------------------------------------------------------------- transform
def _expand(tw: dict, rows: np.ndarray, original: dict) -> dict:
    """Full-length role windows: metadata from the original, features at ``rows`` only."""
    n = len(original["anchor_ts"])
    out = {k: v for k, v in original.items() if k not in tw and k != "device_mac"}
    for k, v in tw.items():
        if k in original and k not in _FEATURE_KEYS:
            out[k] = original[k]               # metadata: always the original, full length
            continue
        fill = np.nan if v.dtype.kind == "f" else 0
        full = np.full((n,) + v.shape[1:], fill, dtype=v.dtype)
        full[rows] = v
        out[k] = full
    return out


def array_digest(d: dict, keys=("summary_X", "sequence_X", "sequence_mask")) -> str:
    h = hashlib.sha256()
    for k in keys:
        h.update(np.ascontiguousarray(d[k]).tobytes())
    return h.hexdigest()


def transform_roles(original: dict, traces: dict, spans: dict, cond: Condition, sim_cfg: dict,
                    seed: int, size_dist, pre: float, post: float, seq_len: int,
                    role_rows: dict) -> tuple[dict, dict, dict]:
    """Transform the captures each role needs with that role's stream and re-cut its rows.
    Returns (role_windows, role_trace_overhead_per_capture, timing_s)."""
    windows, overhead, timing = {}, {}, {}
    for role, rows in role_rows.items():
        rows = np.asarray(rows, dtype=bool)
        if not rows.any():
            continue
        t0 = time.perf_counter()
        sub = {k: v[rows] for k, v in original.items()}
        caps = sorted(set(sub["capture_id"].tolist()))
        recs, per_cap = {}, {}
        for cid in caps:
            t, s, d = traces[cid]
            recs[cid], per_cap[cid] = transform_trace(t, s, d, cond, sim_cfg, seed=seed, capture_id=cid,
                                                      span=spans[cid], size_dist=size_dist, role=role)
        tw = rewindow(sub, recs, {c: traces[c] for c in caps}, pre, post, seq_len)
        windows[role] = _expand(tw, rows, original)
        overhead[role] = per_cap
        timing[role] = time.perf_counter() - t0
    return windows, overhead, timing


def check_identity_roles(windows: dict, role_rows: dict, original: dict) -> None:
    for role, w in windows.items():
        r = role_rows[role]
        for k in ("summary_X", "sequence_X", "sequence_mask", "sequence_truncated"):
            if not np.array_equal(w[k][r], original[k][r]):
                raise AssertionError(f"identity transform does not reproduce {k} for role {role}")


# ------------------------------------------------------------------------------- RF
def adaptive_rf(windows: dict, original: dict, mode: str, info: dict, rf_cfg: dict, seed: int,
                evaluate_test: bool = True) -> dict:
    labels, p = info["labels"], info["parts"]
    y = original["device"]
    X = {r: feature_matrix(w) for r, w in windows.items()}
    out, t0 = {"labels": labels, "metrics": {}}, time.perf_counter()

    def fit(rows):
        m = build_rf(rf_cfg["model"], seed).fit(X["train"][rows], y[rows])
        if list(m.classes_) != labels:
            raise RuntimeError("RF classes differ from the protocol's class list")
        return m

    if mode == "within_session":
        m = fit(p["train"])
        out["metrics"]["train"] = classification_metrics(y[p["train"]], m.predict(X["train"][p["train"]]), labels)
        out["metrics"]["val"] = classification_metrics(y[p["val"]], m.predict(X["val"][p["val"]]), labels)
        if evaluate_test:
            out["metrics"]["test"] = classification_metrics(y[p["test"]], m.predict(X["test"][p["test"]]), labels)
    else:
        sel = fit(p["select_train"])           # selection-stage model: local train part only
        out["metrics"]["select_val"] = classification_metrics(
            y[p["select_val"]], sel.predict(X["val"][p["select_val"]]), labels)
        if evaluate_test:
            m = fit(p["train_all"])            # final model: all local rows (as the RF baseline)
            out["metrics"]["train"] = classification_metrics(
                y[p["train_all"]], m.predict(X["train"][p["train_all"]]), labels)
            out["metrics"]["test"] = classification_metrics(y[p["test"]], m.predict(X["test"][p["test"]]), labels)
    out["time_s"] = time.perf_counter() - t0
    return out


# ------------------------------------------------------------------------------- CNN
def adaptive_cnn(windows: dict, original: dict, mode: str, info: dict, cnn_cfg: dict, seed: int,
                 evaluate_test: bool = True) -> tuple[object, dict]:
    """Same procedure as ``run_cnn_baseline.run_protocol`` with role-specific inputs."""
    tcfg = cnn_cfg["training"]
    labels, p = info["labels"], info["parts"]
    k = len(labels)
    y = original["device"]
    th = (tcfg.get("torch_num_threads", 1), tcfg.get("deterministic_algorithms", True))
    x = {r: sequence_inputs(w) for r, w in windows.items()}
    rows_any = np.zeros(len(y), dtype=bool)
    for r in p.values():
        rows_any |= r
    y_all = np.full(len(y), -1, dtype="i8")
    y_all[rows_any] = encode_labels(y[rows_any], labels)
    out, t0 = {"labels": labels, "metrics": {}}, time.perf_counter()

    def ev(model, xn, mask, rows):
        return classification_metrics(y[rows], np.asarray(labels)[predict(model, *_tensors(xn, mask, rows))], labels)

    if mode == "within_session":
        tr, va, te = p["train"], p["val"], p["test"]
        stats = fit_norm(*x["train"], tr)
        xn = {r: apply_norm(x[r][0], x[r][1], stats) for r in x}
        set_determinism(seed, *th)
        model = build_cnn(k, cnn_cfg["model"])
        model, tinfo = train_model(model, *_tensors(xn["train"], x["train"][1], tr, y_all),
                                   balanced_class_weights(y_all[tr], k), tcfg, seed,
                                   val=_tensors(xn["val"], x["val"][1], va, y_all), n_classes=k)
        out["normalisation"] = stats.as_dict()
        out["training"] = tinfo
        out["metrics"]["train"] = ev(model, xn["train"], x["train"][1], tr)
        out["metrics"]["val"] = ev(model, xn["val"], x["val"][1], va)
        if evaluate_test:
            out["metrics"]["test"] = ev(model, xn["test"], x["test"][1], te)
        out["time_s"] = time.perf_counter() - t0
        return model, out

    s_tr, s_va, tr_all, te = p["select_train"], p["select_val"], p["train_all"], p["test"]
    stats1 = fit_norm(*x["train"], s_tr)
    xn1_tr, xn1_va = apply_norm(*x["train"], stats1), apply_norm(*x["val"], stats1)
    set_determinism(seed, *th)
    m1 = build_cnn(k, cnn_cfg["model"])
    m1, info1 = train_model(m1, *_tensors(xn1_tr, x["train"][1], s_tr, y_all),
                            balanced_class_weights(y_all[s_tr], k), tcfg, seed,
                            val=_tensors(xn1_va, x["val"][1], s_va, y_all), n_classes=k)
    out["metrics"]["select_val"] = ev(m1, xn1_va, x["val"][1], s_va)
    out["normalisation"] = {"selection_stage": stats1.as_dict()}
    out["training"] = {"selection_stage": info1, "selected_epochs": info1["best_epoch"]}
    if not evaluate_test:
        out["time_s"] = time.perf_counter() - t0
        return m1, out
    stats2 = fit_norm(*x["train"], tr_all)
    xn2_tr, xn2_te = apply_norm(*x["train"], stats2), apply_norm(*x["test"], stats2)
    set_determinism(seed, *th)
    model = build_cnn(k, cnn_cfg["model"])
    model, info2 = train_model(model, *_tensors(xn2_tr, x["train"][1], tr_all, y_all),
                               balanced_class_weights(y_all[tr_all], k), tcfg, seed,
                               n_epochs=info1["best_epoch"])
    out["normalisation"]["final_stage"] = stats2.as_dict()
    out["training"]["final_stage"] = info2
    out["metrics"]["train"] = ev(model, xn2_tr, x["train"][1], tr_all)
    out["metrics"]["test"] = ev(model, xn2_te, x["test"][1], te)
    out["time_s"] = time.perf_counter() - t0
    return model, out
