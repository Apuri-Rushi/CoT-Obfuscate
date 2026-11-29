"""Training-only, cross-fitted Random Forest proxy attacker for the reward (D45).

* Inputs: the 39 summary features of a (shaped) window, the same features and the same RF
  configuration as the Milestone 1 baseline (``rf_baseline.yaml``); one model per window kind.
* Cross-fitting: the reward windows of the TRAINING blocks are split into two temporal folds
  (first / second half of each capture's training windows). The fold is a property of the
  ORIGINAL window (its row in ``windows.npz``), so every version of a window (unshaped, randomly
  shaped, policy-shaped) is in the same fold. The model fitted on fold f scores only windows of
  the other fold, so no window is scored by a model trained on ANY version of it. ``fit`` and
  ``p_true`` / ``predict`` enforce this when the original row ids are passed (correction R3).
* Labels: the true device of a window is used INSIDE the environment to read the proxy's
  true-class probability. Labels are never part of the policy observation.
* The proxy is NOT the evaluation attacker. Frozen Milestone 2 models are references only, and
  all reported results use attackers retrained independently on policy-shaped traffic.
"""
from __future__ import annotations

import numpy as np

from attackers.random_forest import build_model
from traffic.feature_extractor import SUMMARY_FEATURE_NAMES

N_FOLDS = 2


class ProxyAttacker:
    def __init__(self, rf_params: dict, seed: int, labels_by_kind: dict[str, list[str]]):
        self.rf_params = dict(rf_params)
        self.seed = int(seed)
        self.labels = {k: list(v) for k, v in labels_by_kind.items()}
        self.models: dict[tuple[str, int], object] = {}
        self.fit_info: dict[str, dict] = {}
        self.train_rows: dict[tuple[str, int], frozenset] = {}     # original rows behind each model

    def fit(self, X: np.ndarray, y: np.ndarray, kind: np.ndarray, fold: np.ndarray, source: str,
            rows: np.ndarray | None = None) -> None:
        """Fit one model per (kind, fold) on that fold's windows. ``rows`` = original window id of
        every training example (several versions of one window may appear); each id must belong to
        exactly one fold."""
        X = np.asarray(X, dtype="f8")
        y, kind, fold = np.asarray(y), np.asarray(kind), np.asarray(fold, dtype="i8")
        if rows is not None:
            rows = np.asarray(rows, dtype="i8")
            if len(rows) != len(X):
                raise ValueError("rows must have one entry per example")
            seen: dict[int, int] = {}
            for r, f in zip(rows.tolist(), fold.tolist()):
                if seen.setdefault(r, f) != f:
                    raise ValueError(f"window {r} appears in both folds")
        if X.ndim != 2 or X.shape[1] != len(SUMMARY_FEATURE_NAMES):
            raise ValueError("X must be (n, 39) summary features")
        if not np.isfinite(X).all():
            raise ValueError("non-finite proxy features")
        if not set(np.unique(fold).tolist()) <= set(range(N_FOLDS)):
            raise ValueError("fold must be 0 or 1")
        for k in self.labels:
            for f in range(N_FOLDS):
                m = (kind == k) & (fold == f)
                if not m.any():
                    raise ValueError(f"no training windows for kind {k!r}, fold {f}")
                unknown = set(y[m].tolist()) - set(self.labels[k])
                if unknown:
                    raise ValueError(f"labels outside the class list: {sorted(unknown)}")
                model = build_model(self.rf_params, self.seed + 1000 * f)
                model.fit(X[m], y[m])
                model.set_params(n_jobs=1)            # single-window scoring; does not change results
                self.models[(k, f)] = model
                self.fit_info[f"{k}/fold{f}"] = {"n": int(m.sum()), "classes": sorted(set(y[m].tolist())),
                                                 "distinct_windows": int(len(set(rows[m].tolist()))) if rows is not None else None}
                if rows is not None:
                    self.train_rows[(k, f)] = frozenset(rows[m].tolist())
        self.fit_info["source"] = source

    def _check_disjoint(self, kind: str, model_fold: int, rows) -> None:
        if rows is None:
            return
        trained = self.train_rows.get((kind, model_fold))
        if trained is not None:
            clash = trained & set(np.atleast_1d(rows).tolist())
            if clash:
                raise AssertionError(f"windows {sorted(clash)[:5]} would be scored by a model trained on them")

    def p_true(self, X: np.ndarray, y: np.ndarray, kind: str, fold: np.ndarray,
               rows: np.ndarray | None = None) -> np.ndarray:
        """True-class probability of each window under the model of the OTHER fold."""
        X = np.atleast_2d(np.asarray(X, dtype="f8"))
        y, fold = np.atleast_1d(np.asarray(y)), np.atleast_1d(np.asarray(fold, dtype="i8"))
        rows = None if rows is None else np.atleast_1d(np.asarray(rows, dtype="i8"))
        out = np.zeros(len(X), dtype="f8")
        for f in range(N_FOLDS):
            m = fold == f
            if not m.any():
                continue
            self._check_disjoint(kind, 1 - f, None if rows is None else rows[m])
            model = self.models[(kind, 1 - f)]
            proba = model.predict_proba(X[m])
            col = {c: i for i, c in enumerate(model.classes_)}
            # a class absent from the scoring model's training fold gets probability 0
            out[m] = [proba[r, col[c]] if c in col else 0.0 for r, c in enumerate(y[m])]
        return out


    def predict(self, X: np.ndarray, kind: str, fold: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        """Predicted class of each window under the model of the OTHER fold (held-out check)."""
        X = np.atleast_2d(np.asarray(X, dtype="f8"))
        fold = np.atleast_1d(np.asarray(fold, dtype="i8"))
        rows = None if rows is None else np.atleast_1d(np.asarray(rows, dtype="i8"))
        out = np.empty(len(X), dtype=object)
        for f in range(N_FOLDS):
            m = fold == f
            if m.any():
                self._check_disjoint(kind, 1 - f, None if rows is None else rows[m])
                out[m] = self.models[(kind, 1 - f)].predict(X[m])
        return out.astype(str)


def temporal_folds(capture_id: np.ndarray, anchor_ts: np.ndarray) -> np.ndarray:
    """Fold 0 = first half (by anchor time) of each capture's rows, fold 1 = second half."""
    capture_id, anchor_ts = np.asarray(capture_id), np.asarray(anchor_ts, dtype="f8")
    fold = np.zeros(len(anchor_ts), dtype="i8")
    for c in np.unique(capture_id):
        idx = np.flatnonzero(capture_id == c)
        order = idx[np.argsort(anchor_ts[idx], kind="stable")]
        fold[order[len(order) // 2:]] = 1
    return fold
