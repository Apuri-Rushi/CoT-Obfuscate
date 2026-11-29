"""Classification metrics for attacker evaluation.

Reports accuracy, macro-F1, weighted-F1, per-class precision/recall/F1 with support, and the
confusion matrix (rows = true class, columns = predicted class, both in ``labels`` order).
Precision/F1 of a class that is never predicted are reported as 0.0 (``zero_division=0``)
and listed in ``never_predicted``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str],
                           labels: Sequence[str]) -> dict:
    y_true, y_pred, labels = np.asarray(y_true), np.asarray(y_pred), list(labels)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) == 0:
        raise ValueError("cannot evaluate on an empty set")
    unknown = set(np.unique(y_true)) - set(labels)
    if unknown:
        raise ValueError(f"true labels not in label list: {sorted(unknown)}")
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "labels": labels,
        "per_class": {lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                            "support": int(s[i])} for i, lab in enumerate(labels)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "never_predicted": [lab for lab in labels if not np.any(y_pred == lab)],
    }
