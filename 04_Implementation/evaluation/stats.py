"""Descriptive statistics over seeds (D35).

``summarise`` gives the mean, sample standard deviation (ddof = 1) and a two-sided Student-t
confidence interval for the mean. With n = 5 seeds the interval is wide; it describes the
spread due to ONE source of randomness (transformation seeds with a fixed model seed, or model
seeds with a fixed transformation seed). It is not a significance test, and test windows of one
split are shared across seeds, so seeds are not independent samples of the population.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as _st


def summarise(values, confidence: float = 0.95) -> dict:
    v = np.asarray(list(values), dtype="f8")
    n = int(v.size)
    if n == 0:
        raise ValueError("no values")
    mean = float(v.mean())
    if n == 1:
        return {"n": 1, "mean": mean, "std": None, "ci_low": None, "ci_high": None,
                "confidence": confidence, "values": v.tolist()}
    sd = float(v.std(ddof=1))
    half = float(_st.t.ppf(0.5 + confidence / 2, n - 1) * sd / np.sqrt(n))
    return {"n": n, "mean": mean, "std": sd, "ci_low": mean - half, "ci_high": mean + half,
            "confidence": confidence, "values": v.tolist()}
