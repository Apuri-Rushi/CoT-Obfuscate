"""CC-PPO statistics helpers (synthetic rows)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_Implementation"))

from analyse_cc import compare, hier_boot, holm, seg_diff, t_ci  # noqa: E402


def rows(values, profiles=("a/x", "b/y"), held=False):
    return [{"episode": e, "profile": p, "held_out": held, "return": float(values[e][j])}
            for e in range(len(values)) for j, p in enumerate(profiles)]


def test_segment_difference_averages_profiles_within_segment():
    X = rows([[1, 3], [2, 2]])
    Y = rows([[0, 1], [1, 1]])
    assert np.allclose(seg_diff(X, Y, False), [1.5, 1.0])


def test_unpaired_evaluations_are_rejected():
    X = rows([[1, 3], [2, 2]])
    Y = rows([[0, 1], [1, 1], [0, 0]])
    with pytest.raises(ValueError, match="identical"):
        seg_diff(X, Y, False)


def test_t_ci_matches_scipy():
    x = np.array([0.1, 0.3, -0.2, 0.5, 0.25])
    r = t_ci(x)
    lo, hi = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    assert r["ci"] == pytest.approx([lo, hi]) and r["d_z"] == pytest.approx(x.mean() / x.std(ddof=1))


def test_seed_is_the_unit_across_seeds_and_held_out_separate():
    rng = np.random.default_rng(0)
    pol = {}
    for s in (1, 2, 3):
        pol[f"X_s{s}"] = rows(rng.normal(1.0, 0.1, (20, 2))) + rows(rng.normal(0, 0.1, (20, 2)), ("h/z",), True)
        pol[f"Y_s{s}"] = rows(rng.normal(0.0, 0.1, (20, 2))) + rows(rng.normal(0, 0.1, (20, 2)), ("h/z",), True)
    c = compare(pol, "X_s{s}", "Y_s{s}", [1, 2, 3])
    assert c["seed_level"]["n"] == 3 and c["n_segments"] == 20 and c["seed_level"]["ci"][0] > 0.8
    h = compare(pol, "X_s{s}", "Y_s{s}", [1, 2, 3], held_out=True)
    assert abs(h["seed_level"]["mean"]) < 0.2


def test_holm_and_bootstrap():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)
    lo, hi = hier_boot([np.full(10, 1.0), np.full(10, 1.0)], reps=200)
    assert lo == hi == 1.0
