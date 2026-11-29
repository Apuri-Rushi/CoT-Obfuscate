"""Activity-aware dummy scheduler (D36): causality, rates, constraints. Synthetic data."""
import numpy as np
import pytest

from obfuscation.activity import ActivityConfig, activity_rate, activity_schedule, recent_real_packets
from obfuscation.dummy import SizeDistribution
from obfuscation.seeding import generator
from obfuscation.transform import Condition, transform_trace

DIST = SizeDistribution({1: np.array([90, 150, 600]), -1: np.array([70])}, "synthetic")
SIM = {"max_packet_size": 1514, "link_rate_bps": 10_000_000, "max_added_latency_s": 0.05}


def test_recent_count_is_strictly_causal_and_windowed():
    real = np.array([0.0, 1.0, 2.0, 2.0, 5.0])
    q = np.array([0.0, 1.0, 2.0, 2.0001, 5.0, 7.0, 100.0])
    # [t-W, t) with W = 3: a packet AT t is not yet observed
    assert recent_real_packets(real, q, 3.0).tolist() == [0, 1, 2, 4, 2, 1, 0]


def test_future_packets_do_not_change_the_rate():
    cfg = ActivityConfig(lambda_max=1.0, lambda_min=0.1, window_s=10.0, k_packets=5)
    real = np.sort(np.random.default_rng(0).uniform(0, 1000, 300))
    q = np.linspace(1, 999, 200)
    base = activity_rate(real, q, cfg)
    for cut in (q[50], q[120]):
        future_changed = np.sort(np.concatenate([real[real < cut], real[real >= cut] + 3.7, [cut + 1, cut + 2]]))
        r2 = activity_rate(future_changed, q, cfg)
        assert np.array_equal(base[q <= cut], r2[q <= cut])     # only the past matters


def test_rate_bounds_and_saturation():
    cfg = ActivityConfig(lambda_max=1.0, lambda_min=0.05, window_s=10.0, k_packets=5)
    real = np.arange(0, 3, 0.5)                                  # 6 packets in [0, 3)
    r = activity_rate(real, np.array([0.0, 1.01, 3.0, 50.0]), cfg)
    assert r[0] == pytest.approx(0.05) and r[-1] == pytest.approx(0.05)    # idle -> lambda_min
    assert r[1] == pytest.approx(0.05 + 0.95 * 3 / 5)                       # 3 packets in [-9, 1.01)
    assert r[2] == pytest.approx(1.0)                                       # >= k -> lambda_max
    for bad in ({"lambda_max": 0.1, "lambda_min": 0.2}, {"lambda_max": 1, "window_s": 0},
                {"lambda_max": 1, "k_packets": 0}, {"lambda_max": 1, "directions": (2,)}):
        with pytest.raises(ValueError):
            ActivityConfig(**bad)


def test_schedule_follows_activity_and_is_deterministic():
    cfg = ActivityConfig(lambda_max=1.0, lambda_min=0.0, window_s=10.0, k_packets=5)
    real = np.sort(np.concatenate([np.random.default_rng(1).uniform(1000, 1100, 400)]))  # active 1000-1100
    t, s, d, st = activity_schedule(0.0, 5000.0, cfg, DIST, generator(3, "c", "dummy_activity"), real)
    assert st["accepted"] == len(t) <= st["candidates"]
    assert np.all(d == 1) and set(s.tolist()) <= {90, 150, 600}
    assert np.all((t >= 1000.0) & (t <= 1110.0))                # lambda_min = 0: only near activity
    t2, s2, _, _ = activity_schedule(0.0, 5000.0, cfg, DIST, generator(3, "c", "dummy_activity"), real)
    assert np.array_equal(t, t2) and np.array_equal(s, s2)
    with pytest.raises(ValueError):
        activity_schedule(0, 10, cfg, DIST, generator(0, "x"), np.array([2.0, 1.0]))


def test_constant_rate_equivalence_when_min_equals_max():
    """lambda_min == lambda_max: acceptance probability 1 -> homogeneous Poisson at that rate."""
    cfg = ActivityConfig(lambda_max=0.5, lambda_min=0.5)
    t, _, _, st = activity_schedule(0.0, 20000.0, cfg, DIST, generator(9, "c", "a"), np.zeros(0))
    assert st["accepted"] == st["candidates"]
    assert abs(len(t) - 10000) < 5 * np.sqrt(10000)


def test_activity_condition_through_simulator_constraints():
    rng = np.random.default_rng(4)
    t = np.sort(np.concatenate([rng.uniform(100, 160, 300), rng.uniform(900, 960, 300)]))
    s = rng.integers(60, 1514, len(t)).astype("i8")
    d = rng.choice(np.array([1, -1], dtype="i1"), len(t))
    cond = Condition.from_dict("a", {"dummy_activity": {"lambda_max": 2.0, "lambda_min": 0.0,
                                                        "window_s": 10.0, "k_packets": 5}})
    rec, ov = transform_trace(t, s, d, cond, SIM, seed=1, capture_id="c", span=(0.0, 2000.0),
                              size_dist=DIST, role="train")
    real = ~rec["is_dummy"]
    assert np.array_equal(np.sort(rec["orig_index"][real]), np.arange(len(t)))      # none lost
    for sgn in (1, -1):                                                               # order kept
        assert np.all(np.diff(rec["orig_index"][real & (rec["direction"] == sgn)]) > 0)
    assert np.all(rec["direction"][rec["is_dummy"]] == 1)                             # outbound only
    assert ov["dummy_packets"] == int(rec["is_dummy"].sum()) > 0
    assert ov["dummy_bytes"] == int(rec["size"][rec["is_dummy"]].sum())
    assert ov["transformed_bytes"] == ov["original_bytes"] + ov["dummy_bytes"]
    assert ov["added_latency_max_s"] <= 0.05 + 1e-9 or ov["latency_bound_violations"] > 0
    dt = rec["time"][rec["is_dummy"]]
    assert not np.any((dt > 175) & (dt < 895))                 # nothing in the long idle gap
    assert ov["dummy_schedule"]["accepted"] == ov["dummy_packets"]
    with pytest.raises(ValueError):
        Condition.from_dict("x", {"dummy": {"rate_hz": 1}, "dummy_activity": {"lambda_max": 1}})


def test_role_streams_independent_and_role_none_is_milestone3_keying():
    rng = np.random.default_rng(5)
    t = np.sort(rng.uniform(0, 100, 200)); s = rng.integers(60, 1400, 200).astype("i8")
    d = rng.choice(np.array([1, -1], dtype="i1"), 200)
    cond = Condition.from_dict("p", {"padding": {"policy": "uniform", "max_bytes": 128}})
    a, _ = transform_trace(t, s, d, cond, SIM, seed=3, capture_id="c", role="train")
    b, _ = transform_trace(t, s, d, cond, SIM, seed=3, capture_id="c", role="test")
    c, _ = transform_trace(t, s, d, cond, SIM, seed=3, capture_id="c")
    from obfuscation.padding import PaddingConfig, padding_requests
    m3 = padding_requests(s, d, PaddingConfig("uniform", max_bytes=128), generator(3, "c", "padding"))
    assert not np.array_equal(a["size"], b["size"])
    order = c["orig_index"]
    assert np.array_equal(c["size"], (s + np.minimum(m3, np.maximum(0, 1514 - s)))[order])
