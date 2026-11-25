"""Padding, jitter and dummy mechanisms (D28-D30). All data is synthetic."""
import numpy as np
import pytest

from obfuscation.dummy import (DummyConfig, SizeDistribution, dummy_schedule,
                               fit_size_distribution, poisson_schedule)
from obfuscation.jitter import JitterConfig, jitter_requests
from obfuscation.padding import PaddingConfig, padding_requests
from obfuscation.seeding import generator

SIZES = np.array([60, 64, 65, 100, 1400, 1514, 1600, 200])
DIRS = np.array([1, 1, 1, -1, 1, 1, 1, -1], dtype="i1")


def test_uniform_padding_range_direction_and_determinism():
    cfg = PaddingConfig("uniform", max_bytes=128)
    big = np.full(5000, 100)
    p = padding_requests(big, np.ones(5000, "i1"), cfg, generator(1, "cap", "padding"))
    assert p.min() == 0 and p.max() == 128                # inclusive range is reached
    p2 = padding_requests(big, np.ones(5000, "i1"), cfg, generator(1, "cap", "padding"))
    assert np.array_equal(p, p2)
    q = padding_requests(SIZES, DIRS, cfg, generator(1, "cap", "padding"))
    assert np.all(q[DIRS == -1] == 0)                     # outbound only by default


def test_block_padding_targets_multiples():
    p = padding_requests(SIZES, DIRS, PaddingConfig("block", block_bytes=64), generator(0, "c", "padding"))
    out = DIRS == 1
    assert np.all((SIZES[out] + p[out]) % 64 == 0)
    assert p.tolist() == [4, 0, 63, 0, 8, 22, 0, 0]
    assert np.all(p >= 0) and np.all(p < 64)


def test_padding_config_validation():
    for kw in ({"policy": "uniform"}, {"policy": "block", "block_bytes": 0}, {"policy": "x"},
               {"policy": "uniform", "max_bytes": 8, "directions": (2,)}):
        with pytest.raises(ValueError):
            PaddingConfig(**kw)
    c = PaddingConfig.from_dict({"policy": "block", "block_bytes": 128, "directions": [1, -1]})
    assert c.directions == (1, -1)


def test_jitter_bounded_non_negative_outbound_only():
    d = np.tile(DIRS, 500)
    j = jitter_requests(d, JitterConfig(0.02), generator(3, "cap", "jitter"))
    assert np.all(j >= 0) and np.all(j <= 0.02)
    assert np.all(j[d == -1] == 0) and np.all(j[d == 1] > 0)
    assert np.array_equal(j, jitter_requests(d, JitterConfig(0.02), generator(3, "cap", "jitter")))
    assert np.all(jitter_requests(d, JitterConfig(0.0), generator(3, "c", "jitter")) == 0)
    with pytest.raises(ValueError):
        JitterConfig(-0.001)


def test_poisson_schedule_rate_span_and_order():
    t = poisson_schedule(100.0, 10100.0, 0.5, generator(5, "cap", "dummy"))
    assert np.all((t >= 100.0) & (t < 10100.0)) and np.all(np.diff(t) >= 0)
    assert abs(len(t) - 5000) < 5 * np.sqrt(5000)          # Poisson count around rate * span
    assert len(poisson_schedule(0, 100, 0.0, generator(5, "c", "d"))) == 0
    with pytest.raises(ValueError):
        poisson_schedule(1.0, 0.0, 1.0, generator(5, "c", "d"))


def test_dummy_schedule_sizes_from_distribution_outbound_only():
    dist = SizeDistribution({1: np.array([77, 88, 99]), -1: np.array([5000])}, "synthetic")
    t, s, d = dummy_schedule(0.0, 1000.0, DummyConfig(1.0), dist, generator(7, "cap", "dummy"))
    assert len(t) > 0 and np.all(d == 1) and set(s.tolist()) <= {77, 88, 99}
    t2, s2, d2 = dummy_schedule(0.0, 1000.0, DummyConfig(1.0), dist, generator(7, "cap", "dummy"))
    assert np.array_equal(t, t2) and np.array_equal(s, s2)


def test_size_distribution_uses_training_rows_only():
    seq = np.zeros((3, 4, 3), dtype="f4")
    mask = np.zeros((3, 4), dtype=bool)
    seq[0, :2] = [[0.1, 100, 1], [0.1, 200, -1]]; mask[0, :2] = True     # train
    seq[1, :1] = [[0.1, 300, 1]]; mask[1, :1] = True                     # train
    seq[2, :2] = [[0.1, 999, 1], [0.1, 999, -1]]; mask[2, :2] = True     # test
    seq[0, 3] = [0.0, 555, 1]                                             # masked position: ignored
    data = {"sequence_X": seq, "sequence_mask": mask}
    dist = fit_size_distribution(data, np.array([True, True, False]), "t")
    assert sorted(dist.sizes[1].tolist()) == [100, 300] and dist.sizes[-1].tolist() == [200]
    data["sequence_X"] = seq.copy(); data["sequence_X"][2, 0, 1] = 1     # changing test rows
    assert sorted(fit_size_distribution(data, np.array([True, True, False]), "t").sizes[1].tolist()) == [100, 300]
    with pytest.raises(ValueError):
        fit_size_distribution(data, np.zeros(3, bool), "t")


def test_generators_independent_per_key():
    a = generator(1, "capA", "padding").random(4)
    assert not np.array_equal(a, generator(1, "capB", "padding").random(4))
    assert not np.array_equal(a, generator(1, "capA", "jitter").random(4))
    assert not np.array_equal(a, generator(2, "capA", "padding").random(4))
    assert np.array_equal(a, generator(1, "capA", "padding").random(4))
