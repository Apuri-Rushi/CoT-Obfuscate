import numpy as np
import pytest

from traffic.traffic_replay import TrafficReplay

T = np.array([0.0, 0.10, 0.11, 0.50, 1.00])
S = np.array([100, 1400, 60, 200, 80])
D = np.array([1, -1, 1, 1, -1], dtype="i1")


def sim(**kw):
    return TrafficReplay(T, S, D, **kw)


def test_unmodified_replay_reproduces_trace_exactly():
    r = sim()
    out = r.run_unmodified()
    assert [p.time for p in out] == T.tolist()
    assert [p.size for p in out] == S.tolist()
    assert [p.direction for p in out] == D.tolist()
    assert r.overhead.added_bytes == 0 and r.overhead.total_delay_s == 0
    assert r.done and r.peek() is None


def test_padding_and_cap():
    r = sim(max_packet_size=1500)
    assert r.step(pad_bytes=50)[0].size == 150
    assert r.step(pad_bytes=500)[0].size == 1500      # clipped to cap
    assert r.overhead.padding_bytes == 50 + 100
    r2 = TrafficReplay([0.0], [2000], [1], max_packet_size=1500)
    assert r2.step(pad_bytes=10)[0].size == 2000      # never shrinks an over-cap packet


def test_delay_preserves_per_direction_fifo():
    r = sim()
    a = r.step(delay_s=0.3)[0]          # outbound 0.0 -> 0.3
    b = r.step()[0]                     # inbound unaffected
    c = r.step()[0]                     # outbound orig 0.11 must wait behind 0.3
    assert (a.time, b.time, c.time) == (0.3, 0.10, 0.3)
    d = r.step()[0]                     # outbound orig 0.5 > 0.3, not delayed
    assert d.time == 0.5
    assert r.overhead.total_delay_s == pytest.approx(0.3 + 0.19)
    assert r.overhead.max_delay_s == pytest.approx(0.3)
    t, _, dirs, _ = r.emitted_arrays()
    for sgn in (1, -1):
        assert np.all(np.diff(t[dirs == sgn]) >= 0)


def test_dummy_injection_precedes_real_packet_and_is_counted():
    r = sim()
    out = r.step(inject=[(500, 1), (40, -1)])
    assert [p.is_dummy for p in out] == [True, True, False]
    assert out[0].time == 0.0 and out[0].orig_index == -1 and out[-1].orig_index == 0
    assert r.overhead.dummy_packets == 2 and r.overhead.dummy_bytes == 540
    assert r.overhead.byte_overhead_ratio == pytest.approx(540 / S.sum())
    *_, dummy = r.emitted_arrays()
    assert dummy.sum() == 2


def test_validation_and_lifecycle():
    r = sim()
    with pytest.raises(ValueError):
        r.step(pad_bytes=-1)
    with pytest.raises(ValueError):
        r.step(delay_s=-0.1)
    with pytest.raises(ValueError):
        r.step(inject=[(0, 1)])
    with pytest.raises(ValueError):
        r.step(inject=[(10, 0)])
    r.run_unmodified()
    with pytest.raises(RuntimeError):
        r.step()
    first = r.reset()
    assert first.time == 0.0 and r.overhead.added_bytes == 0 and r.emitted == []
    for bad in ([[0.0, 1.0], [1], [1]], [[1.0, 0.0], [1, 1], [1, 1]],
                [[0.0], [1], [2]], [[0.0], [0], [1]]):
        with pytest.raises(ValueError):
            TrafficReplay(*bad)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_random_actions_preserve_invariants(seed):
    """Property test with seeded random actions (the simulator itself draws no randomness)."""
    rng = np.random.default_rng(seed)
    n = 200
    t = np.cumsum(rng.exponential(0.05, n))
    s = rng.integers(40, 1514, n)
    d = rng.choice(np.array([1, -1], dtype="i1"), n)
    r = TrafficReplay(t, s, d, max_packet_size=1514)
    requested = 0.0
    while not r.done:
        delay = float(rng.exponential(0.02)) if rng.random() < 0.5 else 0.0
        requested += delay
        inj = [(int(rng.integers(40, 600)), int(rng.choice([1, -1])))] if rng.random() < 0.1 else None
        r.step(pad_bytes=int(rng.integers(0, 200)), delay_s=delay, inject=inj)
    real = [p for p in r.emitted if not p.is_dummy]
    assert [p.orig_index for p in real] == list(range(n))          # every packet once, in order
    assert all(p.time >= t[p.orig_index] - 1e-12 for p in real)     # never early
    assert all(p.size >= s[p.orig_index] for p in real)             # never shrunk
    assert all(p.size <= max(s[p.orig_index], 1514) for p in real)  # cap respected
    for sgn in (1, -1):                                             # per-direction FIFO
        ts = [p.time for p in r.emitted if p.direction == sgn]
        assert all(b >= a for a, b in zip(ts, ts[1:]))
    added = sum(p.time - t[p.orig_index] for p in real)
    assert r.overhead.total_delay_s == pytest.approx(added)
    assert r.overhead.total_delay_s >= requested - 1e-9   # FIFO can only add delay
    assert r.overhead.padding_bytes == sum(p.size - s[p.orig_index] for p in real)
    assert r.overhead.dummy_bytes == sum(p.size for p in r.emitted if p.is_dummy)
    # determinism: identical seed -> identical emitted trace
    r2 = TrafficReplay(t, s, d, max_packet_size=1514)
    rng2 = np.random.default_rng(seed)
    rng2.exponential(0.05, n); rng2.integers(40, 1514, n); rng2.choice(np.array([1, -1]), n)
    while not r2.done:
        delay = float(rng2.exponential(0.02)) if rng2.random() < 0.5 else 0.0
        inj = [(int(rng2.integers(40, 600)), int(rng2.choice([1, -1])))] if rng2.random() < 0.1 else None
        r2.step(pad_bytes=int(rng2.integers(0, 200)), delay_s=delay, inject=inj)
    assert [(p.time, p.size, p.direction, p.is_dummy) for p in r2.emitted] == \
           [(p.time, p.size, p.direction, p.is_dummy) for p in r.emitted]


def test_known_limitation_fifo_collapses_queued_packets_to_zero_gap():
    """Documents current behaviour (see implementation_log.md, delay-model review): packets
    queued behind a delayed packet are emitted at the *same* instant, i.e. zero
    inter-arrival time, because transmission/serialisation time is not modelled."""
    r = TrafficReplay([0.0, 0.01, 0.02], [100, 100, 100], [1, 1, 1])
    times = [r.step(delay_s=0.5)[0].time, r.step()[0].time, r.step()[0].time]
    assert times == [0.5, 0.5, 0.5]


def test_from_config_reads_padding_cap():
    from pathlib import Path
    import yaml
    cfg_path = Path(__file__).resolve().parents[1] / "05_Experiments/configs/traffic_config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    r = TrafficReplay.from_config([0.0], [1500], [1], cfg)
    assert r.max_packet_size == 1514
    assert r.step(pad_bytes=100)[0].size == 1514
    assert TrafficReplay.from_config([0.0], [10], [1], {}).max_packet_size is None


def test_empty_trace():
    r = TrafficReplay([], [], [])
    assert r.done and r.reset() is None and r.run_unmodified() == []
