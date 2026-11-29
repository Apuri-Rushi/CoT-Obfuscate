"""TrafficReplay extensions (D27): serialisation gap, latency bound, time-driven dummies.
All packet data is synthetic."""
import numpy as np
import pytest

from traffic.traffic_replay import TrafficReplay

RATE = 10_000_000          # 10 Mbit/s -> 1000 B take 0.8 ms
SER_1000 = 1000 * 8 / RATE


def test_serialisation_keeps_untransformed_replay_exact():
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.exponential(0.0005, 500))           # many gaps shorter than serialisation
    s = rng.integers(60, 1514, 500)
    d = rng.choice(np.array([1, -1], dtype="i1"), 500)
    r = TrafficReplay(t, s, d, max_packet_size=1514, link_rate_bps=RATE, max_added_latency_s=0.05)
    out = r.run_unmodified()
    assert [p.time for p in out] == t.tolist()
    assert r.overhead.total_delay_s == 0 and r.overhead.latency_bound_violations == 0


def test_padding_alone_never_shifts_times_with_serialisation():
    t = np.array([0.0, 0.0001, 0.0002, 0.0003])
    r = TrafficReplay(t, [100, 100, 100, 100], [1, 1, 1, 1], max_packet_size=1514, link_rate_bps=RATE)
    while not r.done:
        r.step(pad_bytes=1000)
    assert [p.time for p in r.emitted] == t.tolist()


def test_queued_packets_keep_min_of_serialisation_and_original_gap():
    # orig gaps 0.01 s (> serialisation) and 0.0001 s (< serialisation)
    r = TrafficReplay([0.0, 0.01, 0.0101], [1000, 1000, 1000], [1, 1, 1], link_rate_bps=RATE)
    a = r.step(delay_s=0.05)[0].time
    b = r.step()[0].time
    c = r.step()[0].time
    assert a == pytest.approx(0.05)
    assert b == pytest.approx(a + SER_1000)                # gap = min(0.8 ms, 10 ms)
    assert c == pytest.approx(b + 0.0001)                  # gap = min(0.8 ms, 0.1 ms)
    # without a link rate the old zero-gap behaviour is unchanged
    r0 = TrafficReplay([0.0, 0.01, 0.0101], [1000, 1000, 1000], [1, 1, 1])
    assert [r0.step(delay_s=0.05)[0].time, r0.step()[0].time, r0.step()[0].time] == [0.05, 0.05, 0.05]


def test_dummy_occupies_link_for_full_serialisation():
    r = TrafficReplay([1.0], [100], [1], link_rate_bps=RATE)
    dmy = r.inject_at(1.0, 1000, 1)
    real = r.step()[0]
    assert dmy.time == 1.0 and dmy.is_dummy
    assert real.time == pytest.approx(1.0 + SER_1000)
    assert r.overhead.total_delay_s == pytest.approx(SER_1000)


def test_inject_at_in_idle_gap_and_after_end():
    r = TrafficReplay([0.0, 10.0], [100, 100], [1, -1])
    r.step()
    g = r.inject_at(5.0, 300, 1)                          # idle gap between real packets
    r.step()
    e = r.inject_at(20.0, 300, 1)                         # after the last real packet
    rec = r.emitted_record()
    assert rec["time"].tolist() == [0.0, 5.0, 10.0, 20.0]
    assert rec["is_dummy"].tolist() == [False, True, False, True]
    assert rec["orig_index"].tolist() == [0, -1, 1, -1]
    assert np.isnan(rec["orig_time"][1]) and rec["orig_size"][1] == 0
    assert g.time == 5.0 and e.time == 20.0
    assert r.overhead.dummy_packets == 2 and r.overhead.dummy_bytes == 600


def test_simulation_clock_is_enforced():
    r = TrafficReplay([0.0, 1.0], [100, 100], [1, 1])
    r.step()
    with pytest.raises(ValueError):
        r.inject_at(-0.5, 100, 1)                         # before a processed packet
    r.inject_at(2.0, 100, 1)
    with pytest.raises(RuntimeError):
        r.step()                                          # real packet at 1.0 after dummy at 2.0
    for bad in ((np.nan, 100, 1), (3.0, 0, 1), (3.0, 100, 0)):
        with pytest.raises(ValueError):
            TrafficReplay([0.0], [1], [1]).inject_at(*bad)


def test_latency_bound_clips_requests_and_counts_violations():
    r = TrafficReplay([0.0, 0.001], [100, 100], [1, 1], max_added_latency_s=0.05)
    a = r.step(delay_s=0.2)[0]
    b = r.step()[0]
    assert a.time == pytest.approx(0.05)                  # clipped request
    assert b.time == pytest.approx(0.05)                  # FIFO: 0.049 s added, within bound
    assert r.overhead.clipped_delay_requests == 1 and r.overhead.latency_bound_violations == 0
    # queueing behind dummies can exceed the bound: counted, never dropped or reordered
    r2 = TrafficReplay([0.0], [100], [1], link_rate_bps=8_000, max_added_latency_s=0.05)
    r2.inject_at(0.0, 100, 1)                              # occupies the link 0.1 s
    p = r2.step()[0]
    assert p.time == pytest.approx(0.1) and r2.overhead.latency_bound_violations == 1
    assert r2.overhead.real_packets == 1


def test_from_config_reads_new_keys_and_validates():
    r = TrafficReplay.from_config([0.0], [10], [1], {"simulator": {
        "max_packet_size": 1514, "link_rate_bps": RATE, "max_added_latency_s": 0.05}})
    assert (r.link_rate_bps, r.max_added_latency_s) == (RATE, 0.05)
    for kw in ({"link_rate_bps": 0}, {"max_added_latency_s": -1.0}):
        with pytest.raises(ValueError):
            TrafficReplay([0.0], [1], [1], **kw)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_actions_with_extensions_preserve_invariants(seed):
    rng = np.random.default_rng(seed)
    n = 300
    t = np.cumsum(rng.exponential(0.01, n))
    s = rng.integers(40, 1514, n)
    d = rng.choice(np.array([1, -1], dtype="i1"), n)
    r = TrafficReplay(t, s, d, max_packet_size=1514, link_rate_bps=RATE, max_added_latency_s=0.02)
    dummies = np.sort(rng.uniform(t[0], t[-1] + 1, 40))
    j = 0
    for i in range(n):
        while j < len(dummies) and dummies[j] <= t[i]:
            r.inject_at(dummies[j], int(rng.integers(40, 600)), 1)
            j += 1
        r.step(pad_bytes=int(rng.integers(0, 200)), delay_s=float(rng.uniform(0, 0.03)))
    for x in dummies[j:]:
        r.inject_at(x, 100, 1)
    rec = r.emitted_record()
    real = ~rec["is_dummy"]
    assert np.array_equal(np.sort(rec["orig_index"][real]), np.arange(n))   # every packet once
    assert np.all(rec["time"][real] >= rec["orig_time"][real] - 1e-12)      # never early
    for sgn in (1, -1):                                                     # per-direction order kept
        oi = rec["orig_index"][real & (rec["direction"] == sgn)]
        assert np.all(np.diff(oi) > 0)
        ts = rec["time"][rec["direction"] == sgn]
        assert np.all(np.diff(ts) >= 0)
    assert rec["size"].sum() == s.sum() + r.overhead.added_bytes
    assert r.overhead.dummy_packets == len(dummies)
