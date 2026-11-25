"""Whole-trace transformation, re-windowing, overhead accounting and frozen evaluation.
Synthetic data except the tests marked ``real_data`` (skipped when the frozen data is absent)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from attackers.cnn1d import MaskedCNN1D
from attackers.random_forest import METADATA_KEYS
from attackers.sequence_data import NormStats
from evaluation.frozen_attackers import FrozenCNN
from obfuscation.dummy import SizeDistribution
from obfuscation.transform import Condition, transform_trace
from run_obfuscation_eval import check_identity, window_overhead
from traffic.feature_extractor import sequence_features, summary_features
from traffic.preprocessing import DeviceTrace, cut_window
from traffic.rewindow import GROUND_TRUTH_KEYS, rewindow

REPO = Path(__file__).resolve().parents[1]
SIM = {"max_packet_size": 1514, "link_rate_bps": 10_000_000, "max_added_latency_s": 0.05}
PRE, POST, L = 1.0, 10.0, 64
DIST = SizeDistribution({1: np.array([90, 150, 600]), -1: np.array([70])}, "synthetic")


def _trace(seed=0, n=400, span=200.0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(1000.0, 1000.0 + span, n))
    return t, rng.integers(60, 1514, n).astype("i8"), rng.choice(np.array([1, -1], dtype="i1"), n)


def _dataset(traces, anchors_per_cap=6):
    """windows dict in the processed format, cut from the given original traces."""
    rows = {k: [] for k in ("summary_X", "sequence_X", "sequence_mask", "sequence_truncated",
                            "anchor_ts", "capture_id", "device", "kind", "device_mac")}
    for cid, (t, s, d) in traces.items():
        tr = DeviceTrace(t, s, d, {})
        for a in np.linspace(t[0] + 5, t[-1] - 15, anchors_per_cap):
            w = cut_window(tr, a - PRE, a + POST)
            seq, m, tc = sequence_features(w, L)
            for k, v in (("summary_X", summary_features(w)), ("sequence_X", seq), ("sequence_mask", m),
                         ("sequence_truncated", tc), ("anchor_ts", a), ("capture_id", cid),
                         ("device", cid), ("kind", "event"), ("device_mac", "aa:bb")):
                rows[k].append(v)
    return {k: np.asarray(v) if k in ("capture_id", "device", "kind", "device_mac", "anchor_ts",
                                      "sequence_truncated") else np.stack(v) for k, v in rows.items()}


def _run(traces, cond, seed=11):
    recs, ovs = {}, {}
    for cid, (t, s, d) in traces.items():
        recs[cid], ovs[cid] = transform_trace(t, s, d, cond, SIM, seed=seed, capture_id=cid,
                                              span=(t[0] - 10, t[-1] + 10), size_dist=DIST)
    return recs, ovs


TRACES = {"capA": _trace(0), "capB": _trace(1)}
DATA = _dataset(TRACES)
COMBINED = Condition.from_dict("c", {"padding": {"policy": "uniform", "max_bytes": 128},
                                     "jitter": {"max_delay_s": 0.02}, "dummy": {"rate_hz": 1.0}})


def test_identity_reproduces_original_windows_exactly():
    recs, ovs = _run(TRACES, Condition("original"))
    tw = rewindow(DATA, recs, TRACES, PRE, POST, L)
    check_identity(tw, DATA)
    assert all(o["added_bytes"] == 0 and o["added_latency_total_s"] == 0 for o in ovs.values())
    assert tw["gt_real_left"].sum() == 0 and tw["gt_real_entered"].sum() == 0
    assert "device_mac" not in tw                        # private field dropped


def test_dummies_are_observed_with_mask_one_and_ground_truth_kept():
    recs, _ = _run(TRACES, Condition.from_dict("d", {"dummy": {"rate_hz": 2.0}}))
    tw = rewindow(DATA, recs, TRACES, PRE, POST, L)
    assert tw["gt_n_dummy"].sum() > 0
    # every dummy position inside the sequence is a mask=1 position (D26)
    assert np.all(tw["sequence_mask"][tw["gt_seq_is_dummy"]])
    # mask=1 exactly on the first min(n_packets, L) positions: real + dummy
    n_obs = np.minimum(tw["gt_n_real"] + tw["gt_n_dummy"], L)
    assert np.array_equal(tw["sequence_mask"].sum(1), n_obs)
    assert np.array_equal(tw["summary_X"][:, 0], tw["gt_n_real"] + tw["gt_n_dummy"])  # RF sees them
    assert np.all(np.isin(tw["sequence_X"][..., 1][tw["gt_seq_is_dummy"]], [90, 150, 600]))
    assert np.all(tw["sequence_X"][..., 2][tw["gt_seq_is_dummy"]] == 1)               # outbound only


def test_ground_truth_never_reaches_models():
    assert GROUND_TRUTH_KEYS <= METADATA_KEYS
    recs, _ = _run(TRACES, COMBINED)
    tw = rewindow(DATA, recs, TRACES, PRE, POST, L)
    torch.manual_seed(0)
    m = FrozenCNN(MaskedCNN1D(2).eval(), ["capA", "capB"], NormStats((1.0, 0.5), (2.0, 0.3), 1), 0, {})
    rows = np.ones(len(tw["anchor_ts"]), bool)
    p1 = m.predict(tw, rows)
    tampered = dict(tw)
    for k in GROUND_TRUTH_KEYS:
        tampered[k] = np.zeros_like(tw[k])
    tampered["gt_seq_is_dummy"] = ~tw["gt_seq_is_dummy"]
    assert np.array_equal(p1, m.predict(tampered, rows))


def test_frozen_cnn_uses_given_normalisation_not_refitted():
    recs, _ = _run(TRACES, COMBINED)
    tw = rewindow(DATA, recs, TRACES, PRE, POST, L)
    torch.manual_seed(0)
    net = MaskedCNN1D(2).eval()
    rows = np.ones(len(tw["anchor_ts"]), bool)
    a = FrozenCNN(net, ["x", "y"], NormStats((1.0, 0.5), (2.0, 0.3), 1), 0, {})
    with torch.no_grad():
        x = np.zeros((rows.sum(), 4, L), dtype="f4")
        seq, mask = tw["sequence_X"].astype("f8"), tw["sequence_mask"]
        x[:, 0] = (np.log1p(seq[..., 0] * 1000) - 1.0) / 2.0
        x[:, 1] = (seq[..., 1] / 1514 - 0.5) / 0.3
        x[:, 2] = seq[..., 2]
        x[:, 3] = 1.0
        x *= mask[:, None, :]
        want = net(torch.as_tensor(x), torch.as_tensor(mask)).argmax(1).numpy()
    assert np.array_equal(a.predict(tw, rows), np.array(["x", "y"])[want])


def test_accounting_identities_and_boundary_counts():
    recs, ovs = _run(TRACES, COMBINED)
    tw = rewindow(DATA, recs, TRACES, PRE, POST, L)
    for cid, o in ovs.items():
        assert o["lost_real_packets"] == 0 and o["real_packets"] == len(TRACES[cid][0])
        assert o["transformed_bytes"] == o["original_bytes"] + o["padding_bytes"] + o["dummy_bytes"]
        assert o["transformed_packets"] == o["real_packets"] + o["dummy_packets"]
        assert o["added_latency_max_s"] <= 0.05 + 1e-9 or o["latency_bound_violations"] > 0
    assert np.array_equal(tw["gt_bytes"], tw["gt_real_orig_bytes"] + tw["gt_padding_bytes"] + tw["gt_dummy_bytes"])
    assert np.array_equal(tw["gt_n_real"], tw["gt_orig_n"] - tw["gt_real_left"] + tw["gt_real_entered"])
    assert np.all(tw["gt_padding_bytes"] >= 0) and np.all(tw["gt_seq_added_delay"] >= -1e-12)
    w = window_overhead(tw, np.ones(len(tw["anchor_ts"]), bool), L)
    assert w["transformed_bytes"] == w["original_bytes"] + w["added_bytes"] + w["real_orig_bytes_net_shift"]
    assert w["transformed_packets"] == (w["original_packets"] - w["real_packets_left_window"]
                                        + w["real_packets_entered_window"] + w["dummy_packets"])
    # inter-arrival times stay physically valid
    assert np.all(tw["sequence_X"][..., 0][tw["sequence_mask"]] >= 0)


def test_mechanisms_are_independent_and_seeded():
    pad = Condition.from_dict("p", {"padding": {"policy": "uniform", "max_bytes": 128}})
    jit = Condition.from_dict("j", {"jitter": {"max_delay_s": 0.02}})
    rp, op = _run(TRACES, pad)
    rj, oj = _run(TRACES, jit)
    for cid, (t, s, d) in TRACES.items():
        assert np.array_equal(rp[cid]["time"], t)                     # padding: timing untouched
        assert np.array_equal(np.sort(rj[cid]["size"]), np.sort(s))   # jitter: sizes untouched
        inb = d == -1                                                 # outbound-only mechanisms
        order = rp[cid]["orig_index"]
        assert np.array_equal(rp[cid]["size"][inb[order]], s[order][inb[order]])
        assert op[cid]["dummy_packets"] == 0 and oj[cid]["padding_bytes"] == 0
    rc, _ = _run(TRACES, COMBINED)
    rc2, _ = _run(TRACES, COMBINED)
    rc3, _ = _run(TRACES, COMBINED, seed=12)
    for cid in TRACES:
        assert all(np.array_equal(rc[cid][k], rc2[cid][k], equal_nan=True) for k in rc[cid])
        assert not np.array_equal(rc[cid]["size"], rc3[cid]["size"])
        # the padding draws of the combined condition equal those of padding-only (same keys)
        real = ~rc[cid]["is_dummy"]
        pc = np.zeros(len(TRACES[cid][0]), "i8"); pc[rc[cid]["orig_index"][real]] = rc[cid]["size"][real]
        pp = np.zeros_like(pc); pp[rp[cid]["orig_index"]] = rp[cid]["size"]
        assert np.array_equal(pc, pp)


def test_condition_parsing():
    assert Condition.from_dict("o", {}).is_identity
    with pytest.raises(ValueError):
        Condition.from_dict("x", {"shuffle": {}})
    with pytest.raises(ValueError):
        transform_trace([0.0], [10], [1], Condition.from_dict("d", {"dummy": {"rate_hz": 1}}), SIM,
                        seed=0, capture_id="c")


# ------------------------------------------------------------------------------- real data
PDIR = REPO / "02_Datasets/processed/pingpong_m1"
CNN_RES = REPO / "05_Experiments/results/cnn_baseline/20261119_m2_cnn"
need_frozen = pytest.mark.skipif(not (PDIR / "windows.npz").exists() or not CNN_RES.exists(),
                                 reason="frozen processed dataset or baseline runs absent")


@pytest.mark.real_data
@need_frozen
def test_real_identity_transform_and_frozen_models_reproduce_baseline():
    import yaml
    from evaluation.frozen_attackers import load_cnn, load_rf, original_test_rows
    from run_obfuscation_eval import load_mode, transform_mode

    data, manifest, traces, spans = load_mode(PDIR)
    tw, per_cap, total = transform_mode(data, traces, spans, Condition("original"), SIM, 0, None,
                                        1.0, 30.0, 256)
    check_identity(tw, data)
    assert total["added_bytes"] == 0 and total["lost_real_packets"] == 0
    cfg = yaml.safe_load((REPO / "05_Experiments/configs/cnn_baseline.yaml").read_text(encoding="utf-8"))
    rows, labels = original_test_rows(data, "within_session", "event")
    m = load_cnn(CNN_RES, REPO / "05_Experiments/checkpoints/cnn_baseline/20261119_m2_cnn",
                 "within_session", "event", 42, cfg["model"])
    acc = float((m.predict(tw, rows) == tw["device"][rows]).mean())
    assert acc == m.record["metrics"]["test"]["accuracy"]
    rf = load_rf(REPO / "05_Experiments/results/rf_baseline/20261118_m1_rf",
                 REPO / "05_Experiments/checkpoints/rf_baseline/20261118_m1_rf", "within_session", "event")
    assert float((rf.predict(tw, rows) == tw["device"][rows]).mean()) == rf.record["metrics"]["test"]["accuracy"]
    assert labels == m.labels == rf.labels
