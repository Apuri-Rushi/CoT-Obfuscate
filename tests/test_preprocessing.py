import json

import numpy as np
import pytest

from conftest import DEV_MAC, GW_MAC, device_frame, synthetic_config, write_pcap
from traffic.dataset_loader import load_packets
from traffic.preprocessing import (
    BACKGROUND_LABEL, DeviceTrace, apply_standardizer, background_anchors, build_dataset,
    check_event_spacing, cut_window, device_trace, fit_standardizer, load_processed,
    scenario_split, sha256_file, temporal_split, write_outputs,
)
from conftest import eth_arp


# ---------------------------------------------------------------- device trace
def test_device_trace_direction_filtering_and_sorting(tmp_path):
    recs = [(5.0, device_frame(+1, 10)), (1.0, device_frame(-1, 20)),
            (2.0, eth_arp(DEV_MAC)), (3.0, device_frame(+1, 30, lan_peer=True))]
    pk, _ = load_packets(write_pcap(tmp_path / "d.pcap", recs), macs=[DEV_MAC])
    tr = device_trace(pk, DEV_MAC)
    np.testing.assert_allclose(tr.times, [1.0, 3.0, 5.0])
    assert tr.directions.tolist() == [-1, 1, 1]
    assert tr.stats["dropped_non_ip"] == 1 and tr.stats["reordered_by_time"] == 1
    tr2 = device_trace(pk, DEV_MAC, include_non_ip=True)
    assert len(tr2.times) == 4
    tr3 = device_trace(pk, DEV_MAC, exclude_lan_peers=True)
    np.testing.assert_allclose(tr3.times, [1.0, 5.0])
    assert tr3.stats["dropped_lan_peer"] == 1
    ipl = device_trace(pk, DEV_MAC, size_field="ip_len")
    assert ipl.sizes.tolist() == [20 + 20 + 20, 20 + 20 + 30, 20 + 20 + 10]
    with pytest.raises(ValueError):
        device_trace(pk, DEV_MAC, size_field="ip_len", include_non_ip=True)


# ---------------------------------------------------------------- windows
def _trace(times):
    t = np.asarray(times, dtype="f8")
    return DeviceTrace(t, np.full(len(t), 100), np.ones(len(t), dtype="i1"), {})


def test_cut_window_is_half_open_and_rebased():
    w = cut_window(_trace([9.0, 10.0, 12.0, 26.0, 30.0]), 10.0, 26.0)
    np.testing.assert_allclose(w.times, [0.0, 2.0])
    assert w.duration == 16.0


def test_event_spacing_and_background_anchor_checks():
    ev = np.array([0.0, 132.0, 264.0])
    check_event_spacing(ev, 1.0, 15.0)
    np.testing.assert_allclose(background_anchors(ev, 1.0, 15.0), [66.0, 198.0])
    with pytest.raises(ValueError):
        check_event_spacing(ev, 1.0, 140.0)
    background_anchors(ev, 1.0, 60.0)           # [65,126) fits between [-1,60) and [131,192)
    check_event_spacing(ev, 1.0, 66.0)          # event windows alone still fit ...
    with pytest.raises(ValueError):
        background_anchors(ev, 1.0, 66.0)       # ... but background [65,131) overlaps [-1,66)


# ---------------------------------------------------------------- splits
def test_temporal_split_blocks_and_guards():
    pos = np.concatenate([np.arange(100), np.arange(99) + 0.5])
    s = temporal_split(pos, 100, (0.6, 0.2, 0.2), guard=1)
    order = np.argsort(pos)
    p, s = pos[order], s[order]
    assert p[s == "train"].max() < p[s == "val"].min()
    assert p[s == "val"].max() < p[s == "test"].min()
    assert set(p[s == "excluded"]) == {59.0, 59.5, 79.0, 79.5}
    assert (s == "train").sum() == 59 + 59 and (s == "test").sum() == 20 + 19
    s0 = temporal_split(pos, 100, (0.6, 0.2, 0.2), guard=0)
    assert not np.any(s0 == "excluded")


@pytest.mark.parametrize("fr,guard", [((0.5, 0.5, 0.0), 1), ((0.6, 0.2, 0.3), 1),
                                      ((0.98, 0.01, 0.01), 1), ((0.6, 0.2, 0.2), -1)])
def test_temporal_split_rejects_bad_parameters(fr, guard):
    with pytest.raises(ValueError):
        temporal_split(np.arange(100.0), 100, fr, guard)


def test_scenario_split():
    s = scenario_split(np.array(["local-phone", "remote-phone", "ifttt"]),
                       {"local-phone": "train", "remote-phone": "test"})
    assert s.tolist() == ["train", "test", "excluded"]
    with pytest.raises(ValueError):
        scenario_split(np.array(["a"]), {"a": "training"})


# ---------------------------------------------------------------- scaling
def test_standardizer_zero_variance_and_train_only():
    x = np.array([[1.0, 5.0], [3.0, 5.0]])
    m, s = fit_standardizer(x)
    np.testing.assert_allclose(m, [2.0, 5.0])
    np.testing.assert_allclose(s, [1.0, 1.0])
    np.testing.assert_allclose(apply_standardizer(x, m, s), [[-1, 0], [1, 0]])
    with pytest.raises(ValueError):
        fit_standardizer(np.zeros((0, 2)))


# ---------------------------------------------------------------- end to end
def test_build_dataset_end_to_end(synthetic_dataset, tmp_path):
    root = synthetic_dataset["root"]
    cfg = synthetic_config(root, tmp_path / "out")
    res = build_dataset(cfg, base=tmp_path)
    a = res["arrays"]
    n_ev = len(synthetic_dataset["events"])
    assert len(a["kind"]) == n_ev + (n_ev - 1)
    ev = a["kind"] == "event"
    assert set(a["event_type"][ev]) == {"unspecified"}
    assert set(a["event_type"][~ev]) == {BACKGROUND_LABEL}
    assert set(a["mac_verification"]) == {"unverified"}   # default when config gives none
    assert res["captures"][0]["mac_verification"] == "unverified"
    # event windows contain the 3 IP burst packets (ARP dropped); background has the keep-alive
    names = list(json.loads(json.dumps(res["captures"]))[0].keys())
    assert "device_packets" in names
    from traffic.feature_extractor import SUMMARY_FEATURE_NAMES as N
    cnt = a["summary_X"][:, N.index("all_count")]
    assert np.all(cnt[ev] == 3) and np.all(cnt[~ev] == 1)
    # the per-event payload ramp is visible in the first outbound packet's size
    first_size = a["sequence_X"][ev][:, 0, 1]
    assert np.all(np.diff(first_size) == 1)
    # split sanity: windows in different splits never interleave in time
    for x, y in (("train", "val"), ("val", "test")):
        assert a["anchor_ts"][a["split"] == x].max() < a["anchor_ts"][a["split"] == y].min()
    # scaler is fitted on train rows only: matches a manual fit
    m, s = fit_standardizer(a["summary_X"][a["split"] == "train"])
    np.testing.assert_allclose(res["scalers"]["summary_mean"], m)


def test_scaler_ignores_non_train_rows(synthetic_dataset, tmp_path):
    root = synthetic_dataset["root"]
    res1 = build_dataset(synthetic_config(root, tmp_path / "o1"), base=tmp_path)
    # Rewrite the pcap so that only test-period traffic changes (bigger packets late on)
    ev = synthetic_dataset["events"]
    recs = []
    for i, e in enumerate(ev):
        late = i >= 16
        recs += [(e + 0.5, device_frame(+1, 900 if late else 100 + i)),
                 (e + 0.7, device_frame(-1, 200)), (e + 2.0, device_frame(+1, 50)),
                 (e + 66.0, device_frame(+1, 10))]
    recs = [(ev[0] - 30.0, device_frame(+1, 1))] + recs + [(ev[-1] + 90.0, device_frame(+1, 1))]
    write_pcap(synthetic_dataset["pcap"], recs)
    res2 = build_dataset(synthetic_config(root, tmp_path / "o2"), base=tmp_path)
    tr = res1["arrays"]["split"] == "train"
    assert np.array_equal(tr, res2["arrays"]["split"] == "train")
    np.testing.assert_allclose(res1["scalers"]["summary_mean"], res2["scalers"]["summary_mean"])
    assert not np.allclose(res1["arrays"]["summary_X"], res2["arrays"]["summary_X"])


def test_write_outputs_reproducible_and_raw_untouched(synthetic_dataset, tmp_path):
    root = synthetic_dataset["root"]
    raw = [synthetic_dataset["pcap"], *sorted((synthetic_dataset["unit"] / "timestamps").glob("*"))]
    before = {p: sha256_file(p) for p in raw}
    outs = []
    for name in ("r1", "r2"):
        cfg = synthetic_config(root, tmp_path / name)
        outs.append(write_outputs(build_dataset(cfg, base=tmp_path), cfg, None,
                                  tmp_path / name, base=tmp_path))
    assert before == {p: sha256_file(p) for p in raw}
    d1, d2 = load_processed(outs[0]), load_processed(outs[1])
    assert d1.keys() == d2.keys()
    for k in d1:
        np.testing.assert_array_equal(d1[k], d2[k])
    tr = d1["split"] == "train"
    np.testing.assert_allclose(d1["summary_X_std"][tr].mean(axis=0), 0, atol=1e-9)
    assert np.all(d1["sequence_X_std"][~d1["sequence_mask"]] == 0)
    man = json.loads((outs[0] / "manifest.json").read_text())
    assert man["raw_files"][0]["sha256"] == before[synthetic_dataset["pcap"]]
    assert man["warnings"] == [] and man["seed"] == 42
    assert (outs[0] / "device_traces").is_dir()
    with pytest.raises(FileExistsError):
        write_outputs(build_dataset(cfg, base=tmp_path), cfg, None, outs[0], base=tmp_path)


def test_unknown_capture_and_empty_train_fail(synthetic_dataset, tmp_path):
    root = synthetic_dataset["root"]
    cfg = synthetic_config(root, tmp_path / "o")
    cfg["captures"][0]["pcap"] = "evaluation-datasets/nope.pcap"
    with pytest.raises(FileNotFoundError):
        build_dataset(cfg, base=tmp_path)
    cfg = synthetic_config(root, tmp_path / "o", split={"strategy": "by_scenario",
                                                       "by_scenario": {"ifttt": "train"}})
    with pytest.raises(ValueError, match="training split is empty"):
        build_dataset(cfg, base=tmp_path)
