"""Tests for the Random Forest baseline: metrics, splits, leakage guards, reproducibility.
Synthetic arrays are generated in-test; they are not dataset content."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from attackers.random_forest import (COUNT_IDX, METADATA_KEYS, build_model, feature_matrix,
                                     select_rows)
from evaluation.metrics import classification_metrics
from traffic.feature_extractor import SUMMARY_FEATURE_NAMES

REPO = Path(__file__).resolve().parents[1]
RF_CFG = {"seed": 7, "model": {"n_estimators": 50, "n_jobs": 1, "class_weight": "balanced"},
          "data": {"exclude_empty_windows": True}}


def synth(n_per=40, seed=0):
    """3 verified devices + 1 unverified, local+remote, event+background, some empty rows."""
    rng = np.random.default_rng(seed)
    rows = []
    for d_i, dev in enumerate(["dev-a", "dev-b", "dev-c", "dev-unv"]):
        for scen in ("local-phone", "remote-phone"):
            if dev == "dev-c" and scen == "remote-phone":
                continue                                   # class only in training scenario
            for kind in ("event", "background"):
                for k in range(n_per):
                    x = rng.normal(d_i * 3.0, 1.0, len(SUMMARY_FEATURE_NAMES))
                    x[COUNT_IDX] = 0.0 if k < 2 else abs(x[COUNT_IDX]) + 1   # 2 empty per block
                    split = ("train", "train", "train", "val", "test")[k % 5]
                    if k % 17 == 0:
                        split = "excluded"
                    rows.append((x, dev, scen, kind, split, dev != "dev-unv", f"{scen}/{dev}",
                                 f"aa:00:00:00:00:{d_i:02x}", 1.5e9 + k))
    X, dev, scen, kind, split, ver, cid, mac, ts = zip(*rows)
    return {"summary_X": np.stack(X), "device": np.array(dev), "scenario": np.array(scen),
            "kind": np.array(kind), "split": np.array(split), "mac_verified": np.array(ver),
            "capture_id": np.array(cid), "device_mac": np.array(mac), "anchor_ts": np.array(ts),
            "position": np.arange(len(rows), dtype="f8")}


# ------------------------------------------------------------------------- metrics
def test_metrics_hand_computed():
    y_true = ["a", "a", "a", "b", "b", "c"]
    y_pred = ["a", "a", "b", "b", "b", "a"]
    m = classification_metrics(y_true, y_pred, ["a", "b", "c"])
    assert m["n"] == 6 and m["accuracy"] == pytest.approx(4 / 6)
    pa, ra = 2 / 3, 2 / 3
    pb, rb = 2 / 3, 1.0
    fa, fb = 2 * pa * ra / (pa + ra), 2 * pb * rb / (pb + rb)
    assert m["per_class"]["a"] == pytest.approx({"precision": pa, "recall": ra, "f1": fa, "support": 3})
    assert m["per_class"]["b"]["f1"] == pytest.approx(fb)
    assert m["per_class"]["c"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1}
    assert m["macro_f1"] == pytest.approx((fa + fb + 0) / 3)
    assert m["weighted_f1"] == pytest.approx((3 * fa + 2 * fb) / 6)
    assert m["confusion_matrix"] == [[2, 1, 0], [0, 2, 0], [1, 0, 0]]
    assert m["never_predicted"] == ["c"]


def test_metrics_reject_bad_input():
    with pytest.raises(ValueError):
        classification_metrics([], [], ["a"])
    with pytest.raises(ValueError):
        classification_metrics(["a"], ["a", "b"], ["a"])
    with pytest.raises(ValueError):
        classification_metrics(["z"], ["a"], ["a"])


# ------------------------------------------------------------------------- leakage guards
def test_feature_matrix_is_exactly_the_39_summary_features():
    d = synth()
    X = feature_matrix(d)
    assert X.shape[1] == 39
    np.testing.assert_array_equal(X, d["summary_X"])
    assert not set(SUMMARY_FEATURE_NAMES) & METADATA_KEYS


@pytest.mark.parametrize("bad", ["device_mac", "capture_id", "anchor_ts", "scenario", "src_ip"])
def test_feature_matrix_rejects_identifiers(bad):
    with pytest.raises(ValueError, match="not an allowed"):
        feature_matrix(synth(), (*SUMMARY_FEATURE_NAMES[:3], bad))


def test_predictions_do_not_depend_on_metadata():
    d = synth()
    _, base = _fit_eval(d, "within_session")
    d2 = dict(d)
    rng = np.random.default_rng(99)
    for k in ("device_mac", "capture_id", "anchor_ts", "position"):
        d2[k] = rng.permutation(d[k])                  # scramble identifiers and timestamps
    _, scrambled = _fit_eval(d2, "within_session")
    assert base == scrambled


def _fit_eval(d, mode, kind="event", cfg=RF_CFG):
    sel = select_rows(d, mode, kind, True)
    X, y = feature_matrix(d), d["device"]
    m = build_model(cfg["model"], cfg["seed"]).fit(X[sel["masks"]["train"]], y[sel["masks"]["train"]])
    preds = {p: m.predict(X[mask]).tolist() for p, mask in sel["masks"].items() if p != "train"}
    return m, preds


# ------------------------------------------------------------------------- splits
def test_within_session_rows():
    d = synth()
    sel = select_rows(d, "within_session", "event", True)
    masks = sel["masks"]
    assert sel["labels"] == ["dev-a", "dev-b", "dev-c"]           # unverified device absent
    for p, m in masks.items():
        assert set(d["split"][m]) == {p}
        assert d["mac_verified"][m].all() and set(d["kind"][m]) == {"event"}
        assert (d["summary_X"][m, COUNT_IDX] > 0).all()           # empty windows removed ...
    assert sum(sel["excluded_empty"]["train"].values()) > 0       # ... and counted
    assert not (masks["train"] & masks["test"]).any() and not (masks["train"] & masks["val"]).any()
    assert not np.isin(d["split"][masks["train"] | masks["val"] | masks["test"]], ["excluded"]).any()


def test_remote_holdout_rows_use_only_shared_identities():
    d = synth()
    sel = select_rows(d, "remote_holdout", "event", True)
    tr, te = sel["masks"]["train"], sel["masks"]["test"]
    assert set(d["scenario"][tr]) == {"local-phone"} and set(d["scenario"][te]) == {"remote-phone"}
    assert sel["labels"] == ["dev-a", "dev-b"]
    assert sel["dropped_classes"] == {"train_only": ["dev-c"], "test_only": []}
    assert set(d["device"][tr]) == set(d["device"][te]) == {"dev-a", "dev-b"}
    # remote mode ignores the temporal split column: all local rows (any split) are training
    assert {"train", "val", "test", "excluded"} <= set(d["split"][tr])


def test_select_rows_errors():
    d = synth()
    with pytest.raises(ValueError):
        select_rows(d, "random_shuffle", "event")
    d["mac_verified"][:] = False
    with pytest.raises(ValueError, match="empty training set"):
        select_rows(d, "within_session", "event")


# ------------------------------------------------------------------------- reproducibility
def test_same_seed_same_model_and_predictions():
    d = synth()
    m1, p1 = _fit_eval(d, "within_session")
    m2, p2 = _fit_eval(d, "within_session")
    assert p1 == p2
    X = feature_matrix(d)
    np.testing.assert_array_equal(m1.predict_proba(X), m2.predict_proba(X))
    assert m1.get_params()["random_state"] == RF_CFG["seed"]


def test_seed_must_come_from_config():
    with pytest.raises(ValueError):
        build_model({"random_state": 1}, 2)


def test_run_protocol_end_to_end():
    import run_rf_baseline as rb
    d = synth()
    model, out = rb.run_protocol(d, "within_session", "event", RF_CFG)
    assert set(out["metrics"]) == {"val", "test"}
    for mt in out["metrics"].values():
        assert sum(v["support"] for v in mt["per_class"].values()) == mt["n"]
        assert np.array(mt["confusion_matrix"]).sum() == mt["n"]
    assert out["split"]["train"]["windows"] == int(select_rows(d, "within_session", "event")["masks"]["train"].sum())
    _, out_r = rb.run_protocol(d, "remote_holdout", "event", RF_CFG)
    assert set(out_r["metrics"]) == {"test"} and out_r["labels"] == ["dev-a", "dev-b"]


# ------------------------------------------------------------------------- configs
def _yaml(p):
    return yaml.safe_load((REPO / p).read_text(encoding="utf-8"))


def test_remote_holdout_config_consistent_with_main():
    main = _yaml("05_Experiments/configs/traffic_config.yaml")
    hold = _yaml("05_Experiments/configs/traffic_config_remote_holdout.yaml")
    for k in ("seed", "dataset", "packets", "windows", "features", "simulator"):
        assert hold[k] == main[k], k
    accepted = [c for c in main["captures"] if c["mac_verified"]]
    assert [c for c in hold["captures"] if "/local-phone/" in c["pcap"]] == accepted
    remote = [c for c in hold["captures"] if "/remote-phone/" in c["pcap"]]
    assert len(remote) == 6 and all(c["mac_verification"] == "verified_same_capture" for c in remote)
    assert hold["split"]["by_scenario"] == {"local-phone": "train", "remote-phone": "test"}


def test_main_config_approved_values():
    main = _yaml("05_Experiments/configs/traffic_config.yaml")
    assert main["windows"]["pre_event_s"] == 1.0 and main["windows"]["post_event_s"] == 30.0
    assert main["features"]["sequence_length"] == 256
    assert main["simulator"]["max_packet_size"] == 1514
    acc = [c for c in main["captures"] if c["mac_verified"]]
    assert len(acc) == 14
    assert sum(c["mac_verification"] == "verified_other_capture" for c in acc) == 4
    unv = [c for c in main["captures"] if not c["mac_verified"]]
    assert sorted(c["pcap"].split("/")[-1] for c in unv) == [
        "ecobee-thermostat-fan.wlan1.local.pcap", "ecobee-thermostat-hvac.wlan1.local.pcap",
        "nest-thermostat.wlan1.local.pcap"]
    assert all(c["mac_verification"] == "unverified" for c in unv)


# ------------------------------------------------------------------------- real processed data
PROC = REPO / "02_Datasets/processed"


@pytest.mark.real_data
@pytest.mark.skipif(not (PROC / "pingpong_m1/windows.npz").exists(), reason="processed data absent")
def test_real_within_session_class_set():
    d = dict(np.load(PROC / "pingpong_m1/windows.npz"))
    sel = select_rows(d, "within_session", "event")
    assert len(sel["labels"]) == 11
    assert not {"ecobee-thermostat", "nest-thermostat"} & set(sel["labels"])
    used = sel["masks"]["train"] | sel["masks"]["val"] | sel["masks"]["test"]
    assert set(d["mac_verification"][used]) <= {"verified_same_capture", "verified_other_capture"}


@pytest.mark.real_data
@pytest.mark.skipif(not (PROC / "pingpong_m1_remote_holdout/windows.npz").exists(),
                    reason="processed data absent")
def test_real_remote_holdout_class_set():
    d = dict(np.load(PROC / "pingpong_m1_remote_holdout/windows.npz"))
    sel = select_rows(d, "remote_holdout", "event")
    assert sel["labels"] == ["amazon-plug", "dlink-plug", "rachio-sprinkler", "ring-alarm", "tplink-plug"]
    assert set(d["scenario"][sel["masks"]["test"]]) == {"remote-phone"}
