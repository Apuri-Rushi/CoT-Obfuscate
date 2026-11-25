"""Tests for the 1D-CNN attacker (Milestone 2). SYNTHETIC data only; no real dataset is read
and no real experiment is run."""
import copy
import json

import numpy as np
import pytest
import torch
import yaml

import run_cnn_baseline as rc
from attackers.cnn1d import MaskedCNN1D, build_model, masked_mean_max, n_parameters
from attackers.random_forest import COUNT_IDX, select_rows
from attackers.sequence_data import (apply_norm, balanced_class_weights, encode_labels, fit_norm,
                                     local_validation_split, protocol_rows, sequence_inputs)
from traffic.preprocessing import temporal_split

L = 32
CFG = {
    "seeds": [1, 2],
    "model": {"in_channels": 4, "channels": [32, 64, 64], "kernels": [5, 5, 3], "hidden": 64, "dropout": 0.3},
    "training": {"learning_rate": 0.003, "weight_decay": 0.0001, "batch_size": 16, "max_epochs": 30,
                 "patience": 8, "torch_num_threads": 1, "deterministic_algorithms": True},
    "data": {"exclude_empty_windows": True, "window_kinds": ["event", "background"]},
    "modes": {"within_session": {"processed_dir": "x", "description": "d"},
              "remote_holdout": {"processed_dir": "x", "description": "d",
                                 "holdout_validation": {"fractions": [0.6, 0.2, 0.2], "guard_events": 1}}},
}
SIZES = {"dev-a": 100, "dev-b": 600, "dev-c": 1200, "dev-unv": 900}


def synth(n_events=20, seed=0):
    """PingPong-like synthetic arrays: 3 verified devices (+1 unverified), local and remote
    scenarios (dev-c local only), event + background windows, some empty windows."""
    rng = np.random.default_rng(seed)
    rows = []
    for dev, base in SIZES.items():
        for scen in ("local-phone", "remote-phone"):
            if dev == "dev-c" and scen == "remote-phone":
                continue
            cid = f"{scen}/standalone/{dev}/{dev}.cap"
            positions = [float(i) for i in range(n_events)] + [i + 0.5 for i in range(n_events - 1)]
            split = temporal_split(np.array(positions), n_events, (0.6, 0.2, 0.2), 1) \
                if scen == "local-phone" else np.array(["test"] * len(positions))
            for pos, sp in zip(positions, split):
                kind = "event" if pos == int(pos) else "background"
                n = 0 if (kind == "background" and int(pos) % 4 == 0) else int(rng.integers(4, L))
                seq = np.zeros((L, 3), dtype="f4")
                seq[:n, 0] = rng.exponential(0.05, n)
                seq[:n, 1] = np.clip(rng.normal(base, 20, n), 54, 6000)
                seq[:n, 2] = rng.choice([-1.0, 1.0], n)
                mask = np.zeros(L, bool)
                mask[:n] = True
                summ = np.zeros(39)
                summ[COUNT_IDX] = n
                rows.append((seq, mask, summ, dev, scen, kind, sp, dev != "dev-unv", cid, pos,
                             1.5e9 + pos, f"02:00:00:00:00:{len(rows) % 256:02x}"))
    seq, mask, summ, dev, scen, kind, sp, ver, cid, pos, ts, mac = zip(*rows)
    return {"sequence_X": np.stack(seq), "sequence_mask": np.stack(mask), "summary_X": np.stack(summ),
            "device": np.array(dev), "scenario": np.array(scen), "kind": np.array(kind),
            "split": np.array(sp), "mac_verified": np.array(ver), "capture_id": np.array(cid),
            "position": np.array(pos), "anchor_ts": np.array(ts), "device_mac": np.array(mac)}


# ============================================================== model
def test_output_dimensions_and_parameter_count():
    model = MaskedCNN1D(11)
    x = torch.randn(5, 4, 256)
    m = torch.ones(5, 256, dtype=torch.bool)
    assert model(x, m).shape == (5, 11)
    assert n_parameters(model) == 32299        # 672 + 10304 + 12352 + 8256 + 715
    assert not any(isinstance(mod, torch.nn.BatchNorm1d) for mod in model.modules())


def test_masked_pooling_short_long_and_empty():
    h = torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(2, 3, 8) - 20.0
    for n in (1, 3, 8):                                       # short ... full length
        m = torch.zeros(2, 8, dtype=torch.bool)
        m[:, :n] = True
        out = masked_mean_max(h, m)
        torch.testing.assert_close(out[:, :3], h[:, :, :n].mean(dim=2))
        torch.testing.assert_close(out[:, 3:], h[:, :, :n].amax(dim=2))
    empty = masked_mean_max(h, torch.zeros(2, 8, dtype=torch.bool))
    assert torch.isfinite(empty).all() and (empty == 0).all()


def test_padding_values_cannot_change_output():
    torch.manual_seed(0)
    model = MaskedCNN1D(4).eval()
    x = torch.randn(3, 4, 40)
    m = torch.zeros(3, 40, dtype=torch.bool)
    m[0, :5], m[1, :40], m[2, :17] = True, True, True
    x_clean = x * m.unsqueeze(1)
    x_garbage = x_clean + (~m).unsqueeze(1) * torch.randn(3, 4, 40) * 1e3
    with torch.no_grad():
        torch.testing.assert_close(model(x_clean, m), model(x_garbage, m))
        torch.testing.assert_close(model(x, m), model(x_clean, m))


# ============================================================== inputs and normalisation
def test_sequence_inputs_transform_and_zero_padding():
    d = synth()
    x, m = sequence_inputs(d)
    assert x.shape == (len(m), 4, L) and x.dtype == np.float32
    i = int(np.flatnonzero(m.sum(1) > 3)[0])
    s = d["sequence_X"][i]
    np.testing.assert_allclose(x[i, 0, :3], np.log1p(s[:3, 0] * 1000.0), rtol=1e-6)
    np.testing.assert_allclose(x[i, 1, :3], s[:3, 1] / 1514.0, rtol=1e-6)
    np.testing.assert_array_equal(x[i, 2, :3], s[:3, 2])
    np.testing.assert_array_equal(x[:, 3, :], m.astype("f4"))
    assert not x.transpose(0, 2, 1)[~m].any()


def test_no_metadata_enters_model_input():
    d = synth()
    base, _ = sequence_inputs(d)
    only_seq, _ = sequence_inputs({"sequence_X": d["sequence_X"], "sequence_mask": d["sequence_mask"]})
    scrambled = dict(d)
    rng = np.random.default_rng(9)
    for k in ("device", "capture_id", "anchor_ts", "position", "device_mac", "scenario", "split", "kind"):
        scrambled[k] = rng.permutation(d[k])
    np.testing.assert_array_equal(base, only_seq)
    np.testing.assert_array_equal(base, sequence_inputs(scrambled)[0])


def test_normalisation_fitted_on_training_rows_only():
    d = synth()
    x, m = sequence_inputs(d)
    tr = (d["split"] == "train") & d["mac_verified"]
    stats = fit_norm(x, m, tr)
    x2 = x.copy()
    x2[~tr] = x2[~tr] * 7.0 + 3.0                              # perturb every non-training row
    assert fit_norm(x2, m, tr) == stats
    x3 = x.copy()
    x3[tr] = x3[tr] * 2.0
    assert fit_norm(x3, m, tr) != stats
    real = x[tr][:, 0, :][m[tr]]                               # padding excluded from statistics
    assert stats.mean[0] == pytest.approx(float(real.mean()))
    xn = apply_norm(x, m, stats)
    assert not xn.transpose(0, 2, 1)[~m].any()                 # padding stays zero
    np.testing.assert_array_equal(xn[:, 2:, :], x[:, 2:, :])   # direction and mask untouched
    with pytest.raises(ValueError):
        fit_norm(x, m, np.zeros(len(m), bool))


def test_balanced_weights_match_sklearn_rule():
    y = np.array([0, 0, 0, 1])
    np.testing.assert_allclose(balanced_class_weights(y, 2), [4 / 6, 2.0])
    with pytest.raises(ValueError):
        balanced_class_weights(np.array([0, 0]), 2)


# ============================================================== protocol rows
@pytest.mark.parametrize("mode", ["within_session", "remote_holdout"])
@pytest.mark.parametrize("kind", ["event", "background"])
def test_class_order_and_rows_match_rf(mode, kind):
    d = synth()
    pr = protocol_rows(d, mode, kind, True, CFG["modes"]["remote_holdout"]["holdout_validation"])
    rf = select_rows(d, mode, kind, True)
    assert pr["labels"] == rf["labels"] == sorted(pr["labels"])
    if mode == "within_session":
        for part in ("train", "val", "test"):
            np.testing.assert_array_equal(pr["masks"][part], rf["masks"][part])
    else:
        np.testing.assert_array_equal(pr["masks"]["train_all"], rf["masks"]["train"])
        np.testing.assert_array_equal(pr["masks"]["test"], rf["masks"]["test"])
    assert encode_labels(np.array(pr["labels"]), pr["labels"]).tolist() == list(range(len(pr["labels"])))


@pytest.mark.parametrize("mode", ["within_session", "remote_holdout"])
def test_empty_windows_excluded(mode):
    d = synth()
    pr = protocol_rows(d, mode, "background", True)
    lengths = d["sequence_mask"].sum(1)
    for rows in pr["masks"].values():
        assert (lengths[rows] > 0).all()
    assert sum(sum(v.values()) for v in pr["excluded_empty"].values()) > 0
    assert not any(d["mac_verified"][rows].tolist().count(False) for rows in pr["masks"].values())


def test_local_validation_split_deterministic_disjoint_local_only():
    d = synth()
    pr = protocol_rows(d, "remote_holdout", "event", True)
    local = pr["masks"]["train_all"]
    a = local_validation_split(d, local, (0.6, 0.2, 0.2), 1)
    b = local_validation_split(d, local, (0.6, 0.2, 0.2), 1)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    tr, va = a
    assert tr.any() and va.any() and not (tr & va).any()
    assert not ((tr | va) & ~local).any()
    assert set(d["scenario"][tr | va]) == {"local-phone"}
    for cid in np.unique(d["capture_id"][tr]):                # validation is later in time
        c = d["capture_id"] == cid
        if (c & va).any():
            assert d["position"][c & tr].max() < d["position"][c & va].min()
    np.testing.assert_array_equal(pr["masks"]["select_train"], tr)
    np.testing.assert_array_equal(pr["masks"]["select_val"], va)


# ============================================================== remote test isolation
def test_remote_test_rows_used_once_and_only_for_final_evaluation(monkeypatch):
    d = synth()
    test_rows = protocol_rows(d, "remote_holdout", "event", True)["masks"]["test"]
    norm_calls, tensor_calls, eval_calls = [], [], []
    real_fit, real_tensors = rc.fit_norm, rc._tensors

    def spy_fit(x, m, rows):
        norm_calls.append(np.asarray(rows).copy())
        return real_fit(x, m, rows)

    def spy_tensors(xn, mask, rows, y_all=None):
        tensor_calls.append(np.asarray(rows).copy())
        return real_tensors(xn, mask, rows, y_all)

    def spy_eval(y_true, y_pred, labels):
        eval_calls.append(len(y_true))
        return rc.classification_metrics(y_true, y_pred, labels)

    monkeypatch.setattr(rc, "fit_norm", spy_fit)
    monkeypatch.setattr(rc, "_tensors", spy_tensors)
    cfg = copy.deepcopy(CFG)
    cfg["training"]["max_epochs"] = 4
    _, rec = rc.run_protocol(d, "remote_holdout", "event", 1, cfg, evaluate=spy_eval)
    assert norm_calls and not any((r & test_rows).any() for r in norm_calls)
    touching = [r for r in tensor_calls if (r & test_rows).any()]
    assert len(touching) == 1 and np.array_equal(touching[0], test_rows)
    assert eval_calls.count(int(test_rows.sum())) == 1 and len(eval_calls) == 2
    assert set(rec["split"]["test"]["scenarios"]) == {"remote-phone"}
    assert set(rec["split"]["train"]["scenarios"]) == {"local-phone"}
    assert rec["training"]["final_stage"]["epochs_run"] == rec["training"]["selected_epochs"]


# ============================================================== determinism and end-to-end
def _state(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


def test_same_seed_is_deterministic():
    d = synth()
    cfg = copy.deepcopy(CFG)
    cfg["training"]["max_epochs"] = 5
    m1, r1 = rc.run_protocol(d, "within_session", "event", 7, cfg)
    m2, r2 = rc.run_protocol(d, "within_session", "event", 7, cfg)
    s1, s2 = _state(m1), _state(m2)
    assert all(torch.equal(s1[k], s2[k]) for k in s1)
    assert r1["metrics"] == r2["metrics"] and r1["training"] == r2["training"]


def test_end_to_end_synthetic_training_both_modes():
    d = synth()
    _, ws = rc.run_protocol(d, "within_session", "event", 1, CFG)
    assert ws["metrics"]["test"]["accuracy"] >= 0.9            # sizes separate classes clearly
    assert 1 <= ws["training"]["best_epoch"] <= ws["training"]["epochs_run"] <= CFG["training"]["max_epochs"]
    assert set(ws["metrics"]) == {"val", "test"} and ws["labels"] == ["dev-a", "dev-b", "dev-c"]
    _, rh = rc.run_protocol(d, "remote_holdout", "event", 1, CFG)
    assert set(rh["metrics"]) == {"select_val", "test"} and rh["labels"] == ["dev-a", "dev-b"]
    assert rh["dropped_classes"]["train_only"] == ["dev-c"]
    assert rh["training"]["selected_epochs"] >= 1


def test_summarise_mean_and_sample_std():
    recs = [{"metrics": {"test": {"accuracy": a, "macro_f1": a, "weighted_f1": a, "n": 10}}}
            for a in (0.8, 0.9, 1.0)]
    s = rc.summarise(recs)["test"]
    assert s["accuracy"]["mean"] == pytest.approx(0.9) and s["accuracy"]["std"] == pytest.approx(0.1)
    assert s["n"] == 10


# ============================================================== CLI (temporary directories only)
def _write_synthetic_processed(tmp_path):
    d = synth()
    p = tmp_path / "processed"
    p.mkdir()
    np.savez(p / "windows.npz", **d)
    (p / "manifest.json").write_text(json.dumps({"created_utc": "synthetic", "config": {
        "windows": {"pre_event_s": 1.0, "post_event_s": 30.0}, "features": {"sequence_length": L},
        "split": {"strategy": "synthetic"}}}))
    return p


def _cli_cfg(tmp_path, processed):
    cfg = copy.deepcopy(CFG)
    cfg["training"]["max_epochs"] = 3
    cfg["data"]["window_kinds"] = ["event"]
    for m in cfg["modes"].values():
        m["processed_dir"] = str(processed)
    cfg["output"] = {"results_root": str(tmp_path / "results"), "checkpoints_root": str(tmp_path / "ckpt")}
    path = tmp_path / "cnn.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_cli_writes_outputs_and_refuses_overwrite(tmp_path):
    cfg_path = _cli_cfg(tmp_path, _write_synthetic_processed(tmp_path))
    assert rc.main(["--config", str(cfg_path), "--mode", "within_session", "--run-id", "t1"]) == 0
    res = tmp_path / "results" / "t1"
    assert sorted(p.name for p in res.iterdir()) == [
        "within_session__event__seed1.json", "within_session__event__seed2.json",
        "within_session__summary.json"]
    rec = json.loads((res / "within_session__event__seed1.json").read_text())
    assert rec["environment"]["deterministic_algorithms"] is True and rec["seed"] == 1
    assert rec["n_parameters"] == n_parameters(build_model(3, CFG["model"]))
    summary = json.loads((res / "within_session__summary.json").read_text())
    assert len(summary["kinds"]["event"]["test"]["accuracy"]["per_seed"]) == 2
    before = {p: p.read_bytes() for p in res.iterdir()}
    with pytest.raises(FileExistsError):
        rc.main(["--config", str(cfg_path), "--mode", "within_session", "--run-id", "t1"])
    assert before == {p: p.read_bytes() for p in res.iterdir()}
