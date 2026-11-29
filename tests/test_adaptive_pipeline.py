"""Adaptive attacker pipeline (D34), multi-seed plan (D35), selection rule (D37), statistics.
Synthetic traces/windows except the ``real_data`` test (skipped when the frozen data is absent)."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from attackers.random_forest import METADATA_KEYS
from attackers.sequence_data import fit_norm, sequence_inputs
from evaluation.adaptive import (adaptive_cnn, adaptive_rf, check_identity_roles, protocol_parts,
                                 transform_roles)
from evaluation.stats import summarise
from obfuscation.dummy import fit_size_distribution
from obfuscation.transform import Condition
from run_activity_selection import candidate_name, grid, select
from run_adaptive_eval import activity_conditions, plan_cells
from traffic.feature_extractor import sequence_features, summary_features
from traffic.preprocessing import DeviceTrace, cut_window, temporal_split
from traffic.rewindow import GROUND_TRUTH_KEYS

REPO = Path(__file__).resolve().parents[1]
PRE, POST, L, N_EV, GAP = 1.0, 10.0, 48, 20, 40.0
SIM = {"max_packet_size": 1514, "link_rate_bps": 10_000_000, "max_added_latency_s": 0.05}
HV = {"fractions": [0.6, 0.2, 0.2], "guard_events": 1}
CNN = {"model": {"in_channels": 4, "channels": [8, 8, 8], "kernels": [5, 5, 3], "hidden": 8, "dropout": 0.3},
       "training": {"learning_rate": 0.003, "weight_decay": 0.0001, "batch_size": 16, "max_epochs": 6,
                    "patience": 3, "torch_num_threads": 1, "deterministic_algorithms": True}}
RF = {"model": {"n_estimators": 20, "max_features": "sqrt", "class_weight": "balanced", "n_jobs": 1}}
DEVS = {"dev-a": 120, "dev-b": 700, "dev-c": 1300}


def _build(seed=0):
    rng = np.random.default_rng(seed)
    traces, spans, rows = {}, {}, []
    for dev, base in DEVS.items():
        for scen in ("local-phone", "remote-phone"):
            cid = f"{scen}/standalone/{dev}/{dev}.cap"
            t0 = 1e6 + 1e4 * len(traces)
            ev = t0 + 20 + GAP * np.arange(N_EV)
            pk = [np.sort(e + rng.uniform(0, 8, int(rng.integers(5, 20)))) for e in ev]
            t = np.concatenate(pk + [np.sort(rng.uniform(t0, ev[-1] + 30, 40))])
            t.sort()
            s = np.clip(rng.normal(base, 30, len(t)), 60, 1514).astype("i8")
            d = rng.choice(np.array([1, -1], dtype="i1"), len(t))
            traces[cid], spans[cid] = (t, s, d), (t0, ev[-1] + 60)
            tr = DeviceTrace(t, s, d, {})
            pos = [float(i) for i in range(N_EV)] + [i + 0.5 for i in range(N_EV - 1)]
            anchors = list(ev) + list((ev[:-1] + ev[1:]) / 2)
            split = temporal_split(np.array(pos), N_EV, (0.6, 0.2, 0.2), 1) if scen == "local-phone" \
                else np.array(["test"] * len(pos))
            for p, a, sp in zip(pos, anchors, split):
                w = cut_window(tr, a - PRE, a + POST)
                seq, m, tc = sequence_features(w, L)
                rows.append(dict(summary_X=summary_features(w), sequence_X=seq, sequence_mask=m,
                                 sequence_truncated=tc, device=dev, scenario=scen,
                                 kind="event" if p == int(p) else "background", split=sp,
                                 mac_verified=True, capture_id=cid, position=p, anchor_ts=a,
                                 device_mac="02:00:00:00:00:01"))
    data = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return data, traces, spans


DATA, TRACES, SPANS = _build()
DIST = fit_size_distribution(DATA, DATA["split"] == "train", "synthetic")
COMB = Condition.from_dict("c", {"padding": {"policy": "uniform", "max_bytes": 128},
                                 "jitter": {"max_delay_s": 0.01}, "dummy": {"rate_hz": 1.0}})


def _roles(mode):
    infos = {k: protocol_parts(DATA, mode, k, True, HV) for k in ("event", "background")}
    rr = {r: infos["event"]["roles"][r] | infos["background"]["roles"][r] for r in ("train", "val", "test")}
    return infos, rr


def _transform(cond, mode="within_session", seed=5):
    infos, rr = _roles(mode)
    W, ov, tm = transform_roles(DATA, TRACES, SPANS, cond, SIM, seed, DIST, PRE, POST, L, rr)
    return infos, rr, W


@pytest.mark.parametrize("mode", ["within_session", "remote_holdout"])
def test_roles_are_disjoint_from_test_and_match_protocol(mode):
    infos, rr = _roles(mode)
    for info in infos.values():
        r, p = info["roles"], info["parts"]
        assert not (r["test"] & (r["train"] | r["val"])).any()
        if mode == "remote_holdout":
            assert np.all(DATA["scenario"][r["test"]] == "remote-phone")
            assert np.all(DATA["scenario"][r["train"] | r["val"]] == "local-phone")
            assert not (p["select_train"] & ~r["train"]).any()           # select_train within train role
            assert np.array_equal(r["val"], p["select_val"])
        else:
            assert np.all(DATA["split"][r["train"]] == "train") and np.all(DATA["split"][r["test"]] == "test")


def test_identity_reproduces_and_unused_rows_are_nan():
    infos, rr, W = _transform(Condition("original"))
    check_identity_roles(W, rr, DATA)
    for role, w in W.items():
        assert np.all(np.isnan(w["summary_X"][~rr[role]]))
        assert not w["sequence_mask"][~rr[role]].any()
        assert "device_mac" not in w
        assert np.array_equal(w["device"], DATA["device"]) and np.array_equal(w["anchor_ts"], DATA["anchor_ts"])


def test_role_streams_are_independent_and_deterministic():
    _, rr, W = _transform(COMB, seed=5)
    _, _, W2 = _transform(COMB, seed=5)
    _, _, W3 = _transform(COMB, seed=6)
    for r in W:
        assert np.array_equal(W[r]["sequence_X"], W2[r]["sequence_X"], equal_nan=True)
        assert not np.array_equal(W[r]["sequence_X"], W3[r]["sequence_X"], equal_nan=True)
    # within-session: every role transforms the whole trace with its own stream, so the same
    # rows differ between the train-stream and test-stream transformations
    rows = rr["test"]
    infos, _ = _roles("within_session")
    Wb, _, _ = transform_roles(DATA, TRACES, SPANS, COMB, SIM, 5, DIST, PRE, POST, L,
                               {"train": rows, "test": rows})
    assert not np.array_equal(Wb["train"]["sequence_X"][rows], Wb["test"]["sequence_X"][rows])
    assert W["test"]["gt_n_dummy"][rows].sum() > 0


@pytest.mark.parametrize("mode", ["within_session", "remote_holdout"])
def test_adaptive_training_never_reads_test_rows(mode):
    infos, rr, W = _transform(COMB, mode)
    info = infos["event"]
    m1, c1 = adaptive_cnn(W, DATA, mode, info, CNN, 1)
    r1 = adaptive_rf(W, DATA, mode, info, RF, 1)
    W2 = copy.deepcopy(W)
    W2["test"]["sequence_X"][rr["test"]] *= 3.0                # tamper test-role features
    W2["test"]["summary_X"][rr["test"]] += 1000.0
    m2, c2 = adaptive_cnn(W2, DATA, mode, info, CNN, 1)
    r2 = adaptive_rf(W2, DATA, mode, info, RF, 1)
    assert c1["normalisation"] == c2["normalisation"] and c1["training"]["history"if mode == "within_session" else "selection_stage"] == \
        c2["training"]["history" if mode == "within_session" else "selection_stage"]
    for a, b in zip(m1.state_dict().values(), m2.state_dict().values()):
        assert np.array_equal(a.numpy(), b.numpy())              # identical trained model
    vpart = "val" if mode == "within_session" else "select_val"
    assert c1["metrics"][vpart] == c2["metrics"][vpart] and r1["metrics"][vpart] == r2["metrics"][vpart]
    assert c1["metrics"]["train"] == c2["metrics"]["train"]


def test_normalisation_fitted_on_transformed_training_rows_only():
    infos, rr, W = _transform(COMB)
    info = infos["background"]
    _, c = adaptive_cnn(W, DATA, "within_session", info, CNN, 2)
    want = fit_norm(*sequence_inputs(W["train"]), info["parts"]["train"])
    assert c["normalisation"] == want.as_dict()
    orig = fit_norm(*sequence_inputs(DATA), info["parts"]["train"])
    assert c["normalisation"]["mean"] != orig.as_dict()["mean"]     # transformed, not original data


def test_ground_truth_and_dummy_flags_never_used():
    assert GROUND_TRUTH_KEYS <= METADATA_KEYS
    infos, rr, W = _transform(COMB)
    info = infos["event"]
    m1, c1 = adaptive_cnn(W, DATA, "within_session", info, CNN, 3)
    r1 = adaptive_rf(W, DATA, "within_session", info, RF, 3)
    W2 = copy.deepcopy(W)
    for w in W2.values():
        for k in GROUND_TRUTH_KEYS:
            w[k] = np.zeros_like(w[k])
        w["gt_seq_is_dummy"] = ~w["gt_seq_is_dummy"]
    m2, c2 = adaptive_cnn(W2, DATA, "within_session", info, CNN, 3)
    r2 = adaptive_rf(W2, DATA, "within_session", info, RF, 3)
    assert c1["metrics"] == c2["metrics"] and r1["metrics"] == r2["metrics"]
    # dummies are observed traffic: mask = 1 at dummy positions of the training windows
    tr = W["train"]
    assert tr["gt_n_dummy"][rr["train"]].sum() > 0
    assert np.all(tr["sequence_mask"][tr["gt_seq_is_dummy"]])


def test_adaptive_models_deterministic_and_seed_sensitive():
    infos, _, W = _transform(COMB, "remote_holdout")
    info = infos["event"]
    a = adaptive_cnn(W, DATA, "remote_holdout", info, CNN, 7)[1]
    b = adaptive_cnn(W, DATA, "remote_holdout", info, CNN, 7)[1]
    assert a["metrics"] == b["metrics"] and a["training"] == b["training"]
    assert adaptive_rf(W, DATA, "remote_holdout", info, RF, 7)["metrics"] == \
        adaptive_rf(W, DATA, "remote_holdout", info, RF, 7)["metrics"]
    assert set(a["metrics"]) == {"select_val", "train", "test"}
    assert a["training"]["final_stage"]["epochs_run"] == a["training"]["selected_epochs"]


def test_selection_mode_skips_test():
    infos, rr = _roles("within_session")
    W, _, _ = transform_roles(DATA, TRACES, SPANS, COMB, SIM, 1, DIST, PRE, POST, L,
                              {"train": rr["train"], "val": rr["val"]})
    assert "test" not in W
    info = infos["event"]
    assert "test" not in adaptive_cnn(W, DATA, "within_session", info, CNN, 1, evaluate_test=False)[1]["metrics"]
    assert "test" not in adaptive_rf(W, DATA, "within_session", info, RF, 1, evaluate_test=False)["metrics"]
    Wr, _, _ = transform_roles(DATA, TRACES, SPANS, COMB, SIM, 1, DIST, PRE, POST, L,
                               {"train": _roles("remote_holdout")[1]["train"], "val": _roles("remote_holdout")[1]["val"]})
    out = adaptive_cnn(Wr, DATA, "remote_holdout", _roles("remote_holdout")[0]["event"], CNN, 1, evaluate_test=False)[1]
    assert set(out["metrics"]) == {"select_val"} and "final_stage" not in out["training"]


# ------------------------------------------------------------------------------- selection rule
def _row(name, ovh, f1, cfg=None):
    return {"name": name, "val_byte_overhead": ovh, "mean_val_macro_f1": f1, "config": cfg or {"lambda_max": 1}}


def test_selection_rule_budget_and_tie_breaking():
    table = [_row("dummy_medium", 1.0, 0.5), _row("a", 0.6, 0.1), _row("b", 0.5, 0.4),
             _row("c", 0.2, 0.3), _row("d", 0.2, 0.3)]
    d = select(table, "dummy_medium", 0.5)
    assert d["budget"] == 0.5 and d["n_eligible"] == 3
    assert d["selected"]["name"] == "c"                       # lowest F1 among eligible (a is over budget)
    assert [r["eligible"] for r in table[1:]] == [False, True, True, True]


def test_selection_reports_none_without_relaxing():
    table = [_row("dummy_medium", 1.0, 0.5), _row("a", 0.9, 0.1), _row("b", 0.51, 0.2)]
    d = select(table, "dummy_medium", 0.5)
    assert d["selected"] is None and d["n_eligible"] == 0 and "NOT relaxed" in d["note"]
    assert activity_conditions({"activity": {"combined_with": {}}}, d) == {}


def test_grid_and_activity_conditions():
    cfg = {"activity": {"grid": {"lambda_max": [0.5, 1.0], "lambda_min": [0.0, 0.05], "window_s": [10, 60],
                                 "k_packets": 5},
                        "combined_with": {"padding": {"policy": "uniform", "max_bytes": 128},
                                          "jitter": {"max_delay_s": 0.01}}}}
    g = grid(cfg)
    assert len(g) == 8 and len({candidate_name(c) for c in g}) == 8
    conds = activity_conditions(cfg, {"selected": {**g[3], "name": candidate_name(g[3])}})
    assert Condition.from_dict("x", conds["dummy_activity"]).activity is not None
    c = Condition.from_dict("y", conds["combined_activity"])
    assert c.activity is not None and c.padding is not None and c.jitter is not None and c.dummy is None


def test_plan_cells_separates_designs():
    cfg = {"seeds": {"transform": [1, 2, 3, 4, 5], "model_fixed": 42, "model": [42, 43, 44, 45, 46]},
           "designs": {"T": ["x", "y"], "M": ["original", "x"]}}
    p = plan_cells(cfg, ["original", "x", "y"])
    assert p["original"] == [(1, m) for m in (42, 43, 44, 45, 46)]          # Design M only
    assert p["y"] == [(t, 42) for t in (1, 2, 3, 4, 5)]                      # Design T only
    assert len(p["x"]) == 9 and (1, 42) in p["x"]                            # shared cell counted once


def test_summarise_t_interval():
    s = summarise([0.8, 0.82, 0.79, 0.85, 0.81])
    assert s["n"] == 5 and s["std"] == pytest.approx(np.std([0.8, 0.82, 0.79, 0.85, 0.81], ddof=1))
    assert s["ci_low"] < s["mean"] < s["ci_high"]
    assert s["ci_high"] - s["mean"] == pytest.approx(2.7764451 * s["std"] / np.sqrt(5), rel=1e-6)
    assert summarise([0.5])["std"] is None


# ------------------------------------------------------------------------------- real data
PDIR = REPO / "02_Datasets/processed/pingpong_m1_remote_holdout"


@pytest.mark.real_data
@pytest.mark.skipif(not (PDIR / "windows.npz").exists()
                    or not (REPO / "05_Experiments/results/cnn_baseline/20261119_m2_cnn").exists(),
                    reason="frozen processed dataset or baseline runs absent")
def test_real_original_condition_reproduces_milestone2_exactly():
    import yaml
    from run_adaptive_eval import load_setup, prepare_mode
    cfg = yaml.safe_load((REPO / "05_Experiments/configs/adaptive_eval.yaml").read_text(encoding="utf-8"))
    setup = load_setup(cfg)
    M = prepare_mode(cfg, setup, "remote_holdout")
    W, _, _ = transform_roles(M["data"], M["traces"], M["spans"], Condition("original"), setup["simulator"],
                              1101, M["size_dist"], M["pre"], M["post"], M["seq_len"], M["role_rows"])
    info = M["infos"]["event"]
    rf = adaptive_rf(W, M["data"], "remote_holdout", info, setup["rf"], 42)
    _, cn = adaptive_cnn(W, M["data"], "remote_holdout", info, setup["cnn"], 42)
    b = json.loads((REPO / "05_Experiments/results/cnn_baseline/20261119_m2_cnn/remote_holdout__event__seed42.json")
                   .read_text(encoding="utf-8"))
    r = json.loads((REPO / "05_Experiments/results/rf_baseline/20261118_m1_rf/remote_holdout__event.json")
                   .read_text(encoding="utf-8"))
    assert cn["metrics"]["test"] == b["metrics"]["test"]
    assert cn["training"]["selected_epochs"] == b["training"]["selected_epochs"]
    assert rf["metrics"]["test"] == r["metrics"]["test"]
