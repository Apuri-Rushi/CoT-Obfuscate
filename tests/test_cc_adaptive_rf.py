"""CC-PPO adaptive-RF evaluation: split guard, guarded rollouts, attacker isolation, metrics, analysis.

Synthetic data except the ``real_data`` tests (skipped when the processed dataset or CC checkpoints are absent).
The real-data rollout tests use 600 s slices of real blocks (no full-block runs, no PPO training).
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "04_Implementation"))

import run_cc_adaptive_rf as ar  # noqa: E402
from rl.actions import ACTIONS  # noqa: E402

CFG = ar.load_cfg()
DATA = REPO / "02_Datasets/processed/pingpong_m1/windows.npz"
CKPT = REPO / CFG["checkpoint_dir"] / "P4_s42.zip"
need_data = pytest.mark.skipif(not (DATA.exists() and CKPT.exists()), reason="processed data / CC checkpoints absent")


# ----------------------------------------------------------------------------------------------- synthetic
def test_instances_pair_replicates_and_cover_the_approved_matrix():
    inst = ar.instances(CFG)
    names = [i["name"] for i in inst]
    assert sorted(n for n in names if n.startswith(("P3", "P4", "P5"))) == sorted(
        f"{p}_s{s}" for p in ("P3", "P4", "P5") for s in (42, 43, 44))
    assert [n for n in names if n.startswith("none")] == ["none_r0"]
    assert sum(n.startswith("heuristic") for n in names) == 3 and sum(n.startswith("uniform") for n in names) == 3
    assert {i["rep"] for i in inst if i["name"].startswith("P4")} == {0, 1, 2}
    assert CFG["profiles"] == ["generous/privacy-first", "tight/privacy-first", "moderate/utility-first"]


def test_session_seed_depends_only_on_replicate_profile_split_block():
    a = ar.session_seed(1, 2, "val", 3, 3701)
    assert a == ar.session_seed(1, 2, "val", 3, 3701)
    assert len({a, ar.session_seed(0, 2, "val", 3, 3701), ar.session_seed(1, 2, "train", 3, 3701),
                ar.session_seed(1, 1, "val", 3, 3701), ar.session_seed(1, 2, "val", 4, 3701)}) == 5


def _cell(rng, n_tr=120, n_va=60, shift=0.0, val_rows_in_train=False):
    labs = np.array(["a", "b", "c"])
    ytr, yva = rng.choice(labs, n_tr), rng.choice(labs, n_va)
    def feats(y):
        return np.stack([np.eye(39)[list(labs).index(v)] * 3 + rng.normal(0, 1, 39) + shift for v in y])
    rows_tr = np.arange(n_tr)
    rows_va = np.arange(1000, 1000 + n_va)
    if val_rows_in_train:
        rows_tr[0] = rows_va[0]
    return {"train_X": feats(ytr), "train_labels": ytr, "train_kinds": np.array(["event"] * n_tr), "train_rows": rows_tr,
            "val_X": feats(yva), "val_labels": yva, "val_kinds": np.array(["event"] * n_va), "val_rows": rows_va}


def test_attackers_are_fitted_on_training_rows_only_and_report_metrics():
    rng = np.random.default_rng(0)
    z = _cell(rng)
    un = {"X": z["train_X"], "labels": z["train_labels"], "kinds": z["train_kinds"], "rows": z["train_rows"] + 5000}
    uni = {"X": z["train_X"][:10], "labels": z["train_labels"][:10], "kinds": z["train_kinds"][:10], "rows": z["train_rows"][:10] + 7000}
    params = {"n_estimators": 20, "class_weight": "balanced"}
    res = ar.attack_cell(z, un, uni, {"event": ["a", "b", "c"]}, params, 42)
    for att in ("unshaped_rf", "adaptive_rf", "mixed_rf"):
        m = res["event"][att]
        assert 0.0 <= m["macro_f1"] <= 1.0 and m["n"] == 60 and set(m["per_class"]) == {"a", "b", "c"}
    assert res["event"]["adaptive_rf"]["accuracy"] > 0.8
    assert res["event"]["mixed_rf"]["n_train"] == 120 + 120 + 10
    again = ar.attack_cell(z, un, uni, {"event": ["a", "b", "c"]}, params, 42)
    assert again["event"]["adaptive_rf"]["macro_f1"] == res["event"]["adaptive_rf"]["macro_f1"]      # deterministic


def test_attacker_refuses_validation_rows_in_training_data():
    rng = np.random.default_rng(1)
    z = _cell(rng, val_rows_in_train=True)
    un = {"X": z["train_X"], "labels": z["train_labels"], "kinds": z["train_kinds"], "rows": z["train_rows"] + 5000}
    with pytest.raises(AssertionError, match="validation window"):
        ar.attack_cell(z, un, un, {"event": ["a", "b", "c"]}, {"n_estimators": 5}, 42)


def test_overhead_aggregation_is_duration_and_byte_weighted():
    ac = {a.name: 0 for a in ACTIONS}
    m1 = dict(split="val", duration_s=100, added_bytes=1000, real_bytes=4000, latency_sum_s=1.0, real_packets=100,
              latency_max_s=0.01, violations=0, steps_over_budget=0, refused_events=1, projected=0, steps=100,
              action_counts=dict(ac, none=50, pad_low=50))
    m2 = dict(m1, duration_s=300, added_bytes=0, real_bytes=6000, latency_sum_s=0.0, real_packets=100, latency_max_s=0.0,
              refused_events=0, action_counts=dict(ac, none=300))
    o = ar.overhead([m1, m2, dict(m1, split="train")])
    assert o["added_bytes_per_s"] == pytest.approx(1000 / 400) and o["byte_overhead_ratio"] == pytest.approx(0.1)
    assert o["latency_mean_ms"] == pytest.approx(5.0) and o["refused_events"] == 1
    assert o["padding_share"] == pytest.approx(50 / 400)


def test_analysis_pairs_replicates_and_applies_the_claim_rule(tmp_path):
    insts = ar.instances(CFG)
    res = {}
    for i in insts:
        for prof in CFG["profiles"]:
            f1 = {"P4": 0.80, "P5": 0.85, "P3": 0.86, "heuristic": 0.84, "uniform": 0.88, "none": 0.90}[i["policy"]]
            f1 += 0.001 * i["rep"]
            att = {k: {a: {"accuracy": f1, "macro_f1": f1} for a in ("unshaped_rf", "adaptive_rf", "mixed_rf")}
                   for k in ("event", "background")}
            ov = {"added_bytes_per_s": 1.0, "byte_overhead_ratio": 0.1, "latency_mean_ms": 1.0, "latency_max_ms": 2.0,
                  "latency_violations": 0, "steps_over_budget": 0, "padding_share": 0.2}
            res[f"{i['name']}__{prof.replace('/', '-')}"] = {"attack": att, "overhead_val": ov, "overhead_train": ov}
    (tmp_path / "attack_results.json").write_text(json.dumps({"results": res}), encoding="utf-8")
    ar.phase_analyse(CFG, tmp_path)
    out = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    assert out["primary"]["n"] == 3 and out["primary"]["mean"] == pytest.approx(0.80 + 0.001 - 0.90)
    assert out["privacy_claim_rule_satisfied"] is True
    assert set(out["secondary"]) == {s["id"] for s in CFG["analysis"]["secondary"]}
    assert all("holm_p" in v for v in out["secondary"].values())


# ----------------------------------------------------------------------------------------------- real data
@pytest.fixture(scope="module")
def setup():
    init = ar.init_args(CFG)
    ar.rce._init(*init)
    return init


def _slice(b, dur=600.0):
    end = b.start + dur
    keep = b.times < end
    w = b.win_end <= end
    return replace(b, end=end, times=b.times[keep], sizes=b.sizes[keep], directions=b.directions[keep],
                   win_start=b.win_start[w], win_end=b.win_end[w], win_kind=b.win_kind[w], win_label=b.win_label[w],
                   win_fold=b.win_fold[w], win_row=b.win_row[w], win_X0=b.win_X0[w])


@need_data
@pytest.mark.real_data
def test_split_guard_passes_on_real_blocks_and_catches_tampering(setup):
    S = ar._W["S"]
    g = ar.split_guard(S, setup[1])
    assert g["train_blocks"] == 14 and g["test_rows_used"] == 0 and g["overlap_train_val_rows"] == 0
    bad = dict(S, train_blocks=[replace(S["train_blocks"][0], win_row=S["val_blocks"][0].win_row)] + S["train_blocks"][1:])
    with pytest.raises(AssertionError):
        ar.split_guard(bad, setup[1])
    bad2 = dict(S, val_blocks=[replace(S["val_blocks"][0], split="train")] + S["val_blocks"][1:])
    with pytest.raises(AssertionError):
        ar.split_guard(bad2, setup[1])


@need_data
@pytest.mark.real_data
@pytest.mark.parametrize("name", ["P4_s42", "P5_s42", "P3_s42", "heuristic_r0", "uniform_r0", "none_r0"])
def test_guarded_rollout_is_safe_deterministic_and_consistent(setup, name):
    S = ar._W["S"]
    saved = (S["train_blocks"], S["val_blocks"])
    S["train_blocks"] = [_slice(saved[0][0])]
    try:
        inst = next(i for i in ar.instances(CFG) if i["name"] == name)
        args = (inst, "generous/privacy-first", "train", 0, CFG["seeds"])
        r1, r2 = ar.rollout(args), ar.rollout(args)
    finally:
        S["train_blocks"], S["val_blocks"] = saved
    assert r1["steps_over_budget"] == 0 and r1["violations"] == 0 and np.isfinite(r1["X"]).all()
    assert np.array_equal(r1["X"], r2["X"]) and r1["action_counts"] == r2["action_counts"]
    assert len(r1["idx"]) > 0 and set(r1["rows"].tolist()) <= set(saved[0][0].win_row.tolist())
    if name == "none_r0":                     # no shaping reproduces the unshaped window features exactly
        assert r1["added_bytes"] == 0 and np.allclose(r1["X"], _slice(saved[0][0]).win_X0[r1["idx"]])
