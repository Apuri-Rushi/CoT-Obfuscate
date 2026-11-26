"""Milestone 4: validation-only selection of the activity-aware dummy scheduler (D37).

    .venv/Scripts/python.exe 04_Implementation/run_activity_selection.py --run-id <id>

Pre-registered rule (approved 2026-11-26):
* candidates: the 8-setting grid in adaptive_eval.yaml (lambda_max x lambda_min x window_s, k fixed);
* reference: constant-rate ``dummy_medium``;
* overhead: pooled validation-window byte overhead = sum over both protocols and both window kinds
  of (padding + dummy bytes) / sum of original real-packet bytes, on the VALIDATION rows
  (within-session ``val``; remote-holdout local ``select_val``);
* eligible: overhead <= budget_fraction x reference overhead (no automatic relaxation);
* selected: the eligible candidate with the lowest mean validation macro-F1 over
  {adaptive RF, adaptive CNN} x {event, background} x {within_session, remote_holdout};
  if none is eligible, ``selected`` is null.

Only train and validation roles are transformed; test rows are never transformed, predicted or
read. Adaptive models are trained exactly as in run_adaptive_eval (within-session: train ->
early stopping on val; remote-holdout: stage 1 only, select_train -> select_val). Transformation
seed T0 and model seed 42. Caveat: within-session CNN early stopping uses the same validation
rows, so CNN validation scores are optimistic for every candidate alike.
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from evaluation.adaptive import adaptive_cnn, adaptive_rf, transform_roles  # noqa: E402
from obfuscation.transform import Condition  # noqa: E402
from run_adaptive_eval import REPO, load_setup, prepare_mode  # noqa: E402
from run_obfuscation_eval import window_overhead  # noqa: E402
from traffic.preprocessing import _git_state  # noqa: E402


def grid(cfg: dict) -> list[dict]:
    g = cfg["activity"]["grid"]
    return [{"lambda_max": float(a), "lambda_min": float(b), "window_s": float(w), "k_packets": int(g["k_packets"])}
            for a, b, w in itertools.product(g["lambda_max"], g["lambda_min"], g["window_s"])]


def candidate_name(c: dict) -> str:
    return f"act_max{c['lambda_max']:g}_min{c['lambda_min']:g}_W{c['window_s']:g}_k{c['k_packets']}"


def select(table: list[dict], reference: str, budget_fraction: float) -> dict:
    """Apply the pre-registered rule to evaluated rows (pure function, unit-tested)."""
    ref = next(r for r in table if r["name"] == reference)
    budget = budget_fraction * ref["val_byte_overhead"]
    cands = [r for r in table if r["name"] != reference]
    for r in cands:
        r["eligible"] = bool(r["val_byte_overhead"] <= budget)
    eligible = [r for r in cands if r["eligible"]]
    best = min(eligible, key=lambda r: (r["mean_val_macro_f1"], r["val_byte_overhead"])) if eligible else None
    return {"reference": reference, "reference_val_byte_overhead": ref["val_byte_overhead"],
            "budget_fraction": budget_fraction, "budget": budget,
            "selected": None if best is None else {**best["config"], "name": best["name"]},
            "n_eligible": len(eligible),
            "note": None if best else "no candidate satisfies the overhead budget; threshold NOT relaxed"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/adaptive_eval.yaml")
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    setup = load_setup(cfg)
    torch.set_num_threads(int(setup["cnn"]["training"].get("torch_num_threads", 1)))
    out_dir = REPO / cfg["storage"]["results_root"] / args.run_id
    if (out_dir / "selection.json").exists():
        raise FileExistsError(f"{out_dir}/selection.json exists")
    out_dir.mkdir(parents=True, exist_ok=True)
    a = cfg["activity"]
    tseed, mseed = int(a["selection_transform_seed"]), int(a["selection_model_seed"])
    cands = {candidate_name(c): {"dummy_activity": c} for c in grid(cfg)}
    conds = {a["reference"]: setup["base_conditions"][a["reference"]], **cands}
    kinds = cfg["window_kinds"]

    rows = {n: {"name": n, "config": (d.get("dummy_activity") or d), "per": {}, "added": 0, "orig": 0,
                "dummy_packets_val_windows": 0, "time_s": 0.0} for n, d in conds.items()}
    for mode in cfg["modes"]:
        M = prepare_mode(cfg, setup, mode)
        role_rows = {"train": M["role_rows"]["train"], "val": M["role_rows"]["val"]}   # NO test role
        for name, d in conds.items():
            t0 = time.perf_counter()
            cond = Condition.from_dict(name, d)
            W, _, _ = transform_roles(M["data"], M["traces"], M["spans"], cond, setup["simulator"], tseed,
                                      M["size_dist"], M["pre"], M["post"], M["seq_len"], role_rows)
            assert "test" not in W
            for kind in kinds:
                info = M["infos"][kind]
                vrows = info["roles"]["val"]
                wo = window_overhead(W["val"], vrows, M["seq_len"])
                rows[name]["added"] += wo["added_bytes"]
                rows[name]["orig"] += int(W["val"]["gt_real_orig_bytes"][vrows].sum())
                rows[name]["dummy_packets_val_windows"] += wo["dummy_packets"]
                rf = adaptive_rf(W, M["data"], mode, info, setup["rf"], mseed, evaluate_test=False)
                _, cn = adaptive_cnn(W, M["data"], mode, info, setup["cnn"], mseed, evaluate_test=False)
                part = "val" if mode == "within_session" else "select_val"
                rows[name]["per"][f"{mode}/{kind}"] = {
                    "rf_val_macro_f1": rf["metrics"][part]["macro_f1"], "rf_val_accuracy": rf["metrics"][part]["accuracy"],
                    "cnn_val_macro_f1": cn["metrics"][part]["macro_f1"], "cnn_val_accuracy": cn["metrics"][part]["accuracy"],
                    "val_window_byte_overhead": wo["byte_overhead_ratio"], "val_windows": wo["windows"]}
            rows[name]["time_s"] += time.perf_counter() - t0
            print(f"== {mode:15s} {name:32s} {rows[name]['per']}", flush=True)
    table = []
    for r in rows.values():
        f1s = [v[k] for v in r["per"].values() for k in ("rf_val_macro_f1", "cnn_val_macro_f1")]
        table.append({"name": r["name"], "config": r["config"], "per": r["per"],
                      "val_byte_overhead": r["added"] / r["orig"], "mean_val_macro_f1": float(np.mean(f1s)),
                      "dummy_packets_val_windows": r["dummy_packets_val_windows"], "time_s": r["time_s"]})
    decision = select(table, a["reference"], float(a["budget_fraction"]))
    result = {"run_id": args.run_id, "rule": __doc__.split("Pre-registered rule")[1].split("Only train")[0].strip(),
              "transform_seed": tseed, "model_seed": mseed, "table": table, **decision,
              "test_data_used": False, "git": _git_state(REPO),
              "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    (out_dir / "selection.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("reference_val_byte_overhead", "budget", "n_eligible", "selected", "note")},
                     indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
