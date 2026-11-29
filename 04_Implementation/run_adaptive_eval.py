"""Milestone 4: ADAPTIVE attacker evaluation over multiple transformation seeds (D34-D40).

    .venv/Scripts/python.exe 04_Implementation/run_adaptive_eval.py --run-id <id> \
        --selection 05_Experiments/results/adaptive_obfuscation/<sel_id>/selection.json
    # options: --modes within_session  --conditions original dummy_medium  --resume

For each mode, condition and transformation seed (Designs T and M, adaptive_eval.yaml):
1. transform every role (train / val / test) with its own random stream and re-cut windows;
2. train adaptive RF and CNN on transformed training rows (fixed hyperparameters, original
   protocol; normalisation on transformed training rows; validation = early stopping / epoch
   selection only) and evaluate once on the transformed test rows;
3. evaluate the FROZEN Milestone 2 attackers on the same transformed test rows;
4. record window-level (test and training rows) and trace-level overhead and timings.

The identity condition must reproduce every Milestone 2 RF / CNN test metric exactly (abort
otherwise). The activity-aware conditions are built only from a frozen selection file written by
run_activity_selection.py (validation data only); its SHA-256 is recorded. Each cell is one JSON
file; existing files are never overwritten (``--resume`` skips them).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from evaluation.adaptive import (adaptive_cnn, adaptive_rf, array_digest,  # noqa: E402
                                 check_identity_roles, protocol_parts, transform_roles)
from evaluation.frozen_attackers import load_cnn, load_rf  # noqa: E402
from evaluation.metrics import classification_metrics  # noqa: E402
from obfuscation.dummy import fit_size_distribution  # noqa: E402
from obfuscation.transform import Condition  # noqa: E402
from run_obfuscation_eval import _SUM_KEYS, load_mode, training_rows, window_overhead  # noqa: E402
from traffic.preprocessing import _git_state, sha256_file  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LABEL_ADAPTIVE = ("ADAPTIVE ATTACKER EVALUATION (RF/CNN retrained on obfuscated training traffic); "
                  "accuracy / macro-F1 measure fingerprinting performance, not a formal privacy guarantee")
LABEL_FROZEN = "NON-ADAPTIVE ATTACKER EVALUATION (frozen Milestone 2 models)"


# ------------------------------------------------------------------------------- setup
def load_setup(cfg: dict) -> dict:
    base = yaml.safe_load((REPO / cfg["base_conditions"]).read_text(encoding="utf-8"))
    cnn_cfg = yaml.safe_load((REPO / cfg["cnn_config"]).read_text(encoding="utf-8"))
    rf_cfg = yaml.safe_load((REPO / cfg["rf_config"]).read_text(encoding="utf-8"))
    return {"base_conditions": base["conditions"], "simulator": base["simulator"],
            "cnn": cnn_cfg, "rf": rf_cfg, "hv": cnn_cfg["modes"]["remote_holdout"]["holdout_validation"]}


def activity_conditions(cfg: dict, selection: dict | None) -> dict:
    """dummy_activity / combined_activity from the frozen selection (absent if none qualified)."""
    if not selection or selection.get("selected") is None:
        return {}
    sel = {k: selection["selected"][k] for k in ("lambda_max", "lambda_min", "window_s", "k_packets")}
    return {"dummy_activity": {"dummy_activity": sel},
            "combined_activity": {**cfg["activity"]["combined_with"], "dummy_activity": sel}}


def prepare_mode(cfg: dict, setup: dict, mode: str) -> dict:
    pdir = REPO / cfg["modes"][mode]["processed_dir"]
    data, manifest, traces, spans = load_mode(pdir)
    kinds, ex = cfg["window_kinds"], bool(cfg["exclude_empty_windows"])
    infos = {k: protocol_parts(data, mode, k, ex, setup["hv"]) for k in kinds}
    role_rows = {r: np.logical_or.reduce([infos[k]["roles"][r] for k in kinds]) for r in ("train", "val", "test")}
    w = manifest["config"]["windows"]
    return {"data": data, "traces": traces, "spans": spans, "infos": infos, "role_rows": role_rows,
            "pre": float(w["pre_event_s"]), "post": float(w["post_event_s"]),
            "seq_len": int(manifest["config"]["features"]["sequence_length"]),
            "windows_sha256": sha256_file(pdir / "windows.npz"),
            "size_dist": fit_size_distribution(data, training_rows(data, mode, kinds, ex),
                                               f"{mode}: outbound sizes of training rows (D30)")}


def trace_totals(per_cap: dict) -> dict:
    tot = {k: int(sum(o[k] for o in per_cap.values())) for k in _SUM_KEYS}
    span = float(sum(o["span_s"] for o in per_cap.values()))
    tot.update({"span_s": span, "captures": len(per_cap),
                "byte_overhead_ratio": tot["added_bytes"] / tot["original_bytes"] if tot["original_bytes"] else None,
                "added_bytes_per_s": tot["added_bytes"] / span if span > 0 else None,
                "added_latency_mean_s": (float(sum(o["added_latency_total_s"] for o in per_cap.values()))
                                         / tot["real_packets"]) if tot["real_packets"] else 0.0,
                "added_latency_max_s": float(max((o["added_latency_max_s"] for o in per_cap.values()), default=0.0))})
    return tot


# ------------------------------------------------------------------------------- frozen
def load_frozen(cfg: dict, setup: dict, mode: str, kinds) -> dict:
    f = cfg["frozen"]
    out = {}
    for kind in kinds:
        out[kind] = (load_rf(REPO / f["rf_results"], REPO / f["rf_checkpoints"], mode, kind),
                     [load_cnn(REPO / f["cnn_results"], REPO / f["cnn_checkpoints"], mode, kind, s,
                               setup["cnn"]["model"]) for s in f["cnn_seeds"]])
    return out


def frozen_eval(test_windows: dict, rows: np.ndarray, labels: list, rf, cnns) -> dict:
    y = test_windows["device"][rows]
    res = {"rf": classification_metrics(y, rf.predict(test_windows, rows), labels),
           "cnn": {f"seed{m.seed}": classification_metrics(y, m.predict(test_windows, rows), labels) for m in cnns}}
    for met in ("accuracy", "macro_f1"):
        v = np.array([r[met] for r in res["cnn"].values()])
        res.setdefault("cnn_summary", {})[met] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)),
                                                 "per_seed": v.tolist()}
    return res


# ------------------------------------------------------------------------------- cells
def plan_cells(cfg: dict, conditions: list[str]) -> dict[str, list[tuple[int, int]]]:
    """condition -> sorted list of (transform_seed, model_seed)."""
    s = cfg["seeds"]
    t0 = s["transform"][0]
    plan: dict[str, set] = {}
    for c in cfg["designs"]["T"]:
        plan.setdefault(c, set()).update((t, s["model_fixed"]) for t in s["transform"])
    for c in cfg["designs"]["M"]:
        plan.setdefault(c, set()).update((t0, m) for m in s["model"])
    return {c: sorted(plan[c]) for c in conditions if c in plan}


def cell_name(mode: str, cond: str, tseed: int, mseed: int) -> str:
    return f"{mode}__{cond}__t{tseed}__m{mseed}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/adaptive_eval.yaml")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--selection", type=Path, default=None,
                    help="selection.json from run_activity_selection.py (required for activity conditions)")
    ap.add_argument("--modes", nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--resume", action="store_true", help="skip cells whose result file exists")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    setup = load_setup(cfg)
    torch.set_num_threads(int(setup["cnn"]["training"].get("torch_num_threads", 1)))

    selection, sel_sha = None, None
    if args.selection is not None:
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        sel_sha = sha256_file(args.selection)
    conds_def = {**setup["base_conditions"], **activity_conditions(cfg, selection)}
    wanted = args.conditions or list(dict.fromkeys(cfg["designs"]["M"] + cfg["designs"]["T"]))
    missing = [c for c in wanted if c not in conds_def]
    if missing:
        raise ValueError(f"conditions without a definition (activity conditions need --selection "
                         f"with a qualifying candidate): {missing}")
    plan = plan_cells(cfg, wanted)
    modes = args.modes or list(cfg["modes"])
    kinds = cfg["window_kinds"]

    run_dir = REPO / cfg["storage"]["results_root"] / args.run_id
    cells_dir, tr_dir = run_dir / "cells", run_dir / "transforms"
    ck_dir = REPO / cfg["storage"]["checkpoints_root"] / args.run_id
    if run_dir.exists() and any(cells_dir.glob("*.json")) and not args.resume:
        raise FileExistsError(f"{run_dir} has results; use --resume or a new run id")
    for d in (cells_dir, tr_dir, ck_dir):
        d.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    meta_path = run_dir / f"run_meta__{'_'.join(modes)}__{stamp}.json"    # one per invocation
    if not meta_path.exists():
        meta_path.write_text(json.dumps({
            "run_id": args.run_id, "config": cfg, "conditions": {c: conds_def[c] for c in wanted},
            "plan": {c: [list(x) for x in v] for c, v in plan.items()}, "modes": modes,
            "selection_file": str(args.selection.as_posix()) if args.selection else None,
            "selection_sha256": sel_sha, "label": LABEL_ADAPTIVE,
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                            "torch": torch.__version__, "scikit_learn": sklearn.__version__,
                            "platform": platform.platform()},
            "git": _git_state(REPO),
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, indent=1),
            encoding="utf-8")

    for mode in modes:
        M = prepare_mode(cfg, setup, mode)
        frozen = load_frozen(cfg, setup, mode, kinds)
        for kind in kinds:
            if frozen[kind][0].labels != M["infos"][kind]["labels"]:
                raise RuntimeError("frozen model classes differ from the protocol class list")
            for rec in [frozen[kind][0].record] + [m.record for m in frozen[kind][1]]:
                if rec["processed_dataset"]["windows_npz_sha256"] != M["windows_sha256"]:
                    raise RuntimeError("processed windows differ from the baseline training data")
        for cname, cells in plan.items():
            cond = Condition.from_dict(cname, conds_def[cname])
            for tseed in sorted({t for t, _ in cells}):
                todo = [m for t, m in cells if t == tseed
                        and not (cells_dir / f"{cell_name(mode, cname, tseed, m)}.json").exists()]
                if not todo:
                    continue
                t_start = time.perf_counter()
                W, ov, tm = transform_roles(M["data"], M["traces"], M["spans"], cond, setup["simulator"],
                                            tseed, M["size_dist"], M["pre"], M["post"], M["seq_len"],
                                            M["role_rows"])
                if cond.is_identity:
                    check_identity_roles(W, M["role_rows"], M["data"])
                trec = {"mode": mode, "condition": cname, "transform_seed": tseed,
                        "mechanisms": cond.as_dict(), "simulator": setup["simulator"],
                        "transform_time_s": tm, "role_windows_digest": {r: array_digest(w) for r, w in W.items()},
                        "trace_overhead": {r: trace_totals(v) for r, v in ov.items()},
                        "window_overhead": {}, "frozen": {}, "label_frozen": LABEL_FROZEN}
                for kind in kinds:
                    info = M["infos"][kind]
                    trec["window_overhead"][kind] = {
                        "test": window_overhead(W["test"], info["roles"]["test"], M["seq_len"]),
                        "train": window_overhead(W["train"], info["roles"]["train"], M["seq_len"]),
                        "val": window_overhead(W["val"], info["roles"]["val"], M["seq_len"])}
                    t1 = time.perf_counter()
                    trec["frozen"][kind] = frozen_eval(W["test"], info["roles"]["test"], info["labels"], *frozen[kind])
                    trec["frozen"][kind]["time_s"] = time.perf_counter() - t1
                tpath = tr_dir / f"{mode}__{cname}__t{tseed}.json"
                if not tpath.exists():
                    tpath.write_text(json.dumps(trec, indent=1, default=float), encoding="utf-8")
                for mseed in todo:
                    name = cell_name(mode, cname, tseed, mseed)
                    rec = {"run_id": args.run_id, "label": LABEL_ADAPTIVE, "mode": mode, "condition": cname,
                           "transform_seed": tseed, "model_seed": mseed, "mechanisms": cond.as_dict(),
                           "processed_windows_sha256": M["windows_sha256"],
                           "role_windows_digest": trec["role_windows_digest"], "kinds": {}}
                    for kind in kinds:
                        info = M["infos"][kind]
                        rf = adaptive_rf(W, M["data"], mode, info, setup["rf"], mseed)
                        model, cn = adaptive_cnn(W, M["data"], mode, info, setup["cnn"], mseed)
                        ck = None
                        if cfg["storage"]["save_cnn_checkpoints"]:
                            ck = ck_dir / f"{name}__{kind}.pt"
                            torch.save(model.state_dict(), ck)
                        rec["kinds"][kind] = {"labels": info["labels"], "rf": rf, "cnn": cn,
                                              "cnn_checkpoint": ck.relative_to(REPO).as_posix() if ck else None,
                                              "cnn_checkpoint_sha256": sha256_file(ck) if ck else None,
                                              "split_sizes": {p: int(m.sum()) for p, m in info["parts"].items()}}
                        if cond.is_identity:
                            _check_baseline(cfg, mode, kind, mseed, rf, cn)
                        print(f"== {name:58s} {kind:10s} RF={rf['metrics']['test']['accuracy']:.4f} "
                              f"CNN={cn['metrics']['test']['accuracy']:.4f} "
                              f"frozenCNN={trec['frozen'][kind]['cnn_summary']['accuracy']['mean']:.4f}", flush=True)
                    rec["cell_time_s"] = time.perf_counter() - t_start
                    rec["created_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
                    (cells_dir / f"{name}.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
                    t_start = time.perf_counter()
    print(f"results: {run_dir}")
    return 0


def _check_baseline(cfg: dict, mode: str, kind: str, mseed: int, rf: dict, cn: dict) -> None:
    """Identity condition: adaptive pipeline must equal the stored Milestone 2 runs exactly."""
    f = cfg["frozen"]
    b = json.loads((REPO / f["cnn_results"] / f"{mode}__{kind}__seed{mseed}.json").read_text(encoding="utf-8"))
    for met in ("accuracy", "macro_f1"):
        if cn["metrics"]["test"][met] != b["metrics"]["test"][met]:
            raise AssertionError(f"original condition does not reproduce CNN {mode}/{kind}/seed{mseed} {met}")
    if mseed == 42:   # the RF baseline was run with seed 42 only
        r = json.loads((REPO / f["rf_results"] / f"{mode}__{kind}.json").read_text(encoding="utf-8"))
        for met in ("accuracy", "macro_f1"):
            if rf["metrics"]["test"][met] != r["metrics"]["test"][met]:
                raise AssertionError(f"original condition does not reproduce RF {mode}/{kind} {met}")


if __name__ == "__main__":
    raise SystemExit(main())
