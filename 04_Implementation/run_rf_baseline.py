"""Train and evaluate the Random Forest device-identification baseline.

    .venv/Scripts/python.exe 04_Implementation/run_rf_baseline.py --mode within_session
    .venv/Scripts/python.exe 04_Implementation/run_rf_baseline.py --mode remote_holdout

Writes, per window kind, ``<results_root>/<run_id>/<mode>__<kind>.json`` and the fitted model
``<checkpoints_root>/<run_id>/<mode>__<kind>.joblib``. Refuses to overwrite an existing file.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import sklearn  # noqa: E402
import yaml  # noqa: E402

from attackers.random_forest import build_model, feature_matrix, select_rows  # noqa: E402
from evaluation.metrics import classification_metrics  # noqa: E402
from traffic.feature_extractor import SUMMARY_FEATURE_NAMES  # noqa: E402
from traffic.preprocessing import _git_state, sha256_file  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _counts(y: np.ndarray, labels: list[str]) -> dict:
    return {lab: int((y == lab).sum()) for lab in labels}


def run_protocol(data: dict, mode: str, kind: str, rf_cfg: dict) -> tuple[object, dict]:
    """Fit on the training part and evaluate the other parts. Pure function of its inputs."""
    sel = select_rows(data, mode, kind, rf_cfg["data"]["exclude_empty_windows"])
    X, y = feature_matrix(data), data["device"]
    tr = sel["masks"]["train"]
    model = build_model(rf_cfg["model"], rf_cfg["seed"]).fit(X[tr], y[tr])
    if list(model.classes_) != sel["labels"]:
        raise RuntimeError("model classes differ from the protocol's class list")
    out = {"labels": sel["labels"], "dropped_classes": sel["dropped_classes"],
           "split": {}, "metrics": {}}
    for part, m in sel["masks"].items():
        out["split"][part] = {
            "windows": int(m.sum()),
            "per_class": _counts(y[m], sel["labels"]),
            "excluded_empty_windows": sel["excluded_empty"][part],
            "captures": sorted(set(data["capture_id"][m])),
            "scenarios": sorted(set(data["scenario"][m])),
        }
        if part != "train" and m.any():
            out["metrics"][part] = classification_metrics(y[m], model.predict(X[m]), sel["labels"])
    imp = model.feature_importances_
    out["feature_importance_top10"] = [
        {"feature": SUMMARY_FEATURE_NAMES[i], "importance": float(imp[i])}
        for i in np.argsort(imp)[::-1][:10]]
    return model, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/rf_baseline.yaml")
    ap.add_argument("--mode", choices=["within_session", "remote_holdout"], required=True)
    ap.add_argument("--run-id", default=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = ap.parse_args(argv)
    rf_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    mode_cfg = rf_cfg["modes"][args.mode]
    pdir = REPO / mode_cfg["processed_dir"]
    data = dict(np.load(pdir / "windows.npz", allow_pickle=False))
    manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    res_dir = REPO / rf_cfg["output"]["results_root"] / args.run_id
    ck_dir = REPO / rf_cfg["output"]["checkpoints_root"] / args.run_id
    res_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)

    for kind in rf_cfg["data"]["window_kinds"]:
        stem = f"{args.mode}__{kind}"
        res_path, ck_path = res_dir / f"{stem}.json", ck_dir / f"{stem}.joblib"
        if res_path.exists() or ck_path.exists():
            raise FileExistsError(f"{stem} already exists for run {args.run_id}")
        model, out = run_protocol(data, args.mode, kind, rf_cfg)
        joblib.dump(model, ck_path)
        record = {
            "run_id": args.run_id, "mode": args.mode, "window_kind": kind,
            "description": " ".join(mode_cfg["description"].split()),
            "task": "device identification (D11)",
            "seed": rf_cfg["seed"], "rf_config": rf_cfg,
            "feature_names": list(SUMMARY_FEATURE_NAMES),
            "processed_dataset": {
                "dir": mode_cfg["processed_dir"], "manifest_created_utc": manifest["created_utc"],
                "windows_npz_sha256": sha256_file(pdir / "windows.npz"),
                "windows": manifest["config"]["windows"], "features": manifest["config"]["features"],
                "split_strategy": manifest["config"]["split"]["strategy"]},
            "model_path": str(ck_path.relative_to(REPO)).replace("\\", "/"),
            "model_sha256": sha256_file(ck_path),
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                            "scikit_learn": sklearn.__version__, "platform": platform.platform()},
            "git": _git_state(REPO),
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            **out,
        }
        res_path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        print(f"== {stem}  classes={len(out['labels'])}  train={out['split']['train']['windows']}")
        for part, mt in out["metrics"].items():
            print(f"   {part:5s} n={mt['n']:5d}  acc={mt['accuracy']:.4f}  macroF1={mt['macro_f1']:.4f}"
                  f"  weightedF1={mt['weighted_f1']:.4f}  never_predicted={mt['never_predicted']}")
        if out["dropped_classes"]:
            print(f"   dropped classes: {out['dropped_classes']}")
    print(f"results: {res_dir}\nmodels:  {ck_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
