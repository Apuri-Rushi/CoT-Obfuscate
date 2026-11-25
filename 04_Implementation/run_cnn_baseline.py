"""Train and evaluate the 1D-CNN device-identification baseline (Milestone 2).

    .venv/Scripts/python.exe 04_Implementation/run_cnn_baseline.py --mode within_session --run-id <id>
    .venv/Scripts/python.exe 04_Implementation/run_cnn_baseline.py --mode remote_holdout --run-id <id>

Per window kind and seed it writes ``<results_root>/<run_id>/<mode>__<kind>__seed<k>.json`` and the
model weights ``<checkpoints_root>/<run_id>/<mode>__<kind>__seed<k>.pt``, plus
``<mode>__summary.json`` (mean and sample standard deviation over seeds). Existing files are never
overwritten.

Protocols (rows identical to the RF baseline, see attackers.sequence_data.protocol_rows):
* within_session — train on the frozen train split, early-stop on val (macro-F1, patience),
  restore the best epoch, evaluate val and test once.
* remote_holdout — stage 1: train on the local-only 'select_train' part, early-stop on the
  local-only 'select_val' part to choose the epoch count; stage 2: re-initialise with the same
  seed, train on all eligible local rows for exactly that many epochs, evaluate the remote test
  rows once. Remote rows are never used for training, validation, normalisation or selection.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import platform
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from attackers.cnn1d import build_model, n_parameters  # noqa: E402
from attackers.sequence_data import (INPUT_CHANNELS, apply_norm, balanced_class_weights,  # noqa: E402
                                     encode_labels, fit_norm, protocol_rows, sequence_inputs)
from evaluation.metrics import classification_metrics  # noqa: E402
from traffic.preprocessing import _git_state, sha256_file  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------- determinism
def set_determinism(seed: int, threads: int = 1, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(threads))
    torch.use_deterministic_algorithms(bool(deterministic))


# ------------------------------------------------------------------------------- training
def predict(model, x: torch.Tensor, m: torch.Tensor, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            out.append(model(x[i:i + batch_size], m[i:i + batch_size]).argmax(dim=1))
    return torch.cat(out).numpy() if out else np.zeros(0, dtype="i8")


def train_model(model, x, m, y, class_weights, tcfg: dict, seed: int, *, n_epochs: int | None = None,
                val: tuple | None = None, n_classes: int | None = None) -> tuple[object, dict]:
    """Train with Adam + weighted cross-entropy. With ``val`` = (x, m, y): early stopping on
    macro-F1 (patience), best state restored. Without ``val``: exactly ``n_epochs`` epochs."""
    if (val is None) == (n_epochs is None):
        raise ValueError("give exactly one of val (early stopping) or n_epochs (fixed)")
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["learning_rate"],
                           weight_decay=tcfg["weight_decay"])
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.as_tensor(class_weights))
    gen = torch.Generator().manual_seed(int(seed))
    bs, max_epochs = int(tcfg["batch_size"]), int(n_epochs or tcfg["max_epochs"])
    hist = {"train_loss": [], "val_macro_f1": []}
    best_f1, best_epoch, best_state, stopped_early = -1.0, 0, None, False
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(x), generator=gen)
        total = 0.0
        for i in range(0, len(x), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(x[idx], m[idx]), y[idx])
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        hist["train_loss"].append(total / len(x))
        if val is not None:
            pred = predict(model, val[0], val[1])
            f1 = float(f1_score(val[2].numpy(), pred, labels=list(range(n_classes)),
                                average="macro", zero_division=0))
            hist["val_macro_f1"].append(f1)
            if f1 > best_f1:
                best_f1, best_epoch, best_state = f1, epoch, copy.deepcopy(model.state_dict())
            elif epoch - best_epoch >= int(tcfg["patience"]):
                stopped_early = True
                break
    if val is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = max_epochs
    return model, {"best_epoch": best_epoch, "epochs_run": len(hist["train_loss"]),
                   "stopped_early": stopped_early,
                   "best_val_macro_f1": best_f1 if val is not None else None, "history": hist}


def _tensors(xn, mask, rows, y_all=None):
    xt = torch.as_tensor(xn[rows])
    mt = torch.as_tensor(mask[rows])
    return (xt, mt) if y_all is None else (xt, mt, torch.as_tensor(y_all[rows]))


def _part_info(data, rows, labels, excluded=None):
    dev = data["device"][rows]
    return {"windows": int(rows.sum()), "per_class": {lab: int((dev == lab).sum()) for lab in labels},
            "excluded_empty_windows": excluded or {},
            "captures": sorted(set(data["capture_id"][rows].tolist())),
            "scenarios": sorted(set(data["scenario"][rows].tolist()))}


def run_protocol(data: dict, mode: str, kind: str, seed: int, cfg: dict,
                 evaluate=classification_metrics) -> tuple[object, dict]:
    """One mode / window kind / seed. Pure function of its inputs (no file I/O)."""
    tcfg = cfg["training"]
    hv = cfg["modes"].get("remote_holdout", {}).get("holdout_validation")
    pr = protocol_rows(data, mode, kind, cfg["data"]["exclude_empty_windows"], hv)
    labels, masks = pr["labels"], pr["masks"]
    k = len(labels)
    x_raw, mask = sequence_inputs(data)
    rows_any = np.zeros(len(mask), dtype=bool)
    for r in masks.values():
        rows_any |= r
    y_all = np.full(len(mask), -1, dtype="i8")
    y_all[rows_any] = encode_labels(data["device"][rows_any], labels)
    th = (tcfg.get("torch_num_threads", 1), tcfg.get("deterministic_algorithms", True))
    rec = {"labels": labels, "dropped_classes": pr["dropped_classes"], "split": {}, "metrics": {},
           "input_channels": list(INPUT_CHANNELS)}
    ex = pr["excluded_empty"]

    if mode == "within_session":
        tr, va, te = masks["train"], masks["val"], masks["test"]
        stats = fit_norm(x_raw, mask, tr)
        xn = apply_norm(x_raw, mask, stats)
        set_determinism(seed, *th)
        model = build_model(k, cfg["model"])
        w = balanced_class_weights(y_all[tr], k)
        model, info = train_model(model, *_tensors(xn, mask, tr, y_all), w, tcfg, seed,
                                  val=_tensors(xn, mask, va, y_all), n_classes=k)
        rec["normalisation"] = stats.as_dict()
        rec["training"] = info
        for part, rows in (("train", tr), ("val", va), ("test", te)):
            rec["split"][part] = _part_info(data, rows, labels, ex.get(part))
        rec["metrics"]["val"] = evaluate(data["device"][va],
                                         np.asarray(labels)[predict(model, *_tensors(xn, mask, va))], labels)
        rec["metrics"]["test"] = evaluate(data["device"][te],                      # evaluated once
                                          np.asarray(labels)[predict(model, *_tensors(xn, mask, te))], labels)
        return model, rec

    if mode != "remote_holdout":
        raise ValueError(f"unknown mode {mode!r}")
    s_tr, s_va, tr_all, te = masks["select_train"], masks["select_val"], masks["train_all"], masks["test"]
    # stage 1 — epoch selection on local-only data
    stats1 = fit_norm(x_raw, mask, s_tr)
    xn1 = apply_norm(x_raw, mask, stats1)
    set_determinism(seed, *th)
    m1 = build_model(k, cfg["model"])
    m1, info1 = train_model(m1, *_tensors(xn1, mask, s_tr, y_all), balanced_class_weights(y_all[s_tr], k),
                            tcfg, seed, val=_tensors(xn1, mask, s_va, y_all), n_classes=k)
    sel_metrics = evaluate(data["device"][s_va],
                           np.asarray(labels)[predict(m1, *_tensors(xn1, mask, s_va))], labels)
    # stage 2 — retrain on all eligible local rows for the selected number of epochs
    stats2 = fit_norm(x_raw, mask, tr_all)
    xn2 = apply_norm(x_raw, mask, stats2)
    set_determinism(seed, *th)
    model = build_model(k, cfg["model"])
    model, info2 = train_model(model, *_tensors(xn2, mask, tr_all, y_all),
                               balanced_class_weights(y_all[tr_all], k), tcfg, seed,
                               n_epochs=info1["best_epoch"])
    rec["normalisation"] = {"selection_stage": stats1.as_dict(), "final_stage": stats2.as_dict()}
    rec["training"] = {"selection_stage": info1, "final_stage": info2,
                       "selected_epochs": info1["best_epoch"]}
    rec["split"] = {"select_train": _part_info(data, s_tr, labels),
                    "select_val": _part_info(data, s_va, labels),
                    "train": _part_info(data, tr_all, labels, ex.get("train")),
                    "test": _part_info(data, te, labels, ex.get("test"))}
    rec["metrics"]["select_val"] = sel_metrics
    rec["metrics"]["test"] = evaluate(data["device"][te],                          # evaluated once
                                      np.asarray(labels)[predict(model, *_tensors(xn2, mask, te))], labels)
    return model, rec


# ------------------------------------------------------------------------------- summary
def summarise(records: list[dict]) -> dict:
    """Mean and sample std (ddof=1) over seeds for every reported part and metric."""
    out = {}
    parts = records[0]["metrics"].keys()
    for part in parts:
        out[part] = {}
        for metric in ("accuracy", "macro_f1", "weighted_f1"):
            vals = np.array([r["metrics"][part][metric] for r in records], dtype="f8")
            out[part][metric] = {"mean": float(vals.mean()),
                                 "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                                 "per_seed": vals.tolist()}
        out[part]["n"] = records[0]["metrics"][part]["n"]
    return out


# ------------------------------------------------------------------------------- CLI
def _display_path(p: Path) -> str:
    """Repository-relative path when inside the repo, absolute otherwise (e.g. test runs)."""
    try:
        return p.resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/cnn_baseline.yaml")
    ap.add_argument("--mode", choices=["within_session", "remote_holdout"], required=True)
    ap.add_argument("--run-id", default=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    mode_cfg = cfg["modes"][args.mode]
    pdir = REPO / mode_cfg["processed_dir"]
    data = dict(np.load(pdir / "windows.npz", allow_pickle=False))
    manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    res_dir = REPO / cfg["output"]["results_root"] / args.run_id
    ck_dir = REPO / cfg["output"]["checkpoints_root"] / args.run_id
    stems = [f"{args.mode}__{k}__seed{s}" for k in cfg["data"]["window_kinds"] for s in cfg["seeds"]]
    planned = [res_dir / f"{s}.json" for s in stems] + [ck_dir / f"{s}.pt" for s in stems] \
        + [res_dir / f"{args.mode}__summary.json"]
    clash = [p for p in planned if p.exists()]
    if clash:
        raise FileExistsError(f"refusing to overwrite {len(clash)} existing output(s), e.g. {clash[0]}")
    res_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    rf_dir = REPO / "05_Experiments/results/rf_baseline/20261118_m1_rf"
    summary = {"run_id": args.run_id, "mode": args.mode, "seeds": cfg["seeds"], "kinds": {}}
    for kind in cfg["data"]["window_kinds"]:
        records = []
        for seed in cfg["seeds"]:
            stem = f"{args.mode}__{kind}__seed{seed}"
            model, out = run_protocol(data, args.mode, kind, seed, cfg)
            ck = ck_dir / f"{stem}.pt"
            torch.save(model.state_dict(), ck)
            rf_file = rf_dir / f"{args.mode}__{kind}.json"
            rf_labels = json.loads(rf_file.read_text(encoding="utf-8"))["labels"] if rf_file.exists() else None
            record = {
                "run_id": args.run_id, "mode": args.mode, "window_kind": kind, "seed": seed,
                "task": "device identification (D11)", "attacker": "1D-CNN (masked)",
                "description": " ".join(mode_cfg["description"].split()),
                "cnn_config": cfg, "n_parameters": n_parameters(model),
                "class_order_matches_rf": (rf_labels == out["labels"]) if rf_labels is not None else None,
                "processed_dataset": {
                    "dir": mode_cfg["processed_dir"], "manifest_created_utc": manifest["created_utc"],
                    "windows_npz_sha256": sha256_file(pdir / "windows.npz"),
                    "windows": manifest["config"]["windows"], "features": manifest["config"]["features"],
                    "split_strategy": manifest["config"]["split"]["strategy"]},
                "model_path": _display_path(ck),
                "model_sha256": sha256_file(ck),
                "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                                "torch": torch.__version__, "scikit_learn": sklearn.__version__,
                                "torch_num_threads": torch.get_num_threads(),
                                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                                "platform": platform.platform()},
                "git": _git_state(REPO),
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                **out,
            }
            (res_dir / f"{stem}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
            records.append(record)
            t = out["metrics"]["test"]
            print(f"== {stem}: test n={t['n']} acc={t['accuracy']:.4f} macroF1={t['macro_f1']:.4f} "
                  f"weightedF1={t['weighted_f1']:.4f}")
        summary["kinds"][kind] = summarise(records)
    (res_dir / f"{args.mode}__summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"results: {res_dir}\nmodels:  {ck_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
