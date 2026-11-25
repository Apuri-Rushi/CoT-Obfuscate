"""NON-ADAPTIVE ATTACKER EVALUATION of padding, timing jitter and dummy injection (D26-D33).

    .venv/Scripts/python.exe 04_Implementation/run_obfuscation_eval.py --run-id <id>
    .venv/Scripts/python.exe 04_Implementation/run_obfuscation_eval.py --run-id <id> \
        --modes within_session --conditions original jitter_high

For every protocol mode and condition:
1. transform every capture's whole device trace (obfuscation.transform; seeded per capture);
2. re-cut every window with the ORIGINAL anchors/boundaries (traffic.rewindow);
3. save the transformed windows to ``<transformed_root>/<run_id>/<mode>/<condition>/``;
4. evaluate the FROZEN RF and five-seed CNN on the ORIGINAL test rows (evaluation.frozen_attackers);
5. record window-level (test rows) and whole-trace overhead.

The ``original`` condition (identity transform) must reproduce the processed ``windows.npz``
features exactly and the stored baseline test metrics exactly; the run aborts otherwise.
Nothing is retrained or refitted. Existing outputs are never overwritten. Frozen-model accuracy
drops measure a non-adaptive attacker only and are not evidence of robust privacy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from attackers.random_forest import select_rows  # noqa: E402
from evaluation.frozen_attackers import load_cnn, load_rf, original_test_rows  # noqa: E402
from evaluation.metrics import classification_metrics  # noqa: E402
from obfuscation.dummy import fit_size_distribution  # noqa: E402
from obfuscation.transform import Condition, transform_trace  # noqa: E402
from traffic.preprocessing import _git_state, _safe_name, sha256_file  # noqa: E402
from traffic.rewindow import rewindow  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LABEL = "NON-ADAPTIVE ATTACKER EVALUATION (frozen baseline models; not evidence of robust privacy)"
_SUM_KEYS = ("real_packets", "dummy_packets", "transformed_packets", "original_bytes",
             "padding_bytes", "dummy_bytes", "added_bytes", "transformed_bytes",
             "padding_requested_bytes", "padded_packets", "delayed_packets",
             "clipped_delay_requests", "latency_bound_violations", "lost_real_packets")


# ------------------------------------------------------------------------------- data
def load_mode(pdir: Path) -> tuple[dict, dict, dict, dict]:
    """windows, manifest, original traces {cid: (t, s, d)}, capture spans {cid: (start, end)}."""
    data = dict(np.load(pdir / "windows.npz", allow_pickle=False))
    manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    traces, spans = {}, {}
    for c in manifest["captures"]:
        cid = c["capture_id"]
        z = np.load(pdir / "device_traces" / f"{_safe_name(cid)}.npz", allow_pickle=False)
        traces[cid] = (z["times"].astype("f8"), z["sizes"].astype("i8"), z["directions"].astype("i1"))
        spans[cid] = (float(c["capture_start_utc"]), float(c["capture_end_utc"]))
    missing = set(np.unique(data["capture_id"]).tolist()) - set(traces)
    if missing:
        raise FileNotFoundError(f"no device trace for {sorted(missing)}")
    return data, manifest, traces, spans


def training_rows(data: dict, mode: str, kinds, exclude_empty: bool) -> np.ndarray:
    """Union over window kinds of the protocol's training rows (dummy-size source, D30)."""
    rows = np.zeros(len(data["anchor_ts"]), dtype=bool)
    for k in kinds:
        rows |= select_rows(data, mode, k, exclude_empty)["masks"]["train"]
    return rows


# ------------------------------------------------------------------------------- transform
def transform_mode(data, traces, spans, cond: Condition, sim_cfg: dict, seed: int,
                   size_dist, pre: float, post: float, seq_len: int) -> tuple[dict, dict, dict]:
    """Transformed windows, per-capture trace overhead and their total."""
    recs, per_cap = {}, {}
    for cid, (t, s, d) in traces.items():
        recs[cid], per_cap[cid] = transform_trace(t, s, d, cond, sim_cfg, seed=seed, capture_id=cid,
                                                  span=spans[cid], size_dist=size_dist)
    tw = rewindow(data, recs, traces, pre, post, seq_len)
    total = {k: int(sum(o[k] for o in per_cap.values())) for k in _SUM_KEYS}
    span = sum(o["span_s"] for o in per_cap.values())
    total.update({
        "span_s": span,
        "byte_overhead_ratio": total["added_bytes"] / total["original_bytes"],
        "added_bytes_per_s": total["added_bytes"] / span if span > 0 else None,
        "added_latency_total_s": float(sum(o["added_latency_total_s"] for o in per_cap.values())),
        "added_latency_max_s": float(max(o["added_latency_max_s"] for o in per_cap.values())),
    })
    total["added_latency_mean_s"] = total["added_latency_total_s"] / total["real_packets"]
    return tw, per_cap, total


def window_overhead(tw: dict, rows: np.ndarray, seq_len: int) -> dict:
    """Overhead inside the evaluated windows (sums over ``rows``)."""
    r = np.asarray(rows, dtype=bool)
    s = {k: int(tw[k][r].sum()) for k in ("gt_orig_n", "gt_orig_bytes", "gt_n_real", "gt_n_dummy",
                                          "gt_bytes", "gt_real_orig_bytes", "gt_padding_bytes",
                                          "gt_dummy_bytes", "gt_real_left", "gt_real_entered",
                                          "gt_n_delayed")}
    n_win = int(r.sum())
    added = s["gt_padding_bytes"] + s["gt_dummy_bytes"]
    n_tr = s["gt_n_real"] + s["gt_n_dummy"]
    return {
        "windows": n_win,
        "original_packets": s["gt_orig_n"], "transformed_packets": n_tr,
        "real_packets": s["gt_n_real"], "dummy_packets": s["gt_n_dummy"],
        "original_bytes": s["gt_orig_bytes"], "transformed_bytes": s["gt_bytes"],
        "padding_bytes": s["gt_padding_bytes"], "dummy_bytes": s["gt_dummy_bytes"],
        "added_bytes": added,
        "byte_overhead_ratio": added / s["gt_real_orig_bytes"] if s["gt_real_orig_bytes"] else None,
        "padding_overhead_ratio": (s["gt_padding_bytes"] / s["gt_real_orig_bytes"]
                                   if s["gt_real_orig_bytes"] else None),
        "dummy_byte_overhead_ratio": (s["gt_dummy_bytes"] / s["gt_real_orig_bytes"]
                                      if s["gt_real_orig_bytes"] else None),
        "dummy_packets_per_window": s["gt_n_dummy"] / n_win if n_win else None,
        "real_packets_left_window": s["gt_real_left"],
        "real_packets_entered_window": s["gt_real_entered"],
        "windows_with_boundary_crossing": int(((tw["gt_real_left"] > 0) | (tw["gt_real_entered"] > 0))[r].sum()),
        "real_orig_bytes_net_shift": s["gt_real_orig_bytes"] - s["gt_orig_bytes"],
        "windows_exceeding_seq_len": int((tw["sequence_truncated"][r] > 0).sum()),
        "packets_beyond_seq_len": int(tw["sequence_truncated"][r].sum()),
        "seq_len": int(seq_len),
        "windows_empty_after_transform": int((tw["summary_X"][r, 0] == 0).sum()),
        "delayed_real_packets": s["gt_n_delayed"],
        "added_latency_mean_s": (float(tw["gt_added_latency_sum"][r].sum() / s["gt_n_real"])
                                 if s["gt_n_real"] else 0.0),
        "added_latency_max_s": float(tw["gt_added_latency_max"][r].max()) if n_win else 0.0,
        "lost_real_packets_trace_level": 0,
    }


# ------------------------------------------------------------------------------- evaluation
def evaluate(tw: dict, rows: np.ndarray, labels: list, rf, cnns: list) -> dict:
    y = tw["device"][rows]
    out = {"rf": classification_metrics(y, rf.predict(tw, rows), labels), "cnn": {}}
    for m in cnns:
        out["cnn"][f"seed{m.seed}"] = classification_metrics(y, m.predict(tw, rows), labels)
    accs = np.array([v["accuracy"] for v in out["cnn"].values()])
    f1s = np.array([v["macro_f1"] for v in out["cnn"].values()])
    out["cnn_summary"] = {
        "accuracy": {"mean": float(accs.mean()), "std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
                     "per_seed": accs.tolist()},
        "macro_f1": {"mean": float(f1s.mean()), "std": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
                     "per_seed": f1s.tolist()},
        "n": int(rows.sum())}
    return out


def check_identity(tw: dict, data: dict) -> None:
    for k in ("summary_X", "sequence_X", "sequence_mask", "sequence_truncated"):
        if not np.array_equal(tw[k], data[k]):
            raise AssertionError(f"identity transform does not reproduce {k}")


def check_baseline_reproduced(ev: dict, rf, cnns: list) -> None:
    if abs(ev["rf"]["accuracy"] - rf.record["metrics"]["test"]["accuracy"]) > 1e-12:
        raise AssertionError("original condition does not reproduce the stored RF test accuracy")
    for m in cnns:
        got = ev["cnn"][f"seed{m.seed}"]
        want = m.record["metrics"]["test"]
        if abs(got["accuracy"] - want["accuracy"]) > 1e-12 or abs(got["macro_f1"] - want["macro_f1"]) > 1e-12:
            raise AssertionError(f"original condition does not reproduce CNN seed {m.seed} test metrics")


# ------------------------------------------------------------------------------- report
def _pct(x):
    return "—" if x is None else f"{100 * x:.1f}"


def summary_markdown(summary: dict) -> str:
    lines = [f"# Obfuscation evaluation — run `{summary['run_id']}`", "", f"**{LABEL}**", "",
             "Accuracy / macro-F1 in %. CNN = mean ± sample std over seeds 42–46. Overheads are "
             "for the evaluated test windows of that kind (window level); trace-level overheads are "
             "in the JSON files. Byte overhead = (padding + dummy bytes) / original bytes of the real "
             "packets in the windows.", ""]
    for mode, kinds in summary["modes"].items():
        for kind, conds in kinds.items():
            lines += [f"## {mode} — {kind} windows", "",
                      "| Condition | RF acc | RF mF1 | CNN acc | CNN mF1 | byte ovh % | pad ovh % | dummy/win "
                      "| mean added lat. ms | real pkts left / entered | win >256 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for cname, r in conds.items():
                w = r["window_overhead"]
                c = r["cnn_summary"]
                lines.append(
                    f"| {cname} | {100 * r['rf']['accuracy']:.1f} | {100 * r['rf']['macro_f1']:.1f} | "
                    f"{100 * c['accuracy']['mean']:.1f} ± {100 * c['accuracy']['std']:.1f} | "
                    f"{100 * c['macro_f1']['mean']:.1f} ± {100 * c['macro_f1']['std']:.1f} | "
                    f"{_pct(w['byte_overhead_ratio'])} | {_pct(w['padding_overhead_ratio'])} | "
                    f"{w['dummy_packets_per_window']:.2f} | {1000 * w['added_latency_mean_s']:.2f} | "
                    f"{w['real_packets_left_window']} / {w['real_packets_entered_window']} | "
                    f"{w['windows_exceeding_seq_len']} |")
            lines.append("")
        lines += [f"### {mode} — whole-trace overhead (all captures)", "",
                  "| Condition | real pkts | dummy pkts | orig MB | padding MB | dummy MB | byte ovh % "
                  "| added B/s | mean / max added lat. ms | latency-bound violations |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for cname, t in summary["trace_overhead"][mode].items():
            lines.append(
                f"| {cname} | {t['real_packets']} | {t['dummy_packets']} | {t['original_bytes'] / 1e6:.2f} | "
                f"{t['padding_bytes'] / 1e6:.3f} | {t['dummy_bytes'] / 1e6:.3f} | {_pct(t['byte_overhead_ratio'])} | "
                f"{t['added_bytes_per_s']:.1f} | {1000 * t['added_latency_mean_s']:.3f} / "
                f"{1000 * t['added_latency_max_s']:.1f} | {t['latency_bound_violations']} |")
        lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/obfuscation_eval.yaml")
    ap.add_argument("--run-id", default=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    ap.add_argument("--modes", nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    traffic_cfg = yaml.safe_load((REPO / "05_Experiments/configs/traffic_config.yaml").read_text(encoding="utf-8"))
    if cfg["simulator"]["max_packet_size"] != traffic_cfg["simulator"]["max_packet_size"]:
        raise ValueError("simulator.max_packet_size differs from the approved D17b value")
    cnn_cfg = yaml.safe_load((REPO / cfg["attackers"]["cnn"]["config"]).read_text(encoding="utf-8"))
    conds = {n: Condition.from_dict(n, d) for n, d in cfg["conditions"].items()}
    if args.conditions:
        unknown = set(args.conditions) - set(conds)
        if unknown:
            raise ValueError(f"unknown conditions {sorted(unknown)}")
        conds = {n: c for n, c in conds.items() if n in args.conditions}
    if "original" not in conds:
        raise ValueError("the 'original' condition is required (identity / reproduction check)")
    conds = {"original": conds["original"], **{n: c for n, c in conds.items() if n != "original"}}
    modes = args.modes or list(cfg["modes"])
    kinds = cfg["window_kinds"]
    seed = int(cfg["transform_seed"])
    sim_cfg = cfg["simulator"]

    res_dir = REPO / cfg["output"]["results_root"] / args.run_id
    tr_dir = REPO / cfg["output"]["transformed_root"] / args.run_id
    for d in (res_dir, tr_dir):
        if d.exists() and any(d.iterdir()):
            raise FileExistsError(f"refusing to overwrite existing output {d}")
    res_dir.mkdir(parents=True, exist_ok=True)
    tr_dir.mkdir(parents=True, exist_ok=True)
    rf_res, rf_ck = REPO / cfg["attackers"]["rf"]["results_dir"], REPO / cfg["attackers"]["rf"]["checkpoints_dir"]
    cn_res, cn_ck = REPO / cfg["attackers"]["cnn"]["results_dir"], REPO / cfg["attackers"]["cnn"]["checkpoints_dir"]

    summary = {"run_id": args.run_id, "label": LABEL, "config": cfg, "conditions": list(conds),
               "modes": {}, "trace_overhead": {}, "dummy_size_distribution": {}}
    for mode in modes:
        pdir = REPO / cfg["modes"][mode]["processed_dir"]
        data, manifest, traces, spans = load_mode(pdir)
        win_sha = sha256_file(pdir / "windows.npz")
        wcfg = manifest["config"]["windows"]
        pre, post = float(wcfg["pre_event_s"]), float(wcfg["post_event_s"])
        seq_len = int(manifest["config"]["features"]["sequence_length"])
        ex = bool(cfg["exclude_empty_windows"])
        size_dist = fit_size_distribution(data, training_rows(data, mode, kinds, ex),
                                          f"{mode}: outbound sizes of training rows (D30)")
        summary["dummy_size_distribution"][mode] = size_dist.describe()

        attackers = {}
        for kind in kinds:
            rows, labels = original_test_rows(data, mode, kind, ex)
            rf = load_rf(rf_res, rf_ck, mode, kind)
            cnns = [load_cnn(cn_res, cn_ck, mode, kind, s, cnn_cfg["model"])
                    for s in cfg["attackers"]["cnn"]["seeds"]]
            for rec in [rf.record] + [m.record for m in cnns]:
                if rec["processed_dataset"]["windows_npz_sha256"] != win_sha:
                    raise RuntimeError(f"{pdir}/windows.npz differs from the data the models were evaluated on")
            if rf.labels != labels or any(m.labels != labels for m in cnns):
                raise RuntimeError("model class lists differ from the protocol's class list")
            attackers[kind] = (rows, labels, rf, cnns)

        summary["modes"][mode] = {k: {} for k in kinds}
        summary["trace_overhead"][mode] = {}
        for cname, cond in conds.items():
            tw, per_cap, total = transform_mode(data, traces, spans, cond, sim_cfg, seed, size_dist,
                                                pre, post, seq_len)
            if cond.is_identity:
                check_identity(tw, data)
            out_dir = tr_dir / mode / cname
            out_dir.mkdir(parents=True)
            np.savez_compressed(out_dir / "windows.npz", **tw)
            record = {
                "run_id": args.run_id, "label": LABEL, "mode": mode, "condition": cname,
                "mechanisms": cond.as_dict(), "transform_seed": seed, "simulator": sim_cfg,
                "window": {"pre_event_s": pre, "post_event_s": post, "sequence_length": seq_len},
                "processed_dataset": {"dir": cfg["modes"][mode]["processed_dir"], "windows_npz_sha256": win_sha},
                "transformed_windows": (out_dir / "windows.npz").relative_to(REPO).as_posix(),
                "transformed_windows_sha256": sha256_file(out_dir / "windows.npz"),
                "dummy_size_distribution": size_dist.describe() if cond.dummy else None,
                "trace_overhead_total": total, "trace_overhead_per_capture": per_cap,
                "kinds": {},
            }
            for kind, (rows, labels, rf, cnns) in attackers.items():
                ev = evaluate(tw, rows, labels, rf, cnns)
                if cond.is_identity:
                    check_baseline_reproduced(ev, rf, cnns)
                ev["window_overhead"] = window_overhead(tw, rows, seq_len)
                ev["window_overhead_all_rows"] = window_overhead(tw, np.ones(len(rows), bool), seq_len)
                record["kinds"][kind] = ev
                summary["modes"][mode][kind][cname] = {
                    "rf": {k: ev["rf"][k] for k in ("accuracy", "macro_f1", "n")},
                    "cnn_summary": ev["cnn_summary"], "window_overhead": ev["window_overhead"]}
                print(f"== {mode:15s} {kind:10s} {cname:24s} RF acc={ev['rf']['accuracy']:.4f} "
                      f"CNN acc={ev['cnn_summary']['accuracy']['mean']:.4f}±{ev['cnn_summary']['accuracy']['std']:.4f} "
                      f"byte_ovh={_pct(ev['window_overhead']['byte_overhead_ratio'])}%")
            summary["trace_overhead"][mode][cname] = total
            (res_dir / f"{mode}__{cname}.json").write_text(json.dumps(record, indent=1, default=float),
                                                           encoding="utf-8")
    summary.update({
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "torch": torch.__version__, "scikit_learn": sklearn.__version__,
                        "platform": platform.platform()},
        "git": _git_state(REPO),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    (res_dir / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    print(f"results:     {res_dir}\ntransformed: {tr_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
