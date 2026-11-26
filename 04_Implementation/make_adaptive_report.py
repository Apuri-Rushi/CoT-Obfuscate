"""Aggregate a Milestone 4 run into summary tables, statistics and plots (no training).

    .venv/Scripts/python.exe 04_Implementation/make_adaptive_report.py --run-id <id> \
        --selection 05_Experiments/results/adaptive_obfuscation/<sel_id>/selection.json

Reads ``<results_root>/<run_id>/{cells,transforms}/*.json`` and writes ``summary.json``,
``summary.md``, ``per_class.md`` and ``plots/*.png`` into the run directory (refuses to overwrite).

Statistics (evaluation.stats): Design T = transformation seeds with model seed 42; Design M =
model seeds at transformation seed T0. They are reported separately and never pooled. Frozen
attackers are evaluated on every transformation seed (Design T tables and plots use the frozen
CNN with model seed 42, paired with the adaptive CNN; Design M pairs all five). Accuracy / macro-F1 measure fingerprinting performance only.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from evaluation.stats import summarise  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MODES = ("within_session", "remote_holdout")
KINDS = ("event", "background")
ORDER = ["original", "pad_uniform_medium", "pad_block_medium", "jitter_medium", "dummy_low", "dummy_medium",
         "dummy_high", "dummy_activity", "combined_medium_uniform", "combined_medium_block", "combined_activity"]
# plot colours: reference palette slots 1-3 (validated all-pairs, light surface); original = grey
FAMILY = {"original": ("#8a8a8a", "o", "original"),
          "pad_uniform_medium": ("#257de0", "s", "no dummies"), "pad_block_medium": ("#257de0", "s", "no dummies"),
          "jitter_medium": ("#257de0", "s", "no dummies"),
          "dummy_low": ("#f47230", "^", "constant-rate dummies"), "dummy_medium": ("#f47230", "^", "constant-rate dummies"),
          "dummy_high": ("#f47230", "^", "constant-rate dummies"),
          "combined_medium_uniform": ("#f47230", "^", "constant-rate dummies"),
          "combined_medium_block": ("#f47230", "^", "constant-rate dummies"),
          "dummy_activity": ("#00b894", "D", "activity-aware dummies"),
          "combined_activity": ("#00b894", "D", "activity-aware dummies")}
# direct labels drawn below the marker, to avoid collisions with their near-identical sibling
LABEL_BELOW = {"pad_block_medium", "combined_medium_block", "jitter_medium", "dummy_low"}
SHORT = {"original": "orig", "pad_uniform_medium": "pad-U", "pad_block_medium": "pad-B", "jitter_medium": "jit",
         "dummy_low": "dum-L", "dummy_medium": "dum-M", "dummy_high": "dum-H", "dummy_activity": "act",
         "combined_medium_uniform": "comb-U", "combined_medium_block": "comb-B", "combined_activity": "comb-act"}


def load(run_dir: Path):
    cells = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "cells").glob("*.json"))]
    trans = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "transforms").glob("*.json"))]
    return cells, trans


def aggregate(cells: list, trans: list, cfg: dict) -> dict:
    t0, mfix = cfg["seeds"]["transform"][0], cfg["seeds"]["model_fixed"]
    out = {"design_T": {}, "design_M": {}, "frozen_T": {}, "overhead_T": {}, "timing": {}, "variance": {}}
    by = defaultdict(list)
    for c in cells:
        by[(c["mode"], c["condition"])].append(c)
    tby = defaultdict(list)
    for t in trans:
        tby[(t["mode"], t["condition"])].append(t)
    for (mode, cond), cs in by.items():
        for kind in KINDS:
            key = f"{mode}|{kind}|{cond}"
            T = [c for c in cs if c["model_seed"] == mfix]
            M = [c for c in cs if c["transform_seed"] == t0]
            for name, group in (("design_T", T), ("design_M", M)):
                if not group:
                    continue
                g = sorted(group, key=lambda c: (c["transform_seed"], c["model_seed"]))
                out[name][key] = {
                    "seeds": [(c["transform_seed"], c["model_seed"]) for c in g],
                    **{f"{att}_{part}_{met}": summarise([c["kinds"][kind][att]["metrics"][part][met] for c in g])
                       for att in ("rf", "cnn") for part in ("train", "test") for met in ("accuracy", "macro_f1")},
                    **{f"{att}_val_macro_f1": summarise([c["kinds"][kind][att]["metrics"][
                        "val" if mode == "within_session" else "select_val"]["macro_f1"] for c in g])
                       for att in ("rf", "cnn")}}
            tt = sorted(tby[(mode, cond)], key=lambda t: t["transform_seed"])
            if tt:
                # frozen CNN: model seed `mfix` (paired with the Design T adaptive CNN) and the
                # five-model mean (reference only); paired five-seed comparison is in frozen_M
                out["frozen_T"][key] = {
                    **{f"frozen_rf_{met}": summarise([t["frozen"][kind]["rf"][met] for t in tt])
                       for met in ("accuracy", "macro_f1")},
                    **{f"frozen_cnn_{met}": summarise([t["frozen"][kind]["cnn"][f"seed{mfix}"][met] for t in tt])
                       for met in ("accuracy", "macro_f1")},
                    **{f"frozen_cnn5mean_{met}": summarise([t["frozen"][kind]["cnn_summary"][met]["mean"] for t in tt])
                       for met in ("accuracy", "macro_f1")}}
                t0rec = [t for t in tt if t["transform_seed"] == t0]
                if t0rec:
                    out.setdefault("frozen_M", {})[key] = {
                        f"frozen_cnn_{met}": summarise(t0rec[0]["frozen"][kind]["cnn_summary"][met]["per_seed"])
                        for met in ("accuracy", "macro_f1")}
                wo = [t["window_overhead"][kind]["test"] for t in tt]
                tro = [t["trace_overhead"]["test"] for t in tt]
                out["overhead_T"][key] = {
                    "window_byte_overhead": summarise([w["byte_overhead_ratio"] for w in wo]),
                    "window_padding_overhead": summarise([w["padding_overhead_ratio"] for w in wo]),
                    "window_dummy_overhead": summarise([w["dummy_byte_overhead_ratio"] for w in wo]),
                    "dummy_packets_per_window": summarise([w["dummy_packets_per_window"] for w in wo]),
                    "window_added_latency_mean_s": summarise([w["added_latency_mean_s"] for w in wo]),
                    "window_added_latency_max_s": max(w["added_latency_max_s"] for w in wo),
                    "real_packets_left_window": [w["real_packets_left_window"] for w in wo],
                    "windows_exceeding_seq_len": [w["windows_exceeding_seq_len"] for w in wo],
                    "trace_byte_overhead": summarise([o["byte_overhead_ratio"] for o in tro]),
                    "trace_added_bytes_per_s": summarise([o["added_bytes_per_s"] for o in tro]),
                    "trace_dummy_packets": summarise([o["dummy_packets"] for o in tro]),
                    "trace_added_latency_mean_s": summarise([o["added_latency_mean_s"] for o in tro]),
                    "trace_added_latency_max_s": max(o["added_latency_max_s"] for o in tro),
                    "latency_bound_violations": sum(o["latency_bound_violations"] for o in tro),
                    "transform_seeds": [t["transform_seed"] for t in tt]}
                out["timing"][key] = {
                    "transform_s_per_seed": summarise([sum(t["transform_time_s"].values()) for t in tt]),
                    "rf_train_eval_s": summarise([c["kinds"][kind]["rf"]["time_s"] for c in cs]),
                    "cnn_train_eval_s": summarise([c["kinds"][kind]["cnn"]["time_s"] for c in cs]),
                    "cnn_train_eval_s_median": float(np.median([c["kinds"][kind]["cnn"]["time_s"] for c in cs])),
                    "n_cells": len(cs)}
            if key in out["design_T"] and key in out["design_M"] and len(out["design_T"][key]["seeds"]) > 1 \
                    and len(out["design_M"][key]["seeds"]) > 1:
                out["variance"][key] = {f"{a}_{met}": {
                    "sd_transformation_seeds": out["design_T"][key][f"{a}_test_{met}"]["std"],
                    "sd_model_seeds": out["design_M"][key][f"{a}_test_{met}"]["std"]}
                    for a in ("rf", "cnn") for met in ("accuracy", "macro_f1")}
    out["timing_outliers"] = []
    for mode in MODES:
        for kind in KINDS:
            for att in ("rf", "cnn"):
                cs = [c for c in cells if c["mode"] == mode]
                if not cs:
                    continue
                med = float(np.median([c["kinds"][kind][att]["time_s"] for c in cs]))
                out["timing_outliers"] += [
                    {"cell": f"{c['mode']}__{c['condition']}__t{c['transform_seed']}__m{c['model_seed']}",
                     "kind": kind, "attacker": att, "time_s": c["kinds"][kind][att]["time_s"],
                     "median_s": med, "created_utc": c.get("created_utc")}
                    for c in cs if c["kinds"][kind][att]["time_s"] > 10 * med]
    return out


def _fmt(s, pct=True, nd=1):
    if s is None:
        return "—"
    f = 100.0 if pct else 1.0
    if s["std"] is None:
        return f"{f * s['mean']:.{nd}f}"
    return f"{f * s['mean']:.{nd}f} ± {f * s['std']:.{nd}f}"


def _ci(s):
    return "—" if s is None or s["ci_low"] is None else f"[{100 * s['ci_low']:.1f}, {100 * s['ci_high']:.1f}]"


def _row_T(agg, key):
    """Design T value, or the single original model-seed-42 value for the identity condition."""
    if key in agg["design_T"]:
        return agg["design_T"][key]
    if key.endswith("|original") and key in agg["design_M"]:
        return {k: (summarise([v["values"][0]]) if isinstance(v, dict) and "values" in v else v)
                for k, v in agg["design_M"][key].items()}
    return None


def markdown(agg: dict, selection: dict | None, run_id: str) -> str:
    L = [f"# Milestone 4 — adaptive attacker evaluation, run `{run_id}`", "",
         "**ADAPTIVE vs NON-ADAPTIVE fingerprinting performance.** Accuracy and macro-F1 measure how well "
         "an attacker identifies devices; they are not formal privacy guarantees. No differential privacy "
         "is implemented. Simulation only.", "",
         "* **Adaptive** = RF / CNN retrained on obfuscated training traffic (role-specific transformation "
         "streams; fixed hyperparameters; normalisation on transformed training rows).",
         "* **Frozen** = Milestone 2 models trained on original traffic (non-adaptive reference).",
         "* Values in %. `mean ± sd` over **5 transformation seeds** with model seed 42 (Design T) unless "
         "stated; `original` is the identity transform (single value, model seed 42).",
         "* In the Design T tables the frozen CNN is the Milestone 2 **seed-42** model, i.e. the same model "
         "seed as the adaptive CNN. The five-frozen-model comparison is in the paired Design M table.",
         "* 95 % CI = Student-t interval over the 5 transformation seeds (descriptive; no significance tests). "
         "A zero-width interval means the result did not vary across seeds (block padding is deterministic).", ""]
    for mode in MODES:
        for kind in KINDS:
            L += [f"## {mode} — {kind} windows (test)", "",
                  "| Condition | Frozen RF acc | Frozen CNN acc (seed 42) | Adaptive RF acc | Adaptive RF mF1 | Adaptive CNN acc "
                  "| Adaptive CNN mF1 | Adaptive CNN mF1 95% CI | Window byte ovh % |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for cond in ORDER:
                key = f"{mode}|{kind}|{cond}"
                T = _row_T(agg, key)
                if T is None:
                    continue
                fr = agg["frozen_T"].get(key, {})
                ov = agg["overhead_T"].get(key, {})
                L.append(f"| {cond} | {_fmt(fr.get('frozen_rf_accuracy'))} | {_fmt(fr.get('frozen_cnn_accuracy'))} | "
                         f"{_fmt(T['rf_test_accuracy'])} | {_fmt(T['rf_test_macro_f1'])} | {_fmt(T['cnn_test_accuracy'])} | "
                         f"{_fmt(T['cnn_test_macro_f1'])} | {_ci(T['cnn_test_macro_f1'])} | "
                         f"{_fmt(ov.get('window_byte_overhead'))} |")
            L.append("")
    L += ["## Design M — model-training seeds 42–46 at transformation seed T0 (test, %)", "",
          "Paired comparison: the five frozen Milestone 2 CNNs (seeds 42–46) and the five adaptive CNNs "
          "(seeds 42–46) on the same transformed test traffic (T0). The RF has no training randomness "
          "beyond its seed; its frozen baseline exists for seed 42 only.", "",
          "| Protocol / windows | Condition | Adaptive RF acc | Adaptive RF mF1 | Frozen CNN acc | Frozen CNN mF1 "
          "| Adaptive CNN acc | Adaptive CNN mF1 |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for mode in MODES:
        for kind in KINDS:
            for cond in ORDER:
                key = f"{mode}|{kind}|{cond}"
                M = agg["design_M"].get(key)
                if M and len(M["seeds"]) > 1:
                    F = agg.get("frozen_M", {}).get(key, {})
                    L.append(f"| {mode} / {kind} | {cond} | {_fmt(M['rf_test_accuracy'])} | {_fmt(M['rf_test_macro_f1'])} "
                             f"| {_fmt(F.get('frozen_cnn_accuracy'))} | {_fmt(F.get('frozen_cnn_macro_f1'))} "
                             f"| {_fmt(M['cnn_test_accuracy'])} | {_fmt(M['cnn_test_macro_f1'])} |")
    L += ["", "## Sources of variation (sample sd of test macro-F1, percentage points)", "",
          "| Protocol / windows | Condition | RF: transformation seeds | RF: model seeds | CNN: transformation seeds "
          "| CNN: model seeds |", "|---|---|---:|---:|---:|---:|"]
    for key, v in agg["variance"].items():
        mode, kind, cond = key.split("|")
        f = lambda x: "—" if x is None else f"{100 * x:.1f}"  # noqa: E731
        L.append(f"| {mode} / {kind} | {cond} | {f(v['rf_macro_f1']['sd_transformation_seeds'])} | "
                 f"{f(v['rf_macro_f1']['sd_model_seeds'])} | {f(v['cnn_macro_f1']['sd_transformation_seeds'])} | "
                 f"{f(v['cnn_macro_f1']['sd_model_seeds'])} |")
    L += ["", "## Overhead (test windows and whole test-role traces; mean ± sd over transformation seeds)", "",
          "| Protocol / windows | Condition | window byte % | padding % | dummy-byte % | dummies / window | "
          "mean added lat. ms | max added lat. ms | trace byte % | added B/s | injected packets (trace) | "
          "latency-bound violations |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode in MODES:
        for kind in KINDS:
            for cond in ORDER:
                o = agg["overhead_T"].get(f"{mode}|{kind}|{cond}")
                if not o:
                    continue
                L.append(f"| {mode} / {kind} | {cond} | {_fmt(o['window_byte_overhead'])} | "
                         f"{_fmt(o['window_padding_overhead'])} | {_fmt(o['window_dummy_overhead'])} | "
                         f"{_fmt(o['dummy_packets_per_window'], pct=False, nd=2)} | "
                         f"{1000 * o['window_added_latency_mean_s']['mean']:.2f} | {1000 * o['window_added_latency_max_s']:.1f} | "
                         f"{_fmt(o['trace_byte_overhead'])} | {o['trace_added_bytes_per_s']['mean']:.1f} | "
                         f"{o['trace_dummy_packets']['mean']:.0f} | {o['latency_bound_violations']} |")
    L += ["", "## Processing time (wall-clock seconds; mean ± sd over all cells of the condition)", "",
          "Wall-clock on a shared Windows CPU machine: two runs (and, at the start, the selection job) ran "
          "concurrently, so times include contention. Model fits taking more than 10× the median of their "
          "protocol / window kind are listed below (e.g. a suspended machine); the median is therefore also "
          "shown. Wall-clock time does not affect the (deterministic) results.", ""]
    for o in agg.get("timing_outliers", []):
        L.append(f"* outlier: `{o['cell']}` {o['kind']} {o['attacker'].upper()} {o['time_s']:.0f} s "
                 f"(cell written {o['created_utc']})")
    L += ["",
          "| Protocol / windows | Condition | cells | transform (3 roles, per seed) | adaptive RF train+eval "
          "| adaptive CNN train+eval | CNN median |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for mode in MODES:
        for kind in KINDS:
            for cond in ORDER:
                t = agg["timing"].get(f"{mode}|{kind}|{cond}")
                if t:
                    L.append(f"| {mode} / {kind} | {cond} | {t['n_cells']} | {_fmt(t['transform_s_per_seed'], pct=False)} | "
                             f"{_fmt(t['rf_train_eval_s'], pct=False)} | {_fmt(t['cnn_train_eval_s'], pct=False)} | "
                             f"{t['cnn_train_eval_s_median']:.1f} |")
    if selection:
        L += ["", "## Activity-aware scheduler selection (validation data only; frozen before testing)", "",
              f"Reference `{selection['reference']}` pooled validation-window byte overhead "
              f"{100 * selection['reference_val_byte_overhead']:.1f} %; budget = {selection['budget_fraction']} × "
              f"= {100 * selection['budget']:.1f} %. Eligible: {selection['n_eligible']}. "
              f"Selected: `{(selection['selected'] or {}).get('name')}`. {selection.get('note') or ''}", "",
              "| Candidate | val byte ovh % | eligible | mean val macro-F1 % |", "|---|---:|:---:|---:|"]
        for r in sorted(selection["table"], key=lambda r: r["val_byte_overhead"]):
            L.append(f"| {r['name']} | {100 * r['val_byte_overhead']:.1f} | "
                     f"{'reference' if r['name'] == selection['reference'] else ('yes' if r.get('eligible') else 'no')} | "
                     f"{100 * r['mean_val_macro_f1']:.1f} |")
    L.append("")
    return "\n".join(L)


def per_class_md(cells: list, cfg: dict) -> str:
    t0, mfix = cfg["seeds"]["transform"][0], cfg["seeds"]["model_fixed"]
    L = ["# Per-class test results — adaptive attackers, transformation seed T0, model seed 42", "",
         "Precision / recall / F1 in %, support = test windows. Confusion matrices: rows = true, "
         "columns = predicted, in the label order shown (also in the cell JSON files).", ""]
    for c in sorted(cells, key=lambda c: (c["mode"], ORDER.index(c["condition"]) if c["condition"] in ORDER else 99)):
        if c["transform_seed"] != t0 or c["model_seed"] != mfix:
            continue
        for kind in KINDS:
            k = c["kinds"][kind]
            L += [f"## {c['mode']} / {kind} / {c['condition']}", ""]
            for att in ("rf", "cnn"):
                m = k[att]["metrics"]["test"]
                L += [f"**Adaptive {att.upper()}** — accuracy {100 * m['accuracy']:.1f}, macro-F1 {100 * m['macro_f1']:.1f}",
                      "", "| class | precision | recall | F1 | support |", "|---|---:|---:|---:|---:|"]
                for lab, v in m["per_class"].items():
                    L.append(f"| {lab} | {100 * v['precision']:.1f} | {100 * v['recall']:.1f} | {100 * v['f1']:.1f} | {v['support']} |")
                L += ["", "Confusion matrix: `" + json.dumps(m["confusion_matrix"]) + "`", ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------- plots
def plots(agg: dict, cells: list, selection: dict | None, out: Path, cfg: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    out.mkdir(parents=True, exist_ok=False)
    files = []
    attackers = [("frozen CNN, seed 42 (non-adaptive)", "frozen", "frozen_cnn_macro_f1"),
                 ("adaptive RF", "T", "rf_test_macro_f1"), ("adaptive CNN", "T", "cnn_test_macro_f1")]
    for kind in KINDS:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharey=True)
        present = set()
        for i, mode in enumerate(MODES):
            for j, (title, src, field) in enumerate(attackers):
                ax = axes[i, j]
                for cond in ORDER:
                    key = f"{mode}|{kind}|{cond}"
                    ov = agg["overhead_T"].get(key)
                    val = (agg["frozen_T"].get(key, {}).get(field) if src == "frozen" else (_row_T(agg, key) or {}).get(field))
                    if val is None or ov is None:
                        continue
                    col, mk, _ = FAMILY[cond]
                    x = 100 * ov["window_byte_overhead"]["mean"]
                    ax.errorbar(x, 100 * val["mean"], yerr=100 * (val["std"] or 0), fmt=mk, color=col, ms=8,
                                mec="white", mew=1.5, elinewidth=1.2, capsize=0)
                    present.add(FAMILY[cond][2])
                    below = cond in LABEL_BELOW
                    ax.annotate(SHORT[cond], (x, 100 * val["mean"]), xytext=(5, -11 if below else 4),
                                textcoords="offset points", fontsize=7.5, color="#191919")
                ax.set_title(f"{mode} — {title}", fontsize=9.5, color="#191919")
                if i == 1:
                    ax.set_xlabel("window byte overhead, test windows (%)")
                if j == 0:
                    ax.set_ylabel("test macro-F1 (%)")
                ax.set_ylim(0, 105)
        handles = [plt.Line2D([], [], marker=m, color=c, ls="", ms=8, mec="white", label=l)
                   for c, m, l in {v for v in FAMILY.values()} if l in present]
        handles.sort(key=lambda h: ["original", "no dummies", "constant-rate dummies", "activity-aware dummies"].index(h.get_label()))
        fig.suptitle(f"Fingerprinting performance vs bandwidth overhead — {kind} windows "
                     f"(mean ± sd over 5 transformation seeds; not a privacy guarantee)", y=0.99, fontsize=10.5)
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=4, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.91))
        p = out / f"tradeoff_{kind}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        files.append(p.name)

    # frozen vs adaptive grouped bars (macro-F1), one panel per protocol x kind
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharey=True)
    series = [("frozen CNN (seed 42)", "#257de0"), ("adaptive RF", "#f47230"), ("adaptive CNN", "#00b894")]
    for i, mode in enumerate(MODES):
        for j, kind in enumerate(KINDS):
            ax = axes[i, j]
            conds = [c for c in ORDER if _row_T(agg, f"{mode}|{kind}|{c}")]
            xs = np.arange(len(conds))
            for s, (lab, col) in enumerate(series):
                vals, errs = [], []
                for c in conds:
                    key = f"{mode}|{kind}|{c}"
                    v = agg["frozen_T"].get(key, {}).get("frozen_cnn_macro_f1") if s == 0 else \
                        _row_T(agg, key)["rf_test_macro_f1" if s == 1 else "cnn_test_macro_f1"]
                    vals.append(100 * v["mean"] if v else np.nan)
                    errs.append(100 * (v["std"] or 0) if v else 0)
                ax.bar(xs + (s - 1) * 0.27, vals, 0.25, yerr=errs, color=col, label=lab, edgecolor="white",
                       linewidth=1, error_kw={"elinewidth": 1, "ecolor": "#666666"})
            ax.set_xticks(xs, [SHORT[c] for c in conds], rotation=0, fontsize=8)
            ax.set_title(f"{mode} — {kind}", fontsize=9.5)
            ax.set_ylim(0, 105)
            if j == 0:
                ax.set_ylabel("test macro-F1 (%)")
    h, lb = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Frozen (non-adaptive) vs adaptive attackers — test macro-F1 (mean ± sd over 5 transformation "
                 "seeds, model seed 42)", y=0.99, fontsize=10.5)
    fig.legend(h, lb, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    p = out / "frozen_vs_adaptive.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    files.append(p.name)

    # confusion matrices: adaptive CNN, T0 / model 42, selected conditions
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
    t0, mfix = cfg["seeds"]["transform"][0], cfg["seeds"]["model_fixed"]
    show = [c for c in ("original", "combined_medium_uniform", "combined_activity")]
    for mode in MODES:
        for kind in KINDS:
            sel = [c for c in cells if c["mode"] == mode and c["condition"] in show
                   and c["transform_seed"] == t0 and c["model_seed"] == mfix]
            sel.sort(key=lambda c: show.index(c["condition"]))
            if not sel:
                continue
            fig, axes = plt.subplots(1, len(sel), figsize=(4.6 * len(sel), 4.6), squeeze=False)
            for ax, c in zip(axes[0], sel):
                m = c["kinds"][kind]["cnn"]["metrics"]["test"]
                cm = np.array(m["confusion_matrix"], dtype="f8")
                rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
                ax.imshow(rown, cmap=cmap, vmin=0, vmax=1)
                labs = m["labels"]
                ax.set_xticks(range(len(labs)), labs, rotation=90, fontsize=6.5)
                ax.set_yticks(range(len(labs)), labs, fontsize=6.5)
                ax.grid(False)
                for a in range(len(labs)):
                    for b in range(len(labs)):
                        if cm[a, b]:
                            ax.text(b, a, int(cm[a, b]), ha="center", va="center", fontsize=6,
                                    color="white" if rown[a, b] > 0.55 else "#191919")
                ax.set_title(f"{c['condition']}\nacc {100 * m['accuracy']:.1f} %, macro-F1 {100 * m['macro_f1']:.1f} %",
                             fontsize=8.5)
                ax.set_xlabel("predicted")
                ax.set_ylabel("true")
            fig.suptitle(f"Adaptive CNN confusion matrices — {mode} / {kind} (T0, model seed 42; row-normalised shading, counts shown)",
                         fontsize=9.5)
            fig.tight_layout()
            p = out / f"confusion_{mode}_{kind}.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            files.append(p.name)

    if selection:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for r in selection["table"]:
            ref = r["name"] == selection["reference"]
            col, mk = ("#f47230", "^") if ref else (("#00b894", "D") if r.get("eligible") else ("#8a8a8a", "D"))
            ax.plot(100 * r["val_byte_overhead"], 100 * r["mean_val_macro_f1"], mk, color=col, ms=8, mec="white", mew=1.5)
            lab = r["name"].replace("act_", "") + (" (selected)" if selection["selected"] and
                                                    r["name"] == selection["selected"]["name"] else "")
            ax.annotate(lab, (100 * r["val_byte_overhead"], 100 * r["mean_val_macro_f1"]), xytext=(5, 3),
                        textcoords="offset points", fontsize=7)
        ax.axvline(100 * selection["budget"], color="#666666", lw=1, ls="--")
        ax.text(100 * selection["budget"], ax.get_ylim()[1], " budget", va="top", fontsize=7.5, color="#666666")
        ax.set_xlabel("pooled validation-window byte overhead (%)")
        ax.set_ylabel("mean validation macro-F1 (%)")
        ax.set_title("Activity-aware scheduler selection — validation only\n(orange = constant-rate reference, "
                     "green = eligible, grey = over budget)", fontsize=9.5)
        fig.tight_layout()
        p = out / "activity_selection.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        files.append(p.name)
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/adaptive_eval.yaml")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--selection", type=Path, default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_dir = REPO / cfg["storage"]["results_root"] / args.run_id
    if (run_dir / "summary.json").exists():
        raise FileExistsError(f"{run_dir}/summary.json exists")
    cells, trans = load(run_dir)
    if not cells:
        raise FileNotFoundError(f"no cell results in {run_dir}")
    selection = json.loads(args.selection.read_text(encoding="utf-8")) if args.selection else None
    agg = aggregate(cells, trans, cfg)
    files = plots(agg, cells, selection, run_dir / "plots", cfg)
    (run_dir / "summary.json").write_text(json.dumps({"run_id": args.run_id, "n_cells": len(cells),
                                                      "n_transforms": len(trans), **agg, "plots": files},
                                                     indent=1, default=float), encoding="utf-8")
    (run_dir / "summary.md").write_text(markdown(agg, selection, args.run_id), encoding="utf-8")
    (run_dir / "per_class.md").write_text(per_class_md(cells, cfg), encoding="utf-8")
    print(f"{len(cells)} cells, {len(trans)} transforms -> {run_dir}/summary.md, per_class.md, plots/ ({len(files)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
