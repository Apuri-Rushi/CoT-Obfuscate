"""Adaptive-RF experiment figure: adaptive-RF macro-F1 (validation event windows) vs added bytes/s, per profile.

    .venv/Scripts/python.exe 04_Implementation/make_arf_figures.py --run 20261129_arf_full

Points: mean over replicates (PPO seeds 42-44 / reference replicates 0-2); bars: min-max over replicates.
Palette: validated categorical slots (same as make_cc_figures.py); identity also carried by marker and legend.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SERIES = [("none", "no shaping", "#6b6b6b", "o"), ("P3", "P3 feature-only", "#257de0", "o"),
          ("P4", "P4 structured", "#f47230", "s"), ("P5", "P5 LLM", "#00b894", "D"),
          ("heuristic", "heuristic", "#f2a600", "^"), ("uniform", "uniform", "#1f1f1f", "v")]
PROFILES = ["generous-privacy-first", "tight-privacy-first", "moderate-utility-first"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    rd = REPO / "05_Experiments/results/cc_adaptive_rf" / a.run
    res = json.loads((rd / "attack_results.json").read_text(encoding="utf-8"))["results"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), dpi=200, sharey=True)
    for ax, prof in zip(axes, PROFILES):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.grid(color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, labelsize=8)
        for pol, lab, col, mk in SERIES:
            ks = [k for k in res if k.split("__")[1] == prof and k.split("__")[0].rsplit("_", 1)[0] == pol]
            x = np.array([res[k]["overhead_val"]["added_bytes_per_s"] for k in ks])
            y = np.array([res[k]["attack"]["event"]["adaptive_rf"]["macro_f1"] for k in ks])
            ax.errorbar(x.mean(), y.mean(), yerr=[[y.mean() - y.min()], [y.max() - y.mean()]],
                        xerr=[[x.mean() - x.min()], [x.max() - x.mean()]], fmt=mk, ms=7, color=col, mec="white",
                        mew=1.2, elinewidth=1.2, capsize=0, label=lab)
        ax.set_title(prof.replace("-", " / ", 1), fontsize=10, color=INK, loc="left")
        ax.set_xlabel("added bytes per second (validation)", fontsize=8, color=INK2)
    axes[0].set_ylabel("adaptive-RF macro-F1, event windows", fontsize=8, color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Adaptive RF vs overhead (lower F1 = harder to fingerprint); bars = range over 3 replicates",
                 fontsize=9, color=INK2, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = rd / "plots"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "fig_arf_privacy_vs_overhead.png")
    print(out / "fig_arf_privacy_vs_overhead.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
