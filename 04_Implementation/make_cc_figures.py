"""CC-PPO figures from analysis_stage2.json (static PNGs for the report / paper).

    .venv/Scripts/python.exe 04_Implementation/make_cc_figures.py --run <stage2 run id>

fig_cc_paired_differences.png  pre-registered paired differences (seed-level mean, 95 % t CI), one series.
fig_cc_spending_by_profile.png added bytes/s per operator profile for P3, P4, P5 and the heuristic vs the budget.
Palette: validated categorical slots 1-4 (dataviz reference palette); identity also carried by marker shape,
legend and direct labels (contrast WARN for slots 2-4 on white).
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
ROOT = REPO / "05_Experiments/results/cc_ppo"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def paired(an, out):
    rows = [("P4 − P3 (primary)", an["primary"])]
    rows += [(k.replace("-", " − "), v) for k, v in an["secondary"].items()]
    if "refit_criterion7" in an:
        rows.append(("P4 − marginal(P4), refitted proxy", an["refit_criterion7"]["P4-marginal(P4)_vs_refitted_proxy"]))
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.2), dpi=200)
    style(ax)
    for i, (name, c) in enumerate(rows[::-1]):
        sl = c["seed_level"]
        lo, hi = sl["ci"]
        ax.plot([lo, hi], [i, i], color=SLOTS[0], linewidth=2, solid_capstyle="round")
        ax.plot(sl["mean"], i, "o", ms=8 if "primary" in name else 6, color=SLOTS[0], mec="white", mew=2)
        ax.text(1.02, i, f"{sl['mean']:+.4f}", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=9, color=INK)
    ax.grid(axis="y", visible=False)
    n = an["primary"]["seed_level"]["n"]
    ax.set_xlabel(f"paired return difference (validation; seed-level mean, 95 % t CI, {n} seeds)", fontsize=9, color=INK2)
    ax.set_title("CC-PPO pre-registered comparisons", fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig_cc_paired_differences.png")
    plt.close(fig)


def spending(an, out, b_ref):
    pp = an["per_profile"]
    keys = [f"{b}/{p}" for b in ("tight", "moderate", "generous") for p in ("privacy-first", "balanced", "utility-first")]
    series = [("P3 feature-only", "P3_s"), ("P4 structured", "P4_s"), ("P5 LLM", "P5_s"), ("heuristic", "budget_aware_heuristic")]
    marks = ["o", "s", "D", "^"]
    fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=200)
    style(ax)
    x = np.arange(len(keys))
    for j, (lab, pre) in enumerate(series):
        names = [k for k in pp if (k.startswith(pre) and not k.startswith("marginal")) or k == pre]
        y = [np.mean([pp[n][k]["added_bytes_per_s"] for n in names]) for k in keys]
        ax.plot(x + (j - 1.5) * 0.12, y, marks[j], ms=7, color=SLOTS[j], mec="white", mew=1.5, label=lab, linestyle="none")
    for i, k in enumerate(keys):
        b = {"tight": 0.25, "moderate": 0.5, "generous": 1.0}[k.split("/")[0]] * b_ref
        ax.plot([i - 0.4, i + 0.4], [b, b], color=INK2, linewidth=1)
    ax.text(len(keys) - 0.45, 1.0 * b_ref, "budget", fontsize=8, color=INK2, va="bottom", ha="right")
    ax.set_xticks(x)
    held = {"moderate/balanced", "generous/utility-first"}
    ax.set_xticklabels([k.replace("/", "\n") + ("\n(held out)" if k in held else "") for k in keys], fontsize=8, color=INK)
    ax.set_ylim(0, None)
    ax.set_ylabel("added bytes per second (validation mean)", fontsize=9, color=INK2)
    ax.set_title("Spending by operator profile", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.2))
    fig.tight_layout()
    fig.savefig(out / "fig_cc_spending_by_profile.png")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--b-ref", type=float, default=215.5)
    a = ap.parse_args(argv)
    rd = ROOT / a.run
    an = json.loads((rd / "analysis_stage2.json").read_text(encoding="utf-8"))
    out = rd / "plots"
    out.mkdir(exist_ok=True)
    paired(an, out)
    spending(an, out, a.b_ref)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
