"""Paper figures for paper_assets: 300-DPI PNG + vector PDF + low-resolution previews, from ARCHIVED results only.

    .venv/Scripts/python.exe 07_Documentation/paper_assets/07_paper_generation/make_paper_figures.py

No result is recomputed. The drawing code is the authoritative code, reused unchanged:
  * Figures 1, 2, 3, 6  <- 07_Documentation/paper/make_paper_figures.py (fig_architecture / fig_baselines /
                           fig_frozen_adaptive / fig_llm), imported and pointed at this folder
  * Figure 4a, 4b       <- 04_Implementation/make_cc_figures.py (paired / spending) on cc_ppo .../analysis_stage2.json
  * Figure 5            <- the drawing code of 04_Implementation/make_arf_figures.py (ported verbatim below, because
                           that script writes only into the archived results folder) on attack_results.json
Only the output location, resolution (300 DPI) and the extra PDF/preview files differ from the originals.
Writes 02_figures/final/*.png|*.pdf, 02_figures/previews/*.png and 02_figures/source/figure_data.json.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.figure  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ASSETS = Path(__file__).resolve().parents[1]
REPO = ASSETS.parents[1]
FINAL, PREV, SRC = ASSETS / "02_figures/final", ASSETS / "02_figures/previews", ASSETS / "02_figures/source"
RES = REPO / "05_Experiments/results"
RENAME = {"fig_cc_paired_differences.png": "fig4a_cc_paired_differences.png",
          "fig_cc_spending_by_profile.png": "fig4b_cc_spending_by_profile.png"}
_orig_savefig = matplotlib.figure.Figure.savefig


def _savefig(self, fname, *args, **kw):
    """Every figure: PNG at 300 DPI + PDF (vector) in final/, PNG at 80 DPI in previews/."""
    p = Path(fname)
    name = RENAME.get(p.name, p.name)
    kw.pop("dpi", None)
    _orig_savefig(self, FINAL / name, dpi=300, **kw)
    _orig_savefig(self, (FINAL / name).with_suffix(".pdf"), **kw)
    _orig_savefig(self, PREV / name, dpi=80, **kw)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fig5_arf(run="20261129_arf_full"):
    """Verbatim drawing code of 04_Implementation/make_arf_figures.py (output path is the only change)."""
    arf = _load(REPO / "04_Implementation/make_arf_figures.py", "make_arf_figures")
    INK, INK2, GRID = arf.INK, arf.INK2, arf.GRID
    res = json.loads((RES / "cc_adaptive_rf" / run / "attack_results.json").read_text(encoding="utf-8"))["results"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), dpi=200, sharey=True)
    for ax, prof in zip(axes, arf.PROFILES):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.grid(color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, labelsize=8)
        for pol, lab, col, mk in arf.SERIES:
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
    fig.savefig("fig5_overhead_vs_adaptive_rf.png")
    plt.close(fig)


def main() -> int:
    for d in (FINAL, PREV, SRC):
        d.mkdir(parents=True, exist_ok=True)
    matplotlib.figure.Figure.savefig = _savefig
    try:
        pf = _load(REPO / "07_Documentation/paper/make_paper_figures.py", "paper_figs")
        pf.OUT = FINAL                                     # its own savefig calls are redirected by _savefig anyway
        pf.fig_architecture()
        pf.fig_baselines()
        pf.fig_frozen_adaptive()
        pf.fig_llm()
        sys.path.insert(0, str(REPO / "04_Implementation"))
        cc = _load(REPO / "04_Implementation/make_cc_figures.py", "make_cc_figures")
        an = json.loads((RES / "cc_ppo/20261127_cc_stage2/analysis_stage2.json").read_text(encoding="utf-8"))
        cc.paired(an, FINAL)
        cc.spending(an, FINAL, 215.5)
        fig5_arf()
    finally:
        matplotlib.figure.Figure.savefig = _orig_savefig
    data = dict(pf.DATA)
    data["fig4_fig5_sources"] = {"fig4a_fig4b": "05_Experiments/results/cc_ppo/20261127_cc_stage2/analysis_stage2.json",
                                 "fig5": "05_Experiments/results/cc_adaptive_rf/20261129_arf_full/attack_results.json"}
    (SRC / "figure_data.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    snap = json.loads((REPO / "07_Documentation/paper/figures/figure_data.json").read_text(encoding="utf-8"))
    same = all(snap[k] == data[k] for k in ("fig2_baselines", "fig3_frozen_vs_adaptive", "fig6_llm"))
    print("plotted values identical to the original paper figure data (fig2, fig3, fig6):", same)
    print(sorted(p.name for p in FINAL.iterdir()))
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
