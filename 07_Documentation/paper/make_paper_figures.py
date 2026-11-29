"""Paper figures, drawn ONLY from archived result files (no new computation of results).

    .venv/Scripts/python.exe 07_Documentation/paper/make_paper_figures.py

Writes 07_Documentation/paper/figures/*.png and figures/figure_data.json (every plotted value with its source file).
Palette: the validated categorical slots used in make_cc_figures.py; identity also carried by hatching/markers/labels.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "05_Experiments/results"
OUT = Path(__file__).resolve().parent / "figures"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
DATA: dict = {}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def load(p):
    return json.loads((RES / p).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------- F1 architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f4f6f8", ec=INK2, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.2, color=INK,
                fontweight="bold" if bold else "normal", wrap=True)

    def arrow(x1, y1, x2, y2, txt=None):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color=INK2, lw=1))
        if txt:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.08, txt, fontsize=6.2, color=INK2, ha="center")
    # offline
    ax.text(0.1, 4.4, "OFFLINE (cached; never in the 1 s decision loop)", fontsize=7.5, color=INK2)
    box(0.1, 3.35, 1.7, 0.8, "Operator profile\n(budget level, preference,\nlatency bound) - trusted")
    box(2.1, 3.35, 1.7, 0.8, "TinyLlama 1.1B\n(grounded, slot-prefilled\nguidance; v2)")
    box(4.1, 3.35, 1.7, 0.8, "Deterministic validator\n+ template fallback\n(audit log)")
    box(6.1, 3.35, 1.5, 0.8, "MiniLM-L6\nembedding\n(384-d / PCA-8)")
    box(7.9, 3.35, 2.0, 0.8, "Context vector\nstructured 7-d (P4) |\nLLM (P5) | none (P3)")
    arrow(1.8, 3.75, 2.1, 3.75)
    arrow(3.8, 3.75, 4.1, 3.75)
    arrow(5.8, 3.75, 6.1, 3.75)
    arrow(7.6, 3.75, 7.9, 3.75)
    ax.annotate("", xy=(7.9, 3.55), xytext=(1.8, 3.45), arrowprops=dict(arrowstyle="-|>", color=C[1], lw=1, connectionstyle="arc3,rad=0.12"))
    ax.text(4.9, 3.08, "structured path (P4): profile -> 7-d vector directly", fontsize=6.2, color=C[1], ha="center")
    # online
    ax.text(0.1, 2.75, "ONLINE (simulated replay, decision step 1 s)", fontsize=7.5, color=INK2)
    box(0.1, 1.55, 1.7, 0.95, "PingPong device trace\n(train / val blocks;\ntest portions unused)")
    box(2.1, 1.55, 1.7, 0.95, "28 causal traffic\nfeatures (+ context)")
    box(4.1, 1.55, 1.7, 0.95, "MaskablePPO policy\n(8 actions: none, pad,\njitter, dummy, combined)")
    box(6.1, 1.55, 1.7, 0.95, "Safety layer\nL1 action mask +\nL2 event-level guard")
    box(8.1, 1.55, 1.8, 0.95, "Shaped trace\n(padding / jitter /\ndummy packets)")
    arrow(1.8, 2.0, 2.1, 2.0)
    arrow(3.8, 2.0, 4.1, 2.0)
    arrow(5.8, 2.0, 6.1, 2.0)
    arrow(7.8, 2.0, 8.1, 2.0)
    arrow(8.9, 3.35, 3.0, 2.5)
    # evaluation
    ax.text(0.1, 1.25, "EVALUATION", fontsize=7.5, color=INK2)
    box(0.1, 0.1, 3.0, 0.95, "Reward proxy (training only): cross-fitted RF\ntrue-class probability + CC overhead term\nlambda(preference) x normalised bytes")
    box(3.4, 0.1, 3.2, 0.95, "Attackers on shaped VALIDATION windows:\nfrozen / unshaped RF, refitted proxy,\nadaptive RF, mixed RF (M4: adaptive CNN)")
    box(6.9, 0.1, 3.0, 0.95, "Metrics: macro-F1 / accuracy (fingerprinting),\nadded B/s, byte-overhead ratio, latency,\noverspend steps (must be 0)")
    arrow(9.0, 1.55, 5.0, 1.05)
    fig.savefig(OUT / "fig1_architecture.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------- F2 baselines
def fig_baselines():
    rows = []
    for mode in ("within_session", "remote_holdout"):
        cnn = load(f"cnn_baseline/20261119_m2_cnn/{mode}__summary.json")
        for kind in ("event", "background"):
            rf = load(f"rf_baseline/20261118_m1_rf/{mode}__{kind}.json")["metrics"]["test"]
            c = cnn["kinds"][kind]["test"]["macro_f1"]
            rows.append({"mode": mode, "kind": kind, "rf_macro_f1": rf["macro_f1"], "cnn_mean": c["mean"], "cnn_std": c["std"],
                         "n": rf["n"], "sources": [f"rf_baseline/20261118_m1_rf/{mode}__{kind}.json",
                                                    f"cnn_baseline/20261119_m2_cnn/{mode}__summary.json"]})
    DATA["fig2_baselines"] = rows
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    style(ax)
    x = np.arange(len(rows))
    ax.bar(x - 0.18, [r["rf_macro_f1"] for r in rows], 0.34, color=C[0], label="RF (seed 42)")
    ax.bar(x + 0.18, [r["cnn_mean"] for r in rows], 0.34, yerr=[r["cnn_std"] for r in rows], color=C[1], hatch="//",
           edgecolor="white", label="1D-CNN (mean ± sd, 5 seeds)", error_kw=dict(ecolor=INK2, lw=1))
    for i, r in enumerate(rows):
        ax.text(i - 0.18, r["rf_macro_f1"] + 0.01, f"{r['rf_macro_f1']:.3f}", ha="center", fontsize=6.5, color=INK)
        ax.text(i + 0.18, r["cnn_mean"] + r["cnn_std"] + 0.01, f"{r['cnn_mean']:.3f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['mode'].replace('_', '-')}\n{r['kind']} (n={r['n']})" for r in rows], fontsize=7, color=INK)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("test macro-F1 (device identification)", fontsize=8, color=INK2)
    ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2))
    ax.set_title("Attacker baselines on unshaped traffic (M1-M2, test split)", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_attacker_baselines.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------- F3 frozen vs adaptive
def fig_frozen_adaptive():
    s = load("adaptive_obfuscation/20261126_m4_adaptive/summary.json")
    conds = ["original", "dummy_medium", "combined_medium_uniform"]
    m4 = []
    for kind in ("event", "background"):
        for c in conds:
            k = f"within_session|{kind}|{c}"
            dm, fm = s["design_M"][k], s["frozen_M"].get(k)
            m4.append({"kind": kind, "condition": c, "adaptive_rf": dm["rf_test_macro_f1"]["mean"],
                       "adaptive_cnn": dm["cnn_test_macro_f1"]["mean"], "adaptive_cnn_sd": dm["cnn_test_macro_f1"]["std"],
                       "frozen_cnn": (fm or {}).get("frozen_cnn_macro_f1", {}).get("mean", dm["cnn_test_macro_f1"]["mean"]),
                       "frozen_cnn_sd": (fm or {}).get("frozen_cnn_macro_f1", {}).get("std", dm["cnn_test_macro_f1"]["std"]),
                       "source": "adaptive_obfuscation/20261126_m4_adaptive/summary.json (design_M, frozen_M; test split)"})
    A = load("cc_adaptive_rf/20261129_arf_full/attack_results.json")["results"]
    pols = ["none", "P3", "P4", "P5", "heuristic", "uniform"]
    arf = []
    for p in pols:
        ks = [k for k in A if k.endswith("generous-privacy-first") and k.split("__")[0].rsplit("_", 1)[0] == p]
        arf.append({"policy": p, "unshaped_rf": float(np.mean([A[k]["attack"]["event"]["unshaped_rf"]["macro_f1"] for k in ks])),
                    "adaptive_rf": float(np.mean([A[k]["attack"]["event"]["adaptive_rf"]["macro_f1"] for k in ks])),
                    "n_replicates": len(ks), "source": "cc_adaptive_rf/20261129_arf_full/attack_results.json (validation)"})
    DATA["fig3_frozen_vs_adaptive"] = {"m4_within_session_test": m4, "ppo_validation_generous_privacy_first_event": arf}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), dpi=200, gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    style(ax)
    x = np.arange(len(m4))
    ax.bar(x - 0.27, [r["frozen_cnn"] for r in m4], 0.26, yerr=[r["frozen_cnn_sd"] for r in m4], color=C[3], label="frozen CNN (M2 models)",
           error_kw=dict(ecolor=INK2, lw=1))
    ax.bar(x, [r["adaptive_cnn"] for r in m4], 0.26, yerr=[r["adaptive_cnn_sd"] for r in m4], color=C[1], hatch="//", edgecolor="white",
           label="adaptive CNN", error_kw=dict(ecolor=INK2, lw=1))
    ax.bar(x + 0.27, [r["adaptive_rf"] for r in m4], 0.26, color=C[0], label="adaptive RF")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['kind']}\n{r['condition'].replace('_medium_uniform', '').replace('_', ' ')}" for r in m4], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("macro-F1", fontsize=8, color=INK2)
    ax.set_title("(a) M4 fixed schemes, within-session TEST (mean ± sd, 5 model seeds)", fontsize=8.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    ax = axes[1]
    style(ax)
    x = np.arange(len(arf))
    ax.bar(x - 0.18, [r["unshaped_rf"] for r in arf], 0.34, color=C[3], label="unshaped (frozen-type) RF")
    ax.bar(x + 0.18, [r["adaptive_rf"] for r in arf], 0.34, color=C[0], hatch="//", edgecolor="white", label="adaptive RF")
    for i, r in enumerate(arf):
        ax.text(i + 0.18, r["adaptive_rf"] + 0.01, f"{r['adaptive_rf']:.3f}", ha="center", fontsize=6, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([r["policy"] for r in arf], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_title("(b) CC-PPO policies, VALIDATION event windows,\n generous/privacy-first (mean of 3 replicates)", fontsize=8.5,
                 color=INK, loc="left")
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_frozen_vs_adaptive.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------- F6 LLM context
def fig_llm():
    m = load("llm_cc_ppo_v2/20261129_v2_ctx/metrics.json")
    arms = [("E1_existing_llm_pca8", "E1 existing\nLLM PCA-8"), ("E2_existing_llm_384", "E2 existing\nLLM 384-d"),
            ("E3_grounded_raw_384", "E3 grounded\nraw"), ("E4_grounded_validated_fallback_384", "E4 grounded\n+validator"),
            ("E4T_template_only_384", "E4-T template\n(no LLM)*"), ("E6_structured_7", "E6 structured\n7-d*")]
    vals = [m["representation"][a]["heldout_seed_identification"]["accuracy"] for a, _ in arms]
    rel = m["reliability_grounded"]
    DATA["fig6_llm"] = {"heldout_identification": dict(zip([a for a, _ in arms], vals)), "n_items": 90, "chance": 1 / 9,
                        "gate_threshold": 0.9, "rates_by_category_sampled": rel["rates_by_category_sampled"],
                        "fallback_rate_sampled": rel["fallback_rate_sampled"], "n_sampled": rel["n_sampled"],
                        "source": "llm_cc_ppo_v2/20261129_v2_ctx/metrics.json"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), dpi=200, gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    style(ax)
    x = np.arange(len(vals))
    cols = [C[0]] * 4 + ["#b8c4d0"] * 2
    ax.bar(x, vals, 0.6, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=6.5, color=INK)
    ax.axhline(0.9, color=C[1], lw=1, ls="--")
    ax.text(len(vals) - 0.5, 0.91, "S2 gate 0.9", fontsize=6.5, color=C[1], ha="right", va="bottom")
    ax.axhline(1 / 9, color=INK2, lw=1, ls=":")
    ax.text(len(vals) - 0.5, 1 / 9 + 0.01, "chance 0.111", fontsize=6.5, color=INK2, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in arms], fontsize=6.5)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("held-out paraphrase identification\n(nearest centroid, 90 items)", fontsize=7.5, color=INK2)
    ax.set_title("(a) Profile identification from context (* one fixed vector per profile: trivial)", fontsize=8, color=INK, loc="left")
    ax = axes[1]
    style(ax)
    cats = ["MALFORMED", "TRUNCATED", "UNSUPPORTED_NUMBER", "UNSUPPORTED_DETAIL", "LATENCY_MISSTATEMENT", "CONTRADICTION", "MISSING"]
    r = [rel["rates_by_category_sampled"][c] for c in cats]
    y = np.arange(len(cats))[::-1]
    ax.barh(y, r, 0.6, color=C[0])
    for yi, v in zip(y, r):
        ax.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([c.lower().replace("_", " ") for c in cats], fontsize=6.5)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"share of {rel['n_sampled']} grounded outputs flagged (fallback rate {rel['fallback_rate_sampled']:.3f})",
                  fontsize=7, color=INK2)
    ax.set_title("(b) Validator flags on grounded TinyLlama outputs", fontsize=8, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_llm_context.png")
    plt.close(fig)


def copy_existing():
    pairs = {"fig4a_cc_paired_differences.png": RES / "cc_ppo/20261127_cc_stage2/plots/fig_cc_paired_differences.png",
             "fig4b_cc_spending_by_profile.png": RES / "cc_ppo/20261127_cc_stage2/plots/fig_cc_spending_by_profile.png",
             "fig5_overhead_vs_adaptive_rf.png": RES / "cc_adaptive_rf/20261129_arf_full/plots/fig_arf_privacy_vs_overhead.png"}
    for dst, src in pairs.items():
        shutil.copyfile(src, OUT / dst)
    DATA["copied_figures"] = {k: str(v.relative_to(REPO)) for k, v in pairs.items()}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_architecture()
    fig_baselines()
    fig_frozen_adaptive()
    fig_llm()
    copy_existing()
    (OUT / "figure_data.json").write_text(json.dumps(DATA, indent=1), encoding="utf-8")
    print(sorted(p.name for p in OUT.iterdir()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
