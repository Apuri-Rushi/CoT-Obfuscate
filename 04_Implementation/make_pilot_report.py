"""Plots and tables for the Gate 4 PPO pilot (formatting of stored results only; no training).

    .venv/Scripts/python.exe 04_Implementation/make_pilot_report.py --run-id <pilot run id>

Writes ``<run>/plots/*.png`` and ``<run>/tables.md`` (refuses to overwrite either).
Colours: dataviz reference palette, categorical slots in fixed order; grey for "none".
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "05_Experiments/results/ppo_shaping"
ACT = ("none", "pad_low", "pad_medium", "jitter_low", "jitter_medium", "dummy_low", "dummy_medium", "combined_low")
FAM = {"none": ("none",), "padding": ("pad_low", "pad_medium"), "jitter": ("jitter_low", "jitter_medium"),
       "dummy": ("dummy_low", "dummy_medium"), "combined": ("combined_low",)}
FAM_COL = {"none": "#8a8a8a", "padding": "#257de0", "jitter": "#f47230", "dummy": "#00b894", "combined": "#f2a600"}
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
COMP = ("privacy", "budget", "waste", "latency", "violation")


def fam(freq: dict) -> dict:
    return {f: sum(freq[a] for a in acts) for f, acts in FAM.items()}


def read_progress(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh)]
    return [r for r in rows if r.get("train/approx_kl")]


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def m(s, nd=4, scale=1.0):
    if s is None or s.get("mean") is None:
        return "—"
    v = s["mean"] * scale
    return f"{v:.{nd}f}" if s.get("sd") is None else f"{v:.{nd}f} ± {s['sd'] * scale:.{nd}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args(argv)
    rd = ROOT / a.run_id
    pdir, tab = rd / "plots", rd / "tables.md"
    if pdir.exists() or tab.exists():
        raise FileExistsError("report outputs exist")
    P = json.loads((rd / "pilot_summary.json").read_text(encoding="utf-8"))
    meta = json.loads((rd / "run_meta.json").read_text(encoding="utf-8"))
    b = float(meta["pilot_config"]["budget_fraction"])
    rounds = P["rounds"]
    K = [r["round"] for r in rounds]
    train = {k: json.loads((rd / f"round_{k}" / "training_episodes.json").read_text(encoding="utf-8")) for k in K}
    prog = {k: read_progress(rd / f"round_{k}" / "sb3" / "progress.csv") for k in K}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    pdir.mkdir()
    bounds = [max(e["timesteps"] for e in train[k]) for k in K]

    def round_lines(ax):
        for i, x in enumerate(bounds[:-1]):
            ax.axvline(x, color="#9c9c9c", lw=1, ls="--")
            ax.text(x, ax.get_ylim()[1], f" refit P{i + 1}", va="top", fontsize=7.5, color="#666666")

    # 1. reward curves (training episodes, stochastic policy)
    ts = np.arange(1, sum(len(train[k]) for k in K) + 1)          # episode index (training order)
    ep_bounds = np.cumsum([len(train[k]) for k in K])
    ret = np.array([e["return"] for k in K for e in train[k]])
    comp = {c: np.array([e["components"][c] for k in K for e in train[k]]) for c in COMP}
    w = 8

    def roll(v):
        return np.array([v[max(0, i - w + 1):i + 1].mean() for i in range(len(v))])
    def ep_lines(ax):
        for i, x in enumerate(ep_bounds[:-1]):
            ax.axvline(x + 0.5, color="#9c9c9c", lw=1, ls="--")
            ax.text(x + 0.5, ax.get_ylim()[1], f" refit P{i + 1}", va="top", fontsize=7.5, color="#666666")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ax.plot(ts, ret, "o", color=S1, alpha=0.3, ms=3.5, mec="none")
    ax.plot(ts, roll(ret), color=S1, lw=2, label=f"rolling mean ({w} episodes)")
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_title("Training episode return (stochastic policy, b = %.2f)" % b, fontsize=9.5)
    ax.set_xlabel("training episode (8 parallel environments; 1,800 steps each)")
    ax.set_ylabel("episode return")
    ep_lines(ax)
    ax.legend(frameon=False, loc="lower right")
    ax = axes[1]
    ax.plot(ts, roll(comp["privacy"]), color=S1, lw=2, label="privacy")
    ax.plot(ts, roll(comp["budget"]), color=S2, lw=2, label="budget")
    ax.plot(ts, roll(comp["waste"] + comp["latency"] + comp["violation"]), color=S3, lw=2, label="waste + latency + violation")
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_title(f"Reward components (rolling mean, {w} episodes)", fontsize=9.5)
    ax.set_xlabel("training episode")
    ep_lines(ax)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(pdir / "reward_curves.png", dpi=150)
    plt.close(fig)

    # 2. PPO diagnostics
    keys = [("entropy", "train/entropy_loss", -1.0), ("approx. KL", "train/approx_kl", 1.0),
            ("explained variance", "train/explained_variance", 1.0), ("value loss", "train/value_loss", 1.0),
            ("policy-gradient loss", "train/policy_gradient_loss", 1.0), ("clip fraction", "train/clip_fraction", 1.0)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6))
    for ax, (name, col, sgn) in zip(axes.flat, keys):
        x = [fl(r["time/total_timesteps"]) for k in K for r in prog[k]]
        y = [sgn * fl(r[col]) for k in K for r in prog[k]]
        ax.plot(x, y, "-o", color=S1, lw=1.6, ms=4)
        ax.set_title(name, fontsize=9.5)
        ax.set_xlabel("environment steps")
        round_lines(ax)
    if keys:
        axes.flat[0].axhline(np.log(8), color="#9c9c9c", lw=1, ls=":")
        axes.flat[0].text(axes.flat[0].get_xlim()[0], np.log(8), " uniform (ln 8)", va="bottom", fontsize=7.5, color="#666666")
    fig.suptitle("PPO update diagnostics (one point per update)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(pdir / "ppo_diagnostics.png", dpi=150)
    plt.close(fig)

    # 3. action-family shares
    bars = []
    for r in rounds:
        k = r["round"]
        bars.append((f"R{k} training", fam(r["training_action_frequency"])))
        bars.append((f"R{k} eval (stochastic)", fam(r["eval_before_refit"][f"ppo_r{k}_sto|{b}"]["action_frequency"])))
        bars.append((f"R{k} eval (argmax)", fam(r["eval_before_refit"][f"ppo_r{k}_det|{b}"]["action_frequency"])))
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(bars) + 1.4))
    y = np.arange(len(bars))[::-1]
    left = np.zeros(len(bars))
    for f in FAM:
        v = np.array([s[f] for _, s in bars])
        ax.barh(y, v, left=left, color=FAM_COL[f], edgecolor="white", linewidth=2, label=f, height=0.7)
        for yi, li, vi in zip(y, left, v):
            if vi >= 0.06:
                ax.text(li + vi / 2, yi, f"{100 * vi:.0f}%", ha="center", va="center", fontsize=7.5,
                        color="white" if f in ("padding", "none") else "#191919")
        left += v
    ax.set_yticks(y, [n for n, _ in bars])
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of decisions")
    ax.grid(False)
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("Action-family shares per round (training = stochastic policy; eval = 64 fixed segments)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(pdir / "action_shares.png", dpi=150)
    plt.close(fig)

    # 4. proxy refit: privacy before / after and held-out accuracy on policy-shaped traffic
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    pols = [("PPO (stochastic)", "ppo_r{k}_sto"), ("PPO (argmax)", "ppo_r{k}_det"), ("marginal-matched", "marginal_matched_r{k}"),
            ("budget-aware heuristic", "budget_aware_heuristic")]
    xs = np.arange(len(K))
    width = 0.2
    for j, (lab, tmpl) in enumerate(pols):
        bef = [r["eval_before_refit"][f"{tmpl.format(k=r['round'])}|{b}"]["components"]["privacy"]["mean"] for r in rounds]
        aft = [r["eval_after_refit"][f"{tmpl.format(k=r['round'])}|{b}"]["components"]["privacy"]["mean"] for r in rounds]
        col = [S1, S2, S3, "#f2a600"][j]
        ax.bar(xs + (j - 1.5) * width, bef, width * 0.95, color=col, alpha=0.45, edgecolor="white")
        ax.bar(xs + (j - 1.5) * width, aft, width * 0.55, color=col, label=lab, edgecolor="white")
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xticks(xs, [f"round {k}" for k in K])
    ax.set_ylabel("privacy term (mean per episode)")
    ax.set_title("Privacy vs proxy: before refit (wide, light) and after refit (narrow, solid)", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    for j, kind in enumerate(("event", "background")):
        bef = [r["proxy"]["on_policy_shaped"]["before"][kind]["accuracy"] for r in rounds]
        aft = [r["proxy"]["on_policy_shaped"]["after"][kind]["accuracy"] for r in rounds]
        col = [S1, S2][j]
        ax.plot(xs, bef, "--o", color=col, lw=1.5, label=f"{kind}: P(k-1)")
        ax.plot(xs, aft, "-o", color=col, lw=2, label=f"{kind}: P(k) refit")
    ax.set_xticks(xs, [f"round {k}" for k in K])
    ax.set_ylabel("held-out accuracy on policy-shaped windows")
    ax.set_title("Proxy accuracy on independently shaped policy traffic", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(pdir / "proxy_refit.png", dpi=150)
    plt.close(fig)

    # 5. actions by traffic activity (stochastic policy, evaluation episodes)
    fig, axes = plt.subplots(1, len(K), figsize=(4.0 * len(K) + 1.5, 3.6), squeeze=False, sharey=True)
    for ax, r in zip(axes[0], rounds):
        k = r["round"]
        act = r["activity"][f"ppo_r{k}_sto"]
        bins = list(act)
        left = np.zeros(len(bins))
        y = np.arange(len(bins))[::-1]
        for f in FAM:
            v = np.array([fam(act[bn]["actions"])[f] for bn in bins])
            ax.barh(y, v, left=left, color=FAM_COL[f], edgecolor="white", linewidth=2, height=0.7, label=f)
            left += v
        ax.set_yticks(y, [f"{bn} pkts / 10 s\n(n={act[bn]['steps']})" for bn in bins])
        ax.set_xlim(0, 1)
        ax.grid(False)
        ax.set_title(f"Round {k}", fontsize=9.5)
        ax.set_xlabel("share of decisions")
    h, l_ = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Stochastic policy: action families by real packets in the previous 10 s (64 evaluation segments)",
                 y=0.9, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(pdir / "actions_by_activity.png", dpi=150)
    plt.close(fig)

    # ---------------- tables
    L = [f"# Gate 4 pilot tables — run `{a.run_id}`", "",
         f"Budget b = {b} × B_ref; PPO seed {meta['pilot_config']['ppo']['seed']}; "
         f"{meta['pilot_config']['timesteps_per_round']} steps per round; evaluation on {len(meta['episodes'])} fixed "
         "1,800 s training segments; mean ± sample sd over episodes.", "",
         f"Stop: {P.get('stop')}. Reproducibility: {json.dumps(P.get('reproducibility'))}. "
         f"Normaliser identical to Gate 3 re-validation: {P.get('normaliser_matches_gate3_reval')}.", ""]
    L += ["## 1. Training (stochastic policy, training episodes of the round)", "",
          "| Round | Steps (total) | Episodes | Return | Last-quarter return | Privacy | Budget | Waste |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rounds:
        t = r["training"]
        L.append(f"| {r['round']} | {r['timesteps_total']} | {r['training_episodes']} | {m(t['return'])} | "
                 f"{m(t['last_quarter_return'])} | {m(t['components']['privacy'])} | {m(t['components']['budget'])} | "
                 f"{m(t['components']['waste'])} |")
    L += ["", "## 2. PPO update diagnostics (last update of each round)", "",
          "| Round | Entropy | Approx. KL | Explained variance | Value loss | Policy-gradient loss | Clip fraction |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for k in K:
        if not prog[k]:
            L.append(f"| {k} | — | — | — | — | — | — |")
            continue
        z = prog[k][-1]
        L.append(f"| {k} | {-fl(z['train/entropy_loss']):.4f} | {fl(z['train/approx_kl']):.5f} | "
                 f"{fl(z['train/explained_variance']):.3f} | {fl(z['train/value_loss']):.5f} | "
                 f"{fl(z['train/policy_gradient_loss']):.5f} | {fl(z['train/clip_fraction']):.4f} |")
    L += ["", f"(uniform policy entropy = ln 8 = {np.log(8):.4f})", ""]
    for phase in ("eval_before_refit", "eval_after_refit"):
        L += [f"## 3{'a' if phase.endswith('before_refit') else 'b'}. Evaluation {'against P(k-1)' if 'before' in phase else 'against the refitted P(k)'}", "",
              "| Round | Policy | Return | Privacy | Budget | Waste | Latency | Added B/s | Byte ovh (per-episode mean) | "
              "Over budget (s) | Mean excess | Violations |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rounds:
            for key, d in r[phase].items():
                L.append(f"| {r['round']} | {key.split('|')[0]} | {m(d['return'])} | {m(d['components']['privacy'])} | "
                         f"{m(d['components']['budget'])} | {m(d['components']['waste'])} | {m(d['components']['latency'])} | "
                         f"{m(d['added_bytes_per_s'], 1)} | {m(d['byte_overhead_ratio'], 1, 100)} % | "
                         f"{m(d['budget_violation_duration_s'], 1)} | {m(d['mean_excess_fraction'], 4)} | {d['violations']['max']:.0f} |")
        L.append("")
    L += ["## 4. Action frequencies (evaluation vs P(k-1))", "", "| Round | Policy | " + " | ".join(ACT) + " |",
          "|---|---|" + "---:|" * len(ACT)]
    for r in rounds:
        k = r["round"]
        L.append(f"| {k} | training (stochastic) | " + " | ".join(f"{r['training_action_frequency'][x]:.3f}" for x in ACT) + " |")
        for key, d in r["eval_before_refit"].items():
            if key.startswith("ppo_"):
                L.append(f"| {k} | {key.split('|')[0]} | " + " | ".join(f"{d['action_frequency'][x]:.3f}" for x in ACT) + " |")
    L += ["", "## 5. Actions by recent traffic activity (stochastic policy, evaluation vs P(k-1); family shares)", "",
          "| Round | real pkts in last 10 s | steps | " + " | ".join(FAM) + " |", "|---|---|---:|" + "---:|" * len(FAM)]
    for r in rounds:
        act = r["activity"][f"ppo_r{r['round']}_sto"]
        for bn, v in act.items():
            fs = fam(v["actions"])
            L.append(f"| {r['round']} | {bn} | {v['steps']} | " + " | ".join(f"{fs[f]:.3f}" for f in FAM) + " |")
    L += ["", "## 6. Proxy before / after refit (held-out folds; policy-shaped traffic with an independent seed)", "",
          "| Round | Windows | Event acc / mF1 before | after | Background acc / mF1 before | after | mean p_true ev before → after |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for r in rounds:
        for w_ in ("on_policy_shaped", "on_unshaped"):
            x = r["proxy"][w_]
            L.append(f"| {r['round']} | {w_.replace('on_', '')} | {x['before']['event']['accuracy']:.3f} / {x['before']['event']['macro_f1']:.3f} | "
                     f"{x['after']['event']['accuracy']:.3f} / {x['after']['event']['macro_f1']:.3f} | "
                     f"{x['before']['background']['accuracy']:.3f} / {x['before']['background']['macro_f1']:.3f} | "
                     f"{x['after']['background']['accuracy']:.3f} / {x['after']['background']['macro_f1']:.3f} | "
                     f"{x['before']['event']['mean_p_true']:.3f} → {x['after']['event']['mean_p_true']:.3f} |")
    L += ["", "## 7. Training / evaluation mismatch (continuous − episode, same 64 segments; flags vs Gate 3 noise range)", "",
          "| Round | Policy | privacy diff (± SE) | episode privacy | budget-use diff | over-budget share diff | flagged |",
          "|---|---|---:|---:|---:|---:|---|"]
    for r in rounds:
        for name, f_ in r["mismatch"].items():
            if not isinstance(f_, dict):
                continue
            L.append(f"| {r['round']} | {name} | {f_['privacy_diff']:+.4f} ± {f_['privacy_se']:.4f} | {f_['episode_privacy']:.4f} | "
                     f"{f_['budget_use_diff']:+.3f} | {f_['over_budget_share_diff']:+.3f} | {f_['any']} |")
    L += ["", "## 8. Stop checks", ""]
    for r in rounds:
        L.append(f"* Round {r['round']}: {json.dumps(r['stop_checks'])}; reasons: {r['stop_reasons'] or 'none'}")
    L += ["", f"Timing: {json.dumps({k: round(v) if isinstance(v, (int, float)) else v for k, v in P['timing'].items()})}; "
          + "; ".join(f"round {r['round']}: train {r['timing_train_s']:.0f} s, eval {r['timing_eval_before_s']:.0f} s, "
                      f"refit {r['timing_refit_s']:.0f} s, re-eval {r['timing_eval_after_s']:.0f} s" for r in rounds)]
    tab.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(tab)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
