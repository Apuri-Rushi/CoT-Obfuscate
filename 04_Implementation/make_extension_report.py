"""Plots and tables for the Gate 4 extension, combined with the pilot rounds (formatting of stored results only).

    .venv/Scripts/python.exe 04_Implementation/make_extension_report.py --run-id <ext id> --pilot <pilot id> \
        --diagnostic <diagnostic id>

Writes ``<ext run>/plots/*.png`` and ``<ext run>/tables.md`` (refuses to overwrite).
Stochastic (primary) and argmax (secondary) results are always reported in separate rows / panels.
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
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
COMP = ("privacy", "budget", "waste", "latency", "violation")


def fam(freq):
    return {f: sum(freq[a] for a in acts) for f, acts in FAM.items()}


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


def pdiff(p, nd=4):
    return f"{p['mean']:+.{nd}f} ± {p['se']:.{nd}f}"


def paired_from(run_dir: Path, k: int, phase: str) -> dict:
    from scipy import stats
    ev = json.loads((run_dir / f"round_{k}" / f"eval_{phase}.json").read_text(encoding="utf-8"))
    by = {r["policy"]: np.array([e["return"] for e in r["episodes"]]) for r in ev}
    out = {}
    for mode in ("sto", "det"):
        a = by[f"ppo_r{k}_{mode}"]
        out[mode] = {}
        for o in (f"marginal_matched_r{k}", "uniform_random", "budget_aware_heuristic", "no_shaping"):
            if o in by:
                d = a - by[o]
                se = d.std(ddof=1) / np.sqrt(len(d))
                out[mode]["marginal" if o.startswith("marginal") else o] = {
                    "mean": float(d.mean()), "se": float(se),
                    "ci": [float(d.mean() - stats.t.ppf(0.975, len(d) - 1) * se), float(d.mean() + stats.t.ppf(0.975, len(d) - 1) * se)]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--diagnostic", required=True)
    a = ap.parse_args(argv)
    rd, pd_, dd = ROOT / a.run_id, ROOT / a.pilot, ROOT / a.diagnostic
    pdir, tab = rd / "plots", rd / "tables.md"
    if pdir.exists() or tab.exists():
        raise FileExistsError("report outputs exist")
    E = json.loads((rd / "extension_summary.json").read_text(encoding="utf-8"))
    P = json.loads((pd_ / "pilot_summary.json").read_text(encoding="utf-8"))
    meta = json.loads((rd / "run_meta.json").read_text(encoding="utf-8"))
    V = json.loads((rd / "validation_selection.json").read_text(encoding="utf-8")) if (rd / "validation_selection.json").exists() else None
    Dg = json.loads((dd / "diagnostic.json").read_text(encoding="utf-8"))
    b = float(meta["pilot_config"]["budget_fraction"])
    rounds = [(r, pd_) for r in P["rounds"]] + [(r, rd) for r in E["rounds"] if "eval_after_refit" in r]
    K = [r["round"] for r, _ in rounds]

    def rdir(k):
        return dict((r["round"], d) for r, d in rounds)[k]
    train = {k: json.loads((rdir(k) / f"round_{k}" / "training_episodes.json").read_text(encoding="utf-8")) for k in K}
    prog = {}
    for k in K:
        with (rdir(k) / f"round_{k}" / "sb3" / "progress.csv").open(encoding="utf-8") as fh:
            prog[k] = [x for x in csv.DictReader(fh) if x.get("train/approx_kl")]
    pairs = {k: {ph: paired_from(rdir(k), k, ph) for ph in ("before_refit", "after_refit")} for k in K}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    pdir.mkdir()
    # 1. training curves over all rounds (episode index), rolling mean of return and components
    ret = np.array([e["return"] for k in K for e in train[k]])
    comp = {c: np.array([e["components"][c] for k in K for e in train[k]]) for c in COMP}
    bounds = np.cumsum([len(train[k]) for k in K])
    x = np.arange(1, len(ret) + 1)
    w = 25

    def roll(v):
        c = np.cumsum(np.insert(v, 0, 0.0))
        return np.array([(c[i + 1] - c[max(0, i + 1 - w)]) / (i + 1 - max(0, i + 1 - w)) for i in range(len(v))])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    for ax in axes:
        for i, bx in enumerate(bounds[:-1]):
            ax.axvline(bx + 0.5, color="#9c9c9c", lw=1, ls="--" if i != 2 else "-")
        ax.axhline(0, color="#666666", lw=0.8)
    axes[0].plot(x, ret, "o", color=S1, alpha=0.18, ms=2.5, mec="none")
    axes[0].plot(x, roll(ret), color=S1, lw=2, label=f"rolling mean ({w} episodes)")
    axes[0].set_title("Training episode return, rounds 1-6 (stochastic policy; solid line = start of extension)", fontsize=9.5)
    axes[0].set_xlabel("training episode (1,800 steps each)")
    axes[0].set_ylabel("episode return")
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].plot(x, roll(comp["privacy"]), color=S1, lw=2, label="privacy")
    axes[1].plot(x, roll(comp["budget"]), color=S2, lw=2, label="budget")
    axes[1].plot(x, roll(comp["waste"] + comp["latency"] + comp["violation"]), color=S3, lw=2, label="waste + latency + violation")
    axes[1].set_title(f"Reward components (rolling mean, {w} episodes)", fontsize=9.5)
    axes[1].set_xlabel("training episode")
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(pdir / "reward_curves.png", dpi=150)
    plt.close(fig)

    # 2. PPO diagnostics across rounds
    keys = [("entropy", "train/entropy_loss", -1.0), ("approx. KL", "train/approx_kl", 1.0),
            ("explained variance", "train/explained_variance", 1.0), ("value loss", "train/value_loss", 1.0),
            ("policy-gradient loss", "train/policy_gradient_loss", 1.0), ("clip fraction", "train/clip_fraction", 1.0)]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 5.6))
    for ax, (name, col, sgn) in zip(axes.flat, keys):
        xs = [fl(r_["time/total_timesteps"]) for k in K for r_ in prog[k]]
        ys = [sgn * fl(r_[col]) for k in K for r_ in prog[k]]
        ax.plot(xs, ys, "-", color=S1, lw=1.4)
        ax.set_title(name, fontsize=9.5)
        ax.set_xlabel("environment steps")
    axes.flat[0].axhline(np.log(8), color="#9c9c9c", lw=1, ls=":")
    fig.suptitle("PPO update diagnostics, rounds 1-6", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(pdir / "ppo_diagnostics.png", dpi=150)
    plt.close(fig)

    # 3. paired comparisons per checkpoint (stochastic primary; argmax secondary panel)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=False)
    others = [("marginal", "vs marginal-matched", S1), ("uniform_random", "vs uniform random", S2),
              ("budget_aware_heuristic", "vs budget-aware heuristic", S4)]
    for ax, mode, ttl in ((axes[0], "sto", "PPO stochastic (primary)"), (axes[1], "det", "PPO argmax (secondary)")):
        for j, (o, lab, col) in enumerate(others):
            mu = [pairs[k]["after_refit"][mode][o]["mean"] for k in K]
            se = [pairs[k]["after_refit"][mode][o]["se"] for k in K]
            ax.errorbar(np.array(K) + (j - 1) * 0.12, mu, yerr=1.96 * np.array(se), fmt="o-", color=col, ms=6, mec="white",
                        mew=1.2, lw=1.5, capsize=0, label=lab)
        ax.axhline(0, color="#666666", lw=0.8)
        ax.set_xticks(K)
        ax.set_xlabel("checkpoint (round)")
        ax.set_ylabel("paired return difference (± 1.96 SE)")
        ax.set_title(f"{ttl}, against the refitted proxy P(k)", fontsize=9.5)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(pdir / "paired_comparisons.png", dpi=150)
    plt.close(fig)

    # 4. action families per round (training, stochastic eval, argmax eval)
    bars = []
    for r, _ in rounds:
        k = r["round"]
        bars.append((f"R{k} stochastic eval", fam(r["eval_before_refit"][f"ppo_r{k}_sto|{b}"]["action_frequency"])))
        bars.append((f"R{k} argmax eval", fam(r["eval_before_refit"][f"ppo_r{k}_det|{b}"]["action_frequency"])))
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(bars) + 1.6))
    y = np.arange(len(bars))[::-1]
    left = np.zeros(len(bars))
    for f in FAM:
        v = np.array([s_[f] for _, s_ in bars])
        ax.barh(y, v, left=left, color=FAM_COL[f], edgecolor="white", linewidth=2, label=f, height=0.7)
        for yi, li, vi in zip(y, left, v):
            if vi >= 0.07:
                ax.text(li + vi / 2, yi, f"{100 * vi:.0f}%", ha="center", va="center", fontsize=7.5,
                        color="white" if f in ("padding", "none") else "#191919")
        left += v
    ax.set_yticks(y, [n for n, _ in bars])
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of decisions (64 evaluation segments, against P(k-1))")
    ax.grid(False)
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.set_title("Action-family shares per checkpoint (stochastic and argmax reported separately)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(pdir / "action_shares.png", dpi=150)
    plt.close(fig)

    # 5. activity dependence (stochastic) for the extension rounds
    ext = [r for r, d in rounds if d == rd]
    if ext:
        fig, axes = plt.subplots(1, len(ext), figsize=(4.0 * len(ext) + 1.5, 3.6), squeeze=False, sharey=True)
        for ax, r in zip(axes[0], ext):
            act = r["activity"][f"ppo_r{r['round']}_sto"]
            bins = list(act)
            yy = np.arange(len(bins))[::-1]
            left = np.zeros(len(bins))
            for f in FAM:
                v = np.array([fam(act[bn]["actions"])[f] for bn in bins])
                ax.barh(yy, v, left=left, color=FAM_COL[f], edgecolor="white", linewidth=2, height=0.7, label=f)
                left += v
            ax.set_yticks(yy, [f"{bn} pkts / 10 s" for bn in bins])
            ax.set_xlim(0, 1)
            ax.grid(False)
            ax.set_title(f"Round {r['round']}", fontsize=9.5)
            ax.set_xlabel("share of decisions")
        h, l_ = axes[0][0].get_legend_handles_labels()
        fig.legend(h, l_, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.995))
        fig.suptitle("Stochastic policy: action families by real packets in the previous 10 s", y=0.9, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.84))
        fig.savefig(pdir / "actions_by_activity.png", dpi=150)
        plt.close(fig)

    # 6. validation selection
    if V:
        ks = sorted(int(k) for k in V["per_checkpoint"])
        pc = {int(k): v for k, v in V["per_checkpoint"].items()}
        fig, ax = plt.subplots(figsize=(7.5, 4))
        mu = [pc[k]["delta_R_context"]["mean"] for k in ks]
        lo = [pc[k]["delta_R_context"]["mean"] - pc[k]["delta_R_context"]["ci"][0] for k in ks]
        hi = [pc[k]["delta_R_context"]["ci"][1] - pc[k]["delta_R_context"]["mean"] for k in ks]
        cols = [S1 if pc[k]["eligible"] else "#8a8a8a" for k in ks]
        for k_, m_, l_, h_, c_ in zip(ks, mu, lo, hi, cols):
            ax.errorbar(k_, m_, yerr=[[l_], [h_]], fmt="o", color=c_, ms=8, mec="white", mew=1.5, capsize=0, lw=1.6)
        ax.axhline(0, color="#666666", lw=0.8)
        if V.get("selected") is not None:
            ax.annotate("selected", (V["selected"], pc[V["selected"]]["delta_R_context"]["mean"]), xytext=(8, 8),
                        textcoords="offset points", fontsize=8)
        ax.set_xticks(ks)
        ax.set_xlabel("checkpoint (round)")
        ax.set_ylabel("ΔR_context (PPO − marginal-matched), 95 % CI")
        ax.set_title(f"Validation checkpoint selection (frozen proxy {V.get('frozen_proxy', '')}; grey = ineligible)", fontsize=9.5)
        fig.tight_layout()
        fig.savefig(pdir / "validation_selection.png", dpi=150)
        plt.close(fig)

    # ---------------- tables
    L = [f"# Gate 4 extension tables — run `{a.run_id}` (pilot `{a.pilot}`, diagnostic `{a.diagnostic}`)", "",
         f"b = {b} × B_ref; seed {meta['extension_config']['resume_seed']}; extension rounds "
         f"{meta['extension_config']['rounds']} × {meta['extension_config']['timesteps_per_round']} steps; evaluation "
         f"on {len(meta['episodes'])} fixed 1,800 s training segments. Stochastic = primary, argmax = secondary.", "",
         f"Stop: {E.get('stop')}. Integrity: {json.dumps(E.get('integrity'))}. Resumed at {E.get('resume_num_timesteps')} steps.", ""]
    L += ["## 1. Training per round", "", "| Round | Steps (total) | Episodes | Return | Last-quarter return | Privacy | Budget | Entropy (last update) | Explained var. | Approx. KL |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r, _ in rounds:
        k = r["round"]
        z = prog[k][-1] if prog[k] else {}
        t = r["training"]
        L.append(f"| {k} | {r['timesteps_total']} | {r['training_episodes']} | {m(t['return'])} | {m(t['last_quarter_return'])} | "
                 f"{m(t['components']['privacy'])} | {m(t['components']['budget'])} | {-fl(z.get('train/entropy_loss')):.4f} | "
                 f"{fl(z.get('train/explained_variance')):.3f} | {fl(z.get('train/approx_kl')):.5f} |")
    for phase, ttl in (("before_refit", "against P(k−1)"), ("after_refit", "against the refitted P(k)")):
        L += ["", f"## 2. Paired comparisons {ttl} (64 segments; mean ± SE)", "",
              "| Round | Mode | − marginal-matched | − uniform random | − heuristic | − no shaping |", "|---|---|---:|---:|---:|---:|"]
        for k in K:
            for mode, lab in (("sto", "stochastic"), ("det", "argmax")):
                q = pairs[k][phase][mode]
                L.append(f"| {k} | {lab} | {pdiff(q['marginal'])} | {pdiff(q['uniform_random'])} | "
                         f"{pdiff(q['budget_aware_heuristic'])} | {pdiff(q['no_shaping']) if 'no_shaping' in q else '—'} |")
    L += ["", "## 3. Evaluation against P(k−1): return, components, overhead, budget, latency", "",
          "| Round | Policy | Return | Privacy | Budget | Added B/s | Padding B / ep. | Dummy B / ep. | Over budget (s, max) | "
          "Mean added latency (ms) | Latency violations |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r, _ in rounds:
        for key, d in r["eval_before_refit"].items():
            pb = m(d.get("padding_bytes"), 0) if d.get("padding_bytes") else "—"
            db = m(d.get("dummy_bytes"), 0) if d.get("dummy_bytes") else "—"
            L.append(f"| {r['round']} | {key.split('|')[0]} | {m(d['return'])} | {m(d['components']['privacy'])} | "
                     f"{m(d['components']['budget'])} | {m(d['added_bytes_per_s'], 1)} | {pb} | {db} | "
                     f"{d['budget_violation_duration_s']['max']:.0f} | {1000 * d['latency_mean_s']['mean']:.2f} | {d['violations']['max']:.0f} |")
    L += ["", "## 4. Action frequencies (evaluation against P(k−1))", "", "| Round | Mode | " + " | ".join(ACT) + " |",
          "|---|---|" + "---:|" * len(ACT)]
    for r, _ in rounds:
        k = r["round"]
        for mode in ("sto", "det"):
            f_ = r["eval_before_refit"][f"ppo_r{k}_{mode}|{b}"]["action_frequency"]
            L.append(f"| {k} | {'stochastic' if mode == 'sto' else 'argmax'} | " + " | ".join(f"{f_[x]:.3f}" for x in ACT) + " |")
    L += ["", "## 5. Actions by recent activity (stochastic, family shares)", "",
          "| Round | real pkts in last 10 s | steps | " + " | ".join(FAM) + " |", "|---|---|---:|" + "---:|" * len(FAM)]
    for r, _ in rounds:
        act = r["activity"][f"ppo_r{r['round']}_sto"]
        for bn, v in act.items():
            fs = fam(v["actions"])
            L.append(f"| {r['round']} | {bn} | {v['steps']} | " + " | ".join(f"{fs[f]:.3f}" for f in FAM) + " |")
    L += ["", "## 6. Proxy before / after refit (held-out folds)", "",
          "| Round | Scored windows | event acc before → after | background acc before → after | mean p_true (event) before → after |",
          "|---|---|---:|---:|---:|"]
    for r, _ in rounds:
        for wk in [x for x in ("on_policy_shaped", "on_argmax_shaped", "on_unshaped") if x in r["proxy"]]:
            q = r["proxy"][wk]
            L.append(f"| {r['round']} | {wk.replace('on_', '')} | {q['before']['event']['accuracy']:.3f} → {q['after']['event']['accuracy']:.3f} | "
                     f"{q['before']['background']['accuracy']:.3f} → {q['after']['background']['accuracy']:.3f} | "
                     f"{q['before']['event']['mean_p_true']:.3f} → {q['after']['event']['mean_p_true']:.3f} |")
    L += ["", "## 7. Training / evaluation mismatch (continuous − episode; Gate 3 thresholds)", "",
          "| Round | Policy | privacy diff (± SE) | budget-use diff | over-budget share diff | flagged |", "|---|---|---:|---:|---:|---|"]
    for r, _ in rounds:
        for name, f_ in r["mismatch"].items():
            if isinstance(f_, dict):
                L.append(f"| {r['round']} | {name} | {f_['privacy_diff']:+.4f} ± {f_['privacy_se']:.4f} | {f_['budget_use_diff']:+.3f} | "
                         f"{f_['over_budget_share_diff']:+.3f} | {f_['any']} |")
    if V:
        L += ["", f"## 8. Validation checkpoint selection (frozen proxy {V.get('frozen_proxy', E.get('validation', {}).get('frozen_proxy'))}; "
              f"{len(V['episodes'])} validation segments)", "",
              "| Checkpoint | ΔR_context (stochastic − marginal) | 95 % CI | PPO stochastic return | eligible | over budget (s) | latency viol. | "
              "argmax − marginal (secondary) |", "|---|---:|---:|---:|---|---:|---:|---:|"]
        for k in sorted(int(x) for x in V["per_checkpoint"]):
            v = V["per_checkpoint"][str(k)] if str(k) in V["per_checkpoint"] else V["per_checkpoint"][k]
            dr = v["delta_R_context"]
            L.append(f"| {k} | {dr['mean']:+.4f} ± {dr['se']:.4f} | [{dr['ci'][0]:+.4f}, {dr['ci'][1]:+.4f}] | "
                     f"{v['ppo_stochastic_return']['mean']:.4f} | {v['eligible']} | {v['seconds_over_budget']:.0f} | "
                     f"{v['latency_violations']} | {pdiff(v['argmax_secondary']['delta_vs_marginal'])} |")
        L += ["", f"Selected: checkpoint {V['selected']}; CI excludes zero: {V['selected_ci_excludes_zero']}. Rule: {V['rule']}.",
              f"Validation-unseen check: {json.dumps(E.get('validation', {}).get('unseen_check'))}"]
    L += ["", "## 9. Reward signal-to-noise diagnostic (D48.4; pilot checkpoint, training data, read-only)", "",
          f"* Advantages ({Dg['advantages']['checkpoint']} vs {Dg['advantages']['proxy']}, {Dg['advantages']['steps']} steps): "
          f"mean {Dg['advantages']['mean']:.2e}, sd {Dg['advantages']['sd']:.2e}; largest per-action normalised mean "
          f"{Dg['advantages']['max_abs_per_action_normalised']:.3f} sd.",
          "* Per action (normalised mean advantage): " + ", ".join(f"{k} {v['mean_normalised_adv']:+.3f}" for k, v in Dg["advantages"]["per_action"].items()),
          f"* Value function: explained variance of λ-returns {Dg['value_function']['explained_variance_lambda_returns']:.3f}.",
          f"* Rewards: episode return {m(Dg['reward_variance']['episode_return'])}; per-window privacy contribution "
          f"{m(Dg['reward_variance']['window_privacy_contribution'])} ({100 * Dg['reward_variance']['window_privacy_contribution']['share_zero']:.0f} % zero, "
          f"{100 * Dg['reward_variance']['window_privacy_contribution']['share_negative']:.0f} % negative).",
          f"* Credit assignment: {100 * Dg['credit_assignment']['share_steps_with_privacy_reward']:.2f} % of steps carry a privacy reward; "
          f"{100 * Dg['credit_assignment']['share_decisions_inside_a_reward_window']:.1f} % of decisions lie inside a reward window; "
          f"mean delay to the window end {Dg['credit_assignment']['delay_to_window_end_s']['mean']:.1f} s (discount "
          f"{Dg['credit_assignment']['discount_at_mean_delay']:.3f}; at max delay {Dg['credit_assignment']['discount_at_max_delay']:.3f}).",
          "", "| Constant action | privacy vs P_0 | privacy vs P_3 | added B/s |", "|---|---:|---:|---:|"]
    for n in Dg["constant_actions"]["P_0"]:
        L.append(f"| {n} | {Dg['constant_actions']['P_0'][n]['privacy']['mean']:.4f} | {Dg['constant_actions']['P_3'][n]['privacy']['mean']:.4f} | "
                 f"{Dg['constant_actions']['P_3'][n]['added_bytes_per_s']['mean']:.1f} |")
    L += ["", "| Context rule (vs P_3) | return | its marginal-matched control | ΔR_context ± SE | 95 % CI |", "|---|---:|---:|---:|---:|"]
    for n, v in Dg["context_rules"].items():
        dr = v["delta_R_context"]
        L.append(f"| {n} | {v['return']:.4f} | {v['marginal_return']:.4f} | {dr['mean']:+.4f} ± {dr['se']:.4f} | "
                 f"[{dr['ci'][0]:+.4f}, {dr['ci'][1]:+.4f}] |")
    L += ["", "Minimal detectable paired effect (80 % power, 5 % two-sided) of the pilot PPO-vs-marginal comparison: "
          + ", ".join(f"{k} {v['mde_80pct_power']:.4f}" for k, v in Dg["detectability"].items()), ""]
    L += [f"Timing: {json.dumps({k: (round(v) if isinstance(v, (int, float)) else v) for k, v in E['timing'].items()})}"]
    tab.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(tab)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
