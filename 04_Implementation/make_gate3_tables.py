"""Markdown tables from a Gate 3 run (no computation beyond formatting).

    .venv/Scripts/python.exe 04_Implementation/make_gate3_tables.py --run-id <id>

Writes ``<results_root>/<run_id>/tables.md`` (refuses to overwrite).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ACT = ("none", "pad_low", "pad_medium", "jitter_low", "jitter_medium", "dummy_low", "dummy_medium", "combined_low")
COMP = ("privacy", "budget", "waste", "latency", "violation")


def f(s, nd=4, scale=1.0):
    if s is None or s.get("mean") is None:
        return "—"
    m = s["mean"] * scale
    return f"{m:.{nd}f}" if s.get("sd") is None else f"{m:.{nd}f} ± {s['sd'] * scale:.{nd}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--results-root", default="05_Experiments/results/ppo_shaping")
    a = ap.parse_args(argv)
    rd = REPO / a.results_root / a.run_id
    out = rd / "tables.md"
    if out.exists():
        raise FileExistsError(out)
    S = json.loads((rd / "summary.json").read_text(encoding="utf-8"))["policies"]
    P = json.loads((rd / "proxy_check.json").read_text(encoding="utf-8"))
    M = json.loads((rd / "mismatch.json").read_text(encoding="utf-8"))
    meta = json.loads((rd / "run_meta.json").read_text(encoding="utf-8"))
    E = json.loads((rd / "episodes.json").read_text(encoding="utf-8"))
    pooled = {}
    for r in E:      # pooled byte overhead = sum added / sum real over episodes (real = added / ratio)
        add = sum(e["added_bytes"] for e in r["episodes"])
        real = sum(e["added_bytes"] / e["byte_overhead_ratio"] if e["byte_overhead_ratio"] else 0.0
                   for e in r["episodes"] if e["byte_overhead_ratio"] is not None)
        pooled[f"{r['policy']}|{float(r['budget'])}"] = add / real if real else 0.0
    budgets = sorted({float(k.split("|")[1]) for k in S})
    pols = list(dict.fromkeys(k.split("|")[0] for k in S))
    L = [f"# Gate 3 tables — run `{a.run_id}`", "",
         f"{len(meta['episodes'])} fixed training-block episodes of 600 s per policy and budget; values are "
         "mean ± sample sd over episodes. Reward components are per-episode sums (dimensionless; units in "
         "`rl/reward.py`).", ""]

    L += ["## 1. Reward decomposition (per episode)", ""]
    for b in budgets:
        L += [f"### Budget {b} × B_ref", "",
              "| Policy | Total | Privacy | Budget | Waste | Latency | Violation | zero-return episodes |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for p in pols:
            d = S[f"{p}|{b}"]
            L.append(f"| {p} | {f(d['return'])} | " + " | ".join(f(d["components"][c]) for c in COMP)
                     + f" | {d['exact_zero_returns']} |")
        L.append("")

    L += ["## 2. Overhead, latency and budget use (budget-independent quantities shown for b = 0.5)", "",
          "Byte overhead: pooled = total added / total real bytes over all episodes; per-episode mean is inflated by "
          "segments with little real traffic.", "",
          "| Policy | Added bytes / episode | Byte overhead pooled (%) | per-episode mean (%) | Added B/s | Dummies / episode | Padding bytes / episode "
          "| Mean added latency (ms) | Max added latency (ms) | Violations |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in pols:
        d = S[f"{p}|0.5"]
        L.append(f"| {p} | {f(d['added_bytes'], 0)} | {100 * pooled[f'{p}|0.5']:.1f} | {f(d['byte_overhead_ratio'], 1, 100)} | {f(d['added_bytes_per_s'], 1)} | "
                 f"{f(d['dummy_packets'], 1)} | {f(d['padding_bytes'], 0)} | {f(d['latency_mean_s'], 2, 1000)} | "
                 f"{d['latency_max_s']['max'] * 1000:.2f} | {d['violations']['max']:.0f} |")
    L.append("")

    L += ["## 3. Budget violations by budget", "",
          "| Policy | Budget | episodes over budget | duration over budget (s) | max excess / B_max | final excess / B_max |",
          "|---|---:|---:|---:|---:|---:|"]
    for p in pols:
        for b in budgets:
            d = S[f"{p}|{b}"]
            if d["episodes_with_budget_violation"] == 0:
                continue
            L.append(f"| {p} | {b} | {d['episodes_with_budget_violation']} / {d['return']['n']} | "
                     f"{f(d['budget_violation_duration_s'], 1)} | {f(d['max_excess_fraction'], 3)} | {f(d['final_excess_fraction'], 3)} |")
    L += ["", "Policies not listed never exceeded the budget.", ""]

    L += ["## 4. Action frequencies (b = 0.5)", "", "| Policy | " + " | ".join(ACT) + " |", "|---|" + "---:|" * len(ACT)]
    for p in pols:
        af = S[f"{p}|0.5"]["action_frequency"]
        L.append(f"| {p} | " + " | ".join(f"{af[x]:.3f}" for x in ACT) + " |")
    L.append("")

    L += ["## 5. Proxy check (held-out folds, training blocks; independent shaping seed)", "",
          "| Shaping of the scored windows | mean per-block byte ovh (%) | round-0 proxy: event acc / mF1 | background acc / mF1 "
          "| mean p_true (ev / bg) | naive (unshaped-trained) proxy: event acc | background acc |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for name, c in P["conditions"].items():
        r, n = c["round0"], c["naive"]
        ov = c.get("trace_byte_overhead")
        L.append(f"| {name} | {'—' if ov is None else f'{100 * ov:.1f}'} | {r['event']['accuracy']:.3f} / {r['event']['macro_f1']:.3f} | "
                 f"{r['background']['accuracy']:.3f} / {r['background']['macro_f1']:.3f} | "
                 f"{r['event']['mean_p_true']:.3f} / {r['background']['mean_p_true']:.3f} | "
                 f"{n['event']['accuracy']:.3f} | {n['background']['accuracy']:.3f} |")
    cf = P["cross_fitting_on_round0_data"]
    L += ["", "Cross-fitting on the round-0 training rollouts: "
          + "; ".join(f"{k}: in-fold accuracy {v['accuracy_in_fold']:.3f} vs held-out fold {v['accuracy_held_out_fold']:.3f}"
                      for k, v in cf.items()), ""]

    L += ["## 6. Training / evaluation mismatch (same 64 segments)", "",
          "Episode = zero-initialised history and rolling budget; continuous = the same segment inside a run over the "
          "whole training block. Paired difference = continuous − episode (mean ± sd over segments). `budget_alt` is "
          "the proposed time-integrated penalty computed offline (not used by the environment).", "",
          "| Policy | Budget | metric | episode | continuous | paired difference |", "|---|---:|---|---:|---:|---:|"]
    for k, v in M.items():
        p, b = k.split("|")
        for met in ("budget_used", "own60", "steps_over_budget", "max_excess_frac", "budget", "budget_alt", "privacy", "return"):
            x = v[met]
            L.append(f"| {p} | {b} | {met} | {f(x['episode'], 3)} | {f(x['continuous'], 3)} | "
                     f"{f(x['paired_difference_cont_minus_ep'], 3)} |")
    L += ["", "Action frequencies (episode → continuous):", ""]
    for k, v in M.items():
        af = v["action_frequency"]
        nz = [x for x in ACT if af["episode"][x] > 0.001 or af["continuous"][x] > 0.001]
        L.append(f"* `{k}`: " + ", ".join(f"{x} {af['episode'][x]:.3f} → {af['continuous'][x]:.3f}" for x in nz))
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
