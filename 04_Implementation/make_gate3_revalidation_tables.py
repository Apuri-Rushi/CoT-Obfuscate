"""Tables for the Gate 3 re-validation (after R1-R3) and the before / after comparison.

    .venv/Scripts/python.exe 04_Implementation/make_gate3_revalidation_tables.py \
        --before 20261127_m5_gate3 --after <revalidation run id>

Only formatting of stored results; writes ``<after run>/tables.md`` (refuses to overwrite).
Episode lengths differ (600 s before, 1,800 s after); every compared reward quantity is an
episode-normalised mean (privacy = mean per window; budget / waste / latency normalised by T), and
step counts over budget are compared as FRACTIONS of the segment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "05_Experiments/results/ppo_shaping"
ACT = ("none", "pad_low", "pad_medium", "jitter_low", "jitter_medium", "dummy_low", "dummy_medium", "combined_low")
COMP = ("privacy", "budget", "waste", "latency", "violation")


def load(run):
    d = ROOT / run
    return {k: json.loads((d / f"{k}.json").read_text(encoding="utf-8"))
            for k in ("summary", "proxy_check", "mismatch", "run_meta", "episodes")}


def f(s, nd=4, scale=1.0):
    if s is None or s.get("mean") is None:
        return "—"
    m = s["mean"] * scale
    return f"{m:.{nd}f}" if s.get("sd") is None else f"{m:.{nd}f} ± {s['sd'] * scale:.{nd}f}"


def m_(s, nd=3, scale=1.0):
    return "—" if s is None or s.get("mean") is None else f"{s['mean'] * scale:.{nd}f}"


def pooled(E):
    out = {}
    for r in E:
        add = sum(e["added_bytes"] for e in r["episodes"])
        real = sum(e["added_bytes"] / e["byte_overhead_ratio"] for e in r["episodes"] if e["byte_overhead_ratio"])
        out[f"{r['policy']}|{float(r['budget'])}"] = add / real if real else 0.0
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    a = ap.parse_args(argv)
    out = ROOT / a.after / "tables.md"
    if out.exists():
        raise FileExistsError(out)
    B, A = load(a.before), load(a.after)
    SB, SA = B["summary"]["policies"], A["summary"]["policies"]
    T_b = B["run_meta"]["base_config"]["environment"]["episode_s"]
    T_a = A["run_meta"]["base_config"]["environment"]["episode_s"]
    budgets = sorted({float(k.split("|")[1]) for k in SA})
    pols = list(dict.fromkeys(k.split("|")[0] for k in SA))
    poolA = pooled(A["episodes"])
    L = [f"# Gate 3 re-validation tables — run `{a.after}` (before: `{a.before}`)", "",
         f"After: {len(A['run_meta']['episodes'])} fixed training segments of {T_a:.0f} s per policy and budget; "
         f"before: {len(B['run_meta']['episodes'])} segments of {T_b:.0f} s. Mean ± sample sd over episodes. Reward "
         "components are per-episode sums of episode-normalised terms (comparable across episode lengths).", ""]

    # 1. reward decomposition (after)
    L += ["## 1. Reward decomposition after R1-R3 (per episode)", ""]
    for b in budgets:
        L += [f"### Budget {b} × B_ref", "",
              "| Policy | Total | Privacy | Budget | Waste | Latency | Violation | zero-return episodes |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for p in pols:
            d = SA[f"{p}|{b}"]
            L.append(f"| {p} | {f(d['return'])} | " + " | ".join(f(d["components"][c]) for c in COMP)
                     + f" | {d['exact_zero_returns']} |")
        L.append("")

    # 2. before / after
    L += ["## 2. Before / after (mean per episode): total return, privacy, budget term", "",
          "Budget term: before = Gate 2 incremental form (= κ × final excess within a 600 s episode); after = "
          "time-integrated form (= κ × mean excess fraction).", "",
          "| Policy | Budget | Return before | Return after | Privacy before | Privacy after | Budget before | Budget after |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p in pols:
        for b in budgets:
            k = f"{p}|{b}"
            if k not in SB:
                continue
            db, da = SB[k], SA[k]
            L.append(f"| {p} | {b} | {m_(db['return'], 4)} | {m_(da['return'], 4)} | {m_(db['components']['privacy'], 4)} | "
                     f"{m_(da['components']['privacy'], 4)} | {m_(db['components']['budget'], 4)} | {m_(da['components']['budget'], 4)} |")
    L.append("")

    # 3. overhead after
    L += ["## 3. Overhead and latency after R1-R3 (b = 0.5; budget-independent)", "",
          "| Policy | Added bytes / episode | Pooled byte ovh (%) | Added B/s | Dummies / episode | Padding bytes / episode "
          "| Mean added latency (ms) | Max added latency (ms) | Violations |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in pols:
        d = SA[f"{p}|0.5"]
        L.append(f"| {p} | {f(d['added_bytes'], 0)} | {100 * poolA[f'{p}|0.5']:.1f} | {f(d['added_bytes_per_s'], 1)} | "
                 f"{f(d['dummy_packets'], 1)} | {f(d['padding_bytes'], 0)} | {f(d['latency_mean_s'], 2, 1000)} | "
                 f"{d['latency_max_s']['max'] * 1000:.2f} | {d['violations']['max']:.0f} |")
    L.append("")

    # 4. budget violations after (duration, max, time-integrated reported separately)
    L += ["## 4. Budget violations after R1-R3 (reported separately: duration, maximum, time-integrated)", "",
          "| Policy | Budget | episodes over budget | duration over budget (s) | max excess / B_max | mean excess / B_max "
          "(time-integrated) | integrated excess (fraction·s) | budget term |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p in pols:
        for b in budgets:
            d = SA[f"{p}|{b}"]
            if d["episodes_with_budget_violation"] == 0:
                continue
            L.append(f"| {p} | {b} | {d['episodes_with_budget_violation']} / {d['return']['n']} | "
                     f"{f(d['budget_violation_duration_s'], 1)} | {f(d['max_excess_fraction'], 3)} | "
                     f"{f(d['mean_excess_fraction'], 4)} | {f(d['integrated_excess_fraction_s'], 1)} | "
                     f"{f(d['components']['budget'], 3)} |")
    L += ["", "Policies not listed never exceeded the budget.", ""]

    # 5. action frequencies
    L += ["## 5. Action frequencies after R1-R3 (b = 0.5)", "", "| Policy | " + " | ".join(ACT) + " |",
          "|---|" + "---:|" * len(ACT)]
    for p in pols:
        af = SA[f"{p}|0.5"]["action_frequency"]
        L.append(f"| {p} | " + " | ".join(f"{af[x]:.3f}" for x in ACT) + " |")
    L.append("")

    # 6. proxy
    P = A["proxy_check"]
    L += ["## 6. Proxy validation (held-out folds, training blocks, independent shaping seed)", "",
          f"Fold assignment: {json.dumps(P['fold_assignment'])}", "",
          "Training sets: " + "; ".join(f"**{n}**: " + ", ".join(f"{k} n={v['n']} (distinct windows {v.get('distinct_windows')})"
                                                                  for k, v in src.items() if k != "source")
                                         for n, src in P["sources"].items()), "",
          "| Scored windows | round-0 R3 union: event acc / mF1 | bg acc / mF1 | mean p_true ev / bg | v1 random-only: event / bg acc "
          "| naive (unshaped): event / bg acc |", "|---|---:|---:|---:|---:|---:|"]
    for name, c in P["conditions"].items():
        r, v, n = c["round0"], c["v1_random_only"], c["naive"]
        L.append(f"| {name} | {r['event']['accuracy']:.3f} / {r['event']['macro_f1']:.3f} | "
                 f"{r['background']['accuracy']:.3f} / {r['background']['macro_f1']:.3f} | "
                 f"{r['event']['mean_p_true']:.3f} / {r['background']['mean_p_true']:.3f} | "
                 f"{v['event']['accuracy']:.3f} / {v['background']['accuracy']:.3f} | "
                 f"{n['event']['accuracy']:.3f} / {n['background']['accuracy']:.3f} |")
    L += ["", "Cross-fitting on the round-0 training data: " + "; ".join(
        f"{k}: in-fold {v['accuracy_in_fold']:.3f} vs held-out fold {v['accuracy_held_out_fold_unshaped']:.3f} (unshaped) / "
        f"{v['accuracy_held_out_fold_random']:.3f} (random-shaped)" for k, v in P["cross_fitting_on_round0_data"].items()), ""]

    # 7. mismatch before / after
    MB, MA = B["mismatch"], A["mismatch"]
    L += ["## 7. Training / evaluation mismatch: before (600 s, zero-init) vs after (1,800 s zero-init; 600 s warm-up variant)", "",
          "Each cell: episode → continuous on the same segments (paired difference). `over-budget share` = steps over budget / "
          "segment steps; `budget κ·mean excess` = time-integrated penalty (before: the offline `budget_alt`; after: the "
          "environment's budget term).", ""]
    hdr = ("| Policy | b | variant | budget use | over-budget share | budget κ·mean excess | privacy | return |",
           "|---|---:|---|---:|---:|---:|---:|---:|")
    L += list(hdr)

    def cell(x, key, n=None, nd=3):
        e, c, d = x[key]["episode"]["mean"], x[key]["continuous"]["mean"], x[key]["paired_difference_cont_minus_ep"]["mean"]
        if n:
            e, c, d = e / n, c / n, d / n
        return f"{e:.{nd}f} → {c:.{nd}f} ({d:+.{nd}f})"

    for k in MA:
        p, b = k.split("|")
        if k in MB:
            x = MB[k]
            L.append(f"| {p} | {b} | before: 600 s zero-init | {cell(x, 'budget_used')} | {cell(x, 'steps_over_budget', 600)} | "
                     f"{cell(x, 'budget_alt')} | {cell(x, 'privacy')} | {cell(x, 'return')} |")
        for v, part, n, label in (("zero_init", "all", 1800, "after: 1,800 s zero-init"),
                                  ("zero_init", "first_window", 600, "  … first 600 s"),
                                  ("zero_init", "after_first_window", 1200, "  … after 600 s"),
                                  ("policy_warmup", "all", 1800, "after: 1,800 s + 600 s warm-up")):
            x = MA[k][v][part]
            L.append(f"| {p} | {b} | {label} | {cell(x, 'budget_used')} | {cell(x, 'steps_over_budget', n)} | "
                     f"{cell(x, 'budget')} | {cell(x, 'privacy')} | {cell(x, 'return')} |")
    L += ["", "Action frequencies of the observation-dependent heuristic (episode → continuous):", ""]
    for k in MA:
        if not k.startswith("budget_aware_heuristic"):
            continue
        if k in MB:
            af = MB[k]["action_frequency"]
            L.append(f"* `{k}` before (600 s): dummy_medium {af['episode']['dummy_medium']:.3f} → {af['continuous']['dummy_medium']:.3f}")
        for v in ("zero_init", "policy_warmup"):
            af = MA[k][v]["all"]["action_frequency"]
            L.append(f"* `{k}` after, {v}: dummy_medium {af['episode']['dummy_medium']:.3f} → {af['continuous']['dummy_medium']:.3f}")
    L += ["", "Old incremental penalty vs new time-integrated penalty on the same continuous segments (after run):", "",
          "| Policy | b | incremental (Gate 2), continuous | time-integrated (R2), continuous |", "|---|---:|---:|---:|"]
    for k in MA:
        p, b = k.split("|")
        x = MA[k]["zero_init"]["all"]
        L.append(f"| {p} | {b} | {m_(x['budget_incremental_old']['continuous'])} | {m_(x['budget']['continuous'])} |")

    # 8. checks
    t = A["summary"]["timing"]
    L += ["", "## 8. Label independence and reproducibility", "",
          f"* Label check: {json.dumps(t['E_label_check'])}",
          f"* Reproducibility: {json.dumps(t['R_reproducibility'])}",
          f"* Run time: {t['total_s']:.0f} s"]
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
