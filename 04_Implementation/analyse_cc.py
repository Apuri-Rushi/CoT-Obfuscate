"""CC-PPO statistics (pre-registered in 07_Documentation/cc_ppo_preregistration.md).

    .venv/Scripts/python.exe 04_Implementation/analyse_cc.py --runs <run id> [<run id> ...] --stage {1,2}

Pairing unit: (validation segment e, profile k), identical segment, shaping draws and policy rng for both policies.
Within seed s:  d_{s,e} = mean over profiles k in the analysed set of [R_X(s,e,k) - R_Y(s,e,k)];  D_s = mean_e d_{s,e}.
Independent unit across seeds: D_s (n = number of seeds); Student-t CI with df = n - 1, Cohen's d_z = mean/sd of D_s.
Sensitivity: hierarchical percentile bootstrap (resample seeds, then segments within each seed; 10,000 reps, seed 0).
Single-seed (Stage 1): segment-level Student-t CI over the 48 segments (d_{s,e} as units).
Training profiles and held-out profiles are analysed separately. Holm-Bonferroni over the secondary family.
Packets and windows are never treated as independent samples.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from rl.actions import ACTIONS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "05_Experiments/results/cc_ppo"


def load(runs: list[str]) -> dict:
    pol = {}
    for r in runs:
        for p in json.loads((ROOT / r / "validation_episodes.json").read_text(encoding="utf-8")):
            pol.setdefault(p["policy"], []).extend(p["rows"])
    return pol


def matrix(rows, held_out: bool, field="return") -> tuple[np.ndarray, list, list]:
    rows = [r for r in rows if r["held_out"] == held_out]
    eps = sorted({r["episode"] for r in rows})
    prof = sorted({r["profile"] for r in rows})
    M = np.full((len(eps), len(prof)), np.nan)
    for r in rows:
        M[eps.index(r["episode"]), prof.index(r["profile"])] = r[field]
    return M, eps, prof


def seg_diff(X, Y, held_out) -> np.ndarray:
    a, ea, pa = matrix(X, held_out)
    b, eb, pb = matrix(Y, held_out)
    if ea != eb or pa != pb:
        raise ValueError("policies were not evaluated on identical segments / profiles")
    return (a - b).mean(axis=1)


def t_ci(x, ci=0.95) -> dict:
    x = np.asarray(x, "f8")
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else float("nan")}
    sd = float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    h = float(stats.t.ppf(0.5 + ci / 2, n - 1) * se)
    p = float(2 * stats.t.sf(abs(x.mean() / se), n - 1)) if se > 0 else 0.0
    return {"n": n, "mean": float(x.mean()), "sd": sd, "se": se, "ci": [float(x.mean() - h), float(x.mean() + h)],
            "p_two_sided": p, "d_z": float(x.mean() / sd) if sd > 0 else float("inf")}


def hier_boot(per_seed: list[np.ndarray], reps=10000, seed=0) -> list[float]:
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    S = len(per_seed)
    for i in range(reps):
        ss = rng.integers(S, size=S)
        out[i] = np.mean([per_seed[s][rng.integers(len(per_seed[s]), size=len(per_seed[s]))].mean() for s in ss])
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def compare(pol, x_fmt: str, y_fmt: str, seeds, held_out=False) -> dict:
    per = []
    for s in seeds:
        X, Y = pol[x_fmt.format(s=s)], pol[y_fmt.format(s=s)]
        per.append(seg_diff(X, Y, held_out))
    D = np.array([p.mean() for p in per])
    res = {"x": x_fmt, "y": y_fmt, "seeds": list(seeds), "n_segments": int(len(per[0])),
           "per_seed": [dict(t_ci(p), seed=s) for p, s in zip(per, seeds)],
           "seed_level": t_ci(D) if len(seeds) > 1 else None,
           "segment_pooled_effect_size": float(np.concatenate(per).mean() / np.concatenate(per).std(ddof=1)),
           "same_sign_seeds": int(max((D > 0).sum(), (D < 0).sum())),
           "hierarchical_bootstrap_ci": hier_boot(per) if len(seeds) > 1 else None}
    return res


def policy_metrics(rows) -> dict:
    n = len(rows)
    ac = np.sum([[r["action_counts"][a.name] for a in ACTIONS] for r in rows], axis=0)
    return {"episodes": n, "return": t_ci([r["return"] for r in rows]),
            "added_bytes_per_s": float(np.mean([r["added_bytes_per_s"] for r in rows])),
            "byte_overhead_ratio": float(np.nanmean([r["byte_overhead_ratio"] or np.nan for r in rows])),
            "latency_mean_ms": float(np.mean([r["latency_mean_s"] for r in rows]) * 1e3),
            "latency_max_ms": float(np.max([r["latency_max_s"] for r in rows]) * 1e3),
            "latency_violations": int(sum(r["violations"] for r in rows)),
            "overspend_steps": int(sum(r["steps_over_budget"] for r in rows)),
            "budget_violation_rate": float(np.mean([r["steps_over_budget"] > 0 for r in rows])),
            "refused_events_mean": float(np.mean([r["refused_events"] for r in rows])),
            "projected_requests_mean": float(np.mean([r["projected_requests"] for r in rows])),
            "max_action_share": float(ac.max() / ac.sum()),
            "action_share": {a.name: float(c / ac.sum()) for a, c in zip(ACTIONS, ac)}}


def per_profile(rows) -> dict:
    out = {}
    for k in sorted({r["profile"] for r in rows}):
        R = [r for r in rows if r["profile"] == k]
        out[k] = {"return": float(np.mean([r["return"] for r in R])),
                  "added_bytes_per_s": float(np.mean([r["added_bytes_per_s"] for r in R]))}
    return out


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--refit-run", default=None)
    a = ap.parse_args(argv)
    pol = load(a.runs)
    tr = {}
    for r in a.runs:
        p = ROOT / r / "training.json"
        if p.exists():
            tr.update(json.loads(p.read_text(encoding="utf-8")))
    out = {"runs": a.runs, "metrics": {k: policy_metrics(v) for k, v in pol.items()},
           "per_profile": {k: per_profile(v) for k, v in pol.items()},
           "training": {k: {kk: v[kk] for kk in ("train_s", "peak_rss_mb", "nan", "params_finite",
                                                   "requested_ne_executed_steps", "timesteps", "obs_dim")}
                        for k, v in tr.items()}}
    if a.stage == 1:
        g = compare(pol, "P4_s{s}", "marginal_P4_s{s}", [42])
        m = out["metrics"]["P4_s42"]
        st = g["per_seed"][0]
        crit = {"paired_ci_lower_gt_0": bool(st["ci"][0] > 0), "zero_overspend": m["overspend_steps"] == 0,
                "zero_latency_violations": m["latency_violations"] == 0,
                "finite_training": bool(out["training"]["P4_s42"]["params_finite"] and not out["training"]["P4_s42"]["nan"]),
                "not_collapsed": m["max_action_share"] < 0.99}
        out["stage1_gate"] = {"comparison": g, "criteria": crit, "passed": bool(all(crit.values())),
                              "held_out_profiles": compare(pol, "P4_s{s}", "marginal_P4_s{s}", [42], held_out=True),
                              "vs_heuristic": compare(pol, "P4_s{s}", "budget_aware_heuristic", [42])}
    else:
        seeds = sorted({int(k.split("_s")[1]) for k in pol if k.startswith("P4_s")})
        prim = compare(pol, "P4_s{s}", "P3_s{s}", seeds)
        fam = {"P3-marginal(P3)": ("P3_s{s}", "marginal_P3_s{s}"), "P4-marginal(P4)": ("P4_s{s}", "marginal_P4_s{s}"),
               "P5-P4": ("P5_s{s}", "P4_s{s}"), "P5-P5shuffled": ("P5_s{s}", "P5s_s{s}"),
               "P3-P2": ("P3_s{s}", "P2_s{s}"), "P3-heuristic": ("P3_s{s}", "budget_aware_heuristic"),
               "P4-heuristic": ("P4_s{s}", "budget_aware_heuristic")}
        sec = {k: compare(pol, x, y, seeds) for k, (x, y) in fam.items()
               if all(x.format(s=s) in pol or "{s}" not in x for s in seeds)
               and all(y.format(s=s) in pol for s in seeds)}
        adj = holm({k: v["seed_level"]["p_two_sided"] for k, v in sec.items()})
        for k in sec:
            sec[k]["holm_p"] = adj[k]
        held = {k: compare(pol, x, y, seeds, held_out=True) for k, (x, y) in
                {"P4-P3": ("P4_s{s}", "P3_s{s}"), "P5-P4": ("P5_s{s}", "P4_s{s}"),
                 "P4-marginal(P4)": ("P4_s{s}", "marginal_P4_s{s}")}.items()
                if all(x.format(s=s) in pol and y.format(s=s) in pol for s in seeds)}
        out.update(primary=prim, secondary=sec, held_out_profiles=held)
    if a.refit_run:
        rr = ROOT / a.refit_run
        rp = {}
        for f in sorted(rr.glob("validation_refit_P4_s*.json")):
            for q in json.loads(f.read_text(encoding="utf-8")):
                rp[q["policy"]] = q["rows"]
        seeds_r = sorted(int(k.split("_s")[1]) for k in rp if k.startswith("P4_s"))
        out["refit_criterion7"] = {"seeds": seeds_r,
                                   "P4-marginal(P4)_vs_refitted_proxy": compare(rp, "P4_s{s}", "marginal_P4_s{s}", seeds_r),
                                   "held_out": compare(rp, "P4_s{s}", "marginal_P4_s{s}", seeds_r, held_out=True),
                                   "P4_return_refit": {k: policy_metrics(v)["return"] for k, v in rp.items()},
                                   "log": json.loads((rr / "stage3_log.json").read_text(encoding="utf-8"))}
    path = Path(a.out) if a.out else ROOT / a.runs[-1] / f"analysis_stage{a.stage}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out.get("stage1_gate", {k: out[k] for k in ("primary",) if k in out}), indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
