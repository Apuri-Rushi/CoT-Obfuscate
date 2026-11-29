"""CC-PPO Stage 0b: lambda_bal calibration (training data only, frozen) + analytic old-vs-new reward comparison.

    .venv/Scripts/python.exe 04_Implementation/stage0_cc_rewards.py --run-id <stage0 id>

Fixed (non-learning) policies on the 64 fixed TRAINING segments against the frozen pilot P_0:
  * "old":  unguarded environment, original reward (D44/R2, eps = 0.01), budgets 0.25 / 0.5 / 1.0;
  * "cc":   safety layer (mask projection + event guard), budgets 0.25 / 0.5 / 1.0. Trajectories do not depend on the
            preference for these policies, so the CC return of every profile is obtained by rescoring:
            R_cc(profile) = privacy + latency + violation + budget(=0) - lambda(omega) * added_bytes / (B_ref * T).
lambda_bal = mean privacy / mean(added_bytes_per_s / B_ref) of constant dummy_medium in the OLD (unguarded) runs
(identical across budgets because the unguarded trajectory does not depend on b). Validation / test never loaded.
Outputs: <results_root>/<id>/calibration.json (frozen), reward_comparison.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from context.profiles import PREFERENCES, all_profiles  # noqa: E402
from rl.actions import N_ACTIONS  # noqa: E402
from rl.cc_env import CCEnv  # noqa: E402
from run_gate3_validation import _W, _init_worker, episode_set, git_state, jdump, reward_cfg  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def policy(spec):
    t = spec["type"]
    if t == "constant":
        return lambda o, r: int(spec["action"])
    if t == "uniform":
        return lambda o, r: int(r.integers(N_ACTIONS))
    if t == "heuristic":
        return lambda o, r: int(spec["action_on"]) if o[19] < float(spec["threshold"]) else int(spec["action_off"])
    raise ValueError(t)


def _run(args) -> dict:
    spec, b, variant, episodes, seed = args
    import torch
    torch.set_num_threads(1)
    S, base = _W["S"], _W["base"]
    P = all_profiles(S["b_ref"])
    env = CCEnv(S["train_blocks"], profiles=P, lambda_bal=0.0, mode="none", safety=(variant == "cc"),
                reward_variant="old" if variant == "old" else "cc", base_reward=reward_cfg(base, S, 0.5),
                train_profiles_only=False, size_dist=S["size_dist"], sim_cfg=S["sim_cfg"], normaliser=_W["norm"],
                proxy=_W["proxy"], warmup_s=base["environment"]["warmup_s"], stream="cc_stage0")
    key = {0.25: "tight", 0.5: "moderate", 1.0: "generous"}[float(b)] + "/privacy-first"
    pol = policy(spec)
    rows = []
    for e in episodes:
        rng = np.random.default_rng([seed, e["index"]])
        o, _ = env.reset(seed=e["seed"], options={"block": e["block"], "start": e["start"], "profile": key})
        done = False
        while not done:
            o, r, _, done, info = env.step(pol(o, rng))
        m = info["episode_metrics"]
        rows.append({k: m[k] for k in ("return", "components", "added_bytes", "added_bytes_per_s",
                                       "steps_over_budget", "violations", "refused_bytes", "refused_events",
                                       "projected_requests", "latency_mean_s")})
    return {"policy": spec["name"], "budget": float(b), "variant": variant, "episodes": rows}


def stats(x) -> dict:
    x = np.asarray(x, "f8")
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "min": float(x.min()), "max": float(x.max()),
            "p05": float(np.quantile(x, 0.05))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/cc_ppo.yaml")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    base = yaml.safe_load((REPO / cfg["base_config"]).read_text(encoding="utf-8"))
    g3 = yaml.safe_load((REPO / cfg["episode_config"]).read_text(encoding="utf-8"))
    rd = REPO / cfg["output"]["results_root"] / a.run_id
    if (rd / "calibration.json").exists():
        raise FileExistsError(rd / "calibration.json")
    rd.mkdir(parents=True, exist_ok=True)
    pilot = REPO / "05_Experiments/results/ppo_shaping" / cfg["pilot_run_id"]
    from rl.data import load_setup
    S = load_setup(base, REPO)
    eps = episode_set(S["train_blocks"], g3, base)[: int(cfg["analytic_comparison"]["n_episodes"])]
    pols = cfg["analytic_comparison"]["policies"]
    budgets = [float(b) for b in cfg["analytic_comparison"]["budgets"]]
    seed = int(cfg["calibration"]["policy_seed"])
    t0 = time.perf_counter()
    tasks = [(sp, b, v, eps, seed) for v in ("old", "cc") for sp in pols for b in budgets]
    with ProcessPoolExecutor(max_workers=int(g3["workers"]), initializer=_init_worker,
                             initargs=(str(pilot), base, g3, cfg["proxy"])) as pool:
        res = list(pool.map(_run, tasks))
    elapsed = time.perf_counter() - t0
    jdump(rd / "reward_comparison_episodes.json", res)
    T = float(base["environment"]["episode_s"])
    b_ref = float(S["b_ref"])
    by = {(r["policy"], r["budget"], r["variant"]): r["episodes"] for r in res}

    # ---- calibration (frozen)
    dm = by[("dummy_medium", 1.0, "old")]
    priv = np.array([e["components"]["privacy"] for e in dm])
    ovh = np.array([e["added_bytes_per_s"] / b_ref for e in dm])
    lam = float(priv.mean() / ovh.mean())
    same = all(np.allclose([e["components"]["privacy"] for e in by[("dummy_medium", b, "old")]], priv) for b in budgets)
    calib = {"lambda_bal": lam, "rule": cfg["calibration"]["rule"].strip(),
             "dummy_medium_privacy": stats(priv), "dummy_medium_normalised_overhead": stats(ovh),
             "privacy_identical_across_budgets_unguarded": bool(same), "n_episodes": len(dm),
             "data": "64 fixed TRAINING segments (episode seed 20261127); proxy P_0 of run 20261127_m5_pilot",
             "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    jdump(rd / "calibration.json", calib)

    # ---- comparison
    table = {}
    for (p, b, v), E in by.items():
        comp = {c: stats([e["components"][c] for e in E]) for c in ("privacy", "budget", "waste", "latency", "violation")}
        row = {"added_bytes_per_s": stats([e["added_bytes_per_s"] for e in E]),
               "episodes_over_budget": int(sum(e["steps_over_budget"] > 0 for e in E)),
               "refused_events_mean": float(np.mean([e["refused_events"] for e in E])),
               "projected_requests_mean": float(np.mean([e["projected_requests"] for e in E])),
               "latency_violations": int(sum(e["violations"] for e in E)), "components": comp}
        if v == "old":
            ret = np.array([e["return"] for e in E])
            row["return_old"] = stats(ret)
            var_b = np.var([e["components"]["budget"] for e in E], ddof=1)
            row["budget_term_variance_share"] = float(var_b / np.var(ret, ddof=1)) if np.var(ret, ddof=1) > 0 else 0.0
        else:
            for pref, mult in PREFERENCES.items():
                r = np.array([e["components"]["privacy"] + e["components"]["latency"] + e["components"]["violation"]
                              + e["components"]["budget"] - mult * lam * e["added_bytes"] / (b_ref * T) for e in E])
                row[f"return_cc_{pref}"] = stats(r)
        table[f"{p}|{b}|{v}"] = row
    ranks = {}
    for b in budgets:
        ranks[f"old|{b}"] = sorted([p["name"] for p in pols], key=lambda n: -table[f"{n}|{b}|old"]["return_old"]["mean"])
        for pref in PREFERENCES:
            ranks[f"cc_{pref}|{b}"] = sorted([p["name"] for p in pols],
                                            key=lambda n: -table[f"{n}|{b}|cc"][f"return_cc_{pref}"]["mean"])
    out = {"run_id": a.run_id, "git": git_state(), "config_sha256": hashlib.sha256(a.config.read_bytes()).hexdigest(),
           "elapsed_s": elapsed, "lambda_bal": lam, "table": table, "rank_order": ranks}
    jdump(rd / "reward_comparison.json", out)
    print(f"lambda_bal = {lam:.4f} (privacy {priv.mean():.4f} / overhead {ovh.mean():.4f}); {elapsed:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
