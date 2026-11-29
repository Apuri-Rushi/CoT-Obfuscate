"""Validation checkpoint selection (D48.3, approved 2026-11-27).

Primary metric (per checkpoint):
    dR_context = mean over validation segments of [ R_PPO-stochastic(segment) - R_marginal-matched(segment) ]
with its standard error and a Student-t confidence interval. The marginal-matched control draws actions
i.i.d. from the checkpoint's own stochastic action frequencies on the SAME validation segments, i.e. the
same action mix without using the traffic observations. Identical segments, per-segment draw seeds and
policy seeds for both policies make the difference paired.

Safeguards
* The proxy is ONE frozen, training-only proxy for all checkpoints (no fitting here). Validation windows
  are scored through the original-row check of ``ProxyAttacker``; ``assert_validation_unseen`` also
  verifies explicitly that no validation window is among the rows behind any proxy model.
* Validation blocks are used only here; test data are never loaded (``_episodes`` refuses them).
* Constraint enforcement: a checkpoint is eligible only if its stochastic policy has 0 latency-bound
  violations and 0 s over budget on the validation segments.
* Raw PPO return is reported but never used for selection. Argmax results are reported separately and
  never pooled with stochastic results.

CLI (stand-alone use on an existing extension run):
    .venv/Scripts/python.exe 04_Implementation/select_checkpoint.py --run-id <extension run id>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from rl.actions import ACTIONS


def paired(a: np.ndarray, b: np.ndarray, ci: float = 0.95) -> dict:
    d = np.asarray(a, dtype="f8") - np.asarray(b, dtype="f8")
    n = len(d)
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    h = float(stats.t.ppf(0.5 + ci / 2, n - 1) * se) if n > 1 else float("nan")
    return {"n": n, "mean": float(d.mean()), "sd": sd, "se": float(se), "ci": [float(d.mean() - h), float(d.mean() + h)],
            "ci_level": ci}


def assert_validation_unseen(proxy, val_blocks) -> dict:
    rows = {int(r) for b in val_blocks for r in b.win_row}
    clash = {f"{k}/fold{f}": sorted(rows & set(tr))[:5] for (k, f), tr in proxy.train_rows.items() if rows & set(tr)}
    if clash:
        raise AssertionError(f"validation windows found in proxy training data: {clash}")
    return {"validation_windows": len(rows), "proxy_models_checked": len(proxy.train_rows), "overlap": 0}


def validation_episode_set(val_blocks, base: dict, seed: int, n: int) -> list[dict]:
    from run_gate3_validation import episode_set
    return episode_set(val_blocks, {"seeds": {"episodes": int(seed)}, "n_episodes": int(n),
                                    "mismatch": {"policy_warmup_s": 0.0}}, base)


def evaluate_checkpoints(pool, checkpoints: dict[int, str], b: float, episodes: list[dict], cfg: dict) -> dict:
    """``pool`` workers must be initialised with the frozen proxy. Returns per-checkpoint results and the
    selection."""
    from run_gate3_validation import _episodes, summarise_episodes
    res = {}
    sto = {k: {"name": f"val_ppo_r{k}_sto", "type": "ppo", "path": p, "deterministic": False} for k, p in checkpoints.items()}
    det = {k: {"name": f"val_ppo_r{k}_det", "type": "ppo", "path": p, "deterministic": True} for k, p in checkpoints.items()}
    first = list(pool.map(_episodes, [(sp, b, episodes, "val_blocks") for sp in list(sto.values()) + list(det.values())]))
    by = {r["policy"]: r for r in first}
    marg = {}
    for k in checkpoints:
        s = summarise_episodes([by[sto[k]["name"]]], [b])[f"{sto[k]['name']}|{b}"]
        probs = np.array([s["action_frequency"][a.name] for a in ACTIONS])
        marg[k] = {"name": f"val_marginal_r{k}", "type": "marginal", "probs": (probs / probs.sum()).tolist()}
    second = list(pool.map(_episodes, [(marg[k], b, episodes, "val_blocks") for k in checkpoints]))
    by.update({r["policy"]: r for r in second})
    el = cfg["eligibility"]
    for k in checkpoints:
        rs = {n: np.array([e["return"] for e in by[n]["episodes"]]) for n in (sto[k]["name"], det[k]["name"], marg[k]["name"])}
        ss = summarise_episodes([by[sto[k]["name"]]], [b])[f"{sto[k]['name']}|{b}"]
        sd = summarise_episodes([by[det[k]["name"]]], [b])[f"{det[k]['name']}|{b}"]
        lat = int(sum(e["violations"] for e in by[sto[k]["name"]]["episodes"]))
        over = float(sum(e["budget_violation_duration_s"] for e in by[sto[k]["name"]]["episodes"]))
        res[k] = {"checkpoint": checkpoints[k],
                  "delta_R_context": paired(rs[sto[k]["name"]], rs[marg[k]["name"]], cfg["ci"]),
                  "ppo_stochastic_return": {"mean": float(rs[sto[k]["name"]].mean()),
                                            "se": float(rs[sto[k]["name"]].std(ddof=1) / np.sqrt(len(rs[sto[k]["name"]])))},
                  "marginal_return": {"mean": float(rs[marg[k]["name"]].mean())},
                  "argmax_secondary": {"return_mean": float(rs[det[k]["name"]].mean()),
                                       "delta_vs_marginal": paired(rs[det[k]["name"]], rs[marg[k]["name"]], cfg["ci"]),
                                       "action_frequency": sd["action_frequency"],
                                       "seconds_over_budget": float(sum(e["budget_violation_duration_s"]
                                                                        for e in by[det[k]["name"]]["episodes"]))},
                  "stochastic_action_frequency": ss["action_frequency"],
                  "marginal_probs": marg[k]["probs"],
                  "added_bytes_per_s": ss["added_bytes_per_s"]["mean"],
                  "latency_violations": lat, "seconds_over_budget": over,
                  "eligible": bool(lat <= el["latency_violations"] and over <= el["seconds_over_budget"])}
    elig = [k for k in checkpoints if res[k]["eligible"]]
    sel = max(elig, key=lambda k: res[k]["delta_R_context"]["mean"]) if elig else None
    return {"per_checkpoint": res, "selected": sel,
            "selected_ci_excludes_zero": (bool(res[sel]["delta_R_context"]["ci"][0] > 0) if sel is not None else None),
            "rule": "highest mean delta_R_context among eligible checkpoints; raw return not used",
            "episodes": episodes}


def main(argv=None) -> int:
    import sys
    from concurrent.futures import ProcessPoolExecutor

    import joblib
    import yaml
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rl.data import load_setup
    from run_gate3_validation import _init_worker, jdump
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--config", type=Path, default=repo / "05_Experiments/configs/ppo_extension.yaml")
    a = ap.parse_args(argv)
    ecfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    pcfg = yaml.safe_load((repo / ecfg["pilot_config"]).read_text(encoding="utf-8"))
    base = yaml.safe_load((repo / pcfg["base_config"]).read_text(encoding="utf-8"))
    g3 = yaml.safe_load((repo / pcfg["episode_config"]).read_text(encoding="utf-8"))
    rd = repo / ecfg["output"]["results_root"] / a.run_id
    out = rd / "validation_selection.json"
    if out.exists():
        raise FileExistsError(out)
    S = load_setup(base, repo)
    proxies = sorted(rd.glob("proxy_r*.joblib"), key=lambda p: int(p.stem.split("_r")[1]))
    final = proxies[-1]
    proxy = joblib.load(final)
    unseen = assert_validation_unseen(proxy, S["val_blocks"])
    cks = {}
    for k in ecfg["validation"]["checkpoints"]:
        run = ecfg["pilot_run_id"] if k <= 3 else a.run_id
        p = repo / ecfg["output"]["checkpoints_root"] / run / f"ppo_round{k}.zip"
        if p.exists():
            cks[k] = str(p)
    eps = validation_episode_set(S["val_blocks"], base, ecfg["validation"]["episode_seed"], ecfg["validation"]["n_episodes"])
    with ProcessPoolExecutor(max_workers=int(g3["workers"]), initializer=_init_worker,
                             initargs=(str(rd), base, g3, final.name)) as pool:
        res = evaluate_checkpoints(pool, cks, float(pcfg["budget_fraction"]), eps, ecfg["validation"])
    res.update({"frozen_proxy": final.name, "validation_unseen_check": unseen})
    jdump(out, res)
    print(f"selected checkpoint: {res['selected']} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
