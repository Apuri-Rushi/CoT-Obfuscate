"""Milestone 5, Gate 4: PPO pilot with adversarial proxy refits (one budget, one seed, three rounds).

    .venv/Scripts/python.exe 04_Implementation/train_ppo_pilot.py --run-id <id>

Training blocks only. Validation and test data are never loaded into the training environment, never
used for proxy fitting and never evaluated here (checkpoint selection on validation is deferred to Gate 5).

Per round k = 1..3 (proxy P_{k-1}; P_0 = R3 union-trained round-0 proxy):
  1. train PPO for ``timesteps_per_round`` steps against P_{k-1} (the same model continues across rounds);
  2. save checkpoint pi_k;
  3. evaluate pi_k against P_{k-1} on the fixed 64 evaluation segments (deterministic actions), with the
     uniform-random, budget-aware heuristic and marginal-matched baselines;
  4. shape all training blocks with pi_k (deterministic) and refit P_k on the accumulated data
     (unshaped + uniform random + pi_1..pi_k), cross-fitted, folds fixed per original window;
  5. held-out proxy check of P_{k-1} vs P_k on independently shaped pi_k traffic;
  6. re-evaluate pi_k and the baselines against P_k (does the apparent gain survive the refit?);
  7. training / evaluation mismatch diagnostic for pi_k (continuous whole-block runs vs zero-initialised
     episodes on the same segments, against P_{k-1});
  8. pre-registered stop checks.
Outputs: ``<results_root>/<run_id>/`` (JSON, CSV, plots, tables) and ``<checkpoints_root>/<run_id>/``,
both git-ignored; nothing is overwritten.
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

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from rl.actions import ACTIONS, N_ACTIONS  # noqa: E402
from rl.data import load_setup  # noqa: E402
from rl.environment import ShapingEnv  # noqa: E402
from rl.observation import ObservationNormaliser  # noqa: E402
from rl.proxy import ProxyAttacker  # noqa: E402
from run_gate3_validation import (_continuous, _episode_steps, _episodes, _held_out_metrics,  # noqa: E402
                                  _init_worker, _rollout_features, episode_set, git_state, jdump,
                                  mismatch_analysis, reward_cfg, summarise, summarise_episodes)

REPO = Path(__file__).resolve().parents[1]
FAMILIES = {"none": [0], "padding": [1, 2], "jitter": [3, 4], "dummy": [5, 6], "combined": [7]}
ACTIVITY_BINS = ((0, 0.5, "0"), (0.5, 2.5, "1-2"), (2.5, 9.5, "3-9"), (9.5, np.inf, ">=10"))


# ------------------------------------------------------------------------------ PPO pieces
def make_vec_env(S, base, rc, norm, proxy, n_envs: int, stream: str):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

    def mk(i):
        return lambda: ShapingEnv(S["train_blocks"], size_dist=S["size_dist"], sim_cfg=S["sim_cfg"], reward_cfg=rc,
                                  normaliser=norm, proxy=proxy, warmup_s=base["environment"]["warmup_s"],
                                  stream=f"{stream}{i}",
                                  policy_warmup_s=base["environment"].get("policy_warmup_s", 0.0))
    return VecMonitor(DummyVecEnv([mk(i) for i in range(n_envs)]))


def make_model(env, pc: dict, seed: int, logger_dir: Path | None):
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure
    m = PPO(pc["policy"], env, seed=seed, device="cpu", verbose=0,
            n_steps=pc["n_steps"], batch_size=pc["batch_size"], n_epochs=pc["n_epochs"],
            learning_rate=pc["learning_rate"], gamma=pc["gamma"], gae_lambda=pc["gae_lambda"],
            clip_range=pc["clip_range"], ent_coef=pc["ent_coef"], vf_coef=pc["vf_coef"],
            max_grad_norm=pc["max_grad_norm"])
    if logger_dir is not None:
        m.set_logger(configure(str(logger_dir), ["csv"]))
    return m


def episode_callback(store: list, flags: dict):
    from stable_baselines3.common.callbacks import BaseCallback

    class CB(BaseCallback):
        def _on_step(self) -> bool:
            r = np.asarray(self.locals["rewards"], dtype="f8")
            if not np.all(np.isfinite(r)):
                flags["nan"] = True
                return False
            for info in self.locals["infos"]:
                m = info.get("episode_metrics")
                if m is not None:
                    store.append({"timesteps": int(self.num_timesteps), "return": m["return"],
                                  "components": m["components"], "action_counts": m["action_counts"],
                                  "added_bytes_per_s": m["added_bytes_per_s"],
                                  "byte_overhead_ratio": m["byte_overhead_ratio"],
                                  "steps_over_budget": m["steps_over_budget"],
                                  "mean_excess_fraction": m["mean_excess_fraction"],
                                  "max_excess_fraction": m["max_excess_fraction"],
                                  "latency_mean_s": m["latency_mean_s"], "violations": m["violations"]})
            return True
    return CB()


def params_finite(model) -> bool:
    return all(torch.isfinite(p).all().item() for p in model.policy.parameters())


def reproducibility_check(S, base, rc, norm, proxy, pc, steps: int) -> dict:
    out = []
    for _ in range(2):
        env = make_vec_env(S, base, rc, norm, proxy, pc["n_envs"], "repro")
        m = make_model(env, pc, pc["seed"], None)
        m.learn(total_timesteps=steps)
        out.append([p.detach().clone() for p in m.policy.parameters()])
    same = all(torch.equal(a, b) for a, b in zip(*out))
    return {"steps": steps, "parameters_identical": bool(same)}


# ------------------------------------------------------------------------------ analysis helpers
def family_shares(freq: dict) -> dict:
    return {f: float(sum(freq[ACTIONS[i].name] for i in idx)) for f, idx in FAMILIES.items()}


def activity_table(logs: list) -> dict:
    a = np.concatenate([l["action"] for l in logs])
    p = np.concatenate([l["pkts10"] for l in logs])
    out = {}
    for lo, hi, name in ACTIVITY_BINS:
        m = (p >= lo) & (p < hi)
        cnt = np.bincount(a[m], minlength=N_ACTIONS)
        out[name] = {"steps": int(m.sum()),
                     "actions": {ACTIONS[i].name: float(cnt[i] / max(m.sum(), 1)) for i in range(N_ACTIONS)}}
    return out


def mismatch_flags(res: dict, cfg: dict, n: int) -> dict:
    x = res["zero_init"]["all"]
    pd_ = x["privacy"]["paired_difference_cont_minus_ep"]
    se = (pd_["sd"] or 0.0) / np.sqrt(n)
    ep_priv = abs(x["privacy"]["episode"]["mean"])
    bu = x["budget_used"]["paired_difference_cont_minus_ep"]["mean"]
    ob = x["steps_over_budget"]["paired_difference_cont_minus_ep"]["mean"] / 1800.0
    f = {"privacy_diff": pd_["mean"], "privacy_se": se, "episode_privacy": x["privacy"]["episode"]["mean"],
         "budget_use_diff": bu, "over_budget_share_diff": ob}
    f["privacy_flag"] = bool(abs(pd_["mean"]) > cfg["privacy_se"] * se and abs(pd_["mean"]) > cfg["privacy_rel"] * ep_priv)
    f["budget_use_flag"] = bool(abs(bu) > cfg["budget_use_abs"])
    f["over_budget_flag"] = bool(abs(ob) > cfg["over_budget_share_abs"])
    f["any"] = f["privacy_flag"] or f["budget_use_flag"] or f["over_budget_flag"]
    return f


def pool_for(run_dir: Path, base: dict, g3: dict, proxy_file: str, workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                               initargs=(str(run_dir), base, g3, proxy_file))


# ------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/ppo_pilot.yaml")
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args(argv)
    pcfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = yaml.safe_load((REPO / pcfg["base_config"]).read_text(encoding="utf-8"))
    g3 = yaml.safe_load((REPO / pcfg["episode_config"]).read_text(encoding="utf-8"))
    pc = pcfg["ppo"]
    torch.set_num_threads(int(pc["torch_threads"]))
    run_dir = REPO / pcfg["output"]["results_root"] / args.run_id
    ck_dir = REPO / pcfg["output"]["checkpoints_root"] / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    ck_dir.mkdir(parents=True, exist_ok=False)
    workers = int(g3["workers"])
    b = float(pcfg["budget_fraction"])
    t_all = time.perf_counter()
    S = load_setup(base, REPO)
    blocks = S["train_blocks"]
    rc = reward_cfg(base, S, b)
    episodes = episode_set(blocks, g3, base)
    n_ep = int(pcfg["evaluation"]["n_episodes"])
    episodes = episodes[:n_ep]
    jdump(run_dir / "run_meta.json", {
        "run_id": args.run_id, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(), "pilot_config": pcfg, "base_config": base, "episode_config": g3,
        "config_sha256": {str(p): hashlib.sha256((REPO / p).read_bytes()).hexdigest()
                          for p in (pcfg["base_config"], pcfg["episode_config"])} |
                         {str(args.config): hashlib.sha256(args.config.read_bytes()).hexdigest()},
        "reward_config": rc.as_dict(), "b_ref_bytes_per_s": S["b_ref"], "episodes": episodes,
        "versions": {"torch": torch.__version__,
                     "stable_baselines3": __import__("stable_baselines3").__version__,
                     "gymnasium": __import__("gymnasium").__version__},
        "data_used": "training blocks only (no validation, no test)"})
    log = {"rounds": [], "timing": {}, "stop": None}

    def save_log():
        jdump(run_dir / "pilot_summary.json", log)

    # ---------------- round-0 proxy and normaliser (same recipe and seeds as the Gate 3 re-validation)
    t0 = time.perf_counter()
    pool = pool_for(run_dir, base, g3, "none", workers)
    rand = {"name": "uniform_random", "type": "uniform"}
    resA = sorted(pool.map(_rollout_features, [(rand, bi, g3["seeds"]["proxy_data"]) for bi in range(len(blocks))]),
                  key=lambda r: r["block"])
    pool.shutdown()
    raw = np.concatenate([r["raw"] for r in resA])
    norm = ObservationNormaliser.fit(raw, f"uniform-random rollouts over {len(blocks)} training blocks, "
                                          f"seed {g3['seeds']['proxy_data']} ({len(raw)} decisions)")
    jdump(run_dir / "normaliser.json", norm.as_dict())

    def windows_of(res):
        def cat(key):
            return np.concatenate([getattr(blocks[r["block"]], key)[r["idx"]] for r in res])
        return (np.concatenate([r["X"] for r in res]), cat("win_label"), cat("win_kind"), cat("win_fold"), cat("win_row"))

    data = [tuple(np.concatenate([getattr(bl, a) for bl in blocks]) for a in ("win_X0", "win_label", "win_kind", "win_fold", "win_row")),
            windows_of(resA)]
    sources = ["unshaped training windows", f"uniform-random-shaped (seed {g3['seeds']['proxy_data']})"]

    def fit_proxy(datasets, label):
        X, y, k, f, r = (np.concatenate([d[i] for d in datasets]) for i in range(5))
        p = ProxyAttacker(S["rf_params"], base["proxy"]["seed"], S["labels"])
        p.fit(X, y, k, f, label, rows=r)
        return p

    proxies = {0: fit_proxy(data, "P_0 (R3): " + " + ".join(sources))}
    joblib.dump(proxies[0], run_dir / "proxy_r0.joblib")
    ref = REPO / g3["output"]["results_root"] / "20261127_m5_gate3_reval" / "normaliser.json"
    if ref.exists():
        r_ = json.loads(ref.read_text(encoding="utf-8"))
        log["normaliser_matches_gate3_reval"] = bool(np.array_equal(r_["mean"], norm.mean.tolist()) and
                                                     np.array_equal(r_["std"], norm.std.tolist()))
    log["timing"]["round0_setup_s"] = time.perf_counter() - t0
    print(f"round-0 proxy and normaliser ready ({log['timing']['round0_setup_s']:.0f}s)", flush=True)

    # ---------------- reproducibility of PPO training
    t0 = time.perf_counter()
    log["reproducibility"] = reproducibility_check(S, base, rc, norm, proxies[0], pc, int(pcfg["reproducibility"]["steps"]))
    log["timing"]["reproducibility_s"] = time.perf_counter() - t0
    print(f"reproducibility: {log['reproducibility']}", flush=True)
    save_log()
    if not log["reproducibility"]["parameters_identical"]:
        log["stop"] = "reproducibility check failed"
        save_log()
        return 2

    # ---------------- adversarial rounds
    venv = make_vec_env(S, base, rc, norm, proxies[0], pc["n_envs"], "ppo_train_env")
    model = make_model(venv, pc, pc["seed"], None)
    baselines = [sp for sp in list(g3["policies"]) + [g3["diagnostic_policy"]] if sp["name"] in pcfg["evaluation"]["baselines"]]
    for k in range(1, int(pcfg["rounds"]) + 1):
        R = {"round": k, "proxy_trained_against": f"P_{k-1}"}
        rd = run_dir / f"round_{k}"
        rd.mkdir()
        t0 = time.perf_counter()
        from stable_baselines3.common.logger import configure
        model.set_logger(configure(str(rd / "sb3"), ["csv"]))
        eps_log, flags = [], {"nan": False}
        model.learn(total_timesteps=int(pcfg["timesteps_per_round"]), reset_num_timesteps=(k == 1),
                    callback=episode_callback(eps_log, flags))
        model.logger.dump(model.num_timesteps)      # flush the last update's train/* metrics to progress.csv
        ckpt = ck_dir / f"ppo_round{k}.zip"
        model.save(ckpt)
        R["checkpoint"] = ckpt.relative_to(REPO).as_posix()
        R["checkpoint_sha256"] = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        R["timesteps_total"] = int(model.num_timesteps)
        R["training_episodes"] = len(eps_log)
        jdump(rd / "training_episodes.json", eps_log)
        R["training"] = {"return": summarise([e["return"] for e in eps_log]) if eps_log else None,
                         "components": {c: summarise([e["components"][c] for e in eps_log]) for c in eps_log[0]["components"]} if eps_log else None,
                         "last_quarter_return": summarise([e["return"] for e in eps_log[-max(len(eps_log) // 4, 1):]]) if eps_log else None}
        R["timing_train_s"] = time.perf_counter() - t0
        print(f"round {k}: trained {R['timesteps_total']} steps, {len(eps_log)} episodes ({R['timing_train_s']:.0f}s)", flush=True)
        if flags["nan"] or not params_finite(model):
            R["stop"] = "non-finite reward or parameters"
            log["rounds"].append(R)
            log["stop"] = R["stop"]
            save_log()
            return 3
        spec_d = {"name": f"ppo_r{k}_det", "type": "ppo", "path": str(ckpt), "deterministic": True}
        spec_s = {"name": f"ppo_r{k}_sto", "type": "ppo", "path": str(ckpt), "deterministic": False}
        specs_ppo = [spec_s, spec_d]
        spec = spec_s if pcfg["adversarial"]["refit_policy_mode"] == "stochastic" else spec_d

        # evaluate against P_{k-1}
        t0 = time.perf_counter()
        pool = pool_for(run_dir, base, g3, f"proxy_r{k-1}.joblib", workers)
        evB = list(pool.map(_episodes, [(sp, b, episodes) for sp in specs_ppo + baselines]))
        sB = summarise_episodes(evB, [b])
        probs = [sB[f"{spec_s['name']}|{b}"]["action_frequency"][a.name] for a in ACTIONS]   # stochastic policy
        mspec = {"name": f"marginal_matched_r{k}", "type": "marginal", "probs": (np.asarray(probs) / sum(probs)).tolist()}
        evB += list(pool.map(_episodes, [(mspec, b, episodes)]))
        sB = summarise_episodes(evB, [b])
        # mismatch diagnostic (against the proxy the policy was trained with) + activity analysis
        cont = list(pool.map(_continuous, [(sp, b, bi) for sp in specs_ppo for bi in range(len(blocks))]))
        epis = list(pool.map(_episode_steps, [(sp, b, episodes, 0.0) for sp in specs_ppo]))
        pool.shutdown()
        mm = mismatch_analysis(cont, epis, episodes, specs_ppo, [b], base, blocks, S["b_ref"], 0.0)
        jdump(rd / "mismatch.json", mm)
        R["mismatch"] = {sp["name"]: mismatch_flags(mm[f"{sp['name']}|{b}"], pcfg["mismatch_flags"], len(episodes))
                         for sp in specs_ppo}
        R["mismatch"]["any"] = any(v["any"] for v in R["mismatch"].values() if isinstance(v, dict))
        R["activity"] = {e["policy"]: activity_table(e["logs"]) for e in epis}
        R["eval_before_refit"] = sB
        R["marginal_matched_probs"] = mspec["probs"]
        jdump(rd / "eval_before_refit.json", evB)
        R["timing_eval_before_s"] = time.perf_counter() - t0
        print(f"round {k}: evaluated vs P_{k-1}; mismatch flags {R['mismatch']['any']}", flush=True)

        # refit P_k on accumulated data (pi_k-shaped training blocks, deterministic actions)
        t0 = time.perf_counter()
        pool = pool_for(run_dir, base, g3, f"proxy_r{k-1}.joblib", workers)
        resR = sorted(pool.map(_rollout_features, [(spec, bi, int(pcfg["adversarial"]["refit_seed_base"]) + k)
                                                   for bi in range(len(blocks))]), key=lambda r: r["block"])
        resC = sorted(pool.map(_rollout_features, [(spec, bi, int(pcfg["adversarial"]["check_seed_base"]) + k)
                                                   for bi in range(len(blocks))]), key=lambda r: r["block"])
        pool.shutdown()
        data.append(windows_of(resR))
        sources.append(f"pi_{k}-shaped (seed {int(pcfg['adversarial']['refit_seed_base']) + k})")
        proxies[k] = fit_proxy(data, f"P_{k}: " + " + ".join(sources))
        joblib.dump(proxies[k], run_dir / f"proxy_r{k}.joblib")
        ib = {r["block"]: r["idx"] for r in resC}
        xb = {r["block"]: r["X"] for r in resC}
        u_idx = {bi: np.arange(len(bl.win_row)) for bi, bl in enumerate(blocks)}
        u_X = {bi: bl.win_X0 for bi, bl in enumerate(blocks)}
        R["proxy"] = {"sources": proxies[k].fit_info,
                      "on_policy_shaped": {"before": _held_out_metrics(proxies[k - 1], blocks, ib, xb, S["labels"]),
                                           "after": _held_out_metrics(proxies[k], blocks, ib, xb, S["labels"])},
                      "on_unshaped": {"before": _held_out_metrics(proxies[k - 1], blocks, u_idx, u_X, S["labels"]),
                                      "after": _held_out_metrics(proxies[k], blocks, u_idx, u_X, S["labels"])},
                      "policy_trace_byte_overhead_mean_per_block": float(np.mean([r["overhead"] for r in resC]))}
        R["timing_refit_s"] = time.perf_counter() - t0

        # evaluate against P_k (after refit)
        t0 = time.perf_counter()
        pool = pool_for(run_dir, base, g3, f"proxy_r{k}.joblib", workers)
        evA = list(pool.map(_episodes, [(sp, b, episodes) for sp in specs_ppo + baselines + [mspec]]))
        pool.shutdown()
        R["eval_after_refit"] = summarise_episodes(evA, [b])
        jdump(rd / "eval_after_refit.json", evA)
        R["timing_eval_after_s"] = time.perf_counter() - t0
        print(f"round {k}: refit P_{k} and re-evaluated ({R['timing_refit_s'] + R['timing_eval_after_s']:.0f}s)", flush=True)

        # pre-registered stop checks
        st = pcfg["stop"]
        ev = R["eval_before_refit"][f"{spec_s['name']}|{b}"]
        evA_ = R["eval_after_refit"][f"{spec_s['name']}|{b}"]
        evd = R["eval_before_refit"][f"{spec_d['name']}|{b}"]
        tr_counts = {a.name: sum(e["action_counts"][a.name] for e in eps_log) for a in ACTIONS}
        tr_n = max(sum(tr_counts.values()), 1)
        R["training_action_frequency"] = {a: c / tr_n for a, c in tr_counts.items()}
        # collapse is judged on the STOCHASTIC policy (what PPO trains); a near-uniform policy evaluated by
        # argmax shows one action trivially (pilot smoke run), so deterministic shares are reported only
        checks = {"latency_violations": int(max(R["eval_before_refit"][kk]["violations"]["max"]
                                                for kk in R["eval_before_refit"] if kk.startswith("ppo_")) +
                                            max(R["eval_after_refit"][kk]["violations"]["max"]
                                                for kk in R["eval_after_refit"] if kk.startswith("ppo_"))),
                  "max_action_share_stochastic_eval": float(max(ev["action_frequency"].values())),
                  "max_action_share_training": float(max(R["training_action_frequency"].values())),
                  "max_action_share_deterministic_eval": float(max(evd["action_frequency"].values())),
                  "after_refit_return": evA_["return"]["mean"],
                  "after_refit_return_se": evA_["return"]["sd"] / np.sqrt(evA_["return"]["n"])}
        reasons = []
        if checks["latency_violations"] > st["latency_violations"]:
            reasons.append("latency-bound violations")
        if max(checks["max_action_share_stochastic_eval"], checks["max_action_share_training"]) >= st["collapse_action_share"]:
            reasons.append(f"stochastic policy collapsed to one action "
                           f"({max(checks['max_action_share_stochastic_eval'], checks['max_action_share_training']):.3f})")
        if checks["after_refit_return"] < -st["severe_deterioration_se"] * checks["after_refit_return_se"]:
            reasons.append("after refit the policy is worse than no shaping")
        if R["mismatch"]["any"]:
            reasons.append("continuous-operation mismatch outside the Gate 3 noise range")
        R["stop_checks"] = checks
        R["stop_reasons"] = reasons
        log["rounds"].append(R)
        save_log()
        if reasons:
            log["stop"] = f"round {k}: " + "; ".join(reasons)
            save_log()
            print(f"STOP after round {k}: {reasons}", flush=True)
            break
        # next round trains against P_k: install it and restart all episodes
        venv.env_method("set_proxy", proxies[k])
        model._last_obs = venv.reset()
        model._last_episode_starts = np.ones((venv.num_envs,), dtype=bool)
    log["timing"]["total_s"] = time.perf_counter() - t_all
    save_log()
    print(f"done in {log['timing']['total_s']:.0f}s -> {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
