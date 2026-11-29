"""Milestone 5, Gate 4 EXTENSION (D48.1-D48.6): three more adversarial rounds of ~1M steps, continued from the
Gate 4 pilot checkpoint, then validation checkpoint selection (D48.3).

    .venv/Scripts/python.exe 04_Implementation/train_ppo_extension.py --run-id <id>

Frozen environment / reward / PPO hyperparameters; b = 0.5; seed 42. Training blocks for learning and proxy
refits; validation blocks ONLY for the final checkpoint selection; no test data. Stochastic policy sampling is
the primary evaluation and refit-traffic mode; argmax is reported separately (never pooled).

Integrity steps before training:
  * the pilot's refit data are regenerated from their recorded seeds and the rebuilt P_0..P_3 must give
    identical scores to the saved pilot proxies (reproducibility; the extension continues from P_3);
  * two continuations of 16,384 steps from the same checkpoint and seed must give identical parameters.
Outputs (git-ignored): <results_root>/<run_id>/ and <checkpoints_root>/<run_id>/; pilot outputs untouched.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from rl.actions import ACTIONS  # noqa: E402
from rl.data import load_setup  # noqa: E402
from rl.observation import ObservationNormaliser  # noqa: E402
from rl.proxy import ProxyAttacker  # noqa: E402
from run_gate3_validation import (_continuous, _episode_steps, _episodes, _held_out_metrics,  # noqa: E402
                                  _rollout_features, episode_set, git_state, jdump, mismatch_analysis,
                                  reward_cfg, summarise, summarise_episodes)
from select_checkpoint import (assert_validation_unseen, evaluate_checkpoints, paired,  # noqa: E402
                               validation_episode_set)
from train_ppo_pilot import (activity_table, episode_callback, make_vec_env, mismatch_flags,  # noqa: E402
                             params_finite, pool_for)

REPO = Path(__file__).resolve().parents[1]


def returns_by_policy(ev: list) -> dict:
    return {r["policy"]: np.array([e["return"] for e in r["episodes"]]) for r in ev}


def same_scores(p, q, blocks) -> bool:
    """Two proxies agree exactly on every unshaped training window (both folds' models exercised)."""
    for bl in blocks:
        for kind in np.unique(bl.win_kind):
            m = bl.win_kind == kind
            if not np.array_equal(p.p_true(bl.win_X0[m], bl.win_label[m], str(kind), bl.win_fold[m], rows=bl.win_row[m]),
                                  q.p_true(bl.win_X0[m], bl.win_label[m], str(kind), bl.win_fold[m], rows=bl.win_row[m])):
                return False
    return True


def load_model(path, env, seed: int):
    from stable_baselines3 import PPO
    m = PPO.load(path, env=env, device="cpu")
    m.set_random_seed(seed)
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/ppo_extension.yaml")
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args(argv)
    ecfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    pcfg = yaml.safe_load((REPO / ecfg["pilot_config"]).read_text(encoding="utf-8"))
    base = yaml.safe_load((REPO / pcfg["base_config"]).read_text(encoding="utf-8"))
    g3 = yaml.safe_load((REPO / pcfg["episode_config"]).read_text(encoding="utf-8"))
    pc = pcfg["ppo"]
    torch.set_num_threads(int(pc["torch_threads"]))
    res_root = REPO / ecfg["output"]["results_root"]
    ck_root = REPO / ecfg["output"]["checkpoints_root"]
    pilot_dir, pilot_ck = res_root / ecfg["pilot_run_id"], ck_root / ecfg["pilot_run_id"]
    run_dir, ck_dir = res_root / args.run_id, ck_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    ck_dir.mkdir(parents=True, exist_ok=False)
    workers = int(g3["workers"])
    b = float(pcfg["budget_fraction"])
    seed = int(ecfg["resume_seed"])
    t_all = time.perf_counter()
    S = load_setup(base, REPO)
    blocks = S["train_blocks"]
    rc = reward_cfg(base, S, b)
    episodes = episode_set(blocks, g3, base)[: int(ecfg["evaluation"]["n_episodes"])]
    shutil.copyfile(pilot_dir / "normaliser.json", run_dir / "normaliser.json")       # identical training-only normaliser
    norm = ObservationNormaliser.from_dict(json.loads((run_dir / "normaliser.json").read_text(encoding="utf-8")))
    resume = pilot_ck / ecfg["resume_checkpoint"]
    jdump(run_dir / "run_meta.json", {
        "run_id": args.run_id, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(), "extension_config": ecfg, "pilot_config": pcfg, "base_config": base, "episode_config": g3,
        "config_sha256": {str(p): hashlib.sha256((REPO / p).read_bytes()).hexdigest()
                          for p in (ecfg["pilot_config"], pcfg["base_config"], pcfg["episode_config"])} |
                         {str(args.config): hashlib.sha256(args.config.read_bytes()).hexdigest()},
        "resume_checkpoint": resume.relative_to(REPO).as_posix(),
        "resume_checkpoint_sha256": hashlib.sha256(resume.read_bytes()).hexdigest(),
        "reward_config": rc.as_dict(), "b_ref_bytes_per_s": S["b_ref"], "episodes": episodes,
        "data_used": "training blocks for learning / refits / evaluation; validation blocks only for checkpoint selection"})
    log = {"rounds": [], "timing": {}, "stop": None, "integrity": {}}

    def save_log():
        jdump(run_dir / "extension_summary.json", log)

    # ---------------- rebuild the pilot's refit data and proxies from recorded seeds
    t0 = time.perf_counter()

    def windows_of(res):
        def cat(key):
            return np.concatenate([getattr(blocks[r["block"]], key)[r["idx"]] for r in res])
        return (np.concatenate([r["X"] for r in res]), cat("win_label"), cat("win_kind"), cat("win_fold"), cat("win_row"))

    def fit_proxy(datasets, label):
        X, y, k_, f, r = (np.concatenate([d[i] for d in datasets]) for i in range(5))
        p = ProxyAttacker(S["rf_params"], base["proxy"]["seed"], S["labels"])
        p.fit(X, y, k_, f, label, rows=r)
        return p

    pool = pool_for(run_dir, base, g3, "none", workers)
    rand = {"name": "uniform_random", "type": "uniform"}
    resA = sorted(pool.map(_rollout_features, [(rand, bi, g3["seeds"]["proxy_data"]) for bi in range(len(blocks))]),
                  key=lambda r: r["block"])
    data = [tuple(np.concatenate([getattr(bl, a) for bl in blocks]) for a in ("win_X0", "win_label", "win_kind", "win_fold", "win_row")),
            windows_of(resA)]
    sources = ["unshaped training windows", f"uniform-random-shaped (seed {g3['seeds']['proxy_data']})"]
    rebuilt_ok = {}
    proxies = {0: fit_proxy(data, "P_0 (rebuilt)")}
    rebuilt_ok[0] = same_scores(proxies[0], joblib.load(pilot_dir / "proxy_r0.joblib"), blocks)
    for k in (1, 2, 3):
        sp = {"name": f"ppo_r{k}_sto", "type": "ppo", "path": str(pilot_ck / f"ppo_round{k}.zip"), "deterministic": False}
        sd = int(pcfg["adversarial"]["refit_seed_base"]) + k
        resR = sorted(pool.map(_rollout_features, [(sp, bi, sd) for bi in range(len(blocks))]), key=lambda r: r["block"])
        data.append(windows_of(resR))
        sources.append(f"pi_{k}-shaped (pilot, seed {sd})")
        proxies[k] = fit_proxy(data, f"P_{k} (rebuilt): " + " + ".join(sources))
        rebuilt_ok[k] = same_scores(proxies[k], joblib.load(pilot_dir / f"proxy_r{k}.joblib"), blocks)
    pool.shutdown()
    joblib.dump(proxies[3], run_dir / "proxy_r3.joblib")
    log["integrity"]["pilot_proxies_rebuilt_identical"] = {f"P_{k}": v for k, v in rebuilt_ok.items()}
    log["timing"]["rebuild_s"] = time.perf_counter() - t0
    print(f"pilot proxies rebuilt: {rebuilt_ok} ({log['timing']['rebuild_s']:.0f}s)", flush=True)
    save_log()
    if not all(rebuilt_ok.values()):
        log["stop"] = "reproducibility failure: rebuilt pilot proxies differ from the saved ones"
        save_log()
        return 2

    # ---------------- continuation reproducibility
    t0 = time.perf_counter()
    params = []
    for _ in range(2):
        venv_r = make_vec_env(S, base, rc, norm, proxies[3], pc["n_envs"], "repro")
        m = load_model(resume, venv_r, seed)
        m.learn(total_timesteps=int(ecfg["reproducibility"]["steps"]), reset_num_timesteps=False)
        params.append([p.detach().clone() for p in m.policy.parameters()])
    log["integrity"]["continuation_reproducible"] = bool(all(torch.equal(x, y) for x, y in zip(*params)))
    log["timing"]["reproducibility_s"] = time.perf_counter() - t0
    print(f"continuation reproducible: {log['integrity']['continuation_reproducible']}", flush=True)
    save_log()
    if not log["integrity"]["continuation_reproducible"]:
        log["stop"] = "reproducibility failure: continuation not deterministic"
        save_log()
        return 2

    # ---------------- extension rounds
    venv = make_vec_env(S, base, rc, norm, proxies[3], pc["n_envs"], "ppo_ext_env")
    model = load_model(resume, venv, seed)
    log["resume_num_timesteps"] = int(model.num_timesteps)
    names = set(ecfg["evaluation"]["policies"])
    baselines = [sp for sp in list(g3["policies"]) + [g3["diagnostic_policy"]] if sp["name"] in names]
    for k in ecfg["rounds"]:
        R = {"round": k, "proxy_trained_against": f"P_{k-1}"}
        rd = run_dir / f"round_{k}"
        rd.mkdir()
        t0 = time.perf_counter()
        from stable_baselines3.common.logger import configure
        model.set_logger(configure(str(rd / "sb3"), ["csv"]))
        eps_log, flags = [], {"nan": False}
        model.learn(total_timesteps=int(ecfg["timesteps_per_round"]), reset_num_timesteps=False,
                    callback=episode_callback(eps_log, flags))
        model.logger.dump(model.num_timesteps)
        ckpt = ck_dir / f"ppo_round{k}.zip"
        model.save(ckpt)
        R.update({"checkpoint": ckpt.relative_to(REPO).as_posix(), "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                  "timesteps_total": int(model.num_timesteps), "training_episodes": len(eps_log)})
        jdump(rd / "training_episodes.json", eps_log)
        R["training"] = {"return": summarise([e["return"] for e in eps_log]),
                         "components": {c: summarise([e["components"][c] for e in eps_log]) for c in eps_log[0]["components"]},
                         "last_quarter_return": summarise([e["return"] for e in eps_log[-max(len(eps_log) // 4, 1):]])}
        tr_counts = {a.name: sum(e["action_counts"][a.name] for e in eps_log) for a in ACTIONS}
        R["training_action_frequency"] = {a: c / max(sum(tr_counts.values()), 1) for a, c in tr_counts.items()}
        R["timing_train_s"] = time.perf_counter() - t0
        print(f"round {k}: trained to {R['timesteps_total']} steps, {len(eps_log)} episodes ({R['timing_train_s']:.0f}s)", flush=True)
        if flags["nan"] or not params_finite(model):
            R["stop_reasons"] = ["non-finite reward or parameters"]
            log["rounds"].append(R)
            log["stop"] = f"round {k}: non-finite reward or parameters"
            save_log()
            break
        spec_s = {"name": f"ppo_r{k}_sto", "type": "ppo", "path": str(ckpt), "deterministic": False}
        spec_d = {"name": f"ppo_r{k}_det", "type": "ppo", "path": str(ckpt), "deterministic": True}

        # evaluate against P_{k-1}; marginal-matched from the stochastic policy's evaluation actions
        t0 = time.perf_counter()
        pool = pool_for(run_dir, base, g3, f"proxy_r{k-1}.joblib", workers)
        evB = list(pool.map(_episodes, [(sp, b, episodes) for sp in [spec_s, spec_d] + baselines]))
        sB = summarise_episodes(evB, [b])
        probs = np.array([sB[f"{spec_s['name']}|{b}"]["action_frequency"][a.name] for a in ACTIONS])
        mspec = {"name": f"marginal_matched_r{k}", "type": "marginal", "probs": (probs / probs.sum()).tolist()}
        evB += list(pool.map(_episodes, [(mspec, b, episodes)]))
        cont = list(pool.map(_continuous, [(sp, b, bi) for sp in (spec_s, spec_d) for bi in range(len(blocks))]))
        epis = list(pool.map(_episode_steps, [(sp, b, episodes, 0.0) for sp in (spec_s, spec_d)]))
        pool.shutdown()
        mm = mismatch_analysis(cont, epis, episodes, [spec_s, spec_d], [b], base, blocks, S["b_ref"], 0.0)
        jdump(rd / "mismatch.json", mm)
        R["mismatch"] = {sp["name"]: mismatch_flags(mm[f"{sp['name']}|{b}"], ecfg["mismatch_flags"], len(episodes))
                         for sp in (spec_s, spec_d)}
        R["mismatch"]["any"] = any(v["any"] for v in R["mismatch"].values() if isinstance(v, dict))
        R["activity"] = {e["policy"]: activity_table(e["logs"]) for e in epis}
        R["eval_before_refit"] = summarise_episodes(evB, [b])
        R["marginal_matched_probs"] = mspec["probs"]
        jdump(rd / "eval_before_refit.json", evB)
        R["timing_eval_before_s"] = time.perf_counter() - t0

        # refit P_k (accumulated, stochastic-policy traffic) + held-out check
        t0 = time.perf_counter()
        pool = pool_for(run_dir, base, g3, f"proxy_r{k-1}.joblib", workers)
        resR = sorted(pool.map(_rollout_features, [(spec_s, bi, int(pcfg["adversarial"]["refit_seed_base"]) + k)
                                                   for bi in range(len(blocks))]), key=lambda r: r["block"])
        resC = sorted(pool.map(_rollout_features, [(spec_s, bi, int(pcfg["adversarial"]["check_seed_base"]) + k)
                                                   for bi in range(len(blocks))]), key=lambda r: r["block"])
        resCd = sorted(pool.map(_rollout_features, [(spec_d, bi, int(pcfg["adversarial"]["check_seed_base"]) + k)
                                                    for bi in range(len(blocks))]), key=lambda r: r["block"])
        pool.shutdown()
        data.append(windows_of(resR))
        sources.append(f"pi_{k}-shaped (stochastic, seed {int(pcfg['adversarial']['refit_seed_base']) + k})")
        proxies[k] = fit_proxy(data, f"P_{k}: " + " + ".join(sources))
        joblib.dump(proxies[k], run_dir / f"proxy_r{k}.joblib")
        u_idx = {bi: np.arange(len(bl.win_row)) for bi, bl in enumerate(blocks)}
        u_X = {bi: bl.win_X0 for bi, bl in enumerate(blocks)}
        R["proxy"] = {"sources": proxies[k].fit_info}
        for label, rs_ in (("on_policy_shaped", resC), ("on_argmax_shaped", resCd)):
            ib = {r["block"]: r["idx"] for r in rs_}
            xb = {r["block"]: r["X"] for r in rs_}
            R["proxy"][label] = {"before": _held_out_metrics(proxies[k - 1], blocks, ib, xb, S["labels"]),
                                 "after": _held_out_metrics(proxies[k], blocks, ib, xb, S["labels"])}
        R["proxy"]["on_unshaped"] = {"before": _held_out_metrics(proxies[k - 1], blocks, u_idx, u_X, S["labels"]),
                                     "after": _held_out_metrics(proxies[k], blocks, u_idx, u_X, S["labels"])}
        R["timing_refit_s"] = time.perf_counter() - t0

        # re-evaluate against P_k
        t0 = time.perf_counter()
        pool = pool_for(run_dir, base, g3, f"proxy_r{k}.joblib", workers)
        evA = list(pool.map(_episodes, [(sp, b, episodes) for sp in [spec_s, spec_d] + baselines + [mspec]]))
        pool.shutdown()
        R["eval_after_refit"] = summarise_episodes(evA, [b])
        jdump(rd / "eval_after_refit.json", evA)
        R["timing_eval_after_s"] = time.perf_counter() - t0

        # paired comparisons (stochastic primary; argmax secondary, never pooled)
        R["paired"] = {}
        for phase, ev in (("before_refit", evB), ("after_refit", evA)):
            rb = returns_by_policy(ev)
            R["paired"][phase] = {
                "stochastic": {o: paired(rb[spec_s["name"]], rb[o]) for o in
                               (mspec["name"], "uniform_random", "budget_aware_heuristic", "no_shaping")},
                "argmax": {o: paired(rb[spec_d["name"]], rb[o]) for o in
                           (mspec["name"], "uniform_random", "budget_aware_heuristic", "no_shaping")}}

        # pre-registered stop checks (D48.6)
        st = ecfg["stop"]
        ev_s = R["eval_before_refit"][f"{spec_s['name']}|{b}"]
        evA_s = R["eval_after_refit"][f"{spec_s['name']}|{b}"]
        ppo_keys = [kk for kk in list(R["eval_before_refit"]) + list(R["eval_after_refit"]) if kk.startswith("ppo_")]
        lat = int(max(max(R["eval_before_refit"][kk]["violations"]["max"] for kk in R["eval_before_refit"] if kk.startswith("ppo_")),
                      max(R["eval_after_refit"][kk]["violations"]["max"] for kk in R["eval_after_refit"] if kk.startswith("ppo_"))))
        over_s = float(max(ev_s["budget_violation_duration_s"]["max"], evA_s["budget_violation_duration_s"]["max"]))
        over_d = float(R["eval_before_refit"][f"{spec_d['name']}|{b}"]["budget_violation_duration_s"]["max"])
        checks = {"latency_violations": lat, "max_seconds_over_budget_stochastic": over_s,
                  "max_seconds_over_budget_argmax_secondary": over_d,
                  "max_action_share_stochastic_eval": float(max(ev_s["action_frequency"].values())),
                  "max_action_share_training": float(max(R["training_action_frequency"].values())),
                  "max_action_share_argmax_eval": float(max(R["eval_before_refit"][f"{spec_d['name']}|{b}"]["action_frequency"].values())),
                  "after_refit_return": evA_s["return"]["mean"],
                  "after_refit_return_se": evA_s["return"]["sd"] / np.sqrt(evA_s["return"]["n"]),
                  "ppo_policies_checked": sorted(set(ppo_keys))}
        reasons = []
        if lat > st["latency_violations"]:
            reasons.append("latency-bound violations")
        if over_s > st["budget_violation_seconds"]:
            reasons.append(f"budget violation by the stochastic policy ({over_s:.0f} s over budget in an episode)")
        if max(checks["max_action_share_stochastic_eval"], checks["max_action_share_training"]) >= st["collapse_action_share"]:
            reasons.append("stochastic policy collapsed to one action")
        if checks["after_refit_return"] < -st["severe_deterioration_se"] * checks["after_refit_return_se"]:
            reasons.append("after refit the policy is worse than no shaping")
        if R["mismatch"]["any"]:
            reasons.append("continuous-operation mismatch outside the Gate 3 noise range")
        R["stop_checks"], R["stop_reasons"] = checks, reasons
        log["rounds"].append(R)
        save_log()
        print(f"round {k}: evaluated, refit P_{k}; stop reasons: {reasons or 'none'}", flush=True)
        if reasons:
            log["stop"] = f"round {k}: " + "; ".join(reasons)
            save_log()
            break
        venv.env_method("set_proxy", proxies[k])
        model._last_obs = venv.reset()
        model._last_episode_starts = np.ones((venv.num_envs,), dtype=bool)

    # ---------------- validation checkpoint selection (D48.3) with ONE frozen training-only proxy
    t0 = time.perf_counter()
    final_k = max(proxies)
    final = f"proxy_r{final_k}.joblib"
    log["validation"] = {"frozen_proxy": final, "unseen_check": assert_validation_unseen(proxies[final_k], S["val_blocks"])}
    cks = {}
    for k in ecfg["validation"]["checkpoints"]:
        p = (pilot_ck if k <= 3 else ck_dir) / f"ppo_round{k}.zip"
        if p.exists():
            cks[k] = str(p)
    veps = validation_episode_set(S["val_blocks"], base, ecfg["validation"]["episode_seed"], ecfg["validation"]["n_episodes"])
    pool = pool_for(run_dir, base, g3, final, workers)
    sel = evaluate_checkpoints(pool, cks, b, veps, ecfg["validation"])
    pool.shutdown()
    jdump(run_dir / "validation_selection.json", sel)
    log["validation"].update({"selected": sel["selected"], "selected_ci_excludes_zero": sel["selected_ci_excludes_zero"],
                              "delta_R_context": {k: v["delta_R_context"] for k, v in sel["per_checkpoint"].items()},
                              "eligible": {k: v["eligible"] for k, v in sel["per_checkpoint"].items()}})
    log["timing"]["validation_s"] = time.perf_counter() - t0
    log["timing"]["total_s"] = time.perf_counter() - t_all
    save_log()
    print(f"validation selection: checkpoint {sel['selected']}; done in {log['timing']['total_s']:.0f}s -> {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
