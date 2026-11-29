"""D48.4: read-only reward signal-to-noise diagnostic of the Gate 4 pilot (no training, no change to the reward,
observation, actions, PPO hyperparameters or environment).

    .venv/Scripts/python.exe 04_Implementation/diagnose_reward_snr.py --run-id <diagnostic run id>

Uses the pilot checkpoint, proxies, normaliser and logs (read only) and TRAINING segments only. Writes
``<results_root>/<run_id>/diagnostic.json`` (git-ignored).

1  advantages: GAE(gamma, lambda) of the analysed checkpoint on 32 fixed training segments against the proxy
   it was trained with; mean, sd, per-action conditional means with t-statistics (signal-to-noise)
2  reward variance: per-episode returns (pilot logs) and per-window privacy contributions
3  delayed credit: share of steps carrying a privacy reward, share of decisions inside a reward window, delay
   from a decision to the end of the window it can affect, and the discount over that delay
4  value function: explained variance of lambda-returns (and the SB3-logged values)
5  action-wise contributions: privacy of each constant action against P_0 and P_3
6  padding exploitation: padding credit before / after the refits
7  detectability: hand-made context rules vs their marginal-matched controls (paired), and the minimal
   detectable effect of the pilot's PPO-vs-marginal comparison
"""
from __future__ import annotations

import argparse
import csv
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
from run_gate3_validation import (_episodes, _init_worker, episode_set, jdump, reward_cfg,  # noqa: E402
                                  summarise, summarise_episodes)
from select_checkpoint import paired  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def gae(rew, val, last_val, gamma, lam):
    adv = np.zeros(len(rew))
    nxt, run = last_val, 0.0
    for t in range(len(rew) - 1, -1, -1):
        delta = rew[t] + gamma * nxt - val[t]
        run = delta + gamma * lam * run
        adv[t] = run
        nxt = val[t]
    return adv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/ppo_extension.yaml")
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args(argv)
    ecfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    pcfg = yaml.safe_load((REPO / ecfg["pilot_config"]).read_text(encoding="utf-8"))
    base = yaml.safe_load((REPO / pcfg["base_config"]).read_text(encoding="utf-8"))
    g3 = yaml.safe_load((REPO / pcfg["episode_config"]).read_text(encoding="utf-8"))
    dc = ecfg["diagnostics"]
    torch.set_num_threads(1)
    pilot = REPO / ecfg["output"]["results_root"] / ecfg["pilot_run_id"]
    ckdir = REPO / ecfg["output"]["checkpoints_root"] / ecfg["pilot_run_id"]
    out_dir = REPO / ecfg["output"]["results_root"] / a.run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    S = load_setup(base, REPO)
    b = float(pcfg["budget_fraction"])
    rc = reward_cfg(base, S, b)
    norm = ObservationNormaliser.from_dict(json.loads((pilot / "normaliser.json").read_text(encoding="utf-8")))
    episodes = episode_set(S["train_blocks"], g3, base)[: int(pcfg["evaluation"]["n_episodes"])]
    D = {"run_id": a.run_id, "source_pilot": ecfg["pilot_run_id"], "data": "training segments only", "read_only": True}

    # ---------------- 1, 3, 4: per-step rollouts of the analysed checkpoint against its training proxy
    from stable_baselines3 import PPO
    k = int(dc["checkpoint_round"])
    model = PPO.load(ckdir / f"ppo_round{k}.zip", device="cpu")
    proxy = joblib.load(pilot / f"proxy_r{int(dc['proxy_round'])}.joblib")
    env = ShapingEnv(S["train_blocks"], size_dist=S["size_dist"], sim_cfg=S["sim_cfg"], reward_cfg=rc, normaliser=norm,
                     proxy=proxy, warmup_s=base["environment"]["warmup_s"], stream="gate3")
    gamma, lam = float(dc["gamma"]), float(dc["gae_lambda"])
    A, RET, V, ACT, PRIV, INWIN, DELAY = [], [], [], [], [], [], []
    win_contrib, ep_returns = [], []
    for e in episodes[: int(dc["n_episodes"])]:
        rng = np.random.default_rng([int(g3["seeds"]["policy"]), e["index"]])
        obs, _ = env.reset(seed=e["seed"], options={"block": e["block"], "start": e["start"]})
        sess = env.session
        blk = sess.block
        ws, we = blk.win_start[sess.win_idx], blk.win_end[sess.win_idx]
        obs_l, act_l, rew_l, priv_l, t_l = [], [], [], [], []
        done = False
        while not done:
            with torch.no_grad():
                probs = model.policy.get_distribution(torch.as_tensor(obs[None])).distribution.probs[0].numpy().astype("f8")
            act = int(rng.choice(N_ACTIONS, p=probs / probs.sum()))
            obs_l.append(obs)
            t_l.append(sess.t)
            obs, r, _, done, info = env.step(act)
            act_l.append(act)
            rew_l.append(r)
            priv_l.append(info["components"]["privacy"])
        with torch.no_grad():
            vals = model.policy.predict_values(torch.as_tensor(np.asarray(obs_l))).numpy().ravel()
            last = float(model.policy.predict_values(torch.as_tensor(obs[None])).numpy().ravel()[0])  # truncation bootstrap
        rew = np.asarray(rew_l)
        adv = gae(rew, vals, last, gamma, lam)
        A.append(adv)
        RET.append(adv + vals)
        V.append(vals)
        ACT.append(np.asarray(act_l))
        PRIV.append(np.asarray(priv_l))
        tt = np.asarray(t_l)
        inside = np.zeros(len(tt), dtype=bool)
        delay = np.full(len(tt), np.nan)
        for s_, e_ in zip(ws, we):              # windows of a capture never overlap (M3)
            m = (tt >= s_) & (tt < e_)
            inside |= m
            delay[m] = e_ - tt[m]
        INWIN.append(inside)
        DELAY.append(delay)
        win_contrib += [w["p0"] - w["p_pi"] for w in sess.window_log]
        ep_returns.append(float(rew.sum()))
    A, RET, V, ACT = (np.concatenate(x) for x in (A, RET, V, ACT))
    PRIV, INWIN, DELAY = np.concatenate(PRIV), np.concatenate(INWIN), np.concatenate(DELAY)
    an = (A - A.mean()) / A.std()
    per_action = {}
    for i in range(N_ACTIONS):
        m = ACT == i
        if m.sum() > 1:
            per_action[ACTIONS[i].name] = {"n": int(m.sum()), "mean_adv": float(A[m].mean()), "sd_adv": float(A[m].std(ddof=1)),
                                           "t_stat": float(A[m].mean() / (A[m].std(ddof=1) / np.sqrt(m.sum()))),
                                           "mean_normalised_adv": float(an[m].mean())}
    d = DELAY[INWIN]
    D["advantages"] = {"checkpoint": f"ppo_round{k}", "proxy": f"P_{dc['proxy_round']}", "episodes": int(dc["n_episodes"]),
                       "steps": int(len(A)), "gamma": gamma, "gae_lambda": lam,
                       "mean": float(A.mean()), "sd": float(A.std()), "snr_mean_over_sd": float(abs(A.mean()) / A.std()),
                       "per_action": per_action,
                       "max_abs_per_action_normalised": float(max(abs(v["mean_normalised_adv"]) for v in per_action.values()))}
    ev = 1.0 - np.var(RET - V) / np.var(RET)
    D["value_function"] = {"explained_variance_lambda_returns": float(ev), "return_sd": float(RET.std()),
                           "residual_sd": float((RET - V).std())}
    wc = np.asarray(win_contrib)
    D["reward_variance"] = {"episode_return": summarise(ep_returns),
                            "window_privacy_contribution": {**summarise(wc), "share_zero": float((wc == 0).mean()),
                                                             "share_negative": float((wc < 0).mean()),
                                                             "n_windows": int(len(wc))}}
    D["credit_assignment"] = {"share_steps_with_privacy_reward": float((PRIV != 0).mean()),
                              "share_decisions_inside_a_reward_window": float(INWIN.mean()),
                              "delay_to_window_end_s": summarise(d) if len(d) else None,
                              "discount_at_mean_delay": float(gamma ** np.nanmean(d)) if len(d) else None,
                              "discount_at_max_delay": float(gamma ** np.nanmax(d)) if len(d) else None}
    # pilot logs: per-episode training return variance and SB3 explained variance
    logs = {}
    for r in (1, 2, 3):
        tr = json.loads((pilot / f"round_{r}" / "training_episodes.json").read_text(encoding="utf-8"))
        with (pilot / f"round_{r}" / "sb3" / "progress.csv").open(encoding="utf-8") as fh:
            ev_sb3 = [float(x["train/explained_variance"]) for x in csv.DictReader(fh) if x.get("train/explained_variance")]
        logs[f"round_{r}"] = {"training_return": summarise([x["return"] for x in tr]),
                              "privacy": summarise([x["components"]["privacy"] for x in tr]),
                              "sb3_explained_variance": summarise(ev_sb3) if ev_sb3 else None}
    D["pilot_logs"] = logs
    D["timing_rollouts_s"] = time.perf_counter() - t0
    print(f"advantage / credit diagnostics done ({D['timing_rollouts_s']:.0f}s)", flush=True)

    # ---------------- 5, 6, 7: constant actions and context rules on the 64 fixed training segments
    workers = int(g3["workers"])
    consts = [{"name": f"const_{ac.name}", "type": "constant", "action": ac.index} for ac in ACTIONS]
    rules = list(dc["context_rules"])
    D["constant_actions"] = {}
    for pr in dc["constant_actions_vs_proxy_rounds"]:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(str(pilot), base, g3, f"proxy_r{pr}.joblib")) as pool:
            res = list(pool.map(_episodes, [(sp, b, episodes) for sp in consts + (rules if pr == 3 else [])]))
            ssum = summarise_episodes(res, [b])
            D["constant_actions"][f"P_{pr}"] = {sp["name"]: {"privacy": ssum[f"{sp['name']}|{b}"]["components"]["privacy"],
                                                              "return": ssum[f"{sp['name']}|{b}"]["return"],
                                                              "added_bytes_per_s": ssum[f"{sp['name']}|{b}"]["added_bytes_per_s"]}
                                                for sp in consts}
            if pr == 3:
                by = {r_["policy"]: np.array([x["return"] for x in r_["episodes"]]) for r_ in res}
                margs = []
                for sp in rules:
                    f_ = ssum[f"{sp['name']}|{b}"]["action_frequency"]
                    pr_ = np.array([f_[ac.name] for ac in ACTIONS])
                    margs.append({"name": f"marginal_{sp['name']}", "type": "marginal", "probs": (pr_ / pr_.sum()).tolist()})
                res2 = list(pool.map(_episodes, [(sp, b, episodes) for sp in margs]))
                by.update({r_["policy"]: np.array([x["return"] for x in r_["episodes"]]) for r_ in res2})
                D["context_rules"] = {sp["name"]: {"return": float(by[sp["name"]].mean()),
                                                   "marginal_return": float(by[m["name"]].mean()),
                                                   "marginal_probs": m["probs"],
                                                   "delta_R_context": paired(by[sp["name"]], by[m["name"]])}
                                      for sp, m in zip(rules, margs)}
    # minimal detectable effect of the pilot comparison PPO(stochastic) - marginal-matched (80 % power, 5 % two-sided)
    mde = {}
    for r in (1, 2, 3):
        ev_ = json.loads((pilot / f"round_{r}" / "eval_before_refit.json").read_text(encoding="utf-8"))
        by = {x["policy"]: np.array([y["return"] for y in x["episodes"]]) for x in ev_}
        pdiff = paired(by[f"ppo_r{r}_sto"], by[f"marginal_matched_r{r}"])
        mde[f"round_{r}"] = {"paired": pdiff, "mde_80pct_power": float(2.8 * pdiff["se"])}
    D["detectability"] = mde
    D["timing_total_s"] = time.perf_counter() - t0
    jdump(out_dir / "diagnostic.json", D)
    print(f"done in {D['timing_total_s']:.0f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
