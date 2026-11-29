"""D49 minimum experiment: does the LLM context representation help a PPO traffic-shaping policy?

    .venv/Scripts/python.exe 04_Implementation/run_context_experiment.py --run-id <id> --context-run <context id>
        [--timesteps N]   (smoke runs only; the configured value is used otherwise)

Conditions (same PPO hyperparameters, seed 42, steps, budget draws and episode segments):
  none      - feature-only (unchanged 28-value observation)
  llm       - + TinyLlama/MiniLM embedding of the true operator profile (384 values)
  shuffled  - + embedding of an independently drawn profile (ablation: same inputs, no information)
  numeric   - + the budget fraction (ablation: raw setting instead of the LLM representation)
Each training episode draws its budget level from {0.25, 0.5, 1.0}. The reward proxy is the pilot's
training-only round-0 RF (frozen; no adversarial refits). Evaluation: the fixed 48 validation segments x
3 budgets, stochastic policies with seeded sampling, references (no shaping, uniform, budget-aware heuristic)
and a marginal-matched control of the llm policy. Test data are never loaded.
Outputs (git-ignored): <results_root>/<id>/ and <checkpoints_root>/<id>/; nothing is overwritten.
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

from rl.actions import ACTIONS, N_ACTIONS  # noqa: E402
from rl.context_env import MultiBudgetContextEnv  # noqa: E402
from run_gate3_validation import _W, _init_worker, git_state, jdump, reward_cfg, summarise_episodes  # noqa: E402
from select_checkpoint import assert_validation_unseen, paired, validation_episode_set  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _cfgs():
    return _W["ecfg"], _W["pcfg"]


def _ctx_table(ctx: dict, levels: dict) -> dict[float, np.ndarray]:
    return {float(b): np.asarray(ctx["context"][lvl]["embedding"], dtype=np.float32) for lvl, b in levels.items()}


def _init(pilot_dir: str, base: dict, g3: dict, proxy_file: str, ecfg: dict, pcfg: dict, ctx: dict) -> None:
    _init_worker(pilot_dir, base, g3, proxy_file)          # read-only: normaliser + frozen P_0 of the pilot
    _W.update(ecfg=ecfg, pcfg=pcfg, ctx_table=_ctx_table(ctx, ecfg["context"]["levels"]))


def make_env(blocks_key: str, mode: str, stream: str) -> MultiBudgetContextEnv:
    if blocks_key not in ("train_blocks", "val_blocks"):
        raise ValueError("test data are never used here")
    S, base = _W["S"], _W["base"]
    ecfg, _ = _cfgs()
    cfgs = {float(b): reward_cfg(base, S, float(b)) for b in ecfg["experiment"]["budgets"]}
    return MultiBudgetContextEnv(S[blocks_key], budget_cfgs=cfgs, mode=mode, context_table=_W["ctx_table"],
                                 size_dist=S["size_dist"], sim_cfg=S["sim_cfg"], normaliser=_W["norm"],
                                 proxy=_W["proxy"], warmup_s=base["environment"]["warmup_s"], stream=stream,
                                 policy_warmup_s=base["environment"].get("policy_warmup_s", 0.0))


# ------------------------------------------------------------------------------ training (one process per condition)
def _train(args) -> dict:
    mode, steps, ck_path, log_dir = args
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
    ecfg, pcfg = _cfgs()
    pc = pcfg["ppo"]
    torch.set_num_threads(int(pc["torch_threads"]))
    venv = VecMonitor(DummyVecEnv([(lambda i=i: make_env("train_blocks", mode, f"ctx{i}")) for i in range(pc["n_envs"])]))
    model = PPO(pc["policy"], venv, seed=pc["seed"], device="cpu", verbose=0, n_steps=pc["n_steps"],
                batch_size=pc["batch_size"], n_epochs=pc["n_epochs"], learning_rate=pc["learning_rate"],
                gamma=pc["gamma"], gae_lambda=pc["gae_lambda"], clip_range=pc["clip_range"], ent_coef=pc["ent_coef"],
                vf_coef=pc["vf_coef"], max_grad_norm=pc["max_grad_norm"])
    model.set_logger(configure(str(log_dir), ["csv"]))
    eps, flags = [], {"nan": False}

    class CB(BaseCallback):
        def _on_step(self) -> bool:
            if not np.all(np.isfinite(np.asarray(self.locals["rewards"], dtype="f8"))):
                flags["nan"] = True
                return False
            for info in self.locals["infos"]:
                m = info.get("episode_metrics")
                if m is not None:
                    eps.append({"timesteps": int(self.num_timesteps), "budget": m["budget_fraction"],
                                "return": m["return"], "components": m["components"],
                                "added_bytes_per_s": m["added_bytes_per_s"],
                                "steps_over_budget": m["steps_over_budget"], "violations": m["violations"],
                                "action_counts": m["action_counts"]})
            return True
    t0 = time.perf_counter()
    model.learn(total_timesteps=int(steps), callback=CB())
    model.logger.dump(model.num_timesteps)
    finite = all(torch.isfinite(p).all().item() for p in model.policy.parameters())
    model.save(ck_path)
    return {"mode": mode, "timesteps": int(model.num_timesteps), "train_s": time.perf_counter() - t0,
            "obs_dim": int(venv.observation_space.shape[0]), "n_params": int(sum(p.numel() for p in model.policy.parameters())),
            "nan": flags["nan"], "params_finite": bool(finite), "episodes": eps,
            "checkpoint": str(ck_path), "checkpoint_sha256": hashlib.sha256(Path(str(ck_path) + ".zip").read_bytes()).hexdigest()}


# ------------------------------------------------------------------------------ validation evaluation
def _policy(spec: dict):
    t = spec["type"]
    if t == "constant":
        return lambda obs, rng: int(spec["action"])
    if t == "uniform":
        return lambda obs, rng: int(rng.integers(N_ACTIONS))
    if t == "marginal":
        p = np.asarray(spec["probs"], dtype="f8")
        return lambda obs, rng: int(rng.choice(N_ACTIONS, p=p / p.sum()))
    if t == "heuristic":
        thr, on, off = float(spec["threshold"]), int(spec["action_on"]), int(spec["action_off"])
        return lambda obs, rng: on if obs[19] < thr else off
    if t == "ppo":
        import torch
        from stable_baselines3 import PPO
        model = PPO.load(spec["path"], device="cpu")

        def act(obs, rng):
            with torch.no_grad():
                probs = model.policy.get_distribution(torch.as_tensor(np.asarray(obs, np.float32)[None])
                                                      ).distribution.probs[0].numpy().astype("f8")
            return int(rng.choice(N_ACTIONS, p=probs / probs.sum()))     # stochastic, caller-seeded
        return act
    raise ValueError(t)


def _evaluate(args) -> dict:
    spec, b, episodes = args
    import torch
    torch.set_num_threads(1)
    ecfg, _ = _cfgs()
    v = ecfg["experiment"]["validation"]
    budgets = [float(x) for x in ecfg["experiment"]["budgets"]]
    bi = budgets.index(float(b))
    env = make_env("val_blocks", spec.get("mode", "none"), "ctxval")
    pol = _policy(spec)
    rows = []
    for e in episodes:
        cb = budgets[int(np.random.default_rng([v["context_seed"], e["index"], bi]).integers(len(budgets)))]
        rng = np.random.default_rng([v["policy_seed"], e["index"], bi])
        obs, _ = env.reset(seed=e["seed"], options={"block": e["block"], "start": e["start"], "budget": float(b),
                                                    "context_budget": cb})
        done = False
        while not done:
            obs, r, term, done, info = env.step(pol(obs, rng))
        rows.append({"episode": e["index"], "context_budget": cb, **info["episode_metrics"]})
    return {"policy": spec["name"], "budget": float(b), "episodes": rows}


# ------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--context-run", required=True)
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/llm_context.yaml")
    ap.add_argument("--timesteps", type=int, default=None, help="smoke runs only")
    ap.add_argument("--n-val", type=int, default=None, help="smoke runs only")
    a = ap.parse_args(argv)
    ecfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    pcfg = yaml.safe_load((REPO / ecfg["pilot_config"]).read_text(encoding="utf-8"))
    base = yaml.safe_load((REPO / ecfg["base_config"]).read_text(encoding="utf-8"))
    g3 = yaml.safe_load((REPO / ecfg["episode_config"]).read_text(encoding="utf-8"))
    X, V = ecfg["experiment"], ecfg["experiment"]["validation"]
    steps = int(a.timesteps or X["timesteps"])
    n_val = int(a.n_val or V["n_episodes"])
    rd = REPO / ecfg["output"]["results_root"] / a.run_id
    ckd = REPO / ecfg["output"]["checkpoints_root"] / a.run_id
    if rd.exists() or ckd.exists():
        raise FileExistsError(f"run {a.run_id} exists")
    rd.mkdir(parents=True)
    ckd.mkdir(parents=True)
    ctx_path = REPO / ecfg["output"]["results_root"] / a.context_run / "context.json"
    ctx = json.loads(ctx_path.read_text(encoding="utf-8"))
    pilot_dir = REPO / pcfg_results(pcfg) / ecfg["pilot_run_id"]
    from rl.data import load_setup
    import joblib
    S = load_setup(base, REPO)
    proxy = joblib.load(pilot_dir / X["proxy"])
    unseen = assert_validation_unseen(proxy, S["val_blocks"])
    meta = {"run_id": a.run_id, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "git": git_state(),
            "config": str(a.config), "config_sha256": hashlib.sha256(a.config.read_bytes()).hexdigest(),
            "context_run": a.context_run, "context_sha256": hashlib.sha256(ctx_path.read_bytes()).hexdigest(),
            "pilot_dir": str(pilot_dir), "proxy_sha256": hashlib.sha256((pilot_dir / X["proxy"]).read_bytes()).hexdigest(),
            "timesteps": steps, "n_val": n_val, "smoke": a.timesteps is not None or a.n_val is not None,
            "validation_unseen_check": unseen,
            "data_used": "training blocks for learning; validation blocks for evaluation only; no test data"}
    jdump(rd / "run_meta.json", meta)
    init = (str(pilot_dir), base, g3, X["proxy"], ecfg, pcfg, ctx)
    t0 = time.perf_counter()
    modes = list(X["conditions"])
    with ProcessPoolExecutor(max_workers=len(modes), initializer=_init, initargs=init) as pool:
        tr = list(pool.map(_train, [(m, steps, ckd / f"ppo_{m}", rd / f"sb3_{m}") for m in modes]))
    train = {r["mode"]: r for r in tr}
    jdump(rd / "training.json", train)
    print(f"training done ({time.perf_counter() - t0:.0f}s): " +
          ", ".join(f"{m}: obs {train[m]['obs_dim']}, {train[m]['train_s']:.0f}s, finite {train[m]['params_finite']}"
                    for m in modes), flush=True)

    episodes = validation_episode_set(S["val_blocks"], base, V["episode_seed"], n_val)
    h = V["heuristic"]
    specs = [{"name": f"ppo_{m}", "type": "ppo", "path": str(ckd / f"ppo_{m}.zip"), "mode": m} for m in modes]
    specs += [{"name": "no_shaping", "type": "constant", "action": 0},
              {"name": "uniform_random", "type": "uniform"},
              {"name": "budget_aware_heuristic", "type": "heuristic", **h}]
    budgets = [float(b) for b in X["budgets"]]
    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=int(g3["workers"]), initializer=_init, initargs=init) as pool:
        res = list(pool.map(_evaluate, [(sp, b, episodes) for sp in specs for b in budgets]))
        summ = summarise_episodes(res, budgets)
        marg = [{"name": "marginal_llm", "type": "marginal", "mode": "none",
                 "probs": [summ[f"ppo_llm|{b}"]["action_frequency"][x.name] for x in ACTIONS], "_b": b} for b in budgets]
        res += list(pool.map(_evaluate, [({k: v for k, v in m.items() if k != "_b"}, m["_b"], episodes) for m in marg]))
    jdump(rd / "validation_episodes.json", res)
    summ = summarise_episodes(res, budgets)
    jdump(rd / "validation_summary.json", summ)

    R = {(r["policy"], r["budget"]): np.array([e["return"] for e in r["episodes"]]) for r in res}
    seg = lambda name: np.mean([R[(name, b)] for b in budgets], axis=0)     # per-segment mean over budgets
    comps = {"llm-none": ("ppo_llm", "ppo_none"), "llm-shuffled": ("ppo_llm", "ppo_shuffled"),
             "llm-numeric": ("ppo_llm", "ppo_numeric"), "numeric-none": ("ppo_numeric", "ppo_none"),
             "llm-marginal_llm": ("ppo_llm", "marginal_llm"), "llm-heuristic": ("ppo_llm", "budget_aware_heuristic"),
             "none-heuristic": ("ppo_none", "budget_aware_heuristic")}
    pooled = {k: paired(seg(x), seg(y), V["ci"]) for k, (x, y) in comps.items()}
    per_budget = {k: {str(b): paired(R[(x, b)], R[(y, b)], V["ci"]) for b in budgets} for k, (x, y) in comps.items()}
    prim, abl = pooled["llm-none"], pooled["llm-shuffled"]
    viol = {f"{p}|{b}": {"episodes_over_budget": summ[f"{p}|{b}"]["episodes_with_budget_violation"],
                         "latency_violations": float(summ[f"{p}|{b}"]["violations"]["mean"]) * n_val}
            for p in {r["policy"] for r in res} for b in budgets}
    decision = {"context_benefit_supported": bool(prim["ci"][0] > 0 and abl["ci"][0] > 0),
                "primary_llm_minus_none": prim, "ablation_llm_minus_shuffled": abl,
                "llm_minus_numeric": pooled["llm-numeric"], "rule": X["decision_rule"].strip()}
    out = {"meta": meta, "training": {m: {k: v for k, v in train[m].items() if k != "episodes"} for m in modes},
           "pooled_over_budgets": pooled, "per_budget": per_budget, "violations": viol, "decision": decision,
           "timing": {"train_s": t1 - t0, "eval_s": time.perf_counter() - t1}}
    jdump(rd / "experiment_summary.json", out)
    print(json.dumps({k: {"mean": v["mean"], "se": v["se"], "ci": v["ci"]} for k, v in pooled.items()}, indent=1))
    print("context benefit supported:", decision["context_benefit_supported"], f"-> {rd}")
    return 0


def pcfg_results(pcfg) -> str:
    return "05_Experiments/results/ppo_shaping"


if __name__ == "__main__":
    raise SystemExit(main())
