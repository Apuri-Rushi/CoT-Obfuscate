"""CC-PPO Stage 1 / Stage 2 runner (D50). Pre-registration: 07_Documentation/cc_ppo_preregistration.md.

    .venv/Scripts/python.exe 04_Implementation/run_cc_experiment.py --run-id <id> --stage0 <stage0 id> \
        --configs P4 --seeds 42 [--timesteps N --n-val N  (smoke only)] [--parallel K]

Training: MaskablePPO (sb3-contrib 2.8.0), pilot hyperparameters, 8 envs, training blocks, 7 training profiles,
frozen P_0, frozen lambda_bal (Stage 0), LLM paraphrases 0-4 only.
Evaluation (validation blocks only; test never loaded): fixed 48 segments x all 9 profiles; every policy runs through
the SAME safety layer and the CC reward of the profile; PPO stochastic with caller-seeded sampling from the masked
distribution; controls: marginal-matched (the PPO policy's executed-action frequencies per profile, drawn i.i.d.,
restricted to the feasible set and renormalised), uniform over feasible actions, budget-aware heuristic (projected),
no shaping; optional P1 = M6 feature-only PPO (seed 42) WITHOUT safety layer (historical, non-equivalent).
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from context.profiles import all_profiles  # noqa: E402
from rl.actions import ACTIONS, N_ACTIONS, NOOP  # noqa: E402
from rl.cc_env import CCEnv  # noqa: E402
from run_gate3_validation import _W, _init_worker, git_state, jdump, reward_cfg  # noqa: E402
from select_checkpoint import assert_validation_unseen, validation_episode_set  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def peak_rss_mb() -> float | None:
    """Peak working set of this process (Windows psapi); None elsewhere."""
    if os.name != "nt":
        return None

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return None
    return c.PeakWorkingSetSize / 2**20


def _init(pilot_dir, base, g3, proxy_file, cfg, lam, table):
    _init_worker(pilot_dir, base, g3, proxy_file)
    _W.update(cfg=cfg, lam=float(lam), table={k: np.asarray(v, np.float32) for k, v in table.items()})


def make_env(blocks_key: str, mode: str, safety: bool, variant: str, stream: str, train: bool) -> CCEnv:
    if blocks_key not in ("train_blocks", "val_blocks"):
        raise ValueError("test data are never used here")
    S, base = _W["S"], _W["base"]
    tab = _W["table"]
    if mode in ("llm", "shuffled"):
        tab = {k: v[:5] for k, v in tab.items()} if train else tab        # paraphrase 5 = evaluation only
    else:
        tab = None
    return CCEnv(S[blocks_key], profiles=all_profiles(S["b_ref"]), lambda_bal=_W["lam"], mode=mode, safety=safety,
                 reward_variant=variant, base_reward=reward_cfg(base, S, 0.5), llm_table=tab,
                 train_profiles_only=train, size_dist=S["size_dist"], sim_cfg=S["sim_cfg"], normaliser=_W["norm"],
                 proxy=_W["proxy"], warmup_s=base["environment"]["warmup_s"], stream=stream,
                 policy_warmup_s=base["environment"].get("policy_warmup_s", 0.0))


# ------------------------------------------------------------------------------ training
def _train(args) -> dict:
    name, spec, seed, steps, ck, logdir = args
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
    pc = _W["cfg"]["ppo"]
    torch.set_num_threads(1)
    venv = VecMonitor(DummyVecEnv([(lambda i=i: make_env("train_blocks", spec["mode"], True, spec["reward"],
                                                         f"cc{i}", True)) for i in range(pc["n_envs"])]))
    model = MaskablePPO("MlpPolicy", venv, seed=int(seed), device="cpu", verbose=0, n_steps=pc["n_steps"],
                        batch_size=pc["batch_size"], n_epochs=pc["n_epochs"], learning_rate=pc["learning_rate"],
                        gamma=pc["gamma"], gae_lambda=pc["gae_lambda"], clip_range=pc["clip_range"],
                        ent_coef=pc["ent_coef"], vf_coef=pc["vf_coef"], max_grad_norm=pc["max_grad_norm"])
    model.set_logger(configure(str(logdir), ["csv"]))
    eps, flags = [], {"nan": False, "mismatch": 0}

    class CB(BaseCallback):
        def _on_step(self) -> bool:
            if not np.all(np.isfinite(np.asarray(self.locals["rewards"], "f8"))):
                flags["nan"] = True
                return False
            for info in self.locals["infos"]:
                if info.get("requested") != info.get("executed"):
                    flags["mismatch"] += 1
                m = info.get("episode_metrics")
                if m is not None:
                    eps.append({"t": int(self.num_timesteps), "profile": m["profile"], "return": m["return"],
                                "components": m["components"], "added_bytes_per_s": m["added_bytes_per_s"],
                                "steps_over_budget": m["steps_over_budget"], "violations": m["violations"],
                                "refused_events": m["refused_events"], "action_counts": m["action_counts"]})
            return True
    t0 = time.perf_counter()
    model.learn(total_timesteps=int(steps), callback=CB())
    model.logger.dump(model.num_timesteps)
    finite = all(torch.isfinite(p).all().item() for p in model.policy.parameters())
    model.save(ck)
    return {"name": name, "seed": int(seed), "timesteps": int(model.num_timesteps), "train_s": time.perf_counter() - t0,
            "obs_dim": int(venv.observation_space.shape[0]), "nan": flags["nan"], "params_finite": bool(finite),
            "requested_ne_executed_steps": flags["mismatch"], "peak_rss_mb": peak_rss_mb(), "episodes": eps,
            "checkpoint_sha256": hashlib.sha256(Path(str(ck) + ".zip").read_bytes()).hexdigest()}


# ------------------------------------------------------------------------------ evaluation
def _policy(spec):
    t = spec["type"]
    if t == "constant":
        return lambda o, m, r: int(spec["action"])
    if t == "uniform":
        return lambda o, m, r: int(r.choice(np.flatnonzero(m)))
    if t == "heuristic":
        return lambda o, m, r: int(spec["action_on"]) if o[19] < float(spec["threshold"]) else int(spec["action_off"])
    if t == "marginal":
        P = {k: np.asarray(v, "f8") for k, v in spec["probs"].items()}

        def act(o, m, r):
            p = P[_W["cur_profile"]] * m
            return int(r.choice(N_ACTIONS, p=p / p.sum())) if p.sum() > 0 else NOOP
        return act
    if t in ("maskable_ppo", "ppo"):
        import torch
        if t == "maskable_ppo":
            from sb3_contrib import MaskablePPO as Cls
        else:
            from stable_baselines3 import PPO as Cls
        model = Cls.load(spec["path"], device="cpu")

        def act(o, m, r):
            with torch.no_grad():
                ot = torch.as_tensor(np.asarray(o, np.float32)[None])
                if t == "maskable_ppo":
                    d = model.policy.get_distribution(ot, action_masks=m[None])
                else:
                    d = model.policy.get_distribution(ot)
                p = d.distribution.probs[0].numpy().astype("f8")
            if t == "maskable_ppo":
                p = p * m
            return int(r.choice(N_ACTIONS, p=p / p.sum()))
        return act
    raise ValueError(t)


def _evaluate(args) -> dict:
    spec, episodes, keys, vseed = args[:4]
    subset = set(args[4]) if len(args) > 4 and args[4] else None   # scheduling only; rng keyed by global index
    import torch
    torch.set_num_threads(1)
    env = make_env("val_blocks", spec.get("mode", "none"), spec.get("safety", True), "cc", "ccval", False)
    pol = _policy(spec)
    rows = []
    for pi, key in enumerate(keys):
        if subset is not None and key not in subset:
            continue
        _W["cur_profile"] = key
        for e in episodes:
            r = np.random.default_rng([vseed, e["index"], pi])
            cr = np.random.default_rng([vseed + 1, e["index"], pi])
            ck = [k for k in keys if not env.by_key[k].held_out]
            o, _ = env.reset(seed=e["seed"], options={"block": e["block"], "start": e["start"], "profile": key,
                                                      "paraphrase": 5, "context_profile": ck[int(cr.integers(len(ck)))],
                                                      "context_paraphrase": 5})
            done = False
            while not done:
                m = env.action_masks()
                o, _, _, done, info = env.step(pol(o, m, r))
            mt = info["episode_metrics"]
            rows.append({"episode": e["index"], "profile": key, "held_out": mt["held_out"], "return": mt["return"],
                         "components": mt["components"], "added_bytes_per_s": mt["added_bytes_per_s"],
                         "byte_overhead_ratio": mt["byte_overhead_ratio"], "latency_mean_s": mt["latency_mean_s"],
                         "latency_max_s": mt["latency_max_s"], "violations": mt["violations"],
                         "steps_over_budget": mt["steps_over_budget"], "refused_events": mt["refused_events"],
                         "projected_requests": mt["projected_requests"], "action_counts": mt["action_counts"]})
    return {"policy": spec["name"], "rows": rows, "peak_rss_mb": peak_rss_mb()}


def merge(parts) -> list[dict]:
    """Merge per-profile evaluation chunks of each policy (order: profile, then segment)."""
    out = {}
    for r in parts:
        o = out.setdefault(r["policy"], {"policy": r["policy"], "rows": [], "peak_rss_mb": 0.0})
        o["rows"].extend(r["rows"])
        o["peak_rss_mb"] = max(o["peak_rss_mb"], r["peak_rss_mb"] or 0.0)
    return list(out.values())


def marginal_probs(res: dict) -> dict:
    out = {}
    for r in res["rows"]:
        out.setdefault(r["profile"], np.zeros(N_ACTIONS))
        out[r["profile"]] += np.array([r["action_counts"][a.name] for a in ACTIONS], "f8")
    return {k: (v / v.sum()).tolist() for k, v in out.items()}


# ------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--stage0", required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/cc_ppo.yaml")
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--include-p1", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    pcfg = yaml.safe_load((REPO / cfg["pilot_config"]).read_text(encoding="utf-8"))
    cfg["ppo"] = pcfg["ppo"]
    base = yaml.safe_load((REPO / cfg["base_config"]).read_text(encoding="utf-8"))
    g3 = yaml.safe_load((REPO / cfg["episode_config"]).read_text(encoding="utf-8"))
    E = cfg["experiment"]
    steps, n_val = int(a.timesteps or E["timesteps"]), int(a.n_val or E["validation"]["n_episodes"])
    rd = REPO / cfg["output"]["results_root"] / a.run_id
    ckd = REPO / cfg["output"]["checkpoints_root"] / a.run_id
    if rd.exists() or ckd.exists():
        raise FileExistsError(a.run_id)
    rd.mkdir(parents=True)
    ckd.mkdir(parents=True)
    s0 = REPO / cfg["output"]["results_root"] / a.stage0
    calib = json.loads((s0 / "calibration.json").read_text(encoding="utf-8"))
    ctx = json.loads((s0 / E["llm_context_file"]).read_text(encoding="utf-8"))
    pilot = REPO / "05_Experiments/results/ppo_shaping" / cfg["pilot_run_id"]
    from rl.data import load_setup
    import joblib
    S = load_setup(base, REPO)
    unseen = assert_validation_unseen(joblib.load(pilot / cfg["proxy"]), S["val_blocks"])
    meta = {"run_id": a.run_id, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "git": git_state(),
            "config_sha256": hashlib.sha256(a.config.read_bytes()).hexdigest(),
            "preregistration_sha256": hashlib.sha256((REPO / E["preregistration"]).read_bytes()).hexdigest(),
            "stage0": a.stage0, "lambda_bal": calib["lambda_bal"], "configs": a.configs, "seeds": a.seeds,
            "timesteps": steps, "n_val": n_val, "smoke": a.timesteps is not None or a.n_val is not None,
            "validation_unseen_check": unseen, "parallel": a.parallel,
            "data_used": "training blocks for learning; validation blocks for evaluation; no test data"}
    jdump(rd / "run_meta.json", meta)
    init = (str(pilot), base, g3, cfg["proxy"], cfg, calib["lambda_bal"], ctx["llm_table_pca"])
    t0 = time.perf_counter()
    jobs = [(f"{c}_s{s}", E["policies"][c], s, steps, ckd / f"{c}_s{s}", rd / f"sb3_{c}_s{s}")
            for c in a.configs for s in a.seeds]
    with ProcessPoolExecutor(max_workers=min(a.parallel, len(jobs)), initializer=_init, initargs=init) as pool:
        train = {r["name"]: r for r in pool.map(_train, jobs)}
    jdump(rd / "training.json", train)
    t1 = time.perf_counter()
    print(f"training done {t1 - t0:.0f}s: " + ", ".join(
        f"{k}: {v['train_s']:.0f}s rss {v['peak_rss_mb']:.0f}MB finite {v['params_finite']} mism {v['requested_ne_executed_steps']}"
        for k, v in train.items()), flush=True)

    keys = [p.key for p in all_profiles(S["b_ref"])]
    eps = validation_episode_set(S["val_blocks"], base, E["validation"]["episode_seed"], n_val)
    vseed = int(E["validation"]["policy_seed"])
    specs = [{"name": n, "type": "maskable_ppo", "path": str(ckd / f"{n}.zip"), "mode": E["policies"][n.split("_s")[0]]["mode"]}
             for n in train]
    h = E["validation"]["heuristic"]
    specs += [{"name": "no_shaping", "type": "constant", "action": 0}, {"name": "uniform_feasible", "type": "uniform"},
              {"name": "budget_aware_heuristic", "type": "heuristic", **h}]
    if a.include_p1:
        specs.append({"name": "P1_m6_feature_only_s42_unguarded", "type": "ppo", "safety": False, "mode": "none",
                      "path": str(REPO / E["p1_checkpoint"])})
    with ProcessPoolExecutor(max_workers=int(g3["workers"]), initializer=_init, initargs=init) as pool:
        res = merge(pool.map(_evaluate, [(sp, eps, keys, vseed, [k]) for sp in specs for k in keys]))
        by = {r["policy"]: r for r in res}
        marg = [{"name": f"marginal_{n}", "type": "marginal", "probs": marginal_probs(by[n])} for n in train]
        res += merge(pool.map(_evaluate, [(sp, eps, keys, vseed, [k]) for sp in marg for k in keys]))
    jdump(rd / "validation_episodes.json", res)
    meta.update(timing={"train_s": t1 - t0, "eval_s": time.perf_counter() - t1},
                peak_rss_mb={"train": {k: v["peak_rss_mb"] for k, v in train.items()},
                             "eval_max": max((r["peak_rss_mb"] or 0) for r in res)})
    jdump(rd / "run_meta.json", meta)
    print(f"evaluation done {time.perf_counter() - t1:.0f}s -> {rd}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
