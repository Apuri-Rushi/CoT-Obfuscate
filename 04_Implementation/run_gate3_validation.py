"""Milestone 5, Gate 3: environment and reward validation on TRAINING blocks (no PPO training).

    .venv/Scripts/python.exe 04_Implementation/run_gate3_validation.py --run-id <id>

Phases
  A  uniform-random rollouts over every training block -> round-0 proxy (cross-fitted) and the
     observation normaliser (both training data only). Since correction R3 the round-0 proxy is
     trained on the UNION of unshaped and uniform-random-shaped training windows; every version of
     a window keeps the fold of its original row. The Gate 3 v1 recipe (random-shaped only) is
     fitted alongside for the before/after comparison and is not used for any reward.
  B  held-out-fold proxy check on independently shaped training traffic (uniform random and the
     eight constant actions) plus unshaped windows; a proxy fitted on UNSHAPED windows is
     evaluated alongside for comparison (not used for any reward).
  C  fixed episode set (64 training segments) x policies x budgets: full reward decomposition,
     overhead, latency, budget-violation and action statistics.
  D  training / evaluation mismatch: the same segments evaluated inside CONTINUOUS whole-block
     runs (carried-over history and rolling budget) vs zero-initialised episodes.
  E  label-independence check of observations on real data.
  R  reproducibility: proxy refit and a subset of phase C re-run in fresh processes must give
     identical numbers.
Phase D also evaluates the R1 alternative (600 s same-policy warm-up before the scored episode).

Writes ``<results_root>/<run_id>/`` (git-ignored) and never overwrites an existing run.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from rl.actions import ACTIONS, N_ACTIONS  # noqa: E402
from rl.data import load_setup  # noqa: E402
from rl.environment import (Session, ShapingEnv, constant_policy, marginal_policy,  # noqa: E402
                            shaped_window_features, uniform_policy)
from rl.observation import ObservationNormaliser  # noqa: E402
from rl.proxy import ProxyAttacker  # noqa: E402
from rl.reward import COMPONENTS, RewardConfig  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
_W: dict = {}          # per-worker state


# ------------------------------------------------------------------------------ setup / policies
def reward_cfg(base: dict, S: dict, b: float) -> RewardConfig:
    r, e = base["reward"], base["environment"]
    return RewardConfig(budget_fraction=float(b), b_ref_bytes_per_s=S["b_ref"], budget_window_s=r["budget_window_s"],
                        episode_s=e["episode_s"], decision_s=e["decision_s"], kappa=r["kappa"], eps=r["eps"],
                        lam_latency=r["lam_latency"], latency_ref_s=r["latency_ref_s"], c_violation=r["c_violation"])


def make_policy(spec: dict):
    t = spec["type"]
    if t == "constant":
        return constant_policy(int(spec["action"]))
    if t == "uniform":
        return uniform_policy
    if t == "marginal":
        return marginal_policy(spec["probs"])
    if t == "heuristic":
        thr, on, off = float(spec["threshold"]), int(spec["action_on"]), int(spec["action_off"])
        return lambda obs, rng: on if obs[19] < thr else off       # index 19 = rolling budget use (raw)
    if t == "activity_rule":                                      # diagnostic context rule (Gate 4 extension)
        # action_on while the device sent >= min_pkts real packets in the previous 10 s, else action_off;
        # reads observation features 4-5 (log1p in / out counts over 10 s) after undoing the normaliser
        thr, on, off = float(spec["min_pkts"]), int(spec["action_on"]), int(spec["action_off"])
        nz = _W["norm"]

        def rule(obs, rng):
            raw = np.asarray(obs[4:6], dtype="f8") * nz.std[4:6] + nz.mean[4:6]
            return on if float(np.expm1(raw).sum()) >= thr - 1e-6 else off
        return rule
    if t == "ppo":                                                # a saved SB3 checkpoint (Gate 4)
        cache = _W.setdefault("ppo_models", {})
        path = str(spec["path"])
        if path not in cache:
            from stable_baselines3 import PPO
            cache[path] = PPO.load(path, device="cpu")
        model, det = cache[path], bool(spec.get("deterministic", True))

        def act(obs, rng):
            import torch
            with torch.no_grad():
                t = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None])
                probs = model.policy.get_distribution(t).distribution.probs[0].numpy().astype("f8")
            if det:
                return int(np.argmax(probs))                       # = SB3 predict(deterministic=True)
            return int(rng.choice(N_ACTIONS, p=probs / probs.sum()))   # sampled with the caller's seeded rng
        return act
    raise ValueError(f"unknown policy type {t!r}")


def _init_worker(run_dir: str, base: dict, g3: dict, proxy_file: str = "proxy_round0.joblib") -> None:
    import torch
    torch.set_num_threads(1)
    S = load_setup(base, REPO)
    rd = Path(run_dir)
    _W.update(S=S, base=base, g3=g3, run_dir=rd)
    if (rd / "normaliser.json").exists():
        _W["norm"] = ObservationNormaliser.from_dict(json.loads((rd / "normaliser.json").read_text(encoding="utf-8")))
    if (rd / proxy_file).exists():
        _W["proxy"] = joblib.load(rd / proxy_file)


# ------------------------------------------------------------------------------ phase A / B
def _rollout_features(args) -> dict:
    """Continuous rollout of one policy over one training block (no proxy needed)."""
    spec, bi, seed = args
    S, base = _W["S"], _W["base"]
    b = S["train_blocks"][bi]
    rc = reward_cfg(base, S, 1.0)
    rng = np.random.default_rng([seed, bi])
    s = Session(b, b.start, b.end, seed=seed, keys=("gate3", spec["name"], b.capture_id), size_dist=S["size_dist"],
                sim_cfg=S["sim_cfg"], reward_cfg=rc)
    pol = make_policy(spec)
    norm = _W.get("norm") or ObservationNormaliser.identity()
    raws = []
    while not s.done:
        raw = s.raw_observation()
        raws.append(raw)
        s.step(pol(norm.apply(raw), rng))
    idx, X = shaped_window_features(s)
    m = s.metrics()
    return {"block": bi, "idx": idx, "X": X, "raw": np.asarray(raws),
            "overhead": m["byte_overhead_ratio"], "actions": m["action_counts"]}


def _held_out_metrics(proxy: ProxyAttacker, blocks, idx_by_block, X_by_block, labels) -> dict:
    out = {}
    for kind in ("event", "background"):
        y, pred, pt = [], [], []
        for bi, b in enumerate(blocks):
            idx, X = idx_by_block[bi], X_by_block[bi]
            m = b.win_kind[idx] == kind
            if not m.any():
                continue
            ii = idx[m]
            y.append(b.win_label[ii])
            pred.append(proxy.predict(X[m], kind, b.win_fold[ii], rows=b.win_row[ii]))
            pt.append(proxy.p_true(X[m], b.win_label[ii], kind, b.win_fold[ii], rows=b.win_row[ii]))
        y, pred, pt = np.concatenate(y), np.concatenate(pred), np.concatenate(pt)
        out[kind] = {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
                     "macro_f1": float(f1_score(y, pred, labels=labels[kind], average="macro", zero_division=0)),
                     "mean_p_true": float(pt.mean())}
    return out


# ------------------------------------------------------------------------------ phase C
def _episodes(args) -> dict:
    """Fixed episodes for one policy and budget. Optional 4th element: the block set
    ("train_blocks" default; "val_blocks" only for the approved validation checkpoint selection)."""
    spec, b, episodes = args[:3]
    blocks_key = args[3] if len(args) > 3 else "train_blocks"
    if blocks_key not in ("train_blocks", "val_blocks"):
        raise ValueError("test data are never evaluated here")
    S, base, g3 = _W["S"], _W["base"], _W["g3"]
    env = ShapingEnv(S[blocks_key], size_dist=S["size_dist"], sim_cfg=S["sim_cfg"],
                     reward_cfg=reward_cfg(base, S, b), normaliser=_W["norm"], proxy=_W["proxy"],
                     warmup_s=base["environment"]["warmup_s"], stream="gate3")
    pol = make_policy(spec)
    rows = []
    for e in episodes:
        rng = np.random.default_rng([g3["seeds"]["policy"], e["index"]])
        obs, _ = env.reset(seed=e["seed"], options={"block": e["block"], "start": e["start"]})
        done = False
        while not done:
            obs, r, term, done, info = env.step(pol(obs, rng))
        m = info["episode_metrics"]
        rows.append({"episode": e["index"], **{k: v for k, v in m.items()}})
    return {"policy": spec["name"], "budget": b, "episodes": rows}


# ------------------------------------------------------------------------------ phase D
def _continuous(args) -> dict:
    """Whole-block continuous run with per-step logs (carried-over history and budget)."""
    spec, b, bi = args
    S, base, g3 = _W["S"], _W["base"], _W["g3"]
    blk = S["train_blocks"][bi]
    rc = reward_cfg(base, S, b)
    env_p0 = _W.setdefault("p0", {})
    if "all" not in env_p0:
        from rl.environment import unshaped_p0
        env_p0["all"] = unshaped_p0(S["train_blocks"], _W["proxy"])
    s = Session(blk, blk.start, blk.end, seed=g3["seeds"]["policy"] + 7, keys=("gate3-cont", spec["name"], blk.capture_id),
                size_dist=S["size_dist"], sim_cfg=S["sim_cfg"], reward_cfg=rc, proxy=_W["proxy"], p0=env_p0["all"][bi])
    rng = np.random.default_rng([g3["seeds"]["policy"], bi, 99])
    pol = make_policy(spec)
    log = {k: [] for k in ("t", "action", "own10", "own60", "budget_used", "rolling", "excess", *COMPONENTS)}
    while not s.done:
        raw = s.raw_observation()
        a = pol(_W["norm"].apply(raw), rng)
        log["t"].append(s.t)
        log["own10"].append(raw[17])
        log["own60"].append(raw[18])
        log["budget_used"].append(raw[19])
        _, info = s.step(a)
        log["action"].append(int(a))
        log["rolling"].append(info["rolling_bytes"])
        log["excess"].append(info["excess_bytes"])
        for c in COMPONENTS:
            log[c].append(info["components"][c])
    return {"policy": spec["name"], "budget": b, "block": bi,
            "log": {k: np.asarray(v) for k, v in log.items()}, "windows": s.window_log}


def _episode_steps(args) -> dict:
    """Episodes with per-step logs (same segments as phase C); only SCORED steps are logged.
    ``policy_warmup_s`` = 0: zero-initialised; > 0: same-policy warm-up before the scored part."""
    spec, b, episodes, policy_warmup_s = args
    S, base, g3 = _W["S"], _W["base"], _W["g3"]
    env = ShapingEnv(S["train_blocks"], size_dist=S["size_dist"], sim_cfg=S["sim_cfg"],
                     reward_cfg=reward_cfg(base, S, b), normaliser=_W["norm"], proxy=_W["proxy"],
                     warmup_s=base["environment"]["warmup_s"], stream="gate3", policy_warmup_s=policy_warmup_s)
    pol = make_policy(spec)
    out = []
    for e in episodes:
        rng = np.random.default_rng([g3["seeds"]["policy"], e["index"]])
        obs, _ = env.reset(seed=e["seed"], options={"block": e["block"], "start": e["start"]})
        log = {k: [] for k in ("action", "own10", "own60", "budget_used", "rolling", "excess", "pkts10",
                               *COMPONENTS)}
        done = False
        while not done:
            raw = env.session.raw_observation()
            a = pol(obs, rng)
            obs, r, _, done, info = env.step(a)
            if not info["scored"]:
                continue
            log["pkts10"].append(float(np.expm1(raw[4]) + np.expm1(raw[5])))   # real packets in the last 10 s
            log["own10"].append(raw[17])
            log["own60"].append(raw[18])
            log["budget_used"].append(raw[19])
            log["action"].append(int(a))
            log["rolling"].append(info["rolling_bytes"])
            log["excess"].append(info["excess_bytes"])
            for c in COMPONENTS:
                log[c].append(info["components"][c])
        out.append({k: np.asarray(v) for k, v in log.items()})
    return {"policy": spec["name"], "budget": b, "policy_warmup_s": policy_warmup_s, "logs": out}


# ------------------------------------------------------------------------------ helpers
def episode_set(blocks, g3: dict, base: dict) -> list[dict]:
    rng = np.random.default_rng(g3["seeds"]["episodes"])
    T, wu = base["environment"]["episode_s"], base["environment"]["warmup_s"]
    pw = float(g3["mismatch"].get("policy_warmup_s", 0.0))   # same segments usable with and without warm-up
    ranges = [(b.start + wu + pw, b.end - T) for b in blocks]
    L = np.array([max(hi - lo, 0) for lo, hi in ranges])
    out = []
    for i in range(int(g3["n_episodes"])):
        bi = int(rng.choice(len(blocks), p=L / L.sum()))
        lo, hi = ranges[bi]
        out.append({"index": i, "block": bi, "capture_id": blocks[bi].capture_id,
                    "start": float(lo + (hi - lo) * rng.random()), "seed": int(g3["seeds"]["episodes"] + i)})
    return out


def summarise(values) -> dict:
    v = np.asarray(values, dtype="f8")
    n = len(v)
    sd = float(v.std(ddof=1)) if n > 1 else None
    from scipy import stats
    h = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
    return {"n": n, "mean": float(v.mean()), "sd": sd, "ci95": [float(v.mean()) - h, float(v.mean()) + h] if h is not None else None,
            "min": float(v.min()), "max": float(v.max())}


def git_state() -> dict:
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        d = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout.strip())
        return {"commit": c, "dirty": d}
    except OSError:
        return {}


def jdump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)),
                    encoding="utf-8")


# ------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/ppo_gate3.yaml")
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args(argv)
    g3 = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = yaml.safe_load((REPO / g3["base_config"]).read_text(encoding="utf-8"))
    run_dir = REPO / g3["output"]["results_root"] / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    t_all = time.perf_counter()
    S = load_setup(base, REPO)
    blocks = S["train_blocks"]
    budgets = [float(b) for b in base["reward"]["budget_fractions"]]
    episodes = episode_set(blocks, g3, base)
    jdump(run_dir / "run_meta.json", {
        "run_id": args.run_id, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(), "gate3_config": g3, "base_config": base,
        "config_sha256": {g3["base_config"]: hashlib.sha256((REPO / g3["base_config"]).read_bytes()).hexdigest(),
                          str(args.config): hashlib.sha256(args.config.read_bytes()).hexdigest()},
        "b_ref_bytes_per_s": S["b_ref"], "size_distribution": S["size_dist"].describe(),
        "train_blocks": [{"capture_id": b.capture_id, "start": b.start, "end": b.end, "packets": int(len(b.times)),
                          "reward_windows": int(len(b.win_row))} for b in blocks],
        "episodes": episodes, "data_used": "training blocks only (no validation, no test)"})
    timing = {}
    pool = ProcessPoolExecutor(max_workers=int(g3["workers"]), initializer=_init_worker,
                               initargs=(str(run_dir), base, g3))

    # ---------------- A: round-0 proxy (R3 union) and normaliser from uniform-random rollouts
    t0 = time.perf_counter()
    rand = {"name": "uniform_random", "type": "uniform"}
    resA = sorted(pool.map(_rollout_features, [(rand, bi, g3["seeds"]["proxy_data"]) for bi in range(len(blocks))]),
                  key=lambda r: r["block"])
    raw = np.concatenate([r["raw"] for r in resA])
    norm = ObservationNormaliser.fit(raw, f"uniform-random rollouts over {len(blocks)} training blocks, "
                                          f"seed {g3['seeds']['proxy_data']} ({len(raw)} decisions)")
    jdump(run_dir / "normaliser.json", norm.as_dict())

    def cat(key, res):
        return np.concatenate([getattr(blocks[r["block"]], key)[r["idx"]] for r in res])

    Xr, yr, kr, fr, rr = (np.concatenate([r["X"] for r in resA]), cat("win_label", resA), cat("win_kind", resA),
                          cat("win_fold", resA), cat("win_row", resA))
    X0 = np.concatenate([b.win_X0 for b in blocks])
    y0, k0, f0, r0 = (np.concatenate([getattr(b, a) for b in blocks]) for a in ("win_label", "win_kind", "win_fold", "win_row"))
    proxy = ProxyAttacker(S["rf_params"], base["proxy"]["seed"], S["labels"])
    proxy.fit(np.concatenate([X0, Xr]), np.concatenate([y0, yr]), np.concatenate([k0, kr]), np.concatenate([f0, fr]),
              f"round 0 (R3): union of UNSHAPED and uniform-random-shaped training windows (seed {g3['seeds']['proxy_data']}); "
              "every version of a window in the fold of its original row",
              rows=np.concatenate([r0, rr]))
    joblib.dump(proxy, run_dir / "proxy_round0.joblib")
    v1 = ProxyAttacker(S["rf_params"], base["proxy"]["seed"], S["labels"])
    v1.fit(Xr, yr, kr, fr, "comparison only (Gate 3 v1 recipe): uniform-random-shaped training windows", rows=rr)
    naive = ProxyAttacker(S["rf_params"], base["proxy"]["seed"], S["labels"])
    naive.fit(X0, y0, k0, f0, "comparison only: UNSHAPED training windows", rows=r0)
    fold_check = {"rows_in_union": int(len(set(r0.tolist()) | set(rr.tolist()))),
                  "versions_per_row": 2,
                  "rows_with_conflicting_folds": int(sum(len(set(fr[rr == r].tolist()) | set(f0[r0 == r].tolist())) > 1
                                                         for r in set(r0.tolist())))}
    timing["A_proxy_normaliser_s"] = time.perf_counter() - t0
    pool.shutdown()
    pool = ProcessPoolExecutor(max_workers=int(g3["workers"]), initializer=_init_worker,
                               initargs=(str(run_dir), base, g3))           # workers now load the proxy

    # ---------------- B: held-out-fold proxy check on independently shaped traffic
    t0 = time.perf_counter()
    check_specs = [rand] + [{"name": f"const_{ACTIONS[a].name}", "type": "constant", "action": a} for a in range(N_ACTIONS)]
    jobs = [(sp, bi, g3["seeds"]["proxy_check"]) for sp in check_specs for bi in range(len(blocks))]
    resB = list(pool.map(_rollout_features, jobs))
    proxies = {"round0": proxy, "v1_random_only": v1, "naive": naive}
    proxy_check = {"sources": {k: p.fit_info for k, p in proxies.items()}, "fold_assignment": fold_check,
                   "conditions": {}}
    insample = {}
    for k in ("event", "background"):          # in-fold vs held-out on the round-0 training data
        m = np.concatenate([k0, kr]) == k
        Xu, yu, fu = np.concatenate([X0, Xr])[m], np.concatenate([y0, yr])[m], np.concatenate([f0, fr])[m]
        pred_in = np.empty(m.sum(), dtype=object)
        for f in (0, 1):
            pred_in[fu == f] = proxy.models[(k, f)].predict(Xu[fu == f])     # the model trained on these windows
        insample[k] = {"accuracy_in_fold": float(accuracy_score(yu, pred_in.astype(str)))}
    heldU = _held_out_metrics(proxy, blocks, {bi: np.arange(len(b.win_row)) for bi, b in enumerate(blocks)},
                              {bi: b.win_X0 for bi, b in enumerate(blocks)}, S["labels"])
    heldR = _held_out_metrics(proxy, blocks, {r["block"]: r["idx"] for r in resA}, {r["block"]: r["X"] for r in resA}, S["labels"])
    for k in insample:
        insample[k]["accuracy_held_out_fold_unshaped"] = heldU[k]["accuracy"]
        insample[k]["accuracy_held_out_fold_random"] = heldR[k]["accuracy"]
    proxy_check["cross_fitting_on_round0_data"] = insample
    unshaped_idx = {bi: np.arange(len(b.win_row)) for bi, b in enumerate(blocks)}
    unshaped_X = {bi: b.win_X0 for bi, b in enumerate(blocks)}
    proxy_check["conditions"]["unshaped"] = {n: _held_out_metrics(p, blocks, unshaped_idx, unshaped_X, S["labels"])
                                             for n, p in proxies.items()}
    for sp in check_specs:
        rs = [r for r, j in zip(resB, jobs) if j[0]["name"] == sp["name"]]
        ib = {r["block"]: r["idx"] for r in rs}
        xb = {r["block"]: r["X"] for r in rs}
        proxy_check["conditions"][sp["name"]] = {
            **{n: _held_out_metrics(p, blocks, ib, xb, S["labels"]) for n, p in proxies.items()},
            "trace_byte_overhead": float(np.mean([r["overhead"] for r in rs]))}
    jdump(run_dir / "proxy_check.json", proxy_check)
    timing["B_proxy_check_s"] = time.perf_counter() - t0

    # ---------------- C: policies x budgets on the fixed episode set
    t0 = time.perf_counter()
    specs = list(g3["policies"]) + [g3["diagnostic_policy"]]
    resC = list(pool.map(_episodes, [(sp, b, episodes) for sp in specs for b in budgets]))
    jdump(run_dir / "episodes.json", resC)
    timing["C_policy_episodes_s"] = time.perf_counter() - t0

    # ---------------- D: mismatch (continuous vs zero-initialised vs same-policy warm-up; same segments)
    t0 = time.perf_counter()
    mspecs = [sp for sp in specs if sp["name"] in g3["mismatch"]["policies"]]
    pw = float(g3["mismatch"]["policy_warmup_s"])
    cont = list(pool.map(_continuous, [(sp, b, bi) for sp in mspecs for b in budgets for bi in range(len(blocks))]))
    epis = list(pool.map(_episode_steps, [(sp, b, episodes, w) for w in (0.0, pw) for sp in mspecs for b in budgets]))
    mismatch = mismatch_analysis(cont, epis, episodes, mspecs, budgets, base, blocks, S["b_ref"], pw)
    jdump(run_dir / "mismatch.json", mismatch)
    timing["D_mismatch_s"] = time.perf_counter() - t0

    # ---------------- R: reproducibility (fresh worker processes, same seeds)
    t0 = time.perf_counter()
    rep_specs = [sp for sp in specs if sp["name"] in g3["reproducibility"]["policies"]]
    nrep = int(g3["reproducibility"]["n_episodes"])
    brep = float(g3["reproducibility"]["budget"])
    pool.shutdown()
    pool = ProcessPoolExecutor(max_workers=int(g3["workers"]), initializer=_init_worker,
                               initargs=(str(run_dir), base, g3))
    rerun = list(pool.map(_episodes, [(sp, brep, episodes[:nrep]) for sp in rep_specs]))
    pool.shutdown()
    rep = {"episodes_identical": {}, "proxy_refit_identical": None}
    for r in rerun:
        orig = [x for x in resC if x["policy"] == r["policy"] and x["budget"] == brep][0]["episodes"][:nrep]
        rep["episodes_identical"][r["policy"]] = json.dumps(orig, sort_keys=True, default=float) == \
            json.dumps(r["episodes"], sort_keys=True, default=float)
    refit = ProxyAttacker(S["rf_params"], base["proxy"]["seed"], S["labels"])
    refit.fit(np.concatenate([X0, Xr]), np.concatenate([y0, yr]), np.concatenate([k0, kr]), np.concatenate([f0, fr]),
              "reproducibility refit", rows=np.concatenate([r0, rr]))
    same = True
    for k in ("event", "background"):
        m = k0 == k
        same &= bool(np.array_equal(proxy.p_true(X0[m], y0[m], k, f0[m], rows=r0[m]),
                                    refit.p_true(X0[m], y0[m], k, f0[m], rows=r0[m])))
    rep["proxy_refit_identical"] = same
    timing["R_reproducibility"] = rep
    timing["R_reproducibility_s"] = time.perf_counter() - t0

    # ---------------- E: label independence on real data
    t0 = time.perf_counter()
    timing["E_label_check"] = label_check(S, base, norm, proxy, episodes[:4])
    timing["E_label_check_s"] = time.perf_counter() - t0
    timing["total_s"] = time.perf_counter() - t_all

    summary = summarise_episodes(resC, budgets)
    jdump(run_dir / "summary.json", {"policies": summary, "timing": timing})
    print(f"done in {timing['total_s']:.0f}s -> {run_dir}")
    return 0


def summarise_episodes(resC, budgets) -> dict:
    out = {}
    keys = ("return", "added_bytes", "padding_bytes", "dummy_bytes", "byte_overhead_ratio", "added_bytes_per_s",
            "latency_mean_s", "latency_max_s",
            "dummy_packets", "padding_bytes", "violations", "steps_over_budget", "budget_violation_duration_s",
            "max_excess_fraction", "final_excess_fraction", "mean_excess_fraction", "integrated_excess_fraction_s",
            "n_windows", "mean_p0", "mean_p_pi")
    for r in resC:
        eps = r["episodes"]
        d = {k: summarise([e[k] if e[k] is not None else np.nan for e in eps]) for k in keys}
        d["components"] = {c: summarise([e["components"][c] for e in eps]) for c in COMPONENTS}
        tot = {a.name: sum(e["action_counts"][a.name] for e in eps) for a in ACTIONS}
        n = sum(tot.values())
        d["action_frequency"] = {k: v / n for k, v in tot.items()}
        d["episodes_with_budget_violation"] = int(sum(e["steps_over_budget"] > 0 for e in eps))
        d["exact_zero_returns"] = int(sum(e["return"] == 0.0 for e in eps))
        out[f"{r['policy']}|{r['budget']}"] = d
    return out


def mismatch_analysis(cont, epis, episodes, mspecs, budgets, base, blocks, b_ref: float, policy_warmup_s: float) -> dict:
    """Same scored segments ``[s, s + T)``: training episodes (zero-initialised, and with a
    same-policy warm-up) vs the segment inside a continuous whole-block run. For the zero-initialised
    variant the segment is also split at the budget window (first W seconds vs the rest)."""
    T = float(base["environment"]["episode_s"])
    dt_ = float(base["environment"]["decision_s"])
    W = float(base["reward"]["budget_window_s"])
    kappa = float(base["reward"]["kappa"])
    nW = int(round(W / dt_))
    names = ("own10", "own60", "budget_used", "steps_over_budget", "max_excess_frac", "mean_excess_frac",
             "budget", "budget_incremental_old", "privacy", "nonprivacy", "return")

    def stats(L, sl, B_max, prev_excess):
        ex = L["excess"][sl]
        inc = np.diff(np.concatenate([[prev_excess], ex]))
        return {"own10": float(np.mean(L["own10"][sl])), "own60": float(np.mean(L["own60"][sl])),
                "budget_used": float(np.mean(L["budget_used"][sl])),
                "steps_over_budget": int((ex > 0).sum()), "max_excess_frac": float(ex.max() / B_max),
                "mean_excess_frac": float((ex / B_max).mean()),
                "budget": float(L["budget"][sl].sum()),
                # Gate 2 incremental form, computed offline for comparison only
                "budget_incremental_old": float(-kappa * np.maximum(inc, 0).sum() / B_max),
                "nonprivacy": float(sum(L[c][sl].sum() for c in COMPONENTS if c != "privacy")),
                "action_freq": np.bincount(L["action"][sl], minlength=N_ACTIONS) / max(len(L["action"][sl]), 1)}

    out = {}
    for sp in mspecs:
        for b in budgets:
            B_max = b * b_ref * W
            C = {r["block"]: r for r in cont if r["policy"] == sp["name"] and r["budget"] == b}
            variants = {("zero_init" if r["policy_warmup_s"] == 0 else "policy_warmup"): r["logs"]
                        for r in epis if r["policy"] == sp["name"] and r["budget"] == b}
            parts = {"all": (0, None), "first_window": (0, nW), "after_first_window": (nW, None)}
            acc = {(v, part, mode): {k: [] for k in names} for v in variants for part in parts
                   for mode in ("episode", "continuous")}
            af = {(v, part, mode): [] for v in variants for part in parts for mode in ("episode", "continuous")}
            for e_i, e in enumerate(episodes):
                r = C[e["block"]]
                lg = r["log"]
                idx = np.flatnonzero((lg["t"] >= e["start"] - 1e-9) & (lg["t"] < e["start"] + T - 1e-9))
                blk = blocks[e["block"]]
                for v, logs in variants.items():
                    el = logs[e_i]
                    for part, (a0, a1) in parts.items():
                        if v == "policy_warmup" and part != "all":
                            continue
                        ci = idx[a0:a1]
                        eslice = slice(a0, a1)
                        # privacy over windows fully inside the part's time range
                        t_lo = e["start"] + a0 * dt_
                        t_hi = e["start"] + (T if a1 is None else a1 * dt_)
                        inside = set(blk.win_row[(blk.win_start >= t_lo) & (blk.win_end <= t_hi)].tolist())
                        n_all = int(((blk.win_start >= e["start"]) & (blk.win_end <= e["start"] + T)).sum())
                        wl = [w for w in r["windows"] if w["row"] in inside]
                        priv_c = float(sum(w["p0"] - w["p_pi"] for w in wl) / n_all) if n_all else 0.0
                        # the episode's privacy for the same windows: sum of its per-step privacy over the part
                        priv_e = float(el["privacy"][eslice].sum())
                        prev_c = float(lg["excess"][ci[0] - 1]) if ci[0] > 0 else 0.0
                        prev_e = float(el["excess"][a0 - 1]) if a0 > 0 else 0.0
                        for mode, st_ in (("continuous", stats(lg, ci, B_max, prev_c)),
                                          ("episode", stats(el, eslice, B_max, prev_e))):
                            d = acc[(v, part, mode)]
                            for k in names:
                                if k in st_:
                                    d[k].append(st_[k])
                            d["privacy"].append(priv_c if mode == "continuous" else priv_e)
                            d["return"].append(d["privacy"][-1] + d["nonprivacy"][-1])
                            af[(v, part, mode)].append(st_["action_freq"])
            res = {}
            for v in variants:
                res[v] = {}
                for part in parts:
                    if v == "policy_warmup" and part != "all":
                        continue
                    ep, co = acc[(v, part, "episode")], acc[(v, part, "continuous")]
                    res[v][part] = {k: {"episode": summarise(ep[k]), "continuous": summarise(co[k]),
                                        "paired_difference_cont_minus_ep": summarise(np.array(co[k]) - np.array(ep[k]))}
                                    for k in names}
                    res[v][part]["action_frequency"] = {
                        mode: dict(zip([a.name for a in ACTIONS], np.mean(af[(v, part, mode)], 0).tolist()))
                        for mode in ("episode", "continuous")}
            res["policy_warmup_s"] = policy_warmup_s
            out[f"{sp['name']}|{b}"] = res
    return out


def label_check(S, base, norm, proxy, eps) -> dict:
    """Relabel every reward window (cyclic shift of the class list): observations must be identical."""
    rc = reward_cfg(base, S, 0.5)
    labels = sorted(set(np.concatenate([b.win_label for b in S["train_blocks"]]).tolist()))
    shift = {l: labels[(i + 1) % len(labels)] for i, l in enumerate(labels)}
    swapped = [dataclasses.replace(b, win_label=np.array([shift[l] for l in b.win_label])) for b in S["train_blocks"]]
    res = []
    for blocks in (S["train_blocks"], swapped):
        env = ShapingEnv(blocks, size_dist=S["size_dist"], sim_cfg=S["sim_cfg"], reward_cfg=rc, normaliser=norm,
                         proxy=proxy, warmup_s=base["environment"]["warmup_s"], stream="gate3")
        obs_all, rew = [], []
        for e in eps:
            o, _ = env.reset(seed=e["seed"], options={"block": e["block"], "start": e["start"]})
            obs_all.append(o)
            rng = np.random.default_rng(e["index"])
            done = False
            while not done:
                o, r, _, done, _ = env.step(int(rng.integers(0, N_ACTIONS)))
                obs_all.append(o)
                rew.append(r)
        res.append((np.array(obs_all), np.array(rew)))
    return {"observations_identical": bool(np.array_equal(res[0][0], res[1][0])),
            "rewards_differ": bool(not np.array_equal(res[0][1], res[1][1])), "episodes": len(eps)}


if __name__ == "__main__":
    raise SystemExit(main())
