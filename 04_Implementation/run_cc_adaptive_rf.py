"""CC-PPO adaptive-RF privacy evaluation (validation only; no PPO training, no test evaluation).

    .venv/Scripts/python.exe 04_Implementation/run_cc_adaptive_rf.py --phase rollout --run-id <id> [--smoke]
    .venv/Scripts/python.exe 04_Implementation/run_cc_adaptive_rf.py --phase attack  --run-id <id>
    .venv/Scripts/python.exe 04_Implementation/run_cc_adaptive_rf.py --phase analyse --run-id <id>

Design: 05_Experiments/configs/cc_adaptive_rf.yaml and 07_Documentation/cc_adaptive_rf_preregistration.md.

rollout : every policy instance x profile x block (14 training + all validation blocks) is run as ONE continuous
          guarded session (CCSession: level-1 mask + level-2 guard; asserts zero excess) with seeded sampling. The
          policies are the frozen CC-PPO Stage 2 checkpoints and the CC references; nothing is trained. Session draw
          seeds depend only on (replicate, profile, split, block): common random numbers across policies.
          Also: the uniform-shaped training-block rollouts that built the frozen proxy P_0 (for the mixed attacker).
attack  : per instance x profile x window kind - unshaped RF (fit on unshaped training windows), adaptive RF (fit on
          policy-shaped training windows), mixed RF (unshaped + uniform-shaped + policy-shaped training windows); all
          use the Milestone 1 RF configuration and seed unchanged; scored on the policy-shaped VALIDATION windows.
analyse : pre-registered paired statistics (replicate / PPO seed = independent unit; windows are not independent).

Split isolation: ``split_guard`` checks every block and packet span against the protocol's split labels (timestamps
only) before any rollout; attackers assert that no validation window row is in their training data.
Test-period rows and packets are present in the files read from disk by ``load_setup``; they are never used,
transformed or evaluated here (the guard reads only the split labels and window timestamps to prove disjointness).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import run_cc_experiment as rce  # noqa: E402
from context.profiles import all_profiles, structured_vector  # noqa: E402
from rl.actions import ACTIONS, NOOP  # noqa: E402
from rl.cc_env import CCSession  # noqa: E402
from rl.environment import shaped_window_features  # noqa: E402
from run_gate3_validation import _W, _rollout_features, reward_cfg  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CFG = REPO / "05_Experiments/configs/cc_adaptive_rf.yaml"
SPLIT_CODE = {"train": 0, "val": 1}


# ----------------------------------------------------------------------------------------------- setup
def load_cfg() -> dict:
    return yaml.safe_load(CFG.read_text(encoding="utf-8"))


def init_args(cfg) -> tuple:
    cc = yaml.safe_load((REPO / cfg["cc_config"]).read_text(encoding="utf-8"))
    cc["ppo"] = yaml.safe_load((REPO / cc["pilot_config"]).read_text(encoding="utf-8"))["ppo"]
    base = yaml.safe_load((REPO / cc["base_config"]).read_text(encoding="utf-8"))
    g3 = yaml.safe_load((REPO / cc["episode_config"]).read_text(encoding="utf-8"))
    s0 = REPO / cc["output"]["results_root"] / cfg["stage0_run"]
    lam = json.loads((s0 / "calibration.json").read_text(encoding="utf-8"))["lambda_bal"]
    table = json.loads((s0 / cc["experiment"]["llm_context_file"]).read_text(encoding="utf-8"))["llm_table_pca"]
    pilot = REPO / "05_Experiments/results/ppo_shaping" / cc["pilot_run_id"]
    return (str(pilot), base, g3, cc["proxy"], cc, lam, table)


def split_guard(S: dict, base: dict) -> dict:
    """Prove that every block / packet / reward window used here lies in its own split (train or val) and is disjoint
    from every window of any other split - including test - using only split labels and window timestamps."""
    pdir = REPO / base["base"]["processed_dir"]
    with np.load(pdir / "windows.npz", allow_pickle=False) as z:          # lazy: only these three arrays are read
        cap, split, anchor = z["capture_id"], z["split"], z["anchor_ts"].astype("f8")
    pre, post = float(S["pre"]), float(S["post"])
    ws, we = anchor - pre, anchor + post
    checked = {"train": 0, "val": 0}
    intervals = {}
    for key, want in (("train_blocks", "train"), ("val_blocks", "val")):
        for b in S[key]:
            if b.split != want:
                raise AssertionError(f"{b.capture_id}: block split {b.split!r} in {key}")
            if len(b.times) and (b.times.min() < b.start or b.times.max() >= b.end):
                raise AssertionError(f"{b.capture_id}/{want}: packet outside the block span")
            if np.any(b.win_start < b.start) or np.any(b.win_end > b.end):
                raise AssertionError(f"{b.capture_id}/{want}: reward window outside the block span")
            if not np.all(split[b.win_row] == want) or not np.all(cap[b.win_row] == b.capture_id):
                raise AssertionError(f"{b.capture_id}/{want}: reward-window row of another split or capture")
            other = (cap == b.capture_id) & (split != want)
            if np.any((we[other] > b.start) & (ws[other] < b.end)):
                raise AssertionError(f"{b.capture_id}/{want}: a window of another split overlaps the block")
            intervals.setdefault(b.capture_id, []).append((b.start, b.end, want))
            checked[want] += 1
    for cid, iv in intervals.items():
        iv.sort()
        for (s1, e1, a), (s2, e2, c) in zip(iv, iv[1:]):
            if s2 < e1:
                raise AssertionError(f"{cid}: {a} and {c} blocks overlap")
    tr = {int(r) for b in S["train_blocks"] for r in b.win_row}
    va = {int(r) for b in S["val_blocks"] for r in b.win_row}
    if tr & va:
        raise AssertionError("a window row is in both training and validation blocks")
    test_rows = set(np.flatnonzero(split == "test").tolist())
    if (tr | va) & test_rows:
        raise AssertionError("a test row is used")
    return {"train_blocks": checked["train"], "val_blocks": checked["val"], "train_window_rows": len(tr),
            "val_window_rows": len(va), "overlap_train_val_rows": 0, "test_rows_used": 0,
            "blocks_overlapping_other_split_windows": 0,
            "note": "test-split windows' timestamps read only to prove disjointness; no test packet/feature used"}


# ----------------------------------------------------------------------------------------------- rollouts
def instances(cfg) -> list[dict]:
    """Policy instances; 'rep' (0..2) pairs PPO seed 42+rep with reference rollout replicate rep."""
    out = []
    for name, p in cfg["policies"].items():
        if p["type"] == "maskable_ppo":
            for rep, s in enumerate(cfg["ppo_seeds"]):
                out.append({"name": f"{name}_s{s}", "policy": name, "type": "maskable_ppo", "mode": p["mode"], "rep": rep,
                            "path": str(REPO / cfg["checkpoint_dir"] / f"{name}_s{s}.zip")})
        else:
            reps = [0] if p.get("deterministic") else list(range(len(cfg["ppo_seeds"])))
            for rep in reps:
                out.append({"name": f"{name}_r{rep}", "policy": name, "rep": rep, "mode": "none",
                            **{k: v for k, v in p.items() if k != "deterministic"}})
    return out


def session_seed(rep: int, prof_idx: int, split: str, bi: int, base_seed: int) -> int:
    return int(np.random.SeedSequence([base_seed, rep, prof_idx, SPLIT_CODE[split], bi]).generate_state(1)[0] % (2**31 - 1))


def _context(inst: dict, prof) -> np.ndarray:
    if inst["mode"] == "structured":
        return structured_vector(prof)
    if inst["mode"] == "llm":
        return np.asarray(_W["table"][prof.key][5], dtype=np.float32)     # paraphrase 5 = CC evaluation context
    if inst["mode"] == "none":
        return np.zeros(0, dtype=np.float32)
    raise ValueError(inst["mode"])


def _get_policy(inst: dict):
    cache = _W.setdefault("adaptive_policies", {})
    key = inst["name"]
    if key not in cache:
        cache[key] = rce._policy(inst)
    return cache[key]


def rollout(args) -> dict:
    """One continuous guarded session of one policy instance over one whole block."""
    inst, prof_key, split, bi, seeds = args
    import torch
    torch.set_num_threads(1)
    S, base = _W["S"], _W["base"]
    blk = S["train_blocks" if split == "train" else "val_blocks"][bi]
    if blk.split != split:
        raise AssertionError("block split mismatch")
    P = all_profiles(S["b_ref"])
    pi = [p.key for p in P].index(prof_key)
    prof = P[pi]
    rc = replace(reward_cfg(base, S, prof.budget_fraction), eps=prof.lambda_multiple * _W["lam"])
    sseed = session_seed(inst["rep"], pi, split, bi, seeds["session"])
    s = CCSession(blk, blk.start, blk.end, seed=sseed, keys=("cc_adaptive_rf", f"rep{inst['rep']}", prof_key, blk.capture_id),
                  size_dist=S["size_dist"], sim_cfg=S["sim_cfg"], reward_cfg=rc, safety=True)
    rng = np.random.default_rng([seeds["sampling"], inst["rep"], pi, SPLIT_CODE[split], bi])
    pol, ctx = _get_policy(inst), _context(inst, prof)
    projected = 0
    t0 = time.perf_counter()
    while not s.done:
        o = np.concatenate([_W["norm"].apply(s.raw_observation()), ctx]).astype(np.float32)
        m = s.mask()
        a = int(pol(o, m, rng))
        if not m[a]:                                   # same projection as CCEnv (mask-unaware policies only)
            a, projected = NOOP, projected + 1
        s.step(a)
    idx, X = shaped_window_features(s)
    mt = s.metrics()
    return {"instance": inst["name"], "profile": prof_key, "split": split, "block": bi, "capture_id": blk.capture_id,
            "idx": idx, "X": X, "rows": blk.win_row[idx], "labels": blk.win_label[idx], "kinds": blk.win_kind[idx],
            "duration_s": mt["duration_s"], "added_bytes": mt["added_bytes"],
            "real_bytes": float(s.scored_real_bytes),
            "latency_sum_s": mt["latency_sum_s"], "real_packets": mt["real_packets"], "latency_max_s": mt["latency_max_s"],
            "violations": mt["violations"], "steps_over_budget": mt["steps_over_budget"],
            "refused_events": mt["refused_events"], "projected": projected, "steps": mt["steps"],
            "action_counts": mt["action_counts"], "session_seed": sseed, "rollout_s": time.perf_counter() - t0}


def _save_cell(path: Path, res: list[dict]) -> None:
    arr = {}
    for sp in ("train", "val"):
        rr = [r for r in res if r["split"] == sp]
        if not rr:
            continue
        arr[f"{sp}_X"] = np.concatenate([r["X"] for r in rr])
        for k in ("rows", "labels", "kinds"):
            arr[f"{sp}_{k}"] = np.concatenate([r[k] for r in rr]).astype("i8" if k == "rows" else str)
        arr[f"{sp}_block"] = np.concatenate([np.full(len(r["idx"]), r["block"]) for r in rr])
    np.savez_compressed(path.with_suffix(".npz"), **arr)
    meta = [{k: v for k, v in r.items() if k not in ("idx", "X", "rows", "labels", "kinds")} for r in res]
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")


def phase_rollout(cfg, rd: Path, smoke: bool, workers: int) -> None:
    init = init_args(cfg)
    rce._init(*init)
    S = _W["S"]
    t0 = time.perf_counter()
    guard = split_guard(S, init[1])
    (rd / "split_guard.json").write_text(json.dumps(guard, indent=1), encoding="utf-8")
    print("split guard:", guard, flush=True)
    insts = instances(cfg)
    profs = cfg["profiles"]
    tr_idx, va_idx = list(range(len(S["train_blocks"]))), list(range(len(S["val_blocks"])))
    if smoke:                                           # engineering smoke test: one instance, one profile, 2 blocks
        sm = cfg["smoke"]
        insts = [i for i in insts if i["name"] == sm["instance"]]
        profs = [sm["profile"]]
        cid = S["train_blocks"][sm["train_block"]].capture_id
        tr_idx = [sm["train_block"]]
        va_idx = [i for i, b in enumerate(S["val_blocks"]) if b.capture_id == cid][:1]
    cells = rd / "cells"
    cells.mkdir(exist_ok=True)
    jobs = []
    for inst in insts:
        for pk in profs:
            if (cells / f"{inst['name']}__{pk.replace('/', '-')}.npz").exists():
                continue
            jobs += [(inst, pk, "train", b, cfg["seeds"]) for b in tr_idx] + [(inst, pk, "val", b, cfg["seeds"]) for b in va_idx]
    print(f"{len(jobs)} block rollouts on {workers} workers", flush=True)
    done = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=rce._init, initargs=init) as pool:
        if not (rd / "uniform_p0_train.npz").exists():
            uni = sorted(pool.map(_rollout_features, [({"name": "uniform_random", "type": "uniform"}, bi,
                                                        init[2]["seeds"]["proxy_data"]) for bi in tr_idx]),
                         key=lambda r: r["block"])
            blocks = S["train_blocks"]
            np.savez_compressed(rd / "uniform_p0_train.npz", X=np.concatenate([r["X"] for r in uni]),
                                rows=np.concatenate([blocks[r["block"]].win_row[r["idx"]] for r in uni]),
                                labels=np.concatenate([blocks[r["block"]].win_label[r["idx"]] for r in uni]).astype(str),
                                kinds=np.concatenate([blocks[r["block"]].win_kind[r["idx"]] for r in uni]).astype(str))
            print("uniform P_0 data done", flush=True)
        expected = {}
        for j in jobs:
            expected[(j[0]["name"], j[1])] = expected.get((j[0]["name"], j[1]), 0) + 1
        for r in pool.map(rollout, jobs, chunksize=1):
            if r["steps_over_budget"] or r["violations"]:
                raise AssertionError(f"safety stop: {r['instance']} {r['profile']} {r['split']} {r['block']}: "
                                     f"over-budget {r['steps_over_budget']}, latency violations {r['violations']}")
            key = (r["instance"], r["profile"])
            done.setdefault(key, []).append(r)
            if len(done[key]) == expected[key]:
                _save_cell(cells / f"{key[0]}__{key[1].replace('/', '-')}", sorted(done.pop(key), key=lambda x: (x["split"], x["block"])))
                print(f"[{time.perf_counter() - t0:7.0f}s] cell {key} saved", flush=True)
    meta = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "smoke": smoke, "workers": workers,
            "rollout_elapsed_s": time.perf_counter() - t0, "peak_rss_mb_main": rce.peak_rss_mb(),
            "config_sha256": hashlib.sha256(CFG.read_bytes()).hexdigest(), "n_jobs": len(jobs)}
    (rd / f"rollout_meta{'_smoke' if smoke else ''}_{int(time.time())}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


# ----------------------------------------------------------------------------------------------- attackers
def fit_rf(X, y, params, seed):
    from attackers.random_forest import build_model
    if not np.isfinite(X).all():
        raise ValueError("non-finite features")
    m = build_model(params, seed)
    m.fit(X, y)
    return m


def attack_cell(z: dict, unshaped: dict, uniform: dict, labels: dict, params: dict, seed: int) -> dict:
    """z: one cell (policy-shaped train / val windows). Returns metrics per kind and attacker."""
    from evaluation.metrics import classification_metrics
    out = {}
    val_rows = set(z["val_rows"].tolist())
    for kind in labels:
        mt, mv = z["train_kinds"] == kind, z["val_kinds"] == kind
        mu, mf = unshaped["kinds"] == kind, uniform["kinds"] == kind
        sets = {"unshaped_rf": (unshaped["X"][mu], unshaped["labels"][mu], unshaped["rows"][mu]),
                "adaptive_rf": (z["train_X"][mt], z["train_labels"][mt], z["train_rows"][mt]),
                "mixed_rf": (np.concatenate([unshaped["X"][mu], uniform["X"][mf], z["train_X"][mt]]),
                             np.concatenate([unshaped["labels"][mu], uniform["labels"][mf], z["train_labels"][mt]]),
                             np.concatenate([unshaped["rows"][mu], uniform["rows"][mf], z["train_rows"][mt]]))}
        out[kind] = {}
        for name, (X, y, rows) in sets.items():
            if set(rows.tolist()) & val_rows:
                raise AssertionError(f"{name}/{kind}: validation window in attacker training data")
            m = fit_rf(X, y, params, seed)
            pred = m.predict(z["val_X"][mv])
            r = classification_metrics(z["val_labels"][mv], pred, labels[kind])
            r["n_train"] = int(len(y))
            out[kind][name] = r
    return out


def overhead(meta: list[dict], split: str = "val") -> dict:
    rr = [r for r in meta if r["split"] == split]
    dur = sum(r["duration_s"] for r in rr)
    added = sum(r["added_bytes"] for r in rr)
    real = sum(r["real_bytes"] or 0 for r in rr)
    pk = sum(r["real_packets"] for r in rr)
    ac = np.sum([[r["action_counts"][a.name] for a in ACTIONS] for r in rr], axis=0)
    return {"duration_s": dur, "added_bytes_per_s": added / dur if dur else None, "byte_overhead_ratio": added / real if real else None,
            "latency_mean_ms": 1e3 * sum(r["latency_sum_s"] for r in rr) / pk if pk else 0.0,
            "latency_max_ms": 1e3 * max(r["latency_max_s"] for r in rr), "latency_violations": int(sum(r["violations"] for r in rr)),
            "steps_over_budget": int(sum(r["steps_over_budget"] for r in rr)), "refused_events": int(sum(r["refused_events"] for r in rr)),
            "projected_requests": int(sum(r["projected"] for r in rr)), "steps": int(sum(r["steps"] for r in rr)),
            "action_share": {a.name: float(c / ac.sum()) for a, c in zip(ACTIONS, ac)},
            "padding_share": float(sum(c for a, c in zip(ACTIONS, ac) if a.name.startswith("pad")) / ac.sum())}


def phase_attack(cfg, rd: Path) -> None:
    init = init_args(cfg)
    rce._init(*init)
    S = _W["S"]
    rf_cfg = yaml.safe_load((REPO / cfg["rf_config"]).read_text(encoding="utf-8"))
    params, seed = dict(rf_cfg["model"]), int(rf_cfg["seed"])
    tb = S["train_blocks"]
    unshaped = {"X": np.concatenate([b.win_X0 for b in tb]), "labels": np.concatenate([b.win_label for b in tb]).astype(str),
                "kinds": np.concatenate([b.win_kind for b in tb]).astype(str), "rows": np.concatenate([b.win_row for b in tb])}
    uz = np.load(rd / "uniform_p0_train.npz")
    uniform = {k: uz[k] for k in ("X", "labels", "kinds", "rows")}
    labels = {k: list(v) for k, v in S["labels"].items()}
    res = {}
    t0 = time.perf_counter()
    for f in sorted((rd / "cells").glob("*.npz")):
        z = dict(np.load(f))
        meta = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
        inst, prof = f.stem.split("__")
        res[f.stem] = {"instance": inst, "profile": prof.replace("-", "/", 1), "attack": attack_cell(z, unshaped, uniform, labels, params, seed),
                       "overhead_val": overhead(meta, "val"), "overhead_train": overhead(meta, "train"),
                       "n_val_windows": int(len(z["val_labels"])), "n_train_windows": int(len(z["train_labels"]))}
        print(f"[{time.perf_counter() - t0:6.0f}s] {f.stem}: " + ", ".join(
            f"{k}/{a} F1={v[a]['macro_f1']:.3f}" for k, v in res[f.stem]["attack"].items() for a in v), flush=True)
    (rd / "attack_results.json").write_text(json.dumps({"rf_seed": seed, "rf_params": params, "results": res,
                                                         "elapsed_s": time.perf_counter() - t0,
                                                         "peak_rss_mb": rce.peak_rss_mb()}, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------------------------- analysis
def phase_analyse(cfg, rd: Path) -> None:
    from analyse_cc import holm, t_ci
    A = json.loads((rd / "attack_results.json").read_text(encoding="utf-8"))["results"]
    insts = instances(cfg)
    rep_of = {i["name"]: i["rep"] for i in insts}
    pol_of = {i["name"]: i["policy"] for i in insts}

    def value(policy, prof, kind, attacker, rep):
        names = [n for n in rep_of if pol_of[n] == policy and (rep_of[n] == rep or cfg["policies"][policy].get("deterministic"))]
        return A[f"{names[0]}__{prof.replace('/', '-')}"]["attack"][kind][attacker]["macro_f1"]

    def comp(x, y, prof, kind, attacker):
        d = [value(x, prof, kind, attacker, r) - value(y, prof, kind, attacker, r) for r in range(len(cfg["ppo_seeds"]))]
        return dict(t_ci(d), per_replicate=d, x=x, y=y, profile=prof, kind=kind, attacker=attacker)
    P = cfg["analysis"]
    prim = comp(*P["primary"]["pair"], P["primary"]["profile"], P["primary"]["kind"], P["primary"]["attacker"])
    sec = {s["id"]: comp(*s["pair"], s["profile"], s["kind"], s["attacker"]) for s in P["secondary"]}
    adj = holm({k: v["p_two_sided"] for k, v in sec.items()})
    for k in sec:
        sec[k]["holm_p"] = adj[k]
    claim = bool(prim["ci"][1] < 0)
    table = {}
    for key, v in A.items():
        table[key] = {kind: {att: {m: v["attack"][kind][att][m] for m in ("accuracy", "macro_f1")} for att in v["attack"][kind]}
                      for kind in v["attack"]}
        table[key]["overhead_val"] = {k: v["overhead_val"][k] for k in ("added_bytes_per_s", "byte_overhead_ratio", "latency_mean_ms",
                                                                         "latency_max_ms", "latency_violations", "steps_over_budget",
                                                                         "padding_share")}
    out = {"primary": prim, "secondary": sec, "privacy_claim_rule_satisfied": claim, "cells": table,
           "safety": {"total_steps_over_budget": int(sum(v["overhead_val"]["steps_over_budget"] + v["overhead_train"]["steps_over_budget"] for v in A.values())),
                      "total_latency_violations": int(sum(v["overhead_val"]["latency_violations"] + v["overhead_train"]["latency_violations"] for v in A.values()))}}
    (rd / "analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("primary", "privacy_claim_rule_satisfied", "safety")}, indent=1, default=float))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("rollout", "attack", "analyse"), required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = load_cfg()
    rd = REPO / cfg["results_root"] / a.run_id
    rd.mkdir(parents=True, exist_ok=True)
    if a.phase == "rollout":
        phase_rollout(cfg, rd, a.smoke, a.workers or int(cfg["workers"]))
    elif a.phase == "attack":
        phase_attack(cfg, rd)
    else:
        phase_analyse(cfg, rd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
