"""CC-PPO Stage 3: proxy-refit robustness diagnostic (pre-registered success criterion 7).

    .venv/Scripts/python.exe 04_Implementation/stage3_cc_refit.py --run-id <id> --stage0 <stage0> \
        --source-run <run with the P4 checkpoints + their marginal evaluation> --seeds 42 [43 44]

For each seed: P_0's training data are rebuilt exactly (unshaped training windows + uniform-random-shaped rollouts,
seed 1201, as in the pilot) and checked to reproduce the frozen P_0; one P4-shaped continuous rollout per TRAINING
block is added (safety layer, structured context of a training profile drawn with seed 3501 + block, seeded masked
sampling); P_0' is refitted with the M5 cross-fitting / per-window fold safeguard. Validation windows must be unseen.
Then P4 and marginal(P4) (same action frequencies as in the source run) are re-scored on the validation segments x
9 profiles against P_0'. Only the reward proxy changes; trajectories are identical to the source evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

import run_cc_experiment as rce  # noqa: E402
from context.profiles import all_profiles, structured_vector  # noqa: E402
from rl.actions import N_ACTIONS  # noqa: E402
from rl.cc_env import CCSession  # noqa: E402
from rl.environment import shaped_window_features  # noqa: E402
from rl.proxy import ProxyAttacker  # noqa: E402
from run_gate3_validation import _W, _rollout_features, jdump, reward_cfg  # noqa: E402
from select_checkpoint import assert_validation_unseen, validation_episode_set  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _p4_rollout(args) -> dict:
    path, bi, seed = args
    import torch
    from sb3_contrib import MaskablePPO
    from dataclasses import replace
    torch.set_num_threads(1)
    S, base = _W["S"], _W["base"]
    blk = S["train_blocks"][bi]
    P = [p for p in all_profiles(S["b_ref"]) if not p.held_out]
    prof = P[int(np.random.default_rng([3501, bi]).integers(len(P)))]
    rc = replace(reward_cfg(base, S, prof.budget_fraction), eps=prof.lambda_multiple * _W["lam"])
    model = MaskablePPO.load(path, device="cpu")
    ctx = structured_vector(prof)
    rng = np.random.default_rng([seed, bi])
    s = CCSession(blk, blk.start, blk.end, seed=seed, keys=("cc_refit", "P4", blk.capture_id),
                  size_dist=S["size_dist"], sim_cfg=S["sim_cfg"], reward_cfg=rc, safety=True)
    while not s.done:
        o = np.concatenate([_W["norm"].apply(s.raw_observation()), ctx]).astype(np.float32)
        m = s.mask()
        with torch.no_grad():
            p = model.policy.get_distribution(torch.as_tensor(o[None]), action_masks=m[None]).distribution.probs[0].numpy()
        p = p.astype("f8") * m
        s.step(int(rng.choice(N_ACTIONS, p=p / p.sum())))
    idx, X = shaped_window_features(s)
    mt = s.metrics()
    return {"block": bi, "idx": idx, "X": X, "profile": prof.key, "overspend": mt["steps_over_budget"],
            "added_bytes_per_s": mt["added_bytes_per_s"]}


def _init3(pilot_dir, base, g3, proxy_file, cfg, lam, table, refit_path):
    rce._init(pilot_dir, base, g3, proxy_file, cfg, lam, table)
    if refit_path:
        _W["proxy"] = joblib.load(refit_path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--stage0", required=True)
    ap.add_argument("--source-run", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/cc_ppo.yaml")
    ap.add_argument("--n-val", type=int, default=None, help="smoke runs only")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    cfg["ppo"] = yaml.safe_load((REPO / cfg["pilot_config"]).read_text(encoding="utf-8"))["ppo"]
    base = yaml.safe_load((REPO / cfg["base_config"]).read_text(encoding="utf-8"))
    g3 = yaml.safe_load((REPO / cfg["episode_config"]).read_text(encoding="utf-8"))
    root = REPO / cfg["output"]["results_root"]
    rd = root / a.run_id
    if rd.exists():
        raise FileExistsError(rd)
    rd.mkdir(parents=True)
    s0 = root / a.stage0
    lam = json.loads((s0 / "calibration.json").read_text(encoding="utf-8"))["lambda_bal"]
    table = json.loads((s0 / cfg["experiment"]["llm_context_file"]).read_text(encoding="utf-8"))["llm_table_pca"]
    pilot = REPO / "05_Experiments/results/ppo_shaping" / cfg["pilot_run_id"]
    src = root / a.source_run
    ck = REPO / cfg["output"]["checkpoints_root"] / a.source_run
    from rl.data import load_setup
    S = load_setup(base, REPO)
    blocks = S["train_blocks"]
    P0 = joblib.load(pilot / cfg["proxy"])
    init = (str(pilot), base, g3, cfg["proxy"], cfg, lam, table)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=int(g3["workers"]), initializer=rce._init, initargs=init) as pool:
        rand = sorted(pool.map(_rollout_features, [({"name": "uniform_random", "type": "uniform"}, bi,
                                                      g3["seeds"]["proxy_data"]) for bi in range(len(blocks))]),
                      key=lambda r: r["block"])
        p4 = {s: sorted(pool.map(_p4_rollout, [(str(ck / f"P4_s{s}.zip"), bi, 3601 + s) for bi in range(len(blocks))]),
                        key=lambda r: r["block"]) for s in a.seeds}

    def windows_of(res):
        cat = lambda key: np.concatenate([getattr(blocks[r["block"]], key)[r["idx"]] for r in res])  # noqa: E731
        return (np.concatenate([r["X"] for r in res]), cat("win_label"), cat("win_kind"), cat("win_fold"), cat("win_row"))

    d0 = tuple(np.concatenate([getattr(bl, k) for bl in blocks]) for k in ("win_X0", "win_label", "win_kind", "win_fold", "win_row"))
    d1 = windows_of(rand)

    def fit(datasets, label):
        X, y, k, f, r = (np.concatenate([d[i] for d in datasets]) for i in range(5))
        p = ProxyAttacker(S["rf_params"], base["proxy"]["seed"], S["labels"])
        p.fit(X, y, k, f, label, rows=r)
        return p
    P0r = fit([d0, d1], "P_0 rebuilt")
    log = {"rebuilt_P0_reproduces_frozen_P0": None, "seeds": {}}
    ev_rows = d0[2] == "event"
    pa = P0.p_true(d0[0][ev_rows], d0[1][ev_rows], "event", d0[3][ev_rows], rows=d0[4][ev_rows])
    pb = P0r.p_true(d0[0][ev_rows], d0[1][ev_rows], "event", d0[3][ev_rows], rows=d0[4][ev_rows])
    log["rebuilt_P0_reproduces_frozen_P0"] = bool(np.allclose(pa, pb))
    eps = validation_episode_set(S["val_blocks"], base, cfg["experiment"]["validation"]["episode_seed"],
                                 a.n_val or cfg["experiment"]["validation"]["n_episodes"])
    keys = [p.key for p in all_profiles(S["b_ref"])]
    vseed = int(cfg["experiment"]["validation"]["policy_seed"])
    srcres = {r["policy"]: r for r in json.loads((src / "validation_episodes.json").read_text(encoding="utf-8"))}
    for s in a.seeds:
        Pr = fit([d0, d1, windows_of(p4[s])], f"P_0' = P_0 data + P4_s{s}-shaped training blocks")
        path = rd / f"proxy_refit_P4_s{s}.joblib"
        joblib.dump(Pr, path)
        unseen = assert_validation_unseen(Pr, S["val_blocks"])
        specs = [{"name": f"P4_s{s}", "type": "maskable_ppo", "path": str(ck / f"P4_s{s}.zip"), "mode": "structured"},
                 {"name": f"marginal_P4_s{s}", "type": "marginal", "probs": rce.marginal_probs(srcres[f"P4_s{s}"])}]
        with ProcessPoolExecutor(max_workers=2, initializer=_init3, initargs=init + (str(path),)) as pool:
            res = list(pool.map(rce._evaluate, [(sp, eps, keys, vseed) for sp in specs]))
        jdump(rd / f"validation_refit_P4_s{s}.json", res)
        src_by_key = {(r["episode"], r["profile"]): r for r in srcres[f"P4_s{s}"]["rows"]}
        same_traj = all((r["episode"], r["profile"]) in src_by_key and
                        r["action_counts"] == src_by_key[(r["episode"], r["profile"])]["action_counts"]
                        for r in res[0]["rows"])  # matched by (segment, profile); row order differs
        log["seeds"][str(s)] = {"validation_unseen": unseen, "trajectories_identical_to_source": bool(same_traj),
                                "refit_rollout_overspend_steps": int(sum(r["overspend"] for r in p4[s])),
                                "refit_profiles": [r["profile"] for r in p4[s]]}
    log["elapsed_s"] = time.perf_counter() - t0
    jdump(rd / "stage3_log.json", log)
    print(json.dumps(log, indent=1)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
