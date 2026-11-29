"""Milestone 5 Gate 2: actions, shaping, observation, reward, proxy and the Gymnasium environment.

Synthetic traces unless marked ``real_data``. No PPO training happens here (an untrained SB3
model is only instantiated, saved and reloaded).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "04_Implementation"))

from obfuscation.dummy import SizeDistribution  # noqa: E402
from rl.actions import ACTIONS, LAMBDA_MAX, N_ACTIONS, action_spec  # noqa: E402
from rl.data import Block, block_range  # noqa: E402
from rl.environment import (Session, ShapingEnv, constant_policy, marginal_policy,  # noqa: E402
                            rollout_block, uniform_policy)
from rl.observation import (FEATURE_NAMES, N_ZSCORED, OBS_DIM, ObservationNormaliser,  # noqa: E402
                            TrafficObserver, own_features, raw_observation)
from rl.proxy import ProxyAttacker, temporal_folds  # noqa: E402
from rl.reward import (RewardConfig, budget_term, excess, latency_term, privacy_term,  # noqa: E402
                       step_reward, waste_term)
from rl.shaping import PolicyShaper, make_draws  # noqa: E402
from traffic.feature_extractor import Window, summary_features  # noqa: E402

SIM = {"max_packet_size": 1514, "link_rate_bps": 10_000_000, "max_added_latency_s": 0.050}
DIST = SizeDistribution({1: np.array([60, 120, 400, 1200], dtype="i8"), -1: np.array([60, 800], dtype="i8")}, "test")
PRE, POST = 1.0, 30.0
DEVICES = ("dev-a", "dev-b", "dev-c")


# ------------------------------------------------------------------------------ fixtures
def synthetic_trace(seed: int, t0: float, t1: float, rate: float = 3.0, size_bias: int = 0):
    rng = np.random.default_rng(seed)
    n = rng.poisson(rate * (t1 - t0))
    t = np.sort(rng.uniform(t0, t1, n))
    d = rng.choice(np.array([1, -1], dtype="i1"), n)
    s = np.clip(rng.integers(60, 600, n) + size_bias, 40, 1514).astype("i8")
    return t, s, d


def make_block(seed: int, label: str, start: float = 1000.0, dur: float = 1500.0, bias: int = 0) -> Block:
    t, s, d = synthetic_trace(seed, start, start + dur, size_bias=bias)
    anchors = np.arange(start + 100.0, start + dur - POST - 1, 70.0)
    ws, we = anchors - PRE, anchors + POST
    X0 = np.array([summary_features(Window(t[a:b] - lo, s[a:b], d[a:b], POST + PRE))
                   for lo, hi in zip(ws, we) for a, b in [np.searchsorted(t, [lo, hi], side="left")]])
    kinds = np.array(["event" if i % 2 == 0 else "background" for i in range(len(anchors))])
    return Block(f"cap-{label}-{seed}", "train", start, start + dur, t, s, d, ws, we, kinds,
                 np.full(len(anchors), label), temporal_folds(np.full(len(anchors), "c"), anchors),
                 np.arange(len(anchors)), X0)


@pytest.fixture(scope="module")
def blocks():
    return [make_block(10 + i, dev, bias=150 * i) for i, dev in enumerate(DEVICES)]


@pytest.fixture(scope="module")
def proxy(blocks):
    X = np.concatenate([b.win_X0 for b in blocks])
    y = np.concatenate([b.win_label for b in blocks])
    k = np.concatenate([b.win_kind for b in blocks])
    f = np.concatenate([b.win_fold for b in blocks])
    p = ProxyAttacker({"n_estimators": 20, "class_weight": "balanced", "n_jobs": 1}, 7,
                      {"event": list(DEVICES), "background": list(DEVICES)})
    p.fit(X, y, k, f, "synthetic unshaped")
    return p


def rcfg(**kw) -> RewardConfig:
    # synthetic tests use a 600 s episode for speed; the approved 1,800 s default is tested separately
    base = dict(budget_fraction=0.5, b_ref_bytes_per_s=0.5 * float(np.mean(DIST.sizes[1])), episode_s=600.0)
    base.update(kw)
    return RewardConfig(**base)


def make_env(blocks, proxy, **kw) -> ShapingEnv:
    return ShapingEnv(blocks, size_dist=DIST, sim_cfg=SIM, reward_cfg=kw.pop("cfg", rcfg()),
                      normaliser=ObservationNormaliser.identity(), proxy=proxy, **kw)


# ------------------------------------------------------------------------------ actions
def test_actions_use_only_approved_m3_levels():
    obf = yaml.safe_load((REPO / "05_Experiments/configs/obfuscation_eval.yaml").read_text(encoding="utf-8"))
    conds = obf["conditions"]
    expected = {1: "pad_uniform_low", 2: "pad_uniform_medium", 3: "jitter_low", 4: "jitter_medium",
                5: "dummy_low", 6: "dummy_medium"}
    for i, name in expected.items():
        assert ACTIONS[i].as_condition_dict() == conds[name], name
    combined = ACTIONS[7].as_condition_dict()
    assert combined == {**conds["pad_uniform_low"], **conds["jitter_low"], **conds["dummy_low"]}
    assert ACTIONS[0].is_noop and ACTIONS[0].as_condition_dict() == conds["original"] == {}
    assert N_ACTIONS == 8 and LAMBDA_MAX == 0.5


@pytest.mark.parametrize("bad", [-1, 8, 2.5, True, "a", None, [1]])
def test_invalid_actions_rejected(bad):
    with pytest.raises(ValueError):
        action_spec(bad)


def test_valid_action_types():
    assert action_spec(np.int64(3)).name == "jitter_low"
    assert action_spec(np.array(6)).name == "dummy_medium"


# ------------------------------------------------------------------------------ shaping
def _shape(t, s, d, actions, seed=3, sim=SIM, dt=1.0):
    t0, t1 = float(np.floor(t[0])), float(np.ceil(t[-1])) + 1
    sh = PolicyShaper(t, s, d, make_draws(s, d, t0, t1, DIST, seed, ("x",)), sim)
    stats, k, tt = [], 0, t0
    while tt < t1:
        stats.append(sh.advance(tt + dt, actions(k) if callable(actions) else actions))
        tt += dt
        k += 1
    return sh, stats


def test_noop_policy_reproduces_original_exactly():
    t, s, d = synthetic_trace(1, 0, 300)
    sh, stats = _shape(t, s, d, 0)
    rec = sh.emitted_record()
    assert np.array_equal(rec["time"], t) and np.array_equal(rec["size"], s)
    assert not rec["is_dummy"].any() and sum(x.added_bytes for x in stats) == 0
    assert sum(x.latency_sum_s for x in stats) == 0.0


def test_padding_outbound_only_capped_and_accounted():
    t, s, d = synthetic_trace(2, 0, 300)
    s[:5] = 1500
    d[:5] = 1
    sh, stats = _shape(t, s, d, 2)
    rec = sh.emitted_record()
    real = ~rec["is_dummy"]
    order = np.argsort(rec["orig_index"][real])
    new, orig = rec["size"][real][order], rec["orig_size"][real][order]
    dirs = rec["direction"][real][order]
    assert np.all(new[dirs == -1] == orig[dirs == -1])
    assert np.all(new <= np.maximum(orig, 1514)) and np.all(new - orig <= 128)
    assert (new[dirs == 1] > orig[dirs == 1]).any()
    assert sum(x.padding_bytes for x in stats) == int((new - orig).sum())
    assert int(rec["size"].sum()) == int(s.sum()) + sum(x.added_bytes for x in stats)


def test_jitter_bounded_and_inbound_untouched():
    t, s, d = synthetic_trace(3, 0, 300, rate=0.5)     # sparse: no FIFO queueing
    sh, stats = _shape(t, s, d, 4)
    rec = sh.emitted_record()
    real = ~rec["is_dummy"]
    lat = rec["time"][real] - rec["orig_time"][real]
    assert lat.min() >= 0 and lat.max() <= 0.010 + 1e-9
    assert np.all(lat[rec["direction"][real] == -1] < 1e-9)
    assert sum(x.violations for x in stats) == 0


def test_dummy_thinning_matches_action_rate_and_is_outbound():
    t, s, d = synthetic_trace(4, 0, 2000, rate=0.2)
    t0, t1 = float(np.floor(t[0])), float(np.ceil(t[-1])) + 1
    draws = make_draws(s, d, t0, t1, DIST, 9, ("x",))
    for a, rate in ((6, 0.5), (5, 0.1), (0, 0.0)):
        sh, stats = _shape(t, s, d, a, seed=9)
        assert np.array_equal(sh.draws.cand_u, draws.cand_u)        # same stream, independent of the action
        rec = sh.emitted_record()
        n_d = int(rec["is_dummy"].sum())
        assert n_d == int((draws.cand_u < rate / LAMBDA_MAX).sum()) == sum(x.dummy_packets for x in stats)
        assert np.all(rec["direction"][rec["is_dummy"]] == 1)
        assert set(rec["size"][rec["is_dummy"]].tolist()) <= set(DIST.sizes[1].tolist())
    assert abs(draws.n_candidates / (t1 - t0) - LAMBDA_MAX) < 0.06


def test_actions_follow_their_interval():
    t, s, d = synthetic_trace(5, 0, 200)
    sh, stats = _shape(t, s, d, lambda k: 6 if k < 100 else 0, seed=11)
    rec = sh.emitted_record()
    assert rec["time"][rec["is_dummy"]].max() < 100.0 + 0.01
    assert all(x.dummy_packets == 0 for x in stats[100:])


def test_latency_bound_clipping_and_violations_counted():
    t, s, d = synthetic_trace(6, 0, 100, rate=20)
    d[:] = 1
    # slow link: a dummy occupies it for its full serialisation time, so real packets queue behind
    # it (real packets alone never queue beyond their original gap, D27); jitter > 2 ms is clipped
    sim = dict(SIM, link_rate_bps=20_000, max_added_latency_s=0.002)
    sh, stats = _shape(t, s, d, lambda k: 6 if k % 2 else 4, sim=sim)
    assert sum(x.clipped_requests for x in stats) > 0
    v = sum(x.violations for x in stats)
    assert v > 0 and v == sh.replay.overhead.latency_bound_violations


def test_every_real_packet_emitted_once():
    t, s, d = synthetic_trace(7, 0, 300)
    sh, _ = _shape(t, s, d, lambda k: k % N_ACTIONS)
    rec = sh.emitted_record()
    oi = rec["orig_index"][~rec["is_dummy"]]
    assert np.array_equal(np.sort(oi), np.arange(len(t)))


# ------------------------------------------------------------------------------ observation
def test_observation_hand_computed():
    t = np.array([0.5, 9.5, 9.8, 59.0, 59.95])
    s = np.array([100, 200, 300, 400, 500], dtype="i8")
    d = np.array([1, -1, 1, 1, -1], dtype="i1")
    f = TrafficObserver(t, s, d).features(60.0)
    # h = 1 s: [59, 60) holds 59.0 (out, 400) and 59.95 (in, 500)
    assert np.allclose(f[0:4], np.log1p([1, 1, 400, 500]))
    # h = 10 s: [50, 60) same two packets
    assert np.allclose(f[4:8], np.log1p([1, 1, 400, 500]))
    # h = 60 s: [0, 60) all five: out 100+300+400, in 200+500
    assert np.allclose(f[8:12], np.log1p([3, 2, 800, 700]))
    assert np.isclose(f[12], 300.0) and np.isclose(f[13], np.std(s))
    li = np.log(np.diff(t) + 1e-4)
    assert np.isclose(f[14], li.mean()) and np.isclose(f[15], li.std())
    assert np.isclose(f[16], np.log1p(0.05))


def test_observation_is_strictly_causal():
    t, s, d = synthetic_trace(8, 0, 500)
    tc = 250.0
    k = np.searchsorted(t, tc, side="left")
    base = TrafficObserver(t, s, d).features(tc)
    t2, s2, d2 = t.copy(), s.copy(), d.copy()
    s2[k:] = 1514
    d2[k:] = -d2[k:]
    t2[k:] = t2[k:] + 3.0                          # future packets altered / moved
    assert np.array_equal(TrafficObserver(t2, s2, d2).features(tc), base)
    t3 = np.insert(t, k, tc)                       # a packet exactly at t is not yet visible
    s3, d3 = np.insert(s, k, 999), np.insert(d, k, 1)
    assert np.array_equal(TrafficObserver(t3, s3, d3).features(tc), base)


def test_empty_history_and_vector_layout():
    f = TrafficObserver(np.array([10.0]), np.array([100]), np.array([1])).features(5.0)
    assert np.all(f[:16] == 0) and np.isclose(f[16], np.log1p(600.0))
    v = raw_observation(f, own_features(0, 0, 0, 1.0), 3)
    assert v.shape == (OBS_DIM,) == (28,) and len(FEATURE_NAMES) == 28
    assert v[20 + 3] == 1 and v[20:].sum() == 1


def test_normaliser_fit_apply_and_roundtrip():
    rng = np.random.default_rng(0)
    raw = rng.normal(5, 2, (500, OBS_DIM))
    raw[:, 19] = 0.7
    raw[:, 20:] = np.eye(8)[rng.integers(0, 8, 500)]
    nz = ObservationNormaliser.fit(raw, "test")
    out = nz.apply(raw)
    assert out.dtype == np.float32 and np.allclose(out[:, :N_ZSCORED].mean(0), 0, atol=1e-5)
    assert np.allclose(out[:, 19], 0.7) and np.array_equal(out[:, 20:], raw[:, 20:])
    assert np.abs(nz.apply(raw * 1e6)).max() <= 10
    nz2 = ObservationNormaliser.from_dict(nz.as_dict())
    assert np.array_equal(nz2.apply(raw), out)


# ------------------------------------------------------------------------------ reward
def test_no_shaping_reward_is_exactly_zero():
    c = rcfg()
    r, comp = step_reward(p0=[0.9, 0.4], p_pi=[0.9, 0.4], n_windows=5, excess_now=0,
                          added_bytes=0, latency_sum_s=0.0, n_real=7, violations=0, cfg=c)
    assert r == 0.0 and all(v == 0.0 for v in comp.values())


def test_reward_components_values_and_units():
    c = rcfg(budget_fraction=0.25, b_ref_bytes_per_s=200.0)
    assert c.budget_bytes == 0.25 * 200 * 600
    assert privacy_term([0.9, 0.5], [0.3, 0.6], 4) == pytest.approx((0.6 - 0.1) / 4)
    assert excess(c.budget_bytes - 1, c) == 0 and excess(c.budget_bytes + 30, c) == 30
    # R2, hand-calculated: B_max = 30,000 B; E = 3,000 B -> E/B_max = 0.1; per step -10 * 0.1 / 600
    assert budget_term(3000.0, c) == pytest.approx(-10 * 0.1 / 600)
    assert budget_term(0.0, c) == 0.0
    with pytest.raises(ValueError):
        budget_term(-1.0, c)
    # a whole episode of constant dummy_medium costs exactly eps in waste
    assert sum(waste_term(200.0, c) for _ in range(600)) == pytest.approx(-0.01)
    # mean latency equal to L_ref on every step costs exactly lam over an episode
    assert sum(latency_term(0.010 * 4, 4, c) for _ in range(600)) == pytest.approx(-0.01)
    assert latency_term(1.0, 0, c) == 0.0


def test_reward_rejects_invalid_inputs():
    c = rcfg()
    with pytest.raises(ValueError):
        privacy_term([1.2], [0.1], 1)
    with pytest.raises(ValueError):
        RewardConfig(budget_fraction=0, b_ref_bytes_per_s=1)
    with pytest.raises(ValueError):
        RewardConfig(budget_fraction=1, b_ref_bytes_per_s=1, episode_s=600.5)
    with pytest.raises(FloatingPointError):
        step_reward(p0=[], p_pi=[], n_windows=1, excess_now=0, added_bytes=np.inf,
                    latency_sum_s=0, n_real=0, violations=0, cfg=c)


# ------------------------------------------------------------------------------ proxy
def test_proxy_scores_each_window_with_the_other_fold(blocks):
    class Stub:
        def __init__(self, v):
            self.v, self.classes_ = v, np.array(DEVICES)

        def predict_proba(self, X):
            return np.full((len(X), 3), self.v)

    p = ProxyAttacker({}, 0, {"event": list(DEVICES)})
    p.models = {("event", 0): Stub(0.1), ("event", 1): Stub(0.3)}
    out = p.p_true(np.zeros((4, 39)), np.array(["dev-a"] * 4), "event", np.array([0, 1, 0, 1]))
    assert np.allclose(out, [0.3, 0.1, 0.3, 0.1])


def test_temporal_folds_split_each_capture_in_time():
    cid = np.array(["a"] * 4 + ["b"] * 3)
    ts = np.array([4, 1, 3, 2, 10, 30, 20], dtype=float)
    f = temporal_folds(cid, ts)
    assert f.tolist() == [1, 0, 1, 0, 0, 1, 1]


# ------------------------------------------------------------------------------ environment
def test_gymnasium_and_sb3_env_checkers(blocks, proxy):
    from gymnasium.utils.env_checker import check_env as gym_check
    from stable_baselines3.common.env_checker import check_env as sb3_check
    gym_check(make_env(blocks, proxy), skip_render_check=True)
    sb3_check(make_env(blocks, proxy), warn=True)


def test_reset_step_shapes_and_truncation(blocks, proxy):
    env = make_env(blocks, proxy)
    obs, info = env.reset(seed=1)
    assert obs.shape == (28,) and obs.dtype == np.float32 and env.observation_space.contains(obs)
    for k in range(600):
        obs, r, term, trunc, info = env.step(k % 8)
        assert env.observation_space.contains(obs) and np.isfinite(r) and term is False
        assert trunc == (k == 599)
    m = info["episode_metrics"]
    assert m["steps"] == 600 and m["duration_s"] == pytest.approx(600.0)
    with pytest.raises(RuntimeError):
        env.step(0)


def test_no_shaping_episode_returns_zero_and_reproduces_windows(blocks, proxy):
    env = make_env(blocks, proxy)
    env.reset(seed=4)
    total, comps = 0.0, []
    for _ in range(600):
        _, r, _, trunc, info = env.step(0)
        total += r
    assert total == 0.0
    s = env.session
    assert s.n_windows > 0 and len(s.window_log) == s.n_windows
    assert all(w["p0"] == w["p_pi"] for w in s.window_log)
    rec = s.shaper.emitted_record()
    b = s.block
    for i in s.win_idx:
        lo, hi = np.searchsorted(rec["time"], [b.win_start[i], b.win_end[i]], side="left")
        x = summary_features(Window(rec["time"][lo:hi] - b.win_start[i], rec["size"][lo:hi],
                                    rec["direction"][lo:hi], POST + PRE))
        assert np.array_equal(x, b.win_X0[i])


def test_episode_determinism_and_seed_sensitivity(blocks, proxy):
    def run(seed):
        env = make_env(blocks, proxy)
        o, info = env.reset(seed=seed)
        obs, rew = [o], []
        rng = np.random.default_rng(0)
        for _ in range(600):
            o, r, *_ = env.step(int(rng.integers(0, 8)))
            obs.append(o)
            rew.append(r)
        return info["start_offset_s"], np.array(obs), np.array(rew)
    a, b, c = run(5), run(5), run(6)
    assert a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
    assert a[0] != c[0]


def test_episodes_start_after_warmup_and_stay_inside_block(blocks, proxy):
    env = make_env(blocks, proxy)
    for seed in range(30):
        _, info = env.reset(seed=seed)
        b = blocks[info["block"]]
        s = b.start + info["start_offset_s"]
        assert b.start + 60.0 <= s <= b.end - 600.0
    with pytest.raises(ValueError):
        env.reset(options={"block": 0, "start": blocks[0].start + 10.0})


def test_labels_never_reach_the_observation(blocks, proxy):
    """Relabelling every window changes rewards but must leave all observations unchanged."""
    import dataclasses
    swapped = [dataclasses.replace(b, win_label=np.roll(b.win_label, 1) if len(set(b.win_label)) > 1
                                   else np.full(len(b.win_label), DEVICES[(DEVICES.index(b.win_label[0]) + 1) % 3]))
               for b in blocks]

    def run(bl):
        env = make_env(bl, proxy)
        o, _ = env.reset(seed=8)
        obs, rew = [o], []
        for k in range(600):
            o, r, *_ = env.step(6 if k % 3 else 2)
            obs.append(o)
            rew.append(r)
        return np.array(obs), np.array(rew)
    o1, r1 = run(blocks)
    o2, r2 = run(swapped)
    assert np.array_equal(o1, o2)
    assert not np.array_equal(r1, r2)


def test_dummies_are_visible_in_attacker_features(blocks, proxy):
    s = Session(blocks[0], blocks[0].start, blocks[0].start + 600, seed=1, keys=("t",), size_dist=DIST,
                sim_cfg=SIM, reward_cfg=rcfg(), proxy=None)
    while not s.done:
        s.step(6)
    rec = s.shaper.emitted_record()
    b = blocks[0]
    seen = False
    for i in s.win_idx:
        lo, hi = np.searchsorted(rec["time"], [b.win_start[i], b.win_end[i]], side="left")
        x = summary_features(Window(rec["time"][lo:hi] - b.win_start[i], rec["size"][lo:hi],
                                    rec["direction"][lo:hi], POST + PRE))
        n_dummy = int(rec["is_dummy"][lo:hi].sum())
        assert x[0] == hi - lo                                  # all_count includes dummies
        seen |= n_dummy > 0 and x[0] == b.win_X0[i][0] + n_dummy
    assert seen


def test_budget_violation_metrics(blocks, proxy):
    c = rcfg(budget_fraction=0.05)
    env = make_env(blocks, proxy, cfg=c)
    env.reset(seed=2)
    for _ in range(600):
        *_, info = env.step(6)
    m = info["episode_metrics"]
    assert m["steps_over_budget"] > 0 and m["budget_violation_duration_s"] == m["steps_over_budget"] * 1.0
    # R2: budget component = -kappa * time-average of E_t / B_max over the episode (dt = 1 s)
    assert m["components"]["budget"] == pytest.approx(-c.kappa * m["mean_excess_fraction"])
    assert m["integrated_excess_fraction_s"] == pytest.approx(m["mean_excess_fraction"] * 600.0)
    assert m["max_excess_fraction"] >= m["mean_excess_fraction"] > 0


def test_rollout_and_simple_policies(blocks):
    for pol in (uniform_policy, constant_policy(5), marginal_policy(np.eye(8)[6])):
        s, raws = rollout_block(blocks[1], pol, seed=3, keys=("r",), size_dist=DIST, sim_cfg=SIM,
                                reward_cfg=rcfg(), normaliser=ObservationNormaliser.identity())
        assert s.done and raws.shape == (s.steps, 28)
    with pytest.raises(ValueError):
        marginal_policy([0.5, 0.5])


def test_block_range_rejects_overlap():
    data = {"capture_id": np.array(["c"] * 3), "anchor_ts": np.array([100.0, 200.0, 300.0]),
            "split": np.array(["train", "excluded", "val"])}
    assert block_range(data, {"c": (0.0, 400.0)}, "c", "train", PRE, POST) == (0.0, 199.0)
    assert block_range(data, {"c": (0.0, 400.0)}, "c", "val", PRE, POST) == (230.0, 400.0)
    bad = dict(data, split=np.array(["train", "val", "train"]))
    with pytest.raises(AssertionError):
        block_range(bad, {"c": (0.0, 400.0)}, "c", "train", PRE, POST)


def test_sb3_ppo_instantiate_save_load_predict(blocks, proxy, tmp_path):
    """No training: an untrained PPO model must reload with identical deterministic actions."""
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    env = make_env(blocks, proxy)
    model = PPO("MlpPolicy", env, seed=42, ent_coef=0.01, device="cpu", verbose=0)
    obs, _ = env.reset(seed=0)
    batch = np.stack([obs] + [env.step(k % 8)[0] for k in range(20)])
    a1, _ = model.predict(batch, deterministic=True)
    model.save(tmp_path / "m.zip")
    a2, _ = PPO.load(tmp_path / "m.zip", device="cpu").predict(batch, deterministic=True)
    assert np.array_equal(a1, a2) and set(a1.tolist()) <= set(range(8))


# ------------------------------------------------------------------------------ real data
PDIR = REPO / "02_Datasets/processed/pingpong_m1"


@pytest.mark.real_data
@pytest.mark.skipif(not (PDIR / "windows.npz").exists(), reason="processed dataset not available")
def test_real_blocks_exclude_val_test_and_reproduce_stored_features():
    from rl.data import load_setup
    from run_obfuscation_eval import load_mode
    cfg = yaml.safe_load((REPO / "05_Experiments/configs/ppo_shaping.yaml").read_text(encoding="utf-8"))
    S = load_setup(cfg, REPO)
    data, _, _, _ = load_mode(PDIR)
    assert 200.0 < S["b_ref"] < 230.0
    for blocks, split in ((S["train_blocks"], "train"), (S["val_blocks"], "val")):
        assert blocks
        for b in blocks:
            cap = data["capture_id"] == b.capture_id
            other = cap & (data["split"] != split)
            os_, oe = data["anchor_ts"][other] - S["pre"], data["anchor_ts"][other] + S["post"]
            assert not np.any((oe > b.start) & (os_ < b.end))            # no foreign window overlaps
            assert b.times.min() >= b.start and b.times.max() < b.end    # no foreign packet copied
            assert np.all(data["split"][b.win_row] == split)
    test_rows = set(np.flatnonzero(data["split"] == "test").tolist())
    assert not test_rows & {int(r) for b in S["train_blocks"] + S["val_blocks"] for r in b.win_row}
    # no-shaping session over a whole training block reproduces every stored window feature
    b = S["train_blocks"][0]
    rc = RewardConfig(0.5, S["b_ref"])
    s = Session(b, b.start, b.end, seed=0, keys=("t",), size_dist=S["size_dist"], sim_cfg=S["sim_cfg"],
                reward_cfg=rc)
    while not s.done:
        s.step(0)
    rec = s.shaper.emitted_record()
    for i in range(len(b.win_row)):
        lo, hi = np.searchsorted(rec["time"], [b.win_start[i], b.win_end[i]], side="left")
        x = summary_features(Window(rec["time"][lo:hi] - b.win_start[i], rec["size"][lo:hi],
                                    rec["direction"][lo:hi], float(b.win_end[i] - b.win_start[i])))
        assert np.array_equal(x, b.win_X0[i])


# ------------------------------------------------------------------------------ Gate 3 helpers
def test_shaped_window_features_match_unshaped_under_noop(blocks):
    from rl.environment import shaped_window_features
    b = blocks[2]
    s = Session(b, b.start, b.end, seed=0, keys=("w",), size_dist=DIST, sim_cfg=SIM, reward_cfg=rcfg())
    with pytest.raises(RuntimeError):
        shaped_window_features(s)
    while not s.done:
        s.step(0)
    idx, X = shaped_window_features(s)
    assert np.array_equal(idx, np.arange(len(b.win_row))) and np.array_equal(X, b.win_X0)


def test_proxy_predict_uses_the_other_fold():
    class Stub:
        def __init__(self, lab):
            self.lab = lab

        def predict(self, X):
            return np.full(len(X), self.lab)

    p = ProxyAttacker({}, 0, {"event": list(DEVICES)})
    p.models = {("event", 0): Stub("dev-a"), ("event", 1): Stub("dev-b")}
    assert p.predict(np.zeros((3, 39)), "event", np.array([0, 1, 0])).tolist() == ["dev-b", "dev-a", "dev-b"]


# ------------------------------------------------------------------------------ Gate 3 corrections R1-R3
def test_r2_budget_penalty_hand_calculated_episode():
    """Hand-calculated: B_max = 0.5 * 200 * 600 = 60,000 B; T = 1,800 steps.
    Excess sequence (bytes): 0 x 1000, 6,000 x 500, 30,000 x 300 -> fractions 0, 0.1, 0.5.
    Episode penalty = -10 * (500 * 0.1 + 300 * 0.5) / 1800 = -10 * 200 / 1800 = -1.1111."""
    c = RewardConfig(budget_fraction=0.5, b_ref_bytes_per_s=200.0)
    assert c.episode_steps == 1800 and c.budget_bytes == 60_000
    seq = [0.0] * 1000 + [6000.0] * 500 + [30000.0] * 300
    assert sum(budget_term(e, c) for e in seq) == pytest.approx(-10 * 200 / 1800)
    # a constant excess fraction x over the whole episode costs exactly kappa * x
    assert sum(budget_term(0.25 * c.budget_bytes, c) for _ in range(1800)) == pytest.approx(-2.5)
    # magnitude x duration: same integral, same penalty
    a = sum(budget_term(0.2 * c.budget_bytes, c) for _ in range(900))
    b = sum(budget_term(0.4 * c.budget_bytes, c) for _ in range(450))
    assert a == pytest.approx(b)


def test_r2_upward_fluctuations_are_not_accumulated():
    """Oscillating excess (0 <-> x): the old incremental form summed every upward jump; the
    time-integrated form depends only on how long and how far the budget is exceeded."""
    c = RewardConfig(budget_fraction=0.5, b_ref_bytes_per_s=200.0)
    x = 0.1 * c.budget_bytes
    oscillating = [x if k % 2 else 0.0 for k in range(1800)]       # over budget half the time
    steady = [x / 2] * 1800                                         # half as far, all the time
    pen_osc = sum(budget_term(e, c) for e in oscillating)
    assert pen_osc == pytest.approx(sum(budget_term(e, c) for e in steady)) == pytest.approx(-10 * 0.05)
    incremental_old = -10 * sum(max(0.0, b - a) for a, b in zip([0.0] + oscillating, oscillating)) / c.budget_bytes
    assert incremental_old == pytest.approx(-10 * 900 * 0.1)       # 90: grows with the number of jumps
    assert abs(pen_osc) < abs(incremental_old) / 100


def test_r1_default_episode_is_1800_s(blocks, proxy):
    long_blocks = [make_block(30 + i, dev, dur=4000.0, bias=150 * i) for i, dev in enumerate(DEVICES)]
    env = ShapingEnv(long_blocks, size_dist=DIST, sim_cfg=SIM, reward_cfg=RewardConfig(0.5, 200.0),
                     normaliser=ObservationNormaliser.identity(), proxy=proxy)
    _, info = env.reset(seed=3)
    b = long_blocks[info["block"]]
    s = b.start + info["start_offset_s"]
    assert b.start + 60.0 <= s <= b.end - 1800.0
    n, done = 0, False
    while not done:
        *_, done, info = env.step(0)
        n += 1
    assert n == 1800 and info["episode_metrics"]["duration_s"] == pytest.approx(1800.0)
    with pytest.raises(ValueError):                                 # a 1,500 s block cannot hold an episode
        ShapingEnv(blocks, size_dist=DIST, sim_cfg=SIM, reward_cfg=RewardConfig(0.5, 200.0),
                   normaliser=ObservationNormaliser.identity(), proxy=proxy)


def test_policy_warmup_is_real_unscored_and_carries_budget(blocks, proxy):
    c = rcfg(episode_s=600.0)
    env = make_env(blocks, proxy, cfg=c, policy_warmup_s=300.0)
    _, info = env.reset(seed=5)
    b = blocks[info["block"]]
    s = b.start + info["start_offset_s"]
    assert s >= b.start + 60.0 + 300.0
    sess = env.session
    assert sess.t0 == pytest.approx(s - 300.0) and sess.scored_from == pytest.approx(s)
    assert all(b.win_start[i] >= s for i in sess.win_idx)          # reward windows only in the scored part
    rewards, scored, rolling_at_s = [], [], None
    done = False
    while not done:
        _, r, _, done, info = env.step(6)
        rewards.append(r)
        scored.append(info["scored"])
        if rolling_at_s is None and info["scored"]:
            rolling_at_s = info["rolling_bytes"]
    assert scored.count(False) == 300 and scored.count(True) == 600
    assert all(r == 0.0 for r, sc in zip(rewards, scored) if not sc)
    assert rolling_at_s > 0                                          # warm-up bytes carried into the budget
    m = info["episode_metrics"]
    assert m["steps"] == 600 and m["warmup_steps"] == 300 and sum(m["action_counts"].values()) == 600
    rec = sess.shaper.emitted_record()
    assert rec["is_dummy"].any() and rec["time"][rec["is_dummy"]].min() < s   # warm-up dummies are real packets


def test_r3_fold_is_a_property_of_the_original_window():
    rng = np.random.default_rng(0)
    rows = np.array([10, 11, 12, 13] * 2)                            # unshaped + shaped version of each window
    fold = np.array([0, 0, 1, 1] * 2)
    X = rng.normal(size=(8, 39))
    y = np.array(["dev-a", "dev-b", "dev-a", "dev-b"] * 2)
    kind = np.array(["event"] * 8)
    p = ProxyAttacker({"n_estimators": 5, "n_jobs": 1}, 0, {"event": ["dev-a", "dev-b"]})
    p.fit(X, y, kind, fold, "test", rows=rows)
    assert p.train_rows[("event", 0)] == {10, 11} and p.train_rows[("event", 1)] == {12, 13}
    assert p.fit_info["event/fold0"]["n"] == 4 and p.fit_info["event/fold0"]["distinct_windows"] == 2
    # any version of window 12 is scored by the fold-0 model, which never saw window 12
    p.p_true(X[:1], y[:1], "event", np.array([1]), rows=np.array([12]))
    p.predict(X[:1], "event", np.array([1]), rows=np.array([12]))
    # a window placed in two folds is rejected at fit time
    bad = fold.copy()
    bad[6] = 0                                                       # second version of window 12 in fold 0
    with pytest.raises(ValueError, match="both folds"):
        ProxyAttacker({"n_estimators": 5, "n_jobs": 1}, 0, {"event": ["dev-a", "dev-b"]}).fit(
            X, y, kind, bad, "test", rows=rows)
    # scoring a window with a model trained on (a version of) it is refused
    with pytest.raises(AssertionError, match="trained on them"):
        p.p_true(X[:1], y[:1], "event", np.array([0]), rows=np.array([12]))
    with pytest.raises(AssertionError, match="trained on them"):
        p.predict(X[:1], "event", np.array([0]), rows=np.array([12]))


def test_r3_environment_scores_with_original_rows(blocks):
    """Union proxy (unshaped + shaped versions with shared folds) inside the environment: every
    scored window passes the row-disjointness check."""
    X0 = np.concatenate([b.win_X0 for b in blocks])
    rows = np.concatenate([b.win_row + 1000 * i for i, b in enumerate(blocks)])
    blocks_u = [dataclasses_replace_rows(b, b.win_row + 1000 * i) for i, b in enumerate(blocks)]
    y = np.concatenate([b.win_label for b in blocks])
    k = np.concatenate([b.win_kind for b in blocks])
    f = np.concatenate([b.win_fold for b in blocks])
    p = ProxyAttacker({"n_estimators": 10, "n_jobs": 1}, 1, {"event": list(DEVICES), "background": list(DEVICES)})
    p.fit(np.concatenate([X0, X0 + 1.0]), np.concatenate([y, y]), np.concatenate([k, k]),
          np.concatenate([f, f]), "union", rows=np.concatenate([rows, rows]))
    env = make_env(blocks_u, p)
    env.reset(seed=1)
    done = False
    while not done:
        *_, done, info = env.step(6)
    assert info["episode_metrics"]["n_windows"] > 0


def dataclasses_replace_rows(b, rows):
    import dataclasses
    return dataclasses.replace(b, win_row=np.asarray(rows))


# ------------------------------------------------------------------------------ Gate 4 helpers
def test_ppo_policy_actions_deterministic_and_seeded(blocks, proxy, tmp_path):
    """argmax = SB3 deterministic predict; stochastic sampling is reproducible with a seeded rng."""
    import torch
    from stable_baselines3 import PPO
    import run_gate3_validation as g3
    torch.set_num_threads(1)
    env = make_env(blocks, proxy)
    model = PPO("MlpPolicy", env, seed=7, device="cpu", verbose=0)
    path = tmp_path / "m.zip"
    model.save(path)
    obs, _ = env.reset(seed=0)
    batch = [obs] + [env.step(k % 8)[0] for k in range(30)]
    det = g3.make_policy({"type": "ppo", "path": str(path), "deterministic": True})
    sb3 = PPO.load(path, device="cpu")
    assert [det(o, None) for o in batch] == [int(sb3.predict(o, deterministic=True)[0]) for o in batch]
    sto = g3.make_policy({"type": "ppo", "path": str(path), "deterministic": False})
    a1 = [sto(o, np.random.default_rng(3)) for o in batch]
    a2 = [sto(o, np.random.default_rng(3)) for o in batch]
    assert a1 == a2 and set(a1) <= set(range(8))


def test_pilot_mismatch_flags_and_activity_bins():
    import train_ppo_pilot as tp
    cfg = {"privacy_rel": 0.05, "privacy_se": 2.0, "budget_use_abs": 0.16, "over_budget_share_abs": 0.09}

    def res(pd_mean, pd_sd, ep_priv, bu, ob_steps):
        return {"zero_init": {"all": {
            "privacy": {"paired_difference_cont_minus_ep": {"mean": pd_mean, "sd": pd_sd}, "episode": {"mean": ep_priv}},
            "budget_used": {"paired_difference_cont_minus_ep": {"mean": bu}},
            "steps_over_budget": {"paired_difference_cont_minus_ep": {"mean": ob_steps}}}}}
    assert not tp.mismatch_flags(res(-0.004, 0.028, 0.17, 0.13, 0.0), cfg, 64)["any"]     # Gate 3-like: inside
    f = tp.mismatch_flags(res(-0.03, 0.028, 0.17, 0.05, 0.0), cfg, 64)                      # 2 SE = 0.007, 5 % = 0.0085
    assert f["privacy_flag"] and f["any"]
    assert tp.mismatch_flags(res(0.0, 0.01, 0.1, 0.2, 0.0), cfg, 64)["budget_use_flag"]
    assert tp.mismatch_flags(res(0.0, 0.01, 0.1, 0.0, 0.1 * 1800), cfg, 64)["over_budget_flag"]
    logs = [{"action": np.array([0, 6, 6, 2]), "pkts10": np.array([0.0, 1.0, 5.0, 20.0])}]
    t = tp.activity_table(logs)
    assert [v["steps"] for v in t.values()] == [1, 1, 1, 1]
    assert t["0"]["actions"]["none"] == 1.0 and t[">=10"]["actions"]["pad_medium"] == 1.0
    assert tp.family_shares({a.name: 1 / 8 for a in ACTIONS}) == pytest.approx(
        {"none": 0.125, "padding": 0.25, "jitter": 0.25, "dummy": 0.25, "combined": 0.125})


# ------------------------------------------------------------------------------ Gate 4 extension (D48)
def test_paired_difference_statistics():
    from select_checkpoint import paired
    a = np.array([0.10, 0.20, 0.30, 0.40])
    b = np.array([0.05, 0.15, 0.20, 0.30])
    r = paired(a, b)
    d = a - b
    assert r["n"] == 4 and r["mean"] == pytest.approx(d.mean())
    assert r["se"] == pytest.approx(d.std(ddof=1) / 2)
    assert r["ci"][0] < r["mean"] < r["ci"][1]


def test_validation_unseen_check_detects_leakage(blocks):
    import dataclasses
    from select_checkpoint import assert_validation_unseen
    p = ProxyAttacker({}, 0, {"event": list(DEVICES)})
    p.train_rows = {("event", 0): frozenset({1, 2, 3}), ("event", 1): frozenset({4, 5})}
    val = [dataclasses.replace(blocks[0], win_row=np.array([100, 101])),
           dataclasses.replace(blocks[1], win_row=np.array([102]))]
    assert assert_validation_unseen(p, val) == {"validation_windows": 3, "proxy_models_checked": 2, "overlap": 0}
    leaky = [dataclasses.replace(blocks[0], win_row=np.array([100, 4]))]
    with pytest.raises(AssertionError, match="validation windows found"):
        assert_validation_unseen(p, leaky)


def test_episodes_refuse_test_blocks():
    import run_gate3_validation as g3
    with pytest.raises(ValueError, match="test data"):
        g3._episodes(({"type": "constant", "action": 0, "name": "x"}, 0.5, [], "test_blocks"))


def test_activity_rule_reads_unnormalised_counts():
    import run_gate3_validation as g3
    from rl.observation import ObservationNormaliser
    nz = ObservationNormaliser(np.linspace(0.1, 1.9, 19), np.linspace(1.0, 2.0, 19), 10, "test")
    g3._W["norm"] = nz
    rule = g3.make_policy({"type": "activity_rule", "min_pkts": 3, "action_on": 6, "action_off": 0})

    def obs_with(out_n, in_n):
        raw = np.zeros(28)
        raw[4], raw[5] = np.log1p(out_n), np.log1p(in_n)
        return nz.apply(raw)
    assert rule(obs_with(2, 1), None) == 6          # 3 packets in the last 10 s
    assert rule(obs_with(1, 1), None) == 0          # 2 packets
    assert rule(obs_with(0, 0), None) == 0
    g3._W.pop("norm")
