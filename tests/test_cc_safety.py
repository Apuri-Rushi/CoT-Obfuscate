"""CC-PPO safety layer, reward variant, profiles and environment (synthetic traces; no PPO training except a
256-step MaskablePPO smoke test)."""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "04_Implementation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from context.profiles import (HELD_OUT, PREFERENCES, all_profiles, numeric_static, structured_vector,  # noqa: E402
                              validate_cc_profile)
from context.schema import ContextSchemaError  # noqa: E402
from rl.actions import ACTIONS, N_ACTIONS, NOOP  # noqa: E402
from rl.cc_env import CCEnv, CCSession  # noqa: E402
from rl.data import Block  # noqa: E402
from rl.observation import OBS_DIM, ObservationNormaliser  # noqa: E402
from rl.safety import (ALWAYS_FEASIBLE, GuardedShaper, action_mask, outbound_rate_bound,  # noqa: E402
                       padding_cost, remaining_budget)
from rl.shaping import PolicyShaper, make_draws  # noqa: E402
from test_rl_environment import DEVICES, DIST, SIM, make_block, rcfg  # noqa: E402

B_REF = 0.5 * float(np.mean(DIST.sizes[1]))


def bare_block(times, sizes, dirs, start=0.0, end=None) -> Block:
    times = np.asarray(times, "f8")
    end = float(end if end is not None else (times.max() + 10 if len(times) else start + 100))
    z = np.zeros(0)
    return Block("cap-x", "train", float(start), end, times, np.asarray(sizes, "i8"), np.asarray(dirs, "i1"),
                 z, z, z.astype(str), z.astype(str), z.astype(int), z.astype(int), np.zeros((0, 39)))


def random_trace(rng, start, dur):
    """Variable-rate trace: piecewise rates 0..50 /s, sizes incl. 1,514 B, both directions."""
    t, cur = [], start
    while cur < start + dur:
        seg = rng.uniform(5, 60)
        rate = rng.choice([0.0, 0.2, 2.0, 10.0, 50.0])
        n = rng.poisson(rate * seg)
        t.extend(rng.uniform(cur, min(cur + seg, start + dur), n))
        cur += seg
    t = np.sort(np.array(t))
    s = rng.choice([60, 400, 1200, 1514], len(t))
    d = rng.choice(np.array([1, -1], "i1"), len(t))
    return t, s, d


def session(block, t0, t1, b, seed=0, safety=True, window_s=60.0, episode_s=None):
    cfg = rcfg(budget_fraction=b, budget_window_s=window_s, episode_s=episode_s or (t1 - t0))
    return CCSession(block, t0, t1, seed=seed, keys=("t",), size_dist=DIST, sim_cfg=SIM, reward_cfg=cfg,
                     safety=safety)


# ------------------------------------------------------------------------------ ledger and costs
def test_remaining_budget_rolling_window_expiry():
    h = deque([10, 20, 30, 40], maxlen=4)
    assert remaining_budget(h, 4, 100) == 100 - 90          # last W/dt - 1 = 3 completed steps
    h.append(50)                                             # step with 10 B expires
    assert remaining_budget(h, 4, 100) == 100 - 120
    assert remaining_budget(deque(maxlen=4), 4, 100) == 100
    assert remaining_budget(deque([7], maxlen=1), 1, 100) == 100    # window of one step: nothing carried


def test_padding_cost_respects_cap_and_never_shrinks():
    assert padding_cost(100, 64, 1514) == 64
    assert padding_cost(1500, 100, 1514) == 14
    assert padding_cost(1514, 100, 1514) == 0
    assert padding_cost(1600, 100, 1514) == 0
    assert padding_cost(1500, 100, None) == 100


# ------------------------------------------------------------------------------ property: never over budget
@pytest.mark.parametrize("seed", range(12))
def test_randomised_zero_overspend_with_mask_unaware_actions(seed):
    rng = np.random.default_rng(seed)
    t, s, d = random_trace(rng, 0.0, 400.0)
    blk = bare_block(t, s, d, 0.0, 420.0)
    b = float(rng.choice([1e-4, 0.01, 0.1, 0.5, 2.0]))
    ses = session(blk, 20.0, 380.0, b, seed=seed, window_s=float(rng.choice([2.0, 30.0, 60.0])))
    while not ses.done:
        a = int(rng.integers(N_ACTIONS))                     # ignores the mask: the guard alone must hold
        ses.step(a)
        assert sum(ses.history) <= ses.cfg.budget_bytes + 1e-9
        assert ses.excess_now == 0.0
    assert ses.metrics()["steps_over_budget"] == 0


@pytest.mark.parametrize("seed", range(6))
def test_randomised_zero_overspend_with_masked_policy_and_unguarded_contrast(seed):
    rng = np.random.default_rng(100 + seed)
    t, s, d = random_trace(rng, 0.0, 300.0)
    blk = bare_block(t, s, d, 0.0, 320.0)
    g, u = session(blk, 10.0, 290.0, 0.05, seed=seed), session(blk, 10.0, 290.0, 0.05, seed=seed, safety=False)
    while not g.done:
        m = g.mask()
        assert m[NOOP] and all(m[i] for i in ALWAYS_FEASIBLE)
        g.step(int(rng.choice(np.flatnonzero(m))))
        u.step(6)                                             # unguarded dummy_medium for contrast
        assert sum(g.history) <= g.cfg.budget_bytes + 1e-9
    assert g.metrics()["steps_over_budget"] == 0
    assert u.metrics()["steps_over_budget"] > 0               # the contrast really overspends


def test_zero_remaining_budget_masks_all_byte_actions_and_adds_nothing():
    blk = make_block(11, "dev-a")
    ses = session(blk, blk.start + 100, blk.start + 400, 1e-9)
    blocked = 0
    for _ in range(50):
        m = ses.mask()
        assert all(m[i] for i in ALWAYS_FEASIBLE)
        n_hat = outbound_rate_bound(ses.block.times, ses.block.directions, ses.t)
        for a in ACTIONS:                                     # a permitted byte action must cost 0 this step
            if m[a.index] and a.index not in ALWAYS_FEASIBLE:
                assert ses.shaper.dummy_cost(ses.t, ses.t + ses.dt, a.index) + (a.pad_max_bytes or 0) * n_hat == 0
        blocked += int(not m[6])
        ses.step(6)                                           # requested anyway: guard refuses
    assert blocked > 0
    assert ses.acc["added_bytes"] == 0 and ses.shaper.refused_events > 0


def test_guard_boundary_exact_allowance_executes_and_one_byte_less_refuses():
    blk = make_block(12, "dev-b")
    a0, a1 = blk.start + 100, blk.start + 400
    i, j = np.searchsorted(blk.times, [a0, a1])
    seg = (blk.times[i:j], blk.sizes[i:j], blk.directions[i:j])
    draws = make_draws(seg[1], seg[2], a0, a1, DIST, 5, ("k",))
    acc = np.flatnonzero(draws.cand_u < 1.0)                  # dummy_medium accepts every candidate
    c0 = float(draws.cand_time[acc[0]])
    t_end = c0 + 1e-6
    size = int(draws.cand_size[acc[0]])
    for allow, expect in ((size, size), (size - 1, 0)):
        sh = GuardedShaper(*seg, draws, SIM)
        sh.allowance = np.inf
        sh.advance(c0 - 1e-6, NOOP)
        sh.allowance = allow
        st = sh.advance(t_end, 6)
        assert st.added_bytes == expect


def test_guard_is_transparent_when_budget_is_slack():
    rng = np.random.default_rng(3)
    t, s, d = random_trace(rng, 0.0, 300.0)
    draws = make_draws(s, d, 0.0, 300.0, DIST, 9, ("k",))
    g, p = GuardedShaper(t, s, d, draws, SIM), PolicyShaper(t, s, d, draws, SIM)
    for k in range(1, 300):
        a = int(rng.integers(N_ACTIONS))
        g.allowance = np.inf
        assert g.advance(float(k), a).added_bytes == p.advance(float(k), a).added_bytes
    rg, rp = g.emitted_record(), p.emitted_record()
    assert all(np.array_equal(rg[k], rp[k]) for k in ("time", "size", "direction"))


def test_dummy_cost_equals_executed_dummy_bytes_from_own_schedule():
    blk = make_block(13, "dev-c")
    ses = session(blk, blk.start + 100, blk.start + 600, 100.0)
    for _ in range(200):
        c = ses.shaper.dummy_cost(ses.t, ses.t + ses.dt, 6)
        before = ses.shaper.replay.overhead.dummy_bytes
        ses.step(6)
        assert ses.shaper.replay.overhead.dummy_bytes - before == c


def test_mask_is_causal_future_traffic_cannot_change_it():
    rng = np.random.default_rng(4)
    t, s, d = random_trace(rng, 0.0, 300.0)
    cut = 150.0
    t2, s2, d2 = t.copy(), s.copy(), d.copy()
    fut = t2 >= cut
    s2[fut] = 1514
    d2[fut] = 1                                               # very different future traffic
    a, b = (session(bare_block(*x, 0.0, 320.0), 10.0, 290.0, 0.02, seed=1) for x in ((t, s, d), (t2, s2, d2)))
    while a.t + 1e-9 < cut - 1.0:
        assert np.array_equal(a.mask(), b.mask())
        assert outbound_rate_bound(a.block.times, a.block.directions, a.t) == \
            outbound_rate_bound(b.block.times, b.block.directions, b.t)
        act = int(np.flatnonzero(a.mask())[-1])
        a.step(act)
        b.step(act)


def test_outbound_rate_bound_uses_only_past_outbound_packets():
    times = np.array([0.1, 0.2, 0.3, 5.5, 5.6, 70.0])
    dirs = np.array([1, 1, -1, 1, 1, 1], "i1")
    assert outbound_rate_bound(times, dirs, 60.0) == 2
    assert outbound_rate_bound(times, dirs, 0.15) == 1
    assert outbound_rate_bound(times, dirs, 0.0) == 0


# ------------------------------------------------------------------------------ profiles
def test_nine_profiles_two_held_out_and_schema():
    P = all_profiles(B_REF)
    assert len(P) == 9 and {(p.budget_level, p.preference) for p in P if p.held_out} == set(HELD_OUT)
    d = P[0].as_dict()
    d["device_label"] = "x"
    with pytest.raises(ContextSchemaError):
        validate_cc_profile(d)
    v = structured_vector(P[4])
    assert v.shape == (7,) and v[:3].sum() == 1 and v[3:6].sum() == 1 and v[6] == PREFERENCES[P[4].preference]
    assert numeric_static(P[0]).shape == (5,)


# ------------------------------------------------------------------------------ environment
@pytest.fixture(scope="module")
def blocks():
    return [make_block(10 + i, dev, bias=150 * i) for i, dev in enumerate(DEVICES)]


def env(blocks, mode="structured", safety=True, variant="cc", lam=0.5, table=None):
    P = all_profiles(B_REF)
    return CCEnv(blocks, profiles=P, lambda_bal=lam, mode=mode, safety=safety, reward_variant=variant,
                 base_reward=rcfg(), llm_table=table, size_dist=DIST, sim_cfg=SIM,
                 normaliser=ObservationNormaliser.identity(), proxy=None)


def table4():
    return {p.key: np.full((3, 4), i / 10, np.float32) for i, p in enumerate(all_profiles(B_REF))}


def test_context_dimensions_and_held_out_profiles_never_trained(blocks):
    for mode, k in (("none", 0), ("numeric", 6), ("structured", 7), ("llm", 4), ("shuffled", 4)):
        e = env(blocks, mode, table=table4() if mode in ("llm", "shuffled") else None)
        obs, info = e.reset(seed=1)
        assert obs.shape == (OBS_DIM + k,) and e.observation_space.contains(obs)
    e = env(blocks)
    e.reset(seed=0)
    seen = {e.reset()[1]["profile"] for _ in range(200)}
    assert seen == {p.key for p in all_profiles(B_REF) if not p.held_out}


def test_llm_and_shuffled_context_vectors(blocks):
    T = table4()
    e = env(blocks, "llm", table=T)
    o, _ = e.reset(seed=0, options={"profile": "tight/balanced", "paraphrase": 2})
    assert np.allclose(o[OBS_DIM:], T["tight/balanced"][2])
    e = env(blocks, "shuffled", table=T)
    o, _ = e.reset(seed=0, options={"profile": "tight/balanced", "context_profile": "generous/privacy-first",
                                    "context_paraphrase": 1})
    assert np.allclose(o[OBS_DIM:], T["generous/privacy-first"][1])


def test_reward_variant_weights_and_zero_budget_term(blocks):
    lam = 0.37
    for key, mult in (("tight/privacy-first", 0.0), ("tight/balanced", 1.0), ("generous/utility-first", 2.0)):
        e = env(blocks, lam=lam)
        e.reset(seed=3, options={"profile": key})
        done = False
        while not done:
            _, _, _, done, info = e.step(6)
        m = info["episode_metrics"]
        assert m["overhead_weight"] == pytest.approx(mult * lam)
        assert m["components"]["budget"] == 0.0 and m["steps_over_budget"] == 0
        assert m["components"]["waste"] == pytest.approx(-mult * lam * m["added_bytes"] / (B_REF * e.cfg.episode_s))
    e = env(blocks, variant="old")
    e.reset(seed=3, options={"profile": "tight/utility-first"})
    assert e.cfg.eps == rcfg().eps


def test_projection_records_requested_and_executed(blocks):
    e = env(blocks)
    e.reset(seed=2, options={"profile": "tight/privacy-first"})
    proj = 0
    done = False
    while not done:
        m = e.action_masks()
        _, _, _, done, info = e.step(6)
        assert info["requested"] == 6 and info["executed"] == (6 if m[6] else NOOP)
        proj += int(not m[6])
    assert proj > 0 and info["episode_metrics"]["projected_requests"] == proj
    assert info["episode_metrics"]["requested_counts"][6] == e.cfg.episode_steps


def test_cc_episode_reproducible(blocks):
    out = []
    for _ in range(2):
        e = env(blocks)
        e.reset(seed=11)
        rng = np.random.default_rng(0)
        done = False
        while not done:
            _, _, _, done, info = e.step(int(rng.choice(np.flatnonzero(e.action_masks()))))
        out.append(info["episode_metrics"])
    a, b = out
    assert a["return"] == b["return"] and a["action_counts"] == b["action_counts"] and a["added_bytes"] == b["added_bytes"]


def test_unguarded_cc_env_matches_original_dynamics(blocks):
    """safety=False: CCSession reproduces the original Session exactly (rewards and bytes)."""
    e = env(blocks, mode="none", safety=False, variant="old")
    e.reset(seed=5, options={"profile": "moderate/balanced"})
    ses = CCSession(blocks[0], blocks[0].start + 200, blocks[0].start + 800, seed=7, keys=("x",), size_dist=DIST,
                    sim_cfg=SIM, reward_cfg=e.cfg, safety=False)
    from rl.environment import Session
    ref = Session(blocks[0], blocks[0].start + 200, blocks[0].start + 800, seed=7, keys=("x",), size_dist=DIST,
                  sim_cfg=SIM, reward_cfg=e.cfg)
    for k in range(600):
        a = k % N_ACTIONS
        assert ses.step(a)[0] == ref.step(a)[0]
    assert ses.metrics()["added_bytes"] == ref.metrics()["added_bytes"]


def test_maskable_ppo_smoke_never_executes_masked_actions(blocks):
    from gymnasium.utils.env_checker import check_env
    from sb3_contrib import MaskablePPO
    check_env(env(blocks), skip_render_check=True)
    e = env(blocks)
    m = MaskablePPO("MlpPolicy", e, n_steps=64, batch_size=32, n_epochs=1, seed=0, device="cpu")
    m.learn(256)
    e.reset(seed=1, options={"profile": "tight/privacy-first"})
    for _ in range(300):
        mask = e.action_masks()
        a, _ = m.predict(e._obs(), action_masks=mask, deterministic=False)
        _, _, _, done, info = e.step(int(a))
        assert info["requested"] == info["executed"] and mask[int(a)]
        if done:
            break
