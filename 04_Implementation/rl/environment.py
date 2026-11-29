"""Gymnasium environment for PPO traffic shaping (D41).

Episode: a scored segment ``[s, s + T)`` of ONE training block (``rl.data.Block``); T = 1,800 s
since correction R1 (3 x the 600 s budget window; Gate 2 used 600 s). The block is chosen with
probability proportional to its number of admissible start times and ``s`` is drawn uniformly
from ``[block.start + warmup_s + policy_warmup_s, block.end - T]``. Event / window / anchor times
play no part in choosing ``s`` and are never observed. The first observation already uses
``warmup_s`` = 60 s of causal history: the real packets of the same TRAINING block before ``s``.
Without a policy warm-up the shaping budget and the agent's own history start at zero. With
``policy_warmup_s`` > 0 (investigated for R1, off by default) the same policy acts for that long
before ``s`` on real traffic; those steps return reward 0 and are not part of the metrics.

Timing: the agent observes at ``t`` (traffic strictly before ``t``), chooses an action that
governs ``[t, t + dt)``, and receives the reward of that interval at ``t + dt``. Reward windows
are those fully inside the episode; a window is scored at the first decision time ``>=`` its end,
when its emitted packets are final (packets processed later are emitted at or after that time).
The episode ends by truncation after ``T / dt`` steps (``terminated`` is always False: the
segment end is a time limit, not a terminal state of the traffic).

``Session`` holds the step logic and is also used for continuous rollouts over whole blocks
(normaliser fitting, proxy training data), so training and rollouts share one code path.
"""
from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np

from traffic.feature_extractor import Window, summary_features

from .actions import ACTIONS, N_ACTIONS, NOOP, action_spec
from .data import Block
from .observation import OBS_DIM, CLIP, ObservationNormaliser, TrafficObserver, own_features, raw_observation
from .reward import COMPONENTS, RewardConfig, excess, step_reward
from .shaping import PolicyShaper, make_draws


class Session:
    """Shaping of ``block`` packets in ``[t0, t1)`` with decisions every ``dt``.

    ``scored_from`` (default ``t0``): steps that start before it are a same-policy warm-up. The
    agent acts and real shaped traffic is emitted (no fictitious bytes), so the rolling budget and
    own-history features are carried into the scored part, but warm-up steps receive reward 0 and
    are excluded from the metrics. Reward windows must lie fully inside ``[scored_from, t1)``.
    """

    def __init__(self, block: Block, t0: float, t1: float, *, seed: int, keys: tuple, size_dist, sim_cfg: dict,
                 reward_cfg: RewardConfig, proxy=None, p0: np.ndarray | None = None,
                 scored_from: float | None = None):
        if not (block.start <= t0 < t1 <= block.end):
            raise ValueError("session must lie inside its block")
        self.block, self.t0, self.t1 = block, float(t0), float(t1)
        self.scored_from = self.t0 if scored_from is None else float(scored_from)
        if not self.t0 <= self.scored_from < self.t1:
            raise ValueError("scored_from must lie in [t0, t1)")
        self.cfg = reward_cfg
        self.dt = reward_cfg.decision_s
        a, b = np.searchsorted(block.times, [t0, t1], side="left")
        self.seg = (block.times[a:b], block.sizes[a:b], block.directions[a:b])
        sa = np.searchsorted(block.times, self.scored_from, side="left")
        self.scored_real_bytes = float(block.sizes[sa:b].sum())
        draws = make_draws(self.seg[1], self.seg[2], t0, t1, size_dist, seed, keys)
        self.shaper = PolicyShaper(*self.seg, draws, sim_cfg)
        self.observer = TrafficObserver(block.times, block.sizes, block.directions)   # this block only
        w = (block.win_start >= self.scored_from) & (block.win_end <= t1)
        idx = np.flatnonzero(w)
        self.win_idx = idx[np.argsort(block.win_end[idx], kind="stable")]
        self.n_windows = len(self.win_idx)
        self.proxy = proxy
        self.p0 = p0
        self.next_win = 0
        self.t = self.t0
        self.steps = 0
        self.scored_steps = 0
        self.prev_action = NOOP
        self.history = deque(maxlen=reward_cfg.window_steps)          # added bytes per step
        self.excess_now = 0.0
        self.totals = {c: 0.0 for c in COMPONENTS}
        self.acc = {"added_bytes": 0, "padding_bytes": 0, "dummy_bytes": 0, "dummy_packets": 0,
                    "real_packets": 0, "latency_sum_s": 0.0, "latency_max_s": 0.0, "violations": 0,
                    "clipped_requests": 0, "steps_over_budget": 0, "max_excess_fraction": 0.0,
                    "integrated_excess_fraction_s": 0.0}
        self.action_counts = np.zeros(N_ACTIONS, dtype="i8")           # scored steps only
        self.window_log: list[dict] = []

    # ------------------------------------------------------------------ observation
    def raw_observation(self) -> np.ndarray:
        h = list(self.history)
        a10 = float(sum(h[-int(round(10 / self.dt)):])) if h else 0.0
        a60 = float(sum(h[-int(round(60 / self.dt)):])) if h else 0.0
        own = own_features(a10, a60, float(sum(h)), self.cfg.budget_bytes)
        return raw_observation(self.observer.features(self.t), own, self.prev_action)

    @property
    def done(self) -> bool:
        return self.t + 1e-9 >= self.t1

    @property
    def scoring(self) -> bool:
        """True if the NEXT step is scored (it starts at or after ``scored_from``)."""
        return self.t + 1e-9 >= self.scored_from

    # ------------------------------------------------------------------ step
    def step(self, action) -> tuple[float, dict]:
        spec = action_spec(action)
        if self.done:
            raise RuntimeError("session finished")
        scored = self.scoring
        t_next = min(self.t + self.dt, self.t1)
        if not scored:
            t_next = min(t_next, self.scored_from)
        st = self.shaper.advance(t_next, spec.index)
        self.history.append(st.added_bytes)
        rolling = float(sum(self.history))
        e = excess(rolling, self.cfg)
        self.excess_now = e
        p0, ppi = self._score_windows(t_next) if scored else (np.zeros(0), np.zeros(0))
        r, comp = step_reward(p0=p0, p_pi=ppi, n_windows=self.n_windows, excess_now=e,
                              added_bytes=st.added_bytes, latency_sum_s=st.latency_sum_s,
                              n_real=st.real_packets, violations=st.violations, cfg=self.cfg)
        if scored:
            for c in COMPONENTS:
                self.totals[c] += comp[c]
            a = self.acc
            for k in ("added_bytes", "padding_bytes", "dummy_bytes", "dummy_packets", "real_packets",
                      "violations"):
                a[k] += getattr(st, k)
            a["clipped_requests"] += st.clipped_requests
            a["latency_sum_s"] += st.latency_sum_s
            a["latency_max_s"] = max(a["latency_max_s"], st.latency_max_s)
            if e > 0:
                a["steps_over_budget"] += 1
                a["max_excess_fraction"] = max(a["max_excess_fraction"], e / self.cfg.budget_bytes)
                a["integrated_excess_fraction_s"] += (e / self.cfg.budget_bytes) * (t_next - self.t)
            self.action_counts[spec.index] += 1
            self.scored_steps += 1
        else:
            r, comp = 0.0, {c: 0.0 for c in COMPONENTS}
        self.t = t_next
        self.steps += 1
        self.prev_action = spec.index
        return r, {"components": comp, "added_bytes": st.added_bytes, "rolling_bytes": rolling,
                   "excess_bytes": e, "action": spec.name, "scored": scored}

    def _score_windows(self, t_now: float) -> tuple[np.ndarray, np.ndarray]:
        """Score the reward windows that ended by ``t_now`` (their emitted packets are final)."""
        b = self.block
        due = []
        while self.next_win < self.n_windows and b.win_end[self.win_idx[self.next_win]] <= t_now + 1e-9:
            due.append(self.win_idx[self.next_win])
            self.next_win += 1
        if not due or self.proxy is None:
            return np.zeros(0), np.zeros(0)
        rec = self.shaper.emitted_record()
        X = np.zeros((len(due), b.win_X0.shape[1]))
        for n, i in enumerate(due):
            lo, hi = np.searchsorted(rec["time"], [b.win_start[i], b.win_end[i]], side="left")
            X[n] = summary_features(Window(rec["time"][lo:hi] - b.win_start[i], rec["size"][lo:hi],
                                           rec["direction"][lo:hi], float(b.win_end[i] - b.win_start[i])))
        p0 = np.zeros(len(due))
        ppi = np.zeros(len(due))
        for k in np.unique(b.win_kind[due]):
            m = b.win_kind[due] == k
            d = np.asarray(due)[m]
            ppi[m] = self.proxy.p_true(X[m], b.win_label[d], str(k), b.win_fold[d], rows=b.win_row[d])
            p0[m] = self.p0[d]
        for n, i in enumerate(due):
            self.window_log.append({"row": int(b.win_row[i]), "kind": str(b.win_kind[i]),
                                    "p0": float(p0[n]), "p_pi": float(ppi[n])})
        return p0, ppi

    def metrics(self) -> dict:
        """Metrics of the SCORED part (warm-up steps excluded)."""
        a = dict(self.acc)
        dur = self.t - self.scored_from
        a.update({
            "duration_s": dur, "steps": self.scored_steps, "warmup_steps": self.steps - self.scored_steps,
            "n_windows": self.n_windows,
            "return": float(sum(self.totals.values())), "components": dict(self.totals),
            "byte_overhead_ratio": a["added_bytes"] / self.scored_real_bytes if self.scored_real_bytes > 0 else None,
            "added_bytes_per_s": a["added_bytes"] / dur if dur > 0 else 0.0,
            "latency_mean_s": a["latency_sum_s"] / a["real_packets"] if a["real_packets"] else 0.0,
            "budget_violation_duration_s": a["steps_over_budget"] * self.dt,
            "mean_excess_fraction": a["integrated_excess_fraction_s"] / dur if dur > 0 else 0.0,
            "final_excess_fraction": self.excess_now / self.cfg.budget_bytes,
            "action_counts": {ACTIONS[i].name: int(c) for i, c in enumerate(self.action_counts)},
            "mean_p0": float(np.mean([w["p0"] for w in self.window_log])) if self.window_log else None,
            "mean_p_pi": float(np.mean([w["p_pi"] for w in self.window_log])) if self.window_log else None,
        })
        return a


def shaped_window_features(session: Session) -> tuple[np.ndarray, np.ndarray]:
    """(window indices into the block, summary features) of every reward window of a FINISHED
    session, cut from its emitted trace exactly as the environment scores them."""
    if not session.done:
        raise RuntimeError("session not finished")
    b, rec = session.block, session.shaper.emitted_record()
    idx = np.sort(session.win_idx)
    X = np.zeros((len(idx), b.win_X0.shape[1]))
    for n, i in enumerate(idx):
        lo, hi = np.searchsorted(rec["time"], [b.win_start[i], b.win_end[i]], side="left")
        X[n] = summary_features(Window(rec["time"][lo:hi] - b.win_start[i], rec["size"][lo:hi],
                                       rec["direction"][lo:hi], float(b.win_end[i] - b.win_start[i])))
    return idx, X


def unshaped_p0(blocks: list[Block], proxy) -> list[np.ndarray]:
    """Proxy true-class probability of every reward window WITHOUT shaping (stored features)."""
    out = []
    for b in blocks:
        p = np.zeros(len(b.win_row))
        for k in np.unique(b.win_kind):
            m = b.win_kind == k
            p[m] = proxy.p_true(b.win_X0[m], b.win_label[m], str(k), b.win_fold[m], rows=b.win_row[m])
        out.append(p)
    return out


class ShapingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, blocks: list[Block], *, size_dist, sim_cfg: dict, reward_cfg: RewardConfig,
                 normaliser: ObservationNormaliser, proxy=None, warmup_s: float = 60.0, stream: str = "train",
                 policy_warmup_s: float = 0.0):
        super().__init__()
        if not blocks:
            raise ValueError("no blocks")
        self.blocks = list(blocks)
        self.size_dist, self.sim_cfg, self.cfg = size_dist, dict(sim_cfg), reward_cfg
        self.normaliser = normaliser
        self.warmup_s = float(warmup_s)                 # causal observation history (real packets)
        self.policy_warmup_s = float(policy_warmup_s)   # unscored same-policy steps before the scored episode
        self.stream = str(stream)
        T = reward_cfg.episode_s
        self.ranges = [(b.start + self.warmup_s + self.policy_warmup_s, b.end - T) for b in self.blocks]
        lengths = np.array([max(hi - lo, 0.0) for lo, hi in self.ranges])
        if not (lengths > 0).any():
            raise ValueError("no block is long enough for warm-up + one episode")
        self.block_p = lengths / lengths.sum()
        self.observation_space = gym.spaces.Box(-CLIP, CLIP, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.proxy = None
        self.p0 = None
        self.set_proxy(proxy)
        self.session: Session | None = None
        self.episode = 0

    def set_proxy(self, proxy) -> None:
        """Install (or refresh) the reward proxy and recompute the unshaped probabilities p0."""
        self.proxy = proxy
        self.p0 = unshaped_p0(self.blocks, proxy) if proxy is not None else None

    def _obs(self) -> np.ndarray:
        return self.normaliser.apply(self.session.raw_observation())

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        if "block" in opts:
            bi = int(opts["block"])
        else:
            bi = int(self.np_random.choice(len(self.blocks), p=self.block_p))
        lo, hi = self.ranges[bi]
        if hi < lo:
            raise ValueError("block too short for an episode")
        s = float(opts["start"]) if "start" in opts else float(lo + (hi - lo) * self.np_random.random())
        if not lo - 1e-9 <= s <= hi + 1e-9:
            raise ValueError("episode start outside the admissible range")
        draw_seed = int(self.np_random.integers(0, 2**31 - 1))
        b = self.blocks[bi]
        # s = start of the SCORED episode; with a policy warm-up the session starts policy_warmup_s earlier
        self.session = Session(b, s - self.policy_warmup_s, s + self.cfg.episode_s, seed=draw_seed,
                               keys=(self.stream, "episode", b.capture_id), size_dist=self.size_dist,
                               sim_cfg=self.sim_cfg, reward_cfg=self.cfg, proxy=self.proxy,
                               p0=self.p0[bi] if self.p0 is not None else None, scored_from=s)
        self.episode += 1
        # info is for logging only; SB3 never passes it to the policy
        return self._obs(), {"block": bi, "start_offset_s": s - b.start, "n_windows": self.session.n_windows}

    def step(self, action):
        if self.session is None:
            raise RuntimeError("call reset() first")
        r, info = self.session.step(action)
        truncated = self.session.done
        if truncated:
            info["episode_metrics"] = self.session.metrics()
        return self._obs(), float(r), False, bool(truncated), info


def rollout_block(block: Block, policy, *, seed: int, keys: tuple, size_dist, sim_cfg: dict,
                  reward_cfg: RewardConfig, normaliser: ObservationNormaliser, proxy=None, p0=None,
                  rng: np.random.Generator | None = None) -> tuple[Session, np.ndarray]:
    """Run ``policy(obs_normalised, rng) -> action`` continuously over the whole block.
    Returns the finished session and the raw observations seen at every decision."""
    rng = rng if rng is not None else np.random.default_rng(seed)
    s = Session(block, block.start, block.end, seed=seed, keys=keys, size_dist=size_dist, sim_cfg=sim_cfg,
                reward_cfg=reward_cfg, proxy=proxy, p0=p0)
    raws = []
    while not s.done:
        raw = s.raw_observation()
        raws.append(raw)
        s.step(policy(normaliser.apply(raw), rng))
    return s, np.asarray(raws)


# ------------------------------------------------------------------------------ simple policies
def constant_policy(a: int):
    action_spec(a)
    return lambda obs, rng: int(a)


def uniform_policy(obs, rng) -> int:
    return int(rng.integers(0, N_ACTIONS))


def marginal_policy(probs):
    """Actions drawn i.i.d. from a fixed distribution, independent of the observation
    (the marginal-matched random baseline)."""
    p = np.asarray(probs, dtype="f8")
    if p.shape != (N_ACTIONS,) or np.any(p < 0) or not np.isclose(p.sum(), 1.0):
        raise ValueError("probs must be a distribution over the actions")
    return lambda obs, rng: int(rng.choice(N_ACTIONS, p=p))
