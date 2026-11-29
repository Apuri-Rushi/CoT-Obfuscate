"""CC-PPO environment (D50; approved 2026-11-27). M5 ``ShapingEnv`` / ``Session`` and M6 ``context_env`` are unchanged.

* Profiles: budget level x preference (``context.profiles``); training samples only non-held-out profiles.
* Reward: the existing D44 component functions with the profile's budget and, as the overhead weight
  (``RewardConfig.eps``, reported as "overhead"), lambda(omega) = multiple x lambda_bal (frozen calibration) for
  ``reward_variant="cc"``, or the original eps = 0.01 for ``reward_variant="old"`` (P2). Privacy, latency and
  violation terms are unchanged. With the safety layer the budget term is identically 0 (asserted; a non-zero
  value stops the run as a safety-layer bug).
* Safety layer (``safety=True``): level-1 mask (``action_masks()``) + level-2 guard; requests that the mask
  forbids are projected to ``none`` (only possible for policies that do not use the mask) and recorded.
* Context modes: none (A, 28) | numeric (B, +6) | structured (C, +7) | llm (D, +k) | shuffled (D', +k).
"""
from __future__ import annotations

from dataclasses import replace

import gymnasium as gym
import numpy as np

from context.profiles import CCProfile, numeric_static, structured_vector

from .actions import N_ACTIONS, NOOP, action_spec
from .environment import Session, ShapingEnv
from .observation import CLIP, OBS_DIM
from .reward import RewardConfig
from .safety import GuardedShaper, action_mask, outbound_rate_bound, remaining_budget

MODES = ("none", "numeric", "structured", "llm", "shuffled")


class CCSession(Session):
    def __init__(self, *a, safety: bool = True, sim_cfg: dict, **kw):
        super().__init__(*a, sim_cfg=sim_cfg, **kw)
        self.safety = bool(safety)
        if self.safety:
            self.shaper = GuardedShaper(*self.seg, self.shaper.draws, sim_cfg)

    def remaining(self) -> float:
        return remaining_budget(self.history, self.cfg.window_steps, self.cfg.budget_bytes)

    def mask(self) -> np.ndarray:
        if not self.safety:
            return np.ones(N_ACTIONS, dtype=bool)
        t_next = min(self.t + self.dt, self.t1)
        n_hat = outbound_rate_bound(self.block.times, self.block.directions, self.t)
        return action_mask(self.shaper, self.remaining(), self.t, t_next, n_hat)

    def step(self, action):
        if self.safety:
            self.shaper.allowance = self.remaining()
        r, info = super().step(action)
        if self.safety and self.excess_now > 1e-9:
            raise AssertionError(f"safety layer overspent: excess {self.excess_now} B")
        return r, info

    def metrics(self) -> dict:
        m = super().metrics()
        m["refused_bytes"] = int(getattr(self.shaper, "refused_bytes", 0))
        m["refused_events"] = int(getattr(self.shaper, "refused_events", 0))
        return m


class CCEnv(ShapingEnv):
    def __init__(self, blocks, *, profiles: list[CCProfile], lambda_bal: float, mode: str, safety: bool = True,
                 reward_variant: str = "cc", base_reward: RewardConfig, llm_table: dict | None = None,
                 train_profiles_only: bool = True, **kw):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if reward_variant not in ("cc", "old"):
            raise ValueError("reward_variant must be 'cc' or 'old'")
        if not lambda_bal >= 0:
            raise ValueError("lambda_bal must be >= 0")
        self.all_profiles = list(profiles)
        self.train_profiles = [p for p in profiles if not p.held_out] if train_profiles_only else list(profiles)
        self.by_key = {p.key: p for p in profiles}
        if mode in ("llm", "shuffled"):
            if not llm_table or set(llm_table) != set(self.by_key):
                raise ValueError("llm_table must hold paraphrase embeddings for every profile")
        self.mode, self.safety, self.reward_variant = mode, bool(safety), reward_variant
        self.lambda_bal, self.llm_table = float(lambda_bal), llm_table or {}
        self.cfgs = {p.key: replace(base_reward, budget_fraction=p.budget_fraction,
                                    eps=(p.lambda_multiple * self.lambda_bal if reward_variant == "cc"
                                         else base_reward.eps)) for p in profiles}
        first = self.train_profiles[0]
        super().__init__(blocks, reward_cfg=self.cfgs[first.key], **kw)
        k = next(iter(self.llm_table.values())).shape[1] if self.llm_table else 0
        self.ctx_dim = {"none": 0, "numeric": 6, "structured": 7, "llm": k, "shuffled": k}[mode]
        self.observation_space = gym.spaces.Box(-CLIP, CLIP, shape=(OBS_DIM + self.ctx_dim,), dtype=np.float32)
        self.profile = self.ctx_profile = first
        self.paraphrase = self.ctx_paraphrase = 0
        self.requested = np.zeros(N_ACTIONS, dtype="i8")
        self.projected = 0

    # ------------------------------------------------------------------ context
    def _static_ctx(self) -> np.ndarray:
        if self.mode == "structured":
            return structured_vector(self.profile)
        if self.mode == "llm":
            return np.asarray(self.llm_table[self.profile.key][self.paraphrase], dtype=np.float32)
        if self.mode == "shuffled":
            return np.asarray(self.llm_table[self.ctx_profile.key][self.ctx_paraphrase], dtype=np.float32)
        return np.zeros(0, dtype=np.float32)

    def _obs(self) -> np.ndarray:
        base = self.normaliser.apply(self.session.raw_observation())
        if self.mode == "none":
            return base
        if self.mode == "numeric":
            rem = self.session.remaining() / self.session.cfg.budget_bytes
            ctx = np.concatenate([numeric_static(self.profile)[:1], [np.clip(rem, 0, 1)],
                                  numeric_static(self.profile)[1:]]).astype(np.float32)
        else:
            ctx = self._ctx
        return np.concatenate([base, ctx]).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def action_masks(self) -> np.ndarray:
        return self.session.mask()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            gym.Env.reset(self, seed=seed)
        opts = dict(options or {})
        # all draws are made in every mode so that modes share episode segments and shaping draws
        ip = int(self.np_random.integers(len(self.train_profiles)))
        ic = int(self.np_random.integers(len(self.train_profiles)))
        npar = len(next(iter(self.llm_table.values()))) if self.llm_table else 1
        ipar, icpar = int(self.np_random.integers(npar)), int(self.np_random.integers(npar))
        self.profile = self.by_key[opts.pop("profile")] if "profile" in opts else self.train_profiles[ip]
        self.ctx_profile = self.by_key[opts.pop("context_profile")] if "context_profile" in opts else self.train_profiles[ic]
        self.paraphrase = int(opts.pop("paraphrase", ipar))
        self.ctx_paraphrase = int(opts.pop("context_paraphrase", icpar))
        self.cfg = self.cfgs[self.profile.key]
        self._ctx = self._static_ctx()
        self.requested[:] = 0
        self.projected = 0
        if "block" in opts:
            bi = int(opts.pop("block"))
        else:
            bi = int(self.np_random.choice(len(self.blocks), p=self.block_p))
        lo, hi = self.ranges[bi]
        s = float(opts.pop("start")) if "start" in opts else float(lo + (hi - lo) * self.np_random.random())
        if not lo - 1e-9 <= s <= hi + 1e-9:
            raise ValueError("episode start outside the admissible range")
        draw_seed = int(self.np_random.integers(0, 2**31 - 1))
        b = self.blocks[bi]
        self.session = CCSession(b, s - self.policy_warmup_s, s + self.cfg.episode_s, seed=draw_seed,
                                 keys=(self.stream, "episode", b.capture_id), size_dist=self.size_dist,
                                 sim_cfg=self.sim_cfg, reward_cfg=self.cfg, proxy=self.proxy,
                                 p0=self.p0[bi] if self.p0 is not None else None, scored_from=s, safety=self.safety)
        self.episode += 1
        return self._obs(), {"block": bi, "profile": self.profile.key, "context_profile": self.ctx_profile.key}

    def step(self, action):
        a = action_spec(action).index
        self.requested[a] += 1
        executed = a
        if self.safety and not self.session.mask()[a]:
            executed = NOOP                                   # projection (mask-unaware policies only)
            self.projected += 1
        obs, r, term, trunc, info = super().step(executed)
        info.update(requested=a, executed=executed)
        if trunc:
            m = info["episode_metrics"]
            m.update(profile=self.profile.key, held_out=self.profile.held_out,
                     requested_counts=self.requested.tolist(), projected_requests=int(self.projected),
                     overhead_weight=self.cfg.eps)
        return obs, r, term, trunc, info
