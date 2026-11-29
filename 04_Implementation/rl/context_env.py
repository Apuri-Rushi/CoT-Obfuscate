"""Context-augmented observation path (D49). The feature-only path (``ShapingEnv``, 28 values) is unchanged.

``MultiBudgetContextEnv`` draws the operator's budget level per episode from the approved D44 fractions and
optionally appends a context vector that is constant for the whole episode (computed offline; no LLM call
inside the 1 s decision loop):

* ``none``      - the unchanged 28-value observation (feature-only baseline);
* ``llm``       - + the cached MiniLM embedding of TinyLlama's description of the TRUE operator profile;
* ``shuffled``  - + the embedding of an independently drawn profile (same dimension, no information about
                  the episode's budget; controls for input size / noise);
* ``numeric``   - + the budget fraction b itself (one scalar; tests whether the LLM representation adds
                  anything over the raw setting).

Both budget draws (true and shuffled) are made in every mode, before the parent's draws, so all modes see
identical episode segments and shaping draws for the same seed. ``options`` may fix ``budget`` and
``context_budget`` (evaluation).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from .environment import ShapingEnv
from .observation import CLIP, OBS_DIM
from .reward import RewardConfig

MODES = ("none", "llm", "shuffled", "numeric")


class MultiBudgetContextEnv(ShapingEnv):
    def __init__(self, blocks, *, budget_cfgs: dict[float, RewardConfig], mode: str,
                 context_table: dict[float, np.ndarray] | None = None, **kw):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.budgets = sorted(budget_cfgs)
        if mode in ("llm", "shuffled"):
            if context_table is None or set(context_table) != set(self.budgets):
                raise ValueError("context_table must hold one embedding per budget")
            dims = {np.asarray(v).shape for v in context_table.values()}
            if len(dims) != 1:
                raise ValueError("context embeddings differ in shape")
        self.budget_cfgs, self.mode = dict(budget_cfgs), mode
        self.context_table = {b: np.asarray(v, dtype=np.float32) for b, v in (context_table or {}).items()}
        super().__init__(blocks, reward_cfg=budget_cfgs[self.budgets[0]], **kw)
        self.ctx_dim = {"none": 0, "numeric": 1}.get(mode, next(iter(self.context_table.values())).shape[0]
                                                      if self.context_table else 0)
        self.observation_space = gym.spaces.Box(-CLIP, CLIP, shape=(OBS_DIM + self.ctx_dim,), dtype=np.float32)
        self.budget = self.context_budget = self.budgets[0]
        self._ctx = np.zeros(self.ctx_dim, dtype=np.float32)

    def _context_vector(self) -> np.ndarray:
        if self.mode == "none":
            return np.zeros(0, dtype=np.float32)
        if self.mode == "numeric":
            return np.array([self.budget], dtype=np.float32)
        b = self.budget if self.mode == "llm" else self.context_budget
        return self.context_table[b]

    def _obs(self) -> np.ndarray:
        base = super()._obs()
        return np.concatenate([base, self._ctx]).astype(np.float32) if self.ctx_dim else base

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            gym.Env.reset(self, seed=seed)
        opts = dict(options or {})
        i_true = int(self.np_random.integers(len(self.budgets)))      # always drawn (identical streams in all modes)
        i_ctx = int(self.np_random.integers(len(self.budgets)))
        self.budget = float(opts.pop("budget", self.budgets[i_true]))
        self.context_budget = float(opts.pop("context_budget", self.budgets[i_ctx]))
        if self.budget not in self.budget_cfgs:
            raise ValueError(f"budget {self.budget} not configured")
        self.cfg = self.budget_cfgs[self.budget]
        self._ctx = self._context_vector()
        obs, info = super().reset(seed=None, options=opts)
        info.update(budget=self.budget, context_budget=self.context_budget)
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if trunc:
            info["episode_metrics"]["budget_fraction"] = self.budget
        return obs, r, term, trunc, info
