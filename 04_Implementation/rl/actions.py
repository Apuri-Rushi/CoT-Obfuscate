"""Discrete shaping actions (D42).

Every action uses only parameter levels that were already approved for Milestones 3/4
(D28 padding, D29 jitter, D30 dummy rate); no new values are introduced:

==  ==============  =====================================================  =================
a   name            mechanism (outbound only, as in D28-D30)               M3 condition
==  ==============  =====================================================  =================
0   none            -                                                      original
1   pad_low         uniform padding 0..64 B                                pad_uniform_low
2   pad_medium      uniform padding 0..128 B                               pad_uniform_medium
3   jitter_low      delay ~ U[0, 5 ms]                                     jitter_low
4   jitter_medium   delay ~ U[0, 10 ms]                                    jitter_medium
5   dummy_low       dummies at 0.1 / s                                     dummy_low
6   dummy_medium    dummies at 0.5 / s                                     dummy_medium
7   combined_low    padding 0..64 B + jitter U[0, 5 ms] + 0.1 dummies / s  (low levels combined)
==  ==============  =====================================================  =================

An action is held for one decision interval. Padding and jitter apply to the real packets whose
ORIGINAL time falls in the interval; dummies are produced by thinning one Poisson candidate
stream of rate ``LAMBDA_MAX`` (acceptance probability ``rate / LAMBDA_MAX``), so a constant
action reproduces a homogeneous Poisson process of the action's rate (same thinning method as
D36). Uniform padding is used (not block padding) because block padding is deterministic and,
in M4, gave no different adaptive result; only uniform levels are in the approved list above.
"""
from __future__ import annotations

from dataclasses import dataclass

PAD_LEVELS_BYTES: tuple[int, ...] = (64, 128)          # D28 low / medium (uniform)
JITTER_LEVELS_S: tuple[float, ...] = (0.005, 0.010)    # D29 low / medium
DUMMY_RATES_HZ: tuple[float, ...] = (0.1, 0.5)         # D30 low / medium
LAMBDA_MAX: float = max(DUMMY_RATES_HZ)                # candidate-stream rate for thinning
DIRECTIONS: tuple[int, ...] = (1,)                     # outbound only (D28-D30)


@dataclass(frozen=True)
class ActionSpec:
    index: int
    name: str
    pad_max_bytes: int | None = None
    jitter_max_s: float | None = None
    dummy_rate_hz: float = 0.0

    @property
    def is_noop(self) -> bool:
        return self.pad_max_bytes is None and self.jitter_max_s is None and self.dummy_rate_hz == 0.0

    def as_condition_dict(self) -> dict:
        """The equivalent constant M3 condition (``obfuscation.transform.Condition`` format)."""
        d = {}
        if self.pad_max_bytes is not None:
            d["padding"] = {"policy": "uniform", "max_bytes": self.pad_max_bytes}
        if self.jitter_max_s is not None:
            d["jitter"] = {"max_delay_s": self.jitter_max_s}
        if self.dummy_rate_hz:
            d["dummy"] = {"rate_hz": self.dummy_rate_hz}
        return d


ACTIONS: tuple[ActionSpec, ...] = (
    ActionSpec(0, "none"),
    ActionSpec(1, "pad_low", pad_max_bytes=64),
    ActionSpec(2, "pad_medium", pad_max_bytes=128),
    ActionSpec(3, "jitter_low", jitter_max_s=0.005),
    ActionSpec(4, "jitter_medium", jitter_max_s=0.010),
    ActionSpec(5, "dummy_low", dummy_rate_hz=0.1),
    ActionSpec(6, "dummy_medium", dummy_rate_hz=0.5),
    ActionSpec(7, "combined_low", pad_max_bytes=64, jitter_max_s=0.005, dummy_rate_hz=0.1),
)
N_ACTIONS = len(ACTIONS)
NOOP = 0


def action_spec(a) -> ActionSpec:
    """Validate an action index (rejects bools, non-integers and out-of-range values)."""
    if isinstance(a, bool):
        raise ValueError(f"invalid action {a!r}")
    try:
        i = int(a)
    except (TypeError, ValueError):
        raise ValueError(f"invalid action {a!r}") from None
    if i != a or not 0 <= i < N_ACTIONS:
        raise ValueError(f"invalid action {a!r}; expected an integer in [0, {N_ACTIONS})")
    return ACTIONS[i]


def _check_table() -> None:
    for i, s in enumerate(ACTIONS):
        assert s.index == i
        assert s.pad_max_bytes in (None, *PAD_LEVELS_BYTES)
        assert s.jitter_max_s in (None, *JITTER_LEVELS_S)
        assert s.dummy_rate_hz in (0.0, *DUMMY_RATES_HZ)
        assert s.dummy_rate_hz <= LAMBDA_MAX


_check_table()
