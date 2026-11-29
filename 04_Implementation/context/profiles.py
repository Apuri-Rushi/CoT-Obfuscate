"""CC-PPO operator profiles (D50): budget level x privacy-versus-utility preference (9 profiles).

Only defender-chosen settings are used (no labels, identifiers, attacker outputs or traffic). The
preference sets the overhead weight of the reward, lambda(omega) = {0, lambda_bal, 2 lambda_bal}, where
lambda_bal is calibrated on TRAINING data (``calibrate_cc_reward.py``) and frozen.
Two profiles are held out from training (generalisation test).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schema import ALLOWED_LEVELS, ALLOWED_MECHANISMS, FORBIDDEN_KEY_PARTS, ContextSchemaError

PREFERENCES = {"privacy-first": 0.0, "balanced": 1.0, "utility-first": 2.0}     # multiples of lambda_bal
LEVELS = tuple(ALLOWED_LEVELS)                                                  # tight, moderate, generous
HELD_OUT = (("moderate", "balanced"), ("generous", "utility-first"))
PREF_TEXT = {"privacy-first": "privacy first: cover-traffic overhead is acceptable whenever it hides activity",
             "balanced": "balanced: every byte of cover traffic must be justified by a privacy gain",
             "utility-first": "utility first: cover traffic is costly and should be used sparingly"}
FIELDS = ("budget_level", "budget_fraction", "budget_bytes_per_s", "budget_window_s", "max_added_latency_ms",
          "mechanisms", "preference")


@dataclass(frozen=True)
class CCProfile:
    budget_level: str
    budget_fraction: float
    budget_bytes_per_s: float
    budget_window_s: float
    max_added_latency_ms: float
    mechanisms: tuple[str, ...]
    preference: str

    @property
    def key(self) -> str:
        return f"{self.budget_level}/{self.preference}"

    @property
    def lambda_multiple(self) -> float:
        return PREFERENCES[self.preference]

    @property
    def held_out(self) -> bool:
        return (self.budget_level, self.preference) in HELD_OUT

    def as_dict(self) -> dict:
        return {"budget_level": self.budget_level, "budget_fraction": self.budget_fraction,
                "budget_bytes_per_s": self.budget_bytes_per_s, "budget_window_s": self.budget_window_s,
                "max_added_latency_ms": self.max_added_latency_ms, "mechanisms": list(self.mechanisms),
                "preference": self.preference}


def validate_cc_profile(d: dict) -> CCProfile:
    if not isinstance(d, dict):
        raise ContextSchemaError("profile must be a mapping")
    for k in d:
        if any(p in str(k).lower() for p in FORBIDDEN_KEY_PARTS):
            raise ContextSchemaError(f"forbidden context field {k!r}")
    if set(d) != set(FIELDS):
        raise ContextSchemaError(f"fields must be exactly {FIELDS}")
    lvl, pref = d["budget_level"], d["preference"]
    if lvl not in ALLOWED_LEVELS or pref not in PREFERENCES:
        raise ContextSchemaError("unknown budget level or preference")
    b = float(d["budget_fraction"])
    if abs(b - ALLOWED_LEVELS[lvl]) > 1e-9:
        raise ContextSchemaError("budget_fraction does not match its level")
    mech = tuple(d["mechanisms"])
    if not mech or any(m not in ALLOWED_MECHANISMS for m in mech):
        raise ContextSchemaError("invalid mechanisms")
    rate, win, lat = float(d["budget_bytes_per_s"]), float(d["budget_window_s"]), float(d["max_added_latency_ms"])
    if not (0 < rate < 1e6 and 0 < win <= 86400 and 0 < lat <= 1000):
        raise ContextSchemaError("numeric context value out of range")
    return CCProfile(lvl, b, rate, win, lat, mech, pref)


def all_profiles(b_ref: float, window_s: float = 600.0, latency_ms: float = 50.0) -> list[CCProfile]:
    out = []
    for lvl in LEVELS:
        for pref in PREFERENCES:
            b = ALLOWED_LEVELS[lvl]
            out.append(validate_cc_profile({"budget_level": lvl, "budget_fraction": b,
                                            "budget_bytes_per_s": round(b * b_ref, 1), "budget_window_s": window_s,
                                            "max_added_latency_ms": latency_ms,
                                            "mechanisms": list(ALLOWED_MECHANISMS), "preference": pref}))
    return out


def render_cc_profile(p: CCProfile) -> str:
    return (f"Operator profile. Cover-traffic bandwidth budget: {p.budget_level} "
            f"({int(round(p.budget_fraction * 100))}% of the reference dummy-traffic rate, at most "
            f"{p.budget_bytes_per_s:.0f} bytes per second averaged over {p.budget_window_s / 60:.0f} minutes). "
            f"Operator preference: {PREF_TEXT[p.preference]}. "
            f"Maximum added latency per packet: {p.max_added_latency_ms:.0f} ms.")


def structured_vector(p: CCProfile) -> np.ndarray:
    """C: one-hot budget level (3), one-hot preference (3), lambda / lambda_bal (1)."""
    v = np.zeros(7, dtype=np.float32)
    v[LEVELS.index(p.budget_level)] = 1.0
    v[3 + list(PREFERENCES).index(p.preference)] = 1.0
    v[6] = PREFERENCES[p.preference]
    return v


def numeric_static(p: CCProfile) -> np.ndarray:
    """B (static part): budget fraction, latency limit / 50 ms, mechanism flags. The dynamic remaining-budget
    fraction is appended by the environment. Carries NO preference information (by specification)."""
    return np.array([p.budget_fraction, p.max_added_latency_ms / 50.0] +
                    [1.0 if m in p.mechanisms else 0.0 for m in ALLOWED_MECHANISMS], dtype=np.float32)
