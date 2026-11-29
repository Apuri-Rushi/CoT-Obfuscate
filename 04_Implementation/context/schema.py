"""Defender-known context: the operator profile (D49).

Only settings the defender (the home-network operator) chooses or knows *without looking at the traffic
labels* are allowed: the cover-traffic bandwidth budget it is willing to spend, the averaging window of that
budget, the latency it tolerates and the shaping mechanisms it has enabled. Anything that could carry
ground truth or evaluation information (device / class labels, capture or event identifiers, addresses,
attacker outputs, test data, future packets) is rejected, as is any unknown field.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

ALLOWED_LEVELS = {"tight": 0.25, "moderate": 0.5, "generous": 1.0}     # the approved D44 budget fractions
ALLOWED_MECHANISMS = ("packet padding", "timing jitter", "dummy packets")
FIELDS = ("budget_level", "budget_fraction", "budget_bytes_per_s", "budget_window_s",
          "max_added_latency_ms", "mechanisms")
# substrings that must never appear in a field name (defence in depth: unknown fields are rejected anyway)
FORBIDDEN_KEY_PARTS = ("device", "label", "class", "capture", "event", "mac", "ip_", "address", "attacker",
                       "predict", "proba", "test", "truth", "gt_", "user", "name", "location", "future",
                       "packet_time", "split", "window_id", "row")


class ContextSchemaError(ValueError):
    pass


@dataclass(frozen=True)
class OperatorProfile:
    budget_level: str               # tight / moderate / generous
    budget_fraction: float          # b (x B_ref)
    budget_bytes_per_s: float       # b * B_ref, rounded to 0.1 B/s
    budget_window_s: float          # rolling budget window (600 s)
    max_added_latency_ms: float     # simulator latency bound (D31: 50 ms)
    mechanisms: tuple[str, ...]     # enabled shaping mechanisms

    def as_dict(self) -> dict:
        d = asdict(self)
        d["mechanisms"] = list(self.mechanisms)
        return d

    def canonical_json(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))


def validate_profile(d: dict) -> OperatorProfile:
    if not isinstance(d, dict):
        raise ContextSchemaError("profile must be a mapping")
    for k in d:
        kl = str(k).lower()
        if any(p in kl for p in FORBIDDEN_KEY_PARTS):
            raise ContextSchemaError(f"forbidden context field {k!r}")
    unknown = set(d) - set(FIELDS)
    if unknown:
        raise ContextSchemaError(f"unknown context fields {sorted(unknown)}")
    missing = set(FIELDS) - set(d)
    if missing:
        raise ContextSchemaError(f"missing context fields {sorted(missing)}")
    lvl = d["budget_level"]
    if lvl not in ALLOWED_LEVELS:
        raise ContextSchemaError(f"budget_level must be one of {sorted(ALLOWED_LEVELS)}")
    b = float(d["budget_fraction"])
    if abs(b - ALLOWED_LEVELS[lvl]) > 1e-9:
        raise ContextSchemaError(f"budget_fraction {b} does not match level {lvl!r}")
    rate, win, lat = float(d["budget_bytes_per_s"]), float(d["budget_window_s"]), float(d["max_added_latency_ms"])
    if not (0 < rate < 1e6 and 0 < win <= 86400 and 0 < lat <= 1000):
        raise ContextSchemaError("numeric context value out of range")
    mech = tuple(d["mechanisms"])
    if not mech or any(m not in ALLOWED_MECHANISMS for m in mech):
        raise ContextSchemaError(f"mechanisms must be a non-empty subset of {ALLOWED_MECHANISMS}")
    return OperatorProfile(lvl, b, rate, win, lat, mech)


def make_profile(level: str, b_ref_bytes_per_s: float, budget_window_s: float = 600.0,
                 max_added_latency_ms: float = 50.0, mechanisms=ALLOWED_MECHANISMS) -> OperatorProfile:
    b = ALLOWED_LEVELS[level]
    return validate_profile({"budget_level": level, "budget_fraction": b,
                             "budget_bytes_per_s": round(b * float(b_ref_bytes_per_s), 1),
                             "budget_window_s": float(budget_window_s),
                             "max_added_latency_ms": float(max_added_latency_ms), "mechanisms": list(mechanisms)})


def render_profile(p: OperatorProfile) -> str:
    """Deterministic natural-language rendering of the profile (the LLM's input, not its output)."""
    return (f"Operator profile. Cover-traffic bandwidth budget: {p.budget_level} "
            f"({int(round(p.budget_fraction * 100))}% of the reference dummy-traffic rate, at most "
            f"{p.budget_bytes_per_s:.0f} bytes per second averaged over {p.budget_window_s / 60:.0f} minutes). "
            f"Maximum added latency per packet: {p.max_added_latency_ms:.0f} ms. "
            f"Enabled mechanisms: {', '.join(p.mechanisms)}.")
