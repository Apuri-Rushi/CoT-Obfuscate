"""Whole-trace transformation through TrafficReplay (decisions D26-D32).

A *condition* is any combination of the three mechanisms (each optional). For one capture's
device trace it:

1. draws padding / jitter requests and a dummy schedule from independent generators keyed by
   ``(seed, capture_id, mechanism)``;
2. replays the trace with ``TrafficReplay`` (simulator config: padding cap, link rate, latency
   bound), interleaving time-driven dummies with real packets in simulation-clock order (a dummy
   scheduled at the same instant as a real packet is processed first);
3. returns the emitted trace sorted by emission time, with per-packet ground truth
   (``is_dummy``, ``orig_index``, ``orig_time``, ``orig_size``) and the trace-level overhead.

Every real packet is emitted exactly once (checked); nothing is dropped. The original trace
arrays are never modified.

Milestone 4 additions (backward compatible):
* ``dummy_activity`` mechanism (D36, ``obfuscation.activity``): causal activity-aware dummies;
  mutually exclusive with the constant-rate ``dummy`` mechanism.
* ``role`` (D34): when given, every generator is keyed by ``(seed, role, capture_id, mechanism)``
  so the train / val / test transformations use independent random streams. With
  ``role=None`` the keys are exactly those of Milestone 3 (results reproducible).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from traffic.traffic_replay import TrafficReplay

from .activity import ActivityConfig, activity_schedule
from .dummy import DummyConfig, SizeDistribution, dummy_schedule
from .jitter import JitterConfig, jitter_requests
from .padding import PaddingConfig, padding_requests
from .seeding import generator


@dataclass(frozen=True)
class Condition:
    name: str
    padding: PaddingConfig | None = None
    jitter: JitterConfig | None = None
    dummy: DummyConfig | None = None
    activity: ActivityConfig | None = None

    def __post_init__(self) -> None:
        if self.dummy is not None and self.activity is not None:
            raise ValueError(f"condition {self.name!r}: use either dummy or dummy_activity, not both")

    @classmethod
    def from_dict(cls, name: str, d: dict | None) -> "Condition":
        d = d or {}
        unknown = set(d) - {"padding", "jitter", "dummy", "dummy_activity"}
        if unknown:
            raise ValueError(f"condition {name!r}: unknown mechanism(s) {sorted(unknown)}")
        return cls(name,
                   PaddingConfig.from_dict(d["padding"]) if d.get("padding") else None,
                   JitterConfig.from_dict(d["jitter"]) if d.get("jitter") else None,
                   DummyConfig.from_dict(d["dummy"]) if d.get("dummy") else None,
                   ActivityConfig.from_dict(d["dummy_activity"]) if d.get("dummy_activity") else None)

    @property
    def is_identity(self) -> bool:
        return (self.padding is None and self.jitter is None and self.dummy is None
                and self.activity is None)

    def as_dict(self) -> dict:
        out = {}
        for k, key in (("padding", "padding"), ("jitter", "jitter"), ("dummy", "dummy"),
                       ("activity", "dummy_activity")):
            v = getattr(self, k)
            if v is not None:
                out[key] = {f: (list(x) if isinstance(x, tuple) else x) for f, x in vars(v).items()}
        return out


def transform_trace(times, sizes, directions, cond: Condition, sim_cfg: dict, *, seed: int,
                    capture_id: str, span: tuple[float, float] | None = None,
                    size_dist: SizeDistribution | None = None,
                    role: str | None = None) -> tuple[dict, dict]:
    """Transform one device trace. ``span`` = (start, end) of the capture for dummy timing
    (required when a dummy mechanism is set). ``role`` selects an independent random stream
    (D34). Returns ``(emitted_record, overhead_dict)``."""
    times = np.asarray(times, dtype="f8")
    sizes = np.asarray(sizes, dtype="i8")
    directions = np.asarray(directions, dtype="i1")
    n = len(times)
    keys = (capture_id,) if role is None else (str(role), capture_id)
    pad = (padding_requests(sizes, directions, cond.padding, generator(seed, *keys, "padding"))
           if cond.padding else np.zeros(n, dtype="i8"))
    delay = (jitter_requests(directions, cond.jitter, generator(seed, *keys, "jitter"))
             if cond.jitter else np.zeros(n))
    sched_stats = None
    if cond.dummy or cond.activity:
        if span is None or size_dist is None:
            raise ValueError("dummy injection needs the capture span and a size distribution")
    if cond.dummy:
        dt, ds, dd = dummy_schedule(span[0], span[1], cond.dummy, size_dist,
                                    generator(seed, *keys, "dummy"))
    elif cond.activity:
        # activity is estimated from REAL packets only (original arrival times), never dummies
        dt, ds, dd, sched_stats = activity_schedule(span[0], span[1], cond.activity, size_dist,
                                                    generator(seed, *keys, "dummy_activity"), times)
    else:
        dt, ds, dd = np.zeros(0), np.zeros(0, dtype="i8"), np.zeros(0, dtype="i1")

    r = TrafficReplay.from_config(times, sizes, directions, {"simulator": sim_cfg})
    j, nd = 0, len(dt)
    for i in range(n):
        ti = times[i]
        while j < nd and dt[j] <= ti:
            r.inject_at(dt[j], int(ds[j]), int(dd[j]))
            j += 1
        r.step(pad_bytes=int(pad[i]), delay_s=float(delay[i]))
    while j < nd:
        r.inject_at(dt[j], int(ds[j]), int(dd[j]))
        j += 1

    rec = r.emitted_record()
    real = ~rec["is_dummy"]
    if not np.array_equal(np.sort(rec["orig_index"][real]), np.arange(n)):
        raise AssertionError("a real packet was lost or duplicated")
    ov = r.overhead
    lat = rec["time"][real] - rec["orig_time"][real]
    span_s = float(span[1] - span[0]) if span is not None else (float(times[-1] - times[0]) if n else 0.0)
    overhead = {
        "real_packets": int(n), "dummy_packets": int(ov.dummy_packets),
        "transformed_packets": int(len(rec["time"])),
        "original_bytes": int(ov.original_bytes), "padding_bytes": int(ov.padding_bytes),
        "dummy_bytes": int(ov.dummy_bytes), "added_bytes": int(ov.added_bytes),
        "transformed_bytes": int(rec["size"].sum()),
        "byte_overhead_ratio": float(ov.byte_overhead_ratio),
        "padding_requested_bytes": int(pad.sum()),
        "padded_packets": int((rec["size"][real] > rec["orig_size"][real]).sum()),
        "delay_requested_total_s": float(delay.sum()),
        "added_latency_total_s": float(ov.total_delay_s),
        "added_latency_mean_s": float(lat.mean()) if n else 0.0,
        "added_latency_p95_s": float(np.percentile(lat, 95)) if n else 0.0,
        "added_latency_max_s": float(ov.max_delay_s),
        "delayed_packets": int((lat > 0).sum()),
        "clipped_delay_requests": int(ov.clipped_delay_requests),
        "latency_bound_violations": int(ov.latency_bound_violations),
        "span_s": span_s,
        "added_bytes_per_s": float(ov.added_bytes / span_s) if span_s > 0 else None,
        "lost_real_packets": 0,
        "dummy_schedule": sched_stats,
    }
    if overhead["transformed_bytes"] != overhead["original_bytes"] + overhead["added_bytes"]:
        raise AssertionError("byte accounting mismatch")
    return rec, overhead
