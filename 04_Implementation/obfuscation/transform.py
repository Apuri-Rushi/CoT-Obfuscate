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
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from traffic.traffic_replay import TrafficReplay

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

    @classmethod
    def from_dict(cls, name: str, d: dict | None) -> "Condition":
        d = d or {}
        unknown = set(d) - {"padding", "jitter", "dummy"}
        if unknown:
            raise ValueError(f"condition {name!r}: unknown mechanism(s) {sorted(unknown)}")
        return cls(name,
                   PaddingConfig.from_dict(d["padding"]) if d.get("padding") else None,
                   JitterConfig.from_dict(d["jitter"]) if d.get("jitter") else None,
                   DummyConfig.from_dict(d["dummy"]) if d.get("dummy") else None)

    @property
    def is_identity(self) -> bool:
        return self.padding is None and self.jitter is None and self.dummy is None

    def as_dict(self) -> dict:
        out = {}
        for k in ("padding", "jitter", "dummy"):
            v = getattr(self, k)
            if v is not None:
                out[k] = {f: (list(x) if isinstance(x, tuple) else x) for f, x in vars(v).items()}
        return out


def transform_trace(times, sizes, directions, cond: Condition, sim_cfg: dict, *, seed: int,
                    capture_id: str, span: tuple[float, float] | None = None,
                    size_dist: SizeDistribution | None = None) -> tuple[dict, dict]:
    """Transform one device trace. ``span`` = (start, end) of the capture for dummy timing
    (required when ``cond.dummy`` is set). Returns ``(emitted_record, overhead_dict)``."""
    times = np.asarray(times, dtype="f8")
    sizes = np.asarray(sizes, dtype="i8")
    directions = np.asarray(directions, dtype="i1")
    n = len(times)
    pad = (padding_requests(sizes, directions, cond.padding, generator(seed, capture_id, "padding"))
           if cond.padding else np.zeros(n, dtype="i8"))
    delay = (jitter_requests(directions, cond.jitter, generator(seed, capture_id, "jitter"))
             if cond.jitter else np.zeros(n))
    if cond.dummy:
        if span is None or size_dist is None:
            raise ValueError("dummy injection needs the capture span and a size distribution")
        dt, ds, dd = dummy_schedule(span[0], span[1], cond.dummy, size_dist,
                                    generator(seed, capture_id, "dummy"))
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
    }
    if overhead["transformed_bytes"] != overhead["original_bytes"] + overhead["added_bytes"]:
        raise AssertionError("byte accounting mismatch")
    return rec, overhead
