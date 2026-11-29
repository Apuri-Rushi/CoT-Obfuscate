"""Packet-level traffic replay simulator (research decision D08; provisional).

Replays a recorded device trace one original packet per ``step``. A caller (later: an
RL environment) may, at each step, ask for three *mechanical* modifications whose
semantics are fixed here. No policy decides them in this module.

Modelling assumptions (documented in 07_Documentation/implementation_log.md and open for
review; they are simulation assumptions, not measurements of real devices):

* **Padding** ``pad_bytes >= 0`` is added to the current packet's size. If
  ``max_packet_size`` is set, the padded size is clipped to
  ``max(original_size, max_packet_size)``; padding never shrinks a packet.
* **Delay** ``delay_s >= 0`` postpones the current packet. Each direction is a FIFO
  queue: ``emit = max(orig_time + delay_s, last_emit_same_direction)``, so packets are
  never reordered within a direction. Delays do not change what the remote endpoint
  sends (no TCP feedback is modelled).
* **Dummy injection** ``inject=[(size, direction), ...]`` emits extra packets in their
  direction's queue at ``max(orig_time_of_current_packet, last_emit)``, *before* the
  current real packet, flagged ``is_dummy``.

Overhead bookkeeping: added bytes (padding + dummies), dummy packet count, and per-packet
added latency of real packets (``emit - orig``).

Optional extensions (decision D27, 2026-11-26). All default to ``None``, which reproduces the
behaviour above exactly:

* **Serialisation** ``link_rate_bps``: a packet occupies its direction's link for
  ``size * 8 / link_rate_bps`` seconds after it is emitted. A *real* packet queued behind the
  previous *real* packet keeps a gap of ``min(serialisation time of the previous packet,
  original gap)``, so an untransformed replay stays exact (the original trace already contains
  the real link's timing) while queued bursts no longer collapse to zero gap. A packet behind a
  *dummy* waits for the dummy's full serialisation time (the dummy really occupies the link).
* **Maximum added latency** ``max_added_latency_s``: requested delays are clipped to this value
  (counted in ``clipped_delay_requests``). Queueing can still push a packet beyond the bound;
  such a packet is never dropped or reordered, only counted in ``latency_bound_violations``.
* **Time-driven dummies** ``inject_at(time, size, direction)``: a dummy emitted at
  ``max(time, link free)`` in its direction's queue, also during idle gaps between real
  packets. Calls must follow the simulation clock: ``time`` may not precede the last processed
  real packet or dummy, and a real packet may not be stepped after a later dummy was injected.

Not modelled (documented limitation): cross-direction causality. Delaying an outbound request
does not delay the inbound response (no TCP state in the traces).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ReplayPacket:
    time: float
    size: int
    direction: int     # +1 outbound, -1 inbound
    is_dummy: bool = False
    orig_index: int = -1   # index in the source trace; -1 for dummies


@dataclass
class Overhead:
    padding_bytes: int = 0
    dummy_bytes: int = 0
    dummy_packets: int = 0
    total_delay_s: float = 0.0
    max_delay_s: float = 0.0
    original_bytes: int = 0
    real_packets: int = 0
    clipped_delay_requests: int = 0
    latency_bound_violations: int = 0

    @property
    def added_bytes(self) -> int:
        return self.padding_bytes + self.dummy_bytes

    @property
    def byte_overhead_ratio(self) -> float:
        return self.added_bytes / self.original_bytes if self.original_bytes else 0.0


@dataclass
class TrafficReplay:
    times: np.ndarray
    sizes: np.ndarray
    directions: np.ndarray
    max_packet_size: int | None = None
    link_rate_bps: float | None = None
    max_added_latency_s: float | None = None
    _i: int = field(default=0, init=False, repr=False)
    _last_emit: dict = field(default_factory=dict, init=False, repr=False)
    _last_size: dict = field(default_factory=dict, init=False, repr=False)
    _last_dummy: dict = field(default_factory=dict, init=False, repr=False)
    _last_real_orig: dict = field(default_factory=dict, init=False, repr=False)
    _clock: float = field(default=-np.inf, init=False, repr=False)
    _emitted: list = field(default_factory=list, init=False, repr=False)
    overhead: Overhead = field(default_factory=Overhead, init=False)

    def __post_init__(self) -> None:
        self.times = np.asarray(self.times, dtype="f8")
        self.sizes = np.asarray(self.sizes, dtype="i8")
        self.directions = np.asarray(self.directions, dtype="i1")
        n = len(self.times)
        if len(self.sizes) != n or len(self.directions) != n:
            raise ValueError("times, sizes and directions must have equal length")
        if n and np.any(np.diff(self.times) < 0):
            raise ValueError("times must be non-decreasing")
        if n and not np.isin(self.directions, (1, -1)).all():
            raise ValueError("directions must be +1 or -1")
        if np.any(self.sizes <= 0):
            raise ValueError("sizes must be positive")
        if self.max_packet_size is not None and self.max_packet_size <= 0:
            raise ValueError("max_packet_size must be positive")
        if self.link_rate_bps is not None and not self.link_rate_bps > 0:
            raise ValueError("link_rate_bps must be positive")
        if self.max_added_latency_s is not None and not self.max_added_latency_s >= 0:
            raise ValueError("max_added_latency_s must be non-negative")
        self.reset()

    @classmethod
    def from_config(cls, times, sizes, directions, cfg: dict) -> "TrafficReplay":
        """Build a replay from ``cfg["simulator"]`` (``max_packet_size``, ``link_rate_bps``,
        ``max_added_latency_s``; an absent key keeps the default ``None``)."""
        sim = cfg.get("simulator") or {}
        return cls(times, sizes, directions, max_packet_size=sim.get("max_packet_size"),
                   link_rate_bps=sim.get("link_rate_bps"),
                   max_added_latency_s=sim.get("max_added_latency_s"))

    # ------------------------------------------------------------------ state
    def reset(self) -> ReplayPacket | None:
        self._i = 0
        self._last_emit = {1: -np.inf, -1: -np.inf}
        self._last_size = {1: 0, -1: 0}
        self._last_dummy = {1: False, -1: False}
        self._last_real_orig = {1: -np.inf, -1: -np.inf}
        self._clock = -np.inf
        self._emitted = []
        self.overhead = Overhead(original_bytes=int(self.sizes.sum()))
        return self.peek()

    @property
    def done(self) -> bool:
        return self._i >= len(self.times)

    def peek(self) -> ReplayPacket | None:
        """The next original packet, unmodified (None when finished)."""
        if self.done:
            return None
        i = self._i
        return ReplayPacket(float(self.times[i]), int(self.sizes[i]),
                            int(self.directions[i]), False, i)

    @property
    def emitted(self) -> list[ReplayPacket]:
        return list(self._emitted)

    # ------------------------------------------------------------------ step
    def _serialisation(self, size: int) -> float:
        return 0.0 if self.link_rate_bps is None else size * 8.0 / float(self.link_rate_bps)

    def _emit_dummy(self, t: float, size: int, d: int) -> ReplayPacket:
        if int(size) <= 0 or d not in (1, -1):
            raise ValueError("dummy packets need size > 0 and direction +1/-1")
        free = self._last_emit[d]
        if self.link_rate_bps is not None and free > -np.inf:
            free += self._serialisation(self._last_size[d])
        te = max(float(t), free)
        self._last_emit[d], self._last_size[d], self._last_dummy[d] = te, int(size), True
        self.overhead.dummy_packets += 1
        self.overhead.dummy_bytes += int(size)
        return ReplayPacket(te, int(size), int(d), True, -1)

    def inject_at(self, time: float, size: int, direction: int) -> ReplayPacket:
        """Emit a dummy scheduled at ``time`` (time-driven; may fall in an idle gap)."""
        time = float(time)
        if not np.isfinite(time):
            raise ValueError("dummy time must be finite")
        if time < self._clock:
            raise ValueError("inject_at times must not precede already processed packets")
        pkt = self._emit_dummy(time, size, int(direction))
        self._clock = time
        self._emitted.append(pkt)
        return pkt

    def step(self, pad_bytes: int = 0, delay_s: float = 0.0,
             inject: list[tuple[int, int]] | None = None) -> list[ReplayPacket]:
        """Process the current original packet; return the packets emitted by this step."""
        if self.done:
            raise RuntimeError("replay finished; call reset()")
        if pad_bytes < 0 or delay_s < 0:
            raise ValueError("pad_bytes and delay_s must be non-negative")
        i = self._i
        t0, size, d = float(self.times[i]), int(self.sizes[i]), int(self.directions[i])
        if t0 < self._clock:
            raise RuntimeError("a dummy was injected after this packet's original time")
        out: list[ReplayPacket] = []

        for dsize, ddir in inject or ():
            out.append(self._emit_dummy(t0, dsize, ddir))

        new_size = size + int(pad_bytes)
        if self.max_packet_size is not None:
            new_size = min(new_size, max(size, self.max_packet_size))
        self.overhead.padding_bytes += new_size - size

        delay = float(delay_s)
        if self.max_added_latency_s is not None and delay > self.max_added_latency_s:
            delay = float(self.max_added_latency_s)
            self.overhead.clipped_delay_requests += 1
        free = self._last_emit[d]
        if self.link_rate_bps is not None and free > -np.inf:
            ser = self._serialisation(self._last_size[d])
            if self._last_dummy[d] or ser < t0 - self._last_real_orig[d]:
                free += ser
            else:
                # free = last_emit + original gap, written as t0 + queue lag so that an
                # un-delayed packet gets exactly t0 (no floating-point round-off)
                free = t0 + (free - self._last_real_orig[d])
        te = max(t0 + delay, free)
        self._last_emit[d], self._last_size[d], self._last_dummy[d] = te, new_size, False
        self._last_real_orig[d] = t0
        added = te - t0
        self.overhead.total_delay_s += added
        self.overhead.max_delay_s = max(self.overhead.max_delay_s, added)
        self.overhead.real_packets += 1
        if self.max_added_latency_s is not None and added > self.max_added_latency_s + 1e-9:
            self.overhead.latency_bound_violations += 1
        out.append(ReplayPacket(te, new_size, d, False, i))

        self._clock = t0
        self._emitted.extend(out)
        self._i += 1
        return out

    def run_unmodified(self) -> list[ReplayPacket]:
        """Replay to the end with no modifications (reference / sanity path)."""
        self.reset()
        while not self.done:
            self.step()
        return self.emitted

    def emitted_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Emitted trace sorted by time (stable): times, sizes, directions, is_dummy."""
        e = self._emitted
        t = np.array([p.time for p in e], dtype="f8")
        order = np.argsort(t, kind="stable")
        return (t[order], np.array([p.size for p in e], dtype="i8")[order],
                np.array([p.direction for p in e], dtype="i1")[order],
                np.array([p.is_dummy for p in e], dtype=bool)[order])

    def emitted_record(self) -> dict[str, np.ndarray]:
        """Emitted trace sorted by emission time (stable) with ground truth per packet:
        ``time, size, direction, is_dummy, orig_index`` (-1 for dummies), ``orig_time`` and
        ``orig_size`` (NaN / 0 for dummies)."""
        e = self._emitted
        t = np.array([p.time for p in e], dtype="f8")
        order = np.argsort(t, kind="stable")
        oi = np.array([p.orig_index for p in e], dtype="i8")[order]
        real = oi >= 0
        orig_time = np.full(len(e), np.nan)
        orig_size = np.zeros(len(e), dtype="i8")
        orig_time[real] = self.times[oi[real]]
        orig_size[real] = self.sizes[oi[real]]
        return {"time": t[order], "size": np.array([p.size for p in e], dtype="i8")[order],
                "direction": np.array([p.direction for p in e], dtype="i1")[order],
                "is_dummy": np.array([p.is_dummy for p in e], dtype=bool)[order],
                "orig_index": oi, "orig_time": orig_time, "orig_size": orig_size}
